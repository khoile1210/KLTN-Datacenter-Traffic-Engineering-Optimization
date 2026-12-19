#!/usr/bin/env python3
"""
Tên file: proxy_daemon.py
Mô tả   : Tiến trình NFV Proxy Daemon chạy trên Access Leaf Switches (cổng nội bộ *proxy-int)
          thuộc WP07:
          - Nhận frame chuyển hướng từ OVS (in_port = host -> Priority 1000 -> proxy-int)
            và thực hiện Ingress Flowcell Slicing (64KB WDRR) gắn VLAN (1000 + u_port).
          - Nhận frame phân rải từ Uplink trên Switch Đích (Priority 950 -> proxy-int)
            và tái hợp thứ tự TCP Sequence (Sliding Reorder Buffer) gắn VLAN (2000 + host_port).
          - Lắng nghe bảng trọng số động từ Ryu Controller qua UDP Control Socket (:6656).
Chạy    : sudo python3 nfv_proxy/proxy_daemon.py --auto-discover
"""

import argparse
import glob
import json
import os
import selectors
import signal
import socket
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nfv_proxy.egress_reassembler import EgressSlidingReassembler
from nfv_proxy.flowcell_protocol import EGRESS_VLAN_BASE, INGRESS_VLAN_BASE, parse_ethernet_frame
from nfv_proxy.ingress_slicer import IngressFlowcellSlicer

PACKET_OUTGOING = 4  # Linux AF_PACKET sll_pkttype for outbound self-injected frames


def discover_proxy_interfaces(pattern: str = "*proxy-int") -> List[str]:
    """Tự động dò toàn bộ cổng nội bộ *proxy-int trên Linux host."""
    paths = sorted(glob.glob(f"/sys/class/net/{pattern}"))
    return [os.path.basename(p) for p in paths]


def _extract_dpid_from_iface(iface_name: str, fallback_idx: int) -> int:
    """Suy ra DPID của Access Switch từ tên cổng (ví dụ 'a3-proxy-int' -> dpid=3)."""
    stem = iface_name.split("-", 1)[0]
    if stem.startswith("a") and stem[1:].isdigit():
        return int(stem[1:])
    return fallback_idx


class NfvProxyDaemon:
    """Single-process multiplexed AF_PACKET NFV Proxy across all Access switch proxy-int interfaces."""

    def __init__(
        self,
        interfaces: List[str],
        ctrl_host: str = "127.0.0.1",
        ctrl_port: int = 6656,
        cell_size_bytes: int = 65536,
        reorder_timeout_ms: float = 4.0,
        stats_output: Optional[str] = None,
        idle_ttl_sec: float = 65.0,
    ):
        self.interfaces = list(interfaces)
        self.ctrl_host = ctrl_host
        self.ctrl_port = int(ctrl_port)
        self.stats_output = stats_output
        self.idle_ttl_sec = max(float(idle_ttl_sec), 1.0)
        self.running = True

        self.slicer = IngressFlowcellSlicer(cell_size_bytes=cell_size_bytes)
        self.reassembler = EgressSlidingReassembler(reorder_timeout_sec=reorder_timeout_ms / 1000.0)
        # Bảng định danh vai trò gói tại từng DPID: (dpid, flow_key) -> ("INGRESS" | "EGRESS")
        self.flow_roles: Dict[Tuple[int, Tuple[str, str, int, int, int]], str] = {}
        self.flow_last_seen: Dict[Tuple[int, Tuple[str, str, int, int, int]], float] = {}
        self.egress_flow_iface: Dict[Tuple[str, str, int, int, int], str] = {}
        # TTS #6/#11: Bảng tĩnh host -> (dpid, port) và bảng trọng số Proactive theo cặp (src_dpid, dst_dpid)
        self.host_dpid_port_map: Dict[str, Tuple[int, int]] = {}
        self.proactive_weight_table: Dict[Tuple[int, int], Dict] = {}
        self.proactive_table_version: int = 0
        self.unregistered_drops: int = 0
        self.flows_evicted_ttl: int = 0

        self.selector = selectors.DefaultSelector() if hasattr(selectors, "DefaultSelector") else None
        self.raw_sockets: Dict[str, socket.socket] = {}
        self.ctrl_sock: Optional[socket.socket] = None

    def handle_control_message(self, payload: dict, now_ts: Optional[float] = None):
        """Xử lý lệnh UPSERT_FLOW / DELETE_FLOW / SYNC_HOST_PORTS / SYNC_WEIGHT_TABLE qua UDP :6656."""
        if not isinstance(payload, dict):
            return
        ts = time.time() if now_ts is None else float(now_ts)
        cmd = str(payload.get("cmd", "")).upper()

        if cmd == "SYNC_HOST_PORTS":
            raw_hosts = payload.get("hosts") or {}
            ip_to_port = {}
            for ip, info in raw_hosts.items():
                if isinstance(info, dict):
                    d_id = int(info.get("dpid", 0) or 0)
                    h_pt = int(info.get("port", 0) or 0)
                    if d_id > 0 and h_pt > 0:
                        self.host_dpid_port_map[str(ip)] = (d_id, h_pt)
                        ip_to_port[str(ip)] = h_pt
            if ip_to_port:
                self.reassembler.sync_host_ports(ip_to_port, allow_fallback=bool(payload.get("allow_fallback", True)))
            return

        if cmd == "SYNC_WEIGHT_TABLE":
            self.proactive_table_version = int(payload.get("table_version_id", self.proactive_table_version + 1))
            entries = payload.get("entries") or {}
            for pair_str, ent in entries.items():
                try:
                    s_d, d_d = (int(x) for x in str(pair_str).split(":", 1))
                except Exception:
                    continue
                if isinstance(ent, dict):
                    uw = {int(k): float(v) for k, v in (ent.get("uplink_weights") or {}).items() if str(k).isdigit()}
                    bv = {int(k): int(v) for k, v in (ent.get("branch_vids") or {}).items() if str(k).isdigit()}
                    if uw:
                        self.proactive_weight_table[(s_d, d_d)] = {"uplink_weights": uw, "branch_vids": bv}
            return

        ft = payload.get("five_tuple") or {}
        src_ip = ft.get("src_ip")
        dst_ip = ft.get("dst_ip")
        src_port = int(ft.get("src_port", 0))
        dst_port = int(ft.get("dst_port", 0))
        proto = int(ft.get("proto", 6))
        if not (src_ip and dst_ip and src_port > 0 and dst_port > 0):
            return

        fk = (src_ip, dst_ip, src_port, dst_port, proto)
        src_dpid = int(payload.get("src_dpid", 0))
        dst_dpid = int(payload.get("dst_dpid", 0))

        if cmd == "DELETE_FLOW":
            self.slicer.remove_flow(fk)
            self.reassembler.remove_flow(fk)
            self.egress_flow_iface.pop(fk, None)
            if src_dpid > 0:
                self.flow_roles.pop((src_dpid, fk), None)
                self.flow_last_seen.pop((src_dpid, fk), None)
            if dst_dpid > 0:
                self.flow_roles.pop((dst_dpid, fk), None)
                self.flow_last_seen.pop((dst_dpid, fk), None)
            if src_dpid <= 0 and dst_dpid <= 0:
                for rk in [k for k in self.flow_roles if k[1] == fk]:
                    self.flow_roles.pop(rk, None)
                    self.flow_last_seen.pop(rk, None)
            return

        raw_weights = payload.get("uplink_weights") or {}
        port_weights = {int(k): float(v) for k, v in raw_weights.items() if str(k).isdigit()}
        raw_vids = payload.get("branch_vids") or {}
        branch_vids = {int(k): int(v) for k, v in raw_vids.items() if str(k).isdigit() and int(v) > 0}
        dst_host_port = int(payload.get("dst_host_port", 0))

        if src_dpid > 0:
            self.flow_roles[(src_dpid, fk)] = "INGRESS"
            self.flow_last_seen[(src_dpid, fk)] = ts
            if port_weights:
                self.slicer.upsert_flow_weights(
                    fk,
                    port_weights,
                    now_ts=ts,
                    branch_vids=branch_vids if branch_vids else None,
                    pair_key=(src_dpid, dst_dpid) if dst_dpid > 0 else None,
                )
        if dst_dpid > 0 and dst_host_port > 0:
            self.flow_roles[(dst_dpid, fk)] = "EGRESS"
            self.flow_last_seen[(dst_dpid, fk)] = ts
            self.reassembler.register_flow(fk, dst_host_port, now_ts=ts)
            for iface in self.interfaces:
                if _extract_dpid_from_iface(iface, -1) == dst_dpid:
                    self.egress_flow_iface[fk] = iface
                    break

    def sweep_idle_flows(self, now_ts: Optional[float] = None) -> int:
        """Quét dọn các luồng hết hạn idle_ttl_sec (mặc định 65s) trên cả flow_roles, slicer và reassembler."""
        ts = time.time() if now_ts is None else float(now_ts)
        ttl = self.idle_ttl_sec
        stale_role_keys = [
            rk for rk in list(self.flow_roles.keys())
            if (ts - float(self.flow_last_seen.get(rk, 0.0))) >= ttl
        ]
        evicted_fks = set()
        for rk in stale_role_keys:
            self.flow_roles.pop(rk, None)
            self.flow_last_seen.pop(rk, None)
            evicted_fks.add(rk[1])

        active_fks = {rk[1] for rk in self.flow_roles.keys()}
        for fk in evicted_fks:
            if fk not in active_fks:
                self.egress_flow_iface.pop(fk, None)
                self.slicer.remove_flow(fk)
                self.reassembler.remove_flow(fk)

        self.slicer.evict_idle_flows(ttl, now_ts=ts)
        self.reassembler.evict_idle_flows(ttl, now_ts=ts)
        if stale_role_keys:
            self.flows_evicted_ttl += len(stale_role_keys)
        return len(stale_role_keys)

    def process_raw_frame(self, dpid: int, frame: bytes, now_ts: Optional[float] = None) -> List[bytes]:
        """Xử lý thuần túy một frame nhận từ cổng proxy-int của switch dpid (không phụ thuộc socket)."""
        pkt = parse_ethernet_frame(frame)
        if pkt is None:
            return []
        # Phòng vệ lớp 2 chống loop trong userspace: bỏ qua frame đã được gắn VLAN tag nội bộ proxy
        if pkt.vlan_id is not None and pkt.vlan_id >= INGRESS_VLAN_BASE:
            return []

        ts = time.time() if now_ts is None else float(now_ts)
        role_key = (dpid, pkt.flow_key)
        role = self.flow_roles.get(role_key)
        if role == "EGRESS":
            self.flow_last_seen[role_key] = ts
            return self.reassembler.process_packet(pkt, now_ts=ts)
        if role == "INGRESS":
            self.flow_last_seen[role_key] = ts
            res = self.slicer.process_packet(pkt, now_ts=ts)
            return [res[0]] if res is not None else []
        # TTS #6/#11: Make-Before-Break 0ms khi bảng SYNC_HOST_PORTS / SYNC_WEIGHT_TABLE đã nạp trước
        if self.reassembler.allow_host_fallback:
            dst_info = self.host_dpid_port_map.get(pkt.dst_ip)
            src_info = self.host_dpid_port_map.get(pkt.src_ip)
            if dst_info is not None and dst_info[0] == dpid:
                self.flow_roles[role_key] = "EGRESS"
                self.flow_last_seen[role_key] = ts
                self.reassembler.register_flow(pkt.flow_key, dst_info[1], now_ts=ts)
                # Carbon P0-3: Gán luôn egress_flow_iface để watchdog 4ms _flush_timeouts() không drop gói OOO!
                for iface in self.interfaces:
                    if _extract_dpid_from_iface(iface, -1) == dpid:
                        self.egress_flow_iface[pkt.flow_key] = iface
                        break
                return self.reassembler.process_packet(pkt, now_ts=ts)
            if src_info is not None and src_info[0] == dpid and dst_info is not None:
                p_ent = self.proactive_weight_table.get((dpid, dst_info[0]))
                if p_ent:
                    self.flow_roles[role_key] = "INGRESS"
                    self.flow_last_seen[role_key] = ts
                    self.slicer.upsert_flow_weights(
                        pkt.flow_key,
                        p_ent["uplink_weights"],
                        now_ts=ts,
                        branch_vids=p_ent.get("branch_vids"),
                        pair_key=(dpid, dst_info[0]),
                    )
                    res = self.slicer.process_packet(pkt, now_ts=ts)
                    return [res[0]] if res is not None else []
        # Phòng vệ chống bounce-back loop (P0.2.2): không gán bừa INGRESS VLAN khi role chưa đăng ký
        self.unregistered_drops += 1
        return []

    def _bind_sockets(self):
        if not hasattr(socket, "AF_PACKET"):
            raise RuntimeError("AF_PACKET raw sockets require Linux (run inside Ubuntu/Containernet).")

        self.ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.ctrl_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.ctrl_sock.bind((self.ctrl_host, self.ctrl_port))
        self.ctrl_sock.setblocking(False)
        self.selector.register(self.ctrl_sock, selectors.EVENT_READ, data=("CTRL", 0, None))

        for idx, iface in enumerate(self.interfaces, 1):
            dpid = _extract_dpid_from_iface(iface, idx)
            raw_s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0003))
            raw_s.bind((iface, 0))
            raw_s.setblocking(False)
            self.raw_sockets[iface] = raw_s
            self.selector.register(raw_s, selectors.EVENT_READ, data=("IFACE", dpid, iface))

    def _flush_timeouts(self):
        emitted = self.reassembler.tick_timeouts()
        for fk, tagged_frame in emitted:
            iface = self.egress_flow_iface.get(fk)
            sock = self.raw_sockets.get(iface) if iface else None
            if sock is not None:
                try:
                    sock.send(tagged_frame)
                except Exception:
                    pass

    def serve_forever(self):
        self._bind_sockets()
        print(f"[NFV-PROXY] Đã sẵn sàng trên {len(self.interfaces)} cổng: {self.interfaces} | UDP Control :{self.ctrl_port}")
        last_stat_ts = time.time()
        last_timeout_tick = last_stat_ts
        last_sweep_ts = last_stat_ts
        try:
            while self.running:
                events = self.selector.select(timeout=0.001)
                for key, _ in events:
                    kind, dpid, iface = key.data
                    sock = key.fileobj
                    if kind == "CTRL":
                        try:
                            data, _ = sock.recvfrom(65535)
                            self.handle_control_message(json.loads(data.decode("utf-8", errors="ignore")))
                        except Exception:
                            pass
                    else:
                        try:
                            frame, addr = sock.recvfrom(65535)
                        except BlockingIOError:
                            continue
                        except Exception:
                            continue
                        # AF_PACKET addr tuple on Linux: (ifname, proto, pkttype, hatype, addr)
                        if len(addr) >= 3 and addr[2] == PACKET_OUTGOING:
                            continue
                        out_frames = self.process_raw_frame(dpid, frame)
                        for out_f in out_frames:
                            try:
                                sock.send(out_f)
                            except Exception:
                                pass

                now_ts = time.time()
                if (now_ts - last_timeout_tick) >= 0.001:
                    last_timeout_tick = now_ts
                    self._flush_timeouts()

                if (now_ts - last_sweep_ts) >= 5.0:
                    last_sweep_ts = now_ts
                    self.sweep_idle_flows(now_ts=now_ts)

                if self.stats_output and (now_ts - last_stat_ts) >= 2.0:
                    last_stat_ts = now_ts
                    self.dump_stats()
        finally:
            self.stop()

    def dump_stats(self):
        if not self.stats_output:
            return
        stats_dir = os.path.dirname(self.stats_output) or "."
        os.makedirs(stats_dir, exist_ok=True)
        try:
            os.chmod(stats_dir, 0o777)
        except Exception:
            pass
        snap = {
            "timestamp": time.time(),
            "interfaces": self.interfaces,
            "slicer": dict(self.slicer.stats),
            "reassembler": dict(self.reassembler.stats),
            "active_flows": len(self.flow_roles),
            "unregistered_drops": int(self.unregistered_drops),
            "flows_evicted_ttl": int(self.flows_evicted_ttl),
        }
        try:
            with open(self.stats_output, "w", encoding="utf-8") as f:
                json.dump(snap, f, indent=2)
        except Exception:
            pass

    def stop(self):
        self.running = False
        self.dump_stats()
        if self.selector:
            try:
                self.selector.close()
            except Exception:
                pass
        for s in list(self.raw_sockets.values()):
            try:
                s.close()
            except Exception:
                pass
        if self.ctrl_sock:
            try:
                self.ctrl_sock.close()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="NFV Proxy Daemon (WP07 - 64KB Flowcell + TCP Reassembly)")
    parser.add_argument("--interfaces", nargs="*", default=None, help="Danh sách interface (ví dụ a1-proxy-int a2-proxy-int)")
    parser.add_argument("--auto-discover", action="store_true", help="Tự dò *proxy-int trong /sys/class/net")
    parser.add_argument("--ctrl-host", default="127.0.0.1")
    parser.add_argument("--ctrl-port", type=int, default=6656)
    parser.add_argument("--cell-size", type=int, default=65536)
    parser.add_argument("--reorder-timeout-ms", type=float, default=4.0)
    parser.add_argument("--idle-ttl-sec", type=float, default=65.0)
    parser.add_argument("--stats-output", default="results/nfv_proxy_stats.json")
    args = parser.parse_args()

    ifaces = args.interfaces or []
    if not ifaces and args.auto_discover:
        ifaces = discover_proxy_interfaces()
    if not ifaces:
        print("[!] Không tìm thấy interface *proxy-int nào. Hãy chạy spine_leaf_topo.py trước hoặc truyền --interfaces.")
        return

    daemon = NfvProxyDaemon(
        interfaces=ifaces,
        ctrl_host=args.ctrl_host,
        ctrl_port=args.ctrl_port,
        cell_size_bytes=args.cell_size,
        reorder_timeout_ms=args.reorder_timeout_ms,
        stats_output=args.stats_output,
        idle_ttl_sec=args.idle_ttl_sec,
    )

    def _sig_handler(_signum, _frame):
        daemon.running = False

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    daemon.serve_forever()


if __name__ == "__main__":
    main()
