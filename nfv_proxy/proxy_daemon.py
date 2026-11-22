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
    ):
        self.interfaces = list(interfaces)
        self.ctrl_host = ctrl_host
        self.ctrl_port = int(ctrl_port)
        self.stats_output = stats_output
        self.running = True

        self.slicer = IngressFlowcellSlicer(cell_size_bytes=cell_size_bytes)
        self.reassembler = EgressSlidingReassembler(reorder_timeout_sec=reorder_timeout_ms / 1000.0)
        # Bảng định danh vai trò gói tại từng DPID: (dpid, flow_key) -> ("INGRESS" | "EGRESS")
        self.flow_roles: Dict[Tuple[int, Tuple[str, str, int, int, int]], str] = {}
        self.egress_flow_iface: Dict[Tuple[str, str, int, int, int], str] = {}

        self.selector = selectors.DefaultSelector() if hasattr(selectors, "DefaultSelector") else None
        self.raw_sockets: Dict[str, socket.socket] = {}
        self.ctrl_sock: Optional[socket.socket] = None

    def handle_control_message(self, payload: dict):
        """Xử lý lệnh UPSERT_FLOW / DELETE_FLOW gửi từ controller.py qua UDP :6656."""
        if not isinstance(payload, dict):
            return
        cmd = str(payload.get("cmd", "")).upper()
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
            if dst_dpid > 0:
                self.flow_roles.pop((dst_dpid, fk), None)
            return

        raw_weights = payload.get("uplink_weights") or {}
        port_weights = {int(k): float(v) for k, v in raw_weights.items() if str(k).isdigit()}
        dst_host_port = int(payload.get("dst_host_port", 0))

        if src_dpid > 0:
            self.flow_roles[(src_dpid, fk)] = "INGRESS"
            if port_weights:
                self.slicer.upsert_flow_weights(fk, port_weights)
        if dst_dpid > 0 and dst_host_port > 0:
            self.flow_roles[(dst_dpid, fk)] = "EGRESS"
            self.reassembler.register_flow(fk, dst_host_port)
            for iface in self.interfaces:
                if _extract_dpid_from_iface(iface, -1) == dst_dpid:
                    self.egress_flow_iface[fk] = iface
                    break

    def process_raw_frame(self, dpid: int, frame: bytes) -> List[bytes]:
        """Xử lý thuần túy một frame nhận từ cổng proxy-int của switch dpid (không phụ thuộc socket)."""
        pkt = parse_ethernet_frame(frame)
        if pkt is None:
            return []
        # Phòng vệ lớp 2 chống loop trong userspace: bỏ qua frame đã được gắn VLAN tag nội bộ proxy
        if pkt.vlan_id is not None and pkt.vlan_id >= INGRESS_VLAN_BASE:
            return []

        role = self.flow_roles.get((dpid, pkt.flow_key))
        if role == "EGRESS":
            return self.reassembler.process_packet(pkt)
        res = self.slicer.process_packet(pkt)
        return [res[0]] if res is not None else []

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

                self._flush_timeouts()

                now_ts = time.time()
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
    )

    def _sig_handler(_signum, _frame):
        daemon.running = False

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    daemon.serve_forever()


if __name__ == "__main__":
    main()
