"""
Egress Sliding Window TCP Reassembler (WP07):
Reorders out-of-order multipath TCP packets before delivering to the destination host
so the receiver TCP stack observes 0 spurious 3-DupACK events and preserves max cwnd.
"""

import time
from typing import Dict, List, Optional, Set, Tuple
from .flowcell_protocol import (
    EGRESS_VLAN_BASE,
    IPPROTO_TCP,
    TCP_FIN,
    TCP_RST,
    TCP_SYN,
    ParsedPacket,
    inject_vlan_tag,
)

FlowKey = Tuple[str, str, int, int, int]


def _seq_diff(a: int, b: int) -> int:
    """Signed 32-bit modular difference (a - b) wrapped into [-2^31, 2^31 - 1]."""
    d = (int(a) - int(b)) & 0xFFFFFFFF
    return d - 0x100000000 if d >= 0x80000000 else d


class _EgressStreamState:
    __slots__ = ("dst_host_port", "expected_seq", "buffer", "last_progress_ts")

    def __init__(self, dst_host_port: int, now_ts: float):
        self.dst_host_port = int(dst_host_port)
        self.expected_seq: Optional[int] = None
        # tcp_seq -> (arrival_ts, untagged_frame, seq_advance)
        self.buffer: Dict[int, Tuple[float, bytes, int]] = {}
        self.last_progress_ts = now_ts


class EgressSlidingReassembler:
    """Per-flow TCP sequence sliding reorder buffer with bounded O(N_ooo) timeout watchdog and idle TTL eviction."""

    def __init__(self, reorder_timeout_sec: float = 0.004, max_buffer_pkts: int = 128):
        self.reorder_timeout_sec = float(reorder_timeout_sec)
        self.max_buffer_pkts = int(max_buffer_pkts)
        self.flow_routes: Dict[FlowKey, int] = {}
        self.route_last_seen: Dict[FlowKey, float] = {}
        self.streams: Dict[FlowKey, _EgressStreamState] = {}
        self._buffered_keys: Set[FlowKey] = set()
        # TTS #6/#11: Bảng ánh xạ tĩnh dst_ip -> dst_host_port cho Make-Before-Break 0ms (tắt mặc định để giữ Test 16)
        self.host_ip_port_map: Dict[str, int] = {}
        self.allow_host_fallback: bool = False
        self.stats = {
            "packets_in_order": 0,
            "packets_reordered": 0,
            "packets_buffered": 0,
            "timeout_flushes": 0,
            "flows_evicted_ttl": 0,
        }

    def register_flow(self, flow_key: FlowKey, dst_host_port: int, now_ts: Optional[float] = None):
        ts = time.time() if now_ts is None else float(now_ts)
        self.flow_routes[flow_key] = int(dst_host_port)
        self.route_last_seen[flow_key] = ts
        st = self.streams.get(flow_key)
        if st is not None:
            st.dst_host_port = int(dst_host_port)
            st.last_progress_ts = ts

    def remove_flow(self, flow_key: FlowKey):
        self.flow_routes.pop(flow_key, None)
        self.route_last_seen.pop(flow_key, None)
        self.streams.pop(flow_key, None)
        self._buffered_keys.discard(flow_key)

    def evict_idle_flows(self, idle_ttl_sec: float = 65.0, now_ts: Optional[float] = None) -> int:
        """Dọn dẹp các luồng Egress quá hạn idle_ttl_sec để triệt tiêu rò rỉ bộ nhớ."""
        ts = time.time() if now_ts is None else float(now_ts)
        ttl = max(float(idle_ttl_sec), 1.0)
        all_keys = set(self.flow_routes.keys()) | set(self.streams.keys())
        stale: List[FlowKey] = []
        for fk in all_keys:
            st = self.streams.get(fk)
            last_ts = self.route_last_seen.get(fk, 0.0)
            if st is not None and st.last_progress_ts > last_ts:
                last_ts = st.last_progress_ts
            if (ts - last_ts) >= ttl:
                stale.append(fk)
        for fk in stale:
            self.remove_flow(fk)
        if stale:
            self.stats["flows_evicted_ttl"] += len(stale)
        return len(stale)

    def _emit_tagged(self, untagged_frame: bytes, dst_host_port: int) -> bytes:
        return inject_vlan_tag(untagged_frame, EGRESS_VLAN_BASE + int(dst_host_port))

    def _drain_contiguous(self, flow_key: FlowKey, st: _EgressStreamState, now_ts: float) -> List[bytes]:
        out: List[bytes] = []
        while st.expected_seq in st.buffer:
            _, raw_u, seq_adv = st.buffer.pop(st.expected_seq)
            st.expected_seq = (st.expected_seq + max(seq_adv, 1)) & 0xFFFFFFFF
            st.last_progress_ts = now_ts
            self.stats["packets_reordered"] += 1
            out.append(self._emit_tagged(raw_u, st.dst_host_port))
        if not st.buffer:
            self._buffered_keys.discard(flow_key)
        return out

    def sync_host_ports(self, ip_port_map: Dict[str, int], allow_fallback: bool = True):
        """Nạp bảng tĩnh dst_ip -> dst_host_port cho Egress Make-Before-Break 0ms dưới chế độ #6/#11."""
        for ip, port in (ip_port_map or {}).items():
            if ip and int(port) > 0:
                self.host_ip_port_map[str(ip)] = int(port)
        self.allow_host_fallback = bool(allow_fallback)

    def process_packet(self, pkt: ParsedPacket, now_ts: Optional[float] = None) -> List[bytes]:
        """Process an arrived packet from uplink and return zero or more VLAN-tagged egress frames."""
        ts = time.time() if now_ts is None else float(now_ts)
        dst_host_port = self.flow_routes.get(pkt.flow_key, 0)
        if dst_host_port <= 0 and self.allow_host_fallback:
            dst_host_port = int(self.host_ip_port_map.get(pkt.dst_ip, 0))
            if dst_host_port > 0:
                self.flow_routes[pkt.flow_key] = dst_host_port
        if dst_host_port <= 0:
            return []
        self.route_last_seen[pkt.flow_key] = ts

        # Non-TCP, SYN/RST, or pure zero-payload TCP control frames pass immediately.
        # IMPORTANT (P0.2.3d): TCP FIN carrying payload (payload_len > 0) MUST stay inside OOO reassembly!
        if pkt.proto != IPPROTO_TCP or (pkt.tcp_flags & (TCP_SYN | TCP_RST)) or pkt.payload_len == 0:
            return [self._emit_tagged(pkt.untagged_frame, dst_host_port)]

        st = self.streams.get(pkt.flow_key)
        if st is None:
            st = _EgressStreamState(dst_host_port=dst_host_port, now_ts=ts)
            self.streams[pkt.flow_key] = st

        seq = pkt.tcp_seq
        plen = pkt.payload_len
        seq_adv = plen + (1 if (pkt.tcp_flags & TCP_FIN) else 0)

        # Mid-flow handover anchor: first segment passing through Egress Proxy sets expected_seq
        if st.expected_seq is None:
            st.expected_seq = (seq + seq_adv) & 0xFFFFFFFF
            st.last_progress_ts = ts
            self.stats["packets_in_order"] += 1
            return [self._emit_tagged(pkt.untagged_frame, st.dst_host_port)]

        diff = _seq_diff(seq, st.expected_seq)
        if diff == 0:
            st.expected_seq = (seq + seq_adv) & 0xFFFFFFFF
            st.last_progress_ts = ts
            self.stats["packets_in_order"] += 1
            out = [self._emit_tagged(pkt.untagged_frame, st.dst_host_port)]
            if st.buffer:
                out.extend(self._drain_contiguous(pkt.flow_key, st, ts))
            return out

        # Retransmission or overlapping older segment (< expected_seq) -> pass immediately
        if diff < 0:
            st.last_progress_ts = ts
            return [self._emit_tagged(pkt.untagged_frame, st.dst_host_port)]

        # Future out-of-order segment (including FIN+payload) -> hold briefly until gap arrives or timeout triggers
        if seq not in st.buffer:
            st.buffer[seq] = (ts, pkt.untagged_frame, seq_adv)
            self._buffered_keys.add(pkt.flow_key)
            self.stats["packets_buffered"] += 1

        if len(st.buffer) >= self.max_buffer_pkts:
            return self._force_flush_oldest(pkt.flow_key, st, ts)
        return []

    def _force_flush_oldest(self, flow_key: FlowKey, st: _EgressStreamState, now_ts: float) -> List[bytes]:
        """Advance expected_seq past a lost/stalled gap to prevent TCP deadlock."""
        if not st.buffer:
            self._buffered_keys.discard(flow_key)
            return []
        min_seq = min(st.buffer.keys(), key=lambda s: _seq_diff(s, st.expected_seq or s))
        _, raw_u, seq_adv = st.buffer.pop(min_seq)
        st.expected_seq = (min_seq + max(seq_adv, 1)) & 0xFFFFFFFF
        st.last_progress_ts = now_ts
        self.stats["timeout_flushes"] += 1
        out = [self._emit_tagged(raw_u, st.dst_host_port)]
        out.extend(self._drain_contiguous(flow_key, st, now_ts))
        if not st.buffer:
            self._buffered_keys.discard(flow_key)
        return out

    def tick_timeouts(self, now_ts: Optional[float] = None) -> List[Tuple[FlowKey, bytes]]:
        """O(N_ooo) watchdog: chỉ duyệt các luồng trong self._buffered_keys đang thực sự giữ gói OOO."""
        if not self._buffered_keys:
            return []
        ts = time.time() if now_ts is None else float(now_ts)
        emitted: List[Tuple[FlowKey, bytes]] = []
        for fk in list(self._buffered_keys):
            st = self.streams.get(fk)
            if st is None or not st.buffer:
                self._buffered_keys.discard(fk)
                continue
            oldest_ts = min(v[0] for v in st.buffer.values())
            if (ts - oldest_ts) >= self.reorder_timeout_sec:
                while st.buffer:
                    oldest_inner = min(v[0] for v in st.buffer.values())
                    if (ts - oldest_inner) < self.reorder_timeout_sec and st.expected_seq not in st.buffer:
                        break
                    for frame_out in self._force_flush_oldest(fk, st, ts):
                        emitted.append((fk, frame_out))
        return emitted
