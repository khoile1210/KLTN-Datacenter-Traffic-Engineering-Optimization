"""
Egress Sliding Window TCP Reassembler (WP07):
Reorders out-of-order multipath TCP packets before delivering to the destination host
so the receiver TCP stack observes 0 spurious 3-DupACK events and preserves max cwnd.
"""

import time
from typing import Dict, List, Optional, Tuple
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
        # tcp_seq -> (arrival_ts, untagged_frame, payload_len)
        self.buffer: Dict[int, Tuple[float, bytes, int]] = {}
        self.last_progress_ts = now_ts


class EgressSlidingReassembler:
    """Per-flow TCP sequence sliding reorder buffer with bounded timeout watchdog."""

    def __init__(self, reorder_timeout_sec: float = 0.004, max_buffer_pkts: int = 128):
        self.reorder_timeout_sec = float(reorder_timeout_sec)
        self.max_buffer_pkts = int(max_buffer_pkts)
        self.flow_routes: Dict[FlowKey, int] = {}
        self.streams: Dict[FlowKey, _EgressStreamState] = {}
        self.stats = {
            "packets_in_order": 0,
            "packets_reordered": 0,
            "packets_buffered": 0,
            "timeout_flushes": 0,
        }

    def register_flow(self, flow_key: FlowKey, dst_host_port: int):
        self.flow_routes[flow_key] = int(dst_host_port)
        st = self.streams.get(flow_key)
        if st is not None:
            st.dst_host_port = int(dst_host_port)

    def remove_flow(self, flow_key: FlowKey):
        self.flow_routes.pop(flow_key, None)
        self.streams.pop(flow_key, None)

    def _emit_tagged(self, untagged_frame: bytes, dst_host_port: int) -> bytes:
        return inject_vlan_tag(untagged_frame, EGRESS_VLAN_BASE + int(dst_host_port))

    def _drain_contiguous(self, st: _EgressStreamState, now_ts: float) -> List[bytes]:
        out: List[bytes] = []
        while st.expected_seq in st.buffer:
            _, raw_u, plen = st.buffer.pop(st.expected_seq)
            st.expected_seq = (st.expected_seq + max(plen, 1)) & 0xFFFFFFFF
            st.last_progress_ts = now_ts
            self.stats["packets_reordered"] += 1
            out.append(self._emit_tagged(raw_u, st.dst_host_port))
        return out

    def process_packet(self, pkt: ParsedPacket, now_ts: Optional[float] = None) -> List[bytes]:
        """Process an arrived packet from uplink and return zero or more VLAN-tagged egress frames."""
        ts = time.time() if now_ts is None else now_ts
        dst_host_port = self.flow_routes.get(pkt.flow_key, 0)
        if dst_host_port <= 0:
            return []

        # Non-TCP or zero-payload TCP control frames (SYN/ACK/FIN/RST) pass immediately
        if pkt.proto != IPPROTO_TCP or pkt.payload_len == 0 or (pkt.tcp_flags & (TCP_SYN | TCP_RST | TCP_FIN)):
            return [self._emit_tagged(pkt.untagged_frame, dst_host_port)]

        st = self.streams.get(pkt.flow_key)
        if st is None:
            st = _EgressStreamState(dst_host_port=dst_host_port, now_ts=ts)
            self.streams[pkt.flow_key] = st

        seq = pkt.tcp_seq
        plen = pkt.payload_len

        # Mid-flow handover anchor: first segment passing through Egress Proxy sets expected_seq
        if st.expected_seq is None:
            st.expected_seq = (seq + plen) & 0xFFFFFFFF
            st.last_progress_ts = ts
            self.stats["packets_in_order"] += 1
            return [self._emit_tagged(pkt.untagged_frame, st.dst_host_port)]

        diff = _seq_diff(seq, st.expected_seq)
        if diff == 0:
            st.expected_seq = (seq + plen) & 0xFFFFFFFF
            st.last_progress_ts = ts
            self.stats["packets_in_order"] += 1
            out = [self._emit_tagged(pkt.untagged_frame, st.dst_host_port)]
            if st.buffer:
                out.extend(self._drain_contiguous(st, ts))
            return out

        # Retransmission or overlapping older segment (< expected_seq) -> pass immediately
        if diff < 0:
            return [self._emit_tagged(pkt.untagged_frame, st.dst_host_port)]

        # Future out-of-order segment -> hold briefly until missing segment arrives or timeout triggers
        if seq not in st.buffer:
            st.buffer[seq] = (ts, pkt.untagged_frame, plen)
            self.stats["packets_buffered"] += 1

        if len(st.buffer) >= self.max_buffer_pkts:
            return self._force_flush_oldest(st, ts)
        return []

    def _force_flush_oldest(self, st: _EgressStreamState, now_ts: float) -> List[bytes]:
        """Advance expected_seq past a lost/stalled gap to prevent TCP deadlock."""
        if not st.buffer:
            return []
        min_seq = min(st.buffer.keys(), key=lambda s: _seq_diff(s, st.expected_seq or s))
        _, raw_u, plen = st.buffer.pop(min_seq)
        st.expected_seq = (min_seq + max(plen, 1)) & 0xFFFFFFFF
        st.last_progress_ts = now_ts
        self.stats["timeout_flushes"] += 1
        out = [self._emit_tagged(raw_u, st.dst_host_port)]
        out.extend(self._drain_contiguous(st, now_ts))
        return out

    def tick_timeouts(self, now_ts: Optional[float] = None) -> List[Tuple[FlowKey, bytes]]:
        """Flush any buffered out-of-order frames whose watchdog timer exceeded reorder_timeout_sec."""
        ts = time.time() if now_ts is None else now_ts
        emitted: List[Tuple[FlowKey, bytes]] = []
        for fk, st in list(self.streams.items()):
            if not st.buffer:
                continue
            oldest_ts = min(v[0] for v in st.buffer.values())
            if (ts - oldest_ts) >= self.reorder_timeout_sec:
                while st.buffer:
                    oldest_inner = min(v[0] for v in st.buffer.values())
                    if (ts - oldest_inner) < self.reorder_timeout_sec and st.expected_seq not in st.buffer:
                        break
                    for frame_out in self._force_flush_oldest(st, ts):
                        emitted.append((fk, frame_out))
        return emitted
