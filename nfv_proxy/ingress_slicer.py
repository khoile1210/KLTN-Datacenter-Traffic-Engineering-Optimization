"""
Ingress Flowcell Slicer (WP07):
Splits steered Elephant streams along 64KB Flowcell boundaries (Presto SIGCOMM 2015) across parallel uplinks
using Weighted Deficit Round-Robin (WDRR) driven by GAT+PPO path weights and 802.1Q in_port isolation.
"""

import time
from typing import Dict, List, Optional, Tuple
from .flowcell_protocol import INGRESS_VLAN_BASE, ParsedPacket, inject_vlan_tag

FlowKey = Tuple[str, str, int, int, int]


class _IngressFlowState:
    __slots__ = (
        "uplink_ports",
        "weights",
        "branch_vids",
        "pair_key",
        "deficits",
        "rr_cursor",
        "current_port",
        "bytes_in_cell",
        "cell_seq",
        "total_bytes",
        "last_seen_ts",
    )

    def __init__(
        self,
        uplink_weights: Dict[int, float],
        initial_port: Optional[int] = None,
        now_ts: Optional[float] = None,
        branch_vids: Optional[Dict[int, int]] = None,
        pair_key: Optional[Tuple[int, int]] = None,
    ):
        valid = {int(p): max(float(w), 0.0) for p, w in uplink_weights.items() if int(p) > 0}
        if not valid:
            valid = {1: 0.5, 2: 0.5}
        tot = sum(valid.values())
        if tot <= 0:
            n = len(valid)
            valid = {p: 1.0 / n for p in valid}
        else:
            valid = {p: w / tot for p, w in valid.items()}

        self.uplink_ports: List[int] = sorted(valid.keys())
        self.weights: Dict[int, float] = valid
        self.branch_vids: Dict[int, int] = (
            {int(p): int(v) for p, v in branch_vids.items() if int(p) > 0 and int(v) > 0}
            if branch_vids else {}
        )
        self.pair_key: Optional[Tuple[int, int]] = pair_key
        if initial_port is not None and int(initial_port) in valid:
            init_p = int(initial_port)
        else:
            init_p = max(self.uplink_ports, key=lambda p: valid[p])
        self.current_port: int = init_p
        # Khởi tạo deficit lệch pha sau cell #1 để cell #2 xoay mượt sang các Core còn lại (2, 3, 4+ Cores)
        self.deficits: Dict[int, float] = {p: valid[p] for p in self.uplink_ports}
        self.deficits[init_p] -= 1.0
        self.rr_cursor: int = 0
        self.bytes_in_cell: int = 0
        self.cell_seq: int = 0
        self.total_bytes: int = 0
        self.last_seen_ts: float = time.time() if now_ts is None else float(now_ts)

    def update_weights(
        self,
        uplink_weights: Dict[int, float],
        now_ts: Optional[float] = None,
        branch_vids: Optional[Dict[int, int]] = None,
        pair_key: Optional[Tuple[int, int]] = None,
    ):
        valid = {int(p): max(float(w), 0.0) for p, w in uplink_weights.items() if int(p) > 0}
        if not valid:
            return
        tot = sum(valid.values())
        if tot <= 0:
            n = len(valid)
            valid = {p: 1.0 / n for p in valid}
        else:
            valid = {p: w / tot for p, w in valid.items()}
        self.uplink_ports = sorted(valid.keys())
        self.weights = valid
        if branch_vids:
            self.branch_vids = {int(p): int(v) for p, v in branch_vids.items() if int(p) > 0 and int(v) > 0}
        if pair_key is not None:
            self.pair_key = pair_key
        for p in self.uplink_ports:
            self.deficits.setdefault(p, 0.0)
        self.last_seen_ts = time.time() if now_ts is None else float(now_ts)

    def pick_port_for_cell_boundary(self) -> int:
        """Select next uplink port via Smooth Weighted Deficit Round-Robin (SWRR) at 64KB Flowcell transitions."""
        for p in self.uplink_ports:
            self.deficits[p] = self.deficits.get(p, 0.0) + self.weights[p]
        best_port = max(self.uplink_ports, key=lambda p: self.deficits[p])
        self.deficits[best_port] -= 1.0
        self.current_port = best_port
        self.cell_seq += 1
        return best_port


class IngressFlowcellSlicer:
    """Maintains per-flow 64KB Flowcell state and emits VLAN-tagged Ethernet frames toward OVS uplinks."""

    def __init__(self, cell_size_bytes: int = 65536, default_uplink_weights: Optional[Dict[int, float]] = None):
        self.cell_size_bytes = int(cell_size_bytes)
        self.default_uplink_weights = default_uplink_weights or {1: 0.5, 2: 0.5}
        self.flow_states: Dict[FlowKey, _IngressFlowState] = {}
        self.global_init_deficits: Dict[int, float] = {}
        # TTS #11: Thống kê byte thực tế theo cặp (src_dpid, dst_dpid) cho ProactiveWindowOnlineFT est_demand_mbps
        self.pair_bytes_sliced: Dict[Tuple[int, int], int] = {}
        self.stats = {
            "packets_sliced": 0,
            "cells_completed": 0,
            "bytes_sliced": 0,
            "flows_evicted_ttl": 0,
        }

    def _pick_cross_flow_initial_port(self, uplink_weights: Dict[int, float]) -> int:
        """Phân phối cell #1 của các luồng mới theo SWRR toàn cục (tổng quát hóa cho 2, 3, 4+ Core)."""
        valid = {int(p): max(float(w), 0.0) for p, w in uplink_weights.items() if int(p) > 0}
        if not valid:
            valid = {1: 0.5, 2: 0.5}
        tot = sum(valid.values())
        norm_w = {p: (w / tot if tot > 0 else 1.0 / len(valid)) for p, w in valid.items()}
        ports = sorted(norm_w.keys())
        for p in ports:
            self.global_init_deficits[p] = self.global_init_deficits.get(p, 0.0) + norm_w[p]
        best_p = max(ports, key=lambda p: self.global_init_deficits[p])
        self.global_init_deficits[best_p] -= 1.0
        return best_p

    def upsert_flow_weights(
        self,
        flow_key: FlowKey,
        uplink_weights: Dict[int, float],
        now_ts: Optional[float] = None,
        branch_vids: Optional[Dict[int, int]] = None,
        pair_key: Optional[Tuple[int, int]] = None,
    ):
        ts = time.time() if now_ts is None else float(now_ts)
        state = self.flow_states.get(flow_key)
        if state is None:
            init_p = self._pick_cross_flow_initial_port(uplink_weights)
            self.flow_states[flow_key] = _IngressFlowState(
                uplink_weights,
                initial_port=init_p,
                now_ts=ts,
                branch_vids=branch_vids,
                pair_key=pair_key,
            )
        else:
            state.update_weights(uplink_weights, now_ts=ts, branch_vids=branch_vids, pair_key=pair_key)

    def remove_flow(self, flow_key: FlowKey):
        self.flow_states.pop(flow_key, None)

    def evict_idle_flows(self, idle_ttl_sec: float = 65.0, now_ts: Optional[float] = None) -> int:
        """Dọn dẹp các luồng Ingress hết hạn idle_ttl_sec để chống rò rỉ RAM."""
        ts = time.time() if now_ts is None else float(now_ts)
        ttl = max(float(idle_ttl_sec), 1.0)
        stale = [fk for fk, st in self.flow_states.items() if (ts - st.last_seen_ts) >= ttl]
        for fk in stale:
            self.flow_states.pop(fk, None)
        if stale:
            self.stats["flows_evicted_ttl"] += len(stale)
        return len(stale)

    def process_packet(
        self, pkt: ParsedPacket, now_ts: Optional[float] = None
    ) -> Optional[Tuple[bytes, int]]:
        """
        Tag an incoming frame with VLAN (1000 + target_uplink_port) for anti-loop Priority 1010 forwarding.
        Returns (tagged_frame, chosen_uplink_port).
        """
        ts = time.time() if now_ts is None else float(now_ts)
        state = self.flow_states.get(pkt.flow_key)
        if state is None:
            init_p = self._pick_cross_flow_initial_port(self.default_uplink_weights)
            state = _IngressFlowState(self.default_uplink_weights, initial_port=init_p, now_ts=ts)
            self.flow_states[pkt.flow_key] = state
        state.last_seen_ts = ts

        frame_len = len(pkt.untagged_frame)
        if state.bytes_in_cell >= self.cell_size_bytes:
            state.bytes_in_cell = 0
            state.pick_port_for_cell_boundary()
            self.stats["cells_completed"] += 1

        chosen_port = state.current_port
        state.bytes_in_cell += frame_len
        state.total_bytes += frame_len
        self.stats["packets_sliced"] += 1
        self.stats["bytes_sliced"] += frame_len
        if state.pair_key is not None:
            self.pair_bytes_sliced[state.pair_key] = self.pair_bytes_sliced.get(state.pair_key, 0) + frame_len

        # TTS #6: Nếu có Fabric VLAN Path-ID (0xC00..0xFFF), gắn VID đó cùng PCP = chosen_port
        fabric_vid = state.branch_vids.get(chosen_port) if state.branch_vids else None
        if fabric_vid is not None and fabric_vid >= 0xC00:
            tagged_frame = inject_vlan_tag(pkt.untagged_frame, fabric_vid, pcp=chosen_port)
        else:
            tagged_frame = inject_vlan_tag(pkt.untagged_frame, INGRESS_VLAN_BASE + chosen_port)
        return tagged_frame, chosen_port
