#!/usr/bin/env python3
"""
Môi trường mô phỏng Clos DCN thuần Python/NumPy (DCNGymEnv - WP06).

Đọc trực tiếp cấu hình từ controller/topology_config.json và controller/traffic_config.json.
Hỗ trợ Domain Randomization (biến thiên quy mô topo Clos, dung lượng liên kết, lỗi đứt link,
và dịch chuyển workload SIGCOMM/Incast) giúp mô hình GAT+PPO đạt khả năng Zero-Shot
Topology Generalization trước khi triển khai trên Containernet.
"""

from collections import deque
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from ml_engine.routing.reward_functions import (
    R4RewardState,
    compute_candidate_convex_cost,
    compute_multi_objective_reward,
    compute_path_pressure,
    compute_r4_cmdp_regret_reward,
    compute_r5_congestion_balance_reward,
    jains_fairness_index,
)


def _default_repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DCNGymEnv:
    """
    Môi trường bước thời gian (Step-based DCN Fabric Simulator) tương thích API Gym/Gymnasium
    (.reset(), .step(action)) không phụ thuộc thư viện ngoài nặng.
    """

    def __init__(
        self,
        topology_config_path: Optional[str] = None,
        traffic_config_path: Optional[str] = None,
        max_steps_per_episode: int = 40,
        domain_randomization: bool = True,
        seed: int = 42,
        reward_mode: str = "r0",
        r4_state: Optional[R4RewardState] = None,
        gamma: float = 0.70,
        u0: float = 0.75,
        beta: float = 4.0,
        kappa: float = 4.0,
    ):
        repo_root = _default_repo_root()
        self.topology_config_path = topology_config_path or os.path.join(
            repo_root, "controller", "topology_config.json"
        )
        self.traffic_config_path = traffic_config_path or os.path.join(
            repo_root, "controller", "traffic_config.json"
        )
        self.max_steps_per_episode = int(max_steps_per_episode)
        self.domain_randomization = bool(domain_randomization)
        self.rng = np.random.default_rng(seed)
        self.reward_mode = str(reward_mode).strip().lower()
        self.r4_state = r4_state if r4_state is not None else R4RewardState()
        self.gamma = float(gamma)
        self.u0 = float(u0)
        self.beta = float(beta)
        self.kappa = float(kappa)

        self.topo_cfg = self._load_json(self.topology_config_path)
        self.traffic_cfg = self._load_json(self.traffic_config_path)

        # Trạng thái topo hiện tại của episode
        self.node_names: List[str] = []
        self.name_to_idx: Dict[str, int] = {}
        self.node_tiers: List[float] = []  # 0.2=Access, 0.6=Agg, 1.0=Core
        self.access_indices: List[int] = []

        # Danh sách cạnh có hướng Switch <-> Switch
        self.edge_src: List[int] = []
        self.edge_dst: List[int] = []
        self.edge_cap_mbps: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_bg_mbps: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_ele_mbps: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_drops: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_errors: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_queue_norm: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_ecn_norm: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_q_bias: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_ecn_bias: np.ndarray = np.zeros(0, dtype=np.float32)
        self.edge_dead_mask: np.ndarray = np.zeros(0, dtype=bool)
        self.adj_out: Dict[int, List[Tuple[int, int]]] = {}  # u -> [(v, edge_idx), ...]

        self.step_count = 0
        self.scenario_type = "asymmetric_collision"
        self.live_sparse_mode = False
        self.current_demand: Dict = {}
        self.total_delivered_mbps = 0.0
        self.total_offered_mbps = 0.0

        self.reset(seed=seed)

    @staticmethod
    def _load_json(path: str) -> dict:
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _build_canonical_clos_topology(self):
        """Dựng đúng topo 3 tầng Spine-Leaf 14 switch từ topology_config.json."""
        sw_cfg = self.topo_cfg.get("switches", {})
        c_cfg = sw_cfg.get("core", {"count": 2, "prefix": "c"})
        ag_cfg = sw_cfg.get("aggregation", {"count": 4, "prefix": "ag"})
        a_cfg = sw_cfg.get("access", {"count": 8, "prefix": "a"})

        core_names = [f"{c_cfg.get('prefix', 'c')}{i}" for i in range(1, int(c_cfg.get("count", 2)) + 1)]
        agg_names = [f"{ag_cfg.get('prefix', 'ag')}{i}" for i in range(1, int(ag_cfg.get("count", 4)) + 1)]
        acc_names = [f"{a_cfg.get('prefix', 'a')}{i}" for i in range(1, int(a_cfg.get("count", 8)) + 1)]

        all_names = sorted(acc_names + agg_names + core_names)
        links_bw = self.topo_cfg.get("links", {}).get("bandwidth_mbps", {})
        bw_c_ag = float(links_bw.get("core_agg", 20.0))
        bw_ag_a = float(links_bw.get("agg_access", 15.0))

        # Kiểm tra cấu trúc cluster (nếu có)
        clusters = self.topo_cfg.get("clusters", {})
        edges_spec: List[Tuple[str, str, float]] = []

        # Core <-> Aggregation (Full bipartite)
        for c_sw in core_names:
            for ag_sw in agg_names:
                edges_spec.append((c_sw, ag_sw, bw_c_ag))
                edges_spec.append((ag_sw, c_sw, bw_c_ag))

        if clusters.get("enabled", False):
            mapped_acc = set()
            for key, cl in clusters.items():
                if not isinstance(cl, dict) or "aggregation_switches" not in cl:
                    continue
                cl_aggs = [s for s in cl.get("aggregation_switches", []) if s in agg_names]
                cl_accs = [s for s in cl.get("access_switches", []) if s in acc_names]
                for ag_sw in cl_aggs:
                    for a_sw in cl_accs:
                        edges_spec.append((ag_sw, a_sw, bw_ag_a))
                        edges_spec.append((a_sw, ag_sw, bw_ag_a))
                        mapped_acc.add(a_sw)
            # Dự phòng nếu có access ngoài cluster
            for a_sw in acc_names:
                if a_sw not in mapped_acc:
                    for ag_sw in agg_names:
                        edges_spec.append((ag_sw, a_sw, bw_ag_a))
                        edges_spec.append((a_sw, ag_sw, bw_ag_a))
        else:
            half = max(len(agg_names) // 2, 1)
            for idx, a_sw in enumerate(acc_names):
                pod_aggs = agg_names[:half] if idx < len(acc_names) // 2 else agg_names[half:]
                for ag_sw in pod_aggs:
                    edges_spec.append((ag_sw, a_sw, bw_ag_a))
                    edges_spec.append((a_sw, ag_sw, bw_ag_a))

        self._finalize_graph(all_names, acc_names, agg_names, core_names, edges_spec)

    def _build_randomized_clos_topology(self):
        """
        Sinh biến thể Clos ngẫu nhiên phục vụ Domain Randomization (chống quá khớp số switch/uplink).
        """
        n_cores = int(self.rng.integers(2, 5))          # 2..4 Spine/Core
        n_clusters = int(self.rng.integers(2, 4))       # 2..3 Pods/Clusters
        ag_per_cl = int(self.rng.integers(2, 5))        # 2..4 Agg/Cluster (phủ đầy đủ K in {2, 3, 4})
        a_per_cl = int(self.rng.integers(2, 5))         # 2..4 Access/Cluster

        core_names = [f"c{i}" for i in range(1, n_cores + 1)]
        agg_names = [f"ag{i}" for i in range(1, n_clusters * ag_per_cl + 1)]
        acc_names = [f"a{i}" for i in range(1, n_clusters * a_per_cl + 1)]
        all_names = sorted(acc_names + agg_names + core_names)

        bw_c_ag = float(self.rng.choice([15.0, 20.0, 25.0, 40.0]))
        bw_ag_a = float(self.rng.choice([10.0, 15.0, 20.0]))

        edges_spec: List[Tuple[str, str, float]] = []
        # Optional simulated link failure (drop at most 1 core-agg pair if n_cores >= 3 or 15% chance)
        fail_pair = None
        if n_cores >= 2 and self.rng.random() < 0.25:
            fail_pair = (core_names[int(self.rng.integers(0, n_cores))], agg_names[int(self.rng.integers(0, len(agg_names)))])

        for c_sw in core_names:
            for ag_sw in agg_names:
                if fail_pair == (c_sw, ag_sw):
                    continue
                cap = bw_c_ag * float(self.rng.uniform(0.9, 1.1))
                edges_spec.append((c_sw, ag_sw, cap))
                edges_spec.append((ag_sw, c_sw, cap))

        for cl in range(n_clusters):
            cl_aggs = agg_names[cl * ag_per_cl:(cl + 1) * ag_per_cl]
            cl_accs = acc_names[cl * a_per_cl:(cl + 1) * a_per_cl]
            for ag_sw in cl_aggs:
                for a_sw in cl_accs:
                    edges_spec.append((ag_sw, a_sw, bw_ag_a))
                    edges_spec.append((a_sw, ag_sw, bw_ag_a))

        self._finalize_graph(all_names, acc_names, agg_names, core_names, edges_spec)

    def _finalize_graph(
        self,
        all_names: List[str],
        acc_names: List[str],
        agg_names: List[str],
        core_names: List[str],
        edges_spec: List[Tuple[str, str, float]],
    ):
        self.node_names = all_names
        self.name_to_idx = {n: i for i, n in enumerate(all_names)}

        acc_set, agg_set, core_set = set(acc_names), set(agg_names), set(core_names)
        self.node_tiers = []
        self.access_indices = []
        for idx, n in enumerate(all_names):
            if n in core_set:
                self.node_tiers.append(1.0)
            elif n in agg_set:
                self.node_tiers.append(0.6)
            else:
                self.node_tiers.append(0.2)
                self.access_indices.append(idx)

        self.edge_src = []
        self.edge_dst = []
        caps = []
        self.adj_out = {i: [] for i in range(len(all_names))}

        for e_idx, (u_name, v_name, cap) in enumerate(edges_spec):
            u, v = self.name_to_idx[u_name], self.name_to_idx[v_name]
            self.edge_src.append(u)
            self.edge_dst.append(v)
            caps.append(float(cap))
            self.adj_out[u].append((v, e_idx))

        # Sắp xếp adj_out theo tên nút đích để thứ tự uplink port luôn tất định
        for u in self.adj_out:
            self.adj_out[u].sort(key=lambda item: self.node_names[item[0]])

        num_e = len(self.edge_src)
        self.edge_cap_mbps = np.array(caps, dtype=np.float32)
        self.base_edge_cap_mbps = self.edge_cap_mbps.copy()
        self.edge_bg_mbps = np.zeros(num_e, dtype=np.float32)
        self.edge_ele_mbps = np.zeros(num_e, dtype=np.float32)
        self.edge_drops = np.zeros(num_e, dtype=np.float32)
        self.edge_errors = np.zeros(num_e, dtype=np.float32)
        self.edge_queue_norm = np.zeros(num_e, dtype=np.float32)
        self.edge_ecn_norm = np.zeros(num_e, dtype=np.float32)
        self.edge_q_bias = np.zeros(num_e, dtype=np.float32)
        self.edge_ecn_bias = np.zeros(num_e, dtype=np.float32)
        self.edge_dead_mask = np.zeros(num_e, dtype=bool)

    def _simulate_queue_and_ecn(
        self,
        raw_utils: np.ndarray,
        added_utils: Optional[np.ndarray] = None,
        stochastic: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mô phỏng queue_norm (Kleinrock fluid quadratic + microburst q_bias) và ecn_norm
        (RFC 8257 K=30KB/75KB=0.40) đồng bộ với thang chuẩn hóa trong management_plane.py.
        """
        u = np.asarray(raw_utils, dtype=np.float32)
        q = np.zeros_like(u)
        mid = (u >= 0.72) & (u < 1.0)
        high = u >= 1.0
        if np.any(mid):
            noise_q = self.rng.uniform(0.92, 1.08, size=int(np.sum(mid))).astype(np.float32) if stochastic else 1.0
            q[mid] = np.clip(((u[mid] - 0.72) / 0.28) ** 1.8 * noise_q, 0.0, 1.0)
        if np.any(high):
            q[high] = np.clip(0.82 + (u[high] - 1.0) * 1.8, 0.0, 1.0)

        if self.edge_q_bias.shape == u.shape:
            add_u = np.asarray(added_utils, dtype=np.float32) if added_utils is not None else np.zeros_like(u)
            q_micro = np.clip(self.edge_q_bias * (1.0 + 0.6 * np.maximum(add_u, 0.0)), 0.0, 1.0)
            q = np.maximum(q, q_micro)

        noise_e = self.rng.uniform(0.96, 1.04, size=u.shape).astype(np.float32) if stochastic else 1.0
        ecn = np.clip(np.maximum(0.0, (q - 0.40) / 0.60) * noise_e, 0.0, 1.0)
        if self.edge_ecn_bias.shape == u.shape:
            add_u = np.asarray(added_utils, dtype=np.float32) if added_utils is not None else np.zeros_like(u)
            ecn_micro = np.clip(self.edge_ecn_bias * (1.0 + 0.5 * np.maximum(add_u, 0.0)), 0.0, 1.0)
            ecn = np.maximum(ecn, ecn_micro)
        return q.astype(np.float32), ecn.astype(np.float32)

    def _compute_raw_utils(self, ele_mbps: Optional[np.ndarray] = None) -> np.ndarray:
        """Tính tỷ lệ sử dụng cạnh an toàn khi có link đứt (cap==0 -> util=1.0)."""
        ele = self.edge_ele_mbps if ele_mbps is None else ele_mbps
        dead = self.edge_dead_mask | (self.edge_cap_mbps <= 1e-6)
        safe_cap = np.where(dead, 1.0, self.edge_cap_mbps)
        raw_u = (self.edge_bg_mbps + ele) / safe_cap
        if np.any(dead):
            raw_u = np.where(dead, 1.0, raw_u)
        return raw_u.astype(np.float32)

    def _inject_plane_congestion(self, mode: str = "collision"):
        """
        Tạo bất đối xứng rõ rệt ở cấp mặt phẳng nhánh (1 Core hoặc 1 Agg trên mỗi Pod)
        để 2..4 nhánh ứng viên thực sự khác nhau về util / free_bw / queue / ECN / dead-link.
        """
        core_nodes = [i for i, t in enumerate(self.node_tiers) if t >= 0.90]
        agg_nodes = [i for i, t in enumerate(self.node_tiers) if 0.45 <= t < 0.90]
        hot_cores = [int(self.rng.choice(core_nodes))] if core_nodes else []
        # Chọn tối đa 1 Agg/Pod để luôn đảm bảo còn ít nhất 1 nhánh sống cho mọi Access switch
        hot_aggs = []
        if agg_nodes:
            # Gom Agg theo Access lân cận để chỉ chọn 1 Agg nóng trong mỗi cụm
            seen_acc = set()
            shuffled_aggs = list(agg_nodes)
            self.rng.shuffle(shuffled_aggs)
            for ag in shuffled_aggs:
                nbr_accs = {v for v, _ in self.adj_out.get(ag, []) if self.node_tiers[v] < 0.4}
                if not (nbr_accs & seen_acc):
                    hot_aggs.append(ag)
                    seen_acc.update(nbr_accs)

        target_edges = []
        for e_idx, (u, v) in enumerate(zip(self.edge_src, self.edge_dst)):
            u_tier, v_tier = self.node_tiers[u], self.node_tiers[v]
            if (u in hot_cores or v in hot_cores) or (u_tier < 0.4 and v in hot_aggs) or (v_tier < 0.4 and u in hot_aggs):
                target_edges.append(e_idx)

        if not target_edges:
            return

        if mode == "dead_link":
            # Chỉ đánh đứt các cạnh nối tới 1 Agg nóng trên mỗi Pod (bảo đảm mỗi Access luôn còn >= 1 uplink sống)
            dead_candidates = [
                e_idx for e_idx, (u, v) in enumerate(zip(self.edge_src, self.edge_dst))
                if (self.node_tiers[u] < 0.4 and v in hot_aggs) or (self.node_tiers[v] < 0.4 and u in hot_aggs)
            ]
            if not dead_candidates:
                dead_candidates = target_edges
            for ei in dead_candidates:
                self.edge_dead_mask[ei] = True
                self.edge_cap_mbps[ei] = 0.0
                self.edge_bg_mbps[ei] = 0.0
                self.edge_ele_mbps[ei] = 0.0
                self.edge_drops[ei] = 100.0
                self.edge_queue_norm[ei] = 1.0
                self.edge_ecn_norm[ei] = 1.0
                self.edge_q_bias[ei] = 1.0
                self.edge_ecn_bias[ei] = 1.0
            return

        # Chọn ngẫu nhiên 70% số cạnh trên mặt phẳng đó để vẫn có đa dạng chặng 1/2/3
        n_pick = max(1, int(round(0.70 * len(target_edges))))
        chosen = self.rng.choice(target_edges, size=n_pick, replace=False)

        if mode == "collision":
            severe = bool(self.rng.random() < 0.45)
            for e_idx in chosen:
                ei = int(e_idx)
                if self.edge_dead_mask[ei]:
                    continue
                boost = float(self.rng.uniform(0.72, 0.90)) if severe else float(self.rng.uniform(0.45, 0.72))
                self.edge_ele_mbps[ei] = max(self.edge_ele_mbps[ei], boost * self.edge_cap_mbps[ei])
                if severe:
                    self.edge_drops[ei] = max(self.edge_drops[ei], float(self.rng.uniform(5.0, 25.0)))
        elif mode == "degradation":
            # 50% giữ cùng mức util trên cả 2 nhánh (ép model đọc free_bw/cap_norm), 50% thêm tải nhẹ
            equal_util_mode = bool(self.rng.random() < 0.55)
            for e_idx in chosen:
                ei = int(e_idx)
                if self.edge_dead_mask[ei]:
                    continue
                scale_cap = float(self.rng.uniform(0.35, 0.55))
                new_cap = max(self.edge_cap_mbps[ei] * scale_cap, 4.5)
                self.edge_cap_mbps[ei] = new_cap
                if equal_util_mode:
                    u_eq = float(self.rng.uniform(0.22, 0.38))
                    self.edge_bg_mbps[ei] = u_eq * new_cap
                    self.edge_ele_mbps[ei] = 0.0
                else:
                    self.edge_ele_mbps[ei] = max(self.edge_ele_mbps[ei], float(self.rng.uniform(0.25, 0.45)) * new_cap)
            if equal_util_mode:
                # Đồng bộ util nền của các nhánh không suy giảm quanh mức ~0.28 để chênh lệch thuần do capacity/free_bw
                u_ref = float(self.rng.uniform(0.24, 0.34))
                for ei in range(len(self.edge_src)):
                    if not self.edge_dead_mask[ei]:
                        self.edge_bg_mbps[ei] = u_ref * self.edge_cap_mbps[ei]
                        self.edge_ele_mbps[ei] = 0.0
        elif mode == "microburst":
            for e_idx in chosen:
                ei = int(e_idx)
                if self.edge_dead_mask[ei]:
                    continue
                self.edge_q_bias[ei] = float(self.rng.uniform(0.50, 0.92))
                self.edge_ecn_bias[ei] = float(self.rng.uniform(0.38, 0.85))
        elif mode == "live_sparse":
            burst_q = bool(self.rng.random() < 0.40)
            for e_idx in chosen:
                ei = int(e_idx)
                if self.edge_dead_mask[ei]:
                    continue
                boost = float(self.rng.uniform(0.25, 0.85))
                self.edge_ele_mbps[ei] = max(self.edge_ele_mbps[ei], boost * self.edge_cap_mbps[ei])
                if burst_q:
                    self.edge_q_bias[ei] = float(self.rng.uniform(0.40, 0.85))
                    self.edge_ecn_bias[ei] = float(self.rng.uniform(0.20, 0.70))

    def _inject_background_asymmetric_load(self, reset_full: bool = False):
        """
        Tạo hỗn hợp 6 kịch bản thực chiến trong Clos DCN (WP06 v3):
          1. asymmetric_collision   (28%): Tải nền bất đối xứng kéo dài (gồm cả biên khắc nghiệt 85-98%)
          2. link_degradation       (20%): Suy giảm băng thông vật lý 35-55% (gồm cả trường hợp đồng util)
          3. microburst_queue       (16%): Util vừa phải nhưng phình queue/ECN cục bộ
          4. dead_link_failover     (12%): Đứt dây vật lý chuẩn PORT_STATUS_EVENT (u=1, cap=0, q=1, ecn=1)
          5. live_sparse_microburst (14%): Khớp Containernet (90%+ link rỗi 0.5-2%, chỉ 1 nhánh burst)
          6. balanced_light         (10%): Toàn mạng thoáng cân bằng giữ thói quen 50/50
        """
        num_e = len(self.edge_src)
        if reset_full:
            self.edge_q_bias = np.zeros(num_e, dtype=np.float32)
            self.edge_ecn_bias = np.zeros(num_e, dtype=np.float32)
            self.edge_dead_mask = np.zeros(num_e, dtype=bool)
            self.live_sparse_mode = False
            r_sc = float(self.rng.random())
            if r_sc < 0.28:
                self.scenario_type = "asymmetric_collision"
            elif r_sc < 0.48:
                self.scenario_type = "link_degradation"
            elif r_sc < 0.64:
                self.scenario_type = "microburst_queue"
            elif r_sc < 0.76:
                self.scenario_type = "dead_link_failover"
            elif r_sc < 0.90:
                self.scenario_type = "live_sparse_microburst"
            else:
                self.scenario_type = "balanced_light"

            if self.scenario_type == "live_sparse_microburst":
                self.live_sparse_mode = True
                base_util = self.rng.uniform(0.004, 0.020, size=num_e)
                self.edge_bg_mbps = (base_util * self.edge_cap_mbps).astype(np.float32)
                self._inject_plane_congestion("live_sparse")
            else:
                base_util = self.rng.uniform(0.06, 0.18, size=num_e)
                self.edge_bg_mbps = (base_util * self.edge_cap_mbps).astype(np.float32)

                if self.scenario_type == "asymmetric_collision":
                    self._inject_plane_congestion("collision")
                elif self.scenario_type == "link_degradation":
                    self._inject_plane_congestion("degradation")
                elif self.scenario_type == "microburst_queue":
                    mid_util = self.rng.uniform(0.15, 0.32, size=num_e)
                    self.edge_bg_mbps = (mid_util * self.edge_cap_mbps).astype(np.float32)
                    self._inject_plane_congestion("microburst")
                elif self.scenario_type == "dead_link_failover":
                    self._inject_plane_congestion("dead_link")
                # else: balanced_light -> giữ nguyên base_util nhẹ đều
        else:
            alive = ~self.edge_dead_mask
            decay = 0.84 if self.scenario_type in ("asymmetric_collision", "link_degradation") else 0.78
            self.edge_ele_mbps[alive] *= decay
            self.edge_q_bias[alive] *= 0.86
            self.edge_ecn_bias[alive] *= 0.86
            if self.live_sparse_mode:
                delta = self.rng.normal(0.0, 0.003, size=num_e) * self.edge_cap_mbps
                self.edge_bg_mbps[alive] = np.clip(
                    0.90 * self.edge_bg_mbps[alive] + 0.10 * (0.01 * self.edge_cap_mbps[alive]) + delta[alive],
                    0.002 * self.edge_cap_mbps[alive],
                    0.04 * self.edge_cap_mbps[alive],
                ).astype(np.float32)
            else:
                delta = self.rng.normal(0.0, 0.010, size=num_e) * self.edge_cap_mbps
                self.edge_bg_mbps[alive] = np.clip(
                    0.90 * self.edge_bg_mbps[alive] + 0.10 * (0.14 * self.edge_cap_mbps[alive]) + delta[alive],
                    0.05 * self.edge_cap_mbps[alive],
                    0.32 * self.edge_cap_mbps[alive],
                ).astype(np.float32)

            if self.scenario_type == "asymmetric_collision" and self.step_count in (8, 16, 24):
                self._inject_plane_congestion("collision")
            elif self.scenario_type == "microburst_queue" and self.step_count in (8, 16, 24):
                self._inject_plane_congestion("microburst")
            elif self.scenario_type == "live_sparse_microburst" and self.step_count in (8, 16, 24):
                self._inject_plane_congestion("live_sparse")

    def _find_shortest_paths_via_uplink(
        self, src_idx: int, next_idx: int, first_edge_idx: int, dst_idx: int
    ) -> List[List[int]]:
        """Tìm các đường đi ngắn nhất Clos Valley-Free từ next_idx -> dst_idx (không quay lại src_idx)."""
        if next_idx == dst_idx:
            return [[first_edge_idx]]

        init_going_down = float(self.node_tiers[next_idx]) < float(self.node_tiers[src_idx])
        q = deque([(next_idx, [first_edge_idx], {src_idx, next_idx}, init_going_down)])
        best_len = None
        found: List[List[int]] = []

        while q:
            curr, path_edges, visited, going_down = q.popleft()
            if best_len is not None and len(path_edges) >= best_len:
                continue
            curr_tier = float(self.node_tiers[curr])
            for nxt, e_idx in self.adj_out.get(curr, []):
                if nxt in visited:
                    continue
                nxt_tier = float(self.node_tiers[nxt])
                if going_down and nxt_tier >= curr_tier:
                    continue
                next_going_down = going_down or (nxt_tier < curr_tier)
                new_path = path_edges + [e_idx]
                if nxt == dst_idx:
                    best_len = len(new_path)
                    found.append(new_path)
                elif best_len is None or len(new_path) < best_len:
                    q.append((nxt, new_path, visited | {nxt}, next_going_down))
        return found

    def _sample_elephant_demand(self) -> Dict:
        """Lấy mẫu một yêu cầu định tuyến Luồng Voi mới và danh sách candidate uplinks."""
        for _ in range(16):
            src_idx, dst_idx = self.rng.choice(self.access_indices, size=2, replace=False)
            src_idx, dst_idx = int(src_idx), int(dst_idx)

            # Các cổng uplink đi lên tầng cao hơn từ src_idx
            uplinks = [
                (nxt, e_idx)
                for nxt, e_idx in self.adj_out.get(src_idx, [])
                if self.node_tiers[nxt] > self.node_tiers[src_idx]
            ]
            if len(uplinks) < 2:
                continue

            candidate_paths: List[List[int]] = []
            valid_uplink_edges: List[int] = []
            valid_next_nodes: List[int] = []
            used_core_nodes = set()
            used_dst_agg_nodes = set()

            total_util = self._compute_raw_utils()
            drop_norm = np.clip(self.edge_drops / 100.0, 0.0, 1.0)
            dead_flags = self.edge_dead_mask | (self.edge_cap_mbps <= 1e-6)
            edge_pressures = (
                total_util
                + 0.35 * self.edge_queue_norm
                + 0.25 * self.edge_ecn_norm
                + 0.50 * drop_norm
                + np.where(dead_flags, 100.0, 0.0)
            )

            def _subpath_cost(edge_seq: List[int]) -> float:
                bot = float(max(edge_pressures[e] for e in edge_seq))
                overlap_pen_core = sum(
                    2.5 for e in edge_seq
                    if self.node_tiers[self.edge_dst[e]] >= 0.90 and self.edge_dst[e] in used_core_nodes
                )
                # Phạt đụng Aggregation đích trên nhánh Inter-Cluster (hop thứ 2 trở đi) đồng bộ với live _path_cost
                overlap_pen_agg = sum(
                    2.0 for e in edge_seq[1:-1]
                    if 0.30 <= self.node_tiers[self.edge_dst[e]] < 0.85 and self.edge_dst[e] in used_dst_agg_nodes
                )
                return bot + overlap_pen_core + overlap_pen_agg

            for nxt, first_e in uplinks:
                paths = self._find_shortest_paths_via_uplink(src_idx, nxt, first_e, dst_idx)
                if not paths:
                    continue
                # Chọn sub-path ít áp suất nhất qua uplink này tới dst_idx (đồng bộ _path_cost live)
                best_sub = min(paths, key=_subpath_cost)
                for e in best_sub:
                    if self.node_tiers[self.edge_dst[e]] >= 0.90:
                        used_core_nodes.add(self.edge_dst[e])
                for e in best_sub[1:-1]:
                    if 0.30 <= self.node_tiers[self.edge_dst[e]] < 0.85:
                        used_dst_agg_nodes.add(self.edge_dst[e])
                candidate_paths.append(best_sub)
                valid_uplink_edges.append(first_e)
                valid_next_nodes.append(nxt)

            if len(candidate_paths) >= 2:
                # Bảo đảm có ít nhất 1 nhánh ứng viên sống để học chuyển tải hợp lệ
                has_alive = any(
                    all(not dead_flags[e] for e in p) for p in candidate_paths
                )
                if not has_alive:
                    continue
                # Tốc độ luồng voi vừa phải (2.8 -> 8.5 Mbps) để balanced_light không tự rơi vào quá tải
                demand_mbps = float(self.rng.uniform(2.8, 8.5))
                return {
                    "src_node_idx": src_idx,
                    "dst_node_idx": dst_idx,
                    "demand_mbps": demand_mbps,
                    "candidate_uplink_edges": valid_uplink_edges,
                    "candidate_next_nodes": valid_next_nodes,
                    "candidate_paths": candidate_paths,
                }

        # Fallback an toàn nếu topo ngẫu nhiên hiếm gặp bị cô lập
        return self._sample_elephant_demand()

    def get_observation(self) -> Dict:
        """Xuất observation đúng schema `graph_state_gt` của management_plane.py."""
        dead = self.edge_dead_mask | (self.edge_cap_mbps <= 1e-6)
        util = self._compute_raw_utils()
        util_clip = np.where(dead, 1.0, np.clip(util, 0.0, 1.0)).astype(np.float32)
        cap_norm = np.where(dead, 0.0, np.clip(self.edge_cap_mbps / 100.0, 0.0, 1.0)).astype(np.float32)
        drop_norm = np.where(dead, 1.0, np.clip(self.edge_drops / 100.0, 0.0, 1.0)).astype(np.float32)
        err_norm = np.clip(self.edge_errors / 100.0, 0.0, 1.0).astype(np.float32)
        q_norm = np.where(dead, 1.0, np.clip(self.edge_queue_norm, 0.0, 1.0)).astype(np.float32)
        ecn_norm = np.where(dead, 1.0, np.clip(self.edge_ecn_norm, 0.0, 1.0)).astype(np.float32)

        edge_attr = np.stack([util_clip, cap_norm, drop_norm, err_norm, q_norm, ecn_norm], axis=1).astype(np.float32)

        num_n = len(self.node_names)
        node_drops = np.zeros(num_n, dtype=np.float32)
        node_load = np.zeros(num_n, dtype=np.float32)
        node_deg = np.zeros(num_n, dtype=np.float32)
        for e_idx, (u, v) in enumerate(zip(self.edge_src, self.edge_dst)):
            node_drops[u] += drop_norm[e_idx]
            node_load[u] += util_clip[e_idx]
            node_deg[u] += 1.0

        avg_node_load = node_load / np.maximum(node_deg, 1.0)
        node_feats = np.zeros((num_n, 5), dtype=np.float32)
        for i in range(num_n):
            tier = self.node_tiers[i]
            if self.live_sparse_mode:
                cpu = min(0.02 + 0.15 * avg_node_load[i], 1.0)
                ram = min(0.03 + 0.05 * avg_node_load[i], 1.0)
            else:
                cpu = min(0.12 + 0.55 * avg_node_load[i], 1.0)
                ram = min(0.18 + 0.15 * avg_node_load[i], 1.0)
            tcam = min(0.08 + 0.10 * (self.step_count / max(self.max_steps_per_episode, 1)), 1.0)
            node_feats[i] = [tier, cpu, ram, tcam, min(node_drops[i], 1.0)]

        return {
            "node_names": list(self.node_names),
            "node_features": node_feats,
            "edge_index": np.array([self.edge_src, self.edge_dst], dtype=np.int64),
            "edge_attr": edge_attr,
            "edge_attr_utilization": util_clip.astype(np.float32),
            "src_node_idx": self.current_demand["src_node_idx"],
            "dst_node_idx": self.current_demand["dst_node_idx"],
            "demand_mbps": self.current_demand["demand_mbps"],
            "candidate_uplink_edges": list(self.current_demand["candidate_uplink_edges"]),
            "candidate_next_nodes": list(self.current_demand["candidate_next_nodes"]),
            "candidate_paths": [list(p) for p in self.current_demand["candidate_paths"]],
        }

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict, Dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self.domain_randomization and self.rng.random() < 0.55:
            self._build_randomized_clos_topology()
        else:
            self._build_canonical_clos_topology()

        self.step_count = 0
        self.total_delivered_mbps = 0.0
        self.total_offered_mbps = 0.0
        self._inject_background_asymmetric_load(reset_full=True)
        init_utils = self._compute_raw_utils()
        self.edge_queue_norm, self.edge_ecn_norm = self._simulate_queue_and_ecn(init_utils)
        dead = self.edge_dead_mask | (self.edge_cap_mbps <= 1e-6)
        if np.any(dead):
            self.edge_queue_norm[dead] = 1.0
            self.edge_ecn_norm[dead] = 1.0
        self.current_demand = self._sample_elephant_demand()
        return self.get_observation(), {
            "num_nodes": len(self.node_names),
            "num_edges": len(self.edge_src),
            "scenario_type": self.scenario_type,
        }

    def _simulate_candidate_outcome(
        self,
        weights: np.ndarray,
        commit: bool = False,
    ) -> Tuple[float, Dict]:
        """
        Mô phỏng cấp phát luồng Voi theo `weights` trên bản sao state.
        Dùng chung cho cả bước thực (`commit=True`) và counterfactual `50/50` (`commit=False`)
        để tránh trùng lặp logic và triệt tiêu sai lệch RNG giữa hai nhánh so sánh.
        """
        demand = float(self.current_demand["demand_mbps"])
        paths = self.current_demand["candidate_paths"]
        w = np.asarray(weights, dtype=np.float32)
        if w.shape[0] != len(paths) or float(np.sum(w)) <= 1e-9:
            w = np.full(len(paths), 1.0 / max(len(paths), 1), dtype=np.float32)
        else:
            w = np.maximum(w, 0.0)
            w = w / np.sum(w)

        dead = self.edge_dead_mask | (self.edge_cap_mbps <= 1e-6)
        pre_utils = self._compute_raw_utils()
        alive_pre = pre_utils[~dead]
        pre_max_u = float(np.max(alive_pre)) if alive_pre.size else (float(np.max(pre_utils)) if pre_utils.size else 0.0)

        new_ele = self.edge_ele_mbps.copy()
        delivered = 0.0
        path_utils_after = []
        path_dead_mask = []

        for p_idx, p_edges in enumerate(paths):
            is_p_dead = any(bool(dead[e]) for e in p_edges)
            path_dead_mask.append(is_p_dead)
            alloc = demand * float(w[p_idx])
            if is_p_dead:
                path_utils_after.append(1.0)
                # Mọi lưu lượng gửi vào link đứt bị rớt 100% (delivered += 0)
                continue
            if alloc > 0.0:
                for e in p_edges:
                    new_ele[e] += alloc
            p_max_u = float(max((self.edge_bg_mbps[e] + new_ele[e]) / max(self.edge_cap_mbps[e], 1e-6) for e in p_edges))
            path_utils_after.append(p_max_u)
            if alloc > 0.0:
                min_spare_scale = min(
                    1.0,
                    min(
                        self.edge_cap_mbps[e] / max(self.edge_bg_mbps[e] + new_ele[e], 1e-6)
                        for e in p_edges
                    ),
                )
                delivered += alloc * max(min_spare_scale, 0.0)

        raw_utils = self._compute_raw_utils(ele_mbps=new_ele)
        safe_cap = np.where(dead, 1.0, self.edge_cap_mbps)
        added_utils = np.where(dead, 0.0, np.maximum((new_ele - self.edge_ele_mbps) / safe_cap, 0.0))
        sim_q, sim_ecn = self._simulate_queue_and_ecn(raw_utils, added_utils=added_utils, stochastic=False)
        if np.any(dead):
            sim_q[dead] = 1.0
            sim_ecn[dead] = 1.0

        path_queues_after = [1.0 if path_dead_mask[i] else float(max(sim_q[e] for e in p_edges)) for i, p_edges in enumerate(paths)]
        path_ecns_after = [1.0 if path_dead_mask[i] else float(max(sim_ecn[e] for e in p_edges)) for i, p_edges in enumerate(paths)]

        drop_rate = float(np.clip(1.0 - (delivered / max(demand, 1e-6)), 0.0, 1.0))
        tp_norm = float(delivered / max(demand, 1e-6))
        alive_raw = raw_utils[~dead]
        max_u = float(np.max(alive_raw)) if alive_raw.size else (float(np.max(raw_utils)) if raw_utils.size else 0.0)
        global_ov_delta = max(0.0, max_u - 0.85) - max(0.0, pre_max_u - 0.85)
        active_utils = np.clip(alive_raw if alive_raw.size else raw_utils, 0.0, 1.5).tolist()

        reward, breakdown = compute_multi_objective_reward(
            bisection_throughput_norm=tp_norm,
            max_link_util=max_u,
            drop_rate=drop_rate,
            link_utils=active_utils,
            path_utils=path_utils_after,
            max_queue_norm=float(np.max(sim_q[~dead])) if np.any(~dead) else 1.0,
            max_ecn_norm=float(np.max(sim_ecn[~dead])) if np.any(~dead) else 1.0,
            path_queues=path_queues_after,
            path_ecns=path_ecns_after,
            action_weights=w.tolist(),
            global_overload_delta=global_ov_delta,
            use_path_local=True,
            path_dead_mask=path_dead_mask,
        )

        if commit:
            self.edge_ele_mbps = new_ele
            overload = np.where(dead, 0.0, np.maximum(raw_utils - 1.0, 0.0))
            self.edge_drops = np.where(dead, 100.0, overload * 35.0).astype(np.float32)
            self.edge_queue_norm = sim_q
            self.edge_ecn_norm = sim_ecn

        k = len(paths)
        alive_e = [path_ecns_after[i] for i in range(k) if not path_dead_mask[i]]
        alive_q = [path_queues_after[i] for i in range(k) if not path_dead_mask[i]]
        breakdown["v3_reward"] = float(reward)
        cost_raw = float(
            compute_candidate_convex_cost(
                path_utils_after,
                path_queues_after,
                path_ecns_after,
                w.tolist(),
                path_dead_mask=path_dead_mask,
                u0=self.u0,
                beta=self.beta,
            )
        )
        breakdown["convex_cost_nodrop"] = cost_raw
        breakdown["convex_cost"] = float(cost_raw + 3.0 * drop_rate)
        breakdown["max_ecn_alive"] = float(max(alive_e)) if alive_e else 0.0
        breakdown["max_q_alive"] = float(max(alive_q)) if alive_q else 0.0
        breakdown["_path_utils"] = path_utils_after
        breakdown["_path_queues"] = path_queues_after
        breakdown["_path_ecns"] = path_ecns_after
        breakdown["_path_dead_mask"] = path_dead_mask
        breakdown["_weights_norm"] = w.tolist()
        alive_mask_edges = ~dead
        if np.any(alive_mask_edges):
            breakdown["_fabric_alive_utils"] = raw_utils[alive_mask_edges].copy()
            breakdown["_fabric_alive_queues"] = sim_q[alive_mask_edges].copy()
            breakdown["_fabric_alive_ecns"] = sim_ecn[alive_mask_edges].copy()
        else:
            breakdown["_fabric_alive_utils"] = raw_utils.copy()
            breakdown["_fabric_alive_queues"] = sim_q.copy()
            breakdown["_fabric_alive_ecns"] = sim_ecn.copy()

        return float(reward), breakdown

    def _simulate_allocation(self, weights: np.ndarray) -> Tuple[float, Dict]:
        """Mô phỏng cấp phát luồng Voi hiện tại theo phân phối trọng số Flowcell weights."""
        return self._simulate_candidate_outcome(weights, commit=True)

    def evaluate_ecmp_single_step_counterfactual(self) -> Dict[str, float]:
        """
        Ước tính nhanh chỉ số nếu bước hiện tại chia đều `50/50` (`uniform`) để làm Control Variate.
        Không làm thay đổi trạng thái env.
        """
        paths = self.current_demand["candidate_paths"]
        w_uniform = np.full(len(paths), 1.0 / max(len(paths), 1), dtype=np.float32)
        reward, brk = self._simulate_candidate_outcome(w_uniform, commit=False)
        return {
            "ecmp_reward": float(reward),
            "uniform_reward": float(reward),
            "uniform_v3_reward": float(reward),
            "uniform_convex_cost": float(brk.get("convex_cost", 0.0)),
            "uniform_jains_local": float(brk.get("jains_local", 1.0)),
            "uniform_path_max_util": float(brk.get("path_max_util", 0.0)),
            "ecmp_jains": float(brk.get("jains_global", 1.0)),
            "ecmp_max_util": float(brk.get("max_link_util", 0.0)),
            "ecmp_drop_rate": float(brk.get("drop_rate", 0.0)),
            "_uni_path_utils": brk.get("_path_utils", []),
            "_uni_path_queues": brk.get("_path_queues", []),
            "_uni_path_ecns": brk.get("_path_ecns", []),
            "_uni_fabric_alive_utils": brk.get("_fabric_alive_utils"),
            "_uni_fabric_alive_queues": brk.get("_fabric_alive_queues"),
            "_uni_fabric_alive_ecns": brk.get("_fabric_alive_ecns"),
        }

    def step(self, action_weights) -> Tuple[Dict, float, bool, bool, Dict]:
        """Thực thi 1 bước cấp phát trọng số đa đường trên env."""
        uniform_ref = self.evaluate_ecmp_single_step_counterfactual()
        r_v3, breakdown = self._simulate_candidate_outcome(np.asarray(action_weights, dtype=np.float32), commit=True)

        uni_pu = uniform_ref.pop("_uni_path_utils", [])
        uni_pq = uniform_ref.pop("_uni_path_queues", [])
        uni_pe = uniform_ref.pop("_uni_path_ecns", [])
        uni_fu = uniform_ref.pop("_uni_fabric_alive_utils", None)
        uni_fq = uniform_ref.pop("_uni_fabric_alive_queues", None)
        uni_fe = uniform_ref.pop("_uni_fabric_alive_ecns", None)
        act_pu = breakdown.pop("_path_utils", [])
        act_pq = breakdown.pop("_path_queues", [])
        act_pe = breakdown.pop("_path_ecns", [])
        act_dead = breakdown.pop("_path_dead_mask", [])
        act_w = breakdown.pop("_weights_norm", [])
        act_fu = breakdown.pop("_fabric_alive_utils", None)
        act_fq = breakdown.pop("_fabric_alive_queues", None)
        act_fe = breakdown.pop("_fabric_alive_ecns", None)

        breakdown.update(uniform_ref)
        breakdown["scenario_type"] = self.scenario_type
        breakdown["reward_mode"] = self.reward_mode

        if self.reward_mode in ("r2", "r4") and act_pu and uni_pu:
            reward, r4_brk = compute_r4_cmdp_regret_reward(
                path_utils=act_pu,
                path_queues=act_pq,
                path_ecns=act_pe,
                action_weights=act_w,
                drop_rate=float(breakdown.get("drop_rate", 0.0)),
                uni_path_utils=uni_pu,
                uni_path_queues=uni_pq,
                uni_path_ecns=uni_pe,
                path_dead_mask=act_dead,
                mode=self.reward_mode,
                r4_state=self.r4_state,
                gamma=self.gamma,
                u0=self.u0,
                beta=self.beta,
                kappa=self.kappa,
                apply_discount_scale=True,
            )
            breakdown["r4_reward"] = float(reward)
            breakdown["regret_r"] = float(r4_brk["regret_r"])
            breakdown["cf_delta_vs_uniform"] = float(
                r4_brk["regret_r"] - 1.5 * (float(breakdown.get("drop_rate", 0.0)) - float(uniform_ref.get("ecmp_drop_rate", 0.0)))
            )
        elif self.reward_mode == "r5" and act_pu and uni_pu:
            fab_act = (act_fu, act_fq, act_fe) if (act_fu is not None and act_fq is not None and act_fe is not None) else None
            fab_uni = (uni_fu, uni_fq, uni_fe) if (uni_fu is not None and uni_fq is not None and uni_fe is not None) else None
            reward, r5_brk = compute_r5_congestion_balance_reward(
                path_utils=act_pu,
                path_queues=act_pq,
                path_ecns=act_pe,
                action_weights=act_w,
                drop_rate=float(breakdown.get("drop_rate", 0.0)),
                uni_path_utils=uni_pu,
                uni_path_queues=uni_pq,
                uni_path_ecns=uni_pe,
                path_dead_mask=act_dead,
                fabric_act=fab_act,
                fabric_uni=fab_uni,
                gamma=self.gamma,
                apply_discount_scale=True,
            )
            breakdown["r5_reward"] = float(reward)
            breakdown["regret_r"] = float(r5_brk["regret_r"])
            breakdown["delta_b5"] = float(r5_brk["delta_b5"])
            breakdown["delta_phi_fabric"] = float(r5_brk["delta_phi_fabric"])
            breakdown["cf_delta_vs_uniform"] = float(
                r5_brk["regret_r"]
                + 0.80 * r5_brk["delta_b5"]
                - 1.5 * (float(breakdown.get("drop_rate", 0.0)) - float(uniform_ref.get("ecmp_drop_rate", 0.0)))
            )
        else:
            reward = float(r_v3)
            breakdown["cf_delta_vs_uniform"] = float(r_v3 - uniform_ref["uniform_reward"])

        self.step_count += 1
        terminated = False
        truncated = self.step_count >= self.max_steps_per_episode

        if not truncated:
            self._inject_background_asymmetric_load(reset_full=False)
            cur_u = self._compute_raw_utils()
            self.edge_queue_norm, self.edge_ecn_norm = self._simulate_queue_and_ecn(cur_u, stochastic=True)
            dead = self.edge_dead_mask | (self.edge_cap_mbps <= 1e-6)
            if np.any(dead):
                self.edge_queue_norm[dead] = 1.0
                self.edge_ecn_norm[dead] = 1.0
            self.current_demand = self._sample_elephant_demand()

        return self.get_observation(), float(reward), terminated, truncated, breakdown
