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
    compute_multi_objective_reward,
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
        self.adj_out: Dict[int, List[Tuple[int, int]]] = {}  # u -> [(v, edge_idx), ...]

        self.step_count = 0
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
        ag_per_cl = int(self.rng.integers(2, 4))        # 2..3 Agg/Cluster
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
        self.edge_bg_mbps = np.zeros(num_e, dtype=np.float32)
        self.edge_ele_mbps = np.zeros(num_e, dtype=np.float32)
        self.edge_drops = np.zeros(num_e, dtype=np.float32)
        self.edge_errors = np.zeros(num_e, dtype=np.float32)
        self.edge_queue_norm = np.zeros(num_e, dtype=np.float32)
        self.edge_ecn_norm = np.zeros(num_e, dtype=np.float32)

    def _simulate_queue_and_ecn(self, raw_utils: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mô phỏng queue_norm (Kleinrock fluid quadratic) và ecn_norm (RFC 8257 K=30KB/75KB=0.40)
        đồng bộ với thang chuẩn hóa trực tiếp trong management_plane.py.
        """
        u = np.asarray(raw_utils, dtype=np.float32)
        q = np.zeros_like(u)
        mid = (u >= 0.75) & (u < 1.0)
        high = u >= 1.0
        if np.any(mid):
            noise_q = self.rng.uniform(0.9, 1.1, size=int(np.sum(mid))).astype(np.float32)
            q[mid] = np.clip(((u[mid] - 0.75) / 0.25) ** 2 * noise_q, 0.0, 1.0)
        if np.any(high):
            q[high] = np.clip(0.8 + (u[high] - 1.0) * 2.0, 0.0, 1.0)
        noise_e = self.rng.uniform(0.95, 1.05, size=u.shape).astype(np.float32)
        ecn = np.clip(np.maximum(0.0, (q - 0.40) / 0.60) * noise_e, 0.0, 1.0)
        return q.astype(np.float32), ecn.astype(np.float32)

    def _inject_background_asymmetric_load(self, reset_full: bool = False):
        """
        Tạo tải nền Mice phân bố đều (~14-20%, Jain ~0.97) kết hợp cụm va chạm Voi cục bộ
        trên một số nhánh (mô phỏng ECMP hash collision) để tác tử học cách né nhánh nghẽn.
        """
        num_e = len(self.edge_src)
        if reset_full:
            # Tải nền Mice đồng đều nhẹ trên toàn fabric
            base_util = self.rng.uniform(0.12, 0.20, size=num_e)
            self.edge_bg_mbps = (base_util * self.edge_cap_mbps).astype(np.float32)

            # Tiêm 1-2 nhánh hotspot bị đụng độ từ luồng nền trước đó vào edge_ele_mbps
            hot_nodes = [i for i, t in enumerate(self.node_tiers) if t >= 0.55]
            if hot_nodes:
                n_hot = min(2, len(hot_nodes))
                chosen = self.rng.choice(hot_nodes, size=n_hot, replace=False)
                for hs in chosen:
                    boost = float(self.rng.uniform(0.32, 0.52))
                    for e_idx, (u, v) in enumerate(zip(self.edge_src, self.edge_dst)):
                        if u == int(hs) or v == int(hs):
                            self.edge_ele_mbps[e_idx] += boost * self.edge_cap_mbps[e_idx]
        else:
            # Suy giảm tự nhiên các luồng Voi cũ (AR(1)) + nhiễu Mice nhẹ
            self.edge_ele_mbps *= 0.82
            delta = self.rng.normal(0.0, 0.015, size=num_e) * self.edge_cap_mbps
            self.edge_bg_mbps = np.clip(
                0.90 * self.edge_bg_mbps + 0.10 * (0.16 * self.edge_cap_mbps) + delta,
                0.08 * self.edge_cap_mbps,
                0.28 * self.edge_cap_mbps,
            ).astype(np.float32)

    def _find_shortest_paths_via_uplink(
        self, src_idx: int, next_idx: int, first_edge_idx: int, dst_idx: int
    ) -> List[List[int]]:
        """Tìm các đường đi ngắn nhất từ next_idx -> dst_idx (không quay lại src_idx)."""
        if next_idx == dst_idx:
            return [[first_edge_idx]]

        q = deque([(next_idx, [first_edge_idx], {src_idx, next_idx})])
        best_len = None
        found: List[List[int]] = []

        while q:
            curr, path_edges, visited = q.popleft()
            if best_len is not None and len(path_edges) >= best_len:
                continue
            for nxt, e_idx in self.adj_out.get(curr, []):
                if nxt in visited:
                    continue
                new_path = path_edges + [e_idx]
                if nxt == dst_idx:
                    best_len = len(new_path)
                    found.append(new_path)
                elif best_len is None or len(new_path) < best_len:
                    q.append((nxt, new_path, visited | {nxt}))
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

            total_util = (self.edge_bg_mbps + self.edge_ele_mbps) / np.maximum(self.edge_cap_mbps, 1e-6)
            for nxt, first_e in uplinks:
                paths = self._find_shortest_paths_via_uplink(src_idx, nxt, first_e, dst_idx)
                if not paths:
                    continue
                # Chọn sub-path ít nghẽn nhất qua uplink này tới dst_idx
                best_sub = min(
                    paths,
                    key=lambda p: float(max(total_util[e] for e in p)),
                )
                candidate_paths.append(best_sub)
                valid_uplink_edges.append(first_e)
                valid_next_nodes.append(nxt)

            if len(candidate_paths) >= 2:
                # Tốc độ luồng voi (3.0 -> 14.0 Mbps trên topo 15-20Mbps giả lập)
                demand_mbps = float(self.rng.uniform(3.5, 13.5))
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
        total_rate = self.edge_bg_mbps + self.edge_ele_mbps
        util = total_rate / np.maximum(self.edge_cap_mbps, 1e-6)
        util_clip = np.clip(util, 0.0, 1.0)
        cap_norm = np.clip(self.edge_cap_mbps / 100.0, 0.0, 1.0)
        drop_norm = np.clip(self.edge_drops / 100.0, 0.0, 1.0)
        err_norm = np.clip(self.edge_errors / 100.0, 0.0, 1.0)
        q_norm = np.clip(self.edge_queue_norm, 0.0, 1.0)
        ecn_norm = np.clip(self.edge_ecn_norm, 0.0, 1.0)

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

        if self.domain_randomization and self.rng.random() < 0.45:
            self._build_randomized_clos_topology()
        else:
            self._build_canonical_clos_topology()

        self.step_count = 0
        self.total_delivered_mbps = 0.0
        self.total_offered_mbps = 0.0
        self._inject_background_asymmetric_load(reset_full=True)
        init_utils = (self.edge_bg_mbps + self.edge_ele_mbps) / np.maximum(self.edge_cap_mbps, 1e-6)
        self.edge_queue_norm, self.edge_ecn_norm = self._simulate_queue_and_ecn(init_utils)
        self.current_demand = self._sample_elephant_demand()
        return self.get_observation(), {"num_nodes": len(self.node_names), "num_edges": len(self.edge_src)}

    def _simulate_allocation(self, weights: np.ndarray) -> Tuple[float, Dict]:
        """Mô phỏng cấp phát luồng Voi hiện tại theo phân phối trọng số Flowcell weights."""
        demand = float(self.current_demand["demand_mbps"])
        paths = self.current_demand["candidate_paths"]
        w = np.asarray(weights, dtype=np.float32)
        if w.shape[0] != len(paths) or float(np.sum(w)) <= 1e-9:
            w = np.full(len(paths), 1.0 / max(len(paths), 1), dtype=np.float32)
        else:
            w = np.maximum(w, 0.0)
            w = w / np.sum(w)

        # Kiểm tra hiệu quả trên bản sao trước rồi mới ghi vào state
        new_ele = self.edge_ele_mbps.copy()
        delivered = 0.0
        path_utils_after = []

        for p_idx, p_edges in enumerate(paths):
            alloc = demand * float(w[p_idx])
            if alloc <= 0.0:
                p_max_u = float(max((self.edge_bg_mbps[e] + new_ele[e]) / self.edge_cap_mbps[e] for e in p_edges))
                path_utils_after.append(p_max_u)
                continue
            for e in p_edges:
                new_ele[e] += alloc
            p_max_u = float(max((self.edge_bg_mbps[e] + new_ele[e]) / self.edge_cap_mbps[e] for e in p_edges))
            path_utils_after.append(p_max_u)
            # Thông lượng thực đạt của nhánh (bị chặn nếu quá dung lượng link bottleneck)
            min_spare_scale = min(
                1.0,
                min(
                    self.edge_cap_mbps[e] / max(self.edge_bg_mbps[e] + new_ele[e], 1e-6)
                    for e in p_edges
                ),
            )
            delivered += alloc * max(min_spare_scale, 0.0)

        self.edge_ele_mbps = new_ele
        raw_utils = (self.edge_bg_mbps + self.edge_ele_mbps) / np.maximum(self.edge_cap_mbps, 1e-6)
        overload = np.maximum(raw_utils - 1.0, 0.0)
        self.edge_drops = (overload * 35.0).astype(np.float32)
        self.edge_queue_norm, self.edge_ecn_norm = self._simulate_queue_and_ecn(raw_utils)

        drop_rate = float(np.clip(1.0 - (delivered / max(demand, 1e-6)), 0.0, 1.0))
        tp_norm = float(delivered / max(demand, 1e-6))
        max_u = float(np.max(raw_utils))
        active_utils = np.clip(raw_utils, 0.0, 1.5).tolist()

        reward, breakdown = compute_multi_objective_reward(
            bisection_throughput_norm=tp_norm,
            max_link_util=max_u,
            drop_rate=drop_rate,
            link_utils=active_utils,
            path_utils=path_utils_after,
            max_queue_norm=float(np.max(self.edge_queue_norm)) if self.edge_queue_norm.size else 0.0,
            max_ecn_norm=float(np.max(self.edge_ecn_norm)) if self.edge_ecn_norm.size else 0.0,
        )
        return reward, breakdown

    def evaluate_ecmp_single_step_counterfactual(self) -> Dict[str, float]:
        """
        Ước tính nhanh chỉ số nếu bước hiện tại đi theo ECMP 50/50 (dùng để so sánh khi train).
        Không làm thay đổi trạng thái env.
        """
        demand = float(self.current_demand["demand_mbps"])
        paths = self.current_demand["candidate_paths"]
        w_ecmp = np.full(len(paths), 1.0 / len(paths), dtype=np.float32)

        sim_ele = self.edge_ele_mbps.copy()
        delivered = 0.0
        p_utils = []
        for p_idx, p_edges in enumerate(paths):
            alloc = demand * float(w_ecmp[p_idx])
            for e in p_edges:
                sim_ele[e] += alloc
            p_utils.append(float(max((self.edge_bg_mbps[e] + sim_ele[e]) / self.edge_cap_mbps[e] for e in p_edges)))
            scale = min(
                1.0,
                min(self.edge_cap_mbps[e] / max(self.edge_bg_mbps[e] + sim_ele[e], 1e-6) for e in p_edges),
            )
            delivered += alloc * max(scale, 0.0)

        raw_utils = (self.edge_bg_mbps + sim_ele) / np.maximum(self.edge_cap_mbps, 1e-6)
        sim_q, sim_ecn = self._simulate_queue_and_ecn(raw_utils)
        drop_rate = float(np.clip(1.0 - (delivered / max(demand, 1e-6)), 0.0, 1.0))
        reward, _ = compute_multi_objective_reward(
            bisection_throughput_norm=delivered / max(demand, 1e-6),
            max_link_util=float(np.max(raw_utils)),
            drop_rate=drop_rate,
            link_utils=raw_utils.tolist(),
            path_utils=p_utils,
            max_queue_norm=float(np.max(sim_q)) if sim_q.size else 0.0,
            max_ecn_norm=float(np.max(sim_ecn)) if sim_ecn.size else 0.0,
        )
        return {
            "ecmp_reward": float(reward),
            "ecmp_jains": float(jains_fairness_index(raw_utils.tolist())),
            "ecmp_max_util": float(np.max(raw_utils)),
            "ecmp_drop_rate": drop_rate,
        }

    def step(self, action_weights) -> Tuple[Dict, float, bool, bool, Dict]:
        """Thực thi 1 bước cấp phát trọng số đa đường trên env."""
        ecmp_ref = self.evaluate_ecmp_single_step_counterfactual()
        reward, breakdown = self._simulate_allocation(np.asarray(action_weights, dtype=np.float32))
        breakdown.update(ecmp_ref)

        self.step_count += 1
        terminated = False
        truncated = self.step_count >= self.max_steps_per_episode

        if not truncated:
            self._inject_background_asymmetric_load(reset_full=False)
            cur_u = (self.edge_bg_mbps + self.edge_ele_mbps) / np.maximum(self.edge_cap_mbps, 1e-6)
            self.edge_queue_norm, self.edge_ecn_norm = self._simulate_queue_and_ecn(cur_u)
            self.current_demand = self._sample_elephant_demand()

        return self.get_observation(), float(reward), terminated, truncated, breakdown
