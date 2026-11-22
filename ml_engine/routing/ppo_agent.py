#!/usr/bin/env python3
"""
PPO Actor-Critic với Edge/Path-Scoring Head tích hợp EdgeAwareGAT (WP06).

Đặc điểm kiến trúc:
  1. Zero-Shot Topology & Uplink Generalization:
     - Actor KHÔNG dùng Linear(..., fixed_actions), mà chấm điểm từng nhánh Uplink ứng viên
       bằng mạng MLP dùng chung: ScoreMLP([h_src, h_dst, h_next, e_first, e_bottleneck, g_global]) -> logit z_p.
     - Hoạt động với bất kỳ số lượng Uplink K >= 2 và bất kỳ số lượng Switch N nào!
  2. Dirichlet Continuous Simplex Policy:
     - Phân phối Dirichlet(alpha = softplus(z_p) + c_min) sinh ra vector trọng số w in Delta^{K-1}
       có tổng đúng bằng 1.0 để cấp thẳng cho nfv_proxy WDRR Flowcell Slicer.
  3. Hỗ trợ cả Pha 1 Offline Training (GAE + PPO Clipped Objective) và Pha 2 Online Fine-Tuning.
"""

from collections import deque
from dataclasses import dataclass
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Dirichlet

from ml_engine.routing.gat_model import EdgeAwareGAT


@dataclass
class PPOHyperParams:
    node_in_dim: int = 5
    edge_in_dim: int = 6
    hidden_dim: int = 48
    num_heads: int = 4
    gamma: float = 0.80
    gae_lambda: float = 0.92
    clip_eps: float = 0.2
    lr: float = 8e-4
    value_coef: float = 0.25
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    ppo_epochs: int = 3
    min_concentration: float = 0.25


class GatPpoActorCritic(nn.Module):
    """Mạng Actor-Critic kết hợp EdgeAwareGAT."""

    def __init__(self, hp: Optional[PPOHyperParams] = None):
        super().__init__()
        self.hp = hp or PPOHyperParams()
        h = self.hp.hidden_dim

        self.gat = EdgeAwareGAT(
            node_in_dim=self.hp.node_in_dim,
            edge_in_dim=self.hp.edge_in_dim,
            hidden_dim=h,
            num_heads=self.hp.num_heads,
            dropout=0.0,
        )

        # Đầu vào chấm điểm mỗi nhánh uplink k:
        # [h_src (h), h_dst (h), h_next (h), e_first (edge_in), e_bottleneck (edge_in), path_len_norm (1), g_global (h)]
        path_feat_dim = 4 * h + 2 * self.hp.edge_in_dim + 1
        self.actor_scorer = nn.Sequential(
            nn.Linear(path_feat_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Độ nhọn phân phối Dirichlet khởi đầu vừa phải để khám phá rộng trên simplex [0..1]
        self.conc_scale = nn.Parameter(torch.tensor(2.5))

        # Critic định giá trạng thái V(s) từ [g_global, h_src, h_dst]
        self.critic = nn.Sequential(
            nn.Linear(3 * h, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def encode_state(self, obs: Dict, compute_value: bool = True):
        """Mã hóa đồ thị và trích xuất tensor đặc trưng các nhánh Uplink ứng viên."""
        x_np = np.asarray(obs["node_features"], dtype=np.float32)
        ei_np = np.asarray(obs["edge_index"], dtype=np.int64)
        ea_np = np.asarray(obs["edge_attr"], dtype=np.float32)

        x = torch.from_numpy(x_np)
        edge_index = torch.from_numpy(ei_np)
        edge_attr = torch.from_numpy(ea_np)

        node_emb, _, graph_emb = self.gat(x, edge_index, edge_attr)

        src_idx = int(obs["src_node_idx"])
        dst_idx = int(obs["dst_node_idx"])
        h_src = node_emb[src_idx]
        h_dst = node_emb[dst_idx]

        cand_paths = obs["candidate_paths"]
        cand_nexts = obs["candidate_next_nodes"]
        cand_first_edges = obs["candidate_uplink_edges"]

        path_tensors = []
        for k_i in range(len(cand_paths)):
            p_edges = cand_paths[k_i]
            nxt_idx = int(cand_nexts[k_i])
            first_e = int(cand_first_edges[k_i])

            e_first = edge_attr[first_e]
            # Bottleneck edge trên đường đi = cạnh có utilization lớn nhất dọc sub-path
            b_edge = max(p_edges, key=lambda e: float(ea_np[e, 0]))
            e_bottle = edge_attr[b_edge]
            path_len_norm = x.new_tensor([min(len(p_edges) / 6.0, 1.0)])

            feat_k = torch.cat(
                [h_src, h_dst, node_emb[nxt_idx], e_first, e_bottle, path_len_norm, graph_emb],
                dim=-1,
            )
            path_tensors.append(feat_k)

        cand_stack = torch.stack(path_tensors, dim=0)  # [K, path_feat_dim]
        logits = self.actor_scorer(cand_stack).squeeze(-1)  # [K]
        if not compute_value:
            return logits, None
        state_ctx = torch.cat([graph_emb, h_src, h_dst], dim=-1)
        value = self.critic(state_ctx).squeeze(-1)
        return logits, value

    def forward_policy(self, obs: Dict):
        logits, value = self.encode_state(obs)
        # Trọng số kỳ vọng (Deterministic / Mean weights) = Softmax(logits)
        det_weights = F.softmax(logits, dim=-1)
        # Concentration Dirichlet >= min_concentration giúp ổn định gradient log_prob
        scale = F.softplus(self.conc_scale) + 1.0
        alpha = det_weights * scale + self.hp.min_concentration
        return det_weights, alpha, value


class PPOAgent:
    """
    Điều phối thu thập Rollout, tính GAE, cập nhật PPO và chạy Suy luận Thời gian thực.
    """

    def __init__(
        self,
        hp: Optional[PPOHyperParams] = None,
        topology_config_path: Optional[str] = None,
    ):
        self.hp = hp or PPOHyperParams()
        self.net = GatPpoActorCritic(self.hp)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.hp.lr)

        # Nạp bảng ánh xạ DPID / Host IP -> Tên Switch từ topology_config.json cho Live Inference
        if not topology_config_path:
            repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            topology_config_path = os.path.join(repo_root, "controller", "topology_config.json")
        self.dpid_to_sw, self.hosts_per_rack = self._load_topology_maps(topology_config_path)

    @staticmethod
    def _load_topology_maps(cfg_path: str) -> Tuple[Dict[int, str], int]:
        dpid_to_sw: Dict[int, str] = {}
        hosts_per_rack = 4
        if cfg_path and os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                sw_cfg = cfg.get("switches", {})
                for tier_key in ("access", "aggregation", "core"):
                    t_cfg = sw_cfg.get(tier_key, {})
                    prefix = str(t_cfg.get("prefix", ""))
                    count = int(t_cfg.get("count", 0))
                    base_hex = str(t_cfg.get("dpid_base", "0"))
                    base_int = int(base_hex, 16)
                    for i in range(1, count + 1):
                        dpid_to_sw[base_int + i] = f"{prefix}{i}"
                hosts_per_rack = int(cfg.get("hosts", {}).get("hosts_per_rack", 4))
            except Exception:
                pass
        return dpid_to_sw, max(hosts_per_rack, 1)

    @torch.no_grad()
    def select_action(self, obs: Dict, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        self.net.eval()
        det_weights, alpha, value = self.net.forward_policy(obs)
        if deterministic:
            weights = det_weights
            dist = Dirichlet(alpha)
            w_clamped = torch.clamp(weights, min=1e-5)
            w_clamped = w_clamped / w_clamped.sum()
            log_prob = dist.log_prob(w_clamped)
        else:
            dist = Dirichlet(alpha)
            sample = dist.sample()
            sample = torch.clamp(sample, min=1e-5)
            sample = sample / sample.sum()
            log_prob = dist.log_prob(sample)
            weights = sample
        return weights.cpu().numpy().astype(np.float32), float(log_prob.item()), float(value.item())

    def update(self, trajectory: List[Dict]) -> Dict[str, float]:
        """Cập nhật Actor-Critic bằng GAE + PPO Clipped Objective."""
        if not trajectory:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        self.net.train()
        rewards = [t["reward"] for t in trajectory]
        values = [t["value"] for t in trajectory]
        dones = [t["done"] for t in trajectory]

        # Tính GAE (Generalized Advantage Estimation)
        advantages = np.zeros(len(trajectory), dtype=np.float32)
        gae = 0.0
        next_val = 0.0
        for idx in reversed(range(len(trajectory))):
            non_term = 0.0 if dones[idx] else 1.0
            delta = rewards[idx] + self.hp.gamma * next_val * non_term - values[idx]
            gae = delta + self.hp.gamma * self.hp.gae_lambda * non_term * gae
            advantages[idx] = gae
            next_val = values[idx]

        returns = advantages + np.array(values, dtype=np.float32)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_p_loss, total_v_loss, total_ent = 0.0, 0.0, 0.0
        n_updates = 0

        for _ in range(self.hp.ppo_epochs):
            perm = np.random.permutation(len(trajectory))
            self.optimizer.zero_grad()
            batch_loss = None

            for idx in perm:
                tr = trajectory[int(idx)]
                obs = tr["obs"]
                action_t = torch.from_numpy(tr["action"]).float()
                action_t = torch.clamp(action_t, min=1e-5)
                action_t = action_t / action_t.sum()
                old_lp = float(tr["log_prob"])
                adv_t = float(advantages[int(idx)])
                ret_t = float(returns[int(idx)])

                _, alpha, val_pred = self.net.forward_policy(obs)
                dist = Dirichlet(alpha)
                new_lp = dist.log_prob(action_t)
                entropy = dist.entropy()

                ratio = torch.exp(torch.clamp(new_lp - old_lp, min=-10.0, max=10.0))
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - self.hp.clip_eps, 1.0 + self.hp.clip_eps) * adv_t
                p_loss = -torch.min(surr1, surr2)
                v_loss = F.mse_loss(val_pred, torch.tensor(ret_t, dtype=torch.float32))
                loss_i = p_loss + self.hp.value_coef * v_loss - self.hp.entropy_coef * entropy

                batch_loss = loss_i if batch_loss is None else (batch_loss + loss_i)
                total_p_loss += float(p_loss.item())
                total_v_loss += float(v_loss.item())
                total_ent += float(entropy.item())
                n_updates += 1

            if batch_loss is not None:
                (batch_loss / max(len(perm), 1)).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.hp.max_grad_norm)
                self.optimizer.step()

        denom = max(n_updates, 1)
        return {
            "policy_loss": total_p_loss / denom,
            "value_loss": total_v_loss / denom,
            "entropy": total_ent / denom,
        }

    def online_fine_tune_batch(
        self,
        transitions: List[Dict],
        lr: float = 1e-4,
        ppo_epochs: int = 2,
        clip_eps: float = 0.10,
    ) -> Dict[str, float]:
        """
        Pha 2 Online Fine-Tuning an toàn theo Mini-Batch từ Telemetry thực tế:
        - Ép `done=True` (Contextual Bandit / 1-step MDP) cho mọi luồng rời rạc để tránh rò rỉ GAE giữa 2 luồng không liên quan.
        - Khóa `lr <= 1e-4` và `clip_eps = 0.10` chống sốc chính sách trên mạng thật.
        """
        if not transitions:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        sanitized = [
            {
                "obs": tr["obs"],
                "action": np.asarray(tr["action"], dtype=np.float32),
                "log_prob": float(tr["log_prob"]),
                "value": float(tr["value"]),
                "reward": float(tr["reward"]),
                "done": True,
            }
            for tr in transitions
        ]
        old_epochs = self.hp.ppo_epochs
        old_clip = self.hp.clip_eps
        old_lr = self.optimizer.param_groups[0]["lr"]
        try:
            self.hp.ppo_epochs = max(int(ppo_epochs), 1)
            self.hp.clip_eps = float(min(old_clip, clip_eps))
            for pg in self.optimizer.param_groups:
                pg["lr"] = min(old_lr, float(lr))
            return self.update(sanitized)
        finally:
            self.hp.ppo_epochs = old_epochs
            self.hp.clip_eps = old_clip
            for pg in self.optimizer.param_groups:
                pg["lr"] = old_lr

    def online_fine_tune_step(self, prev_obs: Dict, prev_action: np.ndarray, prev_lp: float, prev_val: float, immediate_reward: float):
        """
        Pha 2 Online Fine-Tuning nhẹ 1 bước (tương thích ngược, ủy quyền sang online_fine_tune_batch).
        """
        return self.online_fine_tune_batch(
            [
                {
                    "obs": prev_obs,
                    "action": np.asarray(prev_action, dtype=np.float32),
                    "log_prob": float(prev_lp),
                    "value": float(prev_val),
                    "reward": float(immediate_reward),
                    "done": True,
                }
            ],
            lr=1e-4,
            ppo_epochs=1,
            clip_eps=0.10,
        )

    def _resolve_dpid_to_name(self, dpid_raw, node_names: List[str]) -> Optional[str]:
        if dpid_raw is None:
            return None
        try:
            dpid_int = int(dpid_raw, 16) if isinstance(dpid_raw, str) and dpid_raw.startswith("0x") else int(dpid_raw)
        except Exception:
            return str(dpid_raw) if str(dpid_raw) in node_names else None
        if dpid_int in self.dpid_to_sw and self.dpid_to_sw[dpid_int] in node_names:
            return self.dpid_to_sw[dpid_int]
        # Fallback mặc định: a{1..15}, ag{dpid-16}, c{dpid-32}
        if 1 <= dpid_int <= 15 and f"a{dpid_int}" in node_names:
            return f"a{dpid_int}"
        if 17 <= dpid_int <= 31 and f"ag{dpid_int - 16}" in node_names:
            return f"ag{dpid_int - 16}"
        if dpid_int >= 33 and f"c{dpid_int - 32}" in node_names:
            return f"c{dpid_int - 32}"
        return None

    def _resolve_ip_to_access(self, ip_str: str, node_names: List[str]) -> Optional[str]:
        if not ip_str or "." not in str(ip_str):
            return None
        try:
            last_octet = int(str(ip_str).strip().split(".")[-1])
            if last_octet <= 0:
                return None
            # Extra-DC / Internet gateway (.254) cắm vào tầng Core
            if str(ip_str).strip() == "10.0.0.254" or last_octet >= 250:
                core_cands = sorted(n for n in node_names if n.startswith("c"))
                if core_cands:
                    return core_cands[0]
            rack = (last_octet - 1) // self.hosts_per_rack + 1
            cand = f"a{rack}"
            return cand if cand in node_names else None
        except Exception:
            return None

    def build_live_obs_from_graph_state(self, graph_state_gt: Dict, five_tuple: Dict) -> Optional[Dict]:
        """
        Chuyển `graph_state_gt` của management_plane.py thành observation chuẩn
        cho GatPpoActorCritic khi suy luận trực tiếp trên AI Server.
        """
        if not graph_state_gt:
            return None
        node_names = graph_state_gt.get("node_names") or []
        node_feats = graph_state_gt.get("node_features") or []
        edge_index = graph_state_gt.get("edge_index") or [[], []]
        edge_attr = graph_state_gt.get("edge_attr") or []
        if not node_names or not node_feats or len(edge_index) != 2 or not edge_attr:
            return None

        name_to_idx = {n: i for i, n in enumerate(node_names)}
        src_name = self._resolve_dpid_to_name(five_tuple.get("src_dpid"), node_names) or self._resolve_ip_to_access(
            five_tuple.get("src_ip", ""), node_names
        )
        dst_name = self._resolve_dpid_to_name(five_tuple.get("dst_dpid"), node_names) or self._resolve_ip_to_access(
            five_tuple.get("dst_ip", ""), node_names
        )
        if src_name not in name_to_idx:
            acc_fallback = [n for n in node_names if n.startswith("a") and not n.startswith("ag")]
            if not acc_fallback:
                return None
            src_name = acc_fallback[0]
        if dst_name not in name_to_idx or dst_name == src_name:
            acc_fallback = [n for n in node_names if n.startswith("a") and not n.startswith("ag") and n != src_name]
            dst_name = acc_fallback[0] if acc_fallback else node_names[-1]

        src_idx = name_to_idx[src_name]
        dst_idx = name_to_idx[dst_name]

        # Dựng adjacency list có hướng
        adj_out: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(len(node_names))}
        for e_i, (u, v) in enumerate(zip(edge_index[0], edge_index[1])):
            if 0 <= u < len(node_names) and 0 <= v < len(node_names):
                adj_out[int(u)].append((int(v), int(e_i)))
        for u in adj_out:
            adj_out[u].sort(key=lambda item: node_names[item[0]])

        # Bảo đảm edge_attr luôn khớp edge_in_dim (tự đệm 0 nếu nguồn ngoài gửi 4D)
        target_edim = int(self.hp.edge_in_dim)
        norm_edge_attr = []
        for row in edge_attr:
            r_list = [float(v) for v in row]
            if len(r_list) < target_edim:
                r_list.extend([0.0] * (target_edim - len(r_list)))
            elif len(r_list) > target_edim:
                r_list = r_list[:target_edim]
            norm_edge_attr.append(r_list)
        edge_attr = norm_edge_attr

        src_tier = float(node_feats[src_idx][0])
        uplinks = [(nxt, e_i) for nxt, e_i in adj_out[src_idx] if float(node_feats[nxt][0]) > src_tier]
        if not uplinks:
            uplinks = adj_out[src_idx]
        if len(uplinks) < 2:
            return None

        cand_paths, cand_first_edges, cand_next_nodes = [], [], []
        cand_node_paths, cand_uplink_names = [], []
        used_core_nodes = set()

        def _path_cost(edge_seq, node_seq):
            # Kết hợp util [0] và áp suất queue/ECN [4], [5] nếu có + phạt trùng Core đã chọn
            bot = max(
                float(edge_attr[e][0])
                + (0.35 * float(edge_attr[e][4]) + 0.20 * float(edge_attr[e][5]) if len(edge_attr[e]) >= 6 else 0.0)
                for e in edge_seq
            )
            overlap_pen = sum(0.5 for nid in node_seq[1:-1] if float(node_feats[nid][0]) >= 0.9 and nid in used_core_nodes)
            return bot + overlap_pen

        for nxt, first_e in uplinks:
            # BFS ngắn nhất từ nxt -> dst_idx (giữ cả edge_seq và node_seq)
            if nxt == dst_idx:
                best_e_seq = [first_e]
                best_n_seq = [src_idx, nxt]
            else:
                q = deque([(nxt, [first_e], [src_idx, nxt], {src_idx, nxt})])
                found = []
                best_len = None
                while q:
                    curr, pe, pn, vis = q.popleft()
                    if best_len is not None and len(pe) >= best_len:
                        continue
                    for nx2, e2 in adj_out.get(curr, []):
                        if nx2 in vis:
                            continue
                        np2 = pe + [e2]
                        nn2 = pn + [nx2]
                        if nx2 == dst_idx:
                            best_len = len(np2)
                            found.append((np2, nn2))
                        elif best_len is None or len(np2) < best_len:
                            q.append((nx2, np2, nn2, vis | {nx2}))
                if found:
                    best_e_seq, best_n_seq = min(found, key=lambda pair: _path_cost(pair[0], pair[1]))
                else:
                    best_e_seq, best_n_seq = [first_e], [src_idx, nxt]

            for nid in best_n_seq[1:-1]:
                if float(node_feats[nid][0]) >= 0.9:
                    used_core_nodes.add(nid)

            cand_paths.append(best_e_seq)
            cand_first_edges.append(first_e)
            cand_next_nodes.append(nxt)
            cand_node_paths.append([node_names[i] for i in best_n_seq])
            cand_uplink_names.append(node_names[nxt])

        return {
            "node_names": node_names,
            "node_features": np.asarray(node_feats, dtype=np.float32),
            "edge_index": np.asarray(edge_index, dtype=np.int64),
            "edge_attr": np.asarray(edge_attr, dtype=np.float32),
            "src_node_idx": src_idx,
            "dst_node_idx": dst_idx,
            "candidate_uplink_edges": cand_first_edges,
            "candidate_next_nodes": cand_next_nodes,
            "candidate_paths": cand_paths,
            "candidate_node_paths": cand_node_paths,
            "candidate_uplink_names": cand_uplink_names,
        }

    def infer_path_weights(
        self,
        graph_state_gt: Dict,
        five_tuple: Dict,
        return_meta: bool = False,
        explore_noise: float = 0.0,
    ) -> Tuple[Optional[Dict[str, float]], Optional[int], Optional[Dict]]:
        """
        Suy luận trọng số đa đường thời gian thực cho AI Server kèm tuyến End-to-End tường minh.
        Khi `return_meta=True` và `explore_noise > 0`, áp dụng nhiễu khám phá có chặn (<= 5% biên độ, xác suất 15%)
        xung quanh kỳ vọng softmax để an toàn trên mạng thật nhưng vẫn giữ gradient PPO ổn định.
        Trả về: (path_weights_dict, selected_uplink_port_1based, meta_with_routing_plan)
        """
        obs = self.build_live_obs_from_graph_state(graph_state_gt, five_tuple)
        if obs is None:
            return None, None, None

        if return_meta:
            self.net.eval()
            with torch.no_grad():
                det_weights, alpha, value = self.net.forward_policy(obs)
                w_vec = det_weights.clone()
                if explore_noise > 0.0 and float(np.random.random()) < 0.15:
                    noise = torch.empty_like(w_vec).uniform_(-float(explore_noise), float(explore_noise))
                    w_vec = torch.clamp(w_vec + noise, min=1e-4)
                    w_vec = w_vec / w_vec.sum()
                else:
                    w_vec = torch.clamp(w_vec, min=1e-4)
                    w_vec = w_vec / w_vec.sum()
                dist = Dirichlet(alpha)
                log_prob = float(dist.log_prob(w_vec).item())
                weights = w_vec.cpu().numpy().astype(np.float32)
                val_f = float(value.item())
            meta = {
                "obs": obs,
                "action": weights,
                "log_prob": log_prob,
                "value": val_f,
            }
        else:
            self.net.eval()
            with torch.inference_mode():
                logits, _ = self.net.encode_state(obs, compute_value=False)
                weights = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
            meta = {}

        k = len(weights)
        if k == 2:
            w1 = round(float(weights[0]), 4)
            w2 = round(max(1.0 - w1, 0.0), 4)
            path_weights = {"path_c1": w1, "path_c2": w2}
        else:
            path_weights = {f"path_u{i+1}": round(float(weights[i]), 4) for i in range(k)}

        uplink_names = obs.get("candidate_uplink_names") or [f"u{i+1}" for i in range(k)]
        node_paths = obs.get("candidate_node_paths") or [[] for _ in range(k)]
        norm_w = [round(float(weights[i]), 4) for i in range(k)]
        if k == 2:
            norm_w[1] = round(max(1.0 - norm_w[0], 0.0), 4)

        meta["routing_plan"] = {
            "uplink_neighbor_weights": {uplink_names[i]: norm_w[i] for i in range(k)},
            "explicit_paths": [
                {
                    "uplink_neighbor": uplink_names[i],
                    "weight": norm_w[i],
                    "hops": node_paths[i],
                }
                for i in range(k)
            ],
        }

        best_idx = int(np.argmax(weights)) + 1
        return path_weights, best_idx, meta

    def save_checkpoint(self, path: str, extra_meta: Optional[Dict] = None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "state_dict": self.net.state_dict(),
            "hyperparams": self.hp.__dict__,
            "meta": extra_meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str, topology_config_path: Optional[str] = None) -> "PPOAgent":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        hp_dict = payload.get("hyperparams", {})
        hp = PPOHyperParams(**hp_dict)
        agent = cls(hp=hp, topology_config_path=topology_config_path)
        agent.net.load_state_dict(payload["state_dict"])
        agent.net.eval()
        return agent
