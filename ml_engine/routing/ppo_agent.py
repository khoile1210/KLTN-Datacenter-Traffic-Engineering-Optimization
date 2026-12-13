#!/usr/bin/env python3
"""
PPO Actor-Critic với Edge/Path-Scoring Head tích hợp EdgeAwareGAT (WP06 v2).

Cải tiến kiến trúc cốt lõi:
  1. Decoupled Actor-Critic GAT:
     - `actor_gat` và `critic_gat` tách riêng hoàn toàn (2 optimizer + 2 grad_clip độc lập),
       chấm dứt tình trạng Value Loss gradient phá hỏng biểu diễn Actor.
     - Khi suy luận live (`compute_value=False`), `critic_gat` không chạy -> 0 ms chi phí thêm.
  2. Zero-Sum Logistic-Normal Policy trên siêu phẳng tổng bằng 0 (bậc tự do K - 1):
     - Actor xuất logit tâm hóa mu (sum(mu)=0) và log_sigma độc lập -> lấy mẫu u ~ N(mu, sigma^2 P)
       rồi chiếu qua w = softmax(u) in Delta^{K-1}.
     - Entropy Gaussian bất biến theo mu và K -> triệt tiêu lực kéo ngược về 50/50 và kỳ dị biên Dirichlet.
  3. Cross-Path Contrastive Features + Critic Candidate Summary:
     - Thống nhất chọn bottleneck theo áp suất tổng hợp (util + 0.35*q + 0.25*ecn + 0.50*drop).
     - Đưa đặc trưng chênh lệch tương đối giữa các nhánh ứng viên và tận dụng thật `edge_emb` từ GAT.
     - Không dùng đặc trưng không có ở live (`demand_mbps`), bảo đảm 100% khớp Train/Live.
  4. Chuẩn hóa PPO: Truncated GAE Bootstrap, RunningMeanStd Return Scaling, Clipped Huber Value Loss,
     Mini-Batch Shuffled Epochs, Target KL Early Stopping, Orthogonal Init và KL Anchor cho Online FT.
"""

from collections import deque
from dataclasses import dataclass
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_engine.routing.gat_model import EdgeAwareGAT
from ml_engine.routing.reward_functions import R4RewardState


@dataclass
class PPOHyperParams:
    node_in_dim: int = 5
    edge_in_dim: int = 6
    hidden_dim: int = 48
    critic_hidden_dim: int = 32
    num_heads: int = 4
    critic_num_heads: int = 2
    gamma: float = 0.70
    gae_lambda: float = 0.90
    cf_adv_coef: float = 0.50
    clip_eps: float = 0.20
    value_clip_eps: float = 0.20
    target_kl: float = 0.025
    lr: float = 3e-4
    critic_lr: float = 1e-3
    value_coef: float = 0.50
    entropy_coef: float = 0.004
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 64
    min_sigma: float = 0.05
    max_sigma: float = 0.75
    init_sigma: float = 0.30
    logit_bound: float = 6.0
    min_concentration: float = 0.25
    reward_mode: str = "r4"
    u0: float = 0.75
    beta: float = 4.0
    kappa: float = 4.0
    phys_logit_bound: float = 0.65


class RunningMeanStd:
    """Theo dõi mean/std trượt theo Welford để chuẩn hóa thang Value Loss ổn định."""

    def __init__(self, epsilon: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = float(epsilon)

    def update(self, x: np.ndarray):
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.size == 0:
            return
        batch_mean = float(np.mean(arr))
        batch_var = float(np.var(arr))
        batch_count = float(arr.size)

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = max(m2 / tot_count, 1e-6)
        self.count = tot_count

    @property
    def std(self) -> float:
        return float(math.sqrt(max(self.var, 1e-6)))

    def state_dict(self) -> Dict[str, float]:
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load_state_dict(self, state: Optional[Dict]):
        if not state:
            return
        self.mean = float(state.get("mean", 0.0))
        self.var = max(float(state.get("var", 1.0)), 1e-6)
        self.count = max(float(state.get("count", 1e-4)), 1e-4)


def _orthogonal_init(module: nn.Module, gain: float = math.sqrt(2.0)):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)


DEAD_CAP_NORM_THRESHOLD = 1e-4


def _compute_path_stats(
    edge_attr: torch.Tensor,
    cand_paths: List[List[int]],
    cand_first_edges: List[int],
    ea_np: Optional[np.ndarray] = None,
) -> Tuple[List[int], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Trích xuất thống kê 14D từng nhánh ứng viên (WP06 v3) và tổng hợp 18D cho Critic.
    Tính trực tiếp bằng NumPy để giảm 40+ lệnh dispatch tensor siêu nhỏ xuống 1 lần chuyển Tensor (< 0.05 ms).
    """
    ea = ea_np if ea_np is not None else edge_attr.detach().cpu().numpy()
    k = len(cand_paths)
    pm_np = np.empty((k, 14), dtype=np.float32)
    bottleneck_edges: List[int] = [0] * k
    alive_np = np.ones(k, dtype=bool)

    for k_i, p_edges in enumerate(cand_paths):
        ea_p = ea[p_edges]  # [L, 6]
        u_col = ea_p[:, 0]
        c_col = ea_p[:, 1]
        d_col = ea_p[:, 2]
        q_col = ea_p[:, 4]
        e_col = ea_p[:, 5]

        min_cap = float(c_col.min())
        is_dead = min_cap <= DEAD_CAP_NORM_THRESHOLD
        alive_np[k_i] = not is_dead

        fbw = np.maximum(c_col * (1.0 - np.clip(u_col, 0.0, 1.0)), 0.0)
        min_fbw = float(fbw.min())
        mean_fbw = float(fbw.mean())

        pressures = u_col + 0.35 * q_col + 0.25 * e_col + 0.50 * d_col
        if is_dead:
            pressures = pressures + np.where(c_col <= DEAD_CAP_NORM_THRESHOLD, 10.0, 0.0)
        b_local = int(np.argmax(pressures))
        bottleneck_edges[k_i] = int(p_edges[b_local])

        pm_np[k_i, 0] = float(u_col[b_local])
        pm_np[k_i, 1] = float(c_col[b_local])
        pm_np[k_i, 2] = float(d_col[b_local])
        pm_np[k_i, 3] = float(q_col.max())
        pm_np[k_i, 4] = float(e_col.max())
        pm_np[k_i, 5] = float(pressures[b_local])
        pm_np[k_i, 6] = float(u_col.mean())
        pm_np[k_i, 7] = float(q_col.mean())
        pm_np[k_i, 8] = float(e_col.mean())
        pm_np[k_i, 9] = min(len(p_edges) / 6.0, 1.0)
        pm_np[k_i, 10] = min_fbw
        pm_np[k_i, 11] = mean_fbw
        pm_np[k_i, 12] = min_cap
        pm_np[k_i, 13] = 1.0 if is_dead else 0.0

    if not np.any(alive_np):
        alive_np[:] = True

    # Cột 11: tỷ trọng băng thông rảnh bất biến thang đo O(1): free_bw_share = min_free_bw / sum_alive(min_free_bw)
    alive_f = alive_np.astype(np.float32)
    min_fbw_alive = pm_np[:, 10] * alive_f
    fbw_sum = float(min_fbw_alive.sum())
    if fbw_sum > 1e-8:
        pm_np[:, 11] = min_fbw_alive / fbw_sum
    else:
        pm_np[:, 11] = alive_f / max(float(alive_f.sum()), 1.0)

    key_cols = pm_np[:, [0, 3, 4, 5, 11, 13]]  # [K, 6]
    cand_summary_np = np.concatenate(
        [key_cols.min(axis=0), key_cols.max(axis=0), key_cols.mean(axis=0)],
        axis=0,
    ).astype(np.float32)

    pm_stack = torch.from_numpy(pm_np)
    cand_summary = torch.from_numpy(cand_summary_np)
    alive_mask = torch.from_numpy(alive_np)
    if edge_attr.device.type != "cpu":
        dev = edge_attr.device
        pm_stack = pm_stack.to(dev)
        cand_summary = cand_summary.to(dev)
        alive_mask = alive_mask.to(dev)
    return bottleneck_edges, pm_stack, cand_summary, alive_mask


class GatPpoActorCritic(nn.Module):
    """Mạng Actor-Critic tách tháp với EdgeAwareGAT, đặc trưng free_bw 14D & Hard Dead-Link Masking (WP06 v3)."""

    def __init__(self, hp: Optional[PPOHyperParams] = None):
        super().__init__()
        self.hp = hp or PPOHyperParams()
        ah = int(self.hp.hidden_dim)
        ch = int(self.hp.critic_hidden_dim)
        edge_enc_dim = max(ah // 2, 8)

        # Tháp Actor độc lập
        self.actor_gat = EdgeAwareGAT(
            node_in_dim=self.hp.node_in_dim,
            edge_in_dim=self.hp.edge_in_dim,
            hidden_dim=ah,
            num_heads=self.hp.num_heads,
            dropout=0.0,
        )

        # Tháp Critic độc lập (chỉ chạy khi train / compute_value=True)
        self.critic_gat = EdgeAwareGAT(
            node_in_dim=self.hp.node_in_dim,
            edge_in_dim=self.hp.edge_in_dim,
            hidden_dim=ch,
            num_heads=self.hp.critic_num_heads,
            dropout=0.0,
        )

        # Kiến trúc Dual-Branch Path-Pooled GAT-First + Bounded Physical Calibration (WP06 v3):
        #   1. Tháp đồ thị chính `gat_scorer`: gom thông điệp truyền tin đa chặng thuần h_msg = h2 - h0
        #      dọc TOÀN BỘ các switch trung gian trên từng nhánh ứng viên [ag, core, agg_dst] (mean + max + rel),
        #      loại bỏ hoàn toàn đường tắt CPU/RAM giả lập và nhìn rõ nghẽn ở mọi chặng 1/2/3/4.
        #   2. Tháp hiệu chuẩn vật lý có biên `phys_scorer`: nhận free_bw_share 14D + e_bottle (giới hạn ±phys_logit_bound=0.65)
        #      giúp tinh chỉnh sắc nét dung lượng/ECN mà vẫn bảo toàn đóng góp trội của tầng GAT.
        gat_feat_dim = 6 * ah
        self.gat_scorer = nn.Sequential(
            nn.Linear(gat_feat_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Linear(48, 1),
        )
        self.gat_scorer.apply(lambda m: _orthogonal_init(m, gain=math.sqrt(2.0)))
        _orthogonal_init(self.gat_scorer[-1], gain=0.01)

        phys_feat_dim = 2 * self.hp.edge_in_dim + edge_enc_dim + 42
        self.phys_scorer = nn.Sequential(
            nn.Linear(phys_feat_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.phys_scorer.apply(lambda m: _orthogonal_init(m, gain=math.sqrt(2.0)))
        _orthogonal_init(self.phys_scorer[-1], gain=0.01)
        self.phys_logit_bound = float(getattr(self.hp, "phys_logit_bound", 0.65))

        init_s = min(max(float(self.hp.init_sigma), self.hp.min_sigma), self.hp.max_sigma)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(init_s), dtype=torch.float32))

        # Critic nhận [c_graph_emb (ch), c_src (ch), c_dst (ch), cand_summary (18)]
        critic_in_dim = 3 * ch + 18
        self.critic = nn.Sequential(
            nn.Linear(critic_in_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Linear(48, 1),
        )
        self.critic.apply(lambda m: _orthogonal_init(m, gain=math.sqrt(2.0)))
        _orthogonal_init(self.critic[-1], gain=1.0)

    @property
    def gat(self) -> EdgeAwareGAT:
        return self.actor_gat

    def actor_parameters(self):
        return (
            list(self.actor_gat.parameters())
            + list(self.gat_scorer.parameters())
            + list(self.phys_scorer.parameters())
            + [self.log_sigma]
        )

    def critic_parameters(self):
        return list(self.critic_gat.parameters()) + list(self.critic.parameters())

    def encode_state(
        self,
        obs: Dict,
        compute_value: bool = True,
        pm_dropout_mask: bool = False,
    ):
        """Mã hóa đồ thị theo kiến trúc Dual-Branch GAT-First + Bounded Physical Calibration."""
        x_np = np.asarray(obs["node_features"], dtype=np.float32)
        ei_np = np.asarray(obs["edge_index"], dtype=np.int64)
        ea_np = np.asarray(obs["edge_attr"], dtype=np.float32)

        x = torch.from_numpy(x_np)
        edge_index = torch.from_numpy(ei_np)
        edge_attr = torch.from_numpy(ea_np)

        src_idx = int(obs["src_node_idx"])
        dst_idx = int(obs["dst_node_idx"])
        cand_paths = obs["candidate_paths"]
        cand_nexts = obs["candidate_next_nodes"]
        cand_first_edges = obs["candidate_uplink_edges"]
        k = len(cand_paths)

        b_edges, pm_stack, cand_summary, alive_mask = _compute_path_stats(
            edge_attr, cand_paths, cand_first_edges, ea_np=ea_np
        )

        # 1. Tháp Actor GAT (fast-path: tính 1 lượt h_msg = d1 + d2 và e_emb, bỏ qua graph_proj & duplicate node_encoder)
        h_msg, edge_emb = self.actor_gat.forward_msg_and_edge(x, edge_index, edge_attr)

        next_idx_t = torch.as_tensor(cand_nexts, dtype=torch.long, device=x.device)
        first_e_t = torch.as_tensor(cand_first_edges, dtype=torch.long, device=x.device)
        b_edge_t = torch.as_tensor(b_edges, dtype=torch.long, device=x.device)

        h_msg_next = h_msg.index_select(0, next_idx_t)
        # Gom thông điệp GAT dọc toàn bộ nút trung gian trên từng nhánh ứng viên [ag, core, agg_dst] (chỉ số NumPy không gọi PyTorch loop)
        ei_dst = ei_np[1]
        path_msg_means = []
        path_msg_maxs = []
        for p_edges in cand_paths:
            transit_edges = p_edges[:-1] if len(p_edges) > 1 else p_edges
            n_ids = ei_dst[transit_edges]
            h_p = h_msg[n_ids]
            if h_p.size(0) == 1:
                v0 = h_p[0]
                path_msg_means.append(v0)
                path_msg_maxs.append(v0)
            else:
                path_msg_means.append(h_p.mean(dim=0))
                path_msg_maxs.append(h_p.max(dim=0).values)
        h_path_mean = torch.stack(path_msg_means, dim=0)  # [K, ah]
        h_path_max = torch.stack(path_msg_maxs, dim=0)    # [K, ah]
        h_path_mean_rel = h_path_mean - h_path_mean.mean(dim=0, keepdim=True)
        h_path_max_rel = h_path_max - h_path_max.mean(dim=0, keepdim=True)
        h_pair = (h_msg[src_idx] - h_msg[dst_idx]).unsqueeze(0).expand(k, -1)

        gat_stack = torch.cat(
            [h_msg_next, h_path_mean, h_path_mean_rel, h_path_max, h_path_max_rel, h_pair],
            dim=-1,
        )  # [K, 6*ah]
        logits_gat = self.gat_scorer(gat_stack).squeeze(-1)  # [K]

        # 2. Nhánh hiệu chuẩn vật lý có biên (±0.70): giữ độ chính xác free_bw/ECN nhưng không lấn át GAT
        e_first = edge_attr.index_select(0, first_e_t)
        e_bottle = edge_attr.index_select(0, b_edge_t)
        e_bottle_emb = edge_emb.index_select(0, b_edge_t)

        pm_eff = pm_stack
        e_bot_eff = e_bottle
        e_bot_emb_eff = e_bottle_emb
        if pm_dropout_mask:
            keep_dead = pm_stack[:, 13:14]
            pm_eff = torch.cat([torch.zeros_like(pm_stack[:, :13]), keep_dead], dim=-1)
            e_bot_eff = torch.zeros_like(e_bottle)
            e_bot_emb_eff = torch.zeros_like(e_bottle_emb)

        pm_rel_mean = pm_eff - pm_eff.mean(dim=0, keepdim=True)
        pm_rel_min = pm_eff - pm_eff.min(dim=0, keepdim=True).values

        phys_stack = torch.cat(
            [
                e_first,
                e_bot_eff,
                e_bot_emb_eff,
                pm_eff,
                pm_rel_mean,
                pm_rel_min,
            ],
            dim=-1,
        )  # [K, phys_feat_dim]
        phys_raw = self.phys_scorer(phys_stack).squeeze(-1)  # [K]
        alive_f = alive_mask.to(phys_raw.dtype)
        phys_c = (phys_raw - (phys_raw * alive_f).sum() / alive_f.sum().clamp(min=1.0)) * alive_f
        p_bound = float(getattr(self, "phys_logit_bound", 0.65))
        logits_phys = p_bound * torch.tanh(phys_c / p_bound)

        logits = logits_gat + logits_phys  # [K]

        if not compute_value:
            return logits, None, alive_mask

        # 3. Tháp Critic GAT độc lập (+ tóm tắt 18D các nhánh ứng viên)
        c_node_emb, _, c_graph_emb = self.critic_gat(x, edge_index, edge_attr)
        state_ctx = torch.cat(
            [c_graph_emb, c_node_emb[src_idx], c_node_emb[dst_idx], cand_summary],
            dim=-1,
        )
        value = self.critic(state_ctx).squeeze(-1)
        return logits, value, alive_mask

    def forward_policy(
        self,
        obs: Dict,
        compute_value: bool = True,
        pm_dropout_mask: bool = False,
    ):
        """
        Trả về (det_weights, masked_centered_mu, sigma, value, alive_mask) của Zero-Sum Logistic-Normal:
          - Hard Action Masking: mọi nhánh đứt (min_cap <= 1e-4) bị khóa logit = -1e9 -> w_dead = 0.0000 tuyệt đối.
          - Tâm hóa mu trên siêu phẳng tổng bằng 0 chỉ của các nhánh sống với biên ±logit_bound (±6.0).
        """
        logits, value, alive_mask = self.encode_state(
            obs, compute_value=compute_value, pm_dropout_mask=pm_dropout_mask
        )
        bound = float(getattr(self.hp, "logit_bound", 6.0))
        alive_f = alive_mask.to(logits.dtype)
        n_alive = alive_f.sum().clamp(min=1.0)

        mean_a1 = (logits * alive_f).sum() / n_alive
        mu_a = (logits - mean_a1) * alive_f
        mu_a = bound * torch.tanh(mu_a / bound)
        mean_a2 = (mu_a * alive_f).sum() / n_alive
        mu_centered = (mu_a - mean_a2) * alive_f

        neg_inf = logits.new_full(logits.shape, -1e9)
        mu = torch.where(alive_mask, mu_centered, neg_inf)

        sigma = torch.clamp(
            torch.exp(self.log_sigma),
            min=float(self.hp.min_sigma),
            max=float(self.hp.max_sigma),
        )
        det_weights = F.softmax(mu, dim=-1)
        det_weights = torch.where(alive_mask, det_weights, torch.zeros_like(det_weights))
        det_weights = det_weights / det_weights.sum().clamp(min=1e-9)
        return det_weights, mu, sigma, value, alive_mask


def zero_sum_log_prob(
    u: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    alive_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Log-density chính xác của Gaussian đẳng hướng trên siêu phẳng H_0 của các nhánh sống (chiều |A| - 1)."""
    if alive_mask is not None:
        u_sub = u[alive_mask]
        mu_sub = mu[alive_mask]
    else:
        u_sub = u
        mu_sub = mu
    k = int(u_sub.numel())
    if k <= 1:
        return mu.new_tensor(0.0)
    dof = float(k - 1)
    u_c = u_sub - u_sub.mean()
    mu_c = mu_sub - mu_sub.mean()
    diff_sq = torch.sum((u_c - mu_c) ** 2)
    return (
        -0.5 * diff_sq / (sigma * sigma)
        - 0.5 * dof * math.log(2.0 * math.pi)
        - dof * torch.log(sigma)
    )


def zero_sum_entropy_per_dof(sigma: torch.Tensor) -> torch.Tensor:
    """Entropy vi phân chuẩn hóa theo bậc tự do (bất biến hoàn toàn với mu và K)."""
    return 0.5 * math.log(2.0 * math.pi * math.e) + torch.log(sigma)


def zero_sum_kl_per_dof(
    mu_p: torch.Tensor,
    sigma_p: torch.Tensor,
    mu_q: torch.Tensor,
    sigma_q: torch.Tensor,
    alive_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """KL divergence D_KL(P || Q) / (|A| - 1) dạng đóng trên siêu phẳng H_0 của các nhánh sống."""
    if alive_mask is not None:
        mp = mu_p[alive_mask]
        mq = mu_q[alive_mask]
    else:
        mp = mu_p
        mq = mu_q
    k = int(mp.numel())
    if k <= 1:
        return mu_p.new_tensor(0.0)
    dof = float(k - 1)
    mu_diff_sq = torch.sum(((mp - mp.mean()) - (mq - mq.mean())) ** 2)
    return (
        torch.log(sigma_q / sigma_p)
        + (sigma_p * sigma_p) / (2.0 * sigma_q * sigma_q)
        - 0.5
        + mu_diff_sq / (2.0 * dof * sigma_q * sigma_q)
    )


class PPOAgent:
    """
    Điều phối thu thập Rollout, tính GAE + Control-Variate, cập nhật PPO tách rời Actor/Critic
    và chạy Suy luận Thời gian thực / Online Fine-Tuning an toàn.
    """

    def __init__(
        self,
        hp: Optional[PPOHyperParams] = None,
        topology_config_path: Optional[str] = None,
    ):
        self.hp = hp or PPOHyperParams()
        self.net = GatPpoActorCritic(self.hp)
        self.actor_optimizer = torch.optim.Adam(
            self.net.actor_parameters(), lr=float(self.hp.lr), eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.net.critic_parameters(), lr=float(self.hp.critic_lr), eps=1e-5
        )
        # Giữ thuộc tính `optimizer` làm alias tương thích ngược với code cũ
        self.optimizer = self.actor_optimizer
        self.ret_rms = RunningMeanStd()
        self.reward_state = R4RewardState()
        self.last_raw_u: Optional[np.ndarray] = None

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
        det_weights, mu, sigma, value, alive_mask = self.net.forward_policy(obs, compute_value=True)
        n_alive = int(alive_mask.sum().item())
        if deterministic or n_alive <= 1:
            u = mu
            weights = det_weights
        else:
            eps = torch.randn_like(mu) * alive_mask.to(mu.dtype)
            eps_mean = eps.sum() / float(n_alive)
            eps_c = (eps - eps_mean) * alive_mask.to(mu.dtype)
            u_a = mu + sigma * eps_c
            u_a_mean = (u_a * alive_mask.to(mu.dtype)).sum() / float(n_alive)
            u_centered = (u_a - u_a_mean) * alive_mask.to(mu.dtype)
            u = torch.where(alive_mask, u_centered, mu.new_full(mu.shape, -1e9))
            weights = F.softmax(u, dim=-1)
            weights = torch.where(alive_mask, weights, torch.zeros_like(weights))
            weights = weights / weights.sum().clamp(min=1e-9)
        log_prob = zero_sum_log_prob(u, mu, sigma, alive_mask=alive_mask)
        self.last_raw_u = u.cpu().numpy().astype(np.float32)
        return weights.cpu().numpy().astype(np.float32), float(log_prob.item()), float(value.item())

    def _compute_value_only(self, obs: Dict) -> float:
        with torch.no_grad():
            _, val, _ = self.net.encode_state(obs, compute_value=True)
            return float(val.item())

    def bc_warmstart_step(
        self,
        batch_obs: List[Dict],
        batch_targets: List[np.ndarray],
        lr: float = 1e-3,
        pm_dropout_prob: float = 0.25,
        l2_mu_coef: float = 1e-4,
    ) -> Dict[str, float]:
        """
        Pha 1A Behavior Cloning Warm-Start từ Water-Filling Oracle:
        Tối ưu D_KL(w* || pi_theta(. | s)) chỉ trên các nhánh sống, kèm Modality Dropout
        nhẹ trên `pm_stack` (25%) để ép `actor_gat.gat1/gat2` học truyền tin đa chặng thật.
        """
        if not batch_obs:
            return {"bc_kl_loss": 0.0, "bc_mae": 0.0}
        self.net.train()
        old_lrs = [pg["lr"] for pg in self.actor_optimizer.param_groups]
        for pg in self.actor_optimizer.param_groups:
            pg["lr"] = float(lr)
        try:
            self.actor_optimizer.zero_grad()
            total_loss = None
            tot_kl = 0.0
            tot_mae = 0.0
            n_valid = 0
            for obs, target_np in zip(batch_obs, batch_targets):
                drop_pm = bool(pm_dropout_prob > 0.0 and np.random.random() < pm_dropout_prob)
                det_w, mu, _, _, alive_mask = self.net.forward_policy(
                    obs, compute_value=False, pm_dropout_mask=drop_pm
                )
                n_alive = int(alive_mask.sum().item())
                if n_alive <= 1:
                    continue
                t_vec = torch.from_numpy(np.asarray(target_np, dtype=np.float32))
                t_a = t_vec[alive_mask].clamp(min=0.0)
                t_sum = t_a.sum()
                if float(t_sum.item()) <= 1e-9:
                    t_a = torch.full_like(t_a, 1.0 / float(n_alive))
                else:
                    t_a = t_a / t_sum
                mu_a = mu[alive_mask]
                log_pi_a = F.log_softmax(mu_a, dim=-1)
                kl_i = torch.sum(t_a * (torch.log(t_a.clamp(min=1e-7)) - log_pi_a))
                reg_i = float(l2_mu_coef) * torch.mean(mu_a * mu_a)
                loss_i = kl_i + reg_i
                total_loss = loss_i if total_loss is None else (total_loss + loss_i)
                tot_kl += float(kl_i.item())
                tot_mae += float(torch.mean(torch.abs(det_w.detach()[alive_mask] - t_a)).item())
                n_valid += 1
            if total_loss is not None and n_valid > 0:
                (total_loss / float(n_valid)).backward()
                nn.utils.clip_grad_norm_(self.net.actor_parameters(), float(self.hp.max_grad_norm))
                self.actor_optimizer.step()
            return {
                "bc_kl_loss": tot_kl / max(n_valid, 1),
                "bc_mae": tot_mae / max(n_valid, 1),
            }
        finally:
            for pg, prev_lr in zip(self.actor_optimizer.param_groups, old_lrs):
                pg["lr"] = prev_lr

    def critic_warmup_update(self, trajectory: List[Dict], epochs: int = 4) -> Dict[str, float]:
        """
        Pha 1B Critic Warm-Up: Đóng băng tuyệt đối Actor, chỉ huấn luyện Critic GAT + Head
        và RunningMeanStd khớp thang Value của policy BC trước khi mở khóa PPO Fine-Tuning.
        """
        if not trajectory:
            return {"value_loss": 0.0}
        self.net.train()
        n_steps = len(trajectory)
        rewards = [float(t["reward"]) for t in trajectory]
        values = [float(t["value"]) for t in trajectory]
        dones = [bool(t.get("done", False)) for t in trajectory]
        terms = [bool(t.get("terminated", False)) for t in trajectory]

        advantages = np.zeros(n_steps, dtype=np.float32)
        gae = 0.0
        for idx in reversed(range(n_steps)):
            if terms[idx]:
                next_val, mask_boot, mask_cont = 0.0, 0.0, 0.0
            elif dones[idx]:
                next_obs = trajectory[idx].get("next_obs")
                next_val = self._compute_value_only(next_obs) if next_obs is not None else 0.0
                mask_boot = 1.0 if next_obs is not None else 0.0
                mask_cont = 0.0
            else:
                next_val = values[idx + 1] if (idx + 1) < n_steps else 0.0
                mask_boot = 1.0 if (idx + 1) < n_steps else 0.0
                mask_cont = 1.0
            delta = rewards[idx] + self.hp.gamma * next_val * mask_boot - values[idx]
            gae = delta + self.hp.gamma * self.hp.gae_lambda * mask_cont * gae
            advantages[idx] = gae

        returns = advantages + np.asarray(values, dtype=np.float32)
        self.ret_rms.update(returns)
        ret_scale = max(float(self.ret_rms.std), 1e-2)

        critic_params = self.net.critic_parameters()
        mb_size = max(1, min(int(self.hp.minibatch_size), n_steps))
        tot_vl = 0.0
        n_items = 0
        for _ in range(max(int(epochs), 1)):
            perm = np.random.permutation(n_steps)
            for start in range(0, n_steps, mb_size):
                mb_idx = perm[start : start + mb_size]
                if len(mb_idx) == 0:
                    continue
                self.critic_optimizer.zero_grad()
                mb_loss = None
                for i_raw in mb_idx:
                    idx = int(i_raw)
                    obs = trajectory[idx]["obs"]
                    ret_t = torch.tensor(float(returns[idx]), dtype=torch.float32)
                    _, val_pred, _ = self.net.encode_state(obs, compute_value=True)
                    v_loss_i = float(self.hp.value_coef) * F.smooth_l1_loss(
                        val_pred / ret_scale, ret_t / ret_scale, beta=1.0
                    )
                    mb_loss = v_loss_i if mb_loss is None else (mb_loss + v_loss_i)
                    tot_vl += float(v_loss_i.item())
                    n_items += 1
                (mb_loss / float(len(mb_idx))).backward()
                nn.utils.clip_grad_norm_(critic_params, float(self.hp.max_grad_norm))
                self.critic_optimizer.step()
        c_r2, c_nrmse = self._eval_critic_fit(trajectory, returns)
        return {"value_loss": tot_vl / max(n_items, 1), "critic_r2": c_r2, "critic_nrmse": c_nrmse}

    def project_log_sigma(self, max_sigma: float) -> float:
        """Chiếu tham số log_sigma về vùng hợp lệ [min_sigma, min(max_sigma, hp.max_sigma)] sau gradient step."""
        lo = math.log(max(float(self.hp.min_sigma), 1e-4))
        hi_sig = max(min(float(max_sigma), float(self.hp.max_sigma)), float(self.hp.min_sigma))
        hi = math.log(max(hi_sig, 1e-4))
        with torch.no_grad():
            self.net.log_sigma.data.clamp_(lo, hi)
        return float(torch.exp(self.net.log_sigma).item())

    def soft_reset_ret_rms_for_online(self, max_count: float = 32.0):
        """Giảm trọng số quán tính ret_rms.count để thang Value thích nghi nhanh khi chuyển sang Online FT."""
        self.ret_rms.count = float(min(float(self.ret_rms.count), float(max_count)))

    @torch.no_grad()
    def _eval_critic_fit(self, trajectory: List[Dict], returns: np.ndarray) -> Tuple[float, float]:
        """Đo hệ số giải thích Critic R² và NRMSE trên mẫu returns thực tế."""
        n = len(trajectory)
        if n < 2:
            return 0.0, 1.0
        idxs = np.linspace(0, n - 1, min(n, 128), dtype=int)
        preds, targs = [], []
        was_train = self.net.training
        self.net.eval()
        for i in idxs:
            _, v_p, _ = self.net.encode_state(trajectory[int(i)]["obs"], compute_value=True)
            preds.append(float(v_p.item()))
            targs.append(float(returns[int(i)]))
        if was_train:
            self.net.train()
        preds_arr = np.asarray(preds, dtype=np.float64)
        targs_arr = np.asarray(targs, dtype=np.float64)
        var_y = float(np.var(targs_arr))
        mse = float(np.mean((preds_arr - targs_arr) ** 2))
        if var_y <= 1e-12:
            return 0.0, float(math.sqrt(mse))
        return float(1.0 - mse / var_y), float(math.sqrt(mse) / max(math.sqrt(var_y), 1e-6))

    def update(
        self,
        trajectory: List[Dict],
        anchor_net: Optional[GatPpoActorCritic] = None,
        kl_anchor_coef: float = 0.0,
        sigma_cap: Optional[float] = None,
        entropy_coef_override: Optional[float] = None,
        mean_only_kl_anchor: bool = False,
    ) -> Dict[str, float]:
        """
        Cập nhật tách rời Actor-Critic bằng GAE (có bootstrap khi truncated),
        RunningMeanStd Value Scaling, Clipped Huber Value Loss, Mini-Batch & Target KL Early Stopping.
        """
        if not trajectory:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "sigma": float(torch.clamp(torch.exp(self.net.log_sigma), self.hp.min_sigma, self.hp.max_sigma).item()),
                "grad_norm_actor": 0.0,
                "grad_norm_critic": 0.0,
                "grad_ratio_c_a": 0.0,
                "kl_anchor": 0.0,
                "critic_r2": 0.0,
                "critic_nrmse": 1.0,
            }

        self.net.train()
        n_steps = len(trajectory)
        rewards = [float(t["reward"]) for t in trajectory]
        values = [float(t["value"]) for t in trajectory]
        dones = [bool(t.get("done", False)) for t in trajectory]
        terms = [bool(t.get("terminated", False)) for t in trajectory]

        # 1. GAE chuẩn xác phân biệt `terminated` vs `truncated` (bootstrap V(s_next) khi cắt tập)
        advantages = np.zeros(n_steps, dtype=np.float32)
        gae = 0.0
        for idx in reversed(range(n_steps)):
            done_i = dones[idx]
            term_i = terms[idx]
            if term_i:
                next_val = 0.0
                mask_boot = 0.0
                mask_cont = 0.0
            elif done_i:
                next_obs = trajectory[idx].get("next_obs")
                if next_obs is not None:
                    next_val = self._compute_value_only(next_obs)
                    mask_boot = 1.0
                else:
                    next_val = 0.0
                    mask_boot = 0.0
                mask_cont = 0.0  # Không rò rỉ GAE sang episode khác
            else:
                next_val = values[idx + 1] if (idx + 1) < n_steps else 0.0
                mask_boot = 1.0 if (idx + 1) < n_steps else 0.0
                mask_cont = 1.0

            delta = rewards[idx] + self.hp.gamma * next_val * mask_boot - values[idx]
            gae = delta + self.hp.gamma * self.hp.gae_lambda * mask_cont * gae
            advantages[idx] = gae

        returns = advantages + np.asarray(values, dtype=np.float32)
        self.ret_rms.update(returns)
        ret_scale = max(float(self.ret_rms.std), 1e-2)

        if n_steps > 1:
            adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        else:
            adv_norm = advantages.copy()

        # Kết hợp Control-Variate Counterfactual Advantage tức thì (chỉ cho R0/R1/R3; R2/R4/R5 đã tự chứa Regret đối chứng)
        has_cf = all("cf_delta" in t for t in trajectory)
        rmode_low = str(self.hp.reward_mode).strip().lower()
        if has_cf and n_steps > 1 and float(self.hp.cf_adv_coef) > 0.0 and rmode_low not in ("r2", "r4", "r5"):
            cf_arr = np.asarray([float(t["cf_delta"]) for t in trajectory], dtype=np.float32)
            cf_std = float(cf_arr.std())
            if cf_std > 1e-6:
                cf_norm = (cf_arr - cf_arr.mean()) / (cf_std + 1e-8)
                actor_advs = adv_norm + float(self.hp.cf_adv_coef) * cf_norm
                actor_advs = (actor_advs - actor_advs.mean()) / (actor_advs.std() + 1e-8)
            else:
                actor_advs = adv_norm
        else:
            actor_advs = adv_norm

        actor_params = self.net.actor_parameters()
        critic_params = self.net.critic_parameters()
        mb_size = max(1, min(int(self.hp.minibatch_size), n_steps))

        total_p_loss, total_v_loss, total_ent, total_kl, total_kl_anc = 0.0, 0.0, 0.0, 0.0, 0.0
        total_gn_act, total_gn_cri = 0.0, 0.0
        n_items = 0
        n_opt_steps = 0
        stop_early = False

        for _ in range(max(int(self.hp.ppo_epochs), 1)):
            if stop_early:
                break
            perm = np.random.permutation(n_steps)
            for start in range(0, n_steps, mb_size):
                mb_idx = perm[start : start + mb_size]
                if len(mb_idx) == 0:
                    continue

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()

                mb_actor_loss = None
                mb_critic_loss = None
                mb_kls = []

                for i_raw in mb_idx:
                    idx = int(i_raw)
                    tr = trajectory[idx]
                    obs = tr["obs"]
                    _, mu, sigma, val_pred, alive_mask = self.net.forward_policy(obs, compute_value=True)
                    n_alive = int(alive_mask.sum().item())
                    dof = float(max(n_alive - 1, 1))
                    if "raw_u" in tr and tr["raw_u"] is not None:
                        u_t = torch.from_numpy(np.asarray(tr["raw_u"], dtype=np.float32))
                    else:
                        act = np.clip(np.asarray(tr["action"], dtype=np.float32), 1e-5, 1.0)
                        u_np = np.log(act)
                        u_t = torch.from_numpy(u_np.astype(np.float32))

                    old_lp = float(tr["log_prob"])
                    old_val = float(tr["value"])
                    adv_t = float(actor_advs[idx])
                    ret_t = float(returns[idx])

                    # Dùng sigma trực tiếp trong đồ thị autograd (không torch.clamp) để không chặn gradient log_sigma;
                    # sau actor_optimizer.step() mới chiếu log_sigma về <= sigma_cap.
                    sigma_eff = sigma
                    ent_coef_eff = float(self.hp.entropy_coef if entropy_coef_override is None else entropy_coef_override)
                    if n_alive <= 1:
                        p_loss = mu.new_tensor(0.0)
                        ent_norm = mu.new_tensor(0.0)
                        kl_anc_t = mu.new_tensor(0.0)
                        approx_kl_i = 0.0
                    else:
                        new_lp = zero_sum_log_prob(u_t, mu, sigma_eff, alive_mask=alive_mask)
                        ent_norm = zero_sum_entropy_per_dof(sigma_eff)

                        log_ratio = torch.clamp(new_lp - old_lp, min=-10.0, max=10.0)
                        ratio = torch.exp(log_ratio)
                        surr1 = ratio * adv_t
                        surr2 = torch.clamp(ratio, 1.0 - self.hp.clip_eps, 1.0 + self.hp.clip_eps) * adv_t
                        p_loss = -torch.min(surr1, surr2)

                        kl_anc_t = mu.new_tensor(0.0)
                        if anchor_net is not None and kl_anchor_coef > 0.0:
                            with torch.no_grad():
                                _, mu_anc, sigma_anc, _, _ = anchor_net.forward_policy(obs, compute_value=False)
                            if mean_only_kl_anchor:
                                diff_m = (mu - mu_anc) * alive_mask.to(mu.dtype)
                                sig_base = sigma_eff.detach().clamp(min=1e-2)
                                kl_anc_t = (diff_m * diff_m).sum() / (2.0 * float(dof) * (sig_base * sig_base))
                            else:
                                kl_anc_t = zero_sum_kl_per_dof(
                                    mu, sigma_eff, mu_anc, sigma_anc, alive_mask=alive_mask
                                )
                        approx_kl_i = float(((ratio.detach() - 1.0) - log_ratio.detach()).item()) / dof

                    act_loss_i = p_loss - ent_coef_eff * ent_norm + float(kl_anchor_coef) * kl_anc_t

                    # Clipped Huber Value Loss trên thang chuẩn hóa RunningMeanStd
                    ret_tensor = torch.tensor(ret_t, dtype=torch.float32)
                    v_loss_unclipped = F.smooth_l1_loss(val_pred / ret_scale, ret_tensor / ret_scale, beta=1.0)
                    v_clipped = old_val + torch.clamp(
                        val_pred - old_val,
                        min=-float(self.hp.value_clip_eps) * ret_scale,
                        max=float(self.hp.value_clip_eps) * ret_scale,
                    )
                    v_loss_clipped = F.smooth_l1_loss(v_clipped / ret_scale, ret_tensor / ret_scale, beta=1.0)
                    v_loss_i = float(self.hp.value_coef) * torch.max(v_loss_unclipped, v_loss_clipped)

                    mb_actor_loss = act_loss_i if mb_actor_loss is None else (mb_actor_loss + act_loss_i)
                    mb_critic_loss = v_loss_i if mb_critic_loss is None else (mb_critic_loss + v_loss_i)

                    mb_kls.append(max(approx_kl_i, 0.0))

                    total_p_loss += float(p_loss.item())
                    total_v_loss += float(v_loss_i.item())
                    total_ent += float(ent_norm.item())
                    total_kl += max(approx_kl_i, 0.0)
                    total_kl_anc += float(kl_anc_t.item())
                    n_items += 1

                denom_mb = float(len(mb_idx))
                if mb_actor_loss is not None and mb_actor_loss.requires_grad:
                    (mb_actor_loss / denom_mb).backward()
                    gn_act = float(nn.utils.clip_grad_norm_(actor_params, float(self.hp.max_grad_norm)).item())
                    self.actor_optimizer.step()
                    if sigma_cap is not None:
                        self.project_log_sigma(float(sigma_cap))
                else:
                    gn_act = 0.0

                (mb_critic_loss / denom_mb).backward()
                gn_cri = float(nn.utils.clip_grad_norm_(critic_params, float(self.hp.max_grad_norm)).item())
                self.critic_optimizer.step()

                total_gn_act += gn_act
                total_gn_cri += gn_cri
                n_opt_steps += 1

                mean_mb_kl = float(np.mean(mb_kls)) if mb_kls else 0.0
                if n_steps >= 2 and float(self.hp.target_kl) > 0.0 and mean_mb_kl > float(self.hp.target_kl):
                    stop_early = True
                    break

        denom = max(n_items, 1)
        denom_opt = max(n_opt_steps, 1)
        avg_gn_act = total_gn_act / denom_opt
        avg_gn_cri = total_gn_cri / denom_opt
        cur_sigma = float(
            torch.clamp(torch.exp(self.net.log_sigma), self.hp.min_sigma, self.hp.max_sigma).item()
        )
        c_r2, c_nrmse = self._eval_critic_fit(trajectory, returns)
        return {
            "policy_loss": total_p_loss / denom,
            "value_loss": total_v_loss / denom,
            "entropy": total_ent / denom,
            "approx_kl": total_kl / denom,
            "kl_anchor": total_kl_anc / denom,
            "sigma": cur_sigma,
            "grad_norm_actor": avg_gn_act,
            "grad_norm_critic": avg_gn_cri,
            "grad_ratio_c_a": avg_gn_cri / max(avg_gn_act, 1e-9),
            "critic_r2": c_r2,
            "critic_nrmse": c_nrmse,
        }

    def online_fine_tune_batch(
        self,
        transitions: List[Dict],
        lr: float = 1e-4,
        ppo_epochs: int = 2,
        clip_eps: float = 0.10,
        anchor_net: Optional[GatPpoActorCritic] = None,
        kl_anchor_coef: float = 0.15,
        sigma_cap: Optional[float] = 0.08,
        mean_only_kl_anchor: bool = True,
        critic_lr: Optional[float] = None,
        critic_extra_epochs: int = 2,
    ) -> Dict[str, float]:
        """
        Pha 2 Online Fine-Tuning an toàn theo Mini-Batch từ Telemetry thực tế:
        - Đặt `done=True, terminated=True` (Contextual Bandit / 1-step MDP) cho từng luồng rời rạc.
        - Tính `value` ở luồng nền nếu transition từ hot-path chưa tính Critic (`value is None`).
        - Khóa Actor `lr <= 1e-4`, `clip_eps = 0.10`, chiếu `sigma <= 0.08`, neo Mean-Only KL tới bản pretrained,
          đồng thời dùng 1-Scalar EMA Bias Recalibration (1 DOF chống overfit 16 mẫu) + pha extra trên đầu MLP Critic.
        """
        if not transitions:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "kl_anchor": 0.0, "critic_r2": 0.0}
        self.net.eval()
        sanitized = []
        for tr in transitions:
            val_raw = tr.get("value")
            if val_raw is None:
                val_f = self._compute_value_only(tr["obs"])
            else:
                val_f = float(val_raw)
            sanitized.append(
                {
                    "obs": tr["obs"],
                    "action": np.asarray(tr["action"], dtype=np.float32),
                    "raw_u": np.asarray(tr["raw_u"], dtype=np.float32) if tr.get("raw_u") is not None else None,
                    "log_prob": float(tr["log_prob"]),
                    "value": val_f,
                    "reward": float(tr["reward"]),
                    "done": True,
                    "terminated": True,
                }
            )
        old_epochs = self.hp.ppo_epochs
        old_clip = self.hp.clip_eps
        old_lr_act = [pg["lr"] for pg in self.actor_optimizer.param_groups]
        old_lr_cri = [pg["lr"] for pg in self.critic_optimizer.param_groups]
        extra_ep = max(int(critic_extra_epochs), 0)
        try:
            self.ret_rms.count = float(min(float(self.ret_rms.count), 24.0))
            # 1-Scalar EMA Bias Recalibration (Opus PopArt-Lite: 1 DOF trên critic[-1].bias, không overfit 16 mẫu)
            if extra_ep > 0 and sanitized and hasattr(self.net, "critic") and len(self.net.critic) > 0:
                last_lin = self.net.critic[-1]
                if getattr(last_lin, "bias", None) is not None:
                    cur_vals = np.asarray([self._compute_value_only(tr["obs"]) for tr in sanitized], dtype=np.float64)
                    cur_rets = np.asarray([float(tr["reward"]) for tr in sanitized], dtype=np.float64)
                    bias_err = float(np.mean(cur_rets - cur_vals))
                    bias_step = float(max(-0.5, min(0.5, 0.45 * bias_err)))
                    with torch.no_grad():
                        last_lin.bias.add_(bias_step)
                    for idx_s, tr_s in enumerate(sanitized):
                        tr_s["value"] = float(cur_vals[idx_s] + bias_step)

            self.hp.ppo_epochs = max(int(ppo_epochs), 1)
            self.hp.clip_eps = float(min(old_clip, clip_eps))
            for pg in self.actor_optimizer.param_groups:
                pg["lr"] = min(float(pg["lr"]), float(lr))
            eff_critic_lr = (
                float(critic_lr)
                if critic_lr is not None
                else min(float(self.hp.critic_lr), max(float(lr) * 15.0, 4e-4))
            )
            for pg in self.critic_optimizer.param_groups:
                pg["lr"] = eff_critic_lr

            stats = self.update(
                sanitized,
                anchor_net=anchor_net,
                kl_anchor_coef=float(kl_anchor_coef),
                sigma_cap=sigma_cap,
                mean_only_kl_anchor=bool(mean_only_kl_anchor),
            )

            if extra_ep > 0 and sanitized:
                self.net.train()
                # Chỉ tinh chỉnh đầu MLP `self.net.critic` trong pha extra để chống overfit `critic_gat` trên 16 mẫu
                gat_req_prev = [p.requires_grad for p in self.net.critic_gat.parameters()]
                for p in self.net.critic_gat.parameters():
                    p.requires_grad_(False)
                head_params = list(self.net.critic.parameters())
                head_lr = min(max(eff_critic_lr * 2.5, 8e-4), 1.5e-3)
                for pg in self.critic_optimizer.param_groups:
                    pg["lr"] = head_lr
                try:
                    ret_scale = max(float(self.ret_rms.std), 0.05)
                    n_san = len(sanitized)
                    mb_size = max(1, min(n_san, int(self.hp.minibatch_size)))
                    tot_vl = 0.0
                    n_v_items = 0
                    for _ in range(extra_ep):
                        perm = np.random.permutation(n_san)
                        for start in range(0, n_san, mb_size):
                            mb_idx = perm[start : start + mb_size]
                            if len(mb_idx) == 0:
                                continue
                            self.critic_optimizer.zero_grad()
                            mb_loss = None
                            for i_raw in mb_idx:
                                tr = sanitized[int(i_raw)]
                                ret_t = torch.tensor(float(tr["reward"]), dtype=torch.float32)
                                _, val_pred, _ = self.net.encode_state(tr["obs"], compute_value=True)
                                v_loss_i = float(self.hp.value_coef) * F.smooth_l1_loss(
                                    val_pred / ret_scale, ret_t / ret_scale, beta=0.5
                                )
                                mb_loss = v_loss_i if mb_loss is None else (mb_loss + v_loss_i)
                                tot_vl += float(v_loss_i.item())
                                n_v_items += 1
                            (mb_loss / float(len(mb_idx))).backward()
                            nn.utils.clip_grad_norm_(head_params, float(self.hp.max_grad_norm))
                            self.critic_optimizer.step()
                finally:
                    for p, prev_rg in zip(self.net.critic_gat.parameters(), gat_req_prev):
                        p.requires_grad_(prev_rg)

                returns_np = np.asarray([float(tr["reward"]) for tr in sanitized], dtype=np.float32)
                c_r2, c_nrmse = self._eval_critic_fit(sanitized, returns_np)
                stats["critic_r2"] = c_r2
                stats["critic_nrmse"] = c_nrmse
                stats["value_loss"] = tot_vl / max(n_v_items, 1)

            return stats
        finally:
            self.hp.ppo_epochs = old_epochs
            self.hp.clip_eps = old_clip
            for pg, prev_lr in zip(self.actor_optimizer.param_groups, old_lr_act):
                pg["lr"] = prev_lr
            for pg, prev_lr in zip(self.critic_optimizer.param_groups, old_lr_cri):
                pg["lr"] = prev_lr

    def online_fine_tune_step(
        self,
        prev_obs: Dict,
        prev_action: np.ndarray,
        prev_lp: float,
        prev_val: float,
        immediate_reward: float,
    ):
        """Pha 2 Online Fine-Tuning nhẹ 1 bước (tương thích ngược)."""
        return self.online_fine_tune_batch(
            [
                {
                    "obs": prev_obs,
                    "action": np.asarray(prev_action, dtype=np.float32),
                    "log_prob": float(prev_lp),
                    "value": float(prev_val),
                    "reward": float(immediate_reward),
                    "done": True,
                    "terminated": True,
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
        # Chặn tuyệt đối Intra-Rack 1-hop (cùng Access switch): không tạo đích giả acc_fallback[0]
        if dst_name == src_name:
            return None
        if dst_name not in name_to_idx:
            return None

        src_idx = name_to_idx[src_name]
        dst_idx = name_to_idx[dst_name]

        adj_out: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(len(node_names))}
        for e_i, (u, v) in enumerate(zip(edge_index[0], edge_index[1])):
            if 0 <= u < len(node_names) and 0 <= v < len(node_names):
                adj_out[int(u)].append((int(v), int(e_i)))
        for u in adj_out:
            adj_out[u].sort(key=lambda item: node_names[item[0]])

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
        dst_tier = float(node_feats[dst_idx][0])
        uplinks = [(nxt, e_i) for nxt, e_i in adj_out[src_idx] if float(node_feats[nxt][0]) > src_tier]
        if not uplinks:
            if src_tier >= 0.9 and dst_tier < src_tier:
                # Extra-DC Reverse (Core -> Access/Agg): chỉ đi xuống tầng thấp hơn (Clos Valley-Free)
                uplinks = [(nxt, e_i) for nxt, e_i in adj_out[src_idx] if float(node_feats[nxt][0]) < src_tier]
            else:
                uplinks = adj_out[src_idx]
        if len(uplinks) < 2:
            return None

        cand_paths, cand_first_edges, cand_next_nodes = [], [], []
        cand_node_paths, cand_uplink_names = [], []
        cand_edge_name_paths, cand_pressures = [], []
        cand_max_qs, cand_max_ecns, cand_max_utils, cand_caps_mbps = [], [], [], []
        used_core_nodes = set()
        used_dst_agg_nodes = set()

        def _path_cost(edge_seq, node_seq):
            bot = max(
                float(edge_attr[e][0])
                + 0.35 * float(edge_attr[e][4])
                + 0.25 * float(edge_attr[e][5])
                + 0.50 * float(edge_attr[e][2])
                + (100.0 if float(edge_attr[e][1]) <= DEAD_CAP_NORM_THRESHOLD else 0.0)
                for e in edge_seq
            )
            overlap_pen_core = sum(
                2.5 for nid in node_seq[1:-1] if float(node_feats[nid][0]) >= 0.9 and nid in used_core_nodes
            )
            # Phạt đụng Aggregation đích trên nhánh Inter-Cluster (node_seq[2:-1], tier 0.3..0.85) để tách rời 2 Agg đích
            overlap_pen_agg = sum(
                2.0 for nid in node_seq[2:-1]
                if 0.3 <= float(node_feats[nid][0]) < 0.85 and nid in used_dst_agg_nodes
            )
            return bot + overlap_pen_core + overlap_pen_agg

        for nxt, first_e in uplinks:
            nxt_tier = float(node_feats[nxt][0])
            init_going_down = nxt_tier < src_tier
            if nxt == dst_idx:
                best_e_seq = [first_e]
                best_n_seq = [src_idx, nxt]
            else:
                # BFS tuân thủ tuyệt đối Clos Valley-Free: một khi đã đi xuống (going_down=True), CẤM đi ngược lên
                q = deque([(nxt, [first_e], [src_idx, nxt], {src_idx, nxt}, init_going_down)])
                found = []
                best_len = None
                while q:
                    curr, pe, pn, vis, going_down = q.popleft()
                    if best_len is not None and len(pe) >= best_len:
                        continue
                    curr_tier = float(node_feats[curr][0])
                    for nx2, e2 in adj_out.get(curr, []):
                        if nx2 in vis:
                            continue
                        nx2_tier = float(node_feats[nx2][0])
                        if going_down and nx2_tier >= curr_tier:
                            continue
                        next_going_down = going_down or (nx2_tier < curr_tier)
                        np2 = pe + [e2]
                        nn2 = pn + [nx2]
                        if nx2 == dst_idx:
                            best_len = len(np2)
                            found.append((np2, nn2))
                        elif best_len is None or len(np2) < best_len:
                            q.append((nx2, np2, nn2, vis | {nx2}, next_going_down))
                if found:
                    best_e_seq, best_n_seq = min(found, key=lambda pair: _path_cost(pair[0], pair[1]))
                else:
                    # Bỏ qua uplink không có đường đi Clos Valley-Free hợp lệ tới dst_idx (vd Agg sai cụm từ Core)
                    continue

            for nid in best_n_seq[1:-1]:
                if float(node_feats[nid][0]) >= 0.9:
                    used_core_nodes.add(nid)
            for nid in best_n_seq[2:-1]:
                if 0.3 <= float(node_feats[nid][0]) < 0.85:
                    used_dst_agg_nodes.add(nid)

            path_p = max(
                float(edge_attr[e][0])
                + 0.35 * float(edge_attr[e][4])
                + 0.25 * float(edge_attr[e][5])
                + 0.50 * float(edge_attr[e][2])
                for e in best_e_seq
            )
            path_q = max(float(edge_attr[e][4]) for e in best_e_seq)
            path_ecn = max(float(edge_attr[e][5]) for e in best_e_seq)
            path_u = max(float(edge_attr[e][0]) for e in best_e_seq)
            e_name_seq = [
                (node_names[int(edge_index[0][e])], node_names[int(edge_index[1][e])])
                for e in best_e_seq
            ]
            cand_paths.append(best_e_seq)
            cand_first_edges.append(first_e)
            cand_next_nodes.append(nxt)
            cand_node_paths.append([node_names[i] for i in best_n_seq])
            cand_uplink_names.append(node_names[nxt])
            cand_edge_name_paths.append(e_name_seq)
            cand_pressures.append(float(path_p))
            cand_max_qs.append(float(path_q))
            cand_max_ecns.append(float(path_ecn))
            cand_max_utils.append(float(path_u))
            alive_caps = [float(edge_attr[e][1]) * 100.0 for e in best_e_seq if float(edge_attr[e][1]) > DEAD_CAP_NORM_THRESHOLD]
            cand_caps_mbps.append(min(alive_caps) if alive_caps else 0.0)

        if len(cand_paths) < 2:
            return None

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
            "candidate_edge_name_paths": cand_edge_name_paths,
            "candidate_pressures": cand_pressures,
            "candidate_cap_mbps": cand_caps_mbps,
            "cand_max_queue_norm": float(max(cand_max_qs)) if cand_max_qs else 0.0,
            "cand_max_ecn_norm": float(max(cand_max_ecns)) if cand_max_ecns else 0.0,
            "cand_util_spread": float(max(cand_max_utils) - min(cand_max_utils)) if cand_max_utils else 0.0,
        }

    def infer_path_weights(
        self,
        graph_state_gt: Dict,
        five_tuple: Dict,
        return_meta: bool = False,
        explore_noise: float = 0.0,
        online_sigma_cap: float = 0.08,
        explore_min_pressure: float = 0.12,
    ) -> Tuple[Optional[Dict[str, float]], Optional[int], Optional[Dict]]:
        """
        Suy luận trọng số đa đường thời gian thực cho AI Server (chỉ chạy Actor trên hot-path).
        Khi `return_meta=True`, bỏ qua `critic_gat` trên hot-path (dời sang luồng nền huấn luyện)
        và chỉ lấy mẫu thám hiểm On-Policy (`online_sigma_cap <= 0.08`) trên tập nhánh sống khi có áp suất/lệch tải.
        """
        obs = self.build_live_obs_from_graph_state(graph_state_gt, five_tuple)
        if obs is None:
            return None, None, None

        if self.net.training:
            self.net.eval()
        with torch.inference_mode():
            det_weights, mu, sigma, _, alive_mask = self.net.forward_policy(obs, compute_value=False)
            n_alive = int(alive_mask.sum().item())

            if return_meta:
                cand_p = obs.get("candidate_pressures") or [0.0]
                max_cand_p = float(max(cand_p))
                spread_p = float(max(cand_p) - min(cand_p))
                allow_explore = (
                    n_alive >= 2
                    and explore_noise > 0.0
                    and (
                        explore_min_pressure <= 0.0
                        or max_cand_p >= float(explore_min_pressure)
                        or spread_p >= 0.05
                    )
                )
                sigma_cap = float(online_sigma_cap) if explore_noise > 0.0 else float(sigma.item())
                sigma_eff = torch.clamp(sigma, max=max(sigma_cap, 1e-3))
                if allow_explore:
                    eps = torch.randn_like(mu) * alive_mask.to(mu.dtype)
                    eps_c = (eps - eps.sum() / float(n_alive)) * alive_mask.to(mu.dtype)
                    u_a = mu + sigma_eff * eps_c
                    u_a_mean = (u_a * alive_mask.to(mu.dtype)).sum() / float(n_alive)
                    u_t = torch.where(alive_mask, (u_a - u_a_mean) * alive_mask.to(mu.dtype), mu.new_full(mu.shape, -1e9))
                    w_vec = F.softmax(u_t, dim=-1)
                    w_vec = torch.where(alive_mask, w_vec, torch.zeros_like(w_vec))
                    w_vec = w_vec / w_vec.sum().clamp(min=1e-9)
                else:
                    u_t = mu
                    w_vec = det_weights

                log_prob = float(zero_sum_log_prob(u_t, mu, sigma_eff, alive_mask=alive_mask).item())
                weights = w_vec.cpu().numpy().astype(np.float32)
                raw_u = u_t.cpu().numpy().astype(np.float32)

                ea_list = obs["edge_attr"]
                pre_global_max_u = float(np.max(ea_list[:, 0])) if ea_list.size else 0.0
                meta = {
                    "obs": obs,
                    "action": weights,
                    "raw_u": raw_u,
                    "log_prob": log_prob,
                    "value": None,  # Dời tính Critic V(s) sang background thread để không trễ hot-path
                    "explored": bool(allow_explore),
                    "cand_edge_name_paths": obs.get("candidate_edge_name_paths", []),
                    "cand_pressures": cand_p,
                    "cand_cap_mbps": obs.get("candidate_cap_mbps", []),
                    "pre_global_max_u": pre_global_max_u,
                }
            else:
                weights = det_weights.cpu().numpy().astype(np.float32)
                meta = {}

        # Luôn gắn thống kê cục bộ nhánh ứng viên vào meta để gat_ppo_decisions.csv ghi chuẩn (P4)
        cand_p_list = [float(v) for v in (obs.get("candidate_pressures") or [])]
        if cand_p_list and len(cand_p_list) == len(weights):
            best_p = min(cand_p_list)
            worst_p = max(cand_p_list)
            chosen_p = sum(float(weights[i]) * cand_p_list[i] for i in range(len(weights)))
            uni_p = sum(cand_p_list) / float(len(cand_p_list))
            picked_best = 1 if int(np.argmax(weights)) == int(np.argmin(cand_p_list)) else 0
        else:
            best_p, worst_p, chosen_p, uni_p, picked_best = 0.0, 0.0, 0.0, 0.0, 1

        meta["cand_max_queue_norm"] = round(float(obs.get("cand_max_queue_norm", 0.0)), 4)
        meta["cand_max_ecn_norm"] = round(float(obs.get("cand_max_ecn_norm", 0.0)), 4)
        meta["cand_util_spread"] = round(float(obs.get("cand_util_spread", 0.0)), 4)
        meta["best_cand_pressure"] = round(best_p, 4)
        meta["worst_cand_pressure"] = round(worst_p, 4)
        meta["weighted_chosen_pressure"] = round(chosen_p, 4)
        meta["uniform_pressure"] = round(uni_p, 4)
        meta["picked_best_path"] = int(picked_best)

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
            "arch_version": 3,
            "policy_type": "zero_sum_logistic_normal_masked",
            "state_dict": self.net.state_dict(),
            "hyperparams": self.hp.__dict__,
            "ret_rms": self.ret_rms.state_dict(),
            "reward_state": self.reward_state.state_dict(),
            "meta": extra_meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: str, topology_config_path: Optional[str] = None) -> "PPOAgent":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        hp_dict = payload.get("hyperparams", {}) or {}
        valid_fields = set(PPOHyperParams.__dataclass_fields__.keys())
        filtered_hp = {k: v for k, v in hp_dict.items() if k in valid_fields}
        # Bảo toàn chế độ R0 & phys_logit_bound=0.85 cho checkpoint v3 cũ không ghi tường minh
        if "reward_mode" not in hp_dict:
            filtered_hp["reward_mode"] = "r0"
        if "phys_logit_bound" not in hp_dict:
            filtered_hp["phys_logit_bound"] = 0.85 if filtered_hp.get("reward_mode") == "r0" else 0.65
        hp = PPOHyperParams(**filtered_hp)
        agent = cls(hp=hp, topology_config_path=topology_config_path)
        agent.net.load_state_dict(payload["state_dict"])
        agent.ret_rms.load_state_dict(payload.get("ret_rms"))
        agent.reward_state.load_state_dict(payload.get("reward_state"))
        agent.net.eval()
        return agent
