#!/usr/bin/env python3
"""
Hàm Phần thưởng Đa mục tiêu & Chỉ số Công bằng Jain (WP06 - GAT + PPO).

Tách riêng hàm reward chuẩn hóa để dùng chung cho:
  1. Môi trường mô phỏng Offline (dcn_env.py / train_sim.py)
  2. Online Fine-Tuning trên luồng Telemetry thực tế (ai_inference_server.py)
"""

from dataclasses import dataclass, asdict
import math
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_REWARD_WEIGHTS: Dict[str, float] = {
    "lambda1_throughput": 2.0,
    "lambda2_max_util": 1.5,
    "lambda3_drop_rate": 5.0,
    "lambda4_jains_fairness": 1.0,
    "lambda5_path_balance_bonus": 0.4,
    "lambda6_queue_pressure": 0.6,
    # Path-local physical reward weights (WP06 v3)
    "pl_throughput": 2.0,
    "pl_path_max_pressure": 1.0,
    "pl_weighted_pressure": 1.25,
    "pl_drop_rate": 5.5,
    "pl_queue_pressure": 0.65,
    "pl_jains_local": 0.75,
    "pl_global_overload_delta": 1.2,
    "pl_dead_link_penalty": 10.0,
}


def jains_fairness_index(values: Sequence[float]) -> float:
    """
    Tính chỉ số công bằng Jain's Fairness Index:
        J = (sum(x_k))^2 / (K * sum(x_k^2)) in [1/K, 1.0]
    Nếu toàn bộ link đều rỗi (sum == 0), trả về 1.0 (công bằng tuyệt đối).
    """
    n = len(values)
    if n <= 0:
        return 1.0
    vals = [max(float(v), 0.0) for v in values]
    s1 = sum(vals)
    if s1 <= 1e-12:
        return 1.0
    s2 = sum(v * v for v in vals)
    if s2 <= 1e-12:
        return 1.0
    j = (s1 * s1) / (float(n) * s2)
    return float(max(min(j, 1.0), 0.0))


def jains_active_index(values: Sequence[float], active_threshold: float = 0.01) -> float:
    """
    Tính Jain's Fairness Index chỉ trên các liên kết đang mang tải (> active_threshold)
    để tránh méo số bởi hàng chục liên kết rỗi trong mạng Clos lớn.
    """
    active = [max(float(v), 0.0) for v in values if float(v) > active_threshold]
    if not active:
        return 1.0
    return jains_fairness_index(active)


def compute_path_pressure(util: float, queue_norm: float = 0.0, ecn_norm: float = 0.0, drop_norm: float = 0.0) -> float:
    """Áp suất tổng hợp chuẩn hóa dùng đồng nhất giữa Environment, Reward và GAT Actor."""
    u = max(float(util), 0.0)
    q = max(min(float(queue_norm), 1.0), 0.0)
    e = max(min(float(ecn_norm), 1.0), 0.0)
    d = max(min(float(drop_norm), 1.0), 0.0)
    return u + 0.35 * q + 0.25 * e + 0.50 * d


def compute_multi_objective_reward(
    bisection_throughput_norm: float,
    max_link_util: float,
    drop_rate: float,
    link_utils: Sequence[float],
    path_utils: Optional[Sequence[float]] = None,
    max_queue_norm: float = 0.0,
    max_ecn_norm: float = 0.0,
    weights: Optional[Dict[str, float]] = None,
    path_queues: Optional[Sequence[float]] = None,
    path_ecns: Optional[Sequence[float]] = None,
    action_weights: Optional[Sequence[float]] = None,
    global_overload_delta: float = 0.0,
    use_path_local: bool = False,
    path_dead_mask: Optional[Sequence[bool]] = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Tính phần thưởng đa mục tiêu chuẩn hóa:
      - Khi `use_path_local=True` (mặc định cho WP06 v2/v3 khi có `path_utils`), đánh giá trực tiếp
        trên chính các nhánh ứng viên (khử nhiễu pod khác), áp dụng rào cản phi tuyến 2 tầng vùng
        bão hòa (u > 0.78 / u > 0.88), phạt cứng nếu đẩy tải vào nhánh đứt, và phạt phần tăng quá tải toàn cục.
      - Khi `use_path_local=False`, giữ nguyên công thức gốc để bảo đảm tương thích ngược.
    """
    w = weights or DEFAULT_REWARD_WEIGHTS
    tp = float(max(min(bisection_throughput_norm, 2.0), 0.0))
    u_max = float(max(min(max_link_util, 2.0), 0.0))
    dr = float(max(min(drop_rate, 1.0), 0.0))
    q_max = float(max(min(max_queue_norm, 1.0), 0.0))
    ecn_max = float(max(min(max_ecn_norm, 1.0), 0.0))
    j_global = jains_fairness_index(link_utils)
    j_active = jains_active_index(link_utils, active_threshold=0.01)
    j_local = jains_fairness_index(path_utils) if path_utils else j_global

    if use_path_local and path_utils:
        k = len(path_utils)
        pu = [float(max(min(v, 2.0), 0.0)) for v in path_utils]
        pq = (
            [float(max(min(path_queues[i], 1.0), 0.0)) for i in range(k)]
            if path_queues is not None and len(path_queues) == k
            else [q_max] * k
        )
        pe = (
            [float(max(min(path_ecns[i], 1.0), 0.0)) for i in range(k)]
            if path_ecns is not None and len(path_ecns) == k
            else [ecn_max] * k
        )
        dead_flags = (
            [bool(path_dead_mask[i]) for i in range(k)]
            if path_dead_mask is not None and len(path_dead_mask) == k
            else [False] * k
        )

        if action_weights is not None and len(action_weights) == k:
            raw_aw = [max(float(v), 0.0) for v in action_weights]
            s_aw = sum(raw_aw)
            aw = [v / s_aw for v in raw_aw] if s_aw > 1e-9 else [1.0 / k] * k
        else:
            aw = [1.0 / k] * k

        # Rào cản bão hòa phi tuyến 2 tầng (WP06 v3): ép né triệt để vùng u > 0.85..0.95
        path_pressures = [
            pu[i]
            + 0.60 * pq[i]
            + 0.40 * pe[i]
            + 2.5 * (max(0.0, pu[i] - 0.78) ** 2)
            + 12.0 * (max(0.0, pu[i] - 0.88) ** 2)
            for i in range(k)
        ]
        alive_indices = [i for i in range(k) if not dead_flags[i]]
        dead_alloc = sum(aw[i] for i in range(k) if dead_flags[i])

        mean_weighted_pressure = sum(aw[i] * path_pressures[i] for i in range(k))
        eval_indices = alive_indices if alive_indices else list(range(k))
        path_u_max = max(pu[i] for i in eval_indices)
        path_p_max = max(path_pressures[i] for i in eval_indices)
        path_q_max = max(pq[i] for i in eval_indices)
        path_ecn_max = max(pe[i] for i in eval_indices)
        path_q_pressure = 0.6 * path_q_max + 0.4 * path_ecn_max
        j_local_eval = jains_fairness_index([pu[i] for i in eval_indices])
        j_pressure = jains_fairness_index([path_pressures[i] for i in eval_indices])
        g_ov_delta = max(float(global_overload_delta), 0.0)

        reward = (
            w.get("pl_throughput", 2.0) * tp
            - w.get("pl_path_max_pressure", 1.0) * path_p_max
            - w.get("pl_weighted_pressure", 1.25) * mean_weighted_pressure
            - w.get("pl_drop_rate", 5.5) * dr
            - w.get("pl_queue_pressure", 0.65) * path_q_pressure
            + w.get("pl_jains_local", 0.75) * j_pressure
            - w.get("pl_global_overload_delta", 1.2) * g_ov_delta
            - w.get("pl_dead_link_penalty", 10.0) * dead_alloc
        )
        breakdown = {
            "throughput_norm": round(tp, 4),
            "max_link_util": round(u_max, 4),
            "path_max_util": round(path_u_max, 4),
            "path_max_pressure": round(path_p_max, 4),
            "mean_weighted_pressure": round(mean_weighted_pressure, 4),
            "global_overload_delta": round(g_ov_delta, 4),
            "dead_alloc": round(dead_alloc, 4),
            "drop_rate": round(dr, 4),
            "max_queue_norm": round(path_q_max, 4),
            "max_ecn_norm": round(path_ecn_max, 4),
            "jains_global": round(j_global, 4),
            "jains_active": round(j_active, 4),
            "jains_local": round(j_local_eval, 4),
            "jains_pressure": round(j_pressure, 4),
            "reward": round(float(reward), 4),
        }
        return float(reward), breakdown

    # Công thức gốc (fallback tương thích ngược)
    overload_penalty = max(0.0, u_max - 0.85) * 2.5
    queue_pressure = 0.6 * q_max + 0.4 * ecn_max

    reward = (
        w.get("lambda1_throughput", 2.0) * tp
        - w.get("lambda2_max_util", 1.5) * u_max
        - overload_penalty
        - w.get("lambda3_drop_rate", 5.0) * dr
        - w.get("lambda6_queue_pressure", 0.6) * queue_pressure
        + w.get("lambda4_jains_fairness", 1.0) * j_global
        + w.get("lambda5_path_balance_bonus", 0.4) * j_local
    )
    breakdown = {
        "throughput_norm": round(tp, 4),
        "max_link_util": round(u_max, 4),
        "path_max_util": round(float(max(path_utils)) if path_utils else u_max, 4),
        "drop_rate": round(dr, 4),
        "max_queue_norm": round(q_max, 4),
        "max_ecn_norm": round(ecn_max, 4),
        "jains_global": round(j_global, 4),
        "jains_active": round(j_active, 4),
        "jains_local": round(j_local, 4),
        "reward": round(float(reward), 4),
    }
    return float(reward), breakdown


# ==============================================================================
# P0.4-B: R4 — CMDP LAGRANGIAN + COUNTERFACTUAL REGRET + (1 - GAMMA) SCALING
# ==============================================================================

@dataclass
class R4RewardState:
    """Trạng thái nhân tử Lagrange thích nghi cho hàm thưởng R4 (CMDP)."""
    lam_drop: float = 1.5
    lam_ecn: float = 0.5
    eps_drop: float = 0.005
    eps_ecn: float = 0.35
    lam_drop_max: float = 12.0
    lam_ecn_max: float = 4.0
    eta_dual: float = 0.05
    step_updates: int = 0
    target_ecn_viol_rate: float = 0.08
    eta_drop: float = 0.25
    eta_ecn: float = 0.15

    def update_dual(
        self,
        mean_drop: float,
        mean_ecn: float,
        lr_scale: float = 1.0,
        ecn_viol_rate: Optional[float] = None,
        ecn_excess: Optional[float] = None,
        active_ecn_mean: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Cập nhật Dual Ascent chuẩn hóa thang đo cho ràng buộc Drop Rate và ECN Marking."""
        lr_s = float(lr_scale)
        delta_drop = max(
            -1.0,
            min(4.0, (float(mean_drop) - float(self.eps_drop)) / max(float(self.eps_drop), 1e-4)),
        )
        self.lam_drop = float(
            max(0.5, min(self.lam_drop_max, self.lam_drop + float(self.eta_drop) * lr_s * delta_drop))
        )

        if ecn_viol_rate is not None:
            tau_viol = max(float(self.target_ecn_viol_rate), 0.05)
            excess = max(0.0, float(ecn_excess) if ecn_excess is not None else 0.0)
            delta_ecn = max(
                -0.5,
                min(4.0, (float(ecn_viol_rate) - float(self.target_ecn_viol_rate)) / tau_viol + 2.0 * excess),
            )
        elif active_ecn_mean is not None:
            delta_ecn = max(
                -0.5,
                min(4.0, (float(active_ecn_mean) - float(self.eps_ecn)) / max(float(self.eps_ecn), 0.10)),
            )
        else:
            delta_ecn = max(
                -0.5,
                min(4.0, (float(mean_ecn) - float(self.eps_ecn)) / max(float(self.eps_ecn), 0.10)),
            )

        self.lam_ecn = float(
            max(0.1, min(self.lam_ecn_max, self.lam_ecn + float(self.eta_ecn) * lr_s * delta_ecn))
        )
        self.step_updates += 1
        return self.lam_drop, self.lam_ecn

    def state_dict(self) -> Dict[str, float]:
        return asdict(self)

    def load_state_dict(self, d: Optional[Dict]):
        if not isinstance(d, dict):
            return
        for k in (
            "lam_drop",
            "lam_ecn",
            "eps_drop",
            "eps_ecn",
            "lam_drop_max",
            "lam_ecn_max",
            "eta_dual",
            "target_ecn_viol_rate",
            "eta_drop",
            "eta_ecn",
        ):
            if k in d:
                setattr(self, k, float(d[k]))
        if "step_updates" in d:
            self.step_updates = int(d["step_updates"])


def _softplus_scalar(x: float) -> float:
    if x > 20.0:
        return float(x)
    if x < -20.0:
        return float(math.exp(x))
    return float(math.log1p(math.exp(x)))


def smooth_convex_psi(pressure: float, u0: float = 0.75, beta: float = 4.0, tau: float = 0.08) -> float:
    """Hàm thế lồi trơn bậc C2 phạt siêu tuyến tính vùng ngưỡng bão hòa p > u0."""
    sp = _softplus_scalar((float(pressure) - float(u0)) / max(float(tau), 1e-3)) * float(tau)
    return float(pressure) + float(beta) * (sp * sp)


def compute_candidate_convex_cost(
    path_utils: Sequence[float],
    path_queues: Sequence[float],
    path_ecns: Sequence[float],
    weights: Sequence[float],
    path_dead_mask: Optional[Sequence[bool]] = None,
    u0: float = 0.75,
    beta: float = 4.0,
    tau: float = 0.08,
) -> float:
    """Chi phí lồi cục bộ trên tập K đường ứng viên: E_w[psi(p)] + 0.50 * max_i psi(p_i)."""
    k = len(path_utils)
    if k == 0:
        return 0.0
    dead = list(path_dead_mask) if path_dead_mask is not None and len(path_dead_mask) == k else [False] * k
    alive_idx = [i for i in range(k) if not dead[i]]
    if not alive_idx:
        alive_idx = list(range(k))
    psis = [
        smooth_convex_psi(
            compute_path_pressure(path_utils[i], path_queues[i], path_ecns[i]),
            u0=u0,
            beta=beta,
            tau=tau,
        )
        for i in range(k)
    ]
    w_sum = sum(max(float(weights[i]), 0.0) for i in alive_idx) if len(weights) == k else 0.0
    if w_sum <= 1e-9:
        w_norm = {i: 1.0 / float(len(alive_idx)) for i in alive_idx}
    else:
        w_norm = {i: max(float(weights[i]), 0.0) / w_sum for i in alive_idx}
    weighted_psi = sum(w_norm[i] * psis[i] for i in alive_idx)
    max_psi = max(psis[i] for i in alive_idx)
    return float(weighted_psi + 0.50 * max_psi)


def compute_r4_cmdp_regret_reward(
    path_utils: Sequence[float],
    path_queues: Sequence[float],
    path_ecns: Sequence[float],
    action_weights: Sequence[float],
    drop_rate: float,
    uni_path_utils: Sequence[float],
    uni_path_queues: Sequence[float],
    uni_path_ecns: Sequence[float],
    path_dead_mask: Optional[Sequence[bool]] = None,
    mode: str = "r4",
    r4_state: Optional[R4RewardState] = None,
    gamma: float = 0.70,
    u0: float = 0.75,
    beta: float = 4.0,
    kappa: float = 4.0,
    tau: float = 0.08,
    apply_discount_scale: bool = True,
) -> Tuple[float, Dict[str, float]]:
    """
    Hàm thưởng chuẩn P0.4-B cho RL (R4 CMDP Lagrangian + Counterfactual Regret + (1-gamma) scale,
    hoặc R2 cố định không dual khi mode='r2').
    """
    k = len(path_utils)
    dead = list(path_dead_mask) if path_dead_mask is not None and len(path_dead_mask) == k else [False] * k
    w_arr = [max(float(x), 0.0) for x in action_weights] if len(action_weights) == k else [1.0 / max(k, 1)] * k
    w_tot = sum(w_arr)
    w_norm = [x / w_tot if w_tot > 1e-9 else 1.0 / max(k, 1) for x in w_arr]
    w_uni = [1.0 / max(k, 1)] * k

    cost_act = compute_candidate_convex_cost(
        path_utils, path_queues, path_ecns, w_norm, path_dead_mask=dead, u0=u0, beta=beta, tau=tau
    )
    cost_uni = compute_candidate_convex_cost(
        uni_path_utils, uni_path_queues, uni_path_ecns, w_uni, path_dead_mask=dead, u0=u0, beta=beta, tau=tau
    )

    regret_r = math.tanh(float(kappa) * (cost_uni - cost_act))
    dr = float(max(min(drop_rate, 1.0), 0.0))
    alive_e = [float(path_ecns[i]) for i in range(k) if not dead[i]]
    max_ecn_alive = max(alive_e) if alive_e else 0.0
    dead_alloc = sum(w_norm[i] for i in range(k) if dead[i])

    state = r4_state or R4RewardState()
    m_low = str(mode).strip().lower()
    if m_low == "r2":
        raw_r = float(regret_r - 1.5 * dr - 6.0 * dead_alloc)
        scale = 1.0
    else:
        ecn_viol = max(0.0, max_ecn_alive - float(state.eps_ecn))
        raw_r = float(regret_r - state.lam_drop * dr - state.lam_ecn * ecn_viol - 6.0 * dead_alloc)
        scale = max(1.0 - float(gamma), 0.05) if apply_discount_scale else 1.0

    scaled_r = float(raw_r * scale)
    breakdown = {
        "convex_cost": round(cost_act, 5),
        "convex_cost_uni": round(cost_uni, 5),
        "regret_r": round(regret_r, 5),
        "drop_rate": round(dr, 5),
        "max_ecn_alive": round(max_ecn_alive, 5),
        "dead_alloc": round(dead_alloc, 5),
        "lam_drop": round(float(state.lam_drop), 4),
        "lam_ecn": round(float(state.lam_ecn), 4),
        "r4_raw": round(raw_r, 5),
        "r4_scaled": round(scaled_r, 5),
    }
    return scaled_r, breakdown


def _reconstruct_uniform_counterfactual(
    post_path_utils: Sequence[float],
    post_path_queues: Sequence[float],
    post_path_ecns: Sequence[float],
    action_weights: Sequence[float],
    est_demand_mbps: float,
    cand_cap_mbps: Sequence[float],
    path_dead_mask: Optional[Sequence[bool]] = None,
) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[bool]]:
    """
    Tái dựng counterfactual Uniform (u_uni, q_uni, ecn_uni) từ telemetry hậu-hành động:
    kết hợp đường cong chất lỏng Kleinrock / RFC 8257 và phần dư microburst neo theo delta_u,
    bảo đảm đồng nhất thức chính xác `uni == post` tại `du == 0` và liên tục hai phía.
    """
    k = len(post_path_utils)
    dead = [bool(path_dead_mask[i]) for i in range(k)] if path_dead_mask is not None and len(path_dead_mask) == k else [False] * k
    alive_idx = [i for i in range(k) if not dead[i]]
    k_alive = len(alive_idx)

    w_arr = [max(float(x), 0.0) for x in action_weights] if len(action_weights) == k else [1.0 / max(k, 1)] * k
    w_sum = sum(w_arr)
    w_act = [x / w_sum if w_sum > 1e-9 else 1.0 / max(k, 1) for x in w_arr]
    w_uni = [
        ((1.0 / k_alive) if (k_alive > 0 and not dead[i]) else (1.0 / max(k, 1) if k_alive == 0 else 0.0))
        for i in range(k)
    ]

    demand = float(max(min(est_demand_mbps, 20.0), 0.1))

    def _q_fluid(u_val: float) -> float:
        if u_val <= 0.72:
            return 0.0
        return float(max(0.0, min(((u_val - 0.72) / 0.28) ** 1.8, 1.0)))

    def _e_fluid(q_val: float) -> float:
        if q_val <= 0.40:
            return 0.0
        return float(max(0.0, min((q_val - 0.40) / 0.60, 1.0)))

    uni_path_utils: List[float] = []
    uni_path_queues: List[float] = []
    uni_path_ecns: List[float] = []

    for i in range(k):
        if dead[i]:
            uni_path_utils.append(1.0)
            uni_path_queues.append(1.0)
            uni_path_ecns.append(1.0)
            continue

        post_u = float(post_path_utils[i])
        post_q = float(max(0.0, min(post_path_queues[i], 1.0))) if i < len(post_path_queues) else 0.0
        post_ecn = float(max(0.0, min(post_path_ecns[i], 1.0))) if i < len(post_path_ecns) else 0.0

        cap_i = max(float(cand_cap_mbps[i]) if i < len(cand_cap_mbps) else 15.0, 1.0)
        u_uni = float(max(0.0, min(post_u + (w_uni[i] - w_act[i]) * demand / cap_i, 1.25)))
        du = u_uni - post_u

        q_fl_post = _q_fluid(post_u)
        q_fl_uni = _q_fluid(u_uni)
        q_res = max(0.0, post_q - q_fl_post)
        if du >= 0.0:
            q_uni = float(max(0.0, min(post_q + max(0.0, q_fl_uni - q_fl_post) + 0.6 * q_res * du, 1.0)))
        else:
            dq_fl = q_fl_uni - q_fl_post
            if post_u >= 0.72:
                q_uni = float(max(0.0, min(post_q + dq_fl, 1.0)))
            else:
                q_uni = float(max(0.0, min(post_q * max(0.25, 1.0 + 0.6 * du), 1.0)))

        e_fl_post = _e_fluid(post_q)
        e_fl_uni = _e_fluid(q_uni)
        e_res = max(0.0, post_ecn - e_fl_post)
        dq = q_uni - post_q
        if dq >= 0.0:
            ecn_uni = float(max(0.0, min(post_ecn + max(0.0, e_fl_uni - e_fl_post) + 0.5 * e_res * max(du, 0.0), 1.0)))
        else:
            if post_q >= 0.40:
                ecn_uni = float(max(0.0, min(post_ecn + (e_fl_uni - e_fl_post), 1.0)))
            else:
                ecn_uni = float(max(0.0, min(post_ecn * max(0.25, 1.0 + 0.5 * du), 1.0)))

        uni_path_utils.append(u_uni)
        uni_path_queues.append(q_uni)
        uni_path_ecns.append(ecn_uni)

    return w_act, w_uni, uni_path_utils, uni_path_queues, uni_path_ecns, dead


def compute_online_r4_surrogate_reward(
    post_path_utils: Sequence[float],
    post_path_queues: Sequence[float],
    post_path_ecns: Sequence[float],
    action_weights: Sequence[float],
    drop_rate: float,
    est_demand_mbps: float,
    cand_cap_mbps: Sequence[float],
    path_dead_mask: Optional[Sequence[bool]] = None,
    r4_state: Optional[R4RewardState] = None,
    gamma: float = 0.70,
    u0: float = 0.75,
    beta: float = 4.0,
    kappa: float = 4.0,
    tau: float = 0.08,
    apply_discount_scale: bool = False,
    mode: str = "r4",
) -> Tuple[float, Dict[str, float]]:
    """
    Tái tạo Counterfactual Uniform Surrogate trên dữ liệu thực tế Containernet (Online FT):
    tái dựng đồng bộ (uni_u, uni_q, uni_ecn) qua `_reconstruct_uniform_counterfactual`.
    """
    k = len(post_path_utils)
    if k == 0:
        return 0.0, {"convex_cost": 0.0, "convex_cost_uni": 0.0, "regret_r": 0.0, "r4_scaled": 0.0}

    w_act, _, uni_path_utils, uni_path_queues, uni_path_ecns, dead = _reconstruct_uniform_counterfactual(
        post_path_utils=post_path_utils,
        post_path_queues=post_path_queues,
        post_path_ecns=post_path_ecns,
        action_weights=action_weights,
        est_demand_mbps=est_demand_mbps,
        cand_cap_mbps=cand_cap_mbps,
        path_dead_mask=path_dead_mask,
    )

    return compute_r4_cmdp_regret_reward(
        path_utils=post_path_utils,
        path_queues=post_path_queues,
        path_ecns=post_path_ecns,
        action_weights=w_act,
        drop_rate=drop_rate,
        uni_path_utils=uni_path_utils,
        uni_path_queues=uni_path_queues,
        uni_path_ecns=uni_path_ecns,
        path_dead_mask=dead,
        mode=mode,
        r4_state=r4_state,
        gamma=gamma,
        u0=u0,
        beta=beta,
        kappa=kappa,
        tau=tau,
        apply_discount_scale=apply_discount_scale,
    )


# ==============================================================================
# R5: ASINH COUNTERFACTUAL CONGESTION + LOAD BALANCE + FABRIC LYAPUNOV REWARD
# ==============================================================================

R5_DEFAULT_CONFIG: Dict[str, float] = {
    "u_warn": 0.74,
    "q_ecn": 0.40,
    "beta_u": 4.0,
    "beta_q": 2.0,
    "tau": 0.08,
    "alpha_max": 0.50,
    "kappa": 3.5,
    "eps_sigma": 1e-3,
    "e_knee": 0.25,
    "w_cong": 1.0,
    "w_bal": 0.20,
    "w_lyap": 0.05,
    "w_drop": 4.0,
    "w_ecn": 0.65,
    "w_ov": 0.0,
    "w_dead": 6.0,
}


def compute_r5_path_convex_cost(
    path_utils: Sequence[float],
    path_queues: Sequence[float],
    path_ecns: Sequence[float],
    weights: Sequence[float],
    path_dead_mask: Optional[Sequence[bool]] = None,
    config: Optional[Dict[str, float]] = None,
) -> float:
    """Chi phí lồi R5 trên tập nhánh sống với rào cản kép u > 0.72 và q > 0.40."""
    k = len(path_utils)
    if k == 0:
        return 0.0
    cfg = {**R5_DEFAULT_CONFIG, **(config or {})}
    dead = [bool(path_dead_mask[i]) for i in range(k)] if path_dead_mask is not None and len(path_dead_mask) == k else [False] * k
    alive_idx = [i for i in range(k) if not dead[i]]
    if not alive_idx:
        alive_idx = list(range(k))

    u_warn = float(cfg["u_warn"])
    q_ecn = float(cfg["q_ecn"])
    beta_u = float(cfg["beta_u"])
    beta_q = float(cfg["beta_q"])
    tau = max(float(cfg["tau"]), 1e-3)
    alpha_max = float(cfg["alpha_max"])

    psis = []
    for i in range(k):
        u_i = max(float(path_utils[i]), 0.0)
        q_i = max(min(float(path_queues[i]), 1.0), 0.0) if i < len(path_queues) else 0.0
        e_i = max(min(float(path_ecns[i]), 1.0), 0.0) if i < len(path_ecns) else 0.0
        p_i = u_i + 0.40 * q_i + 0.35 * e_i
        sp_u = _softplus_scalar((u_i - u_warn) / tau) * tau
        sp_q = _softplus_scalar((q_i - q_ecn) / tau) * tau
        psis.append(p_i + beta_u * (sp_u * sp_u) + beta_q * (sp_q * sp_q))

    w_sum = sum(max(float(weights[i]), 0.0) for i in alive_idx) if len(weights) == k else 0.0
    if w_sum <= 1e-9:
        w_norm = {i: 1.0 / float(len(alive_idx)) for i in alive_idx}
    else:
        w_norm = {i: max(float(weights[i]), 0.0) / w_sum for i in alive_idx}

    weighted_psi = sum(w_norm[i] * psis[i] for i in alive_idx)
    max_psi = max(psis[i] for i in alive_idx)
    return float(weighted_psi + alpha_max * max_psi)


def compute_fabric_lyapunov_potential(
    edge_utils: Sequence[float],
    edge_queues: Sequence[float],
    edge_ecns: Sequence[float],
) -> float:
    """Thế năng Lyapunov toàn mạng trên tập cạnh sống: -mean(u^2 + 0.4*q^2 + 0.4*e^2) - 0.5*max(u^2)."""
    n = len(edge_utils)
    if n == 0:
        return 0.0
    sum_sq = 0.0
    max_u_sq = 0.0
    for i in range(n):
        u_e = max(float(edge_utils[i]), 0.0)
        q_e = max(min(float(edge_queues[i]), 1.0), 0.0) if i < len(edge_queues) else 0.0
        e_e = max(min(float(edge_ecns[i]), 1.0), 0.0) if i < len(edge_ecns) else 0.0
        u_sq = u_e * u_e
        sum_sq += u_sq + 0.4 * (q_e * q_e) + 0.4 * (e_e * e_e)
        if u_sq > max_u_sq:
            max_u_sq = u_sq
    return float(-(sum_sq / float(n)) - 0.5 * max_u_sq)


def compute_r5_congestion_balance_reward(
    path_utils: Sequence[float],
    path_queues: Sequence[float],
    path_ecns: Sequence[float],
    action_weights: Sequence[float],
    drop_rate: float,
    uni_path_utils: Sequence[float],
    uni_path_queues: Sequence[float],
    uni_path_ecns: Sequence[float],
    path_dead_mask: Optional[Sequence[bool]] = None,
    fabric_act: Optional[Tuple[Sequence[float], Sequence[float], Sequence[float]]] = None,
    fabric_uni: Optional[Tuple[Sequence[float], Sequence[float], Sequence[float]]] = None,
    gamma: float = 0.70,
    apply_discount_scale: bool = True,
    config: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Hàm thưởng R5 tối ưu tránh nghẽn và chia đều tải (asinh counterfactual regret +
    counterfactual load-balance gain + counterfactual fabric Lyapunov shaping + stationary tail penalties).
    """
    k = len(path_utils)
    if k == 0:
        return 0.0, {
            "r5_cost_act": 0.0,
            "r5_cost_uni": 0.0,
            "regret_r": 0.0,
            "delta_b5": 0.0,
            "delta_phi_fabric": 0.0,
            "drop_rate": 0.0,
            "max_ecn_alive": 0.0,
            "max_u_alive": 0.0,
            "dead_alloc": 0.0,
            "r5_raw": 0.0,
            "r5_scaled": 0.0,
        }

    cfg = {**R5_DEFAULT_CONFIG, **(config or {})}
    dead = [bool(path_dead_mask[i]) for i in range(k)] if path_dead_mask is not None and len(path_dead_mask) == k else [False] * k
    alive_idx = [i for i in range(k) if not dead[i]]
    eval_idx = alive_idx if alive_idx else list(range(k))
    k_alive = len(alive_idx)

    w_arr = [max(float(x), 0.0) for x in action_weights] if len(action_weights) == k else [1.0 / k] * k
    w_tot = sum(w_arr)
    w_norm = [x / w_tot if w_tot > 1e-9 else 1.0 / k for x in w_arr]
    w_uni = [
        ((1.0 / k_alive) if (k_alive > 0 and not dead[i]) else (1.0 / k if k_alive == 0 else 0.0))
        for i in range(k)
    ]

    cost_act = compute_r5_path_convex_cost(
        path_utils, path_queues, path_ecns, w_norm, path_dead_mask=dead, config=cfg
    )
    cost_uni = compute_r5_path_convex_cost(
        uni_path_utils, uni_path_queues, uni_path_ecns, w_uni, path_dead_mask=dead, config=cfg
    )
    r_cong = math.asinh(float(cfg["kappa"]) * (cost_uni - cost_act))

    def _path_p(u_seq: Sequence[float], q_seq: Sequence[float], e_seq: Sequence[float], idx: int) -> float:
        u_v = max(float(u_seq[idx]), 0.0)
        q_v = max(min(float(q_seq[idx]), 1.0), 0.0) if idx < len(q_seq) else 0.0
        e_v = max(min(float(e_seq[idx]), 1.0), 0.0) if idx < len(e_seq) else 0.0
        return u_v + 0.40 * q_v + 0.35 * e_v

    def _smoothed_std(vals: Sequence[float], eps_sig: float) -> float:
        m = len(vals)
        if m <= 1:
            return 0.0
        mu = sum(vals) / float(m)
        var = sum((v - mu) * (v - mu) for v in vals) / float(m)
        return float(math.sqrt(var + eps_sig * eps_sig) - eps_sig)

    if len(eval_idx) >= 2:
        p_act = [_path_p(path_utils, path_queues, path_ecns, i) for i in eval_idx]
        p_uni = [_path_p(uni_path_utils, uni_path_queues, uni_path_ecns, i) for i in eval_idx]
        sig_act = _smoothed_std(p_act, float(cfg["eps_sigma"]))
        sig_uni = _smoothed_std(p_uni, float(cfg["eps_sigma"]))
        # R5 v2: thuần độ lệch chuẩn áp suất hậu-hành động (bỏ Jain bất biến thang đo gây nhiễu vùng tải nhẹ)
        delta_b5 = float(max(-0.5, min(0.5, sig_uni - sig_act)))
    else:
        delta_b5 = 0.0

    if fabric_act is not None and fabric_uni is not None:
        phi_act = compute_fabric_lyapunov_potential(fabric_act[0], fabric_act[1], fabric_act[2])
        phi_uni = compute_fabric_lyapunov_potential(fabric_uni[0], fabric_uni[1], fabric_uni[2])
        delta_phi = float(max(-0.5, min(0.5, phi_act - phi_uni)))
    else:
        delta_phi = 0.0

    dr = float(max(min(drop_rate, 1.0), 0.0))
    max_ecn_alive = max((max(min(float(path_ecns[i]), 1.0), 0.0) for i in eval_idx), default=0.0)
    max_u_alive = max((max(float(path_utils[i]), 0.0) for i in eval_idx), default=0.0)
    dead_alloc = sum(w_norm[i] for i in range(k) if dead[i])

    # R5 v2: phạt ECN/overload theo trọng số lưu lượng thực tế (action-weighted) để không bơm
    # phương sai ngoại sinh từ các nhánh đã nghẽn sẵn mà tác nhân đã chủ động né (w_i = 0).
    e_knee = float(cfg["e_knee"])
    u_warn = float(cfg["u_warn"])
    ecn_pen = sum(
        w_norm[i] * max(0.0, max(min(float(path_ecns[i]), 1.0), 0.0) - e_knee)
        for i in eval_idx
    )
    ov_pen = sum(
        w_norm[i] * (max(0.0, max(float(path_utils[i]), 0.0) - u_warn) ** 2)
        for i in eval_idx
    )

    raw_r = float(
        float(cfg["w_cong"]) * r_cong
        + float(cfg["w_bal"]) * delta_b5
        + float(cfg["w_lyap"]) * delta_phi
        - float(cfg["w_drop"]) * dr
        - float(cfg["w_ecn"]) * ecn_pen
        - float(cfg["w_ov"]) * ov_pen
        - float(cfg["w_dead"]) * dead_alloc
    )
    scale = max(1.0 - float(gamma), 0.05) if apply_discount_scale else 1.0
    scaled_r = float(raw_r * scale)

    breakdown = {
        "r5_cost_act": round(cost_act, 5),
        "r5_cost_uni": round(cost_uni, 5),
        "regret_r": round(r_cong, 5),
        "delta_b5": round(delta_b5, 5),
        "delta_phi_fabric": round(delta_phi, 5),
        "drop_rate": round(dr, 5),
        "max_ecn_alive": round(max_ecn_alive, 5),
        "max_u_alive": round(max_u_alive, 5),
        "dead_alloc": round(dead_alloc, 5),
        "r5_raw": round(raw_r, 5),
        "r5_scaled": round(scaled_r, 5),
    }
    return scaled_r, breakdown


def compute_online_r5_surrogate_reward(
    post_path_utils: Sequence[float],
    post_path_queues: Sequence[float],
    post_path_ecns: Sequence[float],
    action_weights: Sequence[float],
    drop_rate: float,
    est_demand_mbps: float,
    cand_cap_mbps: Sequence[float],
    path_dead_mask: Optional[Sequence[bool]] = None,
    gamma: float = 0.70,
    apply_discount_scale: bool = False,
    config: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Tái tạo Counterfactual Uniform Surrogate cho R5 từ telemetry thực tế (Online FT)."""
    k = len(post_path_utils)
    if k == 0:
        return 0.0, {
            "r5_cost_act": 0.0,
            "r5_cost_uni": 0.0,
            "regret_r": 0.0,
            "delta_b5": 0.0,
            "delta_phi_fabric": 0.0,
            "r5_raw": 0.0,
            "r5_scaled": 0.0,
        }

    w_act, _, uni_path_utils, uni_path_queues, uni_path_ecns, dead = _reconstruct_uniform_counterfactual(
        post_path_utils=post_path_utils,
        post_path_queues=post_path_queues,
        post_path_ecns=post_path_ecns,
        action_weights=action_weights,
        est_demand_mbps=est_demand_mbps,
        cand_cap_mbps=cand_cap_mbps,
        path_dead_mask=path_dead_mask,
    )

    return compute_r5_congestion_balance_reward(
        path_utils=post_path_utils,
        path_queues=post_path_queues,
        path_ecns=post_path_ecns,
        action_weights=w_act,
        drop_rate=drop_rate,
        uni_path_utils=uni_path_utils,
        uni_path_queues=uni_path_queues,
        uni_path_ecns=uni_path_ecns,
        path_dead_mask=dead,
        fabric_act=None,
        fabric_uni=None,
        gamma=gamma,
        apply_discount_scale=apply_discount_scale,
        config=config,
    )
