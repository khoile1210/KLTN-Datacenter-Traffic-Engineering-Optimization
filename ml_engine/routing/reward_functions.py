#!/usr/bin/env python3
"""
Hàm Phần thưởng Đa mục tiêu & Chỉ số Công bằng Jain (WP06 - GAT + PPO).

Tách riêng hàm reward chuẩn hóa để dùng chung cho:
  1. Môi trường mô phỏng Offline (dcn_env.py / train_sim.py)
  2. Online Fine-Tuning trên luồng Telemetry thực tế (ai_inference_server.py)
"""

from typing import Dict, Optional, Sequence, Tuple


DEFAULT_REWARD_WEIGHTS: Dict[str, float] = {
    "lambda1_throughput": 2.0,
    "lambda2_max_util": 1.5,
    "lambda3_drop_rate": 5.0,
    "lambda4_jains_fairness": 1.0,
    "lambda5_path_balance_bonus": 0.4,
    "lambda6_queue_pressure": 0.6,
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


def compute_multi_objective_reward(
    bisection_throughput_norm: float,
    max_link_util: float,
    drop_rate: float,
    link_utils: Sequence[float],
    path_utils: Optional[Sequence[float]] = None,
    max_queue_norm: float = 0.0,
    max_ecn_norm: float = 0.0,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Tính R_t = lambda1 * Throughput - lambda2 * max(U_e) - lambda3 * DropRate
               + lambda4 * J_t + lambda5 * J_local - lambda6 * queue_pressure
    trong đó queue_pressure = 0.6 * max(queue_norm) + 0.4 * max(ecn_norm) giúp cảnh báo sớm
    khi hàng đợi bắt đầu phình trước lúc rớt gói.
    """
    w = weights or DEFAULT_REWARD_WEIGHTS
    tp = float(max(min(bisection_throughput_norm, 2.0), 0.0))
    u_max = float(max(min(max_link_util, 2.0), 0.0))
    dr = float(max(min(drop_rate, 1.0), 0.0))
    q_max = float(max(min(max_queue_norm, 1.0), 0.0))
    ecn_max = float(max(min(max_ecn_norm, 1.0), 0.0))
    j_global = jains_fairness_index(link_utils)
    j_local = jains_fairness_index(path_utils) if path_utils else j_global

    # Phạt phi tuyến nếu có liên kết bị nghẽn >= 85% (tail-latency spike region)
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
        "drop_rate": round(dr, 4),
        "max_queue_norm": round(q_max, 4),
        "max_ecn_norm": round(ecn_max, 4),
        "jains_global": round(j_global, 4),
        "jains_local": round(j_local, 4),
        "reward": round(float(reward), 4),
    }
    return float(reward), breakdown
