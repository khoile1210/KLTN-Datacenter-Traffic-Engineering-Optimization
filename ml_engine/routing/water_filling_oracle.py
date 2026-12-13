#!/usr/bin/env python3
"""
Bộ giải Chuyên gia Water-Filling Lồi cho Định tuyến Đa đường Clos DCN (WP06 v3).

Công dụng:
  1. Cung cấp phân phối mục tiêu w* chuẩn xác cho pha Behavior Cloning (BC) Warm-Start
     trên toàn dải K in {2, 3, 4} và mọi kịch bản biên (Dead Link, Nghẽn 95%, Lệch Capacity,
     Queue/ECN Microburst, Live-Sparse).
  2. Làm mốc đối chiếu học thuật (1-Step Water-Filling Oracle) trong Ablation Study
     so sánh ECMP vs Uniform vs Water-Filling vs BC-Only vs GAT+PPO v3.

Lưu ý triển khai:
  - CHỈ dùng offline lúc huấn luyện và đánh giá.
  - Khi chạy live trên AI Server (hot-path), chỉ chạy đúng 1 lượt forward của GAT+PPO Actor.
"""

from typing import Dict, Optional

import numpy as np


DEAD_CAP_NORM_THRESHOLD = 1e-4


def compute_water_filling_weights(
    obs: Dict,
    demand_mbps: Optional[float] = None,
    alive_floor: float = 0.0,
) -> np.ndarray:
    """
    Giải bài toán Water-Filling lồi phân bổ trọng số đa đường trên K nhánh ứng viên:
      - Nhánh đứt (min_cap_norm <= 1e-4): khóa cứng w_i* = 0.0 tuyệt đối.
      - Nhánh sống: cân bằng mực áp suất hậu-phân-bổ
            p_i(w_i) = p_i^(0) + s_i * w_i
        với:
          * p_i^(0) gồm util, queue_norm, ecn_norm, drop_norm và rào cản bão hòa phi tuyến (u > 0.78 / 0.88).
          * s_i = demand_norm / min_cap_norm (nhánh dung lượng gấp đôi chịu độ dốc bằng một nửa
            => tự động chia tỷ lệ thuận theo băng thông rảnh thực tế free_bw).

    Tham số:
      - obs         : Observation dict chuẩn từ DCNGymEnv hoặc build_live_obs_from_graph_state().
      - demand_mbps : Lưu lượng giả định (Mbps). Nếu None -> lấy obs["demand_mbps"] hoặc 5.5 Mbps.
      - alive_floor : Sàn mềm tối thiểu trên nhánh sống (vd: 0.004 khi tạo target KL cho BC
                      để tránh log(0) và giữ gradient mượt mà). Mặc định 0.0 cho đánh giá thuần.
    """
    ea = np.asarray(obs["edge_attr"], dtype=np.float64)
    paths = obs["candidate_paths"]
    k = len(paths)
    if k <= 0:
        return np.zeros(0, dtype=np.float32)
    if k == 1:
        return np.ones(1, dtype=np.float32)

    if demand_mbps is None:
        raw_dem = obs.get("demand_mbps")
        demand_mbps = float(raw_dem) if (raw_dem is not None and float(raw_dem) > 0.0) else 5.5
    demand_norm = max(float(demand_mbps) / 100.0, 1e-3)

    base_p = np.zeros(k, dtype=np.float64)
    slopes = np.ones(k, dtype=np.float64)
    alive = np.ones(k, dtype=bool)

    for i, p_edges in enumerate(paths):
        if not p_edges:
            alive[i] = False
            continue
        rows = ea[p_edges]  # [L, 6]: [util, cap_norm, drop_norm, err_norm, queue_norm, ecn_norm]
        caps = rows[:, 1]
        min_cap = float(np.min(caps))
        if min_cap <= DEAD_CAP_NORM_THRESHOLD:
            alive[i] = False
            base_p[i] = 1e6
            slopes[i] = 1e6
            continue

        utils = rows[:, 0]
        drops = rows[:, 2]
        queues = rows[:, 4] if rows.shape[1] >= 6 else np.zeros_like(utils)
        ecns = rows[:, 5] if rows.shape[1] >= 6 else np.zeros_like(utils)

        # Áp suất nút thắt trên nhánh ứng viên (khớp thang phạt Barrier của reward_functions v3)
        barriers = 2.5 * np.maximum(0.0, utils - 0.78) ** 2 + 12.0 * np.maximum(0.0, utils - 0.88) ** 2
        edge_p = utils + 0.45 * queues + 0.35 * ecns + 0.60 * drops + barriers
        bot_p = float(np.max(edge_p))
        mean_u = float(np.mean(utils))

        # Tổng hợp áp suất nút thắt + một phần nhẹ trung bình đa chặng
        base_p[i] = bot_p + 0.05 * mean_u

        # Độ dốc tỷ lệ nghịch với băng thông rảnh/nút thắt (cap lớn hơn => s_i nhỏ hơn => nhận nhiều tải hơn)
        # Khi 2 nhánh có cùng util=30% nhưng cap 50% vs 100%, s_0 = 2*s_1 => w_0=1/3, w_1=2/3 (|w1-w0|=0.333)
        slopes[i] = demand_norm / max(min_cap, 1e-3)

    n_alive = int(np.sum(alive))
    if n_alive == 0:
        return np.full(k, 1.0 / k, dtype=np.float32)
    if n_alive == 1:
        w = np.zeros(k, dtype=np.float32)
        w[alive] = 1.0
        return w

    # Giải phương trình đơn điệu sum_{i in A} max(0, (lam - base_p[i]) / slopes[i]) = 1 bằng Bisection
    idx_a = np.where(alive)[0]
    p_a = base_p[idx_a]
    s_a = slopes[idx_a]

    lo = float(np.min(p_a))
    hi = float(np.max(p_a + s_a)) + 1e-6

    for _ in range(36):
        mid = 0.5 * (lo + hi)
        alloc_sum = float(np.sum(np.maximum(0.0, (mid - p_a) / s_a)))
        if alloc_sum < 1.0:
            lo = mid
        else:
            hi = mid

    lam = 0.5 * (lo + hi)
    w_a = np.maximum(0.0, (lam - p_a) / s_a)
    tot = float(np.sum(w_a))
    if tot <= 1e-12:
        w_a = np.full(n_alive, 1.0 / n_alive, dtype=np.float64)
    else:
        w_a = w_a / tot

    if alive_floor > 0.0:
        fl = min(float(alive_floor), 0.25 / n_alive)
        w_a = (1.0 - n_alive * fl) * w_a + fl
        w_a = w_a / float(np.sum(w_a))

    w_out = np.zeros(k, dtype=np.float32)
    w_out[idx_a] = w_a.astype(np.float32)
    return w_out
