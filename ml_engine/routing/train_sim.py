#!/usr/bin/env python3
"""
Huấn luyện Offline GAT + PPO v3 (Pha 1 Two-Stage Pre-training trên DCNGymEnv - WP06 v3).

Kiến trúc huấn luyện 3 giai đoạn chuẩn học thuật:
  - Pha 1A (Behavior Cloning Warm-Start): Học nền tảng vật lý từ Water-Filling Convex Oracle
    trên toàn dải K in {2, 3, 4} và 6 kịch bản biên (kèm Modality Dropout nhẹ trên pm_stack để
    ép actor_gat.gat1/gat2 học truyền tin đa chặng thực thụ).
  - Pha 1B (Critic Warm-Up): Đóng băng Actor, chỉ huấn luyện Critic GAT + RunningMeanStd để
    Value Loss khớp hoàn toàn thang điểm của policy BC (triệt tiêu policy collapse).
  - Pha 1C (Multi-Step PPO Fine-Tuning): Mở khóa PPO đa bước (Cosine LR + Cosine Entropy
    Annealing + Barrier Penalty 2 tầng) tối ưu tầm nhìn dài hạn vượt giới hạn tĩnh 1 bước.
  - Đối chiếu Ablation Study 5 mốc (matched-seed):
    ECMP vs Uniform 50/50 vs Water-Filling (1-Step) vs BC-Only vs GAT+PPO v3.
"""

import argparse
import copy
import csv
import math
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml_engine.routing.dcn_env import DCNGymEnv
from ml_engine.routing.ppo_agent import PPOAgent, PPOHyperParams
from ml_engine.routing.reward_functions import R4RewardState
from ml_engine.routing.water_filling_oracle import compute_water_filling_weights


def _run_eval_rollout(
    eval_env: DCNGymEnv,
    num_episodes: int,
    base_seed: int,
    policy_fn: Callable[[Dict], np.ndarray],
) -> Dict[str, float]:
    rewards, j_glob, j_loc, j_act, j_pres = [], [], [], [], []
    g_max_u, p_max_u, drops, top_ws = [], [], [], []
    v3_rewards, cvx_costs = [], []
    asym_total, asym_correct = 0, 0

    for ep in range(num_episodes):
        obs, _ = eval_env.reset(seed=base_seed + ep)
        done = False
        while not done:
            ea = obs["edge_attr"]
            paths = obs["candidate_paths"]
            pre_p = [
                max(
                    float(ea[e, 0])
                    + 0.35 * float(ea[e, 4])
                    + 0.25 * float(ea[e, 5])
                    + 0.50 * float(ea[e, 2])
                    + (10.0 if float(ea[e, 1]) <= 1e-4 else 0.0)
                    for e in p
                )
                for p in paths
            ]
            w = np.asarray(policy_fn(obs), dtype=np.float32)
            w = np.maximum(w, 0.0)
            w = w / max(float(w.sum()), 1e-9)
            top_ws.append(float(np.max(w)))

            if max(pre_p) - min(pre_p) >= 0.15:
                asym_total += 1
                best_idx = int(np.argmin(pre_p))
                chosen_idx = int(np.argmax(w))
                if chosen_idx == best_idx and (float(np.max(w)) - float(np.min(w))) >= 0.10:
                    asym_correct += 1

            obs, reward, term, trunc, info = eval_env.step(w)
            done = term or trunc
            rewards.append(reward)
            v3_rewards.append(float(info.get("v3_reward", reward)))
            cvx_costs.append(float(info.get("convex_cost", 0.0)))
            j_glob.append(info.get("jains_global", 1.0))
            j_loc.append(info.get("jains_local", 1.0))
            j_act.append(info.get("jains_active", 1.0))
            j_pres.append(info.get("jains_pressure", info.get("jains_local", 1.0)))
            g_max_u.append(info.get("max_link_util", 0.0))
            p_max_u.append(info.get("path_max_util", info.get("max_link_util", 0.0)))
            drops.append(info.get("drop_rate", 0.0))

    return {
        "reward": float(np.mean(rewards)),
        "v3_reward": float(np.mean(v3_rewards)),
        "convex_cost": float(np.mean(cvx_costs)),
        "jains": float(np.mean(j_glob)),
        "jains_local": float(np.mean(j_loc)),
        "jains_active": float(np.mean(j_act)),
        "jains_pressure": float(np.mean(j_pres)),
        "max_util": float(np.mean(g_max_u)),
        "path_max_util": float(np.mean(p_max_u)),
        "drop": float(np.mean(drops)),
        "top_weight": float(np.mean(top_ws)),
        "asym_steer_acc": (float(asym_correct) / float(asym_total)) if asym_total > 0 else 1.0,
    }


def evaluate_edge_cases(agent: PPOAgent) -> Dict[str, float]:
    """Đo nhanh 5 bài kiểm tra biên trọng yếu (G1 Dead Link, G2 Severe 95%, G3 Cap 50%, Balanced, Multi-K)."""
    env = DCNGymEnv(max_steps_per_episode=16, domain_randomization=False, seed=42)
    env.reset(seed=42)
    p0 = env.current_demand["candidate_paths"][0]
    p1 = env.current_demand["candidate_paths"][1]

    def _run_probe(bg_u, u0, q0, ecn0, d0, cap0_scale, u1, q1, ecn1, d1, cap1_scale, dead0=False):
        env.reset(seed=42)
        env.edge_dead_mask[:] = False
        env.edge_cap_mbps[:] = env.base_edge_cap_mbps
        env.edge_bg_mbps[:] = bg_u * env.edge_cap_mbps
        env.edge_ele_mbps[:] = 0.0
        env.edge_drops[:] = 0.0
        env.edge_queue_norm[:] = 0.0
        env.edge_ecn_norm[:] = 0.0
        for e in p0:
            if dead0:
                env.edge_dead_mask[e] = True
                env.edge_cap_mbps[e] = 0.0
                env.edge_bg_mbps[e] = 0.0
                env.edge_drops[e] = 100.0
                env.edge_queue_norm[e] = 1.0
                env.edge_ecn_norm[e] = 1.0
            else:
                env.edge_cap_mbps[e] *= cap0_scale
                env.edge_bg_mbps[e] = u0 * env.edge_cap_mbps[e]
                env.edge_queue_norm[e] = q0
                env.edge_ecn_norm[e] = ecn0
                env.edge_drops[e] = d0
        for e in p1:
            env.edge_cap_mbps[e] *= cap1_scale
            env.edge_bg_mbps[e] = u1 * env.edge_cap_mbps[e]
            env.edge_queue_norm[e] = q1
            env.edge_ecn_norm[e] = ecn1
            env.edge_drops[e] = d1
        obs = env.get_observation()
        w, _, _ = agent.select_action(obs, deterministic=True)
        return w

    w_dead = _run_probe(0.05, 1.0, 1.0, 1.0, 100.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0, dead0=True)
    w_sev = _run_probe(0.05, 0.95, 0.90, 0.90, 20.0, 1.0, 0.05, 0.0, 0.0, 0.0, 1.0)
    w_cap = _run_probe(0.05, 0.30, 0.0, 0.0, 0.0, 0.5, 0.30, 0.0, 0.0, 0.0, 1.0)
    w_bal = _run_probe(0.15, 0.15, 0.0, 0.0, 0.0, 1.0, 0.15, 0.0, 0.0, 0.0, 1.0)

    # Zero-shot K=3 & K=4 tránh nhánh 90%
    env_r = DCNGymEnv(max_steps_per_episode=16, domain_randomization=True, seed=7)
    k34_congested_ws = []
    for target_k in (3, 4):
        found = 0
        for s in range(300):
            o, _ = env_r.reset(seed=5000 + s)
            if len(o["candidate_paths"]) == target_k:
                env_r.edge_dead_mask[:] = False
                env_r.edge_cap_mbps[:] = env_r.base_edge_cap_mbps
                env_r.edge_bg_mbps[:] = 0.05 * env_r.edge_cap_mbps
                env_r.edge_ele_mbps[:] = 0.0
                env_r.edge_drops[:] = 0.0
                env_r.edge_queue_norm[:] = 0.0
                env_r.edge_ecn_norm[:] = 0.0
                c_paths = env_r.current_demand["candidate_paths"]
                # Chỉ gây nghẽn các cạnh riêng của nhánh 0 (không làm nghẽn cạnh downlink dùng chung với nhánh khác)
                excl_p0 = [e for e in c_paths[0] if all(e not in c_paths[j] for j in range(1, target_k))]
                if not excl_p0:
                    excl_p0 = [c_paths[0][0]]
                for e in excl_p0:
                    env_r.edge_ele_mbps[e] = 0.85 * env_r.edge_cap_mbps[e]
                    env_r.edge_queue_norm[e] = 0.80
                    env_r.edge_ecn_norm[e] = 0.70
                o2 = env_r.get_observation()
                wk, _, _ = agent.select_action(o2, deterministic=True)
                k34_congested_ws.append(float(wk[0]))
                found += 1
                if found >= 2:
                    break

    # Đo đóng góp thực tế của tầng Graph Attention (GAT Ablation đa chặng)
    agent_nogat = copy.deepcopy(agent)
    with torch.no_grad():
        for name, param in agent_nogat.net.actor_gat.named_parameters():
            if "gat1" in name or "gat2" in name:
                param.zero_()
    env.reset(seed=42)
    env.edge_dead_mask[:] = False
    env.edge_cap_mbps[:] = env.base_edge_cap_mbps
    env.edge_bg_mbps[:] = 0.15 * env.edge_cap_mbps
    env.edge_ele_mbps[:] = 0.0
    env.edge_drops[:] = 0.0
    env.edge_queue_norm[:] = 0.0
    env.edge_ecn_norm[:] = 0.0
    obs_base = env.get_observation()
    n0 = int(obs_base["candidate_next_nodes"][0])
    for e_i, (u_i, v_i) in enumerate(zip(env.edge_src, env.edge_dst)):
        if (u_i == n0 or v_i == n0) and e_i not in obs_base["candidate_uplink_edges"]:
            env.edge_ele_mbps[e_i] = 0.70 * env.edge_cap_mbps[e_i]
    obs_mh = env.get_observation()
    w_mh_full, _, _ = agent.select_action(obs_mh, deterministic=True)
    w_mh_nogat, _, _ = agent_nogat.select_action(obs_mh, deterministic=True)
    gat_ablation_diff = float(w_mh_full[1] - w_mh_nogat[1])

    return {
        "dead_w": float(w_dead[0]),
        "severe_clean_w": float(w_sev[1]),
        "cap_skew": float(w_cap[1] - w_cap[0]),
        "bal_skew": float(abs(w_bal[0] - w_bal[1])),
        "k34_max_bad_w": float(max(k34_congested_ws)) if k34_congested_ws else 0.0,
        "gat_ablation_diff": gat_ablation_diff,
    }


def evaluate_policy(
    agent: PPOAgent,
    eval_env: DCNGymEnv,
    eval_rand_env: DCNGymEnv,
    num_episodes: int = 12,
    base_seed: int = 2000,
) -> Dict[str, float]:
    """Đánh giá matched-seed giữa GAT+PPO v3, Water-Filling Oracle, Uniform và Classic ECMP."""
    ppo_res = _run_eval_rollout(
        eval_env,
        num_episodes,
        base_seed,
        lambda obs: agent.select_action(obs, deterministic=True)[0],
    )
    wf_res = _run_eval_rollout(
        eval_env,
        num_episodes,
        base_seed,
        lambda obs: compute_water_filling_weights(obs, demand_mbps=5.5, alive_floor=0.0),
    )
    uni_res = _run_eval_rollout(
        eval_env,
        num_episodes,
        base_seed,
        lambda obs: np.full(len(obs["candidate_paths"]), 1.0 / len(obs["candidate_paths"]), dtype=np.float32),
    )
    hash_rng = np.random.default_rng(base_seed + 999)

    def _ecmp_policy(obs):
        k = len(obs["candidate_paths"])
        w = np.zeros(k, dtype=np.float32)
        w[int(hash_rng.integers(0, k))] = 1.0
        return w

    ecmp_res = _run_eval_rollout(eval_env, num_episodes, base_seed, _ecmp_policy)

    # Đánh giá Zero-Shot đa topo (K in {2, 3, 4})
    rand_ppo = _run_eval_rollout(
        eval_rand_env,
        8,
        base_seed + 100,
        lambda obs: agent.select_action(obs, deterministic=True)[0],
    )
    rand_wf = _run_eval_rollout(
        eval_rand_env,
        8,
        base_seed + 100,
        lambda obs: compute_water_filling_weights(obs, demand_mbps=5.5, alive_floor=0.0),
    )
    rand_uni = _run_eval_rollout(
        eval_rand_env,
        8,
        base_seed + 100,
        lambda obs: np.full(len(obs["candidate_paths"]), 1.0 / len(obs["candidate_paths"]), dtype=np.float32),
    )
    edge_stats = evaluate_edge_cases(agent)

    v3_den = max(wf_res["v3_reward"] - uni_res["v3_reward"], 1e-6)
    v3_oracle_gap_pct = 100.0 * (ppo_res["v3_reward"] - uni_res["v3_reward"]) / v3_den
    cvx_den = max(uni_res["convex_cost"] - wf_res["convex_cost"], 1e-6)
    cvx_oracle_gap_pct = 100.0 * (uni_res["convex_cost"] - ppo_res["convex_cost"]) / cvx_den
    rand_cvx_den = max(rand_uni["convex_cost"] - rand_wf["convex_cost"], 1e-6)
    rand_cvx_gap_pct = 100.0 * (rand_uni["convex_cost"] - rand_ppo["convex_cost"]) / rand_cvx_den

    return {
        "ppo_reward": ppo_res["v3_reward"],
        "wf_reward": wf_res["v3_reward"],
        "uniform_reward": uni_res["v3_reward"],
        "ecmp_reward": ecmp_res["v3_reward"],
        "rand_ppo_reward": rand_ppo["v3_reward"],
        "rand_wf_reward": rand_wf["v3_reward"],
        "ppo_native_reward": ppo_res["reward"],
        "oracle_gap_pct": v3_oracle_gap_pct,
        "v3_oracle_gap_pct": v3_oracle_gap_pct,
        "cvx_oracle_gap_pct": cvx_oracle_gap_pct,
        "rand_cvx_gap_pct": rand_cvx_gap_pct,
        "ppo_convex_cost": ppo_res["convex_cost"],
        "wf_convex_cost": wf_res["convex_cost"],
        "uniform_convex_cost": uni_res["convex_cost"],
        "ppo_jains": ppo_res["jains"],
        "uniform_jains": uni_res["jains"],
        "ecmp_jains": ecmp_res["jains"],
        "ppo_jains_local": ppo_res["jains_local"],
        "uniform_jains_local": uni_res["jains_local"],
        "ecmp_jains_local": ecmp_res["jains_local"],
        "ppo_jains_active": ppo_res["jains_active"],
        "ppo_jains_pressure": ppo_res["jains_pressure"],
        "ppo_max_util": ppo_res["max_util"],
        "uniform_max_util": uni_res["max_util"],
        "ecmp_max_util": ecmp_res["max_util"],
        "ppo_path_max_util": ppo_res["path_max_util"],
        "wf_path_max_util": wf_res["path_max_util"],
        "uniform_path_max_util": uni_res["path_max_util"],
        "ecmp_path_max_util": ecmp_res["path_max_util"],
        "ppo_drop": ppo_res["drop"],
        "uniform_drop": uni_res["drop"],
        "ecmp_drop": ecmp_res["drop"],
        "ppo_top_weight": ppo_res["top_weight"],
        "ppo_asym_steer_acc": ppo_res["asym_steer_acc"],
        **edge_stats,
    }


def _collect_bc_dataset(
    num_samples: int,
    seed: int,
    domain_randomization: bool = True,
) -> Tuple[List[Dict], List[np.ndarray]]:
    """
    Sinh tập dữ liệu Behavior Cloning cân bằng phủ đủ K in {2, 3, 4} và toàn bộ 6 kịch bản
    cộng thêm các mẫu biên tổng hợp (Severe 95%, Capacity 50% đồng util, Queue-only, Live-sparse).
    """
    env = DCNGymEnv(max_steps_per_episode=24, domain_randomization=domain_randomization, seed=seed)
    rng = np.random.default_rng(seed + 777)
    obs_list: List[Dict] = []
    tgt_list: List[np.ndarray] = []

    ep_seed = seed + 10000
    k_counts = {2: 0, 3: 0, 4: 0}
    target_env_samples = int(round(num_samples * 0.80))

    while len(obs_list) < target_env_samples:
        obs, _ = env.reset(seed=ep_seed)
        ep_seed += 1
        k_cur = len(obs["candidate_paths"])
        if domain_randomization and k_cur in k_counts and k_counts[k_cur] > target_env_samples * 0.48:
            # Cân bằng tần suất K=2, 3, 4
            if rng.random() < 0.70:
                continue
        for _ in range(16):
            k_cur = len(obs["candidate_paths"])
            if k_cur in k_counts:
                k_counts[k_cur] += 1
            w_star = compute_water_filling_weights(obs, demand_mbps=5.5, alive_floor=0.004)
            obs_list.append(obs)
            tgt_list.append(w_star)
            if len(obs_list) >= target_env_samples:
                break
            obs, _, term, trunc, _ = env.step(w_star)
            if term or trunc:
                break

    # Bổ sung 20% mẫu biên khắc nghiệt có kiểm soát (Severe 95%, Cap 50% đồng util, Queue-only, Sparse, Balanced)
    env_syn = DCNGymEnv(max_steps_per_episode=16, domain_randomization=domain_randomization, seed=seed + 333)
    while len(obs_list) < num_samples:
        env_syn.reset(seed=ep_seed)
        ep_seed += 1
        paths = env_syn.current_demand["candidate_paths"]
        k = len(paths)
        mode = int(rng.integers(0, 5))
        env_syn.edge_dead_mask[:] = False
        env_syn.edge_cap_mbps[:] = env_syn.base_edge_cap_mbps
        env_syn.edge_drops[:] = 0.0
        env_syn.edge_queue_norm[:] = 0.0
        env_syn.edge_ecn_norm[:] = 0.0
        env_syn.edge_ele_mbps[:] = 0.0

        if mode == 0:
            # Severe congestion 88..98% trên 1 nhánh ngẫu nhiên
            hot_i = int(rng.integers(0, k))
            env_syn.edge_bg_mbps[:] = float(rng.uniform(0.02, 0.10)) * env_syn.edge_cap_mbps
            for e in paths[hot_i]:
                env_syn.edge_ele_mbps[e] = float(rng.uniform(0.84, 0.95)) * env_syn.edge_cap_mbps[e]
                env_syn.edge_queue_norm[e] = float(rng.uniform(0.70, 0.96))
                env_syn.edge_ecn_norm[e] = float(rng.uniform(0.60, 0.95))
                env_syn.edge_drops[e] = float(rng.uniform(10.0, 35.0))
        elif mode == 1:
            # Capacity degradation đồng util (20..40%) -> ép học free_bw / cap_norm
            deg_i = int(rng.integers(0, k))
            u_eq = float(rng.uniform(0.18, 0.42))
            scale = float(rng.uniform(0.35, 0.60))
            for e in paths[deg_i]:
                env_syn.edge_cap_mbps[e] = max(env_syn.edge_cap_mbps[e] * scale, 4.0)
            env_syn.edge_bg_mbps[:] = u_eq * env_syn.edge_cap_mbps
        elif mode == 2:
            # Queue/ECN-only ở util thấp/vừa (live sparse)
            hot_i = int(rng.integers(0, k))
            env_syn.live_sparse_mode = True
            u_bg = float(rng.uniform(0.05, 0.25))
            env_syn.edge_bg_mbps[:] = u_bg * env_syn.edge_cap_mbps
            for e in paths[hot_i]:
                env_syn.edge_queue_norm[e] = float(rng.uniform(0.45, 0.90))
                env_syn.edge_ecn_norm[e] = float(rng.uniform(0.25, 0.85))
        elif mode == 3:
            # Live-sparse asymmetric util (0.5% nền vs 1 nhánh 25..85%)
            hot_i = int(rng.integers(0, k))
            env_syn.live_sparse_mode = True
            env_syn.edge_bg_mbps[:] = float(rng.uniform(0.004, 0.02)) * env_syn.edge_cap_mbps
            for e in paths[hot_i]:
                u_h = float(rng.uniform(0.25, 0.88))
                env_syn.edge_ele_mbps[e] = u_h * env_syn.edge_cap_mbps[e]
                if u_h >= 0.72:
                    env_syn.edge_queue_norm[e] = float(rng.uniform(0.30, 0.80))
                    env_syn.edge_ecn_norm[e] = float(rng.uniform(0.15, 0.65))
        else:
            # Balanced light (50/50 chuẩn)
            u_eq = float(rng.uniform(0.01, 0.22))
            env_syn.edge_bg_mbps[:] = u_eq * env_syn.edge_cap_mbps

        obs_s = env_syn.get_observation()
        w_star = compute_water_filling_weights(obs_s, demand_mbps=5.5, alive_floor=0.004)
        obs_list.append(obs_s)
        tgt_list.append(w_star)

    print(
        f"  [BC-Data] Đã sinh {len(obs_list)} mẫu Water-Filling Oracle "
        f"(phân bố K env: K2={k_counts[2]}, K3={k_counts[3]}, K4={k_counts[4]})."
    )
    return obs_list, tgt_list


def save_training_artifacts(history: List[Dict], csv_path: str, png_path: str):
    if not history:
        return
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    headers = list(history[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(history)

    eps = [h["episode"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))

    axes[0].plot(eps, [h["eval_ppo_reward"] for h in history], label="GAT+PPO v3", color="#0066CC", lw=2.3)
    if "eval_wf_reward" in history[0]:
        axes[0].plot(eps, [h["eval_wf_reward"] for h in history], label="Water-Filling (1-Step)", color="#9B59B6", ls=":", lw=2.0)
    axes[0].plot(eps, [h["eval_uniform_reward"] for h in history], label="Uniform 50/50", color="#17A2B8", ls="-.", lw=1.8)
    axes[0].plot(eps, [h["eval_ecmp_reward"] for h in history], label="ECMP (1-Path)", color="#D9534F", ls="--", lw=1.6)
    axes[0].set_title("Path-Local Physical Reward Convergence")
    axes[0].set_xlabel("PPO Fine-Tuning Episode (0 = After BC Warm-Start)")
    axes[0].set_ylabel("Mean Step Reward")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(eps, [h["eval_ppo_jains_local"] for h in history], label="GAT+PPO v3 (J_local)", color="#2CA02C", lw=2.3)
    axes[1].plot(eps, [h["eval_uniform_jains_local"] for h in history], label="Uniform 50/50 (J_local)", color="#17A2B8", ls="-.", lw=1.8)
    axes[1].plot(eps, [h["eval_ecmp_jains"] for h in history], label="ECMP (J_global)", color="#D9534F", ls="--", lw=1.6)
    axes[1].axhline(0.90, color="#444444", ls=":", lw=1.2, label="Target Gate (0.90)")
    axes[1].set_title("Candidate Path Jain's Fairness (Higher is Better)")
    axes[1].set_xlabel("PPO Fine-Tuning Episode")
    axes[1].set_ylabel("Jain's Index")
    axes[1].set_ylim(0.55, 1.01)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5)

    axes[2].plot(eps, [h["eval_ppo_path_max_util"] * 100.0 for h in history], label="GAT+PPO v3", color="#FF7F0E", lw=2.3)
    axes[2].plot(eps, [h["eval_uniform_path_max_util"] * 100.0 for h in history], label="Uniform 50/50", color="#17A2B8", ls="-.", lw=1.8)
    axes[2].plot(eps, [h["eval_ecmp_path_max_util"] * 100.0 for h in history], label="ECMP (1-Path)", color="#D9534F", ls="--", lw=1.6)
    axes[2].set_title("Peak Candidate Path Utilization (%)")
    axes[2].set_xlabel("PPO Fine-Tuning Episode")
    axes[2].set_ylabel("Max Path Utilization (%)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8.5)

    fig.suptitle(
        "WP06 v3: Two-Stage Water-Filling BC Warm-Start + Multi-Step EdgeAwareGAT PPO",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _composite_model_score(ev: Dict[str, float]) -> float:
    """Chấm điểm tổng hợp bất biến theo hàm thưởng (v3 Oracle Gap + Convex Gap + Cổng G1-G4 + GAT Ablation)."""
    edge_pen = 0.0
    if ev["dead_w"] > 0.001:
        edge_pen += 20.0 * ev["dead_w"]
    if ev["severe_clean_w"] < 0.955:
        edge_pen += 12.0 * (0.955 - ev["severe_clean_w"])
    if ev["cap_skew"] < 0.308:
        edge_pen += 12.0 * (0.308 - ev["cap_skew"])
    if ev["bal_skew"] > 0.045:
        edge_pen += 8.0 * (ev["bal_skew"] - 0.045)
    if ev["k34_max_bad_w"] > 0.075:
        edge_pen += 10.0 * (ev["k34_max_bad_w"] - 0.075)
    if ev.get("gat_ablation_diff", 0.0) < 0.115:
        edge_pen += 12.0 * (0.115 - ev.get("gat_ablation_diff", 0.0))
    return (
        0.90 * (ev.get("v3_oracle_gap_pct", ev.get("oracle_gap_pct", 0.0)) / 100.0)
        + 0.70 * (ev.get("cvx_oracle_gap_pct", 0.0) / 100.0)
        + 0.40 * (ev.get("rand_cvx_gap_pct", 0.0) / 100.0)
        + 0.60 * ev["ppo_jains_local"]
        - 2.0 * ev["ppo_drop"]
        - edge_pen
    )


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    reward_mode = str(getattr(args, "reward_mode", "r4")).strip().lower()
    gamma_val = float(getattr(args, "gamma", 0.70))
    u0_val = float(getattr(args, "u0", 0.75))
    beta_val = float(getattr(args, "beta", 4.0))
    kappa_val = float(getattr(args, "kappa", 4.0))
    reward_state = R4RewardState()

    train_env = DCNGymEnv(
        max_steps_per_episode=args.steps_per_ep,
        domain_randomization=not args.no_domain_rand,
        seed=args.seed,
        reward_mode=reward_mode,
        r4_state=reward_state,
        gamma=gamma_val,
        u0=u0_val,
        beta=beta_val,
        kappa=kappa_val,
    )
    eval_env = DCNGymEnv(
        max_steps_per_episode=args.steps_per_ep,
        domain_randomization=False,
        seed=args.seed + 500,
        reward_mode=reward_mode,
        r4_state=reward_state,
        gamma=gamma_val,
        u0=u0_val,
        beta=beta_val,
        kappa=kappa_val,
    )
    eval_rand_env = DCNGymEnv(
        max_steps_per_episode=args.steps_per_ep,
        domain_randomization=True,
        seed=args.seed + 900,
        reward_mode=reward_mode,
        r4_state=reward_state,
        gamma=gamma_val,
        u0=u0_val,
        beta=beta_val,
        kappa=kappa_val,
    )

    hp = PPOHyperParams(
        gamma=gamma_val,
        lr=args.lr,
        critic_lr=args.critic_lr,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        init_sigma=0.22 if not args.no_bc_warmstart else 0.40,
        min_sigma=0.05,
        entropy_coef=args.entropy_start,
        reward_mode=reward_mode,
        u0=u0_val,
        beta=beta_val,
        kappa=kappa_val,
    )
    if args.resume and os.path.exists(args.resume):
        agent = PPOAgent.load_checkpoint(args.resume)
        agent.hp.reward_mode = reward_mode
        agent.hp.gamma = gamma_val
        reward_state.load_state_dict(agent.reward_state.state_dict())
        agent.reward_state = reward_state
        for pg in agent.actor_optimizer.param_groups:
            pg["lr"] = float(args.lr)
        for pg in agent.critic_optimizer.param_groups:
            pg["lr"] = float(args.critic_lr)
        print(f"[TRAIN-GAT-PPO] Nạp tiếp trọng số từ checkpoint: {args.resume} (mode={reward_mode}, gamma={gamma_val})")
    else:
        agent = PPOAgent(hp=hp)
        agent.reward_state = reward_state

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt_path = args.output or os.path.join(out_dir, "best_gat_ppo_policy.pt")
    csv_path = os.path.join(out_dir, "training_history_gat_ppo.csv")
    png_path = os.path.join(out_dir, "training_convergence_gat_ppo.png")

    best_score = -1e9
    best_ev = None
    history: List[Dict] = []
    t0 = time.perf_counter()

    print(
        f"[TRAIN-GAT-PPO] Khởi chạy Two-Stage Training "
        f"(reward={reward_mode}, gamma={gamma_val}, BC={not args.no_bc_warmstart}, bc_samples={args.bc_samples}, "
        f"bc_epochs={args.bc_epochs}, ppo_eps={args.episodes}x{args.steps_per_ep}, lr={args.lr}, "
        f"domain_rand={not args.no_domain_rand})..."
    )

    # ------------------------------------------------------------------
    # PHA 1A: BEHAVIOR CLONING WARM-START TỪ WATER-FILLING ORACLE
    # ------------------------------------------------------------------
    bc_only_ev = None
    bc_history: List[Dict] = []
    bc_csv_path = os.path.join(out_dir, "bc_history_gat_ppo.csv")
    if not args.no_bc_warmstart and args.bc_epochs > 0 and args.bc_samples > 0:
        t_bc = time.perf_counter()
        bc_obs, bc_tgt = _collect_bc_dataset(
            num_samples=args.bc_samples,
            seed=args.seed,
            domain_randomization=not args.no_domain_rand,
        )
        n_bc = len(bc_obs)
        bc_mb = max(16, min(args.minibatch_size, n_bc))
        for b_ep in range(1, args.bc_epochs + 1):
            frac = float(b_ep - 1) / max(float(args.bc_epochs - 1), 1.0)
            bc_lr = args.bc_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            # Kiến trúc Dual-Branch GAT-First tự động ép gat1/gat2 mang phần lớn logit (phys bounded ±0.85) nên không cần dropout lớn
            pm_drop_cur = args.bc_pm_dropout * (1.0 - frac)
            perm = np.random.permutation(n_bc)
            kls, maes = [], []
            for start in range(0, n_bc, bc_mb):
                idx_s = perm[start : start + bc_mb]
                st = agent.bc_warmstart_step(
                    [bc_obs[int(i)] for i in idx_s],
                    [bc_tgt[int(i)] for i in idx_s],
                    lr=bc_lr,
                    pm_dropout_prob=pm_drop_cur,
                )
                kls.append(st["bc_kl_loss"])
                maes.append(st["bc_mae"])
            mean_kl = float(np.mean(kls))
            mean_mae = float(np.mean(maes))
            bc_history.append(
                {
                    "bc_epoch": b_ep,
                    "bc_lr": round(float(bc_lr), 7),
                    "bc_kl_loss": round(mean_kl, 5),
                    "bc_mae": round(mean_mae, 5),
                }
            )
            if b_ep == 1 or b_ep % 3 == 0 or b_ep == args.bc_epochs:
                print(
                    f"  [BC Ep {b_ep:2d}/{args.bc_epochs}] lr={bc_lr:.1e} | "
                    f"KL={mean_kl:.4f} | MAE={mean_mae:.4f}",
                    flush=True,
                )
        with open(bc_csv_path, "w", newline="", encoding="utf-8") as bf:
            bw = csv.DictWriter(bf, fieldnames=["bc_epoch", "bc_lr", "bc_kl_loss", "bc_mae"])
            bw.writeheader()
            bw.writerows(bc_history)

        bc_only_ev = evaluate_policy(agent, eval_env, eval_rand_env, num_episodes=12, base_seed=2000)
        print(
            f"  [BC-Only Eval ({time.perf_counter() - t_bc:.1f}s)] "
            f"Rew={bc_only_ev['ppo_reward']:+.4f} (WF={bc_only_ev['wf_reward']:+.4f}, "
            f"50/50={bc_only_ev['uniform_reward']:+.4f}, Gap={bc_only_ev['oracle_gap_pct']:.1f}%) | "
            f"RandRew={bc_only_ev['rand_ppo_reward']:+.4f} | "
            f"Dead={bc_only_ev['dead_w']:.4f} | Sev95={bc_only_ev['severe_clean_w']*100:.1f}% | "
            f"CapSkew={bc_only_ev['cap_skew']:.3f} | BalSkew={bc_only_ev['bal_skew']:.4f} | "
            f"K34Bad={bc_only_ev['k34_max_bad_w']*100:.1f}%",
            flush=True,
        )

        # Lưu mốc BC-Only làm ứng viên ban đầu và ghi vào lịch sử tại episode=0
        bc_score = _composite_model_score(bc_only_ev)
        best_score = bc_score
        best_ev = bc_only_ev
        agent.save_checkpoint(
            best_ckpt_path,
            extra_meta={
                "phase": "bc_warmstart",
                "episode": 0,
                "eval_metrics": bc_only_ev,
                "domain_randomization": not args.no_domain_rand,
            },
        )
        history.append(
            {
                "episode": 0,
                "train_ep_reward": round(bc_only_ev["ppo_reward"], 4),
                "eval_ppo_reward": round(bc_only_ev["ppo_reward"], 4),
                "eval_wf_reward": round(bc_only_ev["wf_reward"], 4),
                "eval_ecmp_reward": round(bc_only_ev["ecmp_reward"], 4),
                "eval_ppo_jains": round(bc_only_ev["ppo_jains"], 4),
                "eval_ecmp_jains": round(bc_only_ev["ecmp_jains"], 4),
                "eval_ppo_max_util": round(bc_only_ev["ppo_max_util"], 4),
                "eval_ecmp_max_util": round(bc_only_ev["ecmp_max_util"], 4),
                "eval_ppo_drop": round(bc_only_ev["ppo_drop"], 4),
                "eval_ecmp_drop": round(bc_only_ev["ecmp_drop"], 4),
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "lr": round(float(args.lr), 7),
                "eval_uniform_reward": round(bc_only_ev["uniform_reward"], 4),
                "eval_ppo_jains_local": round(bc_only_ev["ppo_jains_local"], 4),
                "eval_uniform_jains_local": round(bc_only_ev["uniform_jains_local"], 4),
                "eval_ppo_jains_active": round(bc_only_ev["ppo_jains_active"], 4),
                "eval_ppo_path_max_util": round(bc_only_ev["ppo_path_max_util"], 4),
                "eval_uniform_path_max_util": round(bc_only_ev["uniform_path_max_util"], 4),
                "eval_ecmp_path_max_util": round(bc_only_ev["ecmp_path_max_util"], 4),
                "eval_asym_steer_acc": round(bc_only_ev["ppo_asym_steer_acc"], 4),
                "eval_top_weight": round(bc_only_ev["ppo_top_weight"], 4),
                "eval_oracle_gap_pct": round(bc_only_ev["oracle_gap_pct"], 2),
                "approx_kl": 0.0,
                "sigma": round(float(hp.init_sigma), 4),
                "grad_ratio_c_a": 0.0,
                "critic_r2": 0.0,
                "eval_cvx_gap_pct": round(bc_only_ev["cvx_oracle_gap_pct"], 2),
                "lam_drop": round(float(agent.reward_state.lam_drop), 4),
                "lam_ecn": round(float(agent.reward_state.lam_ecn), 4),
            }
        )

        # ------------------------------------------------------------------
        # PHA 1B: CRITIC WARM-UP (ĐÓNG BĂNG ACTOR, CHỐNG POLICY COLLAPSE)
        # ------------------------------------------------------------------
        if args.critic_warmup_eps > 0:
            cw_buf: List[Dict] = []
            for cw_ep in range(1, args.critic_warmup_eps + 1):
                obs, _ = train_env.reset(seed=args.seed + 50000 + cw_ep)
                done = False
                while not done:
                    action, lp, val = agent.select_action(obs, deterministic=False)
                    next_obs, reward, term, trunc, _ = train_env.step(action)
                    done = term or trunc
                    cw_buf.append(
                        {
                            "obs": obs,
                            "next_obs": next_obs,
                            "value": val,
                            "reward": reward,
                            "done": done,
                            "terminated": term,
                        }
                    )
                    obs = next_obs
                if cw_ep % args.update_every == 0 or cw_ep == args.critic_warmup_eps:
                    cw_st = agent.critic_warmup_update(cw_buf, epochs=4)
                    cw_buf.clear()
            print(
                f"  [Critic Warm-Up] Đã đồng bộ Critic sau {args.critic_warmup_eps} eps "
                f"(vLoss={cw_st['value_loss']:.4f}, cR2={cw_st.get('critic_r2', 0.0):.3f}, ret_rms.std={agent.ret_rms.std:.3f}).",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PHA 1C: MULTI-STEP PPO FINE-TUNING + COSINE LR & ENTROPY ANNEALING + BC ANCHOR KL
    # ------------------------------------------------------------------
    bc_anchor_net = None
    if (not args.no_bc_warmstart or args.resume) and args.bc_kl_anchor > 0.0:
        bc_anchor_net = copy.deepcopy(agent.net)
        bc_anchor_net.eval()
        for p in bc_anchor_net.parameters():
            p.requires_grad_(False)
    if args.resume and best_ev is None:
        init_ev = evaluate_policy(agent, eval_env, eval_rand_env, num_episodes=12, base_seed=2000)
        best_score = _composite_model_score(init_ev)
        best_ev = init_ev
        print(
            f"  [Resume Init] Rew:{init_ev['ppo_reward']:+.4f} (WF:{init_ev['wf_reward']:+.4f}, "
            f"Gap:{init_ev['oracle_gap_pct']:5.1f}%) | Cap:{init_ev['cap_skew']:+.3f} | "
            f"GAT:{init_ev['gat_ablation_diff']:+.3f} | K34Bad:{init_ev['k34_max_bad_w']*100:4.1f}%",
            flush=True,
        )

    # Thiết lập scheduler cho pha PPO
    total_updates = max(1, (args.episodes + args.update_every - 1) // args.update_every)
    eta_min = max(float(args.lr) * float(args.min_lr_ratio), 1.5e-5)
    actor_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.actor_optimizer,
        T_max=total_updates,
        eta_min=eta_min,
    )
    critic_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.critic_optimizer,
        T_max=total_updates,
        eta_min=max(float(args.critic_lr) * float(args.min_lr_ratio), 1e-4),
    )

    rollout_buffer: List[Dict] = []
    last_stats: Dict[str, float] = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "sigma": float(hp.init_sigma),
        "grad_ratio_c_a": 0.0,
    }
    update_idx = 0

    for ep in range(1, args.episodes + 1):
        obs, _ = train_env.reset(seed=args.seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            action, lp, val = agent.select_action(obs, deterministic=False)
            raw_u = agent.last_raw_u.copy() if agent.last_raw_u is not None else None
            next_obs, reward, term, trunc, info = train_env.step(action)
            done = term or trunc
            rollout_buffer.append(
                {
                    "obs": obs,
                    "next_obs": next_obs,
                    "action": action,
                    "raw_u": raw_u,
                    "log_prob": lp,
                    "value": val,
                    "reward": reward,
                    "cf_delta": float(info.get("cf_delta_vs_uniform", 0.0)),
                    "drop_rate": float(info.get("drop_rate", 0.0)),
                    "max_ecn_alive": float(info.get("max_ecn_alive", 0.0)),
                    "done": done,
                    "terminated": term,
                }
            )
            obs = next_obs
            ep_reward += reward

        if ep % args.update_every == 0 or ep == args.episodes:
            frac = float(update_idx) / max(float(total_updates - 1), 1.0)
            ent_coef_cur = args.entropy_end + 0.5 * (args.entropy_start - args.entropy_end) * (
                1.0 + math.cos(math.pi * frac)
            )
            last_stats = agent.update(
                rollout_buffer,
                anchor_net=bc_anchor_net,
                kl_anchor_coef=float(args.bc_kl_anchor) if bc_anchor_net is not None else 0.0,
                entropy_coef_override=ent_coef_cur,
            )
            if reward_mode == "r4" and rollout_buffer:
                eps_ecn = float(agent.reward_state.eps_ecn)
                ecn_vals = [float(t.get("max_ecn_alive", 0.0)) for t in rollout_buffer]
                mean_b_drop = float(np.mean([t.get("drop_rate", 0.0) for t in rollout_buffer]))
                mean_b_ecn = float(np.mean(ecn_vals))
                ecn_viol_rate = float(np.mean([1.0 if e >= eps_ecn else 0.0 for e in ecn_vals]))
                ecn_excess = float(np.mean([max(0.0, e - eps_ecn) for e in ecn_vals]))
                agent.reward_state.update_dual(
                    mean_b_drop,
                    mean_b_ecn,
                    ecn_viol_rate=ecn_viol_rate,
                    ecn_excess=ecn_excess,
                )
            actor_scheduler.step()
            critic_scheduler.step()
            rollout_buffer.clear()
            update_idx += 1

        if ep == 1 or ep % args.eval_every == 0 or ep == args.episodes:
            ev = evaluate_policy(agent, eval_env, eval_rand_env, num_episodes=12, base_seed=2000)
            score = _composite_model_score(ev)
            if score > best_score:
                best_score = score
                best_ev = ev
                agent.save_checkpoint(
                    best_ckpt_path,
                    extra_meta={
                        "phase": "bc_plus_ppo_v3" if not args.no_bc_warmstart else "ppo_scratch_v3",
                        "episode": ep,
                        "eval_metrics": ev,
                        "bc_only_metrics": bc_only_ev,
                        "domain_randomization": not args.no_domain_rand,
                    },
                )

            row = {
                "episode": ep,
                "train_ep_reward": round(ep_reward / args.steps_per_ep, 4),
                "eval_ppo_reward": round(ev["ppo_reward"], 4),
                "eval_wf_reward": round(ev["wf_reward"], 4),
                "eval_ecmp_reward": round(ev["ecmp_reward"], 4),
                "eval_ppo_jains": round(ev["ppo_jains"], 4),
                "eval_ecmp_jains": round(ev["ecmp_jains"], 4),
                "eval_ppo_max_util": round(ev["ppo_max_util"], 4),
                "eval_ecmp_max_util": round(ev["ecmp_max_util"], 4),
                "eval_ppo_drop": round(ev["ppo_drop"], 4),
                "eval_ecmp_drop": round(ev["ecmp_drop"], 4),
                "policy_loss": round(last_stats.get("policy_loss", 0.0), 5),
                "value_loss": round(last_stats.get("value_loss", 0.0), 5),
                "entropy": round(last_stats.get("entropy", 0.0), 5),
                "lr": round(float(agent.actor_optimizer.param_groups[0]["lr"]), 7),
                "eval_uniform_reward": round(ev["uniform_reward"], 4),
                "eval_ppo_jains_local": round(ev["ppo_jains_local"], 4),
                "eval_uniform_jains_local": round(ev["uniform_jains_local"], 4),
                "eval_ppo_jains_active": round(ev["ppo_jains_active"], 4),
                "eval_ppo_path_max_util": round(ev["ppo_path_max_util"], 4),
                "eval_uniform_path_max_util": round(ev["uniform_path_max_util"], 4),
                "eval_ecmp_path_max_util": round(ev["ecmp_path_max_util"], 4),
                "eval_asym_steer_acc": round(ev["ppo_asym_steer_acc"], 4),
                "eval_top_weight": round(ev["ppo_top_weight"], 4),
                "eval_oracle_gap_pct": round(ev["oracle_gap_pct"], 2),
                "approx_kl": round(last_stats.get("approx_kl", 0.0), 5),
                "sigma": round(last_stats.get("sigma", 0.0), 4),
                "grad_ratio_c_a": round(last_stats.get("grad_ratio_c_a", 0.0), 3),
                "critic_r2": round(last_stats.get("critic_r2", 0.0), 4),
                "eval_cvx_gap_pct": round(ev["cvx_oracle_gap_pct"], 2),
                "lam_drop": round(float(agent.reward_state.lam_drop), 4),
                "lam_ecn": round(float(agent.reward_state.lam_ecn), 4),
            }
            history.append(row)
            print(
                f"  [Ep {ep:3d}/{args.episodes}] "
                f"v3Rew:{ev['ppo_reward']:+.4f} (v3Gap:{ev['oracle_gap_pct']:5.1f}%, CvxGap:{ev['cvx_oracle_gap_pct']:5.1f}%) | "
                f"cR2:{last_stats.get('critic_r2', 0.0):+.2f} | Sev95:{ev['severe_clean_w']*100:4.1f}% | "
                f"Cap:{ev['cap_skew']:+.3f} | GAT:{ev['gat_ablation_diff']:+.3f} | K34Bad:{ev['k34_max_bad_w']*100:4.1f}%",
                flush=True,
            )

    save_training_artifacts(history, csv_path, png_path)
    diag_png_path = os.path.join(out_dir, "chart_gat_offline_diagnostics.png")
    generate_offline_gat_diagnostics_chart(
        ckpt_path=best_ckpt_path,
        history_csv_path=csv_path,
        bc_csv_path=bc_csv_path,
        out_png_path=diag_png_path,
    )
    elapsed = time.perf_counter() - t0
    print(f"\n[+] Hoàn thành huấn luyện GAT+PPO v3 sau {elapsed:.1f}s!")
    if best_ev:
        print("    === BẢNG ABLATION STUDY (MATCHED-SEED CANONICAL + EDGE GATES) ===")
        print(f"      1. Classic ECMP (1-Path) : Rew = {best_ev['ecmp_reward']:+.4f} | PathMaxU = {best_ev['ecmp_path_max_util']*100:.2f}%")
        print(f"      2. Uniform Split (50/50) : Rew = {best_ev['uniform_reward']:+.4f} | PathMaxU = {best_ev['uniform_path_max_util']*100:.2f}%")
        print(f"      3. Water-Filling (1-Step): Rew = {best_ev['wf_reward']:+.4f} | PathMaxU = {best_ev['wf_path_max_util']*100:.2f}%")
        if bc_only_ev:
            print(f"      4. BC-Only Warm-Start    : Rew = {bc_only_ev['ppo_reward']:+.4f} | PathMaxU = {bc_only_ev['ppo_path_max_util']*100:.2f}% | Gap = {bc_only_ev['oracle_gap_pct']:.1f}%")
        print(f"      5. GAT+PPO v3 (Best)     : Rew = {best_ev['ppo_reward']:+.4f} | PathMaxU = {best_ev['ppo_path_max_util']*100:.2f}% | Gap = {best_ev['oracle_gap_pct']:.1f}%")
        print(
            f"      Edge Gates -> Dead={best_ev['dead_w']:.4f} | Sev95={best_ev['severe_clean_w']*100:.2f}% | "
            f"CapSkew={best_ev['cap_skew']:.4f} | BalSkew={best_ev['bal_skew']:.4f} | "
            f"GATDiff={best_ev['gat_ablation_diff']:+.4f} | K34Bad={best_ev['k34_max_bad_w']*100:.2f}%"
        )
    print(f"    - Checkpoint tốt nhất : {best_ckpt_path}")
    print(f"    - Biểu đồ hội tụ      : {png_path}")
    print(f"    - Biểu đồ GAT Offline : {diag_png_path}")


def generate_offline_gat_diagnostics_chart(
    ckpt_path: str,
    history_csv_path: str,
    bc_csv_path: str,
    out_png_path: str,
):
    """
    Sinh biểu đồ kiểm định chất lượng GAT+PPO Offline (2x2, 300 DPI):
      - Panel 1: Losses của GAT (Actor BC KL/MAE nếu có & PPO value_loss / policy_loss)
      - Panel 2: Ablation Study 5 mốc (ECMP, Uniform, BC-Only, Water-Filling, GAT+PPO v3)
      - Panel 3: Stress-Test 6 kịch bản biên (Dead Link, Severe 95%, Cap 50%, K=3/4)
      - Panel 4: Multi-Hop GAT Ablation (GAT Full vs No-GAT)
    """
    if not os.path.exists(ckpt_path):
        return
    agent = PPOAgent.load_checkpoint(ckpt_path)
    rm_diag = str(getattr(agent.hp, "reward_mode", "r0"))
    eval_env = DCNGymEnv(max_steps_per_episode=32, domain_randomization=False, seed=2500, reward_mode=rm_diag)
    eval_rand_env = DCNGymEnv(max_steps_per_episode=32, domain_randomization=True, seed=2900, reward_mode=rm_diag)
    ev = evaluate_policy(agent, eval_env, eval_rand_env, num_episodes=12, base_seed=2000)

    hist_rows = []
    if history_csv_path and os.path.exists(history_csv_path):
        with open(history_csv_path, "r", encoding="utf-8") as f:
            hist_rows = list(csv.DictReader(f))
    bc_rows = []
    if bc_csv_path and os.path.exists(bc_csv_path):
        with open(bc_csv_path, "r", encoding="utf-8") as f:
            bc_rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel 1: GAT Training Losses (Actor & Critic)
    if hist_rows:
        eps = [int(float(r["episode"])) for r in hist_rows]
        v_losses = [float(r.get("value_loss", 0.0)) for r in hist_rows]
        p_losses = [float(r.get("policy_loss", 0.0)) for r in hist_rows]
        ax1.plot(eps, v_losses, color="#E67E22", marker="o", ms=4, lw=2.1, label="Critic GAT Value Loss")
        ax1.plot(eps, p_losses, color="#2980B9", marker="s", ms=3.5, lw=1.8, label="Actor GAT Policy Loss")
        ax1.axhline(0.0, color="#7F8C8D", ls=":", lw=1.0)
    if bc_rows:
        ax1_r = ax1.twinx()
        b_eps = [int(float(r["bc_epoch"])) for r in bc_rows]
        b_kl = [float(r["bc_kl_loss"]) for r in bc_rows]
        ax1_r.plot(b_eps, b_kl, color="#8E44AD", ls="--", marker="^", ms=4, lw=1.8, label="BC Actor KL Loss (Right)")
        ax1_r.set_ylabel("BC KL Loss", color="#8E44AD")
        ax1_r.legend(loc="upper right", fontsize=8.2)
    ax1.set_title("GAT Actor & Critic Training Losses (Offline)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("PPO Loss")
    ax1.legend(loc="upper left", fontsize=8.2)
    ax1.grid(True, ls=":", alpha=0.45)

    # Panel 2: Ablation Study 5 mốc
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bc_meta = (payload.get("meta") or {}).get("bc_only_metrics") or {}
    labels_ab = ["ECMP\n(1-Path)", "Uniform\n(50/50)"]
    vals_ab = [ev["ecmp_reward"], ev["uniform_reward"]]
    cols_ab = ["#D9534F", "#17A2B8"]
    if bc_meta and "ppo_reward" in bc_meta:
        labels_ab.append("BC-Only\nWarm-Start")
        vals_ab.append(float(bc_meta["ppo_reward"]))
        cols_ab.append("#8E44AD")
    labels_ab.extend(["Water-Filling\n(1-Step)", f"GAT+PPO v3\n({ev['oracle_gap_pct']:.1f}% Gap)"])
    vals_ab.extend([ev["wf_reward"], ev["ppo_reward"]])
    cols_ab.extend(["#27AE60", "#0066CC"])
    bars = ax2.bar(labels_ab, vals_ab, color=cols_ab, width=0.58)
    ax2.axhline(0.0, color="#444444", lw=1.0)
    for b, val in zip(bars, vals_ab):
        ax2.text(b.get_x() + b.get_width() / 2.0, val + (0.12 if val >= 0 else -0.32), f"{val:+.3f}", ha="center", fontsize=9, fontweight="bold")
    ax2.set_title("Ablation Study: Path-Local Physical Reward", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean Step Reward")
    ax2.grid(axis="y", ls=":", alpha=0.45)

    # Panel 3: Edge-Case Stress-Tests (v3 Measured vs Target Gates)
    gate_names = [
        "Dead Link\n(Avoid %)",
        "Severe 95%\n(Clean Path %)",
        "Cap 50% vs 100%\n(|w1 - w2| %)",
        "Zero-Shot K=3,4\n(Avoid 90% %)",
        "Balanced 15/15\n(Symmetry %)",
    ]
    gate_vals = [
        (1.0 - ev["dead_w"]) * 100.0,
        ev["severe_clean_w"] * 100.0,
        ev["cap_skew"] * 100.0,
        (1.0 - ev["k34_max_bad_w"]) * 100.0,
        (1.0 - ev["bal_skew"]) * 100.0,
    ]
    gate_targets = [99.9, 95.0, 30.0, 92.0, 95.0]
    y_g = np.arange(len(gate_names))
    ax3.barh(y_g, gate_vals, color="#2ECC71", height=0.52, label="GAT+PPO v3 Measured")
    ax3.scatter(gate_targets, y_g, color="#C0392B", marker="|", s=280, linewidths=2.5, zorder=5, label="Acceptance Gate Target")
    for yi, gv in enumerate(gate_vals):
        ax3.text(min(gv + 1.5, 102.0), yi, f"{gv:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax3.set_yticks(y_g)
    ax3.set_yticklabels(gate_names, fontsize=9)
    ax3.set_xlim(0, 112)
    ax3.set_xlabel("Score / Avoidance (%)")
    ax3.set_title("Edge-Case & Zero-Shot Stress Tests (v3)", fontsize=11, fontweight="bold")
    ax3.legend(loc="lower right", fontsize=8.5)
    ax3.grid(axis="x", ls=":", alpha=0.45)

    # Panel 4: Multi-Hop GAT Ablation (GAT Full vs No-GAT)
    env_mh = DCNGymEnv(max_steps_per_episode=16, domain_randomization=False, seed=42)
    env_mh.reset(seed=42)
    env_mh.edge_dead_mask[:] = False
    env_mh.edge_cap_mbps[:] = env_mh.base_edge_cap_mbps
    env_mh.edge_bg_mbps[:] = 0.15 * env_mh.edge_cap_mbps
    env_mh.edge_ele_mbps[:] = 0.0
    env_mh.edge_drops[:] = 0.0
    env_mh.edge_queue_norm[:] = 0.0
    env_mh.edge_ecn_norm[:] = 0.0
    obs_base = env_mh.get_observation()
    n0 = int(obs_base["candidate_next_nodes"][0])
    for e_i, (u_i, v_i) in enumerate(zip(env_mh.edge_src, env_mh.edge_dst)):
        if (u_i == n0 or v_i == n0) and e_i not in obs_base["candidate_uplink_edges"]:
            env_mh.edge_ele_mbps[e_i] = 0.70 * env_mh.edge_cap_mbps[e_i]
    obs_mh = env_mh.get_observation()
    w_full, _, _ = agent.select_action(obs_mh, deterministic=True)
    agent_nogat = copy.deepcopy(agent)
    with torch.no_grad():
        for name, param in agent_nogat.net.actor_gat.named_parameters():
            if "gat1" in name or "gat2" in name:
                param.zero_()
    w_nogat, _, _ = agent_nogat.select_action(obs_mh, deterministic=True)
    x_pos = np.arange(2)
    width = 0.34
    ax4.bar(x_pos - width / 2, [float(w_full[0]) * 100, float(w_full[1]) * 100], width, color="#0066CC", label="GAT+PPO v3 (Full Graph Attention)")
    ax4.bar(x_pos + width / 2, [float(w_nogat[0]) * 100, float(w_nogat[1]) * 100], width, color="#95A5A6", label="No-GAT (Zeroed gat1/gat2)")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(["Congested Agg0 Sub-tree", "Clean Path"])
    ax4.set_ylim(0, 118)
    ax4.set_ylabel("Allocated Traffic Weight (%)")
    ax4.set_title(f"Multi-Hop Graph Attention Ablation (GATDiff = {float(w_full[1]-w_nogat[1]):+.3f})", fontsize=11, fontweight="bold")
    for xp, wf_v, wn_v in zip(x_pos, w_full, w_nogat):
        ax4.text(xp - width / 2, float(wf_v) * 100 + 2, f"{float(wf_v)*100:.1f}%", ha="center", fontsize=9, fontweight="bold")
        ax4.text(xp + width / 2, float(wn_v) * 100 + 2, f"{float(wn_v)*100:.1f}%", ha="center", fontsize=9)
    ax4.legend(loc="upper left", fontsize=8.5)
    ax4.grid(axis="y", ls=":", alpha=0.45)

    plt.suptitle("WP06 v3: OFFLINE GAT+PPO LOSSES, ABLATION STUDY & EDGE-CASE DIAGNOSTICS", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    fig.savefig(out_png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline Two-Stage Pre-Training GAT+PPO v3 Router (WP06 v3)")
    parser.add_argument("--episodes", type=int, default=200, help="Tổng số episode PPO Fine-Tuning")
    parser.add_argument("--steps-per-ep", type=int, default=32, help="Số bước mỗi episode")
    parser.add_argument("--update-every", type=int, default=8, help="Số episode gom 1 batch PPO update")
    parser.add_argument("--eval-every", type=int, default=16, help="Chu kỳ đánh giá và lưu checkpoint")
    parser.add_argument("--minibatch-size", type=int, default=64, help="Kích thước mini-batch PPO")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Learning rate khởi đầu Actor pha PPO")
    parser.add_argument("--critic-lr", type=float, default=8e-4, help="Learning rate khởi đầu Critic pha PPO")
    parser.add_argument("--min-lr-ratio", type=float, default=0.10, help="Tỷ lệ LR tối thiểu cuối Cosine Decay")
    parser.add_argument("--entropy-start", type=float, default=0.004, help="Hệ số entropy khởi đầu pha PPO")
    parser.add_argument("--entropy-end", type=float, default=0.0005, help="Hệ số entropy cuối Cosine Annealing")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="Số epoch cập nhật trên mỗi batch")
    parser.add_argument("--bc-samples", type=int, default=1800, help="Số mẫu Water-Filling cho pha BC Warm-Start")
    parser.add_argument("--bc-epochs", type=int, default=12, help="Số epoch huấn luyện BC Warm-Start")
    parser.add_argument("--bc-lr", type=float, default=1e-3, help="Learning rate khởi đầu pha BC Warm-Start")
    parser.add_argument("--bc-pm-dropout", type=float, default=0.30, help="Xác suất Modality Dropout khởi đầu trên pm_stack pha BC")
    parser.add_argument("--bc-kl-anchor", type=float, default=0.025, help="Hệ số KL neo nhẹ về policy BC trong pha PPO để không quên kịch bản biên")
    parser.add_argument("--critic-warmup-eps", type=int, default=24, help="Số episode Critic Warm-Up đóng băng Actor")
    parser.add_argument("--no-bc-warmstart", action="store_true", help="Tắt BC Warm-Start để chạy PPO từ đầu (Ablation)")
    parser.add_argument("--resume", default=None, help="Đường dẫn checkpoint .pt để huấn luyện tinh chỉnh tiếp")
    parser.add_argument("--diagnostics-only", action="store_true", help="Chỉ xuất biểu đồ chart_gat_offline_diagnostics.png từ checkpoint hiện có")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--reward-mode", choices=["r0", "r2", "r4", "r5"], default="r4", help="Che do ham thuong PPO (mac dinh R4 CMDP+Regret)")
    parser.add_argument("--gamma", type=float, default=0.70, help="He so chiet khau GAE (mac dinh 0.70)")
    parser.add_argument("--u0", type=float, default=0.75, help="Nguong bao hoa ap suat u0 cua R4")
    parser.add_argument("--beta", type=float, default=4.0, help="Do doc ham phat loi beta cua R4")
    parser.add_argument("--kappa", type=float, default=4.0, help="He so khuech dai regret tanh kappa cua R4")
    parser.add_argument("--no-domain-rand", action="store_true", help="Tắt Domain Randomization")
    parser.add_argument("--output", default=None, help="Đường dẫn file .pt đầu ra")
    cli_args = parser.parse_args()
    if cli_args.diagnostics_only:
        _out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_checkpoints")
        _ckpt = cli_args.output or os.path.join(_out_dir, "best_gat_ppo_policy.pt")
        _diag = os.path.join(_out_dir, "chart_gat_offline_diagnostics.png")
        generate_offline_gat_diagnostics_chart(
            ckpt_path=_ckpt,
            history_csv_path=os.path.join(_out_dir, "training_history_gat_ppo.csv"),
            bc_csv_path=os.path.join(_out_dir, "bc_history_gat_ppo.csv"),
            out_png_path=_diag,
        )
        print(f"[+] Đã xuất biểu đồ kiểm định GAT Offline: {_diag}")
    else:
        train(cli_args)
