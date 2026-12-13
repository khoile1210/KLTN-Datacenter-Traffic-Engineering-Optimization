#!/usr/bin/env python3
"""
Bộ thực nghiệm Đối chuẩn & Tuyển chọn Hàm Phần thưởng RL (P0.4-C + R2/R3):
  - So sánh R0 (WP06 v3), R2 (Regret-only cố định), R4 (CMDP Lagrangian + Counterfactual Regret + (1-gamma)),
    và R5 (Asinh Counterfactual Congestion + Load Balance + Fabric Lyapunov + Dual-Threshold Barrier)
  - 5-Seed Pure RL Ablation (cô lập hoàn toàn tín hiệu reward, cf_adv_coef=0)
  - 5-Seed BC + PPO Warm-Start Ablation (kèm Cosine LR Decay cho Actor & Critic)
  - 3x3 Plateau Sensitivity (u0 in {0.70, 0.75, 0.80} x beta in {3.0, 4.0, 5.0})
  - 5-Seed S2 Workload Drift Online Transfer (End-to-End & Matched-Pretrained + Online R4/R5 Surrogate)
  - Tách bạch hoàn toàn MaxStepKL (approx_kl) và MaxAnchorKL (kl_anchor)
  - Tự động xuất đầy đủ báo cáo Markdown, JSON, CSV và 4 biểu đồ 300-DPI vào:
        ml_engine/routing/results/reward_selection_{YYYY-MM-DD_HH-MM-SS}/
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
from datetime import datetime
import json
import os
import sys
import time
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml_engine.routing.dcn_env import DCNGymEnv
from ml_engine.routing.ppo_agent import PPOAgent, PPOHyperParams
from ml_engine.routing.reward_functions import (
    R4RewardState,
    compute_online_r4_surrogate_reward,
    compute_online_r5_surrogate_reward,
    jains_fairness_index,
)
from ml_engine.routing.train_sim import _collect_bc_dataset, evaluate_edge_cases
from ml_engine.routing.water_filling_oracle import compute_water_filling_weights

SEEDS_5 = [42, 101, 202, 303, 404]
REWARD_MODES = ["r0", "r2", "r4", "r5"]
MODE_LABELS = {
    "r0": "R0 (WP06 v3 Raw)",
    "r2": "R2 (Fixed Regret)",
    "r4": "R4 (CMDP+Regret+1-g)",
    "r5": "R5 (Lyap+Bal+Barrier)",
}
MODE_COLORS = {
    "r0": "#5B8FF9",
    "r2": "#9270CA",
    "r4": "#5AD8A6",
    "r5": "#FF9F40",
}

_EVAL_CACHE: Dict = {}


def _init_worker():
    torch.set_num_threads(1)


def _rollout_physical(env: DCNGymEnv, n_eps: int, base_seed: int, policy_fn) -> Dict[str, float]:
    v3_rs, cvx_cs, j_acts, j_locs, p_max_us, drops, ecn_ovs, q_ovs = [], [], [], [], [], [], [], []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=base_seed + ep)
        done = False
        while not done:
            w = np.asarray(policy_fn(obs), dtype=np.float32)
            w = np.maximum(w, 0.0)
            w = w / max(float(w.sum()), 1e-9)
            obs, r_raw, term, trunc, info = env.step(w)
            done = term or trunc
            v3_rs.append(float(info.get("v3_reward", r_raw)))
            cvx_cs.append(float(info.get("convex_cost", 0.0)))
            j_acts.append(float(info.get("jains_active", 1.0)))
            j_locs.append(float(info.get("jains_local", 1.0)))
            p_max_us.append(float(info.get("path_max_util", info.get("max_link_util", 0.0))))
            drops.append(float(info.get("drop_rate", 0.0)))
            ecn_ovs.append(1.0 if float(info.get("max_ecn_alive", 0.0)) >= 0.35 else 0.0)
            q_ovs.append(1.0 if float(info.get("max_q_alive", 0.0)) >= 0.40 else 0.0)
    return {
        "v3_reward": float(np.mean(v3_rs)),
        "convex_cost": float(np.mean(cvx_cs)),
        "jains_active": float(np.mean(j_acts)),
        "jains_local": float(np.mean(j_locs)),
        "path_max_util_pct": float(np.mean(p_max_us) * 100.0),
        "p95_util_pct": float(np.percentile(p_max_us, 95) * 100.0),
        "drop_rate_pct": float(np.mean(drops) * 100.0),
        "ecn_ov_pct": float(np.mean(ecn_ovs) * 100.0),
        "queue_ov_pct": float(np.mean(q_ovs) * 100.0),
    }


def _evaluate_fast(agent: PPOAgent, base_seed: int = 3000, n_eps: int = 10) -> Dict[str, float]:
    eval_env = DCNGymEnv(max_steps_per_episode=24, domain_randomization=False, seed=base_seed, reward_mode="r0")
    key = ("fast", base_seed, n_eps)
    if key not in _EVAL_CACHE:
        _EVAL_CACHE[key] = (
            _rollout_physical(eval_env, n_eps, base_seed, lambda o: compute_water_filling_weights(o, demand_mbps=5.5, alive_floor=0.0)),
            _rollout_physical(eval_env, n_eps, base_seed, lambda o: np.full(len(o["candidate_paths"]), 1.0 / len(o["candidate_paths"]), dtype=np.float32)),
        )
    wf_m, uni_m = _EVAL_CACHE[key]
    ppo_m = _rollout_physical(eval_env, n_eps, base_seed, lambda o: agent.select_action(o, deterministic=True)[0])
    cvx_den = max(uni_m["convex_cost"] - wf_m["convex_cost"], 1e-6)
    v3_den = max(wf_m["v3_reward"] - uni_m["v3_reward"], 1e-6)
    return {
        "cvx_oracle_gap_pct": round(100.0 * (uni_m["convex_cost"] - ppo_m["convex_cost"]) / cvx_den, 2),
        "v3_oracle_gap_pct": round(100.0 * (ppo_m["v3_reward"] - uni_m["v3_reward"]) / v3_den, 2),
        "jains_active": round(ppo_m["jains_active"], 4),
        "drop_rate_pct": round(ppo_m["drop_rate_pct"], 4),
        "ecn_ov_pct": round(ppo_m["ecn_ov_pct"], 2),
        "convex_cost": round(ppo_m["convex_cost"], 4),
    }


def _evaluate_full(agent: PPOAgent, base_seed: int = 3000, n_eps: int = 14) -> Dict[str, float]:
    eval_env = DCNGymEnv(max_steps_per_episode=24, domain_randomization=False, seed=base_seed, reward_mode="r0")
    eval_rand = DCNGymEnv(max_steps_per_episode=20, domain_randomization=True, seed=base_seed + 500, reward_mode="r0")
    key = ("full", base_seed, n_eps)
    if key not in _EVAL_CACHE:
        _EVAL_CACHE[key] = (
            _rollout_physical(eval_env, n_eps, base_seed, lambda o: compute_water_filling_weights(o, demand_mbps=5.5, alive_floor=0.0)),
            _rollout_physical(eval_env, n_eps, base_seed, lambda o: np.full(len(o["candidate_paths"]), 1.0 / len(o["candidate_paths"]), dtype=np.float32)),
            _rollout_physical(eval_rand, 8, base_seed + 100, lambda o: compute_water_filling_weights(o, demand_mbps=5.5, alive_floor=0.0)),
            _rollout_physical(eval_rand, 8, base_seed + 100, lambda o: np.full(len(o["candidate_paths"]), 1.0 / len(o["candidate_paths"]), dtype=np.float32)),
        )
    wf_m, uni_m, rand_wf, rand_uni = _EVAL_CACHE[key]
    ppo_m = _rollout_physical(eval_env, n_eps, base_seed, lambda o: agent.select_action(o, deterministic=True)[0])
    rand_ppo = _rollout_physical(eval_rand, 8, base_seed + 100, lambda o: agent.select_action(o, deterministic=True)[0])
    gates = evaluate_edge_cases(agent)

    cvx_den = max(uni_m["convex_cost"] - wf_m["convex_cost"], 1e-6)
    v3_den = max(wf_m["v3_reward"] - uni_m["v3_reward"], 1e-6)
    rand_den = max(rand_uni["convex_cost"] - rand_wf["convex_cost"], 1e-6)
    return {
        "cvx_oracle_gap_pct": round(100.0 * (uni_m["convex_cost"] - ppo_m["convex_cost"]) / cvx_den, 2),
        "v3_oracle_gap_pct": round(100.0 * (ppo_m["v3_reward"] - uni_m["v3_reward"]) / v3_den, 2),
        "zeroshot_multik_gap_pct": round(100.0 * (rand_uni["convex_cost"] - rand_ppo["convex_cost"]) / rand_den, 2),
        "convex_cost": round(ppo_m["convex_cost"], 4),
        "jains_active": round(ppo_m["jains_active"], 4),
        "jains_local": round(ppo_m["jains_local"], 4),
        "path_max_util_pct": round(ppo_m["path_max_util_pct"], 2),
        "p95_util_pct": round(ppo_m["p95_util_pct"], 2),
        "drop_rate_pct": round(ppo_m["drop_rate_pct"], 4),
        "queue_ov_pct": round(ppo_m["queue_ov_pct"], 2),
        "ecn_ov_pct": round(ppo_m["ecn_ov_pct"], 2),
        "g1_dead_alloc_pct": round(gates["dead_w"] * 100.0, 4),
        "g2_severe95_clean_pct": round(gates["severe_clean_w"] * 100.0, 2),
        "g3_cap50_skew_pct": round(gates["cap_skew"] * 100.0, 2),
        "g4_k34_bad_w_pct": round(gates["k34_max_bad_w"] * 100.0, 2),
        "gat_ablation_diff": round(gates["gat_ablation_diff"], 4),
    }


def _make_ablation_agent(seed: int, reward_mode: str = "r4", gamma: float = 0.70, u0: float = 0.75, beta: float = 4.0, pure_signal: bool = True) -> PPOAgent:
    torch.manual_seed(seed)
    np.random.seed(seed)
    hp = PPOHyperParams(
        hidden_dim=48,
        critic_hidden_dim=32,
        num_heads=4,
        critic_num_heads=2,
        lr=3.0e-4,
        critic_lr=8.0e-4,
        gamma=gamma,
        gae_lambda=0.90,
        ppo_epochs=2,
        minibatch_size=32,
        entropy_coef=0.006,
        cf_adv_coef=0.0 if pure_signal else 0.50,
        reward_mode=reward_mode,
        u0=u0,
        beta=beta,
        kappa=4.0,
    )
    return PPOAgent(hp=hp)


def _worker_init_pair(seed: int):
    ag_r = _make_ablation_agent(seed, reward_mode="r4", pure_signal=True)
    rand_sd = {k: v.cpu().clone() for k, v in ag_r.net.state_dict().items()}

    ag_bc = _make_ablation_agent(seed, reward_mode="r4", pure_signal=True)
    ag_bc.net.load_state_dict(rand_sd)
    bc_obs, bc_tgt = _collect_bc_dataset(num_samples=480, seed=seed, domain_randomization=True)
    bc_rng = np.random.default_rng(seed + 999)
    for _ in range(8):
        perm = bc_rng.permutation(len(bc_obs))
        for st_i in range(0, len(bc_obs), 32):
            mb = perm[st_i : st_i + 32]
            ag_bc.bc_warmstart_step(
                [bc_obs[int(i)] for i in mb],
                [bc_tgt[int(i)] for i in mb],
                lr=1.5e-3,
                pm_dropout_prob=0.20,
            )
    bc_sd = {k: v.cpu().clone() for k, v in ag_bc.net.state_dict().items()}
    return seed, rand_sd, bc_sd


def _worker_train_regime(task):
    regime, mode, seed, init_sd, episodes, u0, beta, full_eval, return_ckpt = task
    torch.manual_seed(seed + 1000)
    np.random.seed(seed + 1000)
    gamma_val = 0.70
    agent = _make_ablation_agent(seed, reward_mode=mode, gamma=gamma_val, u0=u0, beta=beta, pure_signal=True)
    agent.net.load_state_dict(init_sd)
    agent.actor_optimizer = torch.optim.Adam(agent.net.actor_parameters(), lr=agent.hp.lr, eps=1e-5)
    agent.critic_optimizer = torch.optim.Adam(agent.net.critic_parameters(), lr=agent.hp.critic_lr, eps=1e-5)

    r_state = R4RewardState()
    agent.reward_state = r_state
    env = DCNGymEnv(
        max_steps_per_episode=24,
        domain_randomization=True,
        seed=seed,
        reward_mode=mode,
        r4_state=r_state,
        gamma=gamma_val,
        u0=u0,
        beta=beta,
        kappa=4.0,
    )

    traj = []
    # Critic Warm-Up cho BC_PPO & Plateau_3x3 (khớp pha 1B train_sim.py)
    if regime in ("BC_PPO", "Plateau_3x3"):
        cw_buf = []
        for cw_ep in range(1, 9):
            obs, _ = env.reset(seed=seed * 100 + 8000 + cw_ep)
            done = False
            while not done:
                w, lp, val = agent.select_action(obs, deterministic=False)
                next_obs, rew, term, trunc, _ = env.step(w)
                done = term or trunc
                cw_buf.append({
                    "obs": obs, "next_obs": next_obs, "value": val,
                    "reward": float(rew), "done": done, "terminated": term,
                })
                obs = next_obs
        agent.critic_warmup_update(cw_buf, epochs=4)

    actor_scheduler = None
    critic_scheduler = None
    if regime in ("BC_PPO", "Plateau_3x3"):
        total_updates = max(1, episodes // 4)
        actor_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            agent.actor_optimizer,
            T_max=total_updates,
            eta_min=max(float(agent.hp.lr) * 0.10, 1.5e-5),
        )
        critic_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            agent.critic_optimizer,
            T_max=total_updates,
            eta_min=max(float(agent.hp.critic_lr) * 0.10, 1e-4),
        )

    v_losses, c_r2s, kls, lam_d_hist, lam_e_hist = [], [], [], [], []
    b_drops, b_ecns = [], []
    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed * 100 + ep)
        done = False
        while not done:
            w, lp, val = agent.select_action(obs, deterministic=False)
            raw_u = agent.last_raw_u
            next_obs, rew, term, trunc, info = env.step(w)
            done = term or trunc
            traj.append({
                "obs": obs,
                "next_obs": next_obs,
                "action": w,
                "raw_u": raw_u,
                "log_prob": lp,
                "value": val,
                "reward": float(rew),
                "done": done,
                "terminated": term,
                "cf_delta": float(info.get("cf_delta_vs_uniform", 0.0)),
            })
            b_drops.append(float(info.get("drop_rate", 0.0)))
            b_ecns.append(float(info.get("max_ecn_alive", 0.0)))
            obs = next_obs

        if ep % 4 == 0 and traj:
            st = agent.update(traj)
            v_losses.append(float(st["value_loss"]))
            c_r2s.append(float(st.get("critic_r2", 0.0)))
            kls.append(float(st["approx_kl"]))
            if mode == "r4" and b_drops:
                eps_ecn = float(agent.reward_state.eps_ecn)
                ecn_viol_rate = float(np.mean([1.0 if e >= eps_ecn else 0.0 for e in b_ecns]))
                ecn_excess = float(np.mean([max(0.0, e - eps_ecn) for e in b_ecns]))
                ld, le = agent.reward_state.update_dual(
                    float(np.mean(b_drops)),
                    float(np.mean(b_ecns)),
                    ecn_viol_rate=ecn_viol_rate,
                    ecn_excess=ecn_excess,
                )
                lam_d_hist.append(ld)
                lam_e_hist.append(le)
            if actor_scheduler is not None:
                actor_scheduler.step()
            if critic_scheduler is not None:
                critic_scheduler.step()
            traj.clear()
            b_drops.clear()
            b_ecns.clear()

    ev = _evaluate_full(agent, base_seed=3000, n_eps=14) if full_eval else _evaluate_fast(agent, base_seed=3000, n_eps=10)
    ev["mean_value_loss"] = round(float(np.mean(v_losses)) if v_losses else 0.0, 5)
    ev["final_critic_r2"] = round(float(c_r2s[-1]) if c_r2s else 0.0, 4)
    ev["mean_approx_kl"] = round(float(np.mean(kls)) if kls else 0.0, 5)
    ev["final_lam_drop"] = round(float(agent.reward_state.lam_drop), 3) if mode == "r4" else None
    ev["final_lam_ecn"] = round(float(agent.reward_state.lam_ecn), 3) if mode == "r4" else None

    out_sd = {k: v.cpu().clone() for k, v in agent.net.state_dict().items()} if return_ckpt else None
    out_rms = agent.ret_rms.state_dict() if return_ckpt else None
    out_rs = agent.reward_state.state_dict() if return_ckpt else None
    return {
        "regime": regime,
        "mode": mode,
        "seed": seed,
        "u0": u0,
        "beta": beta,
        "metrics": ev,
        "lam_d_hist": lam_d_hist,
        "lam_e_hist": lam_e_hist,
        "out_sd": out_sd,
        "out_rms": out_rms,
        "out_rs": out_rs,
    }


def _worker_s2_drift_transfer(task):
    tag, pre_mode, online_mode, pre_sd, pre_rms, pre_rs, seed, n_batches = task
    torch.manual_seed(seed + 7000)
    np.random.seed(seed + 7000)
    agent = _make_ablation_agent(seed, reward_mode=online_mode, gamma=0.70, pure_signal=True)
    agent.net.load_state_dict(pre_sd)
    if pre_rms:
        agent.ret_rms.load_state_dict(pre_rms)
    if pre_rs and online_mode == "r4":
        agent.reward_state.load_state_dict(pre_rs)
    agent.project_log_sigma(0.90 * 0.08)
    agent.soft_reset_ret_rms_for_online(32.0)

    anchor_net = copy.deepcopy(agent.net)
    anchor_net.eval()
    for p in anchor_net.parameters():
        p.requires_grad_(False)

    drift_env = DCNGymEnv(max_steps_per_episode=32, domain_randomization=False, seed=seed, reward_mode="r0")
    pre_ev = _evaluate_fast(agent, base_seed=4000, n_eps=10)

    kl_coef = 0.15
    step_kls, anc_kls, ents, cr2s, vlosses = [], [], [], [], []
    step_curve = []

    for b_idx in range(1, n_batches + 1):
        parity = 0 if b_idx <= (n_batches // 2) else 1
        drift_env.reset(seed=seed + b_idx * 17)
        drift_env.edge_dead_mask[:] = False
        drift_env.edge_cap_mbps[:] = drift_env.base_edge_cap_mbps
        drift_env.edge_drops[:] = 0.0
        drift_env.edge_bg_mbps[:] = 0.28 * drift_env.edge_cap_mbps
        drift_env.edge_ele_mbps[:] = 0.0
        for e_i in range(parity, len(drift_env.edge_bg_mbps), 2):
            drift_env.edge_ele_mbps[e_i] = 0.48 * drift_env.edge_cap_mbps[e_i]
        u_dr = drift_env._compute_raw_utils()
        drift_env.edge_queue_norm, drift_env.edge_ecn_norm = drift_env._simulate_queue_and_ecn(u_dr, stochastic=False)
        obs = drift_env.get_observation()

        batch_tr = []
        b_drops, b_ecns = [], []
        for _ in range(16):
            # Mô phỏng đúng Online Policy Sampling (sigma đã được chiếu <= 0.90*0.08) + Online Surrogate
            with torch.inference_mode():
                _, mu, sig, val, alive = agent.net.forward_policy(obs, compute_value=True)
                n_alive = int(alive.sum().item())
                eps = torch.randn_like(mu) * alive.to(mu.dtype)
                eps_c = (eps - eps.sum() / float(max(n_alive, 1))) * alive.to(mu.dtype)
                u_a = mu + sig * eps_c
                u_t = u_a - (u_a * alive.to(mu.dtype)).sum() / float(max(n_alive, 1))
                w_vec = torch.softmax(u_t, dim=-1)
                from ml_engine.routing.ppo_agent import zero_sum_log_prob
                lp_f = float(zero_sum_log_prob(u_t, mu, sig, alive_mask=alive).item())
                w_np = w_vec.cpu().numpy().astype(np.float32)
                raw_u_np = u_t.cpu().numpy().astype(np.float32)

            demand = float(drift_env.current_demand["demand_mbps"])
            paths = drift_env.current_demand["candidate_paths"]
            cand_caps = [
                min(float(drift_env.edge_cap_mbps[e]) for e in p if not drift_env.edge_dead_mask[e])
                for p in paths
            ]

            next_obs, r_v3, term, trunc, info = drift_env.step(w_np)
            next_ea = next_obs["edge_attr"]
            post_pu = [max(float(next_ea[e, 0]) for e in p) for p in paths]
            post_pq = [max(float(next_ea[e, 4]) for e in p) for p in paths]
            post_pe = [max(float(next_ea[e, 5]) for e in p) for p in paths]
            dr_v = float(info.get("drop_rate", 0.0))

            if online_mode == "r4":
                r_on, _ = compute_online_r4_surrogate_reward(
                    post_path_utils=post_pu,
                    post_path_queues=post_pq,
                    post_path_ecns=post_pe,
                    action_weights=w_np,
                    drop_rate=dr_v,
                    est_demand_mbps=demand,
                    cand_cap_mbps=cand_caps,
                    r4_state=agent.reward_state,
                    gamma=0.70,
                    apply_discount_scale=False,
                )
            elif online_mode == "r5":
                r_on, _ = compute_online_r5_surrogate_reward(
                    post_path_utils=post_pu,
                    post_path_queues=post_pq,
                    post_path_ecns=post_pe,
                    action_weights=w_np,
                    drop_rate=dr_v,
                    est_demand_mbps=demand,
                    cand_cap_mbps=cand_caps,
                    gamma=0.70,
                    apply_discount_scale=False,
                )
            else:
                r_on = float(r_v3)

            batch_tr.append({
                "obs": obs,
                "action": w_np,
                "raw_u": raw_u_np,
                "log_prob": lp_f,
                "value": float(val.item()),
                "reward": float(r_on),
                "done": True,
                "terminated": True,
            })
            b_drops.append(dr_v)
            b_ecns.append(float(max(post_pe)) if post_pe else 0.0)
            obs = next_obs
            if term or trunc:
                drift_env.reset(seed=seed + b_idx * 101 + 3)
                drift_env.edge_dead_mask[:] = False
                drift_env.edge_cap_mbps[:] = drift_env.base_edge_cap_mbps
                drift_env.edge_drops[:] = 0.0
                drift_env.edge_bg_mbps[:] = 0.28 * drift_env.edge_cap_mbps
                drift_env.edge_ele_mbps[:] = 0.0
                for e_i in range(parity, len(drift_env.edge_bg_mbps), 2):
                    drift_env.edge_ele_mbps[e_i] = 0.48 * drift_env.edge_cap_mbps[e_i]
                u_dr = drift_env._compute_raw_utils()
                drift_env.edge_queue_norm, drift_env.edge_ecn_norm = drift_env._simulate_queue_and_ecn(u_dr, stochastic=False)
                obs = drift_env.get_observation()

        prev_sd = {k: v.detach().cpu().clone() for k, v in agent.net.state_dict().items()}
        st = agent.online_fine_tune_batch(
            batch_tr,
            lr=2e-5,
            ppo_epochs=2,
            clip_eps=0.10,
            anchor_net=anchor_net,
            kl_anchor_coef=kl_coef,
            sigma_cap=0.08,
            mean_only_kl_anchor=(online_mode in ("r4", "r5")),
        )
        kl_step = float(st.get("approx_kl", 0.0))
        kl_anc = float(st.get("kl_anchor", 0.0))
        skip_swap = (kl_step > 0.15) or (kl_anc > 0.35)
        if skip_swap:
            agent.net.load_state_dict(prev_sd)
        if online_mode == "r4":
            eps_ecn = float(agent.reward_state.eps_ecn)
            ecn_viol_rate = float(np.mean([1.0 if e >= eps_ecn else 0.0 for e in b_ecns])) if b_ecns else 0.0
            ecn_excess = float(np.mean([max(0.0, e - eps_ecn) for e in b_ecns])) if b_ecns else 0.0
            agent.reward_state.update_dual(
                float(np.mean(b_drops)) if b_drops else 0.0,
                float(np.mean(b_ecns)) if b_ecns else 0.0,
                lr_scale=0.25,
                ecn_viol_rate=ecn_viol_rate,
                ecn_excess=ecn_excess,
            )
        if online_mode in ("r4", "r5"):
            if kl_anc > 0.25:
                kl_coef = min(1.0, kl_coef * 1.5)
            elif kl_anc < 0.10:
                kl_coef = max(0.05, kl_coef * 0.90)

        step_kls.append(kl_step)
        anc_kls.append(kl_anc)
        ents.append(float(st.get("entropy", 0.0)))
        cr2s.append(float(st.get("critic_r2", 0.0)))
        vlosses.append(float(st.get("value_loss", 0.0)))
        if b_idx in (1, 6, 12, 18, n_batches):
            cur_ev = _evaluate_fast(agent, base_seed=4000, n_eps=8)
            step_curve.append({
                "batch": b_idx,
                "cvx_gap": cur_ev["cvx_oracle_gap_pct"],
                "v3_gap": cur_ev["v3_oracle_gap_pct"],
                "entropy": float(st.get("entropy", 0.0)),
                "approx_kl": kl_step,
                "kl_anchor": kl_anc,
                "critic_r2": float(st.get("critic_r2", 0.0)),
            })

    post_ev = _evaluate_fast(agent, base_seed=4000, n_eps=10)
    ent_std = float(np.std(ents)) if ents else 0.0
    return {
        "tag": tag,
        "pre_mode": pre_mode,
        "online_mode": online_mode,
        "seed": seed,
        "pre_cvx_gap_pct": pre_ev["cvx_oracle_gap_pct"],
        "post_cvx_gap_pct": post_ev["cvx_oracle_gap_pct"],
        "delta_cvx_gap_pct": round(post_ev["cvx_oracle_gap_pct"] - pre_ev["cvx_oracle_gap_pct"], 2),
        "post_v3_gap_pct": post_ev["v3_oracle_gap_pct"],
        "post_jains_active": post_ev["jains_active"],
        "post_drop_pct": post_ev["drop_rate_pct"],
        "post_ecn_ov_pct": post_ev["ecn_ov_pct"],
        "max_approx_kl": round(float(max(step_kls)) if step_kls else 0.0, 5),
        "mean_approx_kl": round(float(np.mean(step_kls)) if step_kls else 0.0, 5),
        "max_kl_anchor": round(float(max(anc_kls)) if anc_kls else 0.0, 5),
        "mean_kl_anchor": round(float(np.mean(anc_kls)) if anc_kls else 0.0, 5),
        "ent_std": round(ent_std, 5),
        "mean_critic_r2": round(float(np.mean(cr2s)) if cr2s else 0.0, 4),
        "mean_vloss": round(float(np.mean(vlosses)) if vlosses else 0.0, 5),
        "curve": step_curve,
    }


def _agg_mean_std(rows: List[Dict], keys: List[str]) -> Dict[str, Tuple[float, float]]:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if r.get(k) is not None]
        if vals:
            out[k] = (float(np.mean(vals)), float(np.std(vals)))
        else:
            out[k] = (0.0, 0.0)
    return out


def _plot_charts(out_dir: str, ab_rows: List[Dict], plat_rows: List[Dict], s2_rows: List[Dict], dual_traces: List[Dict], n_seeds: int = 5):
    # 1. N-Seed Pure RL & BC+PPO Ablation
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    metrics = [
        ("cvx_oracle_gap_pct", "Convex Oracle Gap (%)", "Higher is Better"),
        ("jains_active", "Active Link Jain's Fairness", "Higher is Better"),
        ("ecn_ov_pct", "ECN Congestion Violation (%)", "Lower is Better"),
    ]
    x = np.arange(len(REWARD_MODES))
    w = 0.34
    for ax, (m_key, title, sub) in zip(axes, metrics):
        pure_m = [_agg_mean_std([r for r in ab_rows if r["regime"] == "Pure_RL" and r["mode"] == m], [m_key])[m_key] for m in REWARD_MODES]
        bc_m = [_agg_mean_std([r for r in ab_rows if r["regime"] == "BC_PPO" and r["mode"] == m], [m_key])[m_key] for m in REWARD_MODES]
        ax.bar(x - w / 2, [v[0] for v in pure_m], w, yerr=[v[1] for v in pure_m], capsize=4, color="#5B8FF9", edgecolor="#222", label="Pure RL (48 eps)")
        ax.bar(x + w / 2, [v[0] for v in bc_m], w, yerr=[v[1] for v in bc_m], capsize=4, color="#5AD8A6", edgecolor="#222", label="BC + PPO (64 eps)")
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in REWARD_MODES], fontweight="bold")
        ax.set_title(f"{title}\n({sub})", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.45)
        top_vals = [pm[0] + pm[1] for pm in pure_m] + [bm[0] + bm[1] for bm in bc_m]
        min_vals = [pm[0] - pm[1] for pm in pure_m] + [bm[0] - bm[1] for bm in bc_m]
        y_hi = max(top_vals) if top_vals else 1.0
        y_lo = min(0.0, min(min_vals)) if min_vals else 0.0
        span = max(y_hi - y_lo, 1e-3)
        ax.set_ylim(y_lo - 0.04 * span, y_hi + 0.16 * span)
        for xi, (pm, bm) in enumerate(zip(pure_m, bc_m)):
            ax.text(xi - w / 2, pm[0] + pm[1] + 0.02 * span, f"{pm[0]:.2f}", ha="center", va="bottom", fontsize=7.8)
            ax.text(xi + w / 2, bm[0] + bm[1] + 0.02 * span, f"{bm[0]:.2f}", ha="center", va="bottom", fontsize=7.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, fontsize=9.0, frameon=True)
    plt.suptitle(f"{n_seeds}-Seed Reward Function Ablation: R0 vs R2 vs R4 vs R5", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    fig.savefig(os.path.join(out_dir, "rl_01_reward_ablation_5seed.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. 3x3 Plateau Heatmap
    u0_vals = sorted(list({float(r["u0"]) for r in plat_rows}))
    beta_vals = sorted(list({float(r["beta"]) for r in plat_rows}))
    mat = np.zeros((len(u0_vals), len(beta_vals)))
    for i, u0_v in enumerate(u0_vals):
        for j, b_v in enumerate(beta_vals):
            sub_r = [float(r["cvx_oracle_gap_pct"]) for r in plat_rows if abs(r["u0"] - u0_v) < 1e-6 and abs(r["beta"] - b_v) < 1e-6]
            mat[i, j] = float(np.mean(sub_r)) if sub_r else 0.0
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    im = ax.imshow(mat, cmap="YlGn", aspect="auto")
    ax.set_xticks(np.arange(len(beta_vals)))
    ax.set_xticklabels([f"beta={b:.1f}" for b in beta_vals], fontweight="bold")
    ax.set_yticks(np.arange(len(u0_vals)))
    ax.set_yticklabels([f"u0={u:.2f}" for u in u0_vals], fontweight="bold")
    for i in range(len(u0_vals)):
        for j in range(len(beta_vals)):
            ax.text(j, i, f"{mat[i, j]:.1f}%", ha="center", va="center", color="#111", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Convex Oracle Gap (%)")
    ax.set_title("R4 Hyperparameter Plateau Sensitivity (3x3 Grid, Mean over Seeds)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "rl_02_r4_plateau_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. N-Seed S2 Drift Online Transfer (Separated MaxStepKL & MaxAnchorKL + R5)
    tags = ["E2E_R0", "E2E_R4", "E2E_R5", "Matched_R0", "Matched_R4", "Matched_R5"]
    tag_labels = ["E2E\nR0->R0", "E2E\nR4->R4", "E2E\nR5->R5", "Matched\nR4->R0", "Matched\nR4->R4", "Matched\nR4->R5"]
    tag_colors = [MODE_COLORS["r0"], MODE_COLORS["r4"], MODE_COLORS["r5"], "#85A9FF", "#87E8C3", "#FFB870"]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.4))
    s2_metrics = [
        ("post_cvx_gap_pct", "Post-Drift Convex Gap (%)", "Higher is Better", None),
        ("post_ecn_ov_pct", "Post-Drift ECN Violation (%)", "Lower is Better", None),
        ("mean_critic_r2", "Online Critic Fit R2", "Higher is Better", (0.0, "R2 = 0.0 Baseline")),
        ("max_approx_kl", "Max Step Approx KL (max_approx_kl)", "Gate <= 0.15", (0.15, "Step KL Gate (0.15)")),
        ("max_kl_anchor", "Max Anchor KL (max_kl_anchor)", "Gate <= 0.35", (0.35, "Anchor KL Gate (0.35)")),
        ("ent_std", "Exploration Entropy Std", "Gate > 0", None),
    ]
    x = np.arange(len(tags))
    for ax, (mk, title, sub, ref_line) in zip(axes.flat, s2_metrics):
        stats = [_agg_mean_std([r for r in s2_rows if r["tag"] == t], [mk])[mk] for t in tags]
        ax.bar(x, [v[0] for v in stats], yerr=[v[1] for v in stats], capsize=4, color=tag_colors, alpha=0.90, edgecolor="#222")
        if ref_line is not None:
            ax.axhline(ref_line[0], color="#B22222", ls="--", lw=1.4, label=ref_line[1])
            ax.legend(fontsize=8.2, loc="best")
        ax.set_xticks(x)
        ax.set_xticklabels(tag_labels, fontsize=8.5, fontweight="bold")
        ax.set_title(f"{title}\n({sub})", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.45)
        top_vals = [v[0] + v[1] for v in stats] + ([ref_line[0]] if ref_line is not None else [])
        bot_vals = [v[0] - v[1] for v in stats] + ([ref_line[0]] if ref_line is not None else [0.0])
        y_hi = max(top_vals) if top_vals else 1.0
        y_lo = min(0.0, min(bot_vals)) if bot_vals else 0.0
        span = max(y_hi - y_lo, 1e-5)
        ax.set_ylim(y_lo - (0.16 if y_lo < 0 else 0.05) * span, y_hi + 0.18 * span)
        for xi, (mu_v, sd_v) in enumerate(stats):
            if mk == "ent_std":
                fmt = f"{mu_v:.5f}"
            elif mk == "mean_critic_r2":
                fmt = f"{mu_v:+.3f}"
            else:
                fmt = f"{mu_v:.4f}" if abs(mu_v) < 0.05 else (f"{mu_v:.3f}" if abs(mu_v) < 2 else f"{mu_v:.1f}")
            if mu_v >= 0:
                ax.text(xi, mu_v + sd_v + 0.025 * span, fmt, ha="center", va="bottom", fontsize=8.0)
            else:
                ax.text(xi, mu_v - sd_v - 0.025 * span, fmt, ha="center", va="top", fontsize=8.0)
    plt.suptitle(f"{n_seeds}-Seed S2 Workload Drift Online Transfer: E2E & Matched-Pretrained (R0, R4, R5)", fontsize=13.0, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "rl_03_s2_online_transfer_5seed.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. CMDP Dual Dynamics (R4 BC+PPO)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))
    for tr in dual_traces:
        xs = np.arange(1, len(tr["lam_d_hist"]) + 1)
        ax1.plot(xs, tr["lam_d_hist"], lw=1.8, label=f"Seed {tr['seed']}")
        ax2.plot(xs, tr["lam_e_hist"], lw=1.8, label=f"Seed {tr['seed']}")
    ax1.set_title("CMDP Dual Multiplier lambda_drop Trajectory", fontsize=11, fontweight="bold")
    ax1.set_xlabel("PPO Update Step")
    ax1.set_ylabel("lambda_drop")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)
    ax2.set_title("CMDP Dual Multiplier lambda_ecn Trajectory", fontsize=11, fontweight="bold")
    ax2.set_xlabel("PPO Update Step")
    ax2.set_ylabel("lambda_ecn")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)
    plt.suptitle(f"R4 CMDP Lagrangian Dual Ascent Dynamics ({n_seeds} Seeds BC+PPO)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "rl_04_cmdp_dual_dynamics.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(workers: int, pure_eps: int, bcppo_eps: int, plat_eps: int, s2_batches: int, n_seeds: int = 5):
    seeds = SEEDS_5[: max(1, min(len(SEEDS_5), int(n_seeds)))]
    t0 = time.perf_counter()
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"reward_selection_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[RL-ABLATION] Khoi chay thuc nghiem {len(seeds)}-seed R0 vs R2 vs R4 vs R5 (workers={workers}) -> {out_dir}", flush=True)

    # 1. Build deterministic paired init states (Random + BC) across seeds
    init_pairs = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(seeds)), initializer=_init_worker) as pool:
        futs = [pool.submit(_worker_init_pair, s) for s in seeds]
        for fut in as_completed(futs):
            s, rand_sd, bc_sd = fut.result()
            init_pairs[s] = (rand_sd, bc_sd)
    print(f"[1/4] Da tao xong Random + BC init weights cho {len(seeds)} seeds ({time.perf_counter()-t0:.1f}s).", flush=True)

    # 2. Pure RL + BC+PPO + 3x3 Plateau (up to 3 seeds: 42, 101, 202)
    tasks = []
    for m in REWARD_MODES:
        for s in seeds:
            rand_sd, bc_sd = init_pairs[s]
            tasks.append(("Pure_RL", m, s, rand_sd, pure_eps, 0.75, 4.0, True, False))
            tasks.append(("BC_PPO", m, s, bc_sd, bcppo_eps, 0.75, 4.0, True, m in ("r0", "r4", "r5")))

    for u0_v in (0.70, 0.75, 0.80):
        for b_v in (3.0, 4.0, 5.0):
            for s in seeds[:3]:
                _, bc_sd = init_pairs[s]
                tasks.append(("Plateau_3x3", "r4", s, bc_sd, plat_eps, u0_v, b_v, False, False))

    ab_rows, plat_rows, dual_traces = [], [], []
    trained_ckpts: Dict[Tuple[str, int], Tuple[Dict, Dict, Dict]] = {}

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futs = [pool.submit(_worker_train_regime, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            row = {
                "regime": res["regime"],
                "mode": res["mode"],
                "seed": res["seed"],
                "u0": res["u0"],
                "beta": res["beta"],
                **res["metrics"],
            }
            if res["regime"] == "Plateau_3x3":
                plat_rows.append(row)
            else:
                ab_rows.append(row)
                if res["regime"] == "BC_PPO" and res["mode"] == "r4" and res["lam_d_hist"]:
                    dual_traces.append({"seed": res["seed"], "lam_d_hist": res["lam_d_hist"], "lam_e_hist": res["lam_e_hist"]})
                if res["regime"] == "BC_PPO" and res["out_sd"] is not None:
                    trained_ckpts[(res["mode"], res["seed"])] = (res["out_sd"], res["out_rms"], res["out_rs"])

    print(f"[2/4] Hoan tat {len(seeds)}-seed Pure RL, BC+PPO va 3x3 Plateau ({time.perf_counter()-t0:.1f}s).", flush=True)

    # 3. S2 Drift Online Transfer (End-to-End & Matched-Pretrained)
    s2_tasks = []
    for s in seeds:
        sd_r0, rms_r0, rs_r0 = trained_ckpts[("r0", s)]
        sd_r4, rms_r4, rs_r4 = trained_ckpts[("r4", s)]
        sd_r5, rms_r5, rs_r5 = trained_ckpts[("r5", s)]
        s2_tasks.append(("E2E_R0", "r0", "r0", sd_r0, rms_r0, rs_r0, s, s2_batches))
        s2_tasks.append(("E2E_R4", "r4", "r4", sd_r4, rms_r4, rs_r4, s, s2_batches))
        s2_tasks.append(("E2E_R5", "r5", "r5", sd_r5, rms_r5, rs_r5, s, s2_batches))
        s2_tasks.append(("Matched_R0", "r4", "r0", sd_r4, rms_r4, rs_r4, s, s2_batches))
        s2_tasks.append(("Matched_R4", "r4", "r4", sd_r4, rms_r4, rs_r4, s, s2_batches))
        s2_tasks.append(("Matched_R5", "r4", "r5", sd_r4, rms_r4, rs_r4, s, s2_batches))

    s2_rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futs = [pool.submit(_worker_s2_drift_transfer, t) for t in s2_tasks]
        for fut in as_completed(futs):
            r = fut.result()
            r.pop("curve", None)
            s2_rows.append(r)

    print(f"[3/4] Hoan tat {len(seeds)}-seed S2 Drift Online Transfer ({time.perf_counter()-t0:.1f}s).", flush=True)

    # 4. Save CSVs, Charts, JSON & Markdown Report
    pd.DataFrame(ab_rows).sort_values(["regime", "mode", "seed"]).to_csv(os.path.join(out_dir, "rl_5seed_ablation.csv"), index=False)
    pd.DataFrame(plat_rows).sort_values(["u0", "beta", "seed"]).to_csv(os.path.join(out_dir, "rl_plateau_grid.csv"), index=False)
    pd.DataFrame(s2_rows).sort_values(["tag", "seed"]).to_csv(os.path.join(out_dir, "rl_online_s2_drift_5seed.csv"), index=False)
    _plot_charts(out_dir, ab_rows, plat_rows, s2_rows, sorted(dual_traces, key=lambda x: x["seed"]), n_seeds=len(seeds))

    summary = {"generated_at": ts, "seeds": seeds, "elapsed_sec": round(time.perf_counter() - t0, 2), "ablation": {}, "plateau_grid": [], "s2_transfer": {}}
    md = [
        "# BÁO CÁO NGHIÊN CỨU & TUYỂN CHỌN HÀM PHẦN THƯỞNG RL (GAT+PPO — P0.4-C + R5)",
        "",
        f"- **Thời gian:** `{ts}` | **Seeds:** `{seeds}` | **Gamma:** `0.70`",
        "",
        "## 1. Công Thức Hàm Phần Thưởng So Sánh (R4 vs R5)",
        "",
        "- **R4 (CMDP Lagrangian + Tanh Counterfactual Regret):**",
        "$$r_t^{(R4)} = (1 - \\gamma)\\Big[\\tanh\\big(\\kappa\\,(C_{\\text{uni}} - C_{\\text{act}})\\big) - \\lambda_{\\text{drop}}\\,d_t - \\lambda_{\\text{ecn}}\\,\\max(0, \\text{ECN}_{t}^{\\max} - \\epsilon_{\\text{ecn}}) - 6\\,w_{\\text{dead}}\\Big]$$",
        "",
        "- **R5 (Asinh Counterfactual Congestion + Counterfactual Load-Balance + Fabric Lyapunov + Dual-Threshold Smooth Barrier):**",
        "$$r_t^{(R5)} = (1 - \\gamma)\\Big[w_{\\text{cong}}\\,\\operatorname{asinh}\\big(\\kappa\\,(C_5^{\\text{uni}} - C_5^{\\text{act}})\\big) + w_{\\text{bal}}\\,\\Delta B_5 + w_{\\text{lyap}}\\,\\Delta\\Phi_{\\text{fabric}}^{\\text{cf}} - w_{\\text{drop}}\\,d_t - w_{\\text{ecn}}\\,\\max(0, e_{\\max}^{\\text{act}} - e_{\\text{knee}}) - w_{\\text{ov}}\\,\\max(0, u_{\\max}^{\\text{act}} - u_{\\text{warn}})^2 - w_{\\text{dead}}\\,w_{\\text{dead\\_alloc}}\\Big]$$",
        "",
        f"## 2. Kết Quả {len(seeds)}-Seed Pure RL & BC+PPO (Mean ± Std)",
        "",
        "| Chế độ | Hàm thưởng | Cvx Oracle Gap (%) | v3 Oracle Gap (%) | Jain Active | Drop (%) | ECN Ov (%) | G2 Sev95 (%) | GAT Diff | Critic R2 | lam_drop | lam_ecn |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg in ("Pure_RL", "BC_PPO"):
        for m in REWARD_MODES:
            sub = [r for r in ab_rows if r["regime"] == reg and r["mode"] == m]
            agg = _agg_mean_std(sub, ["cvx_oracle_gap_pct", "v3_oracle_gap_pct", "jains_active", "drop_rate_pct", "ecn_ov_pct", "g2_severe95_clean_pct", "gat_ablation_diff", "final_critic_r2", "final_lam_drop", "final_lam_ecn"])
            summary["ablation"][f"{reg}_{m}"] = {k: {"mean": round(v[0], 4), "std": round(v[1], 4)} for k, v in agg.items()}
            lam_d_s = f"{agg['final_lam_drop'][0]:.3f}" if m == "r4" else "-"
            lam_e_s = f"{agg['final_lam_ecn'][0]:.3f}" if m == "r4" else "-"
            md.append(
                f"| `{reg}` | **{m.upper()}** | {agg['cvx_oracle_gap_pct'][0]:.2f}±{agg['cvx_oracle_gap_pct'][1]:.2f} | "
                f"{agg['v3_oracle_gap_pct'][0]:.2f}±{agg['v3_oracle_gap_pct'][1]:.2f} | "
                f"{agg['jains_active'][0]:.4f}±{agg['jains_active'][1]:.4f} | "
                f"{agg['drop_rate_pct'][0]:.3f} | {agg['ecn_ov_pct'][0]:.2f} | "
                f"{agg['g2_severe95_clean_pct'][0]:.2f} | {agg['gat_ablation_diff'][0]:+.4f} | "
                f"{agg['final_critic_r2'][0]:+.3f} | {lam_d_s} | {lam_e_s} |"
            )

    md.extend([
        "",
        "## 3. Phân Tích Đỉnh Phẳng Siêu Tham Số R4 (3x3 Grid Plateau)",
        "",
        "| u0 | beta | Mean Cvx Gap (%) | Mean Drop (%) |",
        "| :---: | :---: | :---: | :---: |",
    ])
    for u0_v in (0.70, 0.75, 0.80):
        for b_v in (3.0, 4.0, 5.0):
            sub = [r for r in plat_rows if abs(r["u0"] - u0_v) < 1e-6 and abs(r["beta"] - b_v) < 1e-6]
            agg = _agg_mean_std(sub, ["cvx_oracle_gap_pct", "drop_rate_pct"])
            summary["plateau_grid"].append({"u0": u0_v, "beta": b_v, "cvx_gap_mean": round(agg["cvx_oracle_gap_pct"][0], 2), "drop_mean": round(agg["drop_rate_pct"][0], 4)})
            md.append(f"| {u0_v:.2f} | {b_v:.1f} | {agg['cvx_oracle_gap_pct'][0]:.2f}±{agg['cvx_oracle_gap_pct'][1]:.2f} | {agg['drop_rate_pct'][0]:.4f} |")

    md.extend([
        "",
        f"## 4. Kết Quả {len(seeds)}-Seed S2 Workload Drift Online Transfer (End-to-End & Matched-Pretrained)",
        "",
        "| Tag | Pre -> Online | Pre CvxGap (%) | Post CvxGap (%) | Delta Gap | EntStd | MaxStepKL | MaxAnchorKL | Critic R2 | Post ECN Ov (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for t in ("E2E_R0", "E2E_R4", "E2E_R5", "Matched_R0", "Matched_R4", "Matched_R5"):
        sub = [r for r in s2_rows if r["tag"] == t]
        if not sub:
            continue
        agg = _agg_mean_std(
            sub,
            [
                "pre_cvx_gap_pct",
                "post_cvx_gap_pct",
                "delta_cvx_gap_pct",
                "ent_std",
                "max_approx_kl",
                "mean_approx_kl",
                "max_kl_anchor",
                "mean_kl_anchor",
                "mean_critic_r2",
                "post_ecn_ov_pct",
            ],
        )
        summary["s2_transfer"][t] = {k: {"mean": round(v[0], 4), "std": round(v[1], 4)} for k, v in agg.items()}
        p_m, o_m = sub[0]["pre_mode"].upper(), sub[0]["online_mode"].upper()
        md.append(
            f"| `{t}` | {p_m} -> {o_m} | {agg['pre_cvx_gap_pct'][0]:.2f} | "
            f"{agg['post_cvx_gap_pct'][0]:.2f}±{agg['post_cvx_gap_pct'][1]:.2f} | "
            f"{agg['delta_cvx_gap_pct'][0]:+.2f} | {agg['ent_std'][0]:.5f} | "
            f"{agg['max_approx_kl'][0]:.4f} | {agg['max_kl_anchor'][0]:.4f} | "
            f"{agg['mean_critic_r2'][0]:+.3f} | {agg['post_ecn_ov_pct'][0]:.2f} |"
        )

    with open(os.path.join(out_dir, "rl_reward_selection_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "rl_reward_selection_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"[4/4] Hoan tat bao cao + 4 bieu do 300-DPI tai: {out_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5-Seed RL Reward Function Ablation & S2 Drift Benchmark (P0.4-C + R5)")
    parser.add_argument("--workers", type=int, default=min(10, max(2, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--pure-eps", type=int, default=48)
    parser.add_argument("--bcppo-eps", type=int, default=64)
    parser.add_argument("--plat-eps", type=int, default=40)
    parser.add_argument("--s2-batches", type=int, default=24)
    a = parser.parse_args()
    run_benchmark(a.workers, a.pure_eps, a.bcppo_eps, a.plat_eps, a.s2_batches, a.seeds)
