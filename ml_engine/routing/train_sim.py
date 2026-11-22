#!/usr/bin/env python3
"""
Huấn luyện Offline GAT + PPO (Pha 1 Pre-training trên DCNGymEnv - WP06).

Chức năng:
  - Chạy Domain Randomization (topo chuẩn Clos 14 switch + biến thể kích thước/lỗi link)
    để GAT+PPO học tổng quát hóa Zero-Shot.
  - Đánh giá định kỳ trên topo chuẩn `controller/topology_config.json`, so sánh trực tiếp với
    ECMP Equal-Split Baseline về Reward, Jain's Fairness Index và Max Link Utilization.
  - Lưu mô hình tốt nhất -> ml_engine/routing/saved_checkpoints/best_gat_ppo_policy.pt
  - Xuất nhật ký hội tụ CSV + biểu đồ PNG 300-DPI.
"""

import argparse
import csv
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Bảo đảm import được dù chạy từ thư mục gốc hay từ ml_engine/routing/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml_engine.routing.dcn_env import DCNGymEnv
from ml_engine.routing.ppo_agent import PPOAgent, PPOHyperParams


def evaluate_policy(agent: PPOAgent, eval_env: DCNGymEnv, num_episodes: int = 8, base_seed: int = 1000) -> Dict[str, float]:
    """
    Đánh giá tích lũy nguyên Episode (matched-seed) giữa GAT+PPO (Flowcell đa đường)
    và Classic ECMP 5-Tuple Hash Baseline (mỗi luồng băm ngẫu nhiên vào 1 nhánh Uplink).
    """
    ppo_rewards, ecmp_rewards = [], []
    ppo_jains, ecmp_jains = [], []
    ppo_max_u, ecmp_max_u = [], []
    ppo_drops, ecmp_drops = [], []

    # 1. Chạy các episode với GAT+PPO
    for ep in range(num_episodes):
        obs, _ = eval_env.reset(seed=base_seed + ep)
        done = False
        while not done:
            action, _, _ = agent.select_action(obs, deterministic=True)
            obs, reward, term, trunc, info = eval_env.step(action)
            done = term or trunc
            ppo_rewards.append(reward)
            ppo_jains.append(info["jains_global"])
            ppo_max_u.append(info["max_link_util"])
            ppo_drops.append(info["drop_rate"])

    # 2. Chạy cùng chuỗi seed cho Classic ECMP (chọn 1 uplink theo hash giả lập)
    hash_rng = np.random.default_rng(base_seed + 999)
    for ep in range(num_episodes):
        obs, _ = eval_env.reset(seed=base_seed + ep)
        done = False
        while not done:
            k = len(obs["candidate_paths"])
            w_ecmp = np.zeros(k, dtype=np.float32)
            w_ecmp[int(hash_rng.integers(0, k))] = 1.0
            obs, reward, term, trunc, info = eval_env.step(w_ecmp)
            done = term or trunc
            ecmp_rewards.append(reward)
            ecmp_jains.append(info["jains_global"])
            ecmp_max_u.append(info["max_link_util"])
            ecmp_drops.append(info["drop_rate"])

    return {
        "ppo_reward": float(np.mean(ppo_rewards)),
        "ecmp_reward": float(np.mean(ecmp_rewards)),
        "ppo_jains": float(np.mean(ppo_jains)),
        "ecmp_jains": float(np.mean(ecmp_jains)),
        "ppo_max_util": float(np.mean(ppo_max_u)),
        "ecmp_max_util": float(np.mean(ecmp_max_u)),
        "ppo_drop": float(np.mean(ppo_drops)),
        "ecmp_drop": float(np.mean(ecmp_drops)),
    }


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
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    axes[0].plot(eps, [h["eval_ppo_reward"] for h in history], label="GAT+PPO", color="#0066CC", lw=2.2)
    axes[0].plot(eps, [h["eval_ecmp_reward"] for h in history], label="ECMP Baseline", color="#D9534F", ls="--", lw=1.8)
    axes[0].set_title("Multi-Objective Reward Convergence")
    axes[0].set_xlabel("Training Episode")
    axes[0].set_ylabel("Mean Step Reward")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(eps, [h["eval_ppo_jains"] for h in history], label="GAT+PPO", color="#2CA02C", lw=2.2)
    axes[1].plot(eps, [h["eval_ecmp_jains"] for h in history], label="ECMP Baseline", color="#D9534F", ls="--", lw=1.8)
    axes[1].axhline(0.90, color="#444444", ls=":", lw=1.2, label="Target Gate (0.90)")
    axes[1].set_title("Jain's Fairness Index (Higher is Better)")
    axes[1].set_xlabel("Training Episode")
    axes[1].set_ylabel("Jain's Index")
    axes[1].set_ylim(0.55, 1.01)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    axes[2].plot(eps, [h["eval_ppo_max_util"] * 100.0 for h in history], label="GAT+PPO", color="#FF7F0E", lw=2.2)
    axes[2].plot(eps, [h["eval_ecmp_max_util"] * 100.0 for h in history], label="ECMP Baseline", color="#D9534F", ls="--", lw=1.8)
    axes[2].set_title("Peak Bottleneck Link Utilization (%)")
    axes[2].set_xlabel("Training Episode")
    axes[2].set_ylabel("Max Link Utilization (%)")
    axes[2].grid(alpha=0.25)
    axes[2].legend()

    fig.suptitle("WP06: Pure-PyTorch EdgeAwareGAT + PPO Offline Pre-Training Convergence", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_env = DCNGymEnv(
        max_steps_per_episode=args.steps_per_ep,
        domain_randomization=not args.no_domain_rand,
        seed=args.seed,
    )
    # Eval luôn đánh giá trên topo chuẩn Clos 14 switch để có mốc so sánh nhất quán
    eval_env = DCNGymEnv(
        max_steps_per_episode=args.steps_per_ep,
        domain_randomization=False,
        seed=args.seed + 500,
    )

    hp = PPOHyperParams(lr=args.lr, ppo_epochs=args.ppo_epochs)
    agent = PPOAgent(hp=hp)
    total_updates = max(1, (args.episodes + args.update_every - 1) // args.update_every)
    eta_min = max(float(args.lr) * float(args.min_lr_ratio), 5e-5)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.optimizer,
        T_max=total_updates,
        eta_min=eta_min,
    )

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_checkpoints")
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt_path = args.output or os.path.join(out_dir, "best_gat_ppo_policy.pt")
    csv_path = os.path.join(out_dir, "training_history_gat_ppo.csv")
    png_path = os.path.join(out_dir, "training_convergence_gat_ppo.png")

    best_score = -1e9
    history: List[Dict] = []
    t0 = time.perf_counter()

    print(
        f"[TRAIN-GAT-PPO] Bắt đầu huấn luyện Offline ({args.episodes} episodes, "
        f"{args.steps_per_ep} steps/ep, lr={args.lr}->{eta_min:.1e} Cosine, "
        f"domain_rand={not args.no_domain_rand})..."
    )

    rollout_buffer: List[Dict] = []
    for ep in range(1, args.episodes + 1):
        obs, _ = train_env.reset(seed=args.seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            action, lp, val = agent.select_action(obs, deterministic=False)
            next_obs, reward, term, trunc, _ = train_env.step(action)
            done = term or trunc
            rollout_buffer.append(
                {
                    "obs": obs,
                    "action": action,
                    "log_prob": lp,
                    "value": val,
                    "reward": reward,
                    "done": done,
                }
            )
            obs = next_obs
            ep_reward += reward

        # Cập nhật PPO sau mỗi batch_episodes (mặc định 4 episodes) kèm Cosine LR Decay
        if ep % args.update_every == 0 or ep == args.episodes:
            stats = agent.update(rollout_buffer)
            lr_scheduler.step()
            rollout_buffer.clear()
        else:
            stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        if ep == 1 or ep % args.eval_every == 0 or ep == args.episodes:
            ev = evaluate_policy(agent, eval_env, num_episodes=8, base_seed=2000)
            score = ev["ppo_reward"] + 2.0 * ev["ppo_jains"]
            if score > best_score:
                best_score = score
                agent.save_checkpoint(
                    best_ckpt_path,
                    extra_meta={
                        "episode": ep,
                        "eval_metrics": ev,
                        "domain_randomization": not args.no_domain_rand,
                    },
                )
            row = {
                "episode": ep,
                "train_ep_reward": round(ep_reward / args.steps_per_ep, 4),
                "eval_ppo_reward": round(ev["ppo_reward"], 4),
                "eval_ecmp_reward": round(ev["ecmp_reward"], 4),
                "eval_ppo_jains": round(ev["ppo_jains"], 4),
                "eval_ecmp_jains": round(ev["ecmp_jains"], 4),
                "eval_ppo_max_util": round(ev["ppo_max_util"], 4),
                "eval_ecmp_max_util": round(ev["ecmp_max_util"], 4),
                "eval_ppo_drop": round(ev["ppo_drop"], 4),
                "eval_ecmp_drop": round(ev["ecmp_drop"], 4),
                "policy_loss": round(stats["policy_loss"], 5),
                "value_loss": round(stats["value_loss"], 5),
                "entropy": round(stats["entropy"], 5),
                "lr": round(float(agent.optimizer.param_groups[0]["lr"]), 7),
            }
            history.append(row)
            print(
                f"  [Ep {ep:3d}/{args.episodes}] "
                f"Reward: {ev['ppo_reward']:+.3f} (ECMP {ev['ecmp_reward']:+.3f}) | "
                f"Jain: {ev['ppo_jains']:.4f} (ECMP {ev['ecmp_jains']:.4f}) | "
                f"MaxUtil: {ev['ppo_max_util']*100:.1f}% (ECMP {ev['ecmp_max_util']*100:.1f}%)",
                flush=True,
            )

    save_training_artifacts(history, csv_path, png_path)
    elapsed = time.perf_counter() - t0
    print(f"[+] Hoàn thành huấn luyện sau {elapsed:.1f}s!")
    print(f"    - Checkpoint tốt nhất : {best_ckpt_path}")
    print(f"    - Biểu đồ hội tụ      : {png_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline Pre-Training GAT+PPO Router (WP06)")
    parser.add_argument("--episodes", type=int, default=96, help="Tổng số episode huấn luyện")
    parser.add_argument("--steps-per-ep", type=int, default=24, help="Số bước mỗi episode")
    parser.add_argument("--update-every", type=int, default=4, help="Số episode gom 1 batch PPO update")
    parser.add_argument("--eval-every", type=int, default=12, help="Chu kỳ đánh giá và lưu checkpoint")
    parser.add_argument("--lr", type=float, default=6e-4, help="Learning rate khởi đầu của Adam")
    parser.add_argument("--min-lr-ratio", type=float, default=0.10, help="Tỷ lệ LR tối thiểu cuối Cosine Decay (mặc định 0.10)")
    parser.add_argument("--ppo-epochs", type=int, default=3, help="Số epoch cập nhật trên mỗi batch")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-domain-rand", action="store_true", help="Tắt Domain Randomization")
    parser.add_argument("--output", default=None, help="Đường dẫn file .pt đầu ra")
    train(parser.parse_args())
