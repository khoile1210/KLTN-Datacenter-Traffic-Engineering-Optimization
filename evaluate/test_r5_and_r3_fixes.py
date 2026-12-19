#!/usr/bin/env python3
"""
Black-box acceptance & regression tests for SPEC.md contracts:
  - R1: Classifier Profiles (13f, 14f, 15f) & xai_04_ratio_guarded_14f.json
  - R2: R5 Congestion-Avoidance & Load-Balancing Reward (offline, online surrogate, DCNGymEnv)
  - R3(a): R4RewardState.update_dual() drop scale-normalization, ECN violation-rate, state_dict compat
  - R3(b): Online R4 surrogate counterfactual queue/ECN reconstruction & du=0 identity/continuity
  - R3(c): PPOAgent.online_fine_tune_batch() decoupled Critic adaptation under S2-like reward shift
  - R3(d): benchmark_reward_ablation.py REWARD_MODES, separated MaxStepKL/MaxAnchorKL, BC_PPO CosineAnnealingLR
"""

import copy
import json
import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class TestR1ClassifierProfiles(unittest.TestCase):
    """R1: Verify xai_selected_profiles.json and xai_04_ratio_guarded_13f.json contracts (clean 12f/13f/14f)."""

    EXPECTED_12F = [
        "fin_rst_seen",
        "tot_obs_bytes",
        "delta_bytes_tail",
        "tot_obs_pkts",
        "syn_ack_rtt_ms",
        "tail_byte_rate",
        "non_mss_data_pkts",
        "tail_vs_early_ratio",
        "smeansz",
        "dur",
        "pkt_rate",
        "Dload",
    ]
    EXPECTED_13F = EXPECTED_12F + ["Ratio"]
    EXPECTED_14F = EXPECTED_12F + ["Ratio", "dmeansz"]

    def test_01_xai_selected_profiles_contains_required_sets_and_no_tail_dur_or_dup(self):
        path = os.path.join(REPO_ROOT, "ml_engine", "classifier", "parameters", "xai_selected_profiles.json")
        self.assertTrue(os.path.isfile(path), f"Missing {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        profiles = data.get("profiles") or {}
        for required in (
            "xai_minimal_1se",
            "xai_ratio_guarded",
            "xai_directional_guarded",
            "xai_clean_full",
            "12f",
            "13f",
            "14f",
        ):
            self.assertIn(required, profiles, f"Missing profile '{required}' in xai_selected_profiles.json")

        for name, cols in profiles.items():
            self.assertNotIn("tail_dur", cols, f"Profile '{name}' must not contain confounder 'tail_dur'")
            self.assertNotIn("tail_finished_early", cols, f"Profile '{name}' must not contain duplicate 'tail_finished_early'")

        self.assertEqual(profiles["12f"], self.EXPECTED_12F)
        self.assertEqual(profiles["13f"], self.EXPECTED_13F)
        self.assertEqual(profiles["14f"], self.EXPECTED_14F)
        self.assertEqual(profiles["xai_minimal_1se"], self.EXPECTED_12F)
        self.assertEqual(profiles["xai_ratio_guarded"], self.EXPECTED_13F)
        self.assertEqual(profiles["xai_directional_guarded"], self.EXPECTED_14F)

    def test_02_xai_04_ratio_guarded_13f_param_file_matches_controlled_hyperparams(self):
        param_dir = os.path.join(REPO_ROOT, "ml_engine", "classifier", "parameters")
        p13_path = os.path.join(param_dir, "xai_04_ratio_guarded_13f.json")
        p12_path = os.path.join(param_dir, "xai_01_minimal_1se.json")
        p14_path = os.path.join(param_dir, "xai_02_directional_guarded.json")

        self.assertTrue(os.path.isfile(p13_path), f"Missing {p13_path}")
        with open(p13_path, "r", encoding="utf-8") as f:
            cfg13 = json.load(f)
        with open(p12_path, "r", encoding="utf-8") as f:
            cfg12 = json.load(f)
        with open(p14_path, "r", encoding="utf-8") as f:
            cfg14 = json.load(f)

        dp13 = cfg13["data_preprocessing"]
        self.assertEqual(dp13["feature_set"], "13f")
        self.assertEqual(dp13["classification_tier"], "3class")
        self.assertEqual(dp13["balance_strategy"], "cost_sensitive")
        self.assertEqual(dp13["test_size"], 0.2)
        self.assertEqual(dp13["random_state"], 42)
        self.assertAlmostEqual(float(dp13["min_pull_recall"]), 0.985, places=6)
        self.assertAlmostEqual(float(dp13["min_sm_safe"]), 0.996, places=6)

        for section in ("shared_macro_params", "xgboost_specific_params", "lightgbm_specific_params"):
            self.assertEqual(cfg13[section], cfg12[section], f"{section} mismatch vs xai_01_minimal_1se.json")
            self.assertEqual(cfg13[section], cfg14[section], f"{section} mismatch vs xai_02_directional_guarded.json")


class TestR3aDualUpdate(unittest.TestCase):
    """R3(a): Verify R4RewardState.update_dual fixes and state_dict compatibility."""

    def test_01_legacy_two_arg_update_dual_still_increases_both_duals(self):
        from ml_engine.routing.reward_functions import R4RewardState

        st = R4RewardState()
        ld0, le0 = st.lam_drop, st.lam_ecn
        ld, le = st.update_dual(0.05, 0.80)
        self.assertGreater(ld, ld0)
        self.assertGreater(le, le0)
        self.assertEqual(st.step_updates, 1)

    def test_02_moderate_drop_violation_moves_lam_drop_meaningfully(self):
        from ml_engine.routing.reward_functions import R4RewardState

        st = R4RewardState()
        ld0 = st.lam_drop
        ld1, _ = st.update_dual(mean_drop=0.015, mean_ecn=0.10, lr_scale=1.0)
        self.assertGreater(ld1 - ld0, 0.10, "lam_drop must respond meaningfully (> +0.10) when mean_drop=0.015")

    def test_03_mixed_idle_batch_ecn_violation_rate_increases_lam_ecn(self):
        from ml_engine.routing.reward_functions import R4RewardState

        st = R4RewardState()
        le_prev = st.lam_ecn
        for _ in range(5):
            _, le_cur = st.update_dual(
                mean_drop=0.0,
                mean_ecn=0.12,
                lr_scale=1.0,
                ecn_viol_rate=0.25,
                ecn_excess=0.08,
            )
            self.assertGreater(le_cur, le_prev, "lam_ecn must increase under ecn_viol_rate=0.25 & ecn_excess=0.08")
            le_prev = le_cur
        self.assertGreater(st.lam_ecn, 0.5)

    def test_04_state_dict_roundtrip_and_backward_compatibility(self):
        from ml_engine.routing.reward_functions import R4RewardState

        st = R4RewardState(
            lam_drop=2.75,
            lam_ecn=1.25,
            target_ecn_viol_rate=0.12,
            eta_drop=0.33,
            eta_ecn=0.22,
            step_updates=7,
        )
        sd = st.state_dict()
        self.assertIn("target_ecn_viol_rate", sd)
        self.assertIn("eta_drop", sd)
        self.assertIn("eta_ecn", sd)

        restored = R4RewardState()
        restored.load_state_dict(sd)
        self.assertAlmostEqual(restored.lam_drop, 2.75, places=6)
        self.assertAlmostEqual(restored.lam_ecn, 1.25, places=6)
        self.assertAlmostEqual(restored.target_ecn_viol_rate, 0.12, places=6)
        self.assertAlmostEqual(restored.eta_drop, 0.33, places=6)
        self.assertAlmostEqual(restored.eta_ecn, 0.22, places=6)
        self.assertEqual(restored.step_updates, 7)

        # Legacy checkpoint dict lacking new fields
        legacy_sd = {
            "lam_drop": 3.1,
            "lam_ecn": 0.9,
            "eps_drop": 0.005,
            "eps_ecn": 0.35,
            "lam_drop_max": 12.0,
            "lam_ecn_max": 4.0,
            "eta_dual": 0.05,
            "step_updates": 4,
        }
        compat = R4RewardState()
        compat.load_state_dict(legacy_sd)
        self.assertAlmostEqual(compat.lam_drop, 3.1, places=6)
        self.assertAlmostEqual(compat.lam_ecn, 0.9, places=6)
        self.assertEqual(compat.step_updates, 4)
        self.assertAlmostEqual(compat.target_ecn_viol_rate, 0.08, places=6)
        self.assertAlmostEqual(compat.eta_drop, 0.25, places=6)
        self.assertAlmostEqual(compat.eta_ecn, 0.15, places=6)


class TestR3bOnlineSurrogateCounterfactual(unittest.TestCase):
    """R3(b): Verify online R4 surrogate queue/ECN reconstruction, identity, sign, and continuity."""

    def test_01_uniform_action_exact_identity_even_with_lagged_telemetry(self):
        from ml_engine.routing.reward_functions import R4RewardState, compute_online_r4_surrogate_reward

        st = R4RewardState()
        # Lagged telemetry cases:
        # 1) post_q < q_fl(post_u) (at u=0.90, q_fl ~ 0.44, lagged q=0.10) and post_ecn < e_fl(post_q)
        # 2) microburst residual: post_q > q_fl(post_u) (at u=0.40, q_fl=0, q=0.55)
        cases = [
            ([0.90, 0.30], [0.10, 0.02], [0.01, 0.0]),
            ([0.40, 0.85], [0.55, 0.45], [0.25, 0.05]),
        ]
        for pu, pq, pe in cases:
            _, brk = compute_online_r4_surrogate_reward(
                post_path_utils=pu,
                post_path_queues=pq,
                post_path_ecns=pe,
                action_weights=[0.5, 0.5],
                drop_rate=0.0,
                est_demand_mbps=6.0,
                cand_cap_mbps=[15.0, 15.0],
                path_dead_mask=[False, False],
                r4_state=st,
                gamma=0.70,
            )
            self.assertAlmostEqual(brk["convex_cost_uni"], brk["convex_cost"], places=5)
            self.assertAlmostEqual(brk["regret_r"], 0.0, places=5)

    def test_02_counterfactual_queue_ecn_reconstruction_and_reward_signs(self):
        from ml_engine.routing.reward_functions import (
            R4RewardState,
            _reconstruct_uniform_counterfactual,
            compute_online_r4_surrogate_reward,
        )

        st = R4RewardState()
        post_u = [0.90, 0.20]
        post_q = [0.55, 0.00]
        post_e = [0.25, 0.00]

        # Shift traffic OFF congested path 0 onto idle path 1: w_act=[0.10, 0.90]
        # Under uniform [0.50, 0.50], path 0 would have received MORE traffic -> uni_q[0] > post_q[0] and uni_ecn[0] > post_e[0]
        _, _, uni_u_off, uni_q_off, uni_e_off, _ = _reconstruct_uniform_counterfactual(
            post_path_utils=post_u,
            post_path_queues=post_q,
            post_path_ecns=post_e,
            action_weights=[0.10, 0.90],
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
        )
        self.assertGreater(uni_u_off[0], post_u[0])
        self.assertGreater(uni_q_off[0], post_q[0])
        self.assertGreater(uni_e_off[0], post_e[0])

        r_off, brk_off = compute_online_r4_surrogate_reward(
            post_path_utils=post_u,
            post_path_queues=post_q,
            post_path_ecns=post_e,
            action_weights=[0.10, 0.90],
            drop_rate=0.0,
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
            r4_state=st,
            gamma=0.70,
        )
        self.assertGreater(r_off, 0.0)
        self.assertGreater(brk_off["regret_r"], 0.0)

        # Shift traffic ONTO congested path 0: w_act=[0.90, 0.10]
        # Under uniform [0.50, 0.50], path 0 would have received LESS traffic -> uni_q[0] < post_q[0]
        _, _, uni_u_on, uni_q_on, uni_e_on, _ = _reconstruct_uniform_counterfactual(
            post_path_utils=post_u,
            post_path_queues=post_q,
            post_path_ecns=post_e,
            action_weights=[0.90, 0.10],
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
        )
        self.assertLess(uni_u_on[0], post_u[0])
        self.assertLess(uni_q_on[0], post_q[0])
        self.assertLess(uni_e_on[0], post_e[0])

        r_on, brk_on = compute_online_r4_surrogate_reward(
            post_path_utils=post_u,
            post_path_queues=post_q,
            post_path_ecns=post_e,
            action_weights=[0.90, 0.10],
            drop_rate=0.0,
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
            r4_state=st,
            gamma=0.70,
        )
        self.assertLess(r_on, 0.0)
        self.assertLess(brk_on["regret_r"], 0.0)

    def test_03_continuity_near_du_zero(self):
        from ml_engine.routing.reward_functions import _reconstruct_uniform_counterfactual

        # Both above-knee (u >= 0.72, q >= 0.40) and below-knee microburst (u < 0.72, q < 0.40)
        configs = [
            ([0.85, 0.25], [0.55, 0.05], [0.25, 0.02]),
            ([0.50, 0.30], [0.30, 0.05], [0.20, 0.01]),
        ]
        # With demand=7.5, cap=15.0 -> demand/cap = 0.5; dw = +/- 2e-6 => du = +/- 1e-6
        dw = 2e-6
        for pu, pq, pe in configs:
            _, _, _, q_pos, e_pos, _ = _reconstruct_uniform_counterfactual(
                pu, pq, pe, [0.5 - dw, 0.5 + dw], 7.5, [15.0, 15.0], [False, False]
            )
            _, _, _, q_neg, e_neg, _ = _reconstruct_uniform_counterfactual(
                pu, pq, pe, [0.5 + dw, 0.5 - dw], 7.5, [15.0, 15.0], [False, False]
            )
            for i in range(2):
                self.assertAlmostEqual(q_pos[i], q_neg[i], places=4)
                self.assertAlmostEqual(e_pos[i], e_neg[i], places=4)
                self.assertAlmostEqual(q_pos[i], pq[i], places=4)
                self.assertAlmostEqual(e_pos[i], pe[i], places=4)


class TestR3cOnlineCriticAdaptation(unittest.TestCase):
    """R3(c): Verify online_fine_tune_batch recovers Critic R2 under S2 reward shift without actor instability."""

    def test_01_critic_r2_recovers_under_shifted_rewards_while_actor_stays_bounded(self):
        from ml_engine.routing.dcn_env import DCNGymEnv
        from ml_engine.routing.ppo_agent import PPOAgent, PPOHyperParams, zero_sum_log_prob

        torch.manual_seed(123)
        np.random.seed(123)

        hp = PPOHyperParams(
            hidden_dim=32,
            critic_hidden_dim=24,
            num_heads=2,
            critic_num_heads=2,
            gamma=0.70,
            init_sigma=0.22,
            reward_mode="r5",
        )
        agent_fixed = PPOAgent(hp=hp)
        agent_fixed.ret_rms.count = 50000.0
        agent_fixed.project_log_sigma(0.90 * 0.08)

        agent_frozen_baseline = copy.deepcopy(agent_fixed)
        agent_frozen_baseline.critic_optimizer = torch.optim.Adam(
            agent_frozen_baseline.net.critic_parameters(), lr=agent_frozen_baseline.hp.critic_lr, eps=1e-5
        )
        agent_frozen_baseline.actor_optimizer = torch.optim.Adam(
            agent_frozen_baseline.net.actor_parameters(), lr=agent_frozen_baseline.hp.lr, eps=1e-5
        )

        anchor = copy.deepcopy(agent_fixed.net)
        for p in anchor.parameters():
            p.requires_grad_(False)

        env = DCNGymEnv(max_steps_per_episode=16, domain_randomization=False, seed=42, reward_mode="r0")

        def _make_shifted_batch(batch_idx: int):
            tr_batch = []
            for s_i in range(16):
                env.reset(seed=500 + batch_idx * 32 + s_i)
                # Vary congestion level across transitions so target has clear state-dependent variance
                bg_scale = 0.05 + 0.55 * (s_i / 15.0)
                env.edge_dead_mask[:] = False
                env.edge_cap_mbps[:] = env.base_edge_cap_mbps
                env.edge_bg_mbps[:] = bg_scale * env.edge_cap_mbps
                env.edge_ele_mbps[:] = 0.0
                u_cur = env._compute_raw_utils()
                env.edge_queue_norm, env.edge_ecn_norm = env._simulate_queue_and_ecn(u_cur, stochastic=False)
                obs = env.get_observation()

                with torch.inference_mode():
                    _, mu, sig, val, alive = agent_fixed.net.forward_policy(obs, compute_value=True)
                    n_a = int(alive.sum().item())
                    eps = torch.randn_like(mu) * alive.to(mu.dtype)
                    eps_c = (eps - eps.sum() / float(max(n_a, 1))) * alive.to(mu.dtype)
                    u_t = (mu + sig * eps_c).detach()
                    w_np = torch.softmax(u_t, dim=-1).numpy().astype(np.float32)
                    lp_f = float(zero_sum_log_prob(u_t, mu, sig, alive_mask=alive).item())

                mean_u = float(np.mean(obs["edge_attr"][:, 0]))
                max_u = float(np.max(obs["edge_attr"][:, 0]))
                # Shifted reward distribution: large constant offset + linear state dependence
                shifted_r = -2.2 + 2.4 * mean_u + 1.2 * max_u
                tr_batch.append(
                    {
                        "obs": obs,
                        "action": w_np,
                        "raw_u": u_t.numpy().astype(np.float32),
                        "log_prob": lp_f,
                        "value": float(val.item()),
                        "reward": float(shifted_r),
                        "done": True,
                        "terminated": True,
                    }
                )
            return tr_batch

        r2_fixed_hist, r2_frozen_hist, kl_hist, sig_hist = [], [], [], []
        for b_idx in range(3):
            batch = _make_shifted_batch(b_idx)
            st_fixed = agent_fixed.online_fine_tune_batch(
                batch,
                lr=2e-5,
                ppo_epochs=2,
                clip_eps=0.10,
                anchor_net=anchor,
                kl_anchor_coef=0.15,
                sigma_cap=0.08,
                mean_only_kl_anchor=True,
            )
            st_frozen = agent_frozen_baseline.online_fine_tune_batch(
                batch,
                lr=2e-5,
                ppo_epochs=2,
                clip_eps=0.10,
                anchor_net=anchor,
                kl_anchor_coef=0.15,
                sigma_cap=0.08,
                mean_only_kl_anchor=True,
                critic_lr=4e-5,
                critic_extra_epochs=0,
            )
            r2_fixed_hist.append(float(st_fixed["critic_r2"]))
            r2_frozen_hist.append(float(st_frozen["critic_r2"]))
            kl_hist.append(float(st_fixed["approx_kl"]))
            sig_hist.append(float(st_fixed["sigma"]))

        self.assertGreater(r2_fixed_hist[-1], 0.0, f"Expected positive critic_r2 after 3 batches, got {r2_fixed_hist}")
        self.assertGreater(
            r2_fixed_hist[-1],
            r2_frozen_hist[-1] + 0.5,
            f"Expected decoupled critic adaptation ({r2_fixed_hist[-1]:.3f}) >> frozen 4e-5 baseline ({r2_frozen_hist[-1]:.3f})",
        )
        self.assertLessEqual(max(kl_hist), 0.15, f"Actor approx_kl exceeded bound: {kl_hist}")
        self.assertLessEqual(max(sig_hist), 0.0805, f"Sigma exceeded cap 0.0805: {sig_hist}")


class TestR2R5RewardFunction(unittest.TestCase):
    """R2: Verify R5 reward equations, monotonicity, heterogeneous balancing, and DCNGymEnv integration."""

    def test_01_idle_symmetric_uniform_gives_exact_zero(self):
        from ml_engine.routing.reward_functions import (
            compute_online_r5_surrogate_reward,
            compute_r5_congestion_balance_reward,
        )

        pu = [0.30, 0.30]
        pq = [0.05, 0.05]
        pe = [0.02, 0.02]
        w_uni = [0.5, 0.5]
        fab = ([0.30, 0.30], [0.05, 0.05], [0.02, 0.02])

        r_off, brk_off = compute_r5_congestion_balance_reward(
            path_utils=pu,
            path_queues=pq,
            path_ecns=pe,
            action_weights=w_uni,
            drop_rate=0.0,
            uni_path_utils=pu,
            uni_path_queues=pq,
            uni_path_ecns=pe,
            path_dead_mask=[False, False],
            fabric_act=fab,
            fabric_uni=fab,
            gamma=0.70,
            apply_discount_scale=True,
        )
        self.assertEqual(r_off, 0.0)
        self.assertEqual(brk_off["regret_r"], 0.0)
        self.assertEqual(brk_off["delta_b5"], 0.0)
        self.assertEqual(brk_off["delta_phi_fabric"], 0.0)
        self.assertEqual(brk_off["r5_raw"], 0.0)
        self.assertEqual(brk_off["r5_scaled"], 0.0)

        r_on, brk_on = compute_online_r5_surrogate_reward(
            post_path_utils=pu,
            post_path_queues=pq,
            post_path_ecns=pe,
            action_weights=w_uni,
            drop_rate=0.0,
            est_demand_mbps=5.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
            gamma=0.70,
            apply_discount_scale=False,
        )
        self.assertEqual(r_on, 0.0)
        self.assertEqual(brk_on["regret_r"], 0.0)
        self.assertEqual(brk_on["delta_b5"], 0.0)
        self.assertEqual(brk_on["delta_phi_fabric"], 0.0)
        self.assertEqual(brk_on["r5_raw"], 0.0)
        self.assertEqual(brk_on["r5_scaled"], 0.0)

    def test_02_skewing_on_identical_light_paths_penalized_vs_uniform(self):
        from ml_engine.routing.reward_functions import compute_r5_congestion_balance_reward

        base_u = 0.20
        demand_u = 0.30  # total 0.30 added util split across 2 identical paths

        # Uniform 50/50
        u_uni = [base_u + 0.5 * demand_u, base_u + 0.5 * demand_u]
        q_uni = [0.0, 0.0]
        e_uni = [0.0, 0.0]

        # Skewed 95/5
        u_skew = [base_u + 0.95 * demand_u, base_u + 0.05 * demand_u]
        q_skew = [0.0, 0.0]
        e_skew = [0.0, 0.0]

        r_uni, _ = compute_r5_congestion_balance_reward(
            u_uni, q_uni, e_uni, [0.5, 0.5], 0.0, u_uni, q_uni, e_uni, [False, False]
        )
        r_skew, brk_skew = compute_r5_congestion_balance_reward(
            u_skew, q_skew, e_skew, [0.95, 0.05], 0.0, u_uni, q_uni, e_uni, [False, False]
        )
        self.assertEqual(r_uni, 0.0)
        self.assertLess(r_skew, r_uni)
        self.assertLess(brk_skew["delta_b5"], 0.0)

    def test_03_congestion_asymmetry_and_asinh_non_saturation_between_80_20_and_99_1(self):
        from ml_engine.routing.reward_functions import compute_r5_congestion_balance_reward

        # Pre-action: path 0 heavily loaded (u=0.88), path 1 light (u=0.25); incoming demand adds 0.30 total util
        pre_u = [0.88, 0.25]
        add_u = 0.30

        def _sim(w):
            u = [pre_u[0] + w[0] * add_u, pre_u[1] + w[1] * add_u]
            q = [max(0.0, min(1.0, ((max(ui - 0.72, 0.0)) / 0.28) ** 1.8)) for ui in u]
            e = [max(0.0, min(1.0, (qi - 0.40) / 0.60)) for qi in q]
            return u, q, e

        u_uni, q_uni, e_uni = _sim([0.50, 0.50])
        u_80, q_80, e_80 = _sim([0.20, 0.80])
        u_99, q_99, e_99 = _sim([0.01, 0.99])

        r_50, _ = compute_r5_congestion_balance_reward(
            u_uni, q_uni, e_uni, [0.50, 0.50], 0.0, u_uni, q_uni, e_uni, [False, False]
        )
        r_80, brk_80 = compute_r5_congestion_balance_reward(
            u_80, q_80, e_80, [0.20, 0.80], 0.0, u_uni, q_uni, e_uni, [False, False]
        )
        r_99, brk_99 = compute_r5_congestion_balance_reward(
            u_99, q_99, e_99, [0.01, 0.99], 0.0, u_uni, q_uni, e_uni, [False, False]
        )

        self.assertGreater(r_80, r_50, "Steering off congested path 0 must beat 50/50")
        self.assertGreater(r_99, r_80, "99/1 steering must strictly beat 80/20 under severe asymmetry")
        self.assertGreater(brk_99["regret_r"], brk_80["regret_r"], "asinh regret_r must stay strictly monotonic between 80/20 and 99/1")

    def test_04_heterogeneous_capacity_proportional_split_beats_50_50(self):
        from ml_engine.routing.reward_functions import compute_r5_congestion_balance_reward

        # G3-like heterogeneous capacities: path 0 at 50% (7.5 Mbps), path 1 at 100% (15.0 Mbps)
        # Same pre-load util 0.30 on both; incoming flow demand = 7.5 Mbps
        cap = [7.5, 15.0]
        pre_u = [0.30, 0.30]
        demand = 7.5

        def _eval_split(w):
            u = [pre_u[i] + (w[i] * demand) / cap[i] for i in range(2)]
            q = [max(0.0, min(1.0, ((max(ui - 0.72, 0.0)) / 0.28) ** 1.8)) for ui in u]
            e = [max(0.0, min(1.0, (qi - 0.40) / 0.60)) for qi in q]
            return u, q, e

        u_uni, q_uni, e_uni = _eval_split([0.5, 0.5])  # path 0 hits 0.80 (> 0.72), path 1 at 0.55
        w_wf = [1.0 / 3.0, 2.0 / 3.0]  # water-filling capacity-proportional: both equal at 0.6333
        u_wf, q_wf, e_wf = _eval_split(w_wf)

        r_50, _ = compute_r5_congestion_balance_reward(
            u_uni, q_uni, e_uni, [0.5, 0.5], 0.0, u_uni, q_uni, e_uni, [False, False]
        )
        r_wf, brk_wf = compute_r5_congestion_balance_reward(
            u_wf, q_wf, e_wf, w_wf, 0.0, u_uni, q_uni, e_uni, [False, False]
        )
        self.assertGreater(r_wf, r_50)
        self.assertGreater(brk_wf["delta_b5"], 0.0)

    def test_05_dcn_gym_env_r5_steps_cleanly_without_private_key_leaks(self):
        from ml_engine.routing.dcn_env import DCNGymEnv

        env = DCNGymEnv(max_steps_per_episode=6, domain_randomization=False, seed=42, reward_mode="r5", gamma=0.70)
        obs, _ = env.reset(seed=42)
        for _ in range(4):
            k = len(obs["candidate_paths"])
            w = np.full(k, 1.0 / k, dtype=np.float32)
            obs, rew, term, trunc, info = env.step(w)
            self.assertEqual(info["reward_mode"], "r5")
            self.assertIn("r5_reward", info)
            self.assertIn("regret_r", info)
            self.assertAlmostEqual(float(rew), float(info["r5_reward"]), places=6)
            for key in info.keys():
                self.assertFalse(
                    key.startswith("_fabric_") or key.startswith("_uni_fabric_"),
                    f"Private fabric key '{key}' leaked into DCNGymEnv.step() info!",
                )
            if term or trunc:
                break


class TestR3dBenchmarkContract(unittest.TestCase):
    """R3(d): Verify benchmark_reward_ablation.py R5 inclusion, separated KL metrics, and BC_PPO CosineAnnealingLR."""

    def test_01_reward_modes_includes_r5(self):
        import ml_engine.routing.benchmark_reward_ablation as bench

        self.assertIn("r5", bench.REWARD_MODES)
        for m in ("r0", "r2", "r4", "r5"):
            self.assertIn(m, bench.REWARD_MODES)
            self.assertIn(m, bench.MODE_LABELS)

    def test_02_s2_drift_emits_both_max_approx_kl_and_max_kl_anchor(self):
        import ml_engine.routing.benchmark_reward_ablation as bench

        agent = bench._make_ablation_agent(seed=42, reward_mode="r5", pure_signal=True)
        sd = {k: v.cpu().clone() for k, v in agent.net.state_dict().items()}
        rms = agent.ret_rms.state_dict()
        rs = agent.reward_state.state_dict()

        for tag, pre_m, on_m in (("E2E_R5", "r5", "r5"), ("E2E_R0", "r0", "r0")):
            row = bench._worker_s2_drift_transfer((tag, pre_m, on_m, sd, rms, rs, 42, 1))
            self.assertIn("max_approx_kl", row, f"{tag} missing max_approx_kl")
            self.assertIn("max_kl_anchor", row, f"{tag} missing max_kl_anchor")
            self.assertIn("mean_approx_kl", row, f"{tag} missing mean_approx_kl")
            self.assertIn("mean_kl_anchor", row, f"{tag} missing mean_kl_anchor")
            self.assertIsInstance(row["max_approx_kl"], float)
            self.assertIsInstance(row["max_kl_anchor"], float)

    def test_03_bcppo_attaches_and_steps_cosine_annealing_lr(self):
        import ml_engine.routing.benchmark_reward_ablation as bench

        agent = bench._make_ablation_agent(seed=42, reward_mode="r5", pure_signal=True)
        init_sd = {k: v.cpu().clone() for k, v in agent.net.state_dict().items()}

        created_schedulers = []
        orig_cls = torch.optim.lr_scheduler.CosineAnnealingLR

        def _spy_cosine(*args, **kwargs):
            sched = orig_cls(*args, **kwargs)
            created_schedulers.append(sched)
            return sched

        with mock.patch("torch.optim.lr_scheduler.CosineAnnealingLR", side_effect=_spy_cosine):
            res = bench._worker_train_regime(("BC_PPO", "r5", 42, init_sd, 8, 0.75, 4.0, False, False))

        self.assertGreaterEqual(
            len(created_schedulers),
            2,
            "BC_PPO must attach CosineAnnealingLR to both actor_optimizer and critic_optimizer",
        )
        # 8 episodes with update_every=4 -> 2 PPO updates -> last_epoch == 2
        self.assertGreaterEqual(created_schedulers[0].last_epoch, 2)
        self.assertIn("metrics", res)


if __name__ == "__main__":
    unittest.main(verbosity=2)
