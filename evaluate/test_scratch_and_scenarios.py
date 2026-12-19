#!/usr/bin/env python3
"""
Bộ kiểm thử offline cho:
1. Kiến trúc Config B1 Base + Overlay (controller/scenario_loader.py & controller/scenarios/*.json)
   bao gồm kiểm tra giải mã ref:topology_config.json và expr: không bị vỡ đường dẫn (Opus #7).
2. Tái lập 100% chuỗi lưu lượng với --seed bất kể thứ tự docker ps (Opus #8 & Carbon #3).
3. Chế độ --online-from-scratch trên ai_inference_server.py & ppo_agent.py (bịt 6 bẫy Opus #1-#6)
   và cơ chế chụp checkpoint tiến hóa ckpt_00_init / ckpt_upd_XXXX / ckpt_final mà không đè best_gat_ppo_policy.pt.
4. Trực quan hóa visualize_learning_health.py an toàn khi thiếu 1 hoặc nhiều file CSV (Pha 1 & Pha 2).
"""

import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import numpy as np
import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from controller.dcn_flow_engine import run_client_tcp_paced
from controller.scenario_loader import load_merged_traffic_config, list_available_scenarios
from controller.unified_sampler import UnifiedCdfSampler
from controller.visualize_learning_health import (
    plot_live_learning_health_evolution,
    plot_unseen_progression_comparison,
)
from ml_engine.ai_inference_server import DistributedAiInferenceServer
from ml_engine.routing.dcn_env import DCNGymEnv


class TestScratchAndScenarios(unittest.TestCase):
    def test_01_b1_deep_merge_and_ref_expr_resolution(self):
        avail = list_available_scenarios()
        self.assertIn("congestion_peak", avail)
        self.assertIn("congestion_hotspot", avail)

        # Base normal_base
        s_base = UnifiedCdfSampler()
        self.assertEqual(s_base.scenario_name, "normal_base")
        self.assertAlmostEqual(s_base.c_host, 15.0, places=3)
        self.assertAlmostEqual(s_base.d_arrival, 8.0, places=3)
        self.assertAlmostEqual(s_base.alpha_elephant, 0.072, places=4)
        self.assertEqual(s_base.max_active_flows, 48)

        # Overlay congestion_peak (Bịt bẫy Opus #7: ref:topology_config.json phải vẫn trả về 15.0 Mbps!)
        s_peak = UnifiedCdfSampler(scenario="congestion_peak")
        self.assertEqual(s_peak.scenario_name, "congestion_peak")
        self.assertAlmostEqual(s_peak.c_host, 15.0, places=3)
        self.assertAlmostEqual(s_peak.d_arrival, 4.8, places=3)
        self.assertAlmostEqual(s_peak.alpha_elephant, 0.114, places=4)
        self.assertEqual(s_peak.max_active_flows, 96)
        self.assertEqual(s_peak.burst_cluster_flows, 4)
        # Bảo toàn các khóa lõi từ Base không bị ghi đè
        self.assertEqual(s_peak.merged_cfg["ecn_settings"]["marking_threshold_k_bytes"], 30000)
        self.assertEqual(s_peak.merged_cfg["gated_steering"]["stage2_byte_gate_threshold_bytes"], 32768)

        # Overlay kế thừa congestion_hotspot (extends congestion_peak)
        s_hot = UnifiedCdfSampler(scenario="congestion_hotspot")
        self.assertEqual(s_hot.scenario_name, "congestion_hotspot")
        self.assertAlmostEqual(s_hot.c_host, 15.0, places=3)
        self.assertAlmostEqual(s_hot.d_arrival, 4.8, places=3)
        self.assertTrue(s_hot.hotspot_background.get("enabled", False))
        self.assertEqual(len(s_hot.hotspot_background.get("phases", [])), 2)

    def test_02_deterministic_seed_reproducibility_unsorted_hosts(self):
        hosts_a = {f"h{r}_{h}": {"ip": f"10.0.0.{(r-1)*4+h}"} for r in range(1, 9) for h in range(1, 5)}
        hosts_a["inet"] = {"ip": "10.0.0.254"}
        # Đảo ngược hoàn toàn thứ tự key giống thứ tự ngẫu nhiên của docker ps
        hosts_b = {k: hosts_a[k] for k in reversed(list(hosts_a.keys()))}

        sa = UnifiedCdfSampler(scenario="congestion_hotspot", seed=2026)
        sb = UnifiedCdfSampler(scenario="congestion_hotspot", seed=2026)
        ih_a = sorted(h for h in hosts_a if h != "inet")
        ih_b = sorted(h for h in hosts_b if h != "inet")

        seq_a, seq_b = [], []
        for _ in range(100):
            src_a = sa.rng.choice(ih_a)
            dst_a, z_a = sa.sample_destination(src_a, hosts_a)
            _, dt_a = sa.sample_inter_arrival()
            _, sz_a = sa.sample_flow_size()
            pr_a = sa.sample_protocol()
            md_a = sa.sample_flow_pattern(pr_a)
            seq_a.append((src_a, dst_a, z_a, round(dt_a, 8), sz_a, pr_a, md_a))

            src_b = sb.rng.choice(ih_b)
            dst_b, z_b = sb.sample_destination(src_b, hosts_b)
            _, dt_b = sb.sample_inter_arrival()
            _, sz_b = sb.sample_flow_size()
            pr_b = sb.sample_protocol()
            md_b = sb.sample_flow_pattern(pr_b)
            seq_b.append((src_b, dst_b, z_b, round(dt_b, 8), sz_b, pr_b, md_b))

        self.assertEqual(seq_a, seq_b)

    def test_03_online_from_scratch_bypasses_all_6_traps_and_saves_checkpoints(self):
        best_prod = os.path.join(
            ROOT_DIR, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt"
        )
        prod_mtime_before = os.path.getmtime(best_prod) if os.path.exists(best_prod) else None

        with tempfile.TemporaryDirectory() as tmpdir:
            hist_csv = os.path.join(tmpdir, "online_finetune_history.csv")
            srv = DistributedAiInferenceServer(
                bind_addr="tcp://127.0.0.1:15555",
                use_gat_ppo=True,
                online_from_scratch=True,
                online_batch_size=8,
                online_min_pressure_gate=0.05,
                online_require_commit=False,
                online_history_path=hist_csv,
                save_progress_dir=tmpdir,
                save_progress_every=2,
                scratch_seed=42,
            )
            try:
                self.assertIsNotNone(srv.gat_ppo)
                self.assertTrue(srv.online_from_scratch)
                self.assertTrue(srv.online_finetune)
                self.assertAlmostEqual(srv.online_sigma_cap, 0.32, places=4)
                self.assertIsNone(srv._pretrained_anchor_net)
                self.assertAlmostEqual(srv._online_kl_anchor_coef, 0.0, places=6)
                self.assertEqual(srv.gat_ppo.hp.reward_mode, "r5")
                # ckpt_00_init.pt phải được lưu ngay ở update 0
                self.assertTrue(os.path.isfile(os.path.join(tmpdir, "ckpt_00_init.pt")))

                # Kiểm tra critic_gat weight trước khi update
                cg_before = [p.detach().clone() for p in srv._trainer_agent.net.critic_gat.parameters()]

                # Tạo 2 mini-batch synthetic từ DCNGymEnv và gọi trực tiếp _run_online_batch_update
                env = DCNGymEnv(max_steps_per_episode=16, domain_randomization=False, seed=42, reward_mode="r5")
                for b_idx in range(2):
                    obs, _ = env.reset(seed=100 + b_idx)
                    batch_items = []
                    for _ in range(8):
                        act, lp, val = srv._trainer_agent.select_action(obs, deterministic=False)
                        raw_u = srv._trainer_agent.last_raw_u.copy()
                        nobs, rew, term, trunc, info = env.step(act)
                        batch_items.append(
                            {
                                "transition": {
                                    "obs": obs,
                                    "action": act,
                                    "raw_u": raw_u,
                                    "log_prob": lp,
                                    "value": val,
                                    "reward": float(rew) * 3.0,  # thang 1-step unscaled
                                    "done": True,
                                    "terminated": True,
                                },
                                "reward": float(rew) * 3.0,
                                "jains": 0.90,
                                "jains_local": 0.95,
                                "max_util": 0.55,
                                "drop_rate": 0.002,
                                "max_queue_norm": 0.35,
                                "max_ecn_norm": 0.10,
                                "cand_pressure": 0.45,
                            }
                        )
                        obs = nobs
                    srv._run_online_batch_update(batch_items)

                # Bịt bẫy #4: kl_anchor_coef TUYỆT ĐỐI không được hồi sinh lên 0.05!
                self.assertAlmostEqual(srv._online_kl_anchor_coef, 0.0, places=6)
                # Bịt bẫy #3: critic_gat phải thực sự được cập nhật (không bị đóng băng!)
                cg_diff = sum(
                    float((p1 - p0).abs().sum().item())
                    for p0, p1 in zip(cg_before, srv._trainer_agent.net.critic_gat.parameters())
                )
                self.assertGreater(cg_diff, 1e-6)
                # Bịt bẫy #1/#5: sigma phải nằm trong [0.08, 0.35]
                cur_sig = float(torch.exp(srv._trainer_agent.net.log_sigma).item())
                self.assertGreaterEqual(cur_sig, 0.079)
                self.assertLessEqual(cur_sig, 0.351)
                # Checkpoint tiến độ tại update 2 phải tồn tại
                self.assertTrue(os.path.isfile(os.path.join(tmpdir, "ckpt_upd_0002.pt")))
                # Log CSV phải được ghi đủ 2 bước
                df_h = pd.read_csv(hist_csv)
                self.assertEqual(len(df_h), 2)
            finally:
                srv.stop_online_trainer(flush_partial=False)

            # Checkpoint cuối phiên phải được lưu tự động khi dừng
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "ckpt_final.pt")))

        # Đảm bảo best_gat_ppo_policy.pt gốc không hề bị đụng chạm
        if prod_mtime_before is not None:
            self.assertEqual(os.path.getmtime(best_prod), prod_mtime_before)

    def test_04_visualize_learning_health_graceful_missing_csvs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # (a) Thư mục rỗng -> trả về None, không crash
            empty_d = os.path.join(tmpdir, "empty")
            os.makedirs(empty_d, exist_ok=True)
            self.assertIsNone(plot_live_learning_health_evolution([empty_d], empty_d))

            # (b) Thư mục chỉ có duy nhất completed_flows_dataset.csv (thiếu toàn bộ CSV khác)
            part_d = os.path.join(tmpdir, "partial")
            os.makedirs(part_d, exist_ok=True)
            t0 = 1700000000.0
            df_fl = pd.DataFrame(
                {
                    "timestamp": [t0 + i * 10.0 for i in range(60)],
                    "sbytes": [20000 if i % 3 else 150000 for i in range(60)],
                    "dbytes": [1000] * 60,
                    "dur": [0.08 if i % 3 else 0.25 for i in range(60)],
                }
            )
            df_fl.to_csv(os.path.join(part_d, "completed_flows_dataset.csv"), index=False)
            p14 = plot_live_learning_health_evolution([part_d], part_d, window_min=2.0)
            self.assertIsNotNone(p14)
            self.assertTrue(os.path.isfile(p14))

            # (c) So sánh Progression giữa 1 mốc thiếu gat_ppo_decisions (ECMP) và 1 mốc đủ CSV
            full_d = os.path.join(tmpdir, "full")
            os.makedirs(full_d, exist_ok=True)
            df_fl.to_csv(os.path.join(full_d, "completed_flows_dataset.csv"), index=False)
            pd.DataFrame(
                {
                    "timestamp": [t0 + i * 10.0 for i in range(60)],
                    "is_elephant": [1] * 60,
                    "cand_util_spread": [0.20] * 60,
                    "picked_best_path": [1] * 54 + [0] * 6,
                    "weighted_chosen_pressure": [0.25] * 60,
                    "uniform_pressure": [0.35] * 60,
                }
            ).to_csv(os.path.join(full_d, "gat_ppo_decisions.csv"), index=False)
            out_cmp = os.path.join(tmpdir, "cmp_out")
            p15 = plot_unseen_progression_comparison(
                [("ECMP", part_d), ("BC+PPO", full_d)],
                out_dir=out_cmp,
                warmup_sec=30.0,
            )
            self.assertIsNotNone(p15)
            self.assertTrue(os.path.isfile(p15))
            self.assertTrue(os.path.isfile(os.path.join(out_cmp, "LEARNING_HEALTH_SUMMARY.md")))

    def test_05_tcp_paced_bg_stream_loopback(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(4)
        received = {"bytes": 0, "first4": b"", "got_fin": False}

        def _sink():
            conn, _ = srv.accept()
            try:
                first = conn.recv(16384)
                received["first4"] = first[:4]
                received["bytes"] += len(first)
                while True:
                    chunk = conn.recv(16384)
                    if not chunk:
                        received["got_fin"] = True
                        break
                    received["bytes"] += len(chunk)
                try:
                    conn.sendall(b"K")
                except Exception:
                    pass
            finally:
                conn.close()
                srv.close()

        th = threading.Thread(target=_sink, daemon=True)
        th.start()

        t0 = time.monotonic()
        run_client_tcp_paced("127.0.0.1", port, rate_mbps=6.0, duration_sec=0.55)
        elapsed = time.monotonic() - t0
        th.join(timeout=3.0)

        self.assertTrue(received["got_fin"], "TCP paced stream must close cleanly with FIN")
        self.assertEqual(received["first4"], b"BBBB")
        self.assertGreaterEqual(elapsed, 0.45)
        self.assertLessEqual(elapsed, 2.0)
        # 6 Mbps * 0.55s ≈ 412 KB (cho phép biên rộng trên Windows CI)
        self.assertGreaterEqual(received["bytes"], 150000)
        self.assertLessEqual(received["bytes"], 750000)

    def test_06_multi_locality_hotspot_config_contract(self):
        s_hot = UnifiedCdfSampler(scenario="congestion_hotspot")
        hb = s_hot.hotspot_background
        self.assertTrue(hb.get("enabled"))
        self.assertEqual(hb.get("mode"), "tcp_paced_streams")
        self.assertNotIn("interval_sec", hb)
        self.assertAlmostEqual(float(hb.get("stream_duration_sec", 0.0)), 18.0, places=2)

        phases = hb.get("phases", [])
        self.assertEqual(len(phases), 2)
        all_localities = set()
        for ph in phases:
            flows = ph.get("flows", [])
            self.assertEqual(len(flows), 4)
            src_racks = set()
            for fl in flows:
                # 100% chạy chung trên cổng chuẩn 5201..5204 (KHÔNG dùng cổng exempt)
                self.assertIn(int(fl["dst_port"]), (5201, 5202, 5203, 5204))
                self.assertEqual(str(fl["proto"]).lower(), "tcp")
                all_localities.add(fl.get("locality"))
                src_rack = fl["src"].split("_")[0]
                src_racks.add(src_rack)
            # 4 luồng nguồn phải nằm trên 4 Access switch tách biệt hoàn toàn
            self.assertEqual(len(src_racks), 4, f"Expected 4 distinct src racks, got {src_racks}")
        self.assertEqual(all_localities, {"Intra-DC", "Intra-Cluster", "Extra-DC"})

    def test_07_scratch_phantom_udp_filter_sigma_anneal_and_bal_prior(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            srv = DistributedAiInferenceServer(
                bind_addr="tcp://127.0.0.1:15556",
                use_gat_ppo=True,
                online_from_scratch=True,
                online_batch_size=8,
                online_min_pressure_gate=0.05,
                online_require_commit=False,
                online_history_path=os.path.join(tmpdir, "hist.csv"),
                save_progress_dir=tmpdir,
                save_progress_every=50,
                scratch_seed=42,
            )
            try:
                # Dựng đồ thị 6D tối giản a1 -> ag1/ag2 -> c1/c2 -> ag3/ag4 -> a5
                nodes = ["a1", "a5", "ag1", "ag2", "ag3", "ag4", "c1", "c2"]
                edges = [
                    (0, 2), (0, 3), (2, 6), (3, 7), (6, 4), (7, 5), (4, 1), (5, 1),
                    (2, 0), (3, 0), (6, 2), (7, 3), (4, 6), (5, 7), (1, 4), (1, 5),
                ]
                graph_gt = {
                    "node_names": nodes,
                    "node_features": [[0.2, 0.1, 0.1, 0.1, 0.0]] * len(nodes),
                    "edge_index": [[e[0] for e in edges], [e[1] for e in edges]],
                    "edge_attr": [[0.35, 0.2, 0.0, 0.0, 0.1, 0.0]] * len(edges),
                    "edge_attr_utilization": [0.35] * len(edges),
                }
                # (a) UDP (proto=17) vẫn được bẻ lái bình đẳng nhưng KHÔNG vào RL pending buffer
                pw_udp, up_udp, _, _ = srv._run_gat_ppo_routing(
                    {"src_dpid": 1, "dst_dpid": 5, "src_ip": "10.0.0.1", "dst_ip": "10.0.0.17", "proto": 17},
                    graph_gt,
                    flow_instance_id="udp_flow_1",
                )
                self.assertTrue(bool(pw_udp) and up_udp > 0)
                self.assertNotIn("udp_flow_1", srv._pending_online_decisions)
                self.assertEqual(srv._online_skipped_udp, 1)

                # TCP (proto=6) vừa được bẻ lái vừa vào RL pending buffer
                pw_tcp, up_tcp, _, _ = srv._run_gat_ppo_routing(
                    {"src_dpid": 1, "dst_dpid": 5, "src_ip": "10.0.0.1", "dst_ip": "10.0.0.17", "proto": 6},
                    graph_gt,
                    flow_instance_id="tcp_flow_1",
                )
                self.assertTrue(bool(pw_tcp) and up_tcp > 0)
                self.assertIn("tcp_flow_1", srv._pending_online_decisions)

                # (b) Sigma annealing tại bước 250 (mô phỏng đi dần tới 0.13 rồi bước sang 0.12, không nhảy đột ngột gây KL rollback)
                srv._trainer_agent.project_log_sigma(0.13)
                env = DCNGymEnv(max_steps_per_episode=16, domain_randomization=False, seed=42, reward_mode="r5")
                obs, _ = env.reset(seed=77)
                batch_items = []
                for _ in range(8):
                    act, lp, val = srv._trainer_agent.select_action(obs, deterministic=False)
                    raw_u = srv._trainer_agent.last_raw_u.copy()
                    nobs, rew, _, _, _ = env.step(act)
                    batch_items.append(
                        {
                            "transition": {
                                "obs": obs,
                                "action": act,
                                "raw_u": raw_u,
                                "log_prob": lp,
                                "value": val,
                                "reward": float(rew) * 3.0,
                                "done": True,
                                "terminated": True,
                                "cand_pressure_spread": 0.0,
                            },
                            "reward": float(rew) * 3.0,
                            "jains": 0.90,
                            "jains_local": 0.95,
                            "cand_pressure": 0.25,
                            "max_util": 0.45,
                            "drop_rate": 0.0,
                            "max_queue_norm": 0.10,
                            "max_ecn_norm": 0.0,
                        }
                    )
                    obs = nobs
                srv._online_ft_steps = 250
                srv._run_online_batch_update(batch_items)
                self.assertAlmostEqual(srv.online_sigma_cap, 0.12, places=3)
                cur_sig = float(torch.exp(srv._trainer_agent.net.log_sigma).item())
                self.assertLessEqual(cur_sig, 0.121)

                # (c) State-Dependent Logit Prior (bal_prior_coef > 0) kéo |mu| giảm mạnh trên trạng thái cân bằng (spread=0)
                obs_bal = batch_items[0]["transition"]["obs"]
                with torch.no_grad():
                    _, mu_b, _, _, al_b = srv._trainer_agent.net.forward_policy(obs_bal, compute_value=False)
                # Ép logit lệch lớn qua gat_scorer rồi kiểm tra bal_prior kéo giảm |mu|
                with torch.no_grad():
                    for p in srv._trainer_agent.net.gat_scorer.parameters():
                        p.mul_(8.0)
                    _, mu_skew0, _, _, al0 = srv._trainer_agent.net.forward_policy(obs_bal, compute_value=False)
                norm0 = float(((mu_skew0 * al0.to(mu_skew0.dtype)) ** 2).sum().item())
                bal_tr = []
                for _ in range(8):
                    act_b, lp_b, val_b = srv._trainer_agent.select_action(obs_bal, deterministic=False)
                    bal_tr.append(
                        {
                            "obs": obs_bal,
                            "action": act_b,
                            "raw_u": srv._trainer_agent.last_raw_u.copy(),
                            "log_prob": lp_b,
                            "value": val_b,
                            "reward": 0.0,
                            "done": True,
                            "terminated": True,
                            "cand_pressure_spread": 0.0,
                        }
                    )
                for _ in range(5):
                    srv._trainer_agent.online_fine_tune_batch(
                        bal_tr,
                        lr=1e-3,
                        ppo_epochs=4,
                        clip_eps=0.20,
                        anchor_net=None,
                        kl_anchor_coef=0.0,
                        sigma_cap=0.12,
                        scratch_mode=True,
                        entropy_coef_override=0.0,
                        bal_prior_coef=0.10,
                        bal_prior_scale=0.04,
                    )
                with torch.no_grad():
                    _, mu_skew1, _, _, al1 = srv._trainer_agent.net.forward_policy(obs_bal, compute_value=False)
                norm1 = float(((mu_skew1 * al1.to(mu_skew1.dtype)) ** 2).sum().item())
                self.assertLess(norm1, norm0, f"Expected bal_prior to reduce logit skew norm ({norm0:.4f} -> {norm1:.4f})")
            finally:
                srv.stop_online_trainer(flush_partial=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
