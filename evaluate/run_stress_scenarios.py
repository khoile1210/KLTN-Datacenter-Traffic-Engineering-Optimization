#!/usr/bin/env python3
"""
Trình điều phối & Chuẩn hóa 5 Kịch bản Thực nghiệm Chịu tải (WP08 - 5 Stress Scenarios).

Bao gồm:
  - Scenario 1: Saturation & ECMP Hash Collision Sweep (30% -> 100% bisection load)
  - Scenario 2: Non-Stationary Workload Drift (SIGCOMM WebSearch -> Cache/Incast Shift)
  - Scenario 3: Asymmetric Link Failure & Recovery (Đánh sập 1 nhánh Spine-Agg lúc t=30s)
  - Scenario 4: Many-to-One TCP Incast Microburst (8-24 Workers dội về 1 Aggregator)
  - Scenario 5: Control Plane & AI Server Inference Scalability (1k-10k req/s ZeroMQ stress)

Hỗ trợ 2 chế độ an toàn trên cả Windows & Linux:
  - `--mode dry-run` (mặc định): Sinh `evaluate/scenarios_manifest.json` và in chuỗi lệnh chuẩn xác
    cho từng kiến trúc trong 4 cấu hình đối chứng để chạy thủ công trên Containernet.
  - `--mode ai-stress`: Đo thông lượng & độ trễ thực tế của `DistributedAiInferenceServer`
    (Classifier LightGBM + GAT+PPO trên CPU/GPU) dưới áp lực hàng loạt luồng để kiểm chứng Kịch bản 5.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


SCENARIOS: List[Dict] = [
    {
        "id": "S1_saturation",
        "name": "Saturation & ECMP Hash Collision Sweep",
        "duration_sec": 90,
        "load_levels": [0.3, 0.5, 0.7, 0.85, 0.95],
        "description": "Tăng dần mật độ tải từ 30% đến 95% trên topo 3 tầng để lộ điểm sụp đổ Jain Index của ECMP và ngưỡng bão hòa Queue.",
        "linux_fault_cmd": None,
        "target_kpis": ["Mice NormFCT P95/P99", "Elephant Goodput", "Jain Fairness Index", "Peak Queue/Drop"],
    },
    {
        "id": "S2_workload_drift",
        "name": "Non-Stationary Workload Drift",
        "duration_sec": 120,
        "phases": [
            {"t_range": "0-60s", "profile": "Facebook_SIGCOMM_2015_WebSearch"},
            {"t_range": "60-120s", "profile": "Heavy_Elephant_Plus_Burst_Shift"},
        ],
        "description": "Đổi phân phối lưu lượng giữa chừng để kiểm chứng GAT+PPO thích nghi trọng số và Online Fine-Tuning.",
        "linux_fault_cmd": None,
        "target_kpis": ["Transient Recovery Time (s)", "KS-Test Drift Resilience", "Drop Rate %"],
    },
    {
        "id": "S3_link_failure",
        "name": "Asymmetric Link Failure & Convergence",
        "duration_sec": 90,
        "fault_inject_sec": 30,
        "fault_restore_sec": 60,
        "description": "Ngắt kết nối vật lý nhánh ag1-c1 bằng `ip link set dev ag1-eth1 down` tại t=30s và khôi phục tại t=60s.",
        "linux_fault_cmd": "sudo ip link set dev ag1-eth1 down && sleep 30 && sudo ip link set dev ag1-eth1 up",
        "target_kpis": ["Packet Loss during Blackhole", "Jain Recovery", "AI Weight Shift Speed"],
    },
    {
        "id": "S4_tcp_incast",
        "name": "Many-to-One TCP Incast Microburst",
        "duration_sec": 60,
        "fan_in_senders": [8, 16, 24],
        "description": "Đồng bộ nhiều Worker Container gửi burst đồng thời về 1 Host đích, kiểm chứng khả năng bảo vệ Mice Tail FCT & NFV Egress Reorder.",
        "linux_fault_cmd": None,
        "target_kpis": ["Mice P99 Tail Latency", "TCP DupACK / Reordered Packets", "ECN Mark Ratio"],
    },
    {
        "id": "S5_scalability",
        "name": "Control Plane & AI Inference Scalability",
        "duration_sec": 60,
        "burst_rates_fps": [500, 1000, 2500, 5000],
        "description": "Kiểm chứng sức chịu tải của Cổng 48KB Gate (tiết kiệm TCAM Switch) và thông lượng suy luận `ai_inference_server.py`.",
        "linux_fault_cmd": None,
        "target_kpis": ["TCAM Rules Saved (%)", "11-Stage Time-to-Steer (ms)", "AI Inference Throughput (req/s)"],
    },
]

ARCHITECTURES: List[Dict] = [
    {
        "key": "ecmp_baseline",
        "label": "1. Pure ECMP Baseline",
        "controller_cmd": "ryu-manager controller/controller_ecmp_baseline.py --observe-links",
        "ai_server_cmd": "(Không cần chạy AI Inference Server)",
        "topology_note": "Đặt ai_plane_bridge.enable = false, nfv_proxy.auto_start_daemon = false",
    },
    {
        "key": "classifier_heuristic",
        "label": "2. Early Classifier + Inverse-Util Heuristic (No-Proxy)",
        "controller_cmd": "ryu-manager controller/controller.py --observe-links",
        "ai_server_cmd": "python ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 --no-gat-ppo --force-enable",
        "topology_note": "Đặt nfv_proxy.auto_start_daemon = false trong topology_config.json",
    },
    {
        "key": "gat_ppo_no_proxy",
        "label": "3. Full AI (GAT+PPO) Single-Path Steering (No-Proxy)",
        "controller_cmd": "ryu-manager controller/controller.py --observe-links",
        "ai_server_cmd": "python ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 --force-enable",
        "topology_note": "Đặt nfv_proxy.auto_start_daemon = false trong topology_config.json",
    },
    {
        "key": "full_system",
        "label": "4. Full Proposed System (48KB Gate + LightGBM + GAT+PPO + 64KB NFV Proxy)",
        "controller_cmd": "ryu-manager controller/controller.py --observe-links",
        "ai_server_cmd": "python ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555",
        "topology_note": "Cấu hình mặc định hiện tại: ai_plane_bridge.enable = true, nfv_proxy.auto_start_daemon = true",
    },
]


def export_manifest(out_path: str):
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "architectures": ARCHITECTURES,
        "scenarios": SCENARIOS,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[+] Đã xuất Scenarios Manifest tại: {out_path}")


def run_ai_scalability_stress(num_requests: int = 500):
    """
    Chạy benchmark Scenario 5 trực tiếp trên DistributedAiInferenceServer trong bộ nhớ
    để đo dt_cls, dt_gat_ppo và throughput (req/s) với model thật.
    """
    from ml_engine.ai_inference_server import DistributedAiInferenceServer
    from ml_engine.routing.dcn_env import DCNGymEnv

    server = DistributedAiInferenceServer(bind_addr="tcp://127.0.0.1:15555")
    env = DCNGymEnv(domain_randomization=False, seed=42)
    obs, _ = env.reset(seed=42)

    graph_gt = {
        "node_names": obs["node_names"],
        "node_features": obs["node_features"].tolist(),
        "edge_index": obs["edge_index"].tolist(),
        "edge_attr": obs["edge_attr"].tolist(),
        "edge_attr_utilization": obs["edge_attr_utilization"].tolist(),
    }

    cls_lat_ms, gat_lat_ms, tot_lat_ms = [], [], []
    # Warm-up 10 requests
    sample_req = {
        "msg_type": "EARLY_FLOW_INFER_REQ",
        "flow_instance_id": "warmup",
        "five_tuple": {
            "src_dpid": 1,
            "dst_dpid": 6,
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.21",
            "src_port": 51000,
            "dst_port": 5201,
            "proto": 6,
        },
        "flow_features_10": {
            "sbytes": 16500,
            "dbytes": 660,
            "Spkts": 12,
            "Dpkts": 10,
            "dur": 0.008,
            "Sload": 2062500.0,
            "Dload": 82500.0,
            "Sjit": 0.0002,
            "Djit": 0.0001,
            "proto": 6,
            "sport": 51000,
            "dsport": 5201,
            # Bộ đặc trưng đầy đủ Dual-Scale & XAI (P0.4 — đọc động theo mô hình best_classifier.pkl)
            "iat_mean_us": 680.0,
            "iat_std_us": 120.0,
            "iat_max_us": 1100.0,
            "syn_ack_rtt_ms": 2.1,
            "bytes_w1_4ms": 7500,
            "bytes_w2_4ms": 9000,
            "pkts_w1_4ms": 5,
            "pkts_w2_4ms": 7,
            "psh_count": 2,
            "fin_rst_seen": 0,
            "tcp_rwnd_init": 64240,
            "pkt_size_std": 95.0,
            "non_mss_data_pkts": 1,
            "delta_bytes_tail": 22500,
            "delta_pkts_tail": 15,
            "tail_dur": 0.008,
            "tail_byte_rate": 2812500.0,
            "tail_pkt_rate": 1875.0,
            "acc_beat2_vs_beat1": 1.36,
            "is_stalled_tail": 0,
            "tail_finished_early": 0,
        },
        "graph_state_gt": graph_gt,
        "skip_classifier": False,
        "timestamps_envelope": {},
    }
    for _ in range(10):
        server.process_single_request(sample_req)

    t_all = time.perf_counter()
    for i in range(num_requests):
        rep = server.process_single_request(sample_req)
        sw = rep["ai_stopwatch_sec"]
        cls_lat_ms.append(sw["dt_cls"] * 1000.0)
        gat_lat_ms.append(sw["dt_gat_ppo"] * 1000.0)
        tot_lat_ms.append(sw["dt_ai_total"] * 1000.0)
    wall_s = time.perf_counter() - t_all

    print(f"[S5-AI-STRESS] Hoàn thành {num_requests} requests trong {wall_s:.3f}s ({num_requests / max(wall_s, 1e-6):.1f} req/s):")
    print(f"  - dt_cls (LightGBM)  : Mean={np.mean(cls_lat_ms):.3f} ms | P95={np.percentile(cls_lat_ms, 95):.3f} ms")
    print(f"  - dt_gat_ppo (PyTorch): Mean={np.mean(gat_lat_ms):.3f} ms | P95={np.percentile(gat_lat_ms, 95):.3f} ms")
    print(f"  - dt_ai_total        : Mean={np.mean(tot_lat_ms):.3f} ms | P95={np.percentile(tot_lat_ms, 95):.3f} ms")


def main():
    parser = argparse.ArgumentParser(description="WP08 Stress Scenario Orchestrator (S1-S5)")
    parser.add_argument("--mode", choices=["dry-run", "ai-stress"], default="dry-run")
    parser.add_argument("--num-requests", type=int, default=500)
    args = parser.parse_args()

    manifest_path = os.path.join(REPO_ROOT, "evaluate", "scenarios_manifest.json")
    export_manifest(manifest_path)

    if args.mode == "ai-stress":
        run_ai_scalability_stress(num_requests=args.num_requests)
    else:
        print("\n=== DANH MỤC 4 KIẾN TRÚC ĐỐI CHIẾU ===")
        for arch in ARCHITECTURES:
            print(f"  {arch['label']}\n    Ctrl: {arch['controller_cmd']}\n    AI  : {arch['ai_server_cmd']}")
        print("\n=== DANH MỤC 5 KỊCH BẢN CHỊU TẢI (WP08) ===")
        for sc in SCENARIOS:
            print(f"  [{sc['id']}] {sc['name']} ({sc['duration_sec']}s) -> KPIs: {', '.join(sc['target_kpis'])}")


if __name__ == "__main__":
    main()
