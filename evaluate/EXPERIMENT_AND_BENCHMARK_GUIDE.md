# HƯỚNG DẪN THỰC NGHIỆM & ĐÁNH GIÁ HIỆU NĂNG TOÀN HỆ THỐNG SDN DCN (WP06 – WP08 & WP12)

Tài liệu này hướng dẫn chi tiết quy trình chạy thực nghiệm thủ công trên **Linux / Containernet**, thu thập dữ liệu, chạy 4 cấu hình kiến trúc đối chiếu, thực thi 5 kịch bản chịu tải (Stress Scenarios) và xuất bảng/biểu đồ đánh giá học thuật.

---

## 1. Kiểm tra Cấu hình Sẵn sàng trước khi Chạy trên Linux

1. **Xác nhận `controller/traffic_config.json`:**
   - `early_probe.tail_stats_delay_sec`: `0.008` (cửa sổ Dual-Scale 16ms: `0–8ms` + `8–16ms`, 13 đặc trưng).
   - `gated_steering.enabled`: `true`
   - `gated_steering.stage1_candidate_prob_threshold`: `0.40` (khớp `optimal_threshold_` của `best_classifier.pkl`)
   - `gated_steering.stage2_byte_gate_threshold_bytes`: `49152` (**48 KB**)
   - `gated_steering.stage2_require_active_delta`: `true` (chỉ steer luồng còn sống `delta_bytes > 0` và chưa thấy `FIN/RST`).

2. **Xác nhận `controller/topology_config.json`:**
   - `ai_plane_bridge.enable`: `true` (Closed-Loop AI Inference bật sẵn).
   - `nfv_proxy.control_udp_port`: `6656`, `auto_start_daemon`: `true`, `cell_size_bytes`: `65536`, `reorder_timeout_ms`: `4.0`.

3. **Kiểm tra Model Weights & Bộ kiểm thử Offline (có thể chạy trước ở cả Windows & Linux):**
   ```bash
   python evaluate/verify_system_offline.py
   ```
   Xác minh các file trọng số tồn tại:
   - Early Classifier: `ml_engine/classifier/models/best_classifier.pkl`
   - GAT+PPO Router: `ml_engine/routing/saved_checkpoints/best_gat_ppo_policy.pt`

---

## 2. Quy trình Chạy 1 Phiên Thực nghiệm Closed-Loop Đầy đủ (Trên Linux / Containernet)

Mở **3 Terminal** theo đúng thứ tự:

- **Terminal 1 — AI Inference Server (Máy B hoặc localhost):**
  ```bash
  # Cài đặt thêm trên Linux nếu chưa có (tùy chọn vì đã có TCP fallback):
  # pip install pyzmq
  python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555
  ```
  > *Tùy chọn Online Fine-Tuning (Pha 2):* thêm `--online-finetune` khi thử nghiệm Kịch bản 2 (Workload Drift) hoặc sau khi thay đổi topology vật lý.

- **Terminal 2 — SDN Controller & Management Telemetry Plane:**
  ```bash
  ryu-manager controller/controller.py --observe-links
  ```

- **Terminal 3 — Containernet Topology, Traffic Generator & NFV Proxy:**
  ```bash
  sudo python3 controller/spine_leaf_topo.py
  ```
  > `spine_leaf_topo.py` sẽ tự động tạo port nội bộ `a1-proxy-int`..`a8-proxy-int` (MTU 1600 để gắn thẻ 802.1Q +4B an toàn cho gói TCP 1500B) và khởi chạy `nfv_proxy/proxy_daemon.py` ở chế độ chạy nền để cắt Flowcell 64KB + tái hợp gói TCP chống DupACK. Khi chạy độc lập để debug bằng tay, cần dùng `sudo` do socket `AF_PACKET` yêu cầu quyền `CAP_NET_RAW`. Khi thoát Containernet (`exit`), tiến trình `proxy_daemon.py` tự động thu thập `controller/results/nfv_proxy_stats.json` và dừng an toàn.

- **Xuất Biểu đồ & Đóng gói Snapshot sau khi kết thúc:**
  ```bash
  python3 controller/visualize_all_results.py
  ```
  Thư mục `controller/results/run_<timestamp>/` sẽ chứa đầy đủ CSV (`completed_flows_dataset.csv`, `early_8ms_labeled_dataset.csv`, `time_to_steer_11_stages.csv`, ...), `nfv_proxy_stats.json`, `SUMMARY_REPORT.md`, và các biểu đồ PNG 300 DPI (`01`..`07`, `chart_facebook_workload_validation.png`, `chart_10_time_to_steer_11_stage_breakdown.png`).

---

## 3. Thực nghiệm Đối chiếu 4 Kiến trúc (Academic Ablation Study - WP08)

Chạy lần lượt 4 cấu hình trên cùng một workload/seed để loại bỏ thiên lệch và giữ nguyên snapshot từng lần chạy:

| Cấu hình | Mục tiêu Kiểm chứng | Lệnh Controller | Lệnh AI Server | Cấu hình `topology_config.json` |
|---|---|---|---|---|
| **1. Pure ECMP** | Baseline ECMP thuần, không AI, không Proxy | `ryu-manager controller/controller_ecmp_baseline.py --observe-links` | *(Không chạy)* | `ai_plane_bridge.enable = false`, `nfv_proxy.auto_start_daemon = false` |
| **2. Classifier + Heuristic** | Đo giá trị riêng của Cổng 48KB + LightGBM (định tuyến nghịch đảo tải `1/u`) | `ryu-manager controller/controller.py --observe-links` | `python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 --no-gat-ppo --force-enable` | `ai_plane_bridge.enable = true`, `nfv_proxy.auto_start_daemon = false` |
| **3. GAT+PPO (No-Proxy)** | Đo giá trị của GAT+PPO Single-Path so với Heuristic; quan sát hiện tượng Out-of-Order nếu không có Proxy | `ryu-manager controller/controller.py --observe-links` | `python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 --force-enable` | `ai_plane_bridge.enable = true`, `nfv_proxy.auto_start_daemon = false` |
| **4. Full System (Đề xuất)** | Kiến trúc hoàn chỉnh: Gate 48KB + LightGBM 13f + GAT+PPO + NFV Flowcell 64KB | `ryu-manager controller/controller.py --observe-links` | `python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555` | `ai_plane_bridge.enable = true`, `nfv_proxy.auto_start_daemon = true` |

> **Lưu ý khi chuyển sang Topo Mới:** Không cần train lại từ đầu vì Pure-PyTorch `EdgeAwareGAT` + `Path-Scoring Actor` bất biến theo số nút và số uplink. Khi thay đổi topology trong `topology_config.json`, chỉ cần bật `--online-finetune` hoặc chạy lại pre-training nhanh:
> `python3 ml_engine/routing/train_sim.py --episodes 96 --steps-per-ep 24`

---

## 4. Thực thi 5 Kịch bản Chịu tải (WP08 Stress Scenarios)

Xem danh mục cấu hình chi tiết bằng lệnh:
```bash
python evaluate/run_stress_scenarios.py --mode dry-run
```

1. **S1 — Saturation & ECMP Hash Collision Sweep:** Tăng hệ số tải traffic generator (30% -> 95% bisection bandwidth) ở 4 kiến trúc để đo điểm gãy Jain Index và độ phình đuôi Mice FCT (`P95/P99`).
2. **S2 — Non-Stationary Workload Drift:** Chuyển phân phối lưu lượng từ Facebook WebSearch sang Heavy Elephant/Burst ở nửa sau phiên chạy; kiểm chứng chế độ `--online-finetune` trên `ai_inference_server.py`.
3. **S3 — Asymmetric Link Failure & Convergence:** Trong lúc chạy ở Terminal phụ trên Linux, ngắt 1 liên kết Aggregation-Core lúc `t = 30s` và khôi phục lúc `t = 60s`:
   ```bash
   sleep 30 && sudo ip link set dev ag1-eth1 down && sleep 30 && sudo ip link set dev ag1-eth1 up
   ```
4. **S4 — Many-to-One TCP Incast Microburst:** Khởi tạo nhiều Worker đồng loạt dội burst về cùng 1 Receiver; kiểm tra `nfv_proxy_stats.json` (`egress_reordered_pkts`) và Mice P99 FCT.
5. **S5 — Control Plane & AI Server Scalability:** Kiểm chứng độ trễ suy luận & thông lượng của AI Server bằng benchmark stress trực tiếp:
   ```bash
   python evaluate/run_stress_scenarios.py --mode ai-stress --num-requests 500
   ```

---

## 5. Tổng hợp Bảng Đối chiếu & Biểu đồ Học thuật Sau Thực nghiệm

1. **So sánh Offline mô phỏng trên `DCNGymEnv` (kiểm chứng GAT+PPO vs ECMP trước khi lên Linux):**
   ```bash
   python evaluate/benchmark_compare.py --offline-sim --episodes 16
   ```

2. **So sánh Thực nghiệm Containernet từ 4 Snapshot đã thu thập:**
   ```bash
   python evaluate/benchmark_compare.py \
     --runs "Pure ECMP=controller/results/<run_ecmp>" \
            "Heuristic=controller/results/<run_heur>" \
            "GAT+PPO No-Proxy=controller/results/<run_gat>" \
            "Full System=controller/results/<run_full>"
   ```
   Kết quả được lưu tại `evaluate/reports/`:
   - `benchmark_comparison_table.csv` & `benchmark_comparison_report.md` (kèm kiểm định Two-Sample **KS-Test**)
   - `chart_08_multi_architecture_comparison.png` (Mice P95/P99 FCT, Jain's Index, Peak Util, Elephant Goodput)
   - `chart_09_norm_fct_cdf_comparison.png` (ECDF đường đuôi Mice FCT & Elephant Goodput)

---

## 6. Ngưỡng Nghiệm thu Tham chiếu (Acceptance Gates)

| Thành phần | Chỉ số Nghiệm thu | Ngưỡng Mục tiêu |
|---|---|---|
| **Stage 2 Byte Gate** | Loại bỏ luồng Chuột/nhiễu chết trước khi Steer | Chỉ Steer khi `total_bytes >= 49,152 B` (48KB) AND `delta_bytes > 0` AND chưa thấy `FIN/RST` |
| **NFV Proxy (WP07)** | Bảo toàn MTU & TCP Checksum + Khử Out-of-Order | Strip 802.1Q trả về byte-identical frame; Reorder out-of-order packets trước Host |
| **GAT + PPO (WP06)** | Cân bằng tải & Tốc độ Suy luận | Jain's Index `>= 0.90` trên `DCNGymEnv`/Fabric, cải thiện rõ rệt so với ECMP; `dt_gat_ppo < 2.5 ms` |
| **Time-to-Steer (WP12)** | Toàn bộ chuỗi phản ứng 11 giai đoạn (`T0..T11`) | Hoàn tất đo `stage1_ms..stage11_ms` & Barrier ACK trong `time_to_steer_11_stages.csv` |

> *Ghi chú kết quả đo Offline thực tế trên CPU (Windows, Pure PyTorch 1-thread + LightGBM `booster_.predict`):* `dt_cls = 0.555 ms` (P95 `0.868 ms`), `dt_gat_ppo = 3.285 ms` (đơn lẻ) / `4.294 ms` (stress 300 req), tổng suy luận AI `4.849 ms` (~`205.5 req/s`). Khi triển khai trên Linux máy chủ hiệu năng cao hoặc GPU, độ trễ suy luận GAT+PPO có thể tiếp tục giảm sâu hơn dưới ngưỡng `2.5 ms`.

