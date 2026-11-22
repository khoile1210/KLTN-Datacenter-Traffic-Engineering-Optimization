# HƯỚNG DẪN VẬN HÀNH, HUẤN LUYỆN OFFLINE-TO-ONLINE & ĐÁNH GIÁ TOÀN HỆ THỐNG SDN-AI DCN

Tài liệu này hợp nhất đầy đủ quy trình triển khai trên **Linux VM / Containernet** (kế thừa từ `controller/TESTING_AND_OVERHAUL_GUIDE.md`), quy trình huấn luyện **2 Pha Offline-to-Online GAT+PPO (6D)**, vận hành **5 Terminal Closed-Loop** (`Hybrid 3-Tier Telemetry + LightGBM 13f + GAT+PPO 6D + End-to-End Hop-by-Hop + NFV Proxy 64KB`), chạy **Ablation Study**, **5 kịch bản Stress (S1–S5)** và xuất trọn bộ biểu đồ học thuật 300 DPI.

cd "C:\Users\USER\Desktop\SDN KLTN"
ssh -i '.\sshkey.pem' ubuntu@35.187.226.188

scp -i .\sshkey.pem -r ubuntu@35.187.226.188:~/dcn/results .
scp -i .\sshkey.pem ubuntu@35.187.226.188:~/dcn/ml_engine/routing/saved_checkpoints/online_finetuned_gat_ppo.pt ml_engine\routing\saved_checkpoints\

---

## 1. Chuẩn bị Môi trường, Đưa Code lên Linux VM & Kiểm tra Sẵn sàng

### 1.1. Đưa mã nguồn + trọng số AI từ Windows lên Linux VM (~13 MB)

#### Cách 1 (Khuyên dùng): Nén gọn `.tar.gz` rồi `scp` 1 lần (siêu nhanh, bỏ qua 603 MB file thừa)

Trên **Windows PowerShell** (tại thư mục gốc dự án):

```powershell
tar -czf sdn_deploy.tar.gz --exclude="__pycache__" --exclude="ml_engine/classifier/results" --exclude="evaluate/reports" controller nfv_proxy evaluate ml_engine

scp -i .\sshkey.pem sdn_deploy.tar.gz ubuntu@35.187.226.188:~/
```

Trên **Linux VM**, giải nén vào `~/dcn`:

```bash
mkdir -p ~/dcn && tar -xzf ~/sdn_deploy.tar.gz -C ~/dcn
cd ~/dcn
```

> **Lưu ý khi cập nhật đè lên thư mục `~/dcn` đã tồn tại:**
>
> - Lệnh `tar -xzf ~/sdn_deploy.tar.gz -C ~/dcn` **tự động ghi đè (overwrite)** toàn bộ các file code và model trùng tên mới nhất, đồng thời **giữ nguyên** các thư mục dữ liệu cũ nằm ngoài gói nén (như `~/dcn/results/`).
> - Nếu trước đó bạn từng chạy lệnh bằng `sudo` làm một số file/thư mục con bị chuyển chủ sở hữu sang `root` (gây lỗi `Permission denied` khi giải nén đè), hãy chạy `sudo chown -R $USER:$USER ~/dcn` một lần rồi giải nén lại.

#### Cách 2: Dùng thẳng `scp -r` không cần nén (tự động ghi đè file trùng tên)

Chạy lần lượt trên **Windows PowerShell**:

```powershell
# 1. Tạo sẵn cấu trúc thư mục đntích trên VM (nếu chưa có)
ssh -i .\sshkey.pem ubuntu@35.187.226.188 "mkdir -p ~/dcn/ml_engine/classifier"

# 2. Copy các module chính (tự ghi đè file cũ trùng tên)
scp -i .\sshkey.pem -r controller nfv_proxy evaluate ubuntu@35.187.226.188:~/dcn/

# 3. Copy AI Server + GAT+PPO routing + Classifier (bỏ qua ml_engine/classifier/results 603 MB)
scp -i .\sshkey.pem ml_engine\ai_inference_server.py ubuntu@35.187.226.188:~/dcn/ml_engine/
scp -i .\sshkey.pem -r ml_engine\routing ubuntu@35.187.226.188:~/dcn/ml_engine/
scp -i .\sshkey.pem ml_engine\classifier\*.py ubuntu@35.187.226.188:~/dcn/ml_engine/classifier/
scp -i .\sshkey.pem -r ml_engine\classifier\models ml_engine\classifier\parameters ubuntu@35.187.226.188:~/dcn/ml_engine/classifier/
```

_(Mẹo: Khi chỉ sửa 1–2 file lẻ, bạn có thể `scp` thẳng từng file cụ thể, ví dụ: `scp -i .\sshkey.pem ml_engine\ai_inference_server.py ubuntu@35.187.226.188:~/dcn/ml_engine/`.)_

### 1.2. Kiểm tra Docker Image & Cấu hình JSON

1. **Docker Image (`dcn-host:latest`)**:
   - `nfv_proxy/proxy_daemon.py` chạy trực tiếp bằng Python trên Linux host (Root Namespace), **không nằm trong Docker image**, và 14 switch chạy `OVSSwitch` của Linux host.
   - Kiểm tra xem máy ảo đã có sẵn image `dcn-host:latest` chưa:
     ```bash
     docker images | grep dcn-host
     ```
   - **Chỉ cần build 1 lần duy nhất** nếu chưa có:
     ```bash
     chmod +x controller/docker_image/build_images.sh
     ./controller/docker_image/build_images.sh
     ```

2. **Xác nhận `controller/traffic_config.json`**:
   - `early_probe.tail_stats_delay_sec`: `0.008` (cửa sổ Dual-Scale 16ms: `0–8ms` + `8–16ms`, 13 đặc trưng).
   - `gated_steering.enabled`: `true`, `stage1_candidate_prob_threshold`: `0.40`, `stage2_byte_gate_threshold_bytes`: `49152` (**48 KB**), `stage2_require_active_delta`: `true`.
   - `ecn_settings.marking_threshold_k_bytes`: `30000` (**30 KB**, khớp mốc `queue_norm = 0.40` trong 6D `edge_attr`).

3. **Xác nhận `controller/topology_config.json`**:
   - `ai_plane_bridge.enable`: `true` (đổi `false` nếu chỉ chạy thu thập dataset thuần hoặc Pure ECMP baseline).
   - `nfv_proxy.enable`: `true`, `auto_start_daemon`: `true`, `control_udp_port`: `6656`, `cell_size_bytes`: `65536`, `reorder_timeout_ms`: `4.0`.

4. **Kiểm tra nhanh toàn bộ module & checkpoint trước khi chạy**:

   ```bash
   python3 evaluate/verify_system_offline.py
   ```

   Xác minh 2 file trọng số cơ sở:
   - Early Classifier: `ml_engine/classifier/models/best_classifier.pkl`
   - GAT+PPO 6D Base Router: `ml_engine/routing/saved_checkpoints/best_gat_ppo_policy.pt`

---

## 2. Lộ trình Huấn luyện & Đánh giá 3 Pha (Offline $\to$ Online $\to$ Freeze Benchmark)

```text
[PHA 1: Offline Pre-training]        [PHA 2a: Online Fine-Tuning]           [PHA 2b: Đánh giá Chính thức]
train_sim.py (DCNGymEnv 6D)   --->   Containernet + --online-finetune --->  Containernet (TẮT --online-finetune)
Cosine LR Decay (240 eps)            Mini-batch 16 + Guard >= 150ms         Đóng băng trọng số (~1.1ms/req)
  -> best_gat_ppo_policy.pt            -> online_finetuned_gat_ppo.pt         -> So sánh 5 cấu hình + KS-Test
  -> training_convergence.png          -> online_finetune_history.csv         -> chart_08, chart_09, chart_10..12
                                       -> chart_12_online_finetune.png
```

### PHA 1 — Train Model Nền Offline (Chạy trên CPU Windows hoặc Linux, ~2 phút)

Huấn luyện GAT+PPO 6D với **Domain Randomization** và **Cosine Annealing LR Decay** (`lr -> 0.1 * lr`):

```bash
python3 ml_engine/routing/train_sim.py \
  --episodes 240 --steps-per-ep 32 --update-every 4 --eval-every 12 \
  --lr 6e-4 --min-lr-ratio 0.10 --ppo-epochs 3 --seed 42
```

- **Đầu ra tại `ml_engine/routing/saved_checkpoints/`**:
  - `best_gat_ppo_policy.pt` (model nền tốt nhất theo `eval_ppo_reward + 2.0 * eval_ppo_jains`).
  - `training_history_gat_ppo.csv` & `training_convergence_gat_ppo.png` (biểu đồ hội tụ Reward / Jain / MaxUtil so với ECMP).
- **Kiểm định nhanh Offline Gate trước khi lên Containernet**:
  ```bash
  python3 evaluate/benchmark_compare.py --offline-sim --episodes 16
  python3 evaluate/run_stress_scenarios.py --mode ai-stress --num-requests 300
  ```

---

## 3. Quy trình Chạy Hệ thống Thực nghiệm 5 Terminal trên Linux VM

Tất cả các Terminal đều đứng tại thư mục gốc `~/dcn`. Khởi chạy **đúng theo thứ tự 1 $\to$ 5** (có thể thêm Terminal 6 nếu tiêm Microburst).

### Terminal 1 — AI Inference Server (Cổng ZeroMQ/TCP `:5555`)

Chọn **1 trong 2 chế độ** tùy pha đang chạy:

- **Chế độ PHA 2a — Train Online trên Containernet (chạy ~10–20 phút để đạt 20–40 mini-batches theo TCP/OVS/Proxy thật):**

  ```bash
  python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 --online-finetune --online-batch-size 16 --online-min-delay-ms 150
  ```

  > _Cơ chế an toàn bất đồng bộ:_ Cập nhật PPO chạy trên luồng nền riêng (`OnlineFinetuneTrainer`) không chặn luồng ZMQ `:5555` (`< 50ms`), áp dụng Actuation Delay Guard `>= 150ms` (hủy mẫu quá `5s`), Contextual Bandit (`done=True`), `lr <= 1e-4`, `clip_eps = 0.10`, ghi lịch sử vào `results/online_finetune_history.csv`, và tự động lưu bản RAM có điểm EMA tốt nhất xuống **`ml_engine/routing/saved_checkpoints/online_finetuned_gat_ppo.pt`** (giữ nguyên `best_gat_ppo_policy.pt` gốc để đối chứng).
  >
  > _Theo dõi tiến độ & nhận biết hội tụ Pha 2a trực tiếp (mở 1 cửa sổ phụ trên VM):_
  >
  > ```bash
  > watch -n 5 "tail -n 10 results/online_finetune_history.csv"
  > ```
  >
  > - **Dấu hiệu đã hội tụ để dừng Pha 2a:** Cột `update_step >= 20` (tốt nhất `20–40` batches), cột `ema_score` đi ngang ổn định (biến động nhỏ), và cột `saved_best_ckpt` không còn nhảy `1` trong `8–10` batch liên tiếp. Lúc này bạn dừng Pha 2a và chuyển sang Pha 2b dùng file `online_finetuned_gat_ppo.pt`.

- **Chế độ PHA 2b — Đánh giá Chính thức (Đóng băng trọng số, Zero-Stall `~1.1ms`):**

  ```bash
  # Đánh giá model nền Pha 1 (Zero-Shot):
  python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555

  # Hoặc đánh giá model đã tinh chỉnh Pha 2a (Online Fine-Tuned):
  python3 ml_engine/ai_inference_server.py \
    --bind tcp://0.0.0.0:5555 \
    --routing-model ml_engine/routing/saved_checkpoints/online_finetuned_gat_ppo.pt
  ```

  > _Ghi log quyết định:_ Mặc định server tự ghi đệm log từng quyết định ra `results/gat_ppo_decisions.csv` (dùng `--decision-log ""` để tắt nếu cần).

### Terminal 2 — Ryu SDN Controller (OpenFlow `:6653`, REST `:8080`, IPC `:6654` & `:6655`)

```bash
ryu-manager --observe-links controller/controller.py ryu.app.ofctl_rest ryu.app.rest_topology --ofp-tcp-listen-port 6653
```

- _Dấu hiệu thành công:_ In `[+] Multi-Tier Spine-Leaf Controller ... đã khởi động thành công` và mở các cổng `6653 / 8080 / 6654 / 6655`.

### Terminal 3 — Dựng Topology Containernet + ECN RED + NFV Proxy (`sudo`)

```bash
sudo python3 controller/spine_leaf_topo.py
```

- _Dấu hiệu thành công:_ Khởi tạo 14 switch (`c1..c2`, `ag1..ag4`, `a1..a8`), 33 Docker hosts (`h1_1..h8_4`, `inet`), tạo cổng `a1-proxy-int`..`a8-proxy-int` (`mtu 1600`), bật ECN RED (`K=30KB`) và tự khởi chạy nền `nfv_proxy/proxy_daemon.py` (`results/nfv_proxy_stats.json`).
- Đợi Terminal 2 báo **`Topo đã ổn định ... Bắt đầu nạp luật ECMP...`** (~2 giây), sau đó gõ ngay tại dấu nhắc `containernet>`:

  ```text
  containernet> pingall
  ```

  Đảm bảo **`0% dropped`** (Controller học đủ 33 hosts & lập trình xong toàn bộ Group Table ECMP).

### Terminal 4 — Management Plane & Hybrid 3-Tier Telemetry (`sudo`)

```bash
sudo python3 controller/management_plane.py
```

- _Lưu ý:_ Chạy với `sudo` để bật **Tier 1 eBPF/XDP (10ms microburst/CE)** và **`tc -s -j qdisc show` (100ms RAM / 500ms CSV)**.
- _Dấu hiệu thành công:_ In banner `TẦNG QUẢN TRỊ & TELEMETRY TOÀN DIỆN`, hiển thị `Telemetry Bus: ZeroMQ PULL (tcp://127.0.0.1:6654) [Active]` và `AI ZMQ Bridge: Active`, cập nhật `[Telemetry Poller]` mỗi chu kỳ.

### Terminal 5 — Bộ Sinh Lưu lượng Nền Facebook (`sudo`)

```bash
# Chạy hẹn giờ 10 phút (hoặc 1h cho phiên đo lớn; bỏ --duration để chạy tới khi Ctrl+C)
sudo python3 controller/traffic_generator.py --duration 10m
```

### Terminal 6 _(Tùy chọn)_ — Tiêm Microburst / TCP Incast (`sudo`)

```bash
# Chế độ 1: Microburst ngẫu nhiên (nghỉ 10–30s/đợt trong 10 phút)
sudo python3 controller/microburst_generator.py --mode random --duration 10m --mininterval 10s --maxinterval 30s

# Chế độ 2: Many-to-One TCP Incast về h1_1 (dùng cho Kịch bản S4)
sudo python3 controller/microburst_generator.py --mode incast --target h1_1 --duration 10m --mininterval 10s --maxinterval 20s
```

---

## 4. Treo Máy SSH An Toàn (`tmux`), Xác minh & Dọn dẹp Sau Phiên Chạy

### 4.1. Dùng 1 session `tmux` gồm 6 Tab (không rớt khi mất SSH)

```bash
tmux new -s dcn_sim
# Tạo tab mới: Ctrl+B rồi C | Đổi tên tab: Ctrl+B rồi , | Chuyển tab: Ctrl+B rồi 0..5
# Tab 0 (ai)      : python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 [--online-finetune]
# Tab 1 (ryu)     : ryu-manager --observe-links controller/controller.py ryu.app.ofctl_rest ryu.app.rest_topology --ofp-tcp-listen-port 6653
# Tab 2 (topo)    : sudo python3 controller/spine_leaf_topo.py   (chờ ổn định rồi gõ pingall)
# Tab 3 (mgmt)    : sudo python3 controller/management_plane.py
# Tab 4 (traffic) : sudo python3 controller/traffic_generator.py --duration 15m
# Tab 5 (burst)   : sudo python3 controller/microburst_generator.py --mode random --duration 15m --mininterval 10s --maxinterval 30s

# Thoát SSH để máy chạy ngầm (Detach): bấm Ctrl+B rồi thả tay nhấn D
# Kết nối lại sau khi SSH vào VM:
tmux attach -t dcn_sim
```

### 4.2. Kiểm tra nhanh tiến trình & dữ liệu đang thu

```bash
pgrep -a -f "traffic_generator|microburst_generator|ai_inference_server|management_plane|ryu-manager"
ls -lh results/
wc -l results/completed_flows_dataset.csv results/gat_ppo_decisions.csv results/time_to_steer_11_stages.csv results/online_finetune_history.csv 2>/dev/null

# Theo dõi hội tụ Online Fine-Tuning (Pha 2a) cập nhật mỗi 5 giây:
watch -n 5 "tail -n 10 results/online_finetune_history.csv"
```

### 4.3. Trình tự Dừng An Toàn & Xuất Toàn bộ Biểu đồ

1. Dừng sinh tải (`Ctrl+C` ở **Terminal 5 & 6** nếu chưa tự dừng hết giờ).
2. Gõ `exit` tại **Terminal 3 (`containernet>`)** để dừng `proxy_daemon.py` (xả `results/nfv_proxy_stats.json`) và tắt topology.
3. Bấm `Ctrl+C` lần lượt ở **Terminal 4 (`management_plane.py`)**, **Terminal 2 (`ryu-manager`)**, **Terminal 1 (`ai_inference_server.py` — tự xả nốt mini-batch online & `gat_ppo_decisions.csv`)**.
4. Dọn sạch OVS & Container nếu cần trước phiên mới:

   ```bash
   sudo mn -c
   docker rm -f $(docker ps -a -q --filter "name=mn.") 2>/dev/null || true
   ```

5. **Xuất trọn bộ Biểu đồ & Đóng gói Snapshot (`results/<YYYY-MM-DD_HH-MM>/`)**:

   ```bash
   python3 controller/visualize_all_results.py
   ```

   Thư mục snapshot `results/<YYYY-MM-DD_HH-MM>/` tự động gom toàn bộ CSV/JSON (`completed_flows_dataset.csv`, `early_8ms_labeled_dataset.csv`, `time_to_steer_11_stages.csv`, `gat_ppo_decisions.csv`, `online_finetune_history.csv`, `nfv_proxy_stats.json`), xuất `SUMMARY_REPORT.md` và bộ ảnh PNG 300 DPI:- `01_traffic_flows_characteristics.png` .. `07_early_8ms_classifier_dataset.png`
   - `chart_facebook_workload_validation.png` & `ks_test_results.txt`
   - `chart_10_time_to_steer_11_stage_breakdown.png` (phân rã 11 giai đoạn $T_0..T_{11}$)
   - `chart_11_nfv_proxy_and_routing_summary.png` (NFV Proxy Flowcell/OOO + GAT+PPO 6D)
   - `chart_12_online_finetune_convergence.png` (đường hội tụ Reward/EMA/Queue Pha 2a khi có `online_finetune_history.csv`)

> _Hard Reset nếu Containernet bị treo:_
> `sudo killall -9 containernet mn ryu-manager python3 iperf3 ping 2>/dev/null; docker rm -f $(docker ps -a -q --filter "name=mn.") 2>/dev/null; sudo mn -c; stty sane`

---

## 5. Thực nghiệm Đối chiếu 5 Cấu hình (Academic Ablation Study - WP08)

Chạy lần lượt cùng 1 thời lượng (`--duration 10m`) và cùng workload để loại trừ thiên lệch, lưu riêng từng thư mục `results/<timestamp>/`:

| Cấu hình                       | Mục tiêu Kiểm chứng                                                 | Terminal 2 (Controller)                                                                                                                  | Terminal 1 (AI Server)                                                                                                                               | `topology_config.json`                                                  |
| ------------------------------ | ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| **1. Pure ECMP**               | Baseline ECMP thuần, không AI, không Proxy                          | `ryu-manager --observe-links controller/controller_ecmp_baseline.py ryu.app.ofctl_rest ryu.app.rest_topology --ofp-tcp-listen-port 6653` | _(Không chạy)_                                                                                                                                       | `ai_plane_bridge.enable = false`, `nfv_proxy.auto_start_daemon = false` |
| **2. Classifier + Heuristic**  | Đo giá trị riêng của Gate 48KB + LightGBM + định tuyến `1/u`        | `ryu-manager --observe-links controller/controller.py ryu.app.ofctl_rest ryu.app.rest_topology --ofp-tcp-listen-port 6653`               | `python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 --no-gat-ppo --force-enable`                                                     | `ai_plane_bridge.enable = true`, `nfv_proxy.auto_start_daemon = false`  |
| **3. GAT+PPO (No-Proxy)**      | Đo giá trị GAT+PPO 6D vs Heuristic; quan sát TCP OOO khi tắt Proxy  | `controller/controller.py`                                                                                                               | `python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 --force-enable`                                                                  | `ai_plane_bridge.enable = true`, `nfv_proxy.auto_start_daemon = false`  |
| **4. Full System (Zero-Shot)** | Full hệ thống dùng model nền Pha 1 (`best_gat_ppo_policy.pt`)       | `controller/controller.py`                                                                                                               | `python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555`                                                                                 | `ai_plane_bridge.enable = true`, `nfv_proxy.auto_start_daemon = true`   |
| **5. Full System (Online FT)** | Full hệ thống dùng model sau Pha 2a (`online_finetuned_gat_ppo.pt`) | `controller/controller.py`                                                                                                               | `python3 ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555 --routing-model ml_engine/routing/saved_checkpoints/online_finetuned_gat_ppo.pt` | `ai_plane_bridge.enable = true`, `nfv_proxy.auto_start_daemon = true`   |

**Tổng hợp Bảng Đối chiếu, KS-Test & Biểu đồ `chart_08`, `chart_09` sau khi có đủ snapshot:**

```bash
python3 evaluate/benchmark_compare.py \
  --runs "Pure ECMP=results/<run_ecmp>" \
         "Heuristic=results/<run_heur>" \
         "GAT+PPO No-Proxy=results/<run_gat>" \
         "Full Zero-Shot=results/<run_full_zs>" \
         "Full Online-FT=results/<run_full_ft>"
```

Kết quả xuất tại `evaluate/reports/`: `benchmark_comparison_table.csv`, `benchmark_comparison_report.md`, `chart_08_multi_architecture_comparison.png`, `chart_09_norm_fct_cdf_comparison.png`.

---

## 6. 5 Kịch bản Chịu tải Khắc nghiệt (WP08 Stress Scenarios)

Xem danh mục kịch bản: `python3 evaluate/run_stress_scenarios.py --mode dry-run`.

1. **S1 — Saturation & ECMP Hash Collision Sweep**: Tăng tải trong `traffic_config.json` (30% $\to$ 95% bisection) để đo điểm gãy Jain's Index và đuôi Mice FCT (`P95/P99`).
2. **S2 — Non-Stationary Workload Drift**: Bật `--online-finetune` (Pha 2a), đổi đặc trưng tải giữa phiên và theo dõi sự phục hồi trên `chart_12_online_finetune_convergence.png`.
3. **S3 — Asymmetric Link Failure & Convergence (`0ms PortStatus`)**: Ngắt liên kết Aggregation–Core lúc `t = 30s` và khôi phục lúc `t = 60s`:
   ```bash
   sleep 30 && sudo ip link set dev ag1-eth1 down && sleep 30 && sudo ip link set dev ag1-eth1 up
   ```
4. **S4 — Many-to-One TCP Incast Microburst**: Chạy `microburst_generator.py --mode incast --target h1_1`; kiểm tra `chart_11` (`packets_reordered`) và Mice P99 FCT.
5. **S5 — Control Plane & AI Server Scalability**:
   ```bash
   python3 evaluate/run_stress_scenarios.py --mode ai-stress --num-requests 500
   ```

---

## 7. Ngưỡng Nghiệm thu Tham chiếu (Acceptance Gates)

| Thành phần                      | Chỉ số Nghiệm thu                                                         | Ngưỡng Mục tiêu                                                                              |
| ------------------------------- | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| **Stage 2 Byte Gate**           | Loại bỏ luồng Chuột/nhiễu chết trước khi Steer                            | Chỉ Steer khi `total_bytes >= 49,152 B` (48KB) AND `delta_bytes > 0` AND chưa thấy `FIN/RST` |
| **NFV Proxy (WP07)**            | Bảo toàn MTU & TCP Checksum + Khử OOO                                     | Strip 802.1Q byte-identical; `packets_reordered > 0` & Goodput tăng so với No-Proxy          |
| **GAT+PPO 6D (WP06)**           | Đồ thị 6D (`util, cap, drop, err, queue, ecn`) + End-to-End disjoint Core | Vượt trội ECMP về Jain's Index & Drop Rate; `dt_gat_ppo < 2.5 ms`                            |
| **Online Fine-Tuning (Pha 2a)** | Bất đồng bộ + Delay Guard `>= 150ms` + EMA Best-on-Disk                   | Không gây ZMQ timeout (`< 50ms`), sinh `online_finetuned_gat_ppo.pt` & `chart_12`            |
| **Hybrid Telemetry**            | 3 tầng (ZMQ `100ms` + `PortStatus 0ms` + `tc qdisc` + `eBPF 10ms`)        | Zero-Lock RCU swap `< 0.1 µs`; fallback REST cho baseline                                    |
| **Time-to-Steer (WP12)**        | Chuỗi phản ứng 11 giai đoạn (`T0..T11`)                                   | Hoàn tất đo `stage1_ms..stage11_ms` & Barrier ACK trong `time_to_steer_11_stages.csv`        |
