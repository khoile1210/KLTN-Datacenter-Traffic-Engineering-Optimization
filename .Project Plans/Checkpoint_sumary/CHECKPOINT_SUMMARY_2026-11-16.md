# TỔNG KẾT CHECKPOINT TOÀN DỰ ÁN (2026-11-16)
**Đề tài:** Hệ thống Định tuyến Thông minh và Phân loại Lưu lượng Sớm trên Mạng SDN Data Center (Early Flow Classification & GAT-PPO Multipath Routing with In-Network NFV Proxy)  
**Trạng thái hiện tại:** Đã chốt hạ tầng mô phỏng Baseline ECMP + hoàn tất Early Classifier (`16ms 13f LightGBM`), chuẩn bị bước vào **Giai đoạn Thực thi Closed-Loop (Sửa Gated Steering + WP12 TTS + WP07 `nfv_proxy` + WP06 `GAT+PPO` + WP08 Benchmark)**.

---

## 1. Tổng quan Kiến trúc 3 Tầng & Tiến độ 12 Work Packages (WP01 – WP12)

Hệ thống được thiết kế theo kiến trúc 3 mặt phẳng tách biệt giao tiếp qua ZeroMQ (`5555/6655`) và OpenFlow 1.3 (`6633/6653`):

```mermaid
flowchart LR
    subgraph DataPlane["1. Data Plane (Containernet + OVS)"]
        H["32 Hosts + inet\n(15/20/40 Mbps, ECN)"] --> SW["14 OVS Switches\n(2 Core, 4 Agg, 8 Access)"]
        SW <-->|"In-port Split\n(proxy-int)"| NFV["WP07: NFV Proxy\n(Flowcell Slicer/Reassembler)"]
    end

    subgraph ControlPlane["2. SDN Control Plane (Ryu + Management Plane)"]
        CTL["controller.py\n(Bi-flow, ECMP, Cut-Through,\nTwo-Stage Gated Steering)"]
        MP["management_plane.py\n(Telemetries, eBPF, Graph State)"]
        ECMP["controller_ecmp_baseline.py\n(Pure Static ECMP Backup)"]
    end

    subgraph AIPlane["3. AI & Intelligence Plane (ZeroMQ Bridge)"]
        CLF["WP05: Early Classifier\nLightGBM 16ms 13f (tau*=0.40)"]
        RL["WP06: GAT + PPO Router\n(2-Stage Sim-to-Real)"]
    end

    SW <-->|"OpenFlow 1.3"| CTL
    CTL -->|"TCP :6654 Telemetry"| MP
    MP -->|"ZMQ REQ :5555"| CLF
    CLF -->|"P(Elephant) >= 0.40"| RL
    RL -->|"ZMQ PUSH :6655\nSteer Command"| CTL
```

### Bảng Trạng thái 12 Work Packages (`.Project Plans/Updated_Plan/`)

| WP | Tên Work Package | Trạng thái | Thành phần / File chính | Ghi chú kiểm chứng |
| :--- | :--- | :---: | :--- | :--- |
| **WP01** | Data Plane Topology (Clos 14 switches) | **Done** | [spine_leaf_topo.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/spine_leaf_topo.py), [topology_config.json](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/topology_config.json) | 2 Core (`c1..c2`), 4 Agg (`ag1..ag4`), 8 Access (`a1..a8`), 32 hosts + `inet`, `tcam_capacity_rules=1000`, `proxy-int` sẵn sàng trên `a1..a8`. |
| **WP02** | SDN Control Plane & ECMP Baseline | **Done (cần patch Gated)** | [controller.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py), [controller_ecmp_baseline.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller_ecmp_baseline.py) | Backup Pure ECMP sạch (1,896 dòng, 0 lỗi cú pháp). `controller.py` có bug đóng băng `flow_total_bytes` ở 8ms cần vá trước khi chạy Closed-loop. |
| **WP03** | Unified Traffic Simulation Engine | **Done** | [traffic_generator.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/traffic_generator.py), [dcn_flow_engine.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/dcn_flow_engine.py), [traffic_config.json](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/traffic_config.json) | Khớp phân phối SIGCOMM 2015 (KS-test), ECN `marking_threshold_k_bytes=30000`, `tail_stats_delay_sec=0.008` (mốc ~16ms). |
| **WP04** | Deep Telemetry, eBPF & Management Plane | **Done (cần patch `edge_index`)** | [management_plane.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py), [ebpf_telemetry.c](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/ebpf_telemetry.c) | Ghi nhận ~73k flows/run sạch. `update_graph_state()` đang sinh `edge_index` giả tuần tự `idx -> idx+1`, cần sửa theo `topology_config.json`. |
| **WP05** | AI Early Flow Classifier | **Done (Đã chốt Model)** | [best_classifier.pkl](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/classifier/models/best_classifier.pkl), [preprocess.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/classifier/preprocess.py) | Chốt **`LightGBM 16ms 13f`** (`optimal_threshold_ = 0.40`, `classes_ = [0, 1, 2]`, `0 = Elephant`). |
| **WP09** | Data Normalization & Feature Engineering | **Done** | [standardize_dataset_v2.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/standardize_dataset_v2.py), [README.md](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/classifier/parameters/README.md) | Định nghĩa 3 lớp: `0=Elephant (>=64KB & dur>20ms)`, `1=Med/Burst (16–64KB hoặc dur<=20ms)`, `2=Small (<16KB)`. |
| **WP11** | Inter-Plane ZMQ Distributed AI Bridge | **Done (chờ bật `enable=true`)** | [ai_inference_server.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/ai_inference_server.py), [management_plane.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py) | ZMQ REQ/REP (`:5555`) & PUSH/PULL (`:6655`) đã có khung giao tiếp; hiện `ai_plane_bridge.enable=false` và `STAGE2_CATCHUP` cần đồng bộ. |
| **WP12** | Time-to-Steer (TTS) 11-Stage Breakdown | **Chưa code** | [12_TIME_TO_STEER_11_STAGE_TELEMETRY_BREAKDOWN_PLAN.md](file:///c:/Users/USER/Desktop/SDN%20KLTN/.Project%20Plans/Updated_Plan/12_TIME_TO_STEER_11_STAGE_TELEMETRY_BREAKDOWN_PLAN.md) | Chưa có `OFPBarrierRequest` (`t7/t8/t9`) và `chart_10_time_to_steer_11_stage_breakdown.png`. |
| **WP07** | In-Network NFV Proxy & Flowcell Reassembly | **Chưa code (chỉ có README)** | [nfv_proxy/README.md](file:///c:/Users/USER/Desktop/SDN%20KLTN/nfv_proxy/README.md) | Rủi ro **Blackhole 100%** nếu bật Closed-loop khi `proxy-int` tồn tại mà chưa chạy daemon NFV Proxy. |
| **WP06** | Intelligent Routing (GAT + PPO DRL) | **Chưa code (đang dùng stub `1/u`)** | [ai_inference_server.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/ai_inference_server.py#L223), [ml_engine/routing/README.md](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/routing/README.md) | Stub đang chia tải heuristic `1/u`. Cần cài `gymnasium` (hoặc thuần PyTorch) + xây Gym Env & GAT+PPO. |
| **WP08** | Performance Evaluation & Benchmark | **Chưa hoàn thiện** | [visualize_all_results.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/visualize_all_results.py), [evaluate/README.md](file:///c:/Users/USER/Desktop/SDN%20KLTN/evaluate/README.md) | Mới có biểu đồ `01–07` (còn theo nhãn nhị phân 8ms cũ). Thiếu kịch bản so sánh ECMP vs Heuristic vs GAT+PPO vs NFV Proxy. |
| **WP10** | Scientific Terminology & Reference Manual | **Done** | [10_SCIENTIFIC_TERMINOLOGY_AND_REFERENCE_MANUAL.md](file:///c:/Users/USER/Desktop/SDN%20KLTN/.Project%20Plans/Updated_Plan/10_SCIENTIFIC_TERMINOLOGY_AND_REFERENCE_MANUAL.md) | Chuẩn hóa thuật ngữ luận văn (`Flowcell`, `Two-Stage Gated Steering`, `Dual-Scale`). |

---

## 2. Lịch sử Tiến hóa & Kết quả Thực nghiệm Early Classifier (Đã Chốt Model)

### 2.1. Dữ liệu Thu thập Chính (Verified)
* **Mốc Dual-Scale 23ms (`8ms + 15ms`):** [results/2026-11-13_14-10](file:///c:/Users/USER/Desktop/SDN%20KLTN/results/2026-11-13_14-10) — `73,136` flows hoàn chỉnh (`early_8ms_labeled_dataset.csv` & `completed_flows_dataset.csv`), `280` microburst ground truth, `2,111,330` bản ghi hàng đợi ECN.
* **Mốc Dual-Scale 16ms (`8ms + 8ms`):**
  * Run 1 (`2026-11-14_19-00`): `73,136` flows.
  * Run 2 (`2026-11-15_00-32`, dùng cho benchmark chốt): `72,947` dòng trong `early_8ms_labeled_dataset.csv` (`N_test = 14,590` mẫu kiểm thử gồm `2,489` Elephant / `1,736` Med-Burst / `10,365` Small).

### 2.2. So sánh Hiệu năng Batch 23ms vs Batch 16ms

Nguồn đối chiếu: [23ms Summary](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/classifier/results/batch_2026-11-15_03-34-56/summary_master_report.md) và [16ms Summary](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/classifier/results/batch_2026-11-15_03-35-16/summary_master_report.md).

| Cửa sổ quan sát | Profile / Model | `tau*` | Elephant Recall | Elephant Precision | Macro ROC-AUC | Mean Inference Latency | Trạng thái |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **23ms (`8+15ms`)** | `tiered_3class` (`25f` LGBM) | `0.40` | `94.81%` | `82.00%` | `0.9914` | `3840.91 µs` | Pareto 23ms |
| **23ms (`8+15ms`)** | `tiered_3class_13f` (`13f` LGBM) | `0.50` | `84.23%` | `85.59%` | `0.9913` | `3370.68 µs` | Pareto 23ms |
| **16ms (`8+8ms`)** | `tiered_3class` (`25f` LGBM) | `0.44` | `90.00%` | `81.57%` | `0.9894` | `4429.40 µs` | — |
| **16ms (`8+8ms`)** | `tiered_3class_15f` (`15f` LGBM) | `0.46` | `88.67%` | `82.08%` | `0.9896` | `4142.40 µs` | — |
| **16ms (`8+8ms`)** | **`tiered_3class_13f` (`13f` LGBM) [CHỐT]** | **`0.40`** | **`94.13%`** | **`80.77%`** | **`0.9896`** | **`3851.65 µs`** | **★ Pareto Champion** |
| **16ms (`8+8ms`)** | `tiered_3class_13f` (`13f` XGBoost) | `0.40` | `93.85%` | `79.95%` | `0.9895` | `6202.16 µs` | Chậm hơn 1.6x |

### 2.3. Chi tiết Model Đã Chốt (`LightGBM 16ms 13f`)
Theo [evaluation_summary_report.md](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/classifier/results/batch_2026-11-15_03-35-16/03_tiered_3class_13f/evaluation_summary_report.md) và kiểm tra trực tiếp `best_classifier.pkl`:
* **Chỉ số toàn cục:** `Elephant F1 = 86.94%`, `Elephant PR-AUC = 0.9335`, `Overall Accuracy = 95.06%`, `Balanced Accuracy = 87.37%`, `Macro F1 = 87.91%`, `Weighted F1 = 94.93%`, `Small Mice Precision = 99.95%`.
* **Phân tích Confusion Matrix (`N_test = 14,590`):**
  * Nhận diện đúng **`2,343 / 2,489` (`94.13%`)** luồng Elephant thật (`145` bị gán sang Med/Burst, chỉ `1` luồng rơi sang Small).
  * Chỉ **`10 / 10,365` (`0.10%`)** luồng Small Mice bị nhận nhầm thành Elephant.
  * **`548 / 1,736` (`31.57%`)** luồng Med/Burst bị nhận nhầm thành Elephant ở mốc 16ms (đây chính là lý do **bắt buộc giữ Two-Stage Gated Steering** ở Control Plane để lọc sạch 548 ca FP này trước khi chạm vào Switch/NFV Proxy).
* **Lý do chọn `16ms 13f LightGBM` thay vì `23ms`:** Tiết kiệm thêm `7ms` trong ngân sách *Flow Completion Time (FCT)* cho luồng dài, đạt Recall `94.13%` (gần ngang `25f` của `23ms` là `94.81%`), chỉ cần `13` đặc trưng gọn nhẹ nhất, `tail_stats_delay_sec` đã được cập nhật từ `0.015 -> 0.008` trong [traffic_config.json](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/traffic_config.json#L94-L100).
* **Danh sách 13 Feature & Tỉ trọng Feature Importance ([feature_importance_comparison.csv](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/classifier/results/batch_2026-11-15_03-35-16/03_tiered_3class_13f/feature_importance_comparison.csv)):**
  1. `tot_obs_bytes` (`LGB 69.39% / XGB 36.74%`)
  2. `fin_rst_seen` (`LGB 9.90% / XGB 29.64%`)
  3. `tail_byte_rate` (`LGB 5.27% / XGB 7.55%`)
  4. `tot_obs_pkts` (`LGB 3.86% / XGB 3.32%`)
  5. `smeansz` (`LGB 2.53% / XGB 3.22%`)
  6. `non_mss_data_pkts` (`LGB 2.47% / XGB 3.00%`)
  7. `delta_bytes_tail` (`LGB 1.86% / XGB 2.46%`)
  8. `dur` (`LGB 1.14% / XGB 0.98%`)
  9. `delta_pkts_tail` (`LGB 1.09% / XGB 1.63%`)
  10. `tail_vs_early_ratio` (`LGB 0.97% / XGB 2.29%`)
  11. `tail_pkt_rate` (`LGB 0.93% / XGB 1.98%`)
  12. `tail_finished_early` (`LGB 0.40% / XGB 5.71%`)
  13. `Spkts` (`LGB 0.19% / XGB 1.48%`)

---

## 3. Giải đáp 4 Câu hỏi Kỹ thuật & Danh mục Lỗi / Lệch Đồng bộ Hiện tại

### 3.1. Kết luận nhanh cho 4 Thắc mắc của Người dùng

1. **Lỗi `flow_total_bytes` đóng băng ở 8ms có hỏng dữ liệu đã thu thập không?**  
   **KHÔNG HỀ ẢNH HƯỞNG.** Dataset thu thập vừa qua (`2026-11-14_19-00`, `2026-11-15_00-32`) chạy ở chế độ Open-loop (`ai_plane_bridge.enable = false`). Telemetry gửi sang `management_plane.py` qua `:6654` lấy byte trực tiếp từ biến cục bộ `sbytes_23 + dbytes_23` trong `_apply_tail_stats_and_emit` ([controller.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py#L1324-L1356)), hoàn toàn không đọc `self.flow_total_bytes`. Tuy nhiên, nếu bật `enable = true` (Closed-loop), lỗi này khiến mọi candidate `< 32KB` ở 8ms bị kẹt vĩnh viễn trong `self.elephant_candidates`.

2. **Chế độ Gated Steering (không chuyển ngay mà đợi đủ điều kiện để tránh lãng phí tài nguyên cho dự đoán sai) đang hoạt động thế nào?**  
   Triết lý hoàn toàn đúng và khớp với thiết kế **Two-Stage Gated Steering**:
   * **Stage 1 (`16ms`):** AI Server chấm `P(Elephant) >= 0.40` -> Controller **chưa nạp FlowMod**, chỉ ghi nhận mềm vào `self.elephant_candidates` (cost = `0` TCAM, `0` tải Proxy).
   * **Stage 2 (Gate check ở các chu kỳ đo sau):** Chỉ khi xác nhận tổng byte thực tế vượt cổng (`32KB` hiện tại, **Opus đề xuất nâng lên `48KB` hoặc giữ `32KB` kèm điều kiện `delta_bytes > 0`** để lọc nốt nhóm Med/Burst 16–64KB đã ngừng truyền), Controller mới kích hoạt chuyển hướng.
   * **Lệch đồng bộ cần sửa:** [traffic_config.json](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/traffic_config.json#L101-L108) đang ghi `"stage1_candidate_prob_threshold": 0.5` trong khi `best_classifier.pkl` tối ưu ở `0.40`. Đồng thời `controller.py` chưa cập nhật `self.flow_total_bytes[f_key]` ở nhịp 16ms và chưa nối trigger promote sau nhịp 16ms.

3. **`edge_index` giả tuần tự trong `update_graph_state()` có ảnh hưởng Model hay vận hành không?**  
   * **Với `16ms 13f LightGBM` & Thu thập Dataset:** **KHÔNG ẢNH HƯỞNG (0%)**, vì Classifier là mô hình dữ liệu bảng (13 đặc trưng luồng), không đọc đồ thị.
   * **Với Heuristic hiện tại:** Không bị crash (AI Server đang dùng `1/u` trên tensor cạnh thô), nhưng **SẼ LÀM SAI LỆCH HOÀN TOÀN `GAT+PPO`** khi triển khai WP06 vì cơ chế Attention của GAT lan truyền đặc trưng qua các cạnh sai tô-pô Clos 14 switch (`idx -> idx+1` thay vì `Core <-> Agg <-> Access`).

4. **Chiến lược hoàn thiện `nfv_proxy` trước rồi mới chạy hệ thống train `GAT+PPO` + vận hành thực tế?**  
   * **Khẳng định hướng đi đúng về mặt datapath:** Hiện tại `spine_leaf_topo.py` đã gắn cổng `proxy-int` trên cả 8 Access switch, và `steer_elephant_flow()` trong `controller.py` ép chuyển hướng toàn bộ Elephant được promote vào `proxy-int`. Nếu chưa có daemon `nfv_proxy`, **100% lưu lượng Elephant bị bẻ lái sẽ rơi vào hố đen (Blackhole)**. Do đó **bắt buộc phải xong `nfv_proxy` (hoặc có cờ bypass an toàn) trước khi bật AI Steering**.
   * **Cảnh báo hiệu năng khi train RL thuần online trên Mininet:** Theo tính toán của Argon & Opus, mỗi step tương tác thực trên Mininet mất `~1.5 – 2s`; nếu train `30,000 – 50,000` steps thuần trên Mininet sẽ mất **`16+ giờ`** chạy liên tục và rất dễ rớt OVS/Containernet. Giải pháp chuẩn là **2-Stage Sim-to-Real**: Pre-train trên Gym Environment mô phỏng tô-pô 14 switch (`~3–15 phút`) để ra `best_gat_ppo_policy.pt`, sau đó nạp lên hệ thống Mininet có sẵn `nfv_proxy` để **vừa vận hành thực tế (Zero Cold-Start Drop) vừa Online Fine-Tuning** theo phản hồi hàng đợi OVS/ECN thật.

### 3.2. Danh sách Lỗi & Điểm Mất Đồng Bộ Cần Vá Ngay

| STT | Vị trí | Mô tả vấn đề | Mức độ |
| :---: | :--- | :--- | :---: |
| 1 | [controller.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py#L1324-L1356), [L1512-1534](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py#L1512-L1534), [L2050-2120](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py#L2050-L2120) | `self.flow_total_bytes[f_key]` chỉ ghi lúc 8ms, không cập nhật ở 16ms (`_apply_tail_stats_and_emit`) và không tái kiểm tra promotion `elephant_candidates` -> Gate Stage 2 bị kẹt vĩnh viễn khi Closed-loop. | **Critical** |
| 2 | [controller.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py#L2011-L2036) | `steer_elephant_flow()` chuyển vào `proxy-int`, nhưng `nfv_proxy/` chưa có code daemon -> **Blackhole 100%** khi `ai_plane_bridge.enable = true`. | **Critical** |
| 3 | [controller.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py#L189), [L225](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py#L225) | Giá trị fallback hardcoded `0.015` (cần đồng bộ thành `0.008` khớp `traffic_config.json`). | **Medium** |
| 4 | [traffic_config.json](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/traffic_config.json#L101-L108) | `stage1_candidate_prob_threshold` đang là `0.5` thay vì `0.40` (`optimal_threshold_` của LightGBM 13f); cân nhắc nâng `stage2_byte_gate_threshold_bytes` hoặc bổ sung kiểm tra `delta_bytes > 0`. | **High** |
| 5 | [management_plane.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py#L1141-L1152) | `update_graph_state()` xây `edge_index` tuần tự giả (`idx -> idx+1`) thay vì tô-pô Clos 14 switch thật từ `topology_config.json`. | **High (cho WP06)** |
| 6 | [management_plane.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py#L1848-L1854), [L2388](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py#L2388) | `generate_run_manifest` ghi thiếu điều kiện `"0 = Elephant"` và `"> 20ms"`; hàm `enqueue_stage2_catchup` vẫn phát chuỗi `"STAGE2_CATCHUP_INFER_REQ"`. | **Low/Medium** |
| 7 | [visualize_all_results.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/visualize_all_results.py#L1030-L1148) | Hàm vẽ vẫn lọc theo nhãn nhị phân `label == 0 / 1` mốc 8ms cũ và chưa có biểu đồ `chart_10` TTS 11 giai đoạn. | **Medium** |
| 8 | Môi trường Python cục bộ | Kiểm tra môi trường máy host: đã có `torch`, `lightgbm`, `xgboost`, `sklearn`, `networkx`; chưa có `torch_geometric`, `gymnasium`, `zmq`, `scapy`. | **Lưu ý cài đặt** |

---

## 4. Đúc kết Thiết kế Chuyên sâu từ Argon (SDN Architect) & Opus (System Critic)

Hai chuyên gia phản biện thống nhất 4 trụ cột thiết kế bắt buộc để hệ thống chạy ổn định thực chiến trên Containernet/OVS:

1. **Giao thoa An toàn giữa Mid-Flow Gated Steering (`32KB–48KB`) và `nfv_proxy` (`proxy-int`):**
   * **Chống Loop OpenFlow Table 0 (Argon):** Tách rule theo **`in_port`**:
     * `Priority 1000`: Match `in_port = host_port` + 5-tuple TCP -> `output:proxy-int`.
     * `Priority 1010`: Match `in_port = proxy_port` (+ VLAN/DSCP/ToS tag chọn Uplink `c1`/`c2` từ GAT+PPO) -> `output:selected_uplink_port`. Nhờ khác `in_port`, gói từ Proxy bơm ra **không bao giờ vòng ngược lại Proxy**.
   * **Bảo toàn TCP In-Order & Checksum qua Flowcell (Argon + Opus):**
     * Giai đoạn `0 – Gate (32KB/48KB)` đi thẳng ECMP nhanh tự nhiên để đạt 0ms cold-start.
     * Khi vượt Gate (cộng thêm điều kiện **luồng còn sống `delta_bytes > 0`** và chưa thấy `FIN/RST`), Ingress Proxy cắt các gói sau thành **Flowcell kích thước lớn (`32KB–64KB` burst-level hoặc `1–2 MSS` kèm header 8-byte `FlowID, CellSeq, Flags`)**, **không đụng sửa IP/TCP header/checksum bên trong** để giảm tải CPU userspace.
     * **Egress Reassembler** dùng `Reorder Buffer` ngắn (timeout `~2ms`) để nhả gói đúng tuần tự cho Host đích, tránh kích hoạt TCP DupACK và tụt CWND.
     * **Hiệu năng Python Userspace (Opus + Argon):** Chỉ chuyển luồng Elephant đã qua Gate (chiếm ~8–17% số luồng nhưng mang phần lớn bytes), dùng `AF_PACKET / SOCK_RAW` (hoặc batch `recvmmsg/sendmmsg` trên Linux), xử lý `< 15 µs/pkt` để thông lượng qua Proxy vượt thoải mái mốc link `15–20 Mbps` trong `topology_config.json`.

2. **Tinh chỉnh Two-Stage Gate (Opus):**
   * Đề xuất nâng hoặc thử nghiệm A/B `stage2_byte_gate_threshold_bytes` từ `32KB (32768)` lên `48KB (49152)` (hoặc giữ `32KB` kèm check `delta_bytes_tail > 0` sau khi nhận tín hiệu AI) nhằm cắt sâu thêm nhóm False Positive Med/Burst (`548` luồng 16–64KB) mà vẫn kịp điều hướng luồng voi thực (`>= 64KB`).

3. **Kiến trúc `GAT + PPO` Thuần PyTorch & Sim-to-Real 2 Pha (Argon + Opus):**
   * **Không phụ thuộc bắt buộc vào `torch_geometric` C++ extensions** (hiện môi trường chưa cài `torch_geometric`): Viết lớp **Graph Attention Network (GAT)** trực tiếp bằng **pure PyTorch** trên đồ thị tĩnh 14 switch Clos (`edge_index` 32 cạnh có hướng từ `topology_config.json`), dễ triển khai và debug cả trong Containernet lẫn Windows.
   * **Lộ trình 2 Pha:**
     * *Pha 1 (Offline Pre-training):* Xây `DCNGymEnv` mô phỏng tô-pô 14 switch + phân phối SIGCOMM 2015 + hàng đợi `15/20 Mbps` -> train PPO đạt hội tụ (`30k–50k steps` trong `~3–15 phút`).
     * *Pha 2 (Online Fine-Tuning & Live Steering):* Nạp `best_gat_ppo_policy.pt` vào `ai_inference_server.py`, chạy thực tế cùng `nfv_proxy` trên Mininet để tinh chỉnh trọng số dựa trên reward đo từ ECN/Link Utilization thật (`-w1*max_link_util - w2*ecn_rate - w3*reorder_penalty`).

4. **Hoàn thiện Baseline Đối chứng & Đo lường WP12/WP08:**
   * Dùng [controller_ecmp_baseline.py](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller_ecmp_baseline.py) làm đường cơ sở ECMP chuẩn (`Zero AI interference`).
   * Gắn `OFPBarrierRequest` (`t7, t8, t9`) để đo đủ 11 giai đoạn **Time-to-Steer (TTS)** phục vụ biểu đồ `chart_10` và phần biện luận học thuật.

---

## 5. Lộ trình Thực thi Chi tiết (Chờ Duyệt Trước Khi Chỉnh Sửa Code)

| Phase | Mục tiêu | Công việc trọng tâm | Tiêu chí Nghiệm thu (Definition of Done) |
| :---: | :--- | :--- | :--- |
| **Phase 1** | Vá Datapath, Đồng bộ Gate & Chuẩn bị `WP12` | 1. Fix `self.flow_total_bytes` cập nhật ở 16ms & thêm vòng kiểm tra promote candidate + điều kiện còn sống (`delta_bytes > 0`) trong `controller.py`.<br>2. Đồng bộ `stage1_candidate_prob_threshold = 0.40` (`traffic_config.json`), fallback `0.008`, `generate_run_manifest` & `STAGE2_CATCHUP` (`management_plane.py`).<br>3. Sửa `update_graph_state()` xây dựng `edge_index` thật của 14 switch Clos từ `topology_config.json`.<br>4. Gắn đo 11 mốc thời gian `TTS` + `OFPBarrierRequest` (`WP12`) và cập nhật `visualize_all_results.py`. | - Unit test kiểm tra candidate `<32KB` ở 8ms vẫn promote đúng khi vượt Gate.<br>- Vector `edge_index` khớp đúng đồ thị 14 switch / 32 cạnh có hướng.<br>- Log TTS xuất đủ `t0..t10`. |
| **Phase 2** | Hoàn thiện `WP07` (`nfv_proxy/`) & Rule Chống Loop | 1. Xây dựng `nfv_proxy/proxy_daemon.py` (`AF_PACKET`, Flowcell Header `8B`, Ingress Slicer theo nhãn Uplink, Egress Reorder Buffer timeout `2ms`, giữ nguyên TCP checksum).<br>2. Bổ sung rule `Priority 1010` (`in_port=proxy-int`) + logic chọn path tag trong `controller.py`, tích hợp khởi động daemon vào `spine_leaf_topo.py`.<br>3. Kiểm thử bằng `iperf3` & capture Wireshark/tshark: verify 0 loop, 0 checksum error, 0 TCP DupACK bùng phát khi cắt ngang kết nối tại `32KB/48KB`. | - Truyền `iperf3` file/stream qua `proxy-int` đạt băng thông sát ngưỡng link (`15/20 Mbps`), không drop/loop.<br>- Chế độ ECMP + Gated Steering qua `proxy-int` chạy ổn định ít nhất 100 luồng liên tiếp. |
| **Phase 3** | Xây & Huấn luyện `WP06` (`ml_engine/routing/` GAT+PPO) | 1. Xây `DCNGymEnv` (`ml_engine/routing/dcn_env.py`) khớp tô-pô & link capacity `topology_config.json`.<br>2. Cài đặt **GAT + PPO Actor-Critic** bằng pure PyTorch (`gat_ppo_agent.py`), hàm reward cân bằng `max_util`, `ecn_marking`, `path_imbalance`.<br>3. **Pha 1 Pre-train:** Chạy offline training (`30k–50k` steps) -> lưu `best_gat_ppo_policy.pt`.<br>4. **Pha 2 Online Closed-Loop:** Tích hợp vào `ai_inference_server.py` (thay thế stub `1/u`), bật `ai_plane_bridge.enable = true` chạy thực tế cùng `nfv_proxy` trên Mininet để online fine-tune. | - Đường cong Reward PPO hội tụ ổn định ở Pha 1.<br>- Inference GAT+PPO `< 2 ms`/request.<br>- Chạy thực tế Closed-loop trên Containernet không crash, `link_utilization` cân bằng hơn ECMP. |
| **Phase 4** | Thực nghiệm Benchmark `WP08` & Hoàn thiện Tài liệu KLTN | 1. Chạy so sánh đối chứng tối thiểu 4 cấu hình trên cùng seed traffic (`SIGCOMM 2015` + Microburst):<br>   - **(A)** `controller_ecmp_baseline.py` (Pure ECMP)<br>   - **(B)** Early Classifier + Heuristic (`1/u`)<br>   - **(C)** Early Classifier + GAT-PPO (không Flowcell)<br>   - **(D)** Full System: `16ms 13f LightGBM` + `Gated Steering` + `GAT-PPO` + `nfv_proxy`<br>2. Vẽ bộ biểu đồ `01–10` (FCT của Elephant/Mice, `p99` tail latency, Link Utilization variance, ECN rate, TCAM rules saved bởi Gate, 11-Stage TTS breakdown).<br>3. Xuất bảng số liệu & viết báo cáo tổng kết vào `.Report/` / KLTN. | - Có đầy đủ CSV + biểu đồ định lượng chứng minh hệ thống đầy đủ (D) cải thiện rõ rệt FCT tail & nghẽn ECN so với ECMP (A) và bảo vệ được TCAM nhờ Gated Steering. |
