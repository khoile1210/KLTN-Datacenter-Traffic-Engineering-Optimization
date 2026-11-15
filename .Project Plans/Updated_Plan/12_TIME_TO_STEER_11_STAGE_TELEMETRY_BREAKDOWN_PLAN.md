# KẾ HOẠCH CHI TIẾT: GIẢI PHẪU 12 MỐC THỜI GIAN & 11 GIAI ĐOẠN VI MÔ CỦA TIME-TO-STEER
## (12-TIMESTAMP & 11-MICRO-STAGE TIME-TO-STEER TELEMETRY BREAKDOWN PLAN)

> **Mã chuyên đề:** `PLAN-WP12-TIME-TO-STEER-11-STAGE`  
> **Thuộc dự án:** Nghiên cứu Tối ưu hóa Kỹ thuật Lưu lượng trong Mạng DCN Dựa trên SDN và AI (SDN-AI DCN)  
> **Trạng thái thực tế:** **THIẾT KẾ CHI TIẾT SẴN SÀNG THỰC THI (IMPLEMENTATION-READY BLUEPRINT)**  
> **Các tệp mã nguồn liên quan:** [`controller/controller.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py), [`controller/management_plane.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py), [`controller/visualize_all_results.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/visualize_all_results.py), `ml_engine/ai_inference_server.py`  
> **Tệp dữ liệu đầu ra:** `results/<timestamp>/time_to_steer_breakdown.csv`  
> **Ngày cập nhật:** 2026-11-04  

---

## 1. MỤC TIÊU KHOA HỌC & NGUYÊN LÝ ĐO ĐẠC KHÔNG LỆCH ĐỒNG HỒ

### 1.1. Bài toán Đo đạc Toàn trình (End-to-End Micro-Stage Latency Breakdown)
Trong hệ thống điều phối lưu lượng đóng **SDN-AI Closed-Loop**, chỉ số **Time-to-Steer (TTS)** phản ánh tổng thời gian kể từ lúc gói tin đầu tiên của một Luồng Voi chạm vào cổng Switch Access (`T0`) cho đến khi Switch OVS hoàn tất nạp luật bẻ lái ưu tiên cao (`Priority = 1000`) vào bảng phần cứng TCAM và gửi xác nhận `EventOFPBarrierReply` (`T11`).

Để có cái nhìn trực quan, chi tiết đến từng mắt xích nhỏ nhất mà **không gộp chung bất kỳ bước nào**, hệ thống phân rã toàn bộ vòng đời Time-to-Steer thành **12 mốc thời gian (`T0` $\rightarrow$ `T11`)** tương ứng với **11 giai đoạn vi mô liên tiếp ($\Delta t_1 \rightarrow \Delta t_{11}$)**.

### 1.2. Nguyên lý Kết hợp "Đồng hồ Bấm giờ Máy B (`time.perf_counter()`)" và "Công thức Đối xứng Chia đôi Đường truyền"
Khi **Máy A (Máy ảo GCP chạy mạng)** và **Máy B (Máy chạy AI)** là 2 máy vật lý/máy ảo khác nhau, đồng hồ hệ thống (`wall-clock`) của 2 máy luôn có độ lệch nhất định. Để **không cần cài đặt giao thức đồng bộ NTP $\theta$ phức tạp** nhưng vẫn thu được chính xác cả **12 mốc `T0` $\rightarrow$ `T11`** và **11 khoảng thời gian $\Delta t_1 \rightarrow \Delta t_{11}$**:

1. **Tại Máy A (Đồng hồ chuẩn duy nhất):**
   - Bấm trực tiếp 7 mốc đầu trước khi gửi sang Máy B: **`T0, T1, T2, T3, T4, T5, T6`**.
   - Bấm trực tiếp 2 mốc cuối khi nhận kết quả điều hướng về từ Máy B và khi Switch báo hoàn tất nạp luật: **`T10, T11`**.
   - Đính kèm "bì thư" `[T0, T1, T2, T3, T4, T5, T6]` đi theo gói tin yêu cầu sang Máy B.

2. **Tại Máy B (Chỉ dùng đồng hồ bấm giờ nội bộ `time.perf_counter()`):**
   - Không dùng giờ hệ thống của Máy B. Thay vào đó, Máy B bấm giờ độ chính xác nano-giây cho đúng **2 bước xử lý nội bộ của AI**:
     * **`dt_cls`** ($\Delta t_8$): Thời gian chạy bộ phân loại Luồng Voi (**XGBoost / LightGBM**).
     * **`dt_gat_ppo`** ($\Delta t_9$): Thời gian chạy mô hình định tuyến đa đường (**GAT + PPO**).
   - Tổng thời gian chạy AI trên Máy B là:
     $$\text{dt\_ai} = \text{dt\_cls} + \text{dt\_gat\_ppo}$$
   - Máy B gửi quyết định điều hướng kèm 2 con số `(dt_cls, dt_gat_ppo)` và nguyên vẹn bì thư `[T0..T6]` quay về Máy A.

3. **Tại Máy A (Suy ra toàn bộ `T7, T8, T9` và 11 giai đoạn bằng Công thức Đối xứng):**
   - Tổng thời gian từ lúc gói tin rời Máy A (`T6`) đến lúc lệnh điều hướng về tới Máy A (`T10`) là $T_{10} - T_6$.
   - Trừ đi thời gian AI tính toán $\text{dt\_ai}$ và chia đôi đều cho chiều đi ($\text{A} \rightarrow \text{B}$) và chiều về ($\text{B} \rightarrow \text{A}$):
     $$\Delta t_{\text{chiều\_đi (A}\to\text{B)}} = \Delta t_{\text{chiều\_về (B}\to\text{A)}} = \frac{(T_{10} - T_6) - (\text{dt\_cls} + \text{dt\_gat\_ppo})}{2}$$
   - Từ đó, 3 mốc thời gian trung gian **`T7, T8, T9`** được khôi phục nối tiếp trên cùng trục thời gian của Máy A:
     * **`T7` (Lúc gói tin chạm Máy B & bắt đầu phân loại Voi):**
       $$T_7 = T_6 + \Delta t_{\text{chiều\_đi (A}\to\text{B)}}$$
     * **`T8` (Lúc phân loại Voi xong & bắt đầu chạy GAT+PPO):**
       $$T_8 = T_7 + \text{dt\_cls}$$
     * **`T9` (Lúc chạy xong GAT+PPO & bắt đầu gửi trả về Máy A):**
       $$T_9 = T_8 + \text{dt\_gat\_ppo}$$
   - **Kiểm chứng Bảo toàn Toán học Tuyệt đối ($100\%$):**
     $$T_9 + \Delta t_{\text{chiều\_về (B}\to\text{A)}} = T_6 + 2 \cdot \left[\frac{(T_{10} - T_6) - (\text{dt\_cls} + \text{dt\_gat\_ppo})}{2}\right] + \text{dt\_cls} + \text{dt\_gat\_ppo} \equiv \mathbf{T_{10}}$$
     $$\sum_{i=1}^{11} \Delta t_i = (T_1 - T_0) + (T_2 - T_1) + \dots + (T_{11} - T_{10}) \equiv \mathbf{T_{11} - T_0}$$

---

## 2. SƠ ĐỒ TRÌNH TỰ 12 MỐC THỜI GIAN (`T0` $\rightarrow$ `T11`)

```mermaid
sequenceDiagram
    autonumber
    participant OVS as Switch OVS (Data Plane)
    participant RYU as controller.py (Ryu Control Plane)
    participant MP as management_plane.py (Telemetry Plane)
    participant AI as ai_inference_server.py (Máy B - AI Plane)

    Note over OVS,RYU: KHỐI 1: PHÁT HIỆN LUỒNG & LẤY MẪU SỚM (GĐ 1 -> GĐ 4)
    OVS->>RYU: Gói tin đầu tiên (EventOFPPacketIn)<br/>📍 Chốt T0 (t0_packet_in)
    RYU->>OVS: Cài luật đếm 5-tuple Bi-flow (Priority 150) + Đặt hẹn giờ 8ms<br/>📍 Chốt T1 (t1_flow_init_done)
    Note over RYU: Chờ cửa sổ gom gói tin sớm (~8ms): Δt2 = T2 - T1
    RYU->>OVS: Bắn lệnh hỏi thống kê sớm (OFPFlowStatsRequest)<br/>📍 Chốt T2 (t2_probe_req_sent)
    OVS->>RYU: Trả kết quả thống kê phần cứng (EventOFPFlowStatsReply)<br/>📍 Chốt T3 (t3_probe_reply_recv)
    Note over RYU: Ghép cặp Bi-flow & đưa vào hàng đợi IPC: Δt4 = T4 - T3

    Note over RYU,MP: KHỐI 2: TRUYỀN IPC NỘI BỘ & TRÍCH XUẤT ĐẶC TRƯNG (GĐ 5 -> GĐ 6)
    RYU->>MP: Gửi dòng NDJSON qua TCP Socket 6654<br/>📍 Chốt T4 (t4_ryu_ipc_send)
    MP->>MP: Nhận dòng NDJSON tại management_plane.py<br/>📍 Chốt T5 (t5_mp_ipc_recv)
    Note over MP: Tính 10 Features Bi-flow + Ghép đồ thị Gt: Δt6 = T6 - T5

    Note over MP,AI: KHỐI 3: TRUYỀN MẠNG 2 CHIỀU & SUY LUẬN AI 2 BƯỚC (GĐ 7 -> GĐ 10)
    MP->>AI: Bắn gói ZeroMQ EARLY_FLOW_INFER_REQ kèm [T0..T6]<br/>📍 Chốt T6 (t6_mp_zmq_send)
    Note over MP,AI: Chiều đi (Máy A -> Máy B): Δt7 = ((T10 - T6) - dt_ai) / 2<br/>📍 Suy ra T7 = T6 + Δt7
    Note over AI: AI Bước 1: Bộ phân loại Luồng Voi (XGBoost/LightGBM)<br/>⏱️ Bấm giờ dt_cls (Δt8) ➔ 📍 Suy ra T8 = T7 + dt_cls
    Note over AI: AI Bước 2: Định tuyến thông minh (GAT + PPO)<br/>⏱️ Bấm giờ dt_gat_ppo (Δt9) ➔ 📍 Suy ra T9 = T8 + dt_gat_ppo
    AI->>RYU: Trả quyết định STEER_DECISION_REP kèm (dt_cls, dt_gat_ppo)<br/>Chiều về (Máy B -> Máy A): Δt10 = ((T10 - T6) - dt_ai) / 2

    Note over RYU,OVS: KHỐI 4: THI HÀNH LUẬT PHẦN CỨNG & XÁC NHẬN BARRIER (GĐ 11)
    RYU->>OVS: Nhận lệnh tại Ryu, bắn OFPFlowMod (Prio=1000) + OFPBarrierRequest<br/>📍 Chốt T10 (t10_ryu_Steer_recv_and_flowmod_sent)
    OVS->>RYU: Nạp xong vào TCAM, trả về EventOFPBarrierReply (khớp xid)<br/>📍 Chốt T11 (t11_ovs_barrier_reply)
```

---

## 3. BẢNG ĐẶC TẢ CHI TIẾT 12 MỐC THỜI GIAN & 11 GIAI ĐOẠN VI MÔ

### 3.1. Bảng 12 Mốc Thời gian (`T0` $\rightarrow$ `T11`)

| Mốc | Tên Biến trong Code / CSV | Nơi Ghi Nhận | Hàm / Sự kiện Cụ thể trong Code | Ý nghĩa Vật lý Chính xác |
| :---: | :--- | :---: | :--- | :--- |
| **`T0`** | `t0_packet_in` | Máy A (`controller.py`) | Đầu hàm `packet_in_handler(ev)` khi nhận gói IP đầu tiên của luồng | Thời điểm luồng sinh ra và chạm tới mặt phẳng điều khiển (`birth_time`). |
| **`T1`** | `t1_flow_init_done` | Máy A (`controller.py`) | Cuối hàm `packet_in_handler(ev)` sau khi gửi `add_flow(priority=150)` | Thời điểm Ryu hoàn tất cài đặt luật đếm 5-tuple ban đầu và bắt đầu hẹn giờ `8ms`. |
| **`T2`** | `t2_probe_req_sent` | Máy A (`controller.py`) | Trong `_early_probe_worker()` ngay khi gọi `dp.send_msg(OFPFlowStatsRequest)` | Thời điểm kết thúc cửa sổ chờ sớm và bắt đầu gửi lệnh đọc counter xuống Switch. |
| **`T3`** | `t3_probe_reply_recv` | Máy A (`controller.py`) | Đầu hàm `flow_stats_reply_handler(ev)` khi nhận `EventOFPFlowStatsReply` | Thời điểm Switch OVS đọc xong bảng phần cứng và trả bản tin thống kê về tới Ryu. |
| **`T4`** | `t4_ryu_ipc_send` | Máy A (`controller.py`) | Trong `_ipc_sender_loop()` ngay khi gọi `conn.sendall(line)` qua cổng `6654` | Thời điểm Ryu hoàn tất ghép cặp Bi-flow và đẩy bản ghi vào ống truyền TCP `6654`. |
| **`T5`** | `t5_mp_ipc_recv` | Máy A (`management_plane.py`) | Trong `_ipc_client_loop()` ngay khi đọc xong dòng JSON từ cổng `6654` | Thời điểm `management_plane.py` nhận được sự kiện thống kê sớm từ Ryu. |
| **`T6`** | `t6_mp_zmq_send` | Máy A (`management_plane.py`) | Ngay trước lệnh `zmq_sock.send_json(req)` sang Máy B | Thời điểm hoàn tất tính 10 Features + ghép đồ thị $G_t$, bắt đầu bắn gói tin sang Máy B. |
| **`T7`** | `t7_ai_recv_reconstructed` | Suy ra tại Máy A | $T_7 = T_6 + \Delta t_7$ | Thời điểm gói tin vừa truyền qua mạng tới Máy B và bắt đầu bước phân loại Voi/Chuột. |
| **`T8`** | `t8_cls_done_reconstructed` | Suy ra tại Máy A | $T_8 = T_7 + \text{dt\_cls}$ | Thời điểm bộ phân loại (XGBoost/LightGBM) chạy xong và chuyển sang bước định tuyến GAT+PPO. |
| **`T9`** | `t9_drl_done_reconstructed` | Suy ra tại Máy A | $T_9 = T_8 + \text{dt\_gat\_ppo}$ | Thời điểm mô hình GAT+PPO tính xong đường đi mới và bắt đầu bắn kết quả về Máy A. |
| **`T10`** | `t10_flowmod_sent` | Máy A (`controller.py`) | Ngay khi Ryu nhận lệnh điều hướng và gọi `dp.send_msg(OFPFlowMod)` + `OFPBarrierRequest` | Thời điểm lệnh điều hướng về tới Ryu và bản tin `FlowMod (Priority=1000)` rời Ryu xuống Switch. |
| **`T11`** | `t11_barrier_ack` | Máy A (`controller.py`) | Đầu hàm `barrier_reply_handler(ev)` khi nhận `EventOFPBarrierReply` khớp mã `xid` | Thời điểm Switch OVS xác nhận đã nạp xong luật điều hướng vào phần cứng TCAM. |

---

### 3.2. Bảng 11 Giai đoạn Vi mô ($\Delta t_1 \rightarrow \Delta t_{11}$)

| Giai đoạn | Tên Cột trong CSV | Công thức Toán học | Chặng Hệ thống | Ý nghĩa Phân tích Học thuật trong Khóa luận |
| :---: | :--- | :---: | :---: | :--- |
| **GĐ 1** | `dt_1_flow_init_ms` | $(T_1 - T_0) \times 10^3$ | `OVS` $\rightarrow$ `Ryu` | Thời gian xử lý `Packet-In`, học Host/ARP và cài luật đếm 5-tuple ban đầu. |
| **GĐ 2** | `dt_2_probe_wait_ms` | $(T_2 - T_1) \times 10^3$ | `Ryu Timer` | Thời gian cửa sổ gom gói tin sớm (`Coalesced Early Probe Window` $\approx 8.0\text{ ms}$). |
| **GĐ 3** | `dt_3_switch_read_ms` | $(T_3 - T_2) \times 10^3$ | `Ryu` $\leftrightarrow$ `OVS` | Độ trễ vòng lặp đọc bảng luồng phần cứng TCAM của Switch OVS (`Stats Request/Reply`). |
| **GĐ 4** | `dt_4_ryu_queue_ms` | $(T_4 - T_3) \times 10^3$ | `Ryu Internal` | Thời gian Ryu đối chiếu chiều đi/chiều về (Bi-flow) và xếp hàng đợi IPC. |
| **GĐ 5** | `dt_5_mp_ipc_recv_ms` | $(T_5 - T_4) \times 10^3$ | `Ryu` $\rightarrow$ `MP` | Độ trễ truyền IPC nội bộ qua socket `127.0.0.1:6654` sang Management Plane. |
| **GĐ 6** | `dt_6_feature_prep_ms` | $(T_6 - T_5) \times 10^3$ | `MP Internal` | Thời gian nội suy 10 đặc trưng luồng (`Sload, Sjit...`) và đóng gói ma trận đồ thị $G_t$. |
| **GĐ 7** | `dt_7_net_a_to_b_ms` | $\frac{(T_{10} - T_6) - \text{dt\_ai}}{2} \times 10^3$ | **Mạng A $\rightarrow$ B** | **Thời gian truyền mạng Chiều đi** từ Máy A (Mô phỏng mạng) sang Máy B (Máy chủ AI). |
| **GĐ 8** | `dt_8_elephant_cls_ms` | $\text{dt\_cls} \times 10^3$ | **AI Bước 1** | **Thời gian chạy bộ phân loại Luồng Voi** (XGBoost / LightGBM) đo bằng `perf_counter()`. |
| **GĐ 9** | `dt_9_gat_ppo_infer_ms` | $\text{dt\_gat\_ppo} \times 10^3$ | **AI Bước 2** | **Thời gian suy luận định tuyến đa đường** (Mạng đồ thị GAT + Tác tử PPO) đo bằng `perf_counter()`. |
| **GĐ 10** | `dt_10_net_b_to_a_ms` | $\frac{(T_{10} - T_6) - \text{dt\_ai}}{2} \times 10^3$ | **Mạng B $\rightarrow$ A** | **Thời gian truyền mạng Chiều về** từ Máy B (Máy chủ AI) quay lại Máy A (`controller.py`). |
| **GĐ 11** | `dt_11_ovs_flowmod_ms` | $(T_{11} - T_{10}) \times 10^3$ | `Ryu` $\leftrightarrow$ `OVS` | **Thời gian Switch OVS nạp luật `Priority 1000` vào phần cứng** (đo chính xác bằng `OFPBarrierReply`). |
| **TỔNG** | **`total_time_to_steer_ms`** | **`(T11 - T0) * 1000`** | **Toàn trình** | **Tổng Time-to-Steer toàn trình ($\equiv \sum_{i=1}^{11} \text{dt\_i}$ khớp 100% đến từng micro-giây).** |

---

## 4. HƯỚNG DẪN CÀI ĐẶT MÃ NGUỒN CHI TIẾT KHI THỰC THI (CODE INSTRUMENTATION BLUEPRINT)

Khi tiến hành cấy mốc đo Time-to-Steer vào mã nguồn, thực hiện chính xác tại **3 vị trí** sau:

### 4.1. Vị trí 1: Cấy các mốc `T0, T1, T2, T3, T4` trong [`controller/controller.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py)

1. **Trong `packet_in_handler(self, ev)` (Mốc `T0` và `T1`):**
   ```python
   t0_packet_in = time.time()
   # ... (Xử lý học Host, tra cứu đường đi ECMP và cài đặt 2 luật Priority 150) ...
   t1_flow_init_done = time.time()

   # Lưu vào self.packet_in_accounting[acc_key]:
   self.packet_in_accounting[acc_key] = {
       "bytes": first_pkt_bytes,
       "pkts": 1,
       "birth_time": t0_packet_in,
       "t0_packet_in": t0_packet_in,
       "t1_flow_init_done": t1_flow_init_done,
       "t2_probe_req_sent": 0.0
   }
   ```

2. **Trong `_early_probe_worker(self)` (Mốc `T2`):**
   ```python
   t2_now = time.time()
   for dpid in pending:
       # Cập nhật t2_probe_req_sent cho các luồng đang chờ trên dpid này
       for acc_key, acc_info in self.packet_in_accounting.items():
           if acc_key[0] == dpid and acc_info.get("t2_probe_req_sent", 0.0) == 0.0:
               acc_info["t2_probe_req_sent"] = t2_now
       dp = self.datapaths.get(dpid)
       if dp:
           req = dp.ofproto_parser.OFPFlowStatsRequest(dp, 0, dp.ofproto.OFPTT_ALL)
           dp.send_msg(req)
   ```

3. **Trong `flow_stats_reply_handler(self, ev)` & `_ipc_sender_loop(self)` (Mốc `T3` và `T4`):**
   ```python
   t3_probe_reply_recv = time.time()
   # Đính kèm vào bản ghi EARLY_FLOW_STATS:
   record["timestamps_envelope"] = {
       "t0_packet_in": acc_info.get("t0_packet_in", birth_ts),
       "t1_flow_init_done": acc_info.get("t1_flow_init_done", birth_ts),
       "t2_probe_req_sent": acc_info.get("t2_probe_req_sent", t3_probe_reply_recv),
       "t3_probe_reply_recv": t3_probe_reply_recv
   }
   # Trong _ipc_sender_loop trước khi gọi conn.sendall():
   item["timestamps_envelope"]["t4_ryu_ipc_send"] = time.time()
   ```

---

### 4.2. Vị trí 2: Cấy mốc `T5, T6` trong [`controller/management_plane.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py)

Trong hàm nhận sự kiện IPC `_handle_ipc_event(self, ev)`:
```python
# Ngay khi nhận được bản ghi EARLY_FLOW_STATS từ socket 6654:
t5_mp_ipc_recv = time.time()
env = ev.setdefault("timestamps_envelope", {})
env["t5_mp_ipc_recv"] = t5_mp_ipc_recv

# ... (Thực hiện trích xuất 10 đặc trưng Bi-flow và lấy ma trận trạng thái đồ thị G_t) ...

# Ngay trước khi gửi qua ZeroMQ sang Máy B:
env["t6_mp_zmq_send"] = time.time()
```

---

### 4.3. Vị trí 3: Cấy mốc `T10, T11` bằng `OFPBarrierRequest / EventOFPBarrierReply` trong [`controller/controller.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py)

Để đo chính xác tuyệt đối thời điểm Switch OVS thực sự nạp xong luật bẻ lái vào phần cứng TCAM (`T11`), `controller.py` sử dụng cơ chế **OpenFlow Barrier Synchronization** gắn theo mã giao dịch `xid`:

```python
# 1. Khởi tạo từ điển theo dõi các lệnh Barrier đang chờ xác nhận trong __init__():
self.pending_steer_barriers = {}  # { (dpid, barrier_xid): steer_context_dict }

# 2. Khi nhận lệnh điều hướng từ AI (qua cổng 6655 hoặc hàm steer_elephant_flow):
def execute_steer_with_barrier(self, steer_reply: dict):
    t10_flowmod_sent = time.time()
    ft = steer_reply["five_tuple"]
    src_dpid = int(ft["src_dpid"])
    datapath = self.datapaths.get(src_dpid)
    if not datapath:
        return False

    # Cài đặt luật OFPFlowMod (Priority = 1000) điều hướng luồng Voi
    self.steer_elephant_flow(
        src_dpid=src_dpid,
        src_ip=ft["src_ip"],
        dst_ip=ft["dst_ip"],
        src_port=int(ft["src_port"]),
        dst_port=int(ft["dst_port"]),
        proto=int(ft["proto"])
    )

    # Gửi ngay bản tin OFPBarrierRequest liền sau OFPFlowMod
    parser = datapath.ofproto_parser
    barrier_req = parser.OFPBarrierRequest(datapath)
    datapath.set_xid(barrier_req)
    barrier_xid = barrier_req.xid

    # Lưu ngữ cảnh kèm mốc T10 để chờ EventOFPBarrierReply
    steer_reply["timestamps_envelope"]["t10_flowmod_sent"] = t10_flowmod_sent
    self.pending_steer_barriers[(src_dpid, barrier_xid)] = steer_reply
    datapath.send_msg(barrier_req)
    return True

# 3. Đón sự kiện phần cứng Switch OVS trả lời đã nạp xong luật (Mốc T11):
@set_ev_cls(ofp_event.EventOFPBarrierReply, MAIN_DISPATCHER)
def barrier_reply_handler(self, ev):
    t11_barrier_ack = time.time()
    msg = ev.msg
    dpid = msg.datapath.id
    xid = msg.xid

    steer_ctx = self.pending_steer_barriers.pop((dpid, xid), None)
    if steer_ctx is None:
        return

    # Khôi phục toàn bộ 12 mốc (T0 -> T11) và 11 giai đoạn vi mô theo công thức đối xứng
    env = steer_ctx["timestamps_envelope"]
    sw = steer_ctx["ai_stopwatch_sec"]

    t0 = float(env["t0_packet_in"])
    t1 = float(env["t1_flow_init_done"])
    t2 = float(env["t2_probe_req_sent"])
    t3 = float(env["t3_probe_reply_recv"])
    t4 = float(env["t4_ryu_ipc_send"])
    t5 = float(env["t5_mp_ipc_recv"])
    t6 = float(env["t6_mp_zmq_send"])
    t10 = float(env["t10_flowmod_sent"])
    t11 = t11_barrier_ack

    dt_cls = float(sw["dt_cls"])
    dt_gat_ppo = float(sw["dt_gat_ppo"])
    dt_ai = dt_cls + dt_gat_ppo

    # Công thức đối xứng chia đôi thời gian truyền mạng 2 chiều:
    dt_net_one_way = max(0.0, ((t10 - t6) - dt_ai) / 2.0)

    # Suy ra 3 mốc trung gian T7, T8, T9 trên đồng hồ chuẩn của Máy A:
    t7 = t6 + dt_net_one_way
    t8 = t7 + dt_cls
    t9 = t8 + dt_gat_ppo

    # Đẩy bản ghi hoàn chỉnh sang management_plane.py qua IPC 6654 để ghi vào CSV
    tts_record = {
        "event_type": "TIME_TO_STEER_COMPLETED",
        "flow_instance_id": steer_ctx["flow_instance_id"],
        "five_tuple": steer_ctx["five_tuple"],
        "ai_decision": steer_ctx["ai_decision"],
        "timestamps": {
            "t0_packet_in": t0,
            "t1_flow_init_done": t1,
            "t2_probe_req_sent": t2,
            "t3_probe_reply_recv": t3,
            "t4_ryu_ipc_send": t4,
            "t5_mp_ipc_recv": t5,
            "t6_mp_zmq_send": t6,
            "t7_ai_recv": t7,
            "t8_cls_done": t8,
            "t9_drl_done": t9,
            "t10_flowmod_sent": t10,
            "t11_barrier_ack": t11
        },
        "durations_ms": {
            "dt_1_flow_init_ms": (t1 - t0) * 1000.0,
            "dt_2_probe_wait_ms": (t2 - t1) * 1000.0,
            "dt_3_switch_read_ms": (t3 - t2) * 1000.0,
            "dt_4_ryu_queue_ms": (t4 - t3) * 1000.0,
            "dt_5_mp_ipc_recv_ms": (t5 - t4) * 1000.0,
            "dt_6_feature_prep_ms": (t6 - t5) * 1000.0,
            "dt_7_net_a_to_b_ms": dt_net_one_way * 1000.0,
            "dt_8_elephant_cls_ms": dt_cls * 1000.0,
            "dt_9_gat_ppo_infer_ms": dt_gat_ppo * 1000.0,
            "dt_10_net_b_to_a_ms": dt_net_one_way * 1000.0,
            "dt_11_ovs_flowmod_ms": (t11 - t10) * 1000.0,
            "total_time_to_steer_ms": (t11 - t0) * 1000.0
        }
    }
    self.telemetry_queue.put(tts_record)
```

---

## 5. ĐẶC TẢ SCHEMA TỆP CSV ĐẦU RA (`time_to_steer_breakdown.csv`)

Tệp `results/<timestamp>/time_to_steer_breakdown.csv` lưu trữ đầy đủ **31 cột** cho từng Luồng Voi được điều hướng:

| STT | Tên Cột | Kiểu Dữ Liệu | Đơn vị | Mô tả Chi tiết |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `flow_instance_id` | `string` | — | Mã định danh duy nhất của phiên luồng (`5-tuple + birth_ms`). |
| 2 | `src_dpid` | `int` | — | Mã DPID của Switch Access nguồn nơi cài đặt luật điều hướng. |
| 3 | `dst_dpid` | `int` | — | Mã DPID của Switch Access đích. |
| 4 | `src_ip` | `string` | — | Địa chỉ IPv4 nguồn. |
| 5 | `dst_ip` | `string` | — | Địa chỉ IPv4 đích. |
| 6 | `src_port` | `int` | — | Cổng L4 nguồn. |
| 7 | `dst_port` | `int` | — | Cổng L4 đích. |
| 8 | `proto` | `int` | — | Mã giao thức (`6` = TCP, `17` = UDP). |
| 9 | `elephant_prob` | `float` | `[0..1]` | Xác suất Luồng Voi do mô hình phân loại dự đoán. |
| 10 | `t0_packet_in` | `float64` | `epoch (s)` | Mốc `T0`: Gói tin đầu tiên vào Ryu Controller. |
| 11 | `t1_flow_init_done` | `float64` | `epoch (s)` | Mốc `T1`: Cài xong luật đếm 5-tuple ban đầu (`Priority 150`). |
| 12 | `t2_probe_req_sent` | `float64` | `epoch (s)` | Mốc `T2`: Ryu bắn lệnh hỏi thống kê sớm (`OFPFlowStatsRequest`). |
| 13 | `t3_probe_reply_recv` | `float64` | `epoch (s)` | Mốc `T3`: Switch OVS trả lời thống kê sớm (`EventOFPFlowStatsReply`). |
| 14 | `t4_ryu_ipc_send` | `float64` | `epoch (s)` | Mốc `T4`: Ryu đẩy bản ghi vào ống IPC `6654`. |
| 15 | `t5_mp_ipc_recv` | `float64` | `epoch (s)` | Mốc `T5`: `management_plane.py` nhận bản ghi từ ống IPC `6654`. |
| 16 | `t6_mp_zmq_send` | `float64` | `epoch (s)` | Mốc `T6`: Tính xong 10 Features + Đồ thị $G_t$, bắt đầu gửi sang Máy B. |
| 17 | `t7_ai_recv` | `float64` | `epoch (s)` | Mốc `T7`: Chạm tới Máy B & bắt đầu chạy bộ phân loại Voi (`T6 + dt_7`). |
| 18 | `t8_cls_done` | `float64` | `epoch (s)` | Mốc `T8`: Phân loại Voi xong & bắt đầu chạy GAT+PPO (`T7 + dt_8`). |
| 19 | `t9_drl_done` | `float64` | `epoch (s)` | Mốc `T9`: Chạy xong GAT+PPO & bắt đầu gửi trả về Máy A (`T8 + dt_9`). |
| 20 | `t10_flowmod_sent` | `float64` | `epoch (s)` | Mốc `T10`: Về tới Ryu & bắn `OFPFlowMod (Priority 1000)` + `OFPBarrierRequest`. |
| 21 | `t11_barrier_ack` | `float64` | `epoch (s)` | Mốc `T11`: Switch OVS trả về `EventOFPBarrierReply` xác nhận nạp xong TCAM. |
| 22 | `dt_1_flow_init_ms` | `float` | `ms` | Giai đoạn 1: `T1 - T0`. |
| 23 | `dt_2_probe_wait_ms` | `float` | `ms` | Giai đoạn 2: `T2 - T1` (Cửa sổ chờ gom gói sớm `~8 ms`). |
| 24 | `dt_3_switch_read_ms` | `float` | `ms` | Giai đoạn 3: `T3 - T2` (Đọc bảng phần cứng OVS). |
| 25 | `dt_4_ryu_queue_ms` | `float` | `ms` | Giai đoạn 4: `T4 - T3` (Ghép cặp Bi-flow & hàng đợi Ryu). |
| 26 | `dt_5_mp_ipc_recv_ms` | `float` | `ms` | Giai đoạn 5: `T5 - T4` (Truyền qua socket `6654`). |
| 27 | `dt_6_feature_prep_ms` | `float` | `ms` | Giai đoạn 6: `T6 - T5` (Tính 10 Features + ghép đồ thị $G_t$). |
| 28 | `dt_7_net_a_to_b_ms` | `float` | `ms` | Giai đoạn 7: `((T10 - T6) - dt_ai) / 2` (Truyền mạng Chiều đi A $\rightarrow$ B). |
| 29 | `dt_8_elephant_cls_ms` | `float` | `ms` | Giai đoạn 8: `dt_cls` (AI Bước 1: Phân loại nhận diện Luồng Voi). |
| 30 | `dt_9_gat_ppo_infer_ms` | `float` | `ms` | Giai đoạn 9: `dt_gat_ppo` (AI Bước 2: Mạng GAT+PPO suy luận đường đi). |
| 31 | `dt_10_net_b_to_a_ms` | `float` | `ms` | Giai đoạn 10: `((T10 - T6) - dt_ai) / 2` (Truyền mạng Chiều về B $\rightarrow$ A). |
| 32 | `dt_11_ovs_flowmod_ms` | `float` | `ms` | Giai đoạn 11: `T11 - T10` (Switch OVS nạp luật `FlowMod` vào TCAM). |
| 33 | **`total_time_to_steer_ms`** | `float` | `ms` | **Tổng Time-to-Steer toàn trình (`T11 - T0` $\equiv \sum_{i=1}^{11} \text{dt\_i}$).** |

---

## 6. ĐẶC TẢ TRỰC QUAN HÓA TRONG [`controller/visualize_all_results.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/visualize_all_results.py)

Khi tệp `time_to_steer_breakdown.csv` được sinh ra, script `visualize_all_results.py` sẽ tự động vẽ đồ thị **`chart_10_time_to_steer_11_stage_breakdown.png` (300 DPI)** gồm 2 khung nhìn (2 Subplots):
1. **Subplot Trái — Biểu đồ Thác nước Nối tiếp (11-Stage Waterfall / Gantt Timeline):**
   - Hiển thị thanh tiến trình ngang nối tiếp nhau từ mốc `0.0 ms` (`T0`) qua từng giai đoạn `GĐ 1` $\rightarrow$ `GĐ 11` cho đến khi hoàn tất tại `T11`, ghi rõ giá trị trung vị (`Median`) và phần trăm đóng góp (`%`) của từng giai đoạn ngay trên mỗi thanh.
2. **Subplot Phải — Biểu đồ Phân phối Hộp 11 Thành phần (11-Stage Micro-Latency Boxplot):**
   - Hiển thị phân phối (`Median, IQR, P95, P99`) của cả 11 giai đoạn `dt_1` $\rightarrow$ `dt_11` trên trục Log-scale để chứng minh độ ổn định (Low Jitter) của bộ phân loại Voi (`dt_8`), mô hình định tuyến GAT+PPO (`dt_9`) và thời gian nạp luật phần cứng OVS (`dt_11`).
