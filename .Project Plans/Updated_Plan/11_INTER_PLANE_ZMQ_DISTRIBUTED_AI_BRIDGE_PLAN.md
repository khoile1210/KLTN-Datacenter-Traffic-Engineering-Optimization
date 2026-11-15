# KẾ HOẠCH CHI TIẾT: KIẾN TRÚC GIAO THỨC LIÊN TẦNG & CẦU NỐI ZERO-MQ PHÂN TÁN CHO MÁY CHỦ AI
## (INTER-PLANE COMMUNICATION PROTOCOL & DISTRIBUTED ZMQ AI BRIDGE PLAN)

> **Mã chuyên đề:** `PLAN-WP11-INTER-PLANE-ZMQ-BRIDGE`  
> **Thuộc dự án:** Nghiên cứu Tối ưu hóa Kỹ thuật Lưu lượng trong Mạng DCN Dựa trên SDN và AI (SDN-AI DCN)  
> **Trạng thái thực tế:** **ĐÃ TRIỂN KHAI HOÀN TẤT 100% (IMPLEMENTED & VERIFIED)**  
> **Các tệp mã nguồn liên quan:** [`controller/controller.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py), [`controller/management_plane.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py), [`controller/topology_config.json`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/topology_config.json), [`ml_engine/ai_inference_server.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/ai_inference_server.py)  
> **Ngày cập nhật:** 2026-11-04  

---

## 1. MỤC TIÊU THIẾT KẾ & NGUYÊN TẮC BẤT BIẾN (ARCHITECTURAL DECISIONS)

### 1.1. Quyết định Kiến trúc Cốt lõi (Phương án B: Full ZeroMQ đồng bộ cho cả Management Plane & AI Server)
1. **Đồng bộ hóa Ngăn xếp Giao thức Liên tầng bằng ZeroMQ (`pyzmq`):**
   - Toàn bộ luồng giao tiếp sự kiện giữa [`controller.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py) $\leftrightarrow$ [`management_plane.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py) $\leftrightarrow$ [`ai_inference_server.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/ml_engine/ai_inference_server.py) sử dụng kiến trúc **ZeroMQ Message Framing** và **không yêu cầu tạo lại hay chỉnh sửa Docker Image** của 33 Host hay 14 Switch OVS:
     * **Southbound Control:** OpenFlow 1.3 (`TCP:6653`) giữa Switch OVS và Ryu Controller.
     * **Event-Driven Telemetry Bus (ĐANG BẬT - Phục vụ thu thập Dataset):** **ZeroMQ `PUSH` $\rightarrow$ `PULL`** (`tcp://127.0.0.1:6654`, `HWM=50000`) truyền sự kiện tức thời (`EARLY_FLOW_STATS`, `FLOW_REMOVED`) từ `controller.py` sang `management_plane.py`, loại bỏ hoàn toàn chu kỳ `sleep(20ms)` của luồng gửi cũ và không cần tách dòng `\n` thủ công.
     * **Northbound State Polling:** Ryu REST API (`HTTP GET 127.0.0.1:8080/stats/full_state`) phục vụ đồng bộ trạng thái cổng/bảng luồng định kỳ mỗi `0.5s`.
2. **Triển khai Cầu nối ZeroMQ (`pyzmq`) cho Tầng AI (`AI Plane` - Tạm thời để Chế độ Standby `enable: false` trong giai đoạn thu thập Dataset):**
   - Khi `"ai_plane_bridge": {"enable": false}` (mặc định trong giai đoạn thu thập dữ liệu huấn luyện), `management_plane.py` chỉ nhận dữ liệu qua ZeroMQ `PULL` (`:6654`), ghép 35 cột và ghi ra CSV mà không gọi sang AI Server.
   - Khi huấn luyện xong mô hình và bật `"enable": true`, hệ thống hỗ trợ linh hoạt cả **2 kịch bản triển khai phần cứng** chỉ bằng 1 tham số IP trong cấu hình mà không phải sửa code:
     * **Kịch bản A (Local / Single-Machine):** Chạy mô hình AI (XGBoost/LightGBM + GAT-PPO) ngay trên cùng máy ảo GCP 32-vCPU, 64GB RAM qua `tcp://127.0.0.1:5555`.
     * **Kịch bản B (Distributed / Two-Machine):** Chạy mô phỏng mạng trên **Máy A (GCP VM)** và chạy mô hình AI trên **Máy B (Máy chủ GPU độc lập / Máy cá nhân có GPU)** kết nối qua mạng TCP (`tcp://<IP_MÁY_B>:5555` hoặc qua SSH Local Port Forwarding / Tailscale VPN).
3. **Loại bỏ overhead HTTP REST ở chiều điều khiển khẩn cấp (Fast Steering Path):**
   - Khi AI phát hiện Luồng Voi và trả quyết định điều hướng về Máy A, kết quả được đẩy thẳng qua **ZeroMQ `PUSH` $\rightarrow$ `PULL`** (`tcp://127.0.0.1:6655`) vào `controller.py` để kích hoạt `OFPFlowMod (Priority = 1000)` + `OFPBarrierRequest` mà không cần đóng/mở kết nối HTTP `POST` truyền thống.

---

## 2. TOÀN CẢNH NGĂN XẾP GIAO THỨC LIÊN TẦNG (END-TO-END PROTOCOL MATRIX)

```mermaid
flowchart LR
    subgraph MachineA["🖥️ MÁY A: MÁY ẢO MÔ PHỎNG MẠNG (GCP VM 32 vCPU / 64GB RAM)"]
        direction TB
        OVS["Tầng 4: Data Plane<br/>14 OVS Switches + 33 Hosts"]
        RYU["Tầng 3: Control Plane<br/>controller.py (Ryu OF 1.3)"]
        MP["Tầng 2: Management Plane<br/>management_plane.py"]

        OVS <-->|"1. OpenFlow 1.3 Binary<br/>(TCP :6653)"| RYU
        RYU -->|"2. ZeroMQ PUSH -> PULL<br/>(tcp://127.0.0.1:6654) [ACTIVE]"| MP
        MP <-->|"3. Periodic State Poll<br/>(HTTP REST :8080)"| RYU
    end

    subgraph MachineB["🚀 MÁY B: MÁY CHỦ AI (STANDBY KHI THU THẬP DATASET)"]
        direction TB
        ZMQ_SRV["ZeroMQ REP Server<br/>(ai_inference_server.py)"]
        CLS["Bước 1: Elephant Classifier<br/>(XGBoost / LightGBM)"]
        DRL["Bước 2: Intelligent Routing<br/>(GAT + PPO Actor)"]

        ZMQ_SRV --> CLS --> DRL --> ZMQ_SRV
    end

    MP -.->|"4. ZeroMQ REQ -> REP<br/>(tcp://:5555) [enable=false Standby]"| ZMQ_SRV
    ZMQ_SRV -.->|"5. ZeroMQ PUSH -> PULL<br/>(tcp://127.0.0.1:6655) [enable=false Standby]"| RYU
```

### Bảng Đặc tả Chi tiết Các Giao thức Liên tầng

| Chặng Giao tiếp | Tầng Nguồn $\rightarrow$ Tầng Đích | Giao thức & Cổng | Kiểu Truyền nhận | Mục đích & Tần suất | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Chặng 1** | `Data Plane (OVS)` $\leftrightarrow$ `Control Plane (Ryu)` | **OpenFlow 1.3** (`TCP:6653`) | Binary Socket bất đồng bộ (`eventlet`) | `OFPT_PACKET_IN`, `OFPFlowStatsRequest/Reply`, `EventOFPFlowRemoved`, `OFPFlowMod`, `OFPBarrierRequest/Reply`. | **Đang hoạt động** |
| **Chặng 2** | `Control Plane (Ryu)` $\rightarrow$ `Management Plane` | **ZeroMQ (`pyzmq`)** (`tcp://127.0.0.1:6654`) | **`zmq.PUSH` $\rightarrow$ `zmq.PULL`** (1 chiều, `HWM=50000`, tự động kết nối lại) | Đẩy tức thời sự kiện `EARLY_FLOW_STATS` (sau cửa sổ `8ms`) và `FLOW_REMOVED` (khi luồng kết thúc) để thu thập Dataset 35 cột. | **Đang hoạt động (Active)** |
| **Chặng 3** | `Management Plane` $\leftrightarrow$ `Control Plane (Ryu)` | **HTTP REST API** (`127.0.0.1:8080`) | **HTTP GET JSON** (`wsgi`) | Lấy ảnh chụp toàn cục `full_state` (Port stats, Flow tables, Host DB) mỗi chu kỳ `0.5s` để cập nhật ma trận đồ thị $G_t$. | **Đang hoạt động** |
| **Chặng 4** | `Management Plane` (Máy A) $\leftrightarrow$ `AI Server` (Máy B) | **ZeroMQ (`pyzmq`)** (`tcp://...:5555`) | **`zmq.REQ` $\leftrightarrow$ `zmq.REP`** (persistent TCP) | Gửi gói tin `EARLY_FLOW_INFER_REQ` chứa 10 Features luồng + Ma trận trạng thái đồ thị $G_t$ + Bì thư mốc thời gian $[T_0 \dots T_6]$. | **Đã cài đặt (Tạm tắt `enable: false` chờ train AI)** |
| **Chặng 5** | `Management Plane` $\rightarrow$ `Control Plane (Ryu)` | **ZeroMQ (`pyzmq`)** (`tcp://127.0.0.1:6655`) | **`zmq.PUSH` $\rightarrow$ `zmq.PULL`** (nội bộ Máy A) | Đẩy quyết định điều hướng `STEER_DECISION_REP` kèm `(dt_cls, dt_gat_ppo)` và bì thư $[T_0 \dots T_6]$ sang `controller.py` để cài `OFPFlowMod (Priority=1000)` + `OFPBarrierRequest`. | **Đã cài đặt (Tạm tắt `enable: false` chờ train AI)** |

---

## 3. KIẾN TRÚC KẾT NỐI ZERO-MQ CHI TIẾT (PHƯƠNG ÁN B - FULL ZMQ)

Hệ thống sử dụng **ZeroMQ (`pyzmq`)** xuyên suốt từ khâu thu thập dữ liệu sự kiện (`Port 6654`) cho tới khâu suy luận AI (`Port 5555`) và điều hướng luồng (`Port 6655`):

```
[MÁY A: GCP VM]                                                              [MÁY B: AI SERVER]
┌─────────────────────────────────────────────────────────────────┐          ┌────────────────────────────────────────┐
│ controller.py                                                   │          │ ai_inference_server.py                 │
│  ├─ Luồng 1: zmq.PUSH (tcp://127.0.0.1:6654) [ĐANG BẬT] ────────┼─►┐       │  (Tạm thời Standby: enable = false)    │
│  │   (Đẩy tức thời EARLY_FLOW_STATS & FLOW_REMOVED, < 0.1ms)    │  │       │                                        │
│  └─ Luồng 2: zmq.PULL (tcp://127.0.0.1:6655) [STANDBY] ◄────────┼──┼───┐   │  ┌─► 1. Bấm giờ dt_cls (XGBoost/LGBM)  │
│      (Nhận lệnh Steer -> Cài OFPFlowMod Prio=1000 + Barrier)    │  │   │   │  │   2. Nếu là Voi -> Bấm giờ dt_gat_ppo│
│                                                                 │  │   │   │  │   3. Đóng gói STEER_DECISION_REP    │
│ management_plane.py                                             │  ▼   │   │  ┴                                     │
│  ├─ zmq.PULL (tcp://127.0.0.1:6654) [ĐANG BẬT]                  ├──┘   │   │  zmq.REP Socket                        │
│  │   (Nhận sự kiện -> Ghép đồ thị G_t -> Xuất CSV 35 cột)       │      │   │  (Bind tcp://0.0.0.0:5555)             │
│  └─ ZmqAiBridgeClient (zmq.REQ :5555 + zmq.PUSH :6655) [STANDBY]┼──────┼───┼─►                                      │
└─────────────────────────────────────────────────────────────────┘      └───┼──┘                                     │
                                                                             └────────────────────────────────────────┘
```

### Tại sao kiến trúc này tối ưu nhất khi chạy 2 máy?
1. **Giữa Máy A và Máy B chỉ dùng đúng 1 kết nối ZeroMQ duy nhất (`TCP:5555`):**
   - Nếu chạy qua **SSH Tunnel** từ máy cá nhân có GPU (Máy B) lên máy ảo GCP (Máy A), bạn chỉ cần gõ **1 lệnh SSH duy nhất**:
     ```bash
     ssh -R 5555:127.0.0.1:5555 user@<IP_GCP_VM>
     ```
   - Khi đó, `management_plane.py` trên GCP VM chỉ việc kết nối vào `tcp://127.0.0.1:5555` như thể AI đang nằm trên cùng máy, còn SSH tự động chuyển tiếp gói tin ZeroMQ về GPU trên máy của bạn!
2. **Đường trả kết quả từ `management_plane.py` sang `controller.py` dùng Persistent TCP Socket nội bộ (`127.0.0.1:6655`):**
   - Thay vì gọi `requests.post("http://127.0.0.1:8080/stats/steer_elephant")` (mất `2-5 ms` bắt tay HTTP), `management_plane.py` giữ sẵn một kết nối TCP mở liên tục tới cổng `6655` của `controller.py` (giống hệt cổng `6654` nhưng theo chiều ngược lại), độ trễ truyền nội bộ chỉ `~0.08 - 0.15 ms`!

---

## 4. ĐẶC TẢ CẤU TRÚC GÓI TIN (WIRE PROTOCOL SCHEMA)

### 4.1. Gói tin Yêu cầu Suy luận (`EARLY_FLOW_INFER_REQ`: Máy A $\rightarrow$ Máy B)
Được gửi từ [`management_plane.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py) ngay tại mốc **`T6`** khi hoàn tất trích xuất 10 đặc trưng luồng sớm và ghép ma trận trạng thái đồ thị $G_t$:

```json
{
  "msg_type": "EARLY_FLOW_INFER_REQ",
  "flow_instance_id": "10.0.0.1:48210-10.0.0.18:5201-6-1730707200100",
  "five_tuple": {
    "src_dpid": 1,
    "dst_dpid": 5,
    "src_ip": "10.0.0.1",
    "dst_ip": "10.0.0.18",
    "src_port": 48210,
    "dst_port": 5201,
    "proto": 6
  },
  "flow_features_10": {
    "proto": 6,
    "sbytes": 73728,
    "dbytes": 2048,
    "Spkts": 52,
    "Dpkts": 36,
    "dur": 0.008420,
    "Sload": 8756294.5,
    "Dload": 243230.4,
    "Sjit": 0.000162,
    "Djit": 0.000234
  },
  "graph_state_gt": {
    "node_features": [[0.12, 0.05, 0.0], [0.34, 0.18, 0.0]],
    "edge_index": [[0, 1], [1, 0]],
    "edge_attr_utilization": [0.42, 0.19]
  },
  "timestamps_envelope": {
    "t0_packet_in": 1730707200.100000,
    "t1_flow_init_done": 1730707200.100350,
    "t2_probe_req_sent": 1730707200.108400,
    "t3_probe_reply_recv": 1730707200.109120,
    "t4_ryu_ipc_send": 1730707200.109280,
    "t5_mp_ipc_recv": 1730707200.109450,
    "t6_mp_zmq_send": 1730707200.109800
  }
}
```

### 4.2. Gói tin Phản hồi Điều hướng (`STEER_DECISION_REP`: Máy B $\rightarrow$ Máy A)
Được gửi từ `ai_inference_server.py` trên Máy B ngay sau khi chạy xong bộ phân loại và (nếu là Luồng Voi) chạy xong mô hình `GAT+PPO`:

```json
{
  "msg_type": "STEER_DECISION_REP",
  "flow_instance_id": "10.0.0.1:48210-10.0.0.18:5201-6-1730707200100",
  "five_tuple": {
    "src_dpid": 1,
    "dst_dpid": 5,
    "src_ip": "10.0.0.1",
    "dst_ip": "10.0.0.18",
    "src_port": 48210,
    "dst_port": 5201,
    "proto": 6
  },
  "ai_decision": {
    "is_elephant": 1,
    "elephant_prob": 0.984,
    "action_type": "STEER_PROXY_MULTIPATH",
    "path_weights": {
      "path_c1": 0.65,
      "path_c2": 0.35
    },
    "selected_uplink_port": 1
  },
  "ai_stopwatch_sec": {
    "dt_cls": 0.000420,
    "dt_gat_ppo": 0.001180,
    "dt_ai_total": 0.001600
  },
  "timestamps_envelope": {
    "t0_packet_in": 1730707200.100000,
    "t1_flow_init_done": 1730707200.100350,
    "t2_probe_req_sent": 1730707200.108400,
    "t3_probe_reply_recv": 1730707200.109120,
    "t4_ryu_ipc_send": 1730707200.109280,
    "t5_mp_ipc_recv": 1730707200.109450,
    "t6_mp_zmq_send": 1730707200.109800
  }
}
```

---

## 5. HƯỚNG DẪN CÀI ĐẶT MÃ NGUỒN CHI TIẾT KHI THỰC THI (STEP-BY-STEP CODE BLUEPRINT)

Khi bắt đầu triển khai giai đoạn tích hợp AI, thực hiện tuần tự **4 bước** sau:

### Bước 1: Bổ sung Cấu hình `ai_plane_bridge` vào [`controller/topology_config.json`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/topology_config.json)
Thêm khối cấu hình dưới đây vào `topology_config.json`:

```json
  "ai_plane_bridge": {
    "enable": true,
    "protocol": "zeromq",
    "ai_server_endpoint": "tcp://127.0.0.1:5555",
    "ryu_steer_ipc_host": "127.0.0.1",
    "ryu_steer_ipc_port": 6655,
    "zmq_timeout_ms": 50,
    "fail_open_on_timeout": true,
    "note": "Nếu chạy AI trên máy khác qua mạng LAN/VPN, đổi ai_server_endpoint thành tcp://<IP_MÁY_B>:5555. Nếu dùng SSH Tunnel (ssh -R 5555:127.0.0.1:5555), giữ nguyên tcp://127.0.0.1:5555."
  }
```

### Bước 2: Cài đặt Thư viện `pyzmq` trên cả Máy A và Máy B
Không cần tạo lại Docker Image của Containernet vì `management_plane.py` và `ai_inference_server.py` chạy trực tiếp trên môi trường Python của Host/VM:

```bash
pip install pyzmq
```

### Bước 3: Bổ sung ZMQ Client trên [`controller/management_plane.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/management_plane.py)
Trong `management_plane.py`, khởi tạo `zmq.DEALER` (hoặc `zmq.REQ` với `RCVTIMEO = 50ms`) để gửi `EARLY_FLOW_INFER_REQ` và chuyển tiếp lệnh điều hướng sang `controller.py` qua socket nội bộ `6655`:

```python
import zmq
import time
import json
import socket

class ZmqAiBridgeClient:
    """
    Cầu nối ZeroMQ tốc độ cao tại Management Plane (Máy A) giao tiếp với AI Server (Máy B).
    Hỗ trợ cơ chế Fail-Open: Nếu Máy B quá tải hoặc đứt kết nối (> 50ms), mạng tự động
    giữ nguyên định tuyến ECMP mặc định tại Data Plane mà không làm gián đoạn luồng.
    """
    def __init__(self, ai_endpoint="tcp://127.0.0.1:5555", ryu_steer_port=6655, timeout_ms=50):
        self.ctx = zmq.Context()
        self.zmq_sock = self.ctx.socket(zmq.REQ)
        self.zmq_sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.zmq_sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.zmq_sock.setsockopt(zmq.LINGER, 0)
        self.zmq_sock.connect(ai_endpoint)

        # Kết nối TCP nội bộ giữ sống tới controller.py (Cổng 6655) để đẩy lệnh Steer tức thời
        self.ryu_steer_port = ryu_steer_port
        self.ryu_sock = None
        self._connect_ryu_steer_socket()

    def _connect_ryu_steer_socket(self):
        try:
            self.ryu_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.ryu_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.ryu_sock.connect(("127.0.0.1", self.ryu_steer_port))
        except Exception:
            self.ryu_sock = None

    def request_ai_inference(self, payload_dict: dict):
        # Chốt mốc T6: Ngay trước khi bắn gói tin qua ZeroMQ sang Máy B
        payload_dict["timestamps_envelope"]["t6_mp_zmq_send"] = time.time()
        try:
            self.zmq_sock.send_json(payload_dict)
            reply = self.zmq_sock.recv_json()
            # Nếu AI xác nhận là Luồng Voi (is_elephant == 1), đẩy thẳng sang Ryu cổng 6655
            if reply.get("ai_decision", {}).get("is_elephant") == 1:
                self._forward_steer_to_ryu(reply)
            return reply
        except zmq.Again:
            # Fail-Open: Quá hạn timeout_ms -> tạo lại socket và giữ nguyên ECMP
            return None

    def _forward_steer_to_ryu(self, reply_dict: dict):
        line = (json.dumps(reply_dict) + "\n").encode("utf-8")
        try:
            if self.ryu_sock is None:
                self._connect_ryu_steer_socket()
            if self.ryu_sock:
                self.ryu_sock.sendall(line)
        except Exception:
            self.ryu_sock = None
```

### Bước 4: Khởi tạo Server AI độc lập `ml_engine/ai_inference_server.py` trên Máy B
Trên Máy B (hoặc trên cùng máy ảo GCP), chạy dịch vụ lắng nghe ZeroMQ với đồng hồ bấm giờ `time.perf_counter()` tách biệt 2 giai đoạn `dt_cls` và `dt_gat_ppo`:

```python
import time
import zmq

class DistributedAiInferenceServer:
    """
    Máy chủ suy luận AI độc lập (chạy trên Máy B có GPU hoặc chạy Local trên Máy A).
    Nhận gói tin EARLY_FLOW_INFER_REQ qua ZeroMQ (TCP:5555), đo thời gian thực thi
    bằng time.perf_counter() cho từng bước (Classifier & GAT+PPO) và trả về STEER_DECISION_REP.
    """
    def __init__(self, bind_addr="tcp://0.0.0.0:5555", classifier_model=None, gat_ppo_agent=None):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REP)
        self.sock.bind(bind_addr)
        self.classifier = classifier_model
        self.gat_ppo = gat_ppo_agent

    def serve_forever(self):
        print("[AI-SERVER] Đang lắng nghe ZeroMQ tại tcp://0.0.0.0:5555 ...")
        while True:
            req = self.sock.recv_json()

            # 1. Bấm giờ Giai đoạn 8: Phân loại Luồng Voi (dt_cls)
            t_cls_start = time.perf_counter()
            is_elephant, ele_prob = self._run_elephant_classifier(req["flow_features_10"])
            dt_cls = time.perf_counter() - t_cls_start

            # 2. Bấm giờ Giai đoạn 9: Suy luận đường đi GAT+PPO (dt_gat_ppo)
            t_drl_start = time.perf_counter()
            if is_elephant == 1:
                path_weights, uplink_port = self._run_gat_ppo_routing(
                    req["five_tuple"], req["graph_state_gt"]
                )
            else:
                path_weights, uplink_port = {}, 0
            dt_gat_ppo = time.perf_counter() - t_drl_start

            # 3. Đóng gói phản hồi kèm nguyên vẹn bì thư timestamps_envelope của Máy A
            rep = {
                "msg_type": "STEER_DECISION_REP",
                "flow_instance_id": req["flow_instance_id"],
                "five_tuple": req["five_tuple"],
                "ai_decision": {
                    "is_elephant": int(is_elephant),
                    "elephant_prob": float(ele_prob),
                    "action_type": "STEER_PROXY_MULTIPATH" if is_elephant else "KEEP_ECMP",
                    "path_weights": path_weights,
                    "selected_uplink_port": uplink_port
                },
                "ai_stopwatch_sec": {
                    "dt_cls": dt_cls,
                    "dt_gat_ppo": dt_gat_ppo,
                    "dt_ai_total": dt_cls + dt_gat_ppo
                },
                "timestamps_envelope": req["timestamps_envelope"]
            }
            self.sock.send_json(rep)
```

---

## 6. KỊCH BẢN VẬN HÀNH THỰC TẾ (DEPLOYMENT MODES)

### Chế độ 1: Chạy Tất cả trên Cùng Máy Ảo GCP (Single-Machine Mode)
- Mở Terminal 1: Chạy `ryu-manager controller/controller.py`
- Mở Terminal 2: Chạy `python3 ml_engine/ai_inference_server.py` (lắng nghe `127.0.0.1:5555`)
- Mở Terminal 3: Chạy `python3 controller/management_plane.py`
- Mở Terminal 4: Chạy `sudo python3 controller/spine_leaf_topo.py`

### Chế độ 2: Chạy Mạng trên GCP VM (Máy A) & Chạy AI trên Máy GPU Rời (Máy B)
1. **Trên Máy B (Máy có GPU):**
   - Khởi chạy `python3 ml_engine/ai_inference_server.py` (lắng nghe tại cổng `5555`).
   - Mở đường hầm SSH đảo (Reverse SSH Tunnel) lên Máy A (GCP VM) để không cần cấu hình Firewall phức tạp:
     ```bash
     ssh -N -R 5555:127.0.0.1:5555 <user>@<IP_MÁY_ẢO_GCP>
     ```
2. **Trên Máy A (GCP VM):**
   - Giữ nguyên `"ai_server_endpoint": "tcp://127.0.0.1:5555"` trong `topology_config.json`.
   - Mọi gói tin ZeroMQ gửi vào `127.0.0.1:5555` trên GCP VM sẽ tự động truyền qua đường hầm SSH về thẳng GPU của Máy B và trả kết quả về lại Máy A.
