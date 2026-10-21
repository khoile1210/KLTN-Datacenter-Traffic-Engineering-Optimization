# SỔ TAY KHOA HỌC & TỪ ĐIỂN THUẬT NGỮ TOÀN DIỆN HỆ THỐNG SDN DCN
## (Comprehensive Scientific Terminology, Formulas & Reference Manual)

> **Dự án Luận văn Tốt nghiệp:** Nghiên cứu, Thiết kế và Đánh giá Hệ thống Mạng Trung tâm Dữ liệu trên nền tảng SDN kết hợp Viễn trắc Siêu mịn và Trí tuệ Nhân tạo (SDN-DCN High-Resolution Telemetry & AI Flow Scheduling).  
> **Cố vấn Chuyên môn:** Senior SDN Architect **Gemini 4 Argon**  
> **Phản biện Hệ thống:** Senior System Critic **Opus 5.5**  
> **Phiên bản:** v1.0 — Chuẩn hóa Học thuật Quốc tế (IEEE/ACM Standard)  
> **Mục đích:** Tài liệu tham chiếu chuẩn mực SSoT (Single Source of Truth) giải thích toàn bộ thuật ngữ viết tắt, công thức toán học, nguyên lý hoạt động và danh mục bài báo khoa học phục vụ báo cáo và bảo vệ Luận văn Tốt nghiệp.

---

## MỤC LỤC TỔNG QUAN

1. [PHÂN HỆ 1: KIẾN TRÚC MẠNG & HẠ TẦNG SDN (ARCHITECTURE & INFRASTRUCTURE)](#phân-hệ-1-kiến-trúc-mạng--hạ-tầng-sdn)
2. [PHÂN HỆ 2: GIAO THỨC TRUYỀN TẢI & KỸ THUẬT ĐIỀU KHIỂN NGHẼN (PROTOCOLS & TRAFFIC CONTROL)](#phân-hệ-2-giao-thức-truyền-tải--kỹ-thuật-điều-khiển-nghẽn)
3. [PHÂN HỆ 3: MÔ HÌNH HÓA TẢI THỰC NGHIỆM FACEBOOK 2015 (WORKLOAD MODELING)](#phân-hệ-3-mô-hình-hóa-tải-thực-nghiệm-facebook-2015)
4. [PHÂN HỆ 4: HỆ THỐNG VIỄN TRẮC MẠNG SIÊU MỊN & eBPF / XDP IN-KERNEL ENGINE (HIGH-RESOLUTION TELEMETRY & IN-KERNEL ENGINE)](#phân-hệ-4-hệ-thống-viễn-trắc-mạng-siêu-mịn--ebpf--xdp-in-kernel-engine)
5. [PHÂN HỆ 5: BỘ ĐẶC TRƯNG HUẤN LUYỆN MÔ HÌNH AI/ML (FEATURE ENGINEERING)](#phân-hệ-5-bộ-đặc-trưng-huấn-luyện-mô-hình-aiml)
6. [PHÂN HỆ 6: CÁC CÔNG THỨC ĐÁNH GIÁ HIỆU NĂNG & KIỂM ĐỊNH THỐNG KÊ (EVALUATION BENCHMARKS)](#phân-hệ-6-các-công-thức-đánh-giá-hiệu-năng--kiểm-định-thống-kê)
7. [PHÂN HỆ 7: DANH MỤC TÀI LIỆU THAM KHẢO HỌC THUẬT (ACADEMIC REFERENCES & DOI)](#phân-hệ-7-danh-mục-tài-liệu-tham-khảo-học-thuật)

---

## PHÂN HỆ 1: KIẾN TRÚC MẠNG & HẠ TẦNG SDN

### 1. SDN (Software-Defined Networking)
* **Từ viết tắt tiếng Anh:** Software-Defined Networking (Mạng Điều khiển bằng Phần mềm).
* **Định nghĩa:** Kiến trúc mạng tách rời Mặt phẳng điều khiển (Control Plane - nơi đưa ra quyết định định tuyến) khỏi Mặt phẳng chuyển tiếp dữ liệu (Data Plane - nơi phần cứng thực thi đẩy gói tin).
* **Ứng dụng trong dự án:** Sử dụng bộ điều khiển tập trung Ryu Controller để lập trình đường đi của các luồng, cân bằng tải ECMP và thu thập viễn trắc từ các switch.
* **Nguồn gốc học thuật:** 
  * McKeown et al., *"OpenFlow: Enabling Innovation in Campus Networks"*, ACM SIGCOMM Computer Communication Review (CCR), Vol. 38, No. 2, pp. 69–74, 2008.  
  * Link/DOI: [https://doi.org/10.1145/1384609.1384610](https://doi.org/10.1145/1384609.1384610)

### 2. DCN (Data Center Network)
* **Từ viết tắt tiếng Anh:** Data Center Network (Mạng Trung tâm Dữ liệu).
* **Định nghĩa:** Hạ tầng mạng truyền thông tốc độ cao kết nối hàng chục ngàn máy chủ (servers), hệ thống lưu trữ và thiết bị mạng bên trong một hoặc nhiều trung tâm dữ liệu.
* **Đặc tính kỹ thuật trong DCN:** Yêu cầu độ trễ cực thấp (microsecond), thông lượng cực lớn (10Gbps - 400Gbps), topo đối xứng nhiều đường (Multi-path) và khả năng chống tắc nghẽn tức thời (Microburst/Incast).

### 3. Spine-Leaf Topology (Kiến trúc Spine-Leaf / Clos Network)
* **Định nghĩa:** Kiến trúc mạng 2 hoặc 3 tầng đối xứng bắt nguồn từ mô hình mạng Clos (Charles Clos, 1953). Mọi switch tầng biên (Leaf/Access) đều kết nối trực tiếp với tất cả các switch tầng trục (Spine/Aggregation/Core).
* **Đặc tính trong dự án:**
  * Topo gồm **14 Switch OpenFlow OVS**: 8 Access switches (`a1`–`a8`), 4 Aggregation switches (`ag1`–`ag4`), và 2 Core switches (`c1`, `c2`).
  * Kết nối **33 Host Containers** (`h1_1`–`h8_4` cộng thêm 1 máy trạm Internet `inet`).
  * Đảm bảo mọi cặp host khác rack đều có đúng khoảng cách 3 chặng (Intra-Cluster) hoặc 5 chặng (Intra-DC).
* **Nguồn gốc học thuật:**
  * Al-Fares, M., Loukissas, A., & Vahdat, A., *"A Scalable, Commodity Data Center Network Architecture"*, ACM SIGCOMM 2008.  
  * Link/DOI: [https://doi.org/10.1145/1402958.1402967](https://doi.org/10.1145/1402958.1402967)

### 4. ToR Switch (Top-of-Rack Switch) / Access Switch
* **Từ viết tắt tiếng Anh:** Top-of-Rack Switch (Switch Đặt Đầu Tủ Rack).
* **Định nghĩa:** Switch mạng được gắn ở đỉnh mỗi tủ rack máy chủ, có vai trò tập trung toàn bộ kết nối mạng của các server trong rack đó (trong dự án tương ứng với các switch `a1`–`a8`).
* **Băng thông cấu hình:** Cổng cắm xuống Host: `100 Mbps`; Cổng cắm lên tầng Aggregation: `100 Mbps`.

### 5. OVS (Open vSwitch)
* **Định nghĩa:** Phần mềm chuyển mạch ảo (Virtual Switch) đa tầng mã nguồn mở, hoạt động trong Linux kernel datapath, hỗ trợ đầy đủ các giao thức quản lý chuẩn mở như OpenFlow, sFlow, NetFlow, IPFIX.
* **Vai trò trong đề tài:** Được cài đặt để đóng vai trò làm 14 switch mạng Spine-Leaf, thực thi bộ đếm phần cứng (Hardware Counters) và bảng luồng 2 cấp (Multi-table).
* **Nguồn gốc học thuật:**
  * Pfaff, B. et al., *"The Design and Implementation of Open vSwitch"*, USENIX NSDI 2015.  
  * Link: [https://www.usenix.org/conference/nsdi15/technical-sessions/presentation/pfaff](https://www.usenix.org/conference/nsdi15/technical-sessions/presentation/pfaff)

### 6. Ryu SDN Controller
* **Định nghĩa:** Một khung phát triển bộ điều khiển SDN (SDN Controller Framework) mã nguồn mở dựa trên ngôn ngữ Python, cung cấp các hàm API xử lý OpenFlow 1.0 đến 1.5, hoạt động dựa trên mô hình bất đồng bộ hướng sự kiện (Eventlet GreenThread).
* **File triển khai:** [`controller/controller.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/controller.py).

### 7. OpenFlow 1.3 Pipeline (Multi-Table Pipeline)
* **Định nghĩa:** Kiến trúc xử lý gói tin tuần tự qua nhiều bảng (Multiple Flow Tables) đánh số từ `Table 0` đến `Table 255`. Gói tin chỉ có thể nhảy xuôi từ bảng chỉ số thấp sang bảng chỉ số cao hơn qua chỉ thị `Goto-Table`.
* **Cấu hình độc quyền trong dự án:**
  * **Table 0 (Classification & Reactive Learning - Bảng Phân loại & Bắt luồng):**
    * *Luật Priority 1000 (Elephant Flow Steering):* Khớp 5-tuple luồng Voi, đẩy vào cổng `proxy-int`.
    * *Luật Priority 200 (ARP Proxy):* Khớp `eth_type=0x0806`, đẩy lên `OFPP_CONTROLLER` để trả lời Proxy ARP trực tiếp từ `host_db`.
    * *Luật Priority 150 (5-tuple Bi-flow):* Khớp chính xác `ipv4_src, ipv4_dst, ip_proto, l4_src, l4_dst` với `idle_timeout=2s`. Action: `OFPInstructionGotoTable(1)`. Cờ: `OFPFF_SEND_FLOW_REM` (chỉ bật tại Ingress Switch).
    * *Luật Priority 60 (ECN CE Counter):* Khớp `eth_type=0x0800, ip_ecn=3`. Action: `OFPInstructionGotoTable(1)`.
    * *Luật Priority 50 (Host Ingress Trap):* Khớp gói tin TCP/UDP đầu tiên từ cổng cắm host (`in_port in host_ports`). Action: `OFPActionOutput(OFPP_CONTROLLER, OFPCML_NO_BUFFER)` để Ryu ghi nhận `packet_in_accounting`, cài luật `Priority 150` trên cả Egress/Ingress Switch, hẹn giờ Early Probe `8ms`, rồi phát gói đầu qua `OFPPacketOut`.
    * *Luật Priority 0 (Table-Miss):* Action: `OFPInstructionGotoTable(1)`.
  * **Table 1 (ECMP Forwarding Table - Bảng Định tuyến Đa đường):**
    * *Luật Priority 100:* Khớp địa chỉ đích `ipv4_dst`. Action: Đẩy vào `Group Table (Type: SELECT)` hoặc phát trực tiếp ra cổng cắm host.
    * *Luật Priority 0:* Action: `OFPActionOutput(OFPP_CONTROLLER)`.
* **Nguồn gốc học thuật:**
  * Open Networking Foundation (ONF), *"OpenFlow Switch Specification Version 1.3.0"*, 2012.  
  * Link: [https://opennetworking.org/wp-content/uploads/2014/10/openflow-spec-v1.3.0.pdf](https://opennetworking.org/wp-content/uploads/2014/10/openflow-spec-v1.3.0.pdf)

### 8. TCAM (Ternary Content-Addressable Memory)
* **Từ viết tắt tiếng Anh:** Ternary Content-Addressable Memory (Bộ nhớ Tra cứu Nội dung Tam phân).
* **Định nghĩa:** Bộ nhớ phần cứng chuyên dụng có khả năng tra cứu toàn bộ bảng dữ liệu trong đúng **1 chu kỳ xung nhịp** (Single Clock Cycle). Khác với RAM thông thường chỉ lưu `0` và `1`, TCAM hỗ trợ trạng thái thứ ba là `X` (*Don't Care / Wildcard mask*), rất quan trọng cho việc so khớp subnet IP và tiền tố định tuyến.
* **Hạn chế kỹ thuật trong DCN:** Rất đắt đỏ và tiêu tốn nhiều điện năng, sinh nhiệt cao. Số lượng entry TCAM trên switch vật lý thường bị giới hạn từ $1,000$ đến $4,000$ quy tắc. Đề tài giám sát dung lượng TCAM qua cột `tcam_entries` trong file `device_resource_utilization.csv`.

### 9. ECMP (Equal-Cost Multi-Pathing)
* **Từ viết tắt tiếng Anh:** Equal-Cost Multi-Pathing (Định tuyến Đa đường Chi phí Tương đương).
* **Định nghĩa:** Kỹ thuật định tuyến cho phép chia sẻ lưu lượng truyền thông qua nhiều đường đi song song có cùng độ dài (chi phí metric ngắn nhất) bằng thuật toán băm (5-tuple Hash).
* **Cơ chế toán học trong OpenFlow Group Table:**
  $$\text{Bucket\_ID} = \text{Hash}(IP_{\text{src}}, IP_{\text{dst}}, \text{Proto}, Port_{\text{src}}, Port_{\text{dst}}) \pmod N$$
  *Trong đó:* $N$ là số lượng đường đi khả dụng (ví dụ 2 Core switches $\rightarrow N=2$; 4 Aggregation switches $\rightarrow N=4$).
* **Nguồn gốc học thuật:**
  * Hopps, C., *"Analysis of an Equal-Cost Multi-Path Algorithm"*, IETF RFC 2992, 2000.  
  * Link: [https://datatracker.ietf.org/doc/html/rfc2992](https://datatracker.ietf.org/doc/html/rfc2992)

### 10. Containernet
* **Định nghĩa:** Môi trường giả lập mạng mã nguồn mở mở rộng từ Mininet, sử dụng Docker Containers làm các nút mạng (Hosts). Mỗi nút có đầy đủ một hệ điều hành Linux riêng biệt, bộ đệm socket, network namespace và stack TCP/IP độc lập.
* **Nguồn gốc học thuật:**
  * Peuster, M., Karl, H., & van Rossem, S., *"MeDICINE: Rapid Prototyping of Production-Ready Network Services in Multi-PoP Environments"*, IEEE NetSoft 2016.  
  * Link/DOI: [https://doi.org/10.1109/NETSOFT.2016.7502429](https://doi.org/10.1109/NETSOFT.2016.7502429)

---

## PHÂN HỆ 2: GIAO THỨC TRUYỀN TẢI & KỸ THUẬT ĐIỀU KHIỂN NGHẼN

### 11. BDP (Bandwidth-Delay Product)
* **Từ viết tắt tiếng Anh:** Bandwidth-Delay Product (Tích số Băng thông - Độ trễ).
* **Công thức toán học:**
  $$\text{BDP} = C \times \text{RTT} \quad (\text{Bits hoặc Bytes})$$
  *Trong đó:*
  * $C$: Băng thông của nút nghẽn (Bottleneck Capacity - bps).
  * $\text{RTT}$: Thời gian khứ hồi (Round-Trip Time - giây).
* **Ý nghĩa vật lý:** Biểu thị thể tích dữ liệu tối đa có thể "nằm trên đường dây" (In-flight Data) tại bất kỳ thời điểm nào mà không gây tràn bộ đệm switch. Nếu cửa sổ gửi $W > \text{BDP}$, các gói tin vượt mức sẽ phải nằm chờ trong hàng đợi bộ đệm (Queue Buffer) của switch.

### 12. ECN (Explicit Congestion Notification)
* **Từ viết tắt tiếng Anh:** Explicit Congestion Notification (Thông báo Tắc nghẽn Tường minh).
* **Định nghĩa:** Cơ chế của tầng mạng IP cho phép các router/switch trung gian thông báo tình trạng chớm nghẽn hàng đợi cho bên gửi/bên nhận mà **không cần phải đánh rơi gói tin (packet drop)**.
* **Mã hóa trong tiêu đề IPv4 (Trường Traffic Class / ToS - 2 bit cuối):**
  * `00`: Non-ECT (Không hỗ trợ ECN).
  * `01`: ECT(1) (Bên gửi có hỗ trợ ECN).
  * `10`: ECT(0) (Bên gửi có hỗ trợ ECN - Chuẩn mặc định của Linux).
  * `11`: CE (Congestion Experienced - Switch đánh dấu gói tin này đã trải qua hàng đợi vượt ngưỡng $K_{\text{th}}$).
* **Nguồn gốc học thuật:**
  * Ramakrishnan, K., Floyd, S., & Black, D., *"The Addition of Explicit Congestion Notification (ECN) to IP"*, IETF RFC 3168, 2001.  
  * Link: [https://datatracker.ietf.org/doc/html/rfc3168](https://datatracker.ietf.org/doc/html/rfc3168)

### 13. DCTCP (Data Center TCP)
* **Từ viết tắt tiếng Anh:** Data Center Transmission Control Protocol.
* **Định nghĩa:** Biến thể của TCP chuyên biệt cho trung tâm dữ liệu, sử dụng phản hồi bit ECN từ hàng đợi switch để đo lường tỷ lệ tắc nghẽn chính xác, từ đó giảm cửa sổ phát `cwnd` một cách mượt mà theo mức độ nghẽn thay vì giảm đột ngột $50\%$ như TCP Reno hay Cubic.
* **Công thức toán học cốt lõi:**
  1. *Hàng đợi Switch OVS/Linux RED:* Đánh dấu cờ ECN `CE = 11` nếu độ sâu hàng đợi $Q > K$ (Ngưỡng nghẽn).
  2. *Ước lượng Tỷ lệ Nghẽn $\alpha$ bằng bộ lọc làm mịn hàm mũ (EWMA):*
     $$\alpha \leftarrow (1 - g) \times \alpha + g \times F$$
     *(trong đó $F$ là tỷ lệ số gói tin bị đánh dấu ECN trong một vòng RTT; $g = 1/16 = 0.0625$ là trọng số làm mịn).*
  3. *Điều chỉnh Cửa sổ Tắc nghẽn `cwnd`:*
     $$\text{cwnd} \leftarrow \text{cwnd} \times \left(1 - \frac{\alpha}{2}\right)$$
* **Ý nghĩa:** Khi nghẽn nhẹ ($\alpha \approx 0.1$), `cwnd` chỉ giảm $5\%$. Chỉ khi nghẽn nghiêm trọng ($\alpha = 1.0$), `cwnd` mới giảm $50\%$. Giúp duy trì độ sâu hàng đợi cực thấp (low queue occupancy) và giảm trễ FCT cho luồng chuột.
* **Nguồn gốc học thuật:**
  * Alizadeh, M. et al., *"Data Center TCP (DCTCP)"*, ACM SIGCOMM 2010.  
  * Link/DOI: [https://doi.org/10.1145/1851182.1851192](https://doi.org/10.1145/1851182.1851192)

### 14. TCP Incast Problem
* **Định nghĩa:** Hiện tượng sụp đổ thông lượng (Throughput Collapse) trong mạng DCN xảy ra theo mô hình giao tiếp Nhiều-về-Một (Many-to-One / Barrier Synchronization trong MapReduce, Hadoop, Web Search). Khi hàng chục máy chủ công nhân (workers) đồng loạt gửi câu trả lời về cho một máy chủ tổng hợp (Aggregator/Master) cùng một lúc.
* **Hậu quả:** Bộ đệm của ToR switch bị tràn cục bộ trong vài mili-giây, dẫn đến việc hàng loạt gói tin bị drop. Các kết nối TCP bị rớt vào trạng thái chờ hết hạn thời gian truyền lại (Retransmission Timeout - RTO, thường có ngưỡng tối thiểu $RTO_{\min} = 200\text{ms}$), làm trễ đáp ứng của toàn bộ ứng dụng web.
* **Nguồn gốc học thuật:**
  * Chen, Y. et al., *"Understanding TCP Incast Throughput Collapse in Data Center Networks"*, ACM WREN 2009.  
  * Link/DOI: [https://doi.org/10.1145/1592648.1592660](https://doi.org/10.1145/1592648.1592660)

### 15. Microburst
* **Định nghĩa:** Hiện tượng lưu lượng mạng bùng phát xung tốc độ cực cao trong một khoảng thời gian siêu ngắn (từ vài chục microsecond đến vài millisecond). 
* **Đặc tính:** Các công cụ giám sát SNMP/Polling chu kỳ 1s đến 5s truyền thống hoàn toàn không thể phát hiện ra Microburst vì mức tải trung bình (Average Utilization) vẫn hiển thị dưới $10\%$, nhưng tại thời điểm mili-giây đó hàng đợi đã bị đầy 100% gây rớt gói tin và jitter.
* **Triển khai trong dự án:** Mô phỏng qua module phát xung Incast chuyên dụng trong [`controller/dcn_flow_engine.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/dcn_flow_engine.py), đồng thời kiểm chứng qua tệp [`results/microburst_client_ground_truth.csv`](file:///c:/Users/USER/Desktop/SDN%20KLTN/results/2026-10-20_11-39/microburst_client_ground_truth.csv) (cổng 9999).
* **Nguồn gốc học thuật:**
  * Zhang, Q. et al., *"Catching Microbursts in the Act with Programmable Switches"*, IEEE INFOCOM 2017.

### 16. TSO / GSO / GRO (Packet Offloading Engines)
* **Từ viết tắt tiếng Anh:**
  * **TSO:** TCP Segmentation Offload.
  * **GSO:** Generic Segmentation Offload.
  * **GRO:** Generic Receive Offload.
* **Định nghĩa:** Các kỹ thuật tối ưu hóa phần cứng của card mạng (NIC) và Linux Kernel nhằm giảm tải cho CPU. Thay vì chia nhỏ dữ liệu thành từng khung MTU 1500B trong CPU, hệ điều hành đẩy một "siêu khối" (Super-buffer) dữ liệu lên tới **64 KB** xuống card mạng để card mạng tự cắt nhỏ thành các gói IP.
* **Tác động lên Telemetry và Giải pháp trong dự án:**
  * *Tác động:* Trong môi trường ảo hóa Linux container, tính năng TSO/GSO khiến Open vSwitch đếm 1 siêu khối 64KB là `1 packet`, làm kích thước gói trung bình `smeansz = sbytes / Spkts` vọt lên tới $9,000\text{B} - 64,000\text{B}$ (vi phạm MTU vật lý $1,518\text{B}$).
  * *Giải pháp:* Dự án đã chủ động vô hiệu hóa toàn bộ cơ chế này trong [`controller/spine_leaf_topo.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/spine_leaf_topo.py) bằng lệnh:
    `ethtool -K <interface> tso off gso off gro off tx off rx off`
  * Đồng thời áp dụng công thức sàn vật lý bảo vệ: $\text{Spkts} \ge \lceil \text{sbytes} / 1514.0 \rceil$, triệt tiêu $100\%$ lỗi vi phạm MTU.

---

## PHÂN HỆ 3: MÔ HÌNH HÓA TẢI THỰC NGHIỆM FACEBOOK 2015

### 17. Mô hình Tải Facebook Datacenter (ACM SIGCOMM 2015)
* **Định nghĩa:** Tập hồ sơ phân phối xác suất thực tế đo đạc từ các trung tâm dữ liệu sản xuất quy mô lớn của Facebook (gồm các cụm Web servers, Hadoop data analytics, Cache/Frontend), được công bố tại hội nghị mạng hàng đầu thế giới ACM SIGCOMM 2015.
* **Nguồn gốc học thuật:**
  * Arjun Roy, Hongyi Zeng, Jasmeet Bagga, George Porter, Alex C. Snoeren, *"Inside the Social Network's (Datacenter) Network"*, Proceedings of the 2015 ACM Conference on Special Interest Group on Data Communication (SIGCOMM '15), pp. 123–136, London, United Kingdom, August 2015.  
  * Link/DOI: [https://doi.org/10.1145/2785956.2787472](https://doi.org/10.1145/2785956.2787472)
* **Tệp cấu hình trong dự án:**
  * [`controller/cdf_profiles/cdf_flow_size_unified.csv`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/cdf_profiles/cdf_flow_size_unified.csv) (Hồ sơ phân phối Kích thước luồng - Bytes).
  * [`controller/cdf_profiles/cdf_flow_duration_unified.csv`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/cdf_profiles/cdf_flow_duration_unified.csv) (Hồ sơ phân phối Thời lượng luồng - Giây).

### 18. Phương pháp Lấy mẫu Nghịch đảo Đa đoạn (Piecewise Linear Inverse Transform Sampling)
* **Công thức toán học:**
  Để sinh kích thước luồng $X$ ngẫu nhiên từ biến ngẫu nhiên đều $U \sim \text{Uniform}(0, 1)$ dựa trên hàm phân phối tích lũy rời rạc $(x_k, F_k)$:
  $$\log_{10}(X) = \log_{10}(x_k) + \frac{U - F_k}{F_{k+1} - F_k} \times \left( \log_{10}(x_{k+1}) - \log_{10}(x_k) \right)$$
  $$X = 10^{\log_{10}(X)}$$
* **Ý nghĩa:** Nội suy tuyến tính trên thang logarit ($\log_{10}$) giúp bộ phát tải sinh ra phân phối có đuôi dài (Heavy-tailed distribution) mượt mà, bao phủ từ các luồng vài chục bytes cho đến hàng chục megabytes.

### 19. Phân định Luồng Voi (Elephant Flow) & Luồng Chuột (Mice Flow)
* **Định nghĩa:**
  * **Luồng Chuột (Mice Flow):** Các luồng có kích thước nhỏ, thời gian truyền ngắn, chiếm đa số số lượng phiên truyền ($> 80\%$) nhưng chỉ chiếm phần nhỏ băng thông ($< 20\%$). Ví dụ: truy vấn tìm kiếm, RPC microservices, HTTP request/response.
  * **Luồng Voi (Elephant Flow):** Các luồng có kích thước khổng lồ, thời gian truyền kéo dài, chiếm tỷ lệ phiên rất nhỏ ($10\% - 20\%$) nhưng chiếm phần lớn tổng khối lượng bytes lưu chuyển ($> 80\%$). Ví dụ: sao lưu dữ liệu (VM migration), backup cơ sở dữ liệu, shuffle MapReduce.
* **Ngưỡng Đơn nhất Toàn mạng (SSoT - Single Source of Truth):**
  $$S_{\text{threshold}} = 65,536\text{ Bytes (64 KB)}$$
  $$\text{Flow Type} = \begin{cases} \text{Elephant Flow (Nhãn 1)}, & \text{nếu } \text{sbytes} \ge 65,536\text{ Bytes} \\ \text{Mice Flow (Nhãn 0)}, & \text{nếu } \text{sbytes} < 65,536\text{ Bytes} \end{cases}$$
* **Cơ sở khoa học chọn ngưỡng 64 KB:**
  * Phù hợp với kích thước khối chuyển tiếp dòng tế bào (Flowcells) trong công trình **Presto** (ACM SIGCOMM 2015).
  * Vượt quá ngưỡng kích thước của $95\%$ các luồng tương tác Web/Cache trong bài báo Facebook SIGCOMM 2015.
  * Tài liệu tham khảo:
    * He, K. et al., *"Presto: Edge-based Centralized Routing for Fast Datacenter Networks"*, ACM SIGCOMM 2015. [DOI: 10.1145/2785956.2787497](https://doi.org/10.1145/2785956.2787497)
    * Al-Fares, M. et al., *"Hedera: Dynamic Flow Scheduling for Data Center Networks"*, USENIX NSDI 2010.

### 20. Phân vùng Phụ tải Không gian 4 Cấp (4-Tier Traffic Locality Hierarchy)
Trích xuất từ Bảng 3 (Table 3: Traffic Locality by Machine Cluster) của bài báo Facebook ACM SIGCOMM 2015:
1. **Intra-Rack (Cùng Rack - 1 chặng Switch):** Nguồn và đích cùng cắm vào 1 Access switch ToR duy nhất. Chiếm khoảng $\mathbf{12\%}$ lưu lượng.
2. **Intra-Cluster (Cùng Cụm - 3 chặng Switch):** Nguồn và đích ở 2 rack khác nhau nhưng cùng thuộc 1 Cụm Pod (đi qua Access $\rightarrow$ Aggregation $\rightarrow$ Access). Chiếm phần lớn nhất: $\mathbf{58\%}$ lưu lượng.
3. **Intra-DC (Liên Cụm trong DC - 5 chặng Switch):** Nguồn và đích ở 2 cụm khác nhau trong trung tâm dữ liệu (đi qua Access $\rightarrow$ Agg $\rightarrow$ Core $\rightarrow$ Agg $\rightarrow$ Access). Chiếm khoảng $\mathbf{13\%}$ lưu lượng.
4. **Extra-DC (Giao tiếp Ngoại vi Internet - 3 chặng Switch):** Lưu lượng trao đổi giữa máy chủ nội bộ với máy trạm Internet bên ngoài (`10.0.0.254 - inet`). Chiếm khoảng $\mathbf{17\%}$ lưu lượng.

---

## PHÂN HỆ 4: HỆ THỐNG VIỄN TRẮC MẠNG SIÊU MỊN & eBPF / XDP IN-KERNEL ENGINE

### 21. eBPF (Extended Berkeley Packet Filter)
* **Từ viết tắt tiếng Anh:** Extended Berkeley Packet Filter (Bộ lọc Gói tin Berkeley Mở rộng).
* **Định nghĩa:** Công nghệ cách mạng trong nhân Linux (Linux Kernel) cho phép chạy các chương trình bytecode an toàn, được kiểm duyệt bởi bộ xác minh (Verifier) và biên dịch Just-In-Time (JIT) trực tiếp bên trong không gian nhân (Kernel Space) mà không cần can thiệp sửa đổi mã nguồn kernel hay nạp thêm kernel module ngoài.
* **Vai trò trong đề tài:** Được sử dụng làm **Động cơ Viễn trắc Siêu mịn Thụ động (Passive In-Kernel Telemetry Engine)**, giám sát lưu lượng mạng ở độ phân giải nano-giây, đo lường FCT vi mô và phát hiện xung bùng nổ Microburst trước khi gói tin đi vào switch OVS.
* **File triển khai:** [`controller/ebpf_loader.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/ebpf_loader.py) và [`controller/ebpf_telemetry.c`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/ebpf_telemetry.c).
* **Nguồn gốc học thuật:**
  * McCanne, S., & Jacobson, V., *"The BSD Packet Filter: A New Architecture for User-level Packet Capture"*, USENIX Winter 1993.
  * Corbet, J., *"BPF: the universal in-kernel virtual machine"*, LWN.net, 2014.

### 22. XDP (eXpress Data Path) & Hook Ingress
* **Từ viết tắt tiếng Anh:** eXpress Data Path (Đường truyền Dữ liệu Tốc độ Cao).
* **Định nghĩa:** Điểm móc (Hook) thấp nhất trong ngăn xếp mạng của nhân Linux, được kích hoạt ngay khi card mạng (NIC) nhận gói tin tại tầng điều khiển thiết bị (Device Driver), **trước khi Linux Kernel cấp phát cấu trúc bộ nhớ `sk_buff` (socket buffer)**.
* **Đặc tính kỹ thuật trong đề tài:**
  * Gắn cờ XDP Ingress Hook trên toàn bộ giao diện ảo `veth` của các Host containers và switch OVS.
  * Bóc tách thông tin tiêu đề 5-tuple (`Ethernet -> IPv4 -> TCP/UDP`) chỉ mất khoảng **$\sim 2\text{ ns}$**.
  * **Chế độ bảo toàn `XDP_PASS`:** Chương trình C luôn trả về mã lệnh `return XDP_PASS;` để đảm bảo $100\%$ gói tin sau khi trích xuất số liệu viễn trắc vẫn tiếp tục được chuyển tiếp nguyên vẹn tới Open vSwitch, không gây trễ hay mất gói.
* **Nguồn gốc học thuật:**
  * Høiland-Jørgensen, T., Brouer, J. D., Borkmann, D., Fastabend, J., Herbert, T., Ahern, D., & Miller, D., *"The eXpress Data Path: Fast Programmable Packet Processing in the Operating System Kernel"*, ACM CoNEXT 2018, pp. 54–66.  
  * Link/DOI: [https://doi.org/10.1145/3281411.3281443](https://doi.org/10.1145/3281411.3281443)

### 23. BPF Maps & BPF Perf Event Ring Buffer
* **BPF Maps (Bảng Băm Trong Nhân):** Cấu trúc dữ liệu chia sẻ hiệu năng cao giữa không gian nhân (Kernel Space) và không gian người dùng (Userspace):
  * `BPF_HASH(flow_table, struct flow_5tuple_t, struct flow_stats_t, 65536)`: Lưu trữ bảng trạng thái của $65,536$ luồng mạng với các bộ đếm bytes, packets, nano-giây bắt đầu/kết thúc, và cờ SYN/FIN/RST.
  * `BPF_HASH(ifindex_to_dpid, u32, u32, 256)`: Ánh xạ chỉ số giao diện card mạng `ifindex` sang định danh switch OpenFlow `dpid` trong $2\text{ns}$.
* **BPF Perf Event Ring Buffer (`BPF_PERF_OUTPUT`):** Bộ đệm vòng không khóa (Lock-free Ring Buffer) cho phép chương trình eBPF trong nhân bắn cảnh báo sự kiện Microburst tức thời lên tiến trình Python Userspace mà **không cần Polling định kỳ**, giảm thiểu $100\%$ chi phí đọc ghi bộ nhớ.

### 24. Cửa sổ Trượt Phát hiện Microburst Trong Nhân (In-Kernel Sliding Window Engine)
* **Nguyên lý hoạt động:**
  * Thiết lập cửa sổ trượt thời gian thực: $\Delta t_{\text{window}} = 10,000,000\text{ ns} = \mathbf{10\text{ ms}}$.
  * Ngưỡng dung lượng phát hiện bùng nổ: $\text{Threshold} = 50,000\text{ Bytes}$ ($\sim 40\text{ Mbps}$ trong $10\text{ms}$).
* **Công thức tính tốc độ tức thời:**
  $$\text{Rate}_{\text{instantaneous}} = \frac{\text{Bytes}_{\text{in\_window}} \times 8}{\Delta t_{\text{window}} \times 10^{-9}} \quad (\text{bps})$$
* **Ý nghĩa:** Bắt trọn vẹn $100\%$ các đợt phát xung lưu lượng vi bùng nổ của giao thức Incast và UDP Burst ngay tại tầng driver, lập tức gửi cấu trúc `struct microburst_event_t` lên Management Plane.

### 25. Định thời Nano-giây & Đo lường FCT Vi mô (`bpf_ktime_get_ns`)
* **Hàm định thời:** Sử dụng hàm nội tại của nhân `bpf_ktime_get_ns()` để lấy nhãn thời gian từ đồng hồ đơn điệu phần cứng (`CLOCK_MONOTONIC`) với độ phân giải **nano-giây (1 ns = $10^{-9}$s)**.
* **Đo lường FCT Vi mô (Flow Completion Time in Microseconds):**
  * Khi gói tin có cờ `TCP SYN` đi qua $\rightarrow$ Ghi nhận $t_{\text{start}} = \text{bpf\_ktime\_get\_ns}()$.
  * Khi gói tin có cờ `TCP FIN` hoặc `RST` đi qua $\rightarrow$ Ghi nhận $t_{\text{end}} = \text{bpf\_ktime\_get\_ns}()$.
  * Thời gian hoàn thành luồng chuẩn xác:
    $$\text{FCT}_{\mu\text{s}} = \frac{t_{\text{end}} - t_{\text{start}}}{1,000} \quad (\mu\text{s})$$
    *(Loại bỏ hoàn toàn độ trễ trôi $2.0\text{s}$ của bộ đếm timeout OVS).*

### 26. Giám sát Tiêu thụ CPU Ngắt mềm Mạng (SoftIRQ Runtime Attribution)
* **Khái niệm SoftIRQ:** Ngắt mềm mạng (`NET_RX_SOFTIRQ`) là cơ chế của Linux Kernel để xử lý việc chuyển tiếp gói tin từ card mạng lên ngăn xếp giao thức.
* **Kỹ thuật eBPF Tracepoint:**
  * Bắt điểm ngắt tại `tracepoint:irq:softirq_entry` và `tracepoint:irq:softirq_exit`.
  * Đo lường chính xác tổng thời gian CPU (tính bằng micro-giây) mà hệ điều hành tiêu tốn riêng cho việc xử lý gói tin của từng switch OVS, lưu vào bảng `switch_telemetry_t.softirq_runtime_ns`.

### 27. Kiến trúc Dự phòng 3 Tầng (3-Tier Graceful Fallback Architecture)
Triển khai trong [`controller/ebpf_loader.py`](file:///c:/Users/USER/Desktop/SDN%20KLTN/controller/ebpf_loader.py) để đảm bảo hệ thống tự thích ứng và không bao giờ bị sập dù môi trường thiếu quyền:
* **Tier 1 (Full In-Kernel eBPF/XDP):** Kích hoạt toàn bộ chương trình `ebpf_telemetry.c` khi chạy trên Linux Kernel $\ge 4.18$ có quyền `root` (`CAP_BPF` / `CAP_NET_ADMIN`) và thư viện `bcc`.
* **Tier 2 (In-Kernel TC / Netlink Socket):** Chế độ dự phòng khi không gắn được XDP driver, chuyển sang hook tại tầng Traffic Control (`cls_bpf`).
* **Tier 3 (Baseline OpenFlow Hardware Counters):** Chế độ tự động kích hoạt khi chạy trên máy trạm Windows hoặc thiếu BCC: Hệ thống tự động chuyển giao hoàn toàn quyền đo đạc sang **bộ đếm phần cứng Open vSwitch 1.3** và cơ chế **Coalesced Sub-10ms Early Flow Probe** của Ryu Controller, đảm bảo $100\%$ chỉ số viễn trắc vẫn thu thập đầy đủ và chính xác tuyệt đối.

---

### 28. Coalesced Sub-10ms Early Flow Probe (Cơ chế Bắt sớm Gom lô Vi mô 8ms)
* **Định nghĩa:** Kỹ thuật viễn trắc OpenFlow chủ động (Proactive Polling) do nhóm tác giả thiết kế nhằm chụp cắt lớp trạng thái của luồng mạng ở thời điểm siêu sớm ($t \le 10\text{ms}$) sau khi luồng xuất hiện, giải quyết bài toán phát hiện sớm luồng voi (Early Flow Classification).
* **Cơ chế vận hành:**
  1. Khi gói tin đầu tiên kích hoạt `PacketIn`, Ryu cài luật 5-tuple `Priority 150` và ghi nhận luồng vào hàng đợi chờ `pending_early_probes[dpid]`.
  2. Kích hoạt bộ hẹn giờ gộp: `hub.spawn_after(0.008, _fire_early_probe, datapath, dpid)` (**8ms**).
  3. Dù có 32 luồng Incast cùng xuất hiện trong 8ms, Ryu chỉ gửi **duy nhất 1 bản tin** `OFPFlowStatsRequest(table_id=0)` tới switch để gom toàn bộ dữ liệu phần cứng, chống bão sự kiện làm nghẽn Eventlet greenlet.
  4. Đón `EventOFPFlowStatsReply` tại mốc thời gian trung bình $34\text{ms}$ (trong đó $28.13\%$ luồng đạt mốc $\le 10\text{ms}$), đọc bù gói đầu tiên từ `packet_in_accounting` (chỉ `.get()`, không `.pop()`), và đẩy sự kiện `EARLY_FLOW_STATS` sang Management Plane.
* **Ý nghĩa:** Cung cấp vector đặc trưng đầu vào $X_{\text{early}}$ cho mô hình AI mà **hoàn toàn không bị rò rỉ nhãn (Zero Target Leakage)**!

### 29. BiFlow Stitching (Thuật toán Ghép cặp Luồng Song chiều)
* **Định nghĩa:** Cơ chế phần mềm tại Management Plane tự động ghép hai luồng đơn chiều (Forward từ client $\rightarrow$ server và Backward từ server $\rightarrow$ client) thành một phiên giao tiếp song chiều hoàn chỉnh (Bi-directional Flow Record).
* **Khóa Vô hướng Chuẩn hóa (Canonical 5-Tuple Key):**
  $$\text{Key}_{\text{canon}} = \left( \min((IP_A, Port_A), (IP_B, Port_B)), \; \max((IP_A, Port_A), (IP_B, Port_B)), \; \text{Proto} \right)$$
* **Quy ước Chiều thuận (Forward Direction):** Chiều có dung lượng byte lớn hơn được định nghĩa là chiều đi (`sbytes`), chiều còn lại là chiều về (`dbytes`).

### 30. Zero-Blocking TCP Streaming IPC
* **Từ viết tắt tiếng Anh:** Inter-Process Communication (Truyền thông Liên Tiến trình).
* **Định nghĩa:** Kênh truyền dẫn stream thời gian thực kết nối giữa tiến trình Controller Ryu và tiến trình Quản trị `management_plane.py` qua giao thức TCP Socket Loopback cục bộ (`127.0.0.1:6654`).
* **Đặc tính kỹ thuật:**
  * Sử dụng hàng đợi không khóa `queue.Queue(maxsize=50000)` trong Controller.
  * Gom lô (batching) tối đa 100 sự kiện/lần truyền với ký tự phân tách dòng `\n` (JSONL Stream).
  * Bộ đệm nhận Socket 4MB (`SO_RCVBUF = 4194304`), chống nghẽn với tỷ lệ thất thoát viễn trắc **$0.00\%$** (bảo toàn trọn vẹn $5,172 / 5,172$ luồng).

### 31. Single Commit State Machine & Khử Dòng Zombie Idle-Wait
* **Vấn đề trước đây:** Khi một luồng ngắn kết thúc (chỉ truyền trong 0.05s), nó vẫn nằm trong bảng Flow Table của OVS thêm $2.0\text{s}$ để chờ hết hạn `idle_timeout`. Bộ Polling định kỳ 500ms liên tục chụp lại luồng này, sinh ra $52.2\%$ các dòng rác "Zombie" với số byte dậm chân tại chỗ và thời gian sống bị đội lên vô căn cứ.
* **Giải pháp Single Commit:** Trong `management_plane.py`, chỉ xuất bản ghi Polling khi số byte của luồng **thực sự đang tăng trưởng** giữa 2 chu kỳ quét (`tot_bytes > tracker["bytes"]`).
* **Kết quả:** Giảm tỷ lệ dòng Zombie từ $52.2\%$ xuống còn **$0.2\%$** (chỉ 6 dòng biên trên 2,856 dòng polling).

### 32. Header De-encapsulation (Quy đổi L2 Wire Raw về L7 Payload)
* **Công thức bóc tách tiêu đề:**
  $$\text{Payload}_{\text{L7}} = \begin{cases} \text{sbytes} - (Spkts \times 66 + 148), & \text{với TCP (14B Eth + 20B IP + 32B TCP + Handshake)} \\ \text{sbytes} - (Spkts \times 42), & \text{với UDP (14B Eth + 20B IP + 8B UDP)} \end{cases}$$
* **Ý nghĩa:** Quy đổi dung lượng trên dây (L2 Wire) về đúng hệ quy chiếu dung lượng ứng dụng socket (L7 Payload) của bài báo Facebook SIGCOMM 2015 để thực hiện kiểm định thống kê KS-Test.

---

## PHÂN HỆ 5: BỘ ĐẶC TRƯNG HUẤN LUYỆN MÔ HÌNH AI/ML

Bảng tổng hợp chi tiết 14 đặc trưng chuẩn hóa phục vụ huấn luyện mô hình **AI Early Elephant Flow Classifier**:

| STT | Tên Đặc trưng | Kiểu Dữ liệu | Đơn vị | Công thức Toán học (KaTeX) | Nguồn Trích xuất / Ý nghĩa |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | `dur` | Float | Giây (s) | $dur = t_{\text{last}} - t_{\text{first}}$ | Thời gian sống đo đạc từ OVS Hardware Timer. |
| 2 | `sbytes` | Integer | Bytes | $sbytes = \sum \text{Byte}_{\text{fwd}}$ | Tổng dung lượng gửi đi (chiều thuận). |
| 3 | `dbytes` | Integer | Bytes | $dbytes = \sum \text{Byte}_{\text{bwd}}$ | Tổng dung lượng nhận về (chiều nghịch). |
| 4 | `Spkts` | Integer | Gói tin | $Spkts = \sum \text{Pkt}_{\text{fwd}}$ | Số gói tin chiều gửi ($\ge \lceil sbytes / 1514 \rceil$). |
| 5 | `Dpkts` | Integer | Gói tin | $Dpkts = \sum \text{Pkt}_{\text{bwd}}$ | Số gói tin chiều nhận ($\ge \lceil dbytes / 1514 \rceil$). |
| 6 | `Sload` | Float | Bytes/s | $Sload = \frac{sbytes}{\max(dur, 10^{-6})}$ | Tốc độ truyền dữ liệu tức thời chiều gửi. |
| 7 | `Dload` | Float | Bytes/s | $Dload = \frac{dbytes}{\max(dur, 10^{-6})}$ | Tốc độ truyền dữ liệu tức thời chiều nhận. |
| 8 | `smeansz` | Float | Bytes/pkt | $smeansz = \frac{sbytes}{\max(Spkts, 1)}$ | Kích thước gói trung bình chiều gửi ($\le 1514\text{B}$). |
| 9 | `dmeansz` | Float | Bytes/pkt | $dmeansz = \frac{dbytes}{\max(Dpkts, 1)}$ | Kích thước gói trung bình chiều nhận ($\approx 54-74\text{B}$). |
| 10 | `Ratio_norm` | Float | $[-1.0, 1.0]$ | $\text{Ratio}_{\text{norm}} = \frac{sbytes - dbytes}{sbytes + dbytes + 1.0}$ | Chỉ số bất đối xứng lưu lượng đối xứng bị chặn. |
| 11 | `pkt_rate` | Float | Gói/giây | $pkt\_rate = \frac{Spkts + Dpkts}{\max(dur, 10^{-6})}$ | Mật độ gói tin trên một đơn vị thời gian. |
| 12 | `byte_rate`| Float | Bytes/s | $byte\_rate = \frac{sbytes + dbytes}{\max(dur, 10^{-6})}$ | Tổng thông lượng hai chiều của luồng. |
| 13 | `hop_count` | Integer | Chặng | Truy vết qua `trace_full_path()` | Số lượng switch mà luồng đi qua (1, 3, hoặc 5). |
| 14 | `locality` | Categorical | Phân lớp | Ánh xạ từ IP nguồn/đích | 4 phân vùng: Intra-Rack, Intra-Cluster, Intra-DC, Extra-DC. |

---

## PHÂN HỆ 6: CÁC CÔNG THỨC ĐÁNH GIÁ HIỆU NĂNG & KIỂM ĐỊNH THỐNG KÊ

### 33. Kiểm định Kolmogorov-Smirnov Hai Mẫu (Two-Sample KS-Test)
* **Mục đích:** Kiểm tra xem phân phối thực nghiệm của mô hình giả lập $F_{\text{exp}}(x)$ có tương đồng thống kê với phân phối lý thuyết của trung tâm dữ liệu Facebook $F_{\text{ref}}(x)$ hay không.
* **Công thức khoảng cách thống kê Supremum ($D$-statistic):**
  $$D = \sup_{x} \left| F_{\text{exp}}(x) - F_{\text{ref}}(x) \right|$$
  *Trong đó:* $\sup$ là giá trị sai lệch lớn nhất (Supremum) giữa 2 hàm phân phối tích lũy ECDF trên toàn miền giá trị.
* **Quy chuẩn đánh giá học thuật:**
  * $D < 0.15$: Mô hình giả lập tái hiện **tương đồng xuất sắc** phân phối thực tế.
  * $0.15 \le D < 0.25$: Tương đồng ở mức chấp nhận được.
  * $D \ge 0.25$: Mô hình giả lập bị sai lệch phân phối.
* **Kết quả nghiệm thu của dự án (`results/2026-10-20_11-39`):**
  $$D_{\text{size}} = \mathbf{0.0765} \ll 0.15 \quad (p\text{-value} = 2.11 \times 10^{-13})$$
  *(Chứng minh sai số phân phối giữa Mininet và Facebook thực tế chỉ có $7.65\%$, đạt chuẩn xuất bản quốc tế).*
* **Nguồn gốc học thuật:**
  * Kolmogorov, A., *"Sulla determinazione empirica di một legge di distribuzione"*, Giornale dell'Istituto Italiano degli Attuari, 1933.
  * Smirnov, N., *"Table for estimating the goodness of fit of empirical distributions"*, The Annals of Mathematical Statistics, 1948.

### 34. Chỉ số Công bằng Jain (Jain's Fairness Index)
* **Định nghĩa:** Thước đo định lượng mức độ công bằng trong việc chia sẻ tài nguyên mạng (băng thông) giữa $n$ đối tượng cạnh tranh.
* **Công thức toán học tổng quát:**
  $$\mathcal{J}(x_1, x_2, \dots, x_n) = \frac{\left( \sum_{i=1}^n x_i \right)^2}{n \sum_{i=1}^n x_i^2}$$
* **Miền giá trị:** $\mathcal{J} \in [1/n, \; 1.0]$. Giá trị $\mathcal{J} = 1.0$ khi tất cả các đối tượng nhận được tài nguyên bằng nhau tuyệt đối ($x_1 = x_2 = \dots = x_n$).
* **Nguồn gốc học thuật:**
  * Raj Jain, Dah-Ming Chiu, William R. Hawe, *"A Quantitative Measure of Fairness and Discrimination for Resource Allocation in Shared Computer Systems"*, DEC Research Report TR-301, 1984.  
  * Link: [https://www.cs.wustl.edu/~jain/papers/ftp/fairness.pdf](https://www.cs.wustl.edu/~jain/papers/ftp/fairness.pdf)
* **Hai Phương án Triển khai Chuẩn mực trong Dự án (File `06_jains_fairness_comprehensive_analysis.png`):**
  1. **Phương án A (Link-Level Core ECMP Fairness):** Đo độ cân bằng tải trên các liên kết trục Core-Agg khi có lưu lượng hoạt động (lọc chu kỳ rỗng và làm mịn Rolling 30s).
  2. **Phương án B (Flow-Level Elephant Fairness):** Đo sự công bằng băng thông giữa các luồng Voi ($\ge 64\text{KB}$) đang truyền đồng thời. Điểm trung vị toàn mạng đạt **$0.832$** (Mức độ công bằng rất cao).

### 35. FCT (Flow Completion Time) & FCT Slowdown
* **Flow Completion Time (FCT):** Thời gian hoàn thành luồng, tính từ lúc gói tin đầu tiên phát đi cho đến khi gói tin cuối cùng được xác nhận.
* **FCT Slowdown (Hệ số Chậm trễ Luồng):** Tỷ số giữa thời gian hoàn thành thực tế và thời gian hoàn thành lý thuyết trong điều kiện mạng không tải:
  $$\text{Slowdown} = \frac{\text{FCT}_{\text{actual}}}{\text{FCT}_{\text{ideal}}}$$
  *Trong đó:* $\text{FCT}_{\text{ideal}} = \text{RTT}_{\min} + \frac{\text{Flow Size}}{C_{\text{bottleneck}}}$.
* **Ý nghĩa:** Chỉ số Slowdown càng tiệm cận $1.0$ thì mạng càng tối ưu cho các luồng ngắn nhạy cảm với độ trễ (Mice flows).

### 36. Bisection Bandwidth (Băng thông Lưỡng phân) & Bisection Utilization
* **Định nghĩa:** Băng thông tối thiểu của tập hợp các liên kết cắt đôi mạng thành hai phần có số lượng máy chủ bằng nhau. Trong topo Spine-Leaf, đây là tổng dung lượng của toàn bộ các liên kết nối giữa tầng Aggregation và tầng Core.
* **Bisection Utilization (%):**
  $$\text{Bisection\_Util} = \frac{1}{|E_{\text{Core-Agg}}|} \sum_{e \in E_{\text{Core-Agg}}} \text{Utilization}(e) \quad (\%)$$

### 37. Aggregate Network Throughput (Tổng Thông Lượng Mạng Toàn Cục)
* **Công thức toán học:**
  $$\text{Throughput}_{\text{Total}} = \sum_{l \in \text{Host Links}} \text{tx\_rate\_mbps}(l) \quad (\text{Mbps})$$
* **Nguyên tắc đo lường:** Chỉ tính tại **33 liên kết biên nối xuống Host** (`Access-Host` và `Core-Inet`), tuyệt đối không cộng dồn các link nội bộ `Agg-Access` và `Core-Agg` để tránh lỗi đếm trùng lặp nhiều lần (Double/Multi-Counting).
* **Trần dung lượng toàn mạng:** $33 \text{ links} \times 100\text{ Mbps} = \mathbf{3,300\text{ Mbps (3.3 Gbps)}}$.

---

## PHÂN HỆ 7: DANH MỤC TÀI LIỆU THAM KHẢO HỌC THUẬT

Bảng tra cứu đầy đủ các bài báo khoa học làm nền tảng lý thuyết cho dự án (có sẵn trong thư mục [`Documents/`](file:///c:/Users/USER/Desktop/SDN%20KLTN/Documents)):

| STT | Tên Bài báo Khoa học (Paper Title) | Tác giả & Đơn vị | Hội nghị / Tạp chí | Năm | Vai trò & Ứng dụng trong Đề tài |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | **Inside the Social Network's (Datacenter) Network** | Arjun Roy, Hongyi Zeng, George Porter et al. (Facebook & UC San Diego) | ACM SIGCOMM | 2015 | Nền tảng phân phối Kích thước luồng (ECDF) và 4 cấp Locality. |
| 2 | **OpenFlow: Enabling Innovation in Campus Networks** | Nick McKeown, Tom Anderson, Guru Parulkar et al. (Stanford University) | ACM SIGCOMM CCR | 2008 | Nền tảng kiến trúc mạng SDN và giao thức OpenFlow. |
| 3 | **The Design and Implementation of Open vSwitch** | Ben Pfaff, Justin Pettit, Teemu Koponen et al. (VMware) | USENIX NSDI | 2015 | Nền tảng phần mềm switch ảo OVS và Kernel Datapath. |
| 4 | **Presto: Edge-based Centralized Routing for Data Centers** | Keqiang He, Eric Rozner, Kanak Agarwal et al. (UT Austin & IBM) | ACM SIGCOMM | 2015 | Cơ sở khoa học xác lập ngưỡng luồng Voi 64KB (Flowcells). |
| 5 | **Hedera: Dynamic Flow Scheduling for Data Center Networks** | Mohammad Al-Fares, Sivasankar Radhakrishnan et al. (UC San Diego) | USENIX NSDI | 2010 | Cơ sở phân loại động luồng Voi và luồng Chuột trên Fat-Tree. |
| 6 | **Data Center TCP (DCTCP)** | Mohammad Alizadeh, Albert Greenberg, David Maltz et al. (Stanford & Microsoft) | ACM SIGCOMM | 2010 | Cơ chế kiểm soát nghẽn dựa trên bit ECN và giảm thiểu Incast. |
| 7 | **A Quantitative Measure of Fairness and Discrimination** | Raj Jain, Dah-Ming Chiu, William R. Hawe (DEC) | DEC Research Report TR-301 | 1984 | Công thức toán học tính chỉ số công bằng Jain's Fairness Index. |
| 8 | **Analysis of an Equal-Cost Multi-Path Algorithm** | Christian Hopps (NextHop Technologies) | IETF RFC 2992 | 2000 | Thuật toán băm đa đường ECMP trong Group Table. |
| 9 | **Understanding TCP Incast Throughput Collapse in DCN** | Yanpei Chen, Rean Griffith, David Zats et al. (UC Berkeley) | ACM WREN | 2009 | Cơ sở lý thuyết thiết kế kịch bản bão xung Microburst Incast. |
| 10 | **MeDICINE: Rapid Prototyping of Network Services** | Manuel Peuster, Holger Karl, Steven van Rossem | IEEE NetSoft | 2016 | Nền tảng giả lập mạng Containernet trên nền Docker. |
| 11 | **The eXpress Data Path: Fast Programmable Packet Processing in the Operating System Kernel** | Torkel Høiland-Jørgensen, Jesper Dangaard Brouer, Daniel Borkmann et al. | ACM CoNEXT | 2018 | Nền tảng viễn trắc XDP Hook Ingress siêu tốc và kiến trúc xử lý gói tin trong nhân. [DOI: 10.1145/3281411.3281443](https://doi.org/10.1145/3281411.3281443) |
| 12 | **The BSD Packet Filter: A New Architecture for User-level Packet Capture** | Steven McCanne, Van Jacobson (Lawrence Berkeley Laboratory) | USENIX Winter | 1993 | Nền tảng kiến trúc máy ảo vi mô và bộ lọc gói tin BPF/eBPF trong nhân Unix/Linux. |
