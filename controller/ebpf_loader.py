#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tên file: ebpf_loader.py
Mô tả   : Userspace eBPF / XDP Loader & Graceful Fallback Manager:
          1. Kiểm tra môi trường & Tự động kích hoạt cơ chế Fallback 3 Tầng nếu thiếu dependencies.
          2. Nạp chương trình C (ebpf_telemetry.c) vào Kernel thông qua BCC.
          3. Tự động ánh xạ ifindex của các cổng veth vào DPID của Switch trong Root Namespace.
          4. Lắng nghe sự kiện Microburst thời gian thực qua BPF Perf Event Ring Buffer.
          5. Cung cấp API truy xuất số liệu độ phân giải micro-giây cho management_plane.py.
Chạy    : Được import trực tiếp bởi controller/management_plane.py
"""

# [CHANGED] Chuẩn hóa File Header (Tên file / Mô tả / Chạy) và phân nhóm Import
# 1. Standard library
import collections
import logging
import os
import socket
import subprocess
import sys
import threading
import time

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Khai báo tập trung các hằng số cấu hình eBPF ở đầu file dưới banner # CẤU HÌNH
DEFAULT_EBPF_C_SOURCE = os.path.join(os.path.dirname(__file__), "ebpf_telemetry.c")
MAX_BURST_EVENTS_LOG = 1000
PERF_POLL_TIMEOUT_MS = 100
FALLBACK_TIER_NAME = "Tier 3: Baseline Dynamic Attribution (Fallback)"
ACTIVE_TIER_NAME = "Tier 1: Full High-Res eBPF/XDP + Perf Ring Buffer"

logger = logging.getLogger("eBPF_Loader")

# Kiểm tra sự sẵn sàng của thư viện BCC
BCC_AVAILABLE = False
try:
    if sys.platform.startswith("linux"):
        from bcc import BPF
        BCC_AVAILABLE = True
except ImportError:
    BCC_AVAILABLE = False


class EBPFTelemetryManager:
    """
    Quản lý tập trung toàn bộ hạ tầng eBPF / XDP Telemetry.
    Đảm bảo tính trong suốt, không bao giờ làm sập hệ thống khi thiếu quyền hạn hoặc kernel headers.
    """

    def __init__(self, c_src_path=None):
        """
        Tác dụng  : Khởi tạo đối tượng quản lý chương trình eBPF/XDP Telemetry.
        Mô tả     : Thiết lập đường dẫn file mã nguồn C, khởi tạo trạng thái mặc định (Tier 3 Fallback),
                    khóa đồng bộ luồng (Lock) và gọi hàm _initialize() để thử nạp eBPF vào Kernel.
        Gọi bởi   : get_ebpf_manager() khi khởi tạo singleton lần đầu tiên.
        Đầu vào   : c_src_path (str | None) — đường dẫn tới file mã nguồn C ebpf_telemetry.c.
        Đầu ra    : None.
        """
        if c_src_path is None:
            c_src_path = DEFAULT_EBPF_C_SOURCE
        self.c_src_path = c_src_path
        self.bpf = None
        self.is_active = False
        self.active_tier = FALLBACK_TIER_NAME
        self.attached_interfaces = []
        self.ifindex_meta = {}          # ifindex -> {"dev": dev, "sw_name": sw_name, "dpid": dpid}
        self.latest_port_burst = {}     # (dpid, dev) -> {timestamp, rate_mbps, ce_packets, bytes, packets}
        self.burst_wakeup_event = None  # threading.Event đánh thức FastGraphSynthesizerThread tức thì
        self.burst_events_log = collections.deque(maxlen=MAX_BURST_EVENTS_LOG)
        self.lock = threading.Lock()
        self.perf_thread = None
        self.running = False

        # Khởi động kiểm tra và nạp eBPF
        self._initialize()

    def _initialize(self):
        """
        Tác dụng  : Kiểm tra các điều kiện tiên quyết của hệ điều hành và biên dịch/nạp eBPF vào Kernel.
        Mô tả     : Xác minh nền tảng Linux, quyền root (geteuid == 0), thư viện BCC và sự tồn tại
                    của file ebpf_telemetry.c; nếu thỏa mãn sẽ biên dịch BPF, gắn tracepoints và mở Perf Reader.
        Gọi bởi   : __init__() ngay khi khởi tạo EBPFTelemetryManager.
        Đầu vào   : Không có.
        Đầu ra    : None. Cập nhật self.is_active và self.active_tier.
        """
        # 1. Kiểm tra hệ điều hành Linux
        if not sys.platform.startswith("linux"):
            logger.info("[eBPF] Hệ điều hành không phải Linux (%s). Kích hoạt Tier 3 Fallback.", sys.platform)
            return

        # 2. Kiểm tra quyền Root
        if os.geteuid() != 0:
            logger.warning("[eBPF] Cần quyền root (CAP_BPF / CAP_NET_ADMIN) để nạp XDP. Kích hoạt Tier 3 Fallback.")
            return

        # 3. Kiểm tra thư viện BCC
        if not BCC_AVAILABLE:
            logger.warning("[eBPF] Chưa cài đặt python3-bpfcc / bpfcc-tools. Kích hoạt Tier 3 Fallback.")
            return

        # 4. Kiểm tra file mã nguồn C
        if not os.path.exists(self.c_src_path):
            logger.warning("[eBPF] Không tìm thấy file mã nguồn C tại: %s. Kích hoạt Tier 3 Fallback.", self.c_src_path)
            return

        # 5. Tiến hành biên dịch và nạp eBPF vào Kernel
        try:
            logger.info("[eBPF] Đang biên dịch và nạp %s vào Linux Kernel...", self.c_src_path)
            self.bpf = BPF(src_file=self.c_src_path, cflags=["-Wno-macro-redefined"])
            self.is_active = True
            self.active_tier = ACTIVE_TIER_NAME
            logger.info("[eBPF] Nạp thành công chương trình eBPF vào Kernel! (%s)", self.active_tier)

            # Đính kèm Tracepoints ngắt mạng
            self._attach_tracepoints()

            # Khởi động luồng đọc Perf Event Ring Buffer
            self._start_perf_reader()

        except Exception as e:
            logger.error("[eBPF] Lỗi khi nạp eBPF bytecode vào Kernel: %s. Chuyển sang Tier 3 Fallback.", str(e))
            self.is_active = False
            self.bpf = None

    def _attach_tracepoints(self):
        """
        Tác dụng  : Đính kèm chương trình eBPF vào các Kernel Tracepoints theo dõi ngắt mềm mạng.
        Mô tả     : Gắn hàm trace_softirq_entry và trace_softirq_exit vào sự kiện irq:softirq_entry/exit
                    để đo chính xác thời gian CPU xử lý ngắt mạng NET_RX.
        Gọi bởi   : _initialize() sau khi biên dịch thành công mã nguồn C.
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        if not self.is_active or not self.bpf:
            return
        try:
            self.bpf.attach_tracepoint(tp="irq:softirq_entry", fn_name="trace_softirq_entry")
            self.bpf.attach_tracepoint(tp="irq:softirq_exit", fn_name="trace_softirq_exit")
            logger.info("[eBPF] Đã kích hoạt Tracepoints irq:softirq_entry/exit.")
        except Exception as e:
            logger.warning("[eBPF] Không thể gắn Tracepoints softirq: %s", str(e))

    def _start_perf_reader(self):
        """
        Tác dụng  : Khởi chạy luồng nền lắng nghe sự kiện Microburst từ BPF Perf Event Ring Buffer.
        Mô tả     : Định nghĩa callback giải mã cấu trúc dữ liệu sự kiện từ Kernel và khởi tạo
                    daemon thread chạy vòng lặp perf_buffer_poll liên tục.
        Gọi bởi   : _initialize() sau khi gắn tracepoints.
        Đầu vào   : Không có.
        Đầu ra    : None. Khởi chạy luồng self.perf_thread.
        """
        if not self.is_active or not self.bpf:
            return

        def _perf_callback(cpu, data, size):
            """
            Tác dụng  : Hàm callback giải mã bản tin sự kiện Microburst đẩy lên từ tầng Kernel XDP.
            Mô tả     : Trích xuất thông tin timestamp, ifindex, dpid, bytes, packets, rate_mbps,
                        cập nhật cache theo cổng (dpid, dev), đánh thức Graph Synthesizer và
                        lưu vào danh sách self.burst_events_log có giới hạn kích thước.
            Gọi bởi   : BPF perf_buffer_poll() khi có sự kiện mới trong Ring Buffer.
            Đầu vào   : cpu (int) — core CPU sinh sự kiện; data (c_void_p) — con trỏ dữ liệu; size (int) — kích thước.
            Đầu ra    : None.
            """
            evt = self.bpf["burst_events"].event(data)
            meta = self.ifindex_meta.get(int(evt.ifindex), {})
            rec = {
                "timestamp": time.time(),
                "timestamp_ns": evt.timestamp_ns,
                "ifindex": evt.ifindex,
                "dev": meta.get("dev", ""),
                "dpid": meta.get("dpid", evt.dpid),
                "duration_ns": evt.window_duration_ns,
                "bytes": evt.bytes_in_window,
                "packets": evt.packets_in_window,
                "rate_mbps": evt.instantaneous_rate_mbps,
                "ce_packets": getattr(evt, "ce_packets_in_window", 0)
            }
            with self.lock:
                if rec["dev"]:
                    self.latest_port_burst[(int(rec["dpid"]), rec["dev"])] = rec
                self.burst_events_log.append(rec)
            if self.burst_wakeup_event is not None:
                try:
                    self.burst_wakeup_event.set()
                except Exception:
                    pass

        def _worker():
            """
            Tác dụng  : Vòng lặp luồng nền thực hiện polling BPF Perf Ring Buffer.
            Mô tả     : Mở perf buffer trên bảng burst_events và gọi perf_buffer_poll định kỳ.
            Gọi bởi   : threading.Thread (self.perf_thread) trong _start_perf_reader().
            Đầu vào   : Không có.
            Đầu ra    : None.
            """
            self.bpf["burst_events"].open_perf_buffer(_perf_callback)
            while self.running and self.is_active:
                try:
                    self.bpf.perf_buffer_poll(timeout=PERF_POLL_TIMEOUT_MS)
                except Exception:
                    # [CHANGED] Thoát vòng lặp đọc perf buffer an toàn khi tiến trình dừng hoặc đóng BPF
                    break

        self.running = True
        self.perf_thread = threading.Thread(target=_worker, daemon=True, name="eBPF-PerfReader")
        self.perf_thread.start()
        logger.info("[eBPF] Luồng Perf Ring Buffer Microburst Reader đã sẵn sàng.")

    def attach_mininet_interfaces(self, topology_switches=None):
        """
        Tác dụng  : Quét các giao diện mạng ảo veth của các Switch và đính kèm XDP Hook.
        Mô tả     : Chạy lệnh 'ip -o link show' để tìm tất cả cổng veth của switch (a*, ag*, c*),
                    chuyển đổi tên switch sang DPID, cập nhật BPF Map ifindex_to_bridge_map và gắn XDP.
        Gọi bởi   : management_plane.py khi bắt đầu chu trình giám sát mạng.
        Đầu vào   : topology_switches (list | None) — danh sách tên switch tùy chọn.
        Đầu ra    : None. Cập nhật self.attached_interfaces.
        """
        if not self.is_active or not self.bpf:
            return

        # 1. Tự động phát hiện các interface veth của các switch trong topology
        target_interfaces = []
        try:
            # Lấy danh sách link từ ip link
            out = subprocess.check_output("ip -o link show", shell=True, stderr=subprocess.DEVNULL).decode()
            for line in out.strip().split("\n"):
                parts = line.split(":")
                if len(parts) >= 2:
                    ifname = parts[1].strip().split("@")[0]
                    # Nhận diện các port nối switch (a1-eth, ag1-eth, c1-eth)
                    if any(ifname.startswith(pfx) for pfx in ["a", "ag", "c"]) and "-eth" in ifname:
                        target_interfaces.append(ifname)
        except Exception:
            # [CHANGED] Bỏ qua lỗi nếu lệnh ip link không khả dụng trên môi trường hiện tại
            pass

        # 2. Điền BPF Map ifindex_to_bridge_map và gắn XDP
        ifindex_map = self.bpf["ifindex_to_bridge_map"]
        fn = self.bpf.load_func("xdp_ingress_telemetry", BPF.XDP)

        attached_count = 0
        for dev in target_interfaces:
            try:
                idx = socket.if_nametoindex(dev)
                # Tính nhẩm DPID đại diện từ tên switch (ví dụ a1 -> dpid 1, ag1 -> dpid 17, c1 -> dpid 33)
                sw_name = dev.split("-")[0]
                dpid = self._convert_sw_name_to_dpid(sw_name)

                # Nạp vào BPF Map & lưu bảng tra cứu userspace 2 chiều
                ifindex_map[ifindex_map.Key(idx)] = ifindex_map.Leaf(dpid)
                self.ifindex_meta[int(idx)] = {"dev": dev, "sw_name": sw_name, "dpid": int(dpid)}

                # Gắn Generic XDP Hook (XDP_FLAGS_SKB_MODE) an toàn trên veth
                if dev not in self.attached_interfaces:
                    self.bpf.attach_xdp(dev, fn, flags=BPF.XDP_FLAGS_SKB_MODE)
                    self.attached_interfaces.append(dev)
                    attached_count += 1
            except Exception as e:
                logger.debug("[eBPF] Bỏ qua interface %s: %s", dev, str(e))

        logger.info("[eBPF] Đã đính kèm thành công XDP Passive Hook vào %d giao diện mạng veth.", attached_count)

    def _convert_sw_name_to_dpid(self, sw_name):
        """
        Tác dụng  : Quy đổi tên định danh Switch (a1..a8, ag1..ag4, c1..c2) sang số nguyên DPID.
        Mô tả     : Áp dụng quy tắc đánh số DPID của topology (Access: 1..8, Agg: 17..20, Core: 33..34).
        Gọi bởi   : attach_mininet_interfaces().
        Đầu vào   : sw_name (str) — tên switch cắt từ tên interface veth.
        Đầu ra    : int — giá trị DPID số nguyên (mặc định trả về 1 nếu không khớp).
        """
        try:
            if sw_name.startswith("a") and not sw_name.startswith("ag"):
                return int(sw_name.replace("a", ""))
            elif sw_name.startswith("ag"):
                return 16 + int(sw_name.replace("ag", ""))
            elif sw_name.startswith("c"):
                return 32 + int(sw_name.replace("c", ""))
        except Exception:
            # [CHANGED] Trả về DPID mặc định (1) nếu hậu tố tên switch không phải là số hợp lệ
            pass
        return 1

    def get_kernel_switch_stats(self, dpid_int):
        """
        Tác dụng  : Truy xuất thống kê gói tin và số đợt Microburst của một Switch trực tiếp từ BPF Map.
        Mô tả     : Đọc bảng switch_telemetry_map trong Kernel theo khóa dpid_int.
        Gọi bởi   : management_plane.py khi thu thập chỉ số sức khỏe thiết bị.
        Đầu vào   : dpid_int (int) — mã định danh DPID dạng số nguyên của switch.
        Đầu ra    : dict | None — từ điển chứa rx_bytes, rx_packets, burst_count, last_update_ns hoặc None.
        """
        if not self.is_active or not self.bpf:
            return None
        try:
            sw_map = self.bpf["switch_telemetry_map"]
            k = sw_map.Key(dpid_int)
            if k in sw_map:
                val = sw_map[k]
                return {
                    "rx_bytes": val.rx_bytes,
                    "rx_packets": val.rx_packets,
                    "burst_count": val.burst_count,
                    "last_update_ns": val.last_update_ns
                }
        except Exception:
            # [CHANGED] Trả về None nếu BPF map chưa có khóa hoặc đang bị khóa truy cập
            pass
        return None

    def get_kernel_softirq_runtime_ns(self):
        """
        Tác dụng  : Đọc tổng thời gian thực thi ngắt mạng NET_RX softirq (tính bằng nano-giây) từ Kernel.
        Mô tả     : Truy cập phần tử đầu tiên (index 0) của mảng BPF softirq_metric_array.
        Gọi bởi   : management_plane.py để tính toán tỷ lệ chiếm dụng CPU của tầng mạng Kernel.
        Đầu vào   : Không có.
        Đầu ra    : int — tổng thời gian xử lý softirq tính bằng nano-giây (trả về 0 nếu lỗi).
        """
        if not self.is_active or not self.bpf:
            return 0
        try:
            arr = self.bpf["softirq_metric_array"]
            if hasattr(arr, "sum"):
                return int(arr.sum(arr.Key(0)).value)
            val = arr[0]
            if isinstance(val, (list, tuple)):
                return sum(int(getattr(v, "value", v)) for v in val)
            return int(getattr(val, "value", val)) if val else 0
        except Exception:
            return 0

    def get_flow_fct_records(self):
        """
        Tác dụng  : Trích xuất toàn bộ bản ghi luồng mạng kèm Flow Completion Time (FCT µs) từ Kernel XDP.
        Mô tả     : Duyệt qua BPF Map flow_metrics_map, giải mã địa chỉ IP/cổng 5-tuple và thông số
                    bytes, packets, fct_us, cờ TCP FIN/RST và số gói bị đánh dấu ECN CE.
        Gọi bởi   : management_plane.py trong mỗi chu kỳ thu thập telemetry.
        Đầu vào   : Không có.
        Đầu ra    : dict — ánh xạ từ khóa 5-tuple (src_ip, dst_ip, src_port, dst_port, proto) sang thông số FCT.
        """
        if not self.is_active or not self.bpf:
            return {}
        fct_dict = {}
        try:
            flow_map = self.bpf["flow_metrics_map"]
            for k, v in flow_map.items():
                s_ip = socket.inet_ntoa(k.src_ip.to_bytes(4, "big"))
                d_ip = socket.inet_ntoa(k.dst_ip.to_bytes(4, "big"))
                flow_key = (s_ip, d_ip, k.src_port, k.dst_port, k.protocol)
                fct_dict[flow_key] = {
                    "bytes": v.bytes,
                    "packets": v.packets,
                    "start_ktime_ns": v.start_ktime_ns,
                    "last_ktime_ns": v.last_ktime_ns,
                    "fct_us": v.fct_us,
                    "is_fin_rst": bool(v.is_fin_rst),
                    "ce_packets": getattr(v, "ce_packets", 0),
                    "last_ecn_bits": getattr(v, "last_ecn_bits", 0)
                }
        except Exception:
            # [CHANGED] Bỏ qua lỗi nếu BPF map đang được cập nhật đồng thời và trả về các bản ghi đã đọc được
            pass
        return fct_dict

    def get_recent_microburst_events(self):
        """
        Tác dụng  : Lấy và xóa danh sách các sự kiện Microburst vừa thu thập được từ Ring Buffer.
        Mô tả     : Sao chép an toàn danh sách self.burst_events_log bên trong khóa luồng (self.lock)
                    và làm rỗng bộ đệm để chuẩn bị cho chu kỳ tiếp theo.
        Gọi bởi   : management_plane.py khi ghi log cảnh báo Microburst.
        Đầu vào   : Không có.
        Đầu ra    : list[dict] — danh sách các sự kiện Microburst phát sinh từ lần đọc trước.
        """
        with self.lock:
            evts = list(self.burst_events_log)
            self.burst_events_log.clear()
            return evts

    def set_burst_wakeup_event(self, event_obj):
        """Gắn threading.Event để đánh thức FastGraphSynthesizerThread tức thời khi có burst/ECN 10ms."""
        self.burst_wakeup_event = event_obj

    def get_port_burst_snapshot(self, max_age_sec=0.5):
        """Trả về snapshot Microburst & ECN CE mới nhất theo (dpid, dev_name), tự loại bỏ mục quá hạn."""
        now = time.time()
        with self.lock:
            stale = [k for k, v in self.latest_port_burst.items() if (now - float(v.get("timestamp", 0.0))) > max_age_sec]
            for k in stale:
                self.latest_port_burst.pop(k, None)
            return {k: dict(v) for k, v in self.latest_port_burst.items()}

    def cleanup(self):
        """
        Tác dụng  : Gỡ bỏ toàn bộ XDP Hooks khỏi các giao diện mạng veth và dừng luồng đọc Ring Buffer.
        Mô tả     : Đặt self.running = False, lặp qua self.attached_interfaces để gọi remove_xdp()
                    nhằm giải phóng tài nguyên Kernel an toàn trước khi kết thúc chương trình.
        Gọi bởi   : management_plane.py khi nhận tín hiệu dừng hệ thống (KeyboardInterrupt / SIGTERM).
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        self.running = False
        if not self.is_active or not self.bpf:
            return
        logger.info("[eBPF] Đang gỡ bỏ XDP Hooks khỏi các interface...")
        for dev in list(self.attached_interfaces):
            try:
                self.bpf.remove_xdp(dev, flags=BPF.XDP_FLAGS_SKB_MODE)
            except Exception:
                # [CHANGED] Bỏ qua lỗi nếu interface veth đã bị Mininet xóa trước đó
                pass
        self.attached_interfaces.clear()
        logger.info("[eBPF] Đã hoàn tất giải phóng tài nguyên Kernel an toàn.")


# Khởi tạo singleton dùng chung
_global_ebpf_manager = None


def get_ebpf_manager():
    """
    Tác dụng  : Cung cấp đối tượng Singleton của EBPFTelemetryManager cho toàn bộ tiến trình.
    Mô tả     : Khởi tạo _global_ebpf_manager nếu chưa tồn tại và trả về tham chiếu dùng chung.
    Gọi bởi   : management_plane.py khi khởi tạo hệ thống giám sát.
    Đầu vào   : Không có.
    Đầu ra    : EBPFTelemetryManager — đối tượng quản lý eBPF/XDP duy nhất.
    """
    global _global_ebpf_manager
    if _global_ebpf_manager is None:
        _global_ebpf_manager = EBPFTelemetryManager()
    return _global_ebpf_manager
