#!/usr/bin/env python3
"""
Tên file: management_plane.py
Mô tả   : Tầng Quản trị & Telemetry Toàn Diện (Comprehensive Management Plane) cho SDN-AI DCN:
          Phục vụ đồng thời 3 mục đích cốt lõi:
          1. THU THẬP DATA (DATASET COLLECTION CHO AI / MACHINE LEARNING):
             - Thu thập bộ 10 Features chuẩn: dur, sbytes, dbytes, Spkts, Dpkts, Sload, Dload, smeansz, dmeansz, Ratio.
             - Bổ sung đặc trưng mở rộng: pkt_rate, byte_rate, phân vùng Locality (Intra-Rack, Extra-Rack, Extra-DC).
             - Lần vết ĐƯỜNG ĐI CHI TIẾT TỪNG CHẶNG (Full End-to-End Hop-by-Hop Path) và hop_count.
             - Ghép cặp Bi-flow đối xứng và gán nhãn Ground-Truth (1: Elephant, 0: Mice).
             - Xuất file: results/traffic_flow_dataset_with_paths.csv.
          2. GIÁM SÁT HỆ THỐNG & MẠNG (REAL-TIME SYSTEM & NETWORK MONITORING):
             - Giám sát Switch OVS: CPU (%), RAM (MB), TCAM Table 0 active rules, Tx/Rx bytes, throughput (Mbps), drops, errors.
             - Giám sát Docker Host Containers: CPU (%), RAM used (MB), RAM limit (MB), RAM (%), Network Rx/Tx bytes, Network I/O (Mbps).
             - Giám sát Liên kết (Link Telemetry): Băng thông tức thời (Mbps), Capacity, Tỷ lệ sử dụng link (Utilization %), Drop delta.
             - Xuất file: results/device_resource_utilization.csv, results/system_and_network_health.csv, results/link_utilization_telemetry.csv.
          3. ĐÁNH GIÁ HIỆU NĂNG & BENCHMARK KPIS (ACADEMIC PERFORMANCE EVALUATION):
             - Tổng thông lượng toàn mạng (Total Throughput Mbps).
             - Mức độ chiếm dụng đường cắt ngang Core-Agg (Bisection Bandwidth Utilization %).
             - Tỷ lệ rớt gói toàn mạng (Overall Packet Loss Rate %).
             - Chỉ số công bằng Jain's Fairness Index trên các đường truyền song song Core-Agg.
             - Độ lệch chuẩn tải giữa các link lõi (Link Utilization Standard Deviation - thước đo cân bằng tải ECMP vs AI).
             - Thời gian hoàn thành trung bình của luồng Chuột (Mice Flow Completion Time indicator).
             - Xuất file: results/network_evaluation_kpis.csv.
Chạy    : python controller/management_plane.py
"""

# [CHANGED] Phân nhóm import chuẩn PEP 8 theo 3 nhóm độc lập
# 1. Standard library
import csv
import json
import math
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

# 2. Third-party
import networkx as nx
import numpy as np
import pandas as pd
import psutil
import requests

try:
    import zmq
except ImportError:
    zmq = None

# 3. Project-local
# Tích hợp hạ tầng eBPF / XDP High-Resolution Telemetry Engine
try:
    from ebpf_loader import get_ebpf_manager
except ImportError:
    # [CHANGED] Thử import dự phòng từ controller.ebpf_loader khi chạy từ thư mục gốc
    try:
        from controller.ebpf_loader import get_ebpf_manager
    except ImportError:
        # [CHANGED] Module eBPF là tùy chọn, gán None nếu môi trường thiếu kernel headers hoặc BCC
        get_ebpf_manager = None

# Tích hợp hạ tầng Zero-Fork Kernel Telemetry (AF_NETLINK + /proc/net/dev)
try:
    from kernel_telemetry import KernelTelemetryCollector
except ImportError:
    try:
        from controller.kernel_telemetry import KernelTelemetryCollector
    except ImportError:
        KernelTelemetryCollector = None

# Đảm bảo UTF-8
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Chuẩn hóa các biến cấu hình tập trung theo quy ước clean-code
RYU_REST_URL = "http://127.0.0.1:8080"
POLL_INTERVAL_SEC = 0.5

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(RESULTS_DIR, exist_ok=True)
# Đảm bảo tiến trình chạy không-root (ai_inference_server) vẫn ghi được vào results/ kể cả khi management_plane chạy bằng sudo
try:
    os.chmod(RESULTS_DIR, 0o777)
except Exception:
    pass

# 1. Các tệp tin kết quả xuất ra (Phân tách Luồng Hoàn tất và Dữ liệu Viễn trắc)
OUTPUT_FLOW_CSV = os.path.join(RESULTS_DIR, "traffic_flow_dataset_with_paths.csv")
OUTPUT_COMPLETED_FLOW_CSV = os.path.join(RESULTS_DIR, "completed_flows_dataset.csv")
OUTPUT_EARLY_LABELED_CSV = os.path.join(RESULTS_DIR, "early_8ms_labeled_dataset.csv")
OUTPUT_RUN_MANIFEST = os.path.join(RESULTS_DIR, "run_manifest.json")
OUTPUT_DEVICE_CSV = os.path.join(RESULTS_DIR, "device_resource_utilization.csv")
OUTPUT_HEALTH_CSV = os.path.join(RESULTS_DIR, "system_and_network_health.csv")
OUTPUT_LINK_CSV = os.path.join(RESULTS_DIR, "link_utilization_telemetry.csv")
OUTPUT_KPI_CSV = os.path.join(RESULTS_DIR, "network_evaluation_kpis.csv")
OUTPUT_QUEUE_CSV = os.path.join(RESULTS_DIR, "queue_occupancy_ecn.csv")
OUTPUT_TTS_CSV = os.path.join(RESULTS_DIR, "time_to_steer_11_stages.csv")

# ==============================================================================
# ĐỊNH NGHĨA CẤU TRÚC TIÊU ĐỀ CSV CHO CÁC BỘ METRICS
# ==============================================================================
# Bộ 1: Dataset luồng cho AI (10 Features + Hop-by-Hop + Metadata + Provenance)
FLOW_CSV_HEADERS = [
    "timestamp", "flow_instance_id", "src_ip", "dst_ip", "src_port", "dst_port", "protocol",
    "dur", "sbytes", "dbytes", "Spkts", "Dpkts",
    "Sload", "Dload", "smeansz", "dmeansz", "Ratio",
    "hop_count", "path", "label",
    "src_host", "dst_host", "locality", "pkt_rate", "byte_rate",
    "timestamp_epoch_ms", "record_source", "duration_source", "is_completed",
    "start_time_epoch"
]

# Danh sách 21 trường viễn trắc vi mô (0-8ms) & tăng trưởng đuôi (~23ms) cho Kiến trúc Dual-Scale
DUAL_SCALE_TELEMETRY_COLS = [
    "iat_mean_us", "iat_std_us", "iat_max_us", "syn_ack_rtt_ms",
    "bytes_w1_4ms", "bytes_w2_4ms", "pkts_w1_4ms", "pkts_w2_4ms",
    "psh_count", "fin_rst_seen", "tcp_rwnd_init", "pkt_size_std", "non_mss_data_pkts",
    "delta_bytes_tail", "delta_pkts_tail", "tail_dur",
    "tail_byte_rate", "tail_pkt_rate", "acc_beat2_vs_beat1",
    "is_stalled_tail", "tail_finished_early"
]

# Bộ 1c: Dataset huấn luyện AI Classifier (Đặc trưng Dual-Scale 0-8ms + ~23ms & Gán nhãn Ground-Truth)
EARLY_LABELED_CSV_HEADERS = [
    "timestamp", "flow_instance_id", "src_ip", "dst_ip", "src_port", "dst_port", "protocol",
    "dur", "sbytes", "dbytes", "Spkts", "Dpkts",
    "Sload", "Dload", "smeansz", "dmeansz", "Ratio",
    "pkt_rate", "byte_rate",
] + DUAL_SCALE_TELEMETRY_COLS + [
    "hop_count", "path", "src_host", "dst_host", "locality",
    "label", "final_sbytes", "final_dbytes", "final_dur",
    "timestamp_epoch_ms", "record_source",
    "start_time_epoch"
]

# Bộ 2: Giám sát tài nguyên thiết bị (Switch & Host Containers)
DEVICE_CSV_HEADERS = [
    "timestamp", "node_name", "node_type", "cpu_percent",
    "memory_usage_mb", "memory_limit_mb", "memory_percent",
    "network_rx_bytes", "network_tx_bytes", "network_rx_mbps", "network_tx_mbps",
    "packet_drop_count", "tcam_entries", "tcam_usage_pct"
]

HEALTH_CSV_HEADERS = [
    "timestamp", "node_name", "node_type", "cpu_usage_pct", "ram_used_mb",
    "ram_limit_mb", "ram_usage_pct", "tcam_entries", "tcam_usage_pct", "total_tx_bytes", "total_rx_bytes",
    "tx_mbps", "rx_mbps", "total_tx_dropped", "total_rx_dropped", "total_errors"
]

# Bộ 3: Giám sát & Đánh giá đường truyền liên kết (Link Telemetry for GAT/PPO)
LINK_CSV_HEADERS = [
    "timestamp", "src_node", "dst_node", "src_port", "dst_port",
    "link_type", "capacity_mbps", "tx_bytes_delta", "tx_packets_delta",
    "tx_rate_mbps", "utilization_pct", "tx_dropped_delta", "tx_errors_delta",
    "backlog_bytes", "qdisc_drops_delta", "ce_packets_delta"
]

# Bộ 4: Chỉ số KPI đánh giá toàn mạng & Benchmark (Network KPIs)
KPI_CSV_HEADERS = [
    "timestamp", "active_flows_count", "active_elephant_flows", "active_mice_flows",
    "total_network_throughput_mbps", "bisection_utilization_pct",
    "overall_packet_loss_rate_pct", "total_network_drops",
    "jains_fairness_index", "jains_active_core_agg", "link_util_std_dev",
    "avg_hop_count", "avg_mice_duration_sec"
]

# Bộ 5: Giám sát độ sâu hàng đợi OVS & nhãn ECN (Queue Occupancy & ECN Backlog)
QUEUE_CSV_HEADERS = [
    "timestamp", "interface", "qdisc_kind", "backlog_bytes", "backlog_packets",
    "qlen", "drops", "ecn_marked", "overlimits"
]

# Bộ 6: Phân rã 11 giai đoạn Time-to-Steer (WP12 + Tầng 0 Active TTS & 10a/10b, 11a/11b)
TTS_CSV_HEADERS = [
    "timestamp", "flow_instance_id", "src_dpid", "src_ip", "dst_ip",
    "src_port", "dst_port", "proto", "selected_uplink_port",
    "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10", "t11",
    "stage1_ms", "stage2_ms", "stage3_ms", "stage4_ms", "stage5_ms", "stage6_ms",
    "stage7_ms", "stage8_ms", "stage9_ms", "stage10_ms", "stage11_ms", "total_tts_ms",
    "active_tts_ms", "stage10a_ipc_ms", "stage10b_gate_wait_ms",
    "stage11a_flowmod_build_ms", "stage11b_barrier_rtt_ms", "steer_source"
]


def parse_action_helper(act):
    """
    Tác dụng  : Bóc tách loại hành động (Action Type) và giá trị tương ứng.
    Mô tả     : Hỗ trợ bóc tách linh hoạt Action cả dạng Dict lẫn dạng String
                như 'OUTPUT:port' hoặc 'GROUP:group_id'. Phòng thủ triệt để với
                cổng logic ảo OpenFlow (CONTROLLER, LOCAL, IN_PORT, etc.) để không
                bao giờ ném lỗi ValueError int() làm crash tiến trình Management Plane.
    Gọi bởi   : determine_active_out_port(), trace_full_path().
    Đầu vào   : act (dict | str) — Cấu trúc dữ liệu action của OpenFlow rule.
    Đầu ra    : tuple (str | None, int | None) — (action_type, port_hoặc_group_id).
    """
    if isinstance(act, dict):
        act_type = str(act.get("type", "")).upper()
        if act_type == "OUTPUT":
            port_raw = act.get("port")
            try:
                p_val = int(port_raw)
                # Chỉ coi là cổng chuyển tiếp hợp lệ nếu < 0xFFFFFF00 (loại trừ OFPP_CONTROLLER = 0xfffffffd)
                if 0 < p_val < 0xFFFFFF00:
                    return "OUTPUT", p_val
                return "OUTPUT", None
            except (ValueError, TypeError):
                # port là 'CONTROLLER', 'LOCAL', None, v.v.
                return "OUTPUT", None
        elif act_type == "GROUP":
            gid_raw = act.get("group_id")
            try:
                return "GROUP", int(gid_raw)
            except (ValueError, TypeError):
                return "GROUP", None
    elif isinstance(act, str):
        act_clean = act.strip().upper()
        if act_clean.startswith("OUTPUT:"):
            parts = act.split(":")
            if len(parts) >= 2:
                try:
                    p_val = int(parts[1].strip())
                    if 0 < p_val < 0xFFFFFF00:
                        return "OUTPUT", p_val
                    return "OUTPUT", None
                except (ValueError, TypeError):
                    # Cổng là 'CONTROLLER', 'LOCAL', 'IN_PORT', v.v.
                    return "OUTPUT", None
        elif act_clean.startswith("GROUP:"):
            parts = act.split(":")
            if len(parts) >= 2:
                try:
                    return "GROUP", int(parts[1].strip())
                except (ValueError, TypeError):
                    return "GROUP", None
    return None, None


def parse_size_bytes(val_str):
    """
    Tác dụng  : Chuyển đổi chuỗi dung lượng sang đơn vị Bytes.
    Mô tả     : Phân tích các chuỗi dung lượng có hậu tố đơn vị (12.5MiB,
                1024MB, 500kB, 1.2GB) sang giá trị số thực Bytes tương ứng.
    Gọi bởi   : DockerStatsCollectorThread.run().
    Đầu vào   : val_str (str) — Chuỗi biểu diễn dung lượng.
    Đầu ra    : float — Dung lượng tính theo đơn vị Bytes (0.0 nếu không hợp lệ).
    """
    if not val_str or not isinstance(val_str, str):
        return 0.0
    val_str = val_str.strip().upper()
    m = re.match(r"^([\d\.]+)\s*([A-Z]*)$", val_str)
    if not m:
        return 0.0
    try:
        num = float(m.group(1))
        unit = m.group(2)
        if "G" in unit:
            return num * 1024.0 * 1024.0 * 1024.0
        elif "M" in unit:
            return num * 1024.0 * 1024.0
        elif "K" in unit:
            return num * 1024.0
        return num
    except Exception:
        # [CHANGED] Trả về 0.0 nếu chuỗi dung lượng không thể chuyển đổi số thực
        return 0.0


class DockerStatsCollectorThread(threading.Thread):
    """
    Luồng nền chuyên trách thu thập số liệu Docker Containers (CPU, RAM, Net I/O).
    Chạy bất đồng bộ để vòng lặp chính của Management Plane không bị nghẽn (zero block),
    ngăn ngừa triệt để lỗi TimeoutExpired khi hệ thống có 33 containers hoạt động dưới tải cao.
    Có cơ chế Stale Cache Retention lưu giữ snapshot mới nhất khi có lỗi tạm thời.
    """
    def __init__(self, poll_interval=2.0, timeout=8.0):
        """
        Tác dụng  : Khởi tạo luồng thu thập tài nguyên container nền.
        Mô tả     : Thiết lập chu kỳ truy vấn (poll_interval), thời gian chờ
                    subprocess (timeout), khóa thread Lock và bộ nhớ đệm.
        Gọi bởi   : ComprehensiveManagementPlane.__init__().
        Đầu vào   : poll_interval (float) — Chu kỳ truy vấn docker stats (giây).
                    timeout (float) — Thời hạn tối đa cho subprocess (giây).
        Đầu ra    : None.
        """
        super().__init__(daemon=True)
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.lock = threading.Lock()
        self.running = True
        self.cached_container_stats = {}
        self.last_update_time = 0.0

    def run(self):
        """
        Tác dụng  : Vòng lặp thu thập số liệu Docker containers định kỳ.
        Mô tả     : Thực thi 'docker stats --no-stream', bóc tách CPU %,
                    RAM used/limit, Net I/O và cập nhật vào cache; giữ nguyên
                    Stale Cache khi gặp lỗi hoặc Docker Daemon bận.
        Gọi bởi   : Khởi chạy ngầm khi gọi self.start().
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        while self.running:
            try:
                cmd = "docker stats --no-stream --format '{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.MemPerc}}\t{{.NetIO}}'"
                output = subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, timeout=self.timeout).decode()
                parsed = {}
                for line in output.strip().split("\n"):
                    if not line or "\t" not in line:
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 5:
                        raw_name = parts[0].strip()
                        c_name = raw_name.replace("mn.", "") if raw_name.startswith("mn.") else raw_name
                        cpu_raw = parts[1].replace("%", "").strip()
                        try:
                            cpu_pct = float(cpu_raw) if cpu_raw else 0.0
                        except ValueError:
                            # [CHANGED] Gán 0.0 nếu chuỗi phần trăm CPU không đúng định dạng số
                            cpu_pct = 0.0

                        # Phân tích RAM: used / limit
                        mem_parts = parts[2].split("/")
                        mem_used_bytes = parse_size_bytes(mem_parts[0]) if len(mem_parts) > 0 else 0.0
                        mem_limit_bytes = parse_size_bytes(mem_parts[1]) if len(mem_parts) > 1 else 1024.0 * 1024 * 1024
                        mem_used_mb = mem_used_bytes / (1024.0 * 1024.0)
                        mem_limit_mb = mem_limit_bytes / (1024.0 * 1024.0)

                        mem_pct_raw = parts[3].replace("%", "").strip()
                        try:
                            mem_pct = float(mem_pct_raw) if mem_pct_raw else (mem_used_mb / max(mem_limit_mb, 1.0) * 100.0)
                        except ValueError:
                            # [CHANGED] Gán 0.0 nếu chuỗi phần trăm RAM không đúng định dạng số
                            mem_pct = 0.0

                        # Phân tích Network I/O: rx / tx
                        net_parts = parts[4].split("/")
                        net_rx_bytes = parse_size_bytes(net_parts[0]) if len(net_parts) > 0 else 0.0
                        net_tx_bytes = parse_size_bytes(net_parts[1]) if len(net_parts) > 1 else 0.0

                        parsed[c_name] = {
                            "cpu_pct": cpu_pct,
                            "mem_used_mb": mem_used_mb,
                            "mem_limit_mb": mem_limit_mb,
                            "mem_pct": mem_pct,
                            "net_rx_bytes": net_rx_bytes,
                            "net_tx_bytes": net_tx_bytes
                        }
                if parsed:
                    with self.lock:
                        self.cached_container_stats.update(parsed)
                        self.last_update_time = time.time()
            except Exception:
                # [CHANGED] Giữ nguyên Stale Cache khi gặp Timeout hoặc Docker Daemon bận
                pass
            time.sleep(self.poll_interval)

    def get_stats(self):
        """
        Tác dụng  : Lấy bản sao snapshot thống kê tài nguyên các container.
        Mô tả     : Truy xuất an toàn luồng (thread-safe) từ điển số liệu CPU,
                    RAM, Net I/O mới nhất từ bộ nhớ đệm cache.
        Gọi bởi   : ComprehensiveManagementPlane.collect_device_telemetry().
        Đầu vào   : Không có.
        Đầu ra    : dict — Ánh xạ tên container tới từ điển các chỉ số tài nguyên.
        """
        with self.lock:
            return dict(self.cached_container_stats)

    def stop(self):
        """
        Tác dụng  : Dừng luồng thu thập DockerStatsCollectorThread.
        Mô tả     : Đặt biến cờ self.running = False để dừng vòng lặp ngầm.
        Gọi bởi   : main() trong khối xử lý KeyboardInterrupt.
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        self.running = False


class OVSQueueTelemetryCollectorThread(threading.Thread):
    """
    Luồng nền chuyên trách giám sát độ sâu hàng đợi buffer OVS và nhãn ECN (Queue Depth & ECN Backlog):
    - Tầng A (Linux Production): Raw AF_NETLINK Zero-Fork (RTM_GETQDISC | NLM_F_DUMP, ~0.8-1.5 ms/nhịp).
    - Tầng B (Fallback Linux): Single-Shot Batch 'tc -s -j qdisc show' nếu Netlink lỗi/tắt.
    - Tầng C (Windows/Unit Test): Trả về rỗng sạch không ném ngoại lệ.
    - Ghi nối tiếp queue_occupancy_ecn.csv bằng bộ đệm csv.writer mỗi 500 ms (loại bỏ hoàn toàn jitter Pandas).
    """
    def __init__(
        self,
        output_csv,
        poll_interval=0.05,
        use_netlink_qdisc=True,
        csv_flush_interval=0.5,
        telemetry_collector=None,
    ):
        """
        Tác dụng  : Khởi tạo luồng thu thập viễn trắc hàng đợi buffer OVS.
        Mô tả     : Thiết lập đường dẫn file CSV xuất dữ liệu, chu kỳ truy vấn,
                    backend Zero-Fork Netlink/tc fallback và bộ đệm ghi CSV không-Pandas.
        Gọi bởi   : ComprehensiveManagementPlane.__init__().
        Đầu vào   : output_csv (str) — Đường dẫn file queue_occupancy_ecn.csv.
                    poll_interval (float) — Chu kỳ truy vấn thống kê qdisc (giây).
                    use_netlink_qdisc (bool) — Bật đọc trực tiếp AF_NETLINK (Tier A).
                    csv_flush_interval (float) — Chu kỳ xả đệm CSV xuống đĩa (giây).
        Đầu ra    : None.
        """
        super().__init__(daemon=True, name="OVSQueueTelemetry")
        self.output_csv = output_csv
        self.poll_interval = max(float(poll_interval), 0.010)
        self.csv_flush_interval = max(float(csv_flush_interval), 0.10)
        self.running = True
        self.lock = threading.Lock()
        self.latest_queue_stats = {}
        self._csv_buffer = []
        if telemetry_collector is not None:
            self._telemetry = telemetry_collector
        elif KernelTelemetryCollector is not None:
            self._telemetry = KernelTelemetryCollector(
                use_netlink_qdisc=bool(use_netlink_qdisc),
                use_proc_net_dev=False,
            )
        else:
            self._telemetry = None

    @property
    def backend_name(self) -> str:
        if self._telemetry is not None:
            return self._telemetry.qdisc_backend_name
        return "Tier B: Legacy tc subprocess"

    def _flush_csv_buffer(self):
        if not self._csv_buffer or not self.output_csv:
            return
        rows = self._csv_buffer
        self._csv_buffer = []
        try:
            with open(self.output_csv, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                for rec in rows:
                    writer.writerow([rec.get(col, "") for col in QUEUE_CSV_HEADERS])
        except Exception:
            # Bỏ qua lỗi ghi file tạm thời khi CSV đang bị khóa bởi tiến trình khác
            pass

    def run(self):
        """
        Tác dụng  : Vòng lặp thu thập độ sâu hàng đợi OVS qua AF_NETLINK Zero-Fork (hoặc tc fallback).
        Mô tả     : Đọc toàn bộ qdisc (htb -> netem -> red), cập nhật RAM mỗi 25-50ms cho
                    FastGraphSynthesizerThread và xả đệm csv.writer mỗi 500ms.
        Gọi bởi   : Khởi chạy ngầm khi gọi self.start().
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        print(
            f"[QueueTelemetry] Backend: {self.backend_name} "
            f"({int(round(self.poll_interval * 1000))}ms | CSV flush {int(round(self.csv_flush_interval * 1000))}ms)"
        )
        last_csv_flush_ts = 0.0
        while self.running:
            t_loop_start = time.time()
            try:
                now_ts = t_loop_start
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                if self._telemetry is not None:
                    records, parsed_stats = self._telemetry.read_qdisc(timestamp_str=now_str)
                else:
                    records, parsed_stats = [], {}

                if parsed_stats:
                    with self.lock:
                        self.latest_queue_stats = parsed_stats
                if records and (now_ts - last_csv_flush_ts) >= self.csv_flush_interval:
                    last_csv_flush_ts = now_ts
                    self._csv_buffer.extend(records)
                    self._flush_csv_buffer()
            except Exception:
                # Graceful fallback nếu môi trường không phải Linux kernel hoặc lỗi đọc tạm thời
                pass
            elapsed = time.time() - t_loop_start
            sleep_sec = max(self.poll_interval - elapsed, 0.002)
            time.sleep(sleep_sec)
        self._flush_csv_buffer()

    def get_queue_stats(self):
        """
        Tác dụng  : Lấy bản sao snapshot thống kê hàng đợi OVS mới nhất.
        Mô tả     : Đọc an toàn luồng từ điển latest_queue_stats của các cổng.
        Gọi bởi   : ComprehensiveManagementPlane hoặc các module telemetry khác.
        Đầu vào   : Không có.
        Đầu ra    : dict — Ánh xạ tên giao tiếp (interface) tới thông số qdisc.
        """
        with self.lock:
            return dict(self.latest_queue_stats)

    def stop(self):
        """
        Tác dụng  : Dừng luồng OVSQueueTelemetryCollectorThread và đóng socket Netlink.
        Mô tả     : Gán self.running = False và giải phóng tài nguyên KernelTelemetryCollector.
        Gọi bởi   : main() trong khối xử lý KeyboardInterrupt.
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        self.running = False
        if getattr(self, "_telemetry", None) is not None:
            try:
                self._telemetry.close()
            except Exception:
                pass


class BiFlowStitcher:
    """
    Cỗ máy Ghép cặp Bi-Flow Bất đồng bộ (Asymmetric Bi-Flow Stitcher) & Tạo Dataset AI Bắt sớm 1-1:
    - Nhận sự kiện FlowRemoved từ Ryu Controller qua kênh IPC Stream.
    - Khóa cố định chiều Client-Initiator Lock (src_ip luôn là Client, dst_ip là Server).
    - Cấp phát và duy trì flow_instance_id xuyên suốt toàn bộ vòng đời.
    - Lưu giữ early_counters để kẹp đơn điệu cho Polling (chống tụt counter).
    - Gán nhãn hậu nghiệm (Retrospective Ground-Truth Labeling) cho cả Early và Removal.
    - Xuất bản ghi 1-1 ghép sẵn cho mô hình AI Bắt sớm (Zero Target Leakage).
    - TTL Sweeper: Tự động dọn dẹp các luồng đơn chiều (UDP) sau 3.0 giây, triệt tiêu 100% rò rỉ bộ nhớ.
    """
    def __init__(self, ttl_sec=3.0, s_threshold_bytes=65536, min_elephant_dur_sec=0.020):
        """
        Tác dụng  : Khởi tạo cỗ máy ghép cặp luồng hai chiều bất đồng bộ.
        Mô tả     : Thiết lập TTL dọn luồng đơn hướng, ngưỡng byte Voi/Chuột,
                    ngưỡng thời lượng tối thiểu luồng Voi (chống Microburst),
                    các cấu trúc dữ liệu hàng đợi và khóa threading Lock.
        Gọi bởi   : ComprehensiveManagementPlane.__init__().
        Đầu vào   : ttl_sec (float) — Thời hạn lưu giữ luồng đơn hướng (giây).
                    s_threshold_bytes (int) — Ngưỡng byte phân loại luồng Voi.
                    min_elephant_dur_sec (float) — Ngưỡng thời lượng tối thiểu luồng Voi (giây, mặc định 0.020s).
        Đầu ra    : None.
        """
        self.ttl_sec = ttl_sec
        self.s_threshold_bytes = s_threshold_bytes
        self.min_elephant_dur_sec = float(min_elephant_dur_sec)
        self.pending = {}  # canonical_key -> {"dirs": {dir_key: event_dict}, "first_ts": ts, "last_ts": ts}
        self.steered_wait = {}  # canonical_key -> {"deadline": ts, "idle_timeout": sec, "flow_instance_id": fid, "t_birth": ts}
        self.committed = []
        self.early_snapshots = {}  # canonical_key -> dict(early_dict)
        self.committed_early_labeled = []
        self.known_initiators = {}  # canonical_key -> dict(flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto, t_birth)
        self.early_counters = {}    # canonical_key -> (sbytes, dbytes, Spkts, Dpkts)
        self.lock = threading.Lock()

    def drain_early_labeled(self):
        """
        Tác dụng  : Rút toàn bộ bản ghi luồng 8ms đã được gán nhãn Ground-Truth ra khỏi bộ đệm.
        Mô tả     : Trả về các mẫu huấn luyện cho AI Classifier (đặc trưng đo tại 8ms, nhãn gán khi kết thúc luồng).
        Gọi bởi   : ComprehensiveManagementPlane.collect_and_save_all().
        Đầu vào   : Không có.
        Đầu ra    : list[dict] — Danh sách bản ghi 8ms đã có nhãn.
        """
        with self.lock:
            recs = self.committed_early_labeled
            self.committed_early_labeled = []
            return recs

    def _create_early_labeled_record(self, early_snap, flow_id, final_sbytes, final_dbytes, final_dur):
        """Tạo bản ghi đặc trưng 8ms kèm nhãn Ground-Truth để huấn luyện AI Classifier."""
        if not early_snap:
            return None
        dur_e = max(float(early_snap.get("dur", 0.008)), 1e-6)
        sb_e = int(early_snap.get("sbytes", 0))
        db_e = int(early_snap.get("dbytes", 0))
        sp_e = max(int(early_snap.get("Spkts", 1)), 1 if sb_e > 0 else 0)
        dp_e = int(early_snap.get("Dpkts", 0))
        eps = 1e-6

        sload = round(sb_e / dur_e, 2)
        dload = round(db_e / dur_e, 2)
        smeansz = round(sb_e / max(sp_e, 1), 2)
        dmeansz = round(db_e / max(dp_e, 1), 2)
        ratio = round(sb_e / (db_e + eps), 4)
        pkt_rate = round((sp_e + dp_e) / dur_e, 2)
        byte_rate = round((sb_e + db_e) / dur_e, 2)

        # Gán nhãn Ground-Truth: 0 nếu max(final_sbytes, final_dbytes) >= S_threshold_bytes (64KB) VÀ final_dur > min_elephant_dur_sec (0.020s), ngược lại 1
        # Hỗ trợ cả Client-Push (Upload: final_sbytes lớn) và Client-Pull (Download: final_dbytes lớn)
        # Các luồng >= 64KB nhưng hoàn thành trong <= 20ms là Microburst (ChameleMon SIGCOMM 2023 / RFC 8257) được phân loại là Chuột (MiceFlow nhãn 1)
        s_th = int(self.s_threshold_bytes or 65536)
        min_dur = float(getattr(self, "min_elephant_dur_sec", 0.020) or 0.020)
        sb_final = int(final_sbytes or 0)
        db_final = int(final_dbytes or 0)
        is_ele = 0 if (max(sb_final, db_final) >= s_th and float(final_dur or 0.0) > min_dur) else 1

        rec = {
            "timestamp": early_snap.get("timestamp_str"),
            "flow_instance_id": flow_id,
            "src_ip": early_snap.get("src_ip"),
            "dst_ip": early_snap.get("dst_ip"),
            "src_port": early_snap.get("src_port"),
            "dst_port": early_snap.get("dst_port"),
            "protocol": early_snap.get("protocol"),
            "dur": round(dur_e, 6),
            "sbytes": sb_e,
            "dbytes": db_e,
            "Spkts": sp_e,
            "Dpkts": dp_e,
            "Sload": sload,
            "Dload": dload,
            "smeansz": smeansz,
            "dmeansz": dmeansz,
            "Ratio": ratio,
            "pkt_rate": pkt_rate,
            "byte_rate": byte_rate,
            "hop_count": 0,
            "path": "",
            "src_host": "",
            "dst_host": "",
            "locality": "",
            "label": is_ele,
            "final_sbytes": int(final_sbytes),
            "final_dbytes": int(final_dbytes),
            "final_dur": round(float(final_dur), 4),
            "timestamp_epoch_ms": early_snap.get("timestamp_epoch_ms"),
            "record_source": early_snap.get("record_source", "early_probe_sub10ms"),
            "start_time_epoch": round(float(early_snap.get("start_time_epoch") or early_snap.get("t_birth") or (float(early_snap.get("timestamp_epoch_ms", 0))/1000.0)), 6)
        }
        for col in DUAL_SCALE_TELEMETRY_COLS:
            rec[col] = early_snap.get(col, 0)
        return rec

    def make_canonical_key(self, s_ip, s_pt, d_ip, d_pt, proto):
        """
        Tác dụng  : Sinh khóa định danh chuẩn hóa (Canonical Key) cho luồng.
        Mô tả     : Sắp xếp hai đầu mút (IP, Port) để tạo khóa bất biến không
                    phụ thuộc vào chiều truyền của gói tin.
        Gọi bởi   : add_event(), sweep_ttl().
        Đầu vào   : s_ip (str) — IP nguồn.
                    s_pt (int) — Port nguồn.
                    d_ip (str) — IP đích.
                    d_pt (int) — Port đích.
                    proto (int) — Giao thức vận chuyển IP (TCP/UDP/ICMP).
        Đầu ra    : tuple — ((min_ip, min_pt), (max_ip, max_pt), proto).
        """
        end_a = (s_ip, s_pt)
        end_b = (d_ip, d_pt)
        return (min(end_a, end_b), max(end_a, end_b), proto)

    def get_early_counters(self, c_key):
        """
        Tác dụng  : Truy xuất bộ đếm gói/byte ở giai đoạn chụp sớm (Early Probe).
        Mô tả     : Đọc an toàn từ điển early_counters để thực hiện kẹp đơn điệu
                    (monotonic clamping) tại poller, tránh sụt giảm counter.
        Gọi bởi   : ComprehensiveManagementPlane.extract_biflow_stats().
        Đầu vào   : c_key (tuple) — Khóa Canonical Key của luồng.
        Đầu ra    : tuple | None — (sbytes, dbytes, Spkts, Dpkts) hoặc None.
        """
        with self.lock:
            return self.early_counters.get(c_key)

    def get_initiator(self, c_key):
        """
        Tác dụng  : Lấy thông tin chiều khởi tạo Client-Initiator của luồng.
        Mô tả     : Trả về thông tin gốc Client (src_ip, src_port) và Server
                    cùng flow_instance_id đã khóa từ gói tin đầu tiên.
        Gọi bởi   : ComprehensiveManagementPlane.extract_biflow_stats().
        Đầu vào   : c_key (tuple) — Khóa Canonical Key của luồng.
        Đầu ra    : dict | None — Từ điển thông tin initiator hoặc None.
        """
        with self.lock:
            return self.known_initiators.get(c_key)

    @staticmethod
    def _extract_event_ms(evt, fallback_ts):
        if not evt:
            return int(fallback_ts * 1000)
        if evt.get("timestamp_epoch_ms"):
            return int(evt["timestamp_epoch_ms"])
        if evt.get("timestamp"):
            return int(float(evt["timestamp"]) * 1000)
        return int(fallback_ts * 1000)

    def _merge_dir_event(self, existing, incoming, now_ts):
        """
        Cộng dồn chính xác bộ đếm byte/packet/duration giữa pha trước bẻ lái (cookie=0x150)
        và pha sau bẻ lái (cookie=0x1000) trên cùng một chiều (src_ip, src_port -> dst_ip, dst_port).
        """
        merged = dict(existing)
        merged["bytes"] = int(existing.get("bytes", 0)) + int(incoming.get("bytes", 0))
        merged["pkts"] = int(existing.get("pkts", 0)) + int(incoming.get("pkts", 0))

        e_ms = self._extract_event_ms(existing, now_ts)
        i_ms = self._extract_event_ms(incoming, now_ts)
        latest = existing if e_ms >= i_ms else incoming
        merged["timestamp_epoch_ms"] = max(e_ms, i_ms)
        merged["timestamp"] = max(float(existing.get("timestamp", 0.0) or 0.0), float(incoming.get("timestamp", 0.0) or 0.0)) or now_ts
        merged["timestamp_str"] = (
            latest.get("timestamp_str")
            or incoming.get("timestamp_str")
            or existing.get("timestamp_str")
            or datetime.fromtimestamp(merged["timestamp_epoch_ms"] / 1000.0).strftime("%Y-%m-%d %H:%M:%S.%f")
        )

        # Bảo toàn t_birth sớm nhất & t_end muộn nhất để dur = max(t_end_150, t_end_1000) - t_birth
        births = [
            float(v) for v in (
                existing.get("start_time_epoch"),
                existing.get("t_birth"),
                incoming.get("start_time_epoch"),
                incoming.get("t_birth"),
            ) if v is not None and float(v) > 0.0
        ]
        ends = [
            float(v) for v in (
                existing.get("t_end_epoch"),
                incoming.get("t_end_epoch"),
            ) if v is not None and float(v) > 0.0
        ]
        if births:
            t_birth_min = min(births)
            merged["start_time_epoch"] = round(t_birth_min, 6)
        else:
            t_birth_min = None
        if ends:
            t_end_max = max(ends)
            merged["t_end_epoch"] = round(t_end_max, 6)
        else:
            t_end_max = None

        dur_candidates = [
            float(existing.get("dur", 0.0) or 0.0),
            float(incoming.get("dur", 0.0) or 0.0),
            0.001,
        ]
        if t_birth_min is not None and t_end_max is not None and t_end_max >= t_birth_min:
            dur_candidates.append(t_end_max - t_birth_min)
        merged["dur"] = round(max(dur_candidates), 6)

        for k in ("flow_instance_id", "orig_src_ip", "orig_dst_ip", "orig_src_port", "orig_dst_port"):
            if not merged.get(k) and incoming.get(k):
                merged[k] = incoming[k]
        merged["has_steered_merge"] = True
        return merged

    def _commit_biflow_events_locked(self, c_key, e1, e2, proto, now_ts):
        """Ghép 2 chiều đã gom thành bản ghi Bi-Flow hoàn chỉnh (phải gọi khi đang giữ self.lock)."""
        init_info = self.known_initiators.get(c_key)
        svc_ports = (5201, 5202, 5203, 5204, 9999)
        if init_info:
            fwd_ip = init_info["src_ip"]
            bwd_ip = init_info["dst_ip"]
            fwd_pt = init_info["src_port"]
            bwd_pt = init_info["dst_port"]
            flow_id = init_info["flow_instance_id"]
            if e1["src_ip"] == fwd_ip and int(e1.get("src_port", 0)) == int(fwd_pt):
                sbytes = e1["bytes"]
                Spkts = e1["pkts"]
                dbytes = e2["bytes"]
                Dpkts = e2["pkts"]
            else:
                sbytes = e2["bytes"]
                Spkts = e2["pkts"]
                dbytes = e1["bytes"]
                Dpkts = e1["pkts"]
        else:
            # Khóa chặt chiều Client-Initiator cho cả luồng Push và Pull khi vắng mặt known_initiators
            orig_s_ip = e1.get("orig_src_ip") or e2.get("orig_src_ip")
            orig_s_pt = int(e1.get("orig_src_port") or e2.get("orig_src_port") or 0)
            e1_s_pt = int(e1.get("src_port", 0))
            e1_d_pt = int(e1.get("dst_port", 0))

            if orig_s_ip and orig_s_pt > 0 and (
                (e1["src_ip"] == orig_s_ip and e1_s_pt == orig_s_pt)
                or (e2["src_ip"] == orig_s_ip and int(e2.get("src_port", 0)) == orig_s_pt)
            ):
                if e1["src_ip"] == orig_s_ip and e1_s_pt == orig_s_pt:
                    fwd_e, bwd_e = e1, e2
                else:
                    fwd_e, bwd_e = e2, e1
            elif e1_d_pt in svc_ports and e1_s_pt not in svc_ports:
                fwd_e, bwd_e = e1, e2
            elif e1_s_pt in svc_ports and e1_d_pt not in svc_ports:
                fwd_e, bwd_e = e2, e1
            elif e1.get("bytes", 0) >= e2.get("bytes", 0):
                fwd_e, bwd_e = e1, e2
            else:
                fwd_e, bwd_e = e2, e1

            fwd_ip, bwd_ip = fwd_e["src_ip"], fwd_e["dst_ip"]
            fwd_pt, bwd_pt = fwd_e["src_port"], fwd_e["dst_port"]
            sbytes = fwd_e["bytes"]
            dbytes = bwd_e["bytes"]
            Spkts = fwd_e["pkts"]
            Dpkts = bwd_e["pkts"]
            flow_id = (
                fwd_e.get("flow_instance_id")
                or bwd_e.get("flow_instance_id")
                or f"flow_{fwd_ip}_{fwd_pt}_{bwd_ip}_{bwd_pt}_{proto}_{int(now_ts * 1000)}"
            )

        if sbytes == 0 and dbytes == 0:
            return

        e1_ms = self._extract_event_ms(e1, now_ts)
        e2_ms = self._extract_event_ms(e2, now_ts)
        latest_e = e1 if e1_ms >= e2_ms else e2
        timestamp_epoch_ms = max(e1_ms, e2_ms)
        timestamp_str = (
            latest_e.get("timestamp_str")
            or e2.get("timestamp_str")
            or e1.get("timestamp_str")
            or datetime.fromtimestamp(timestamp_epoch_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S.%f")
        )

        # Trích xuất t_birth sớm nhất & t_end muộn nhất để tính dur chuẩn cho cả luồng đã bẻ lái 0x150+0x1000
        births = [
            float(v) for v in (
                e1.get("start_time_epoch"),
                e2.get("start_time_epoch"),
                e1.get("t_birth"),
                e2.get("t_birth"),
                init_info.get("start_time_epoch") if init_info else None,
                init_info.get("t_birth") if init_info else None,
            ) if v is not None and float(v) > 0.0
        ]
        ends = [
            float(v) for v in (
                e1.get("t_end_epoch"),
                e2.get("t_end_epoch"),
            ) if v is not None and float(v) > 0.0
        ]
        dur_base = max(float(e1.get("dur", 0.0) or 0.0), float(e2.get("dur", 0.0) or 0.0), 0.001)
        if births:
            t_birth_final = min(births)
        else:
            t_birth_final = max(0.0, timestamp_epoch_ms / 1000.0 - dur_base)
        if ends and max(ends) >= t_birth_final:
            dur = round(max(dur_base, max(ends) - t_birth_final), 6)
        else:
            dur = round(dur_base, 6)

        rec_source = "flow_removed_push_unilateral" if dbytes == 0 else "flow_removed_push"
        self.committed.append({
            "flow_instance_id": flow_id,
            "src_ip": fwd_ip,
            "dst_ip": bwd_ip,
            "src_port": fwd_pt,
            "dst_port": bwd_pt,
            "protocol": proto,
            "dur": dur,
            "sbytes": sbytes,
            "dbytes": dbytes,
            "Spkts": Spkts,
            "Dpkts": Dpkts,
            "label": -1,  # Bảo toàn dữ liệu viễn trắc thô (gán nhãn thực hiện ở giai đoạn chuẩn hóa WP09)
            "record_source": rec_source,
            "duration_source": "hardware_flow_removed",
            "is_completed": 1,
            "timestamp_epoch_ms": timestamp_epoch_ms,
            "timestamp_str": timestamp_str,
            "start_time_epoch": round(t_birth_final, 6),
        })

        # Ghép đặc trưng 8ms đã lưu với kết quả thực tế cuối đời luồng để tạo Dataset huấn luyện AI
        early_snap = self.early_snapshots.pop(c_key, None)
        if early_snap:
            labeled_rec = self._create_early_labeled_record(early_snap, flow_id, sbytes, dbytes, dur)
            if labeled_rec:
                self.committed_early_labeled.append(labeled_rec)

    def _commit_unilateral_event_locked(self, c_key, e, now_ts):
        """Cam kết luồng đơn chiều quá hạn TTL (phải gọi khi đang giữ self.lock)."""
        e_ms = self._extract_event_ms(e, now_ts)
        s_ip = e["src_ip"]
        d_ip = e["dst_ip"]
        s_pt = e["src_port"]
        d_pt = e["dst_port"]
        proto = e["proto"]
        init_info = self.known_initiators.get(c_key)
        svc_ports = (5201, 5202, 5203, 5204, 9999)
        if init_info:
            fwd_ip = init_info["src_ip"]
            bwd_ip = init_info["dst_ip"]
            fwd_pt = init_info["src_port"]
            bwd_pt = init_info["dst_port"]
            flow_id = init_info["flow_instance_id"]
        else:
            orig_s_ip = e.get("orig_src_ip")
            orig_s_pt = int(e.get("orig_src_port") or 0)
            orig_d_ip = e.get("orig_dst_ip")
            orig_d_pt = int(e.get("orig_dst_port") or 0)
            if orig_s_ip and orig_d_ip and orig_s_pt > 0 and orig_d_pt > 0:
                fwd_ip, bwd_ip = orig_s_ip, orig_d_ip
                fwd_pt, bwd_pt = orig_s_pt, orig_d_pt
            elif int(s_pt) in svc_ports and int(d_pt) not in svc_ports:
                fwd_ip, bwd_ip = d_ip, s_ip
                fwd_pt, bwd_pt = d_pt, s_pt
            else:
                fwd_ip, bwd_ip = s_ip, d_ip
                fwd_pt, bwd_pt = s_pt, d_pt
            flow_id = e.get("flow_instance_id") or f"flow_{fwd_ip}_{fwd_pt}_{bwd_ip}_{bwd_pt}_{proto}_{e_ms}"

        if s_ip == fwd_ip and int(s_pt) == int(fwd_pt):
            sbytes = int(e.get("bytes", 0))
            dbytes = 0
            spkts_uni = int(e.get("pkts", 1))
            dpkts_uni = 0
        else:
            sbytes = 0
            dbytes = int(e.get("bytes", 0))
            spkts_uni = 0
            dpkts_uni = int(e.get("pkts", 1))

        dur_val = max(float(e.get("dur", 0.001) or 0.001), 0.001)
        t_birth_uni = float(
            e.get("start_time_epoch")
            or e.get("t_birth")
            or (init_info.get("start_time_epoch") if init_info else None)
            or (init_info.get("t_birth") if init_info else None)
            or max(0.0, e_ms / 1000.0 - dur_val)
        )
        t_end_uni = e.get("t_end_epoch")
        if t_end_uni is not None and float(t_end_uni) >= t_birth_uni:
            dur_val = round(max(dur_val, float(t_end_uni) - t_birth_uni), 6)

        self.committed.append({
            "flow_instance_id": flow_id,
            "src_ip": fwd_ip,
            "dst_ip": bwd_ip,
            "src_port": fwd_pt,
            "dst_port": bwd_pt,
            "protocol": proto,
            "dur": dur_val,
            "sbytes": sbytes,
            "dbytes": dbytes,
            "Spkts": spkts_uni,
            "Dpkts": dpkts_uni,
            "label": -1,  # Bảo toàn dữ liệu viễn trắc thô (gán nhãn thực hiện ở giai đoạn chuẩn hóa WP09)
            "record_source": "flow_removed_push_unilateral",
            "duration_source": "hardware_flow_removed",
            "is_completed": 1,
            "timestamp_epoch_ms": e_ms,
            "timestamp_str": e.get("timestamp_str") or datetime.fromtimestamp(e_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S.%f"),
            "start_time_epoch": round(t_birth_uni, 6),
        })

        early_snap = self.early_snapshots.pop(c_key, None)
        if early_snap:
            labeled_rec = self._create_early_labeled_record(early_snap, flow_id, sbytes, dbytes, dur_val)
            if labeled_rec:
                self.committed_early_labeled.append(labeled_rec)

    def add_event(self, event):
        """
        Tác dụng  : Tiếp nhận và xử lý sự kiện viễn trắc luồng từ Ryu Controller.
        Mô tả     : Xử lý bản ghi EARLY_FLOW_STATS (<10ms), đánh dấu FLOW_STEER_ACTIVE,
                    và cộng dồn + ghép cặp hai chiều FlowRemoved (cookie 0x150 + 0x1000) thành Bi-flow.
        Gọi bởi   : TelemetryIPCClientThread.run() khi nhận được sự kiện IPC.
        Đầu vào   : event (dict) — Dữ liệu sự kiện viễn trắc luồng dạng từ điển.
        Đầu ra    : None.
        """
        now_ts = time.time()
        ev_type = event.get("type")

        # 0. Ghi nhận luồng vừa cài luật bẻ lái Priority 1000 (cookie=0x1000) để chờ cộng dồn trước khi chốt Bi-Flow
        if ev_type == "FLOW_STEER_ACTIVE":
            s_ip = event.get("src_ip")
            d_ip = event.get("dst_ip")
            s_pt = int(event.get("src_port", 0) or 0)
            d_pt = int(event.get("dst_port", 0) or 0)
            proto = int(event.get("proto", 0) or 0)
            if not (s_ip and d_ip):
                return
            c_key = self.make_canonical_key(s_ip, s_pt, d_ip, d_pt, proto)
            idle_to = float(event.get("idle_timeout", 60.0) or 60.0)
            with self.lock:
                self.steered_wait[c_key] = {
                    "deadline": now_ts + idle_to + 15.0,
                    "idle_timeout": idle_to,
                    "flow_instance_id": event.get("flow_instance_id"),
                    "t_birth": event.get("t_birth"),
                }
            return

        # 1. Xử lý tức thì bản ghi chụp sớm ở mốc < 10ms (EARLY_FLOW_STATS đã ghép 2 chiều tại Controller)
        if ev_type == "EARLY_FLOW_STATS":
            sbytes = int(event.get("sbytes", 0))
            dbytes = int(event.get("dbytes", 0))
            if sbytes == 0 and dbytes == 0:
                return
            s_ip = event["src_ip"]
            d_ip = event["dst_ip"]
            s_pt = int(event.get("src_port", 0))
            d_pt = int(event.get("dst_port", 0))
            proto = int(event.get("proto", 0))
            c_key = self.make_canonical_key(s_ip, s_pt, d_ip, d_pt, proto)

            e_ms = int(event.get("timestamp_epoch_ms") or (float(event["timestamp"]) * 1000 if event.get("timestamp") else now_ts * 1000))
            t_str = event.get("timestamp_str") or datetime.fromtimestamp(e_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S.%f")

            flow_id = event.get("flow_instance_id") or f"flow_{s_ip}_{s_pt}_{d_ip}_{d_pt}_{proto}_{e_ms}"
            dur_early = max(float(event.get("dur", 0.008)), 1e-5)
            Spkts = max(int(event.get("Spkts", 1)), 1 if sbytes > 0 else 0)
            Dpkts = int(event.get("Dpkts", 0))

            tot_pkts = Spkts + Dpkts
            rec_source = event.get("record_source") or ("early_probe_sub10ms" if (dur_early <= 0.010 or tot_pkts <= 10) else "early_probe_extended")

            t_birth = float(
                event.get("start_time_epoch")
                or event.get("t_birth")
                or event.get("timestamps_envelope", {}).get("t0_packet_in")
                or max(0.0, e_ms / 1000.0 - dur_early)
            )

            with self.lock:
                self.known_initiators[c_key] = {
                    "flow_instance_id": flow_id,
                    "src_ip": s_ip,
                    "dst_ip": d_ip,
                    "src_port": s_pt,
                    "dst_port": d_pt,
                    "proto": proto,
                    "t_birth": t_birth,
                    "start_time_epoch": t_birth
                }
                self.early_counters[c_key] = (sbytes, dbytes, Spkts, Dpkts)

                early_dict = {
                    "flow_instance_id": flow_id,
                    "src_ip": s_ip,
                    "dst_ip": d_ip,
                    "src_port": s_pt,
                    "dst_port": d_pt,
                    "protocol": proto,
                    "dur": dur_early,
                    "sbytes": sbytes,
                    "dbytes": dbytes,
                    "Spkts": Spkts,
                    "Dpkts": Dpkts,
                    "record_source": rec_source,
                    "duration_source": "hardware_early_probe",
                    "is_completed": 0,
                    "timestamp_epoch_ms": e_ms,
                    "timestamp_str": t_str,
                    "start_time_epoch": round(t_birth, 6)
                }
                for col in DUAL_SCALE_TELEMETRY_COLS:
                    early_dict[col] = event.get(col, 0)
                self.committed.append(early_dict)
                if c_key not in self.early_snapshots:
                    self.early_snapshots[c_key] = dict(early_dict)
            return

        # 2. Bỏ qua sự kiện Egress Priority 950 (cookie=0x950) khi cộng byte để không đếm kép với Ingress 0x1000
        cookie = int(event.get("cookie", 0x150) or 0)
        if cookie == 0x950 or bool(event.get("is_egress_rule", False)):
            return

        s_ip = event.get("src_ip")
        d_ip = event.get("dst_ip")
        s_pt = int(event.get("src_port", 0) or 0)
        d_pt = int(event.get("dst_port", 0) or 0)
        proto = int(event.get("proto", 0) or 0)
        if not (s_ip and d_ip):
            return

        c_key = self.make_canonical_key(s_ip, s_pt, d_ip, d_pt, proto)
        dir_key = (s_ip, s_pt, d_ip, d_pt)
        is_steered_phase = (cookie == 0x1000) or bool(event.get("is_steered_rule", False))
        expect_followup = bool(event.get("expect_steered_followup", False))

        with self.lock:
            if expect_followup and c_key not in self.steered_wait:
                self.steered_wait[c_key] = {
                    "deadline": now_ts + 75.0,
                    "idle_timeout": 60.0,
                    "flow_instance_id": event.get("flow_instance_id"),
                    "t_birth": event.get("start_time_epoch"),
                }

            entry = self.pending.get(c_key)
            if entry is None:
                entry = {"dirs": {}, "first_ts": now_ts, "last_ts": now_ts}
                self.pending[c_key] = entry
            entry["last_ts"] = now_ts

            if dir_key in entry["dirs"]:
                entry["dirs"][dir_key] = self._merge_dir_event(entry["dirs"][dir_key], event, now_ts)
            else:
                entry["dirs"][dir_key] = dict(event)

            if is_steered_phase:
                self.steered_wait.pop(c_key, None)

            waiting_for_1000 = c_key in self.steered_wait
            if (not waiting_for_1000) and len(entry["dirs"]) >= 2:
                self.pending.pop(c_key, None)
                dir_vals = list(entry["dirs"].values())
                self._commit_biflow_events_locked(c_key, dir_vals[0], dir_vals[1], proto, now_ts)

    def sweep_ttl(self):
        """
        Tác dụng  : Quét dọn các luồng đơn chiều quá hạn TTL trong hàng đợi pending.
        Mô tả     : Bảo lưu các luồng đang chờ luật Priority 1000 (cookie=0x1000) cho tới
                    hạn deadline an toàn, sau đó xả sạch các luồng quá hạn để tránh rò rỉ RAM.
        Gọi bởi   : TelemetryIPCClientThread.run() theo chu kỳ 1.0 giây.
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        now_ts = time.time()
        expired_keys = []
        with self.lock:
            for k, entry in list(self.pending.items()):
                wait_info = self.steered_wait.get(k)
                if wait_info is not None:
                    if now_ts >= float(wait_info.get("deadline", 0.0)):
                        self.steered_wait.pop(k, None)
                        expired_keys.append(k)
                elif now_ts - float(entry.get("last_ts", now_ts)) >= self.ttl_sec:
                    expired_keys.append(k)

            for k in expired_keys:
                entry = self.pending.pop(k, None)
                if not entry:
                    continue
                dir_vals = list(entry.get("dirs", {}).values())
                if len(dir_vals) >= 2:
                    proto_k = int(dir_vals[0].get("proto", 0) or 0)
                    self._commit_biflow_events_locked(k, dir_vals[0], dir_vals[1], proto_k, now_ts)
                elif len(dir_vals) == 1:
                    self._commit_unilateral_event_locked(k, dir_vals[0], now_ts)

            # Dọn dẹp mọi bản ghi steered_wait mồ côi đã quá hạn deadline
            stale_wait = [k for k, w in self.steered_wait.items() if now_ts >= float(w.get("deadline", 0.0))]
            for k in stale_wait:
                self.steered_wait.pop(k, None)

            # Dọn dẹp các snapshot 8ms quá hạn 15 phút nếu luồng không bao giờ đóng
            stale_early = [k for k, v in self.early_snapshots.items() if (now_ts - (v.get("timestamp_epoch_ms", 0) / 1000.0)) > 900]
            for k in stale_early:
                self.early_snapshots.pop(k, None)

    def drain_committed(self):
        """
        Tác dụng  : Rút toàn bộ bản ghi luồng đã cam kết ra khỏi bộ đệm.
        Mô tả     : Làm rỗng danh sách self.committed dưới bảo vệ khóa thread Lock
                    và trả về tập hợp các bản ghi luồng hoàn chỉnh.
        Gọi bởi   : ComprehensiveManagementPlane.collect_flow_dataset().
        Đầu vào   : Không có.
        Đầu ra    : list[dict] — Danh sách các bản ghi luồng đã hoàn tất.
        """
        with self.lock:
            records = self.committed
            self.committed = []
            return records


class ZmqAiBridgeClient:
    """
    Cầu nối ZeroMQ tốc độ cao tại Management Plane (Máy A) giao tiếp với AI Server (Máy B).
    - Hỗ trợ ZeroMQ (pyzmq) chuẩn REQ/REP ở cổng TCP:5555 và tự động fallback sang
      Persistent TCP NDJSON nếu môi trường chưa cài đặt pyzmq.
    - Hỗ trợ cơ chế Fail-Open: Nếu Máy B quá tải hoặc đứt kết nối (> timeout_ms),
      mạng tự động giữ nguyên định tuyến ECMP mặc định tại Data Plane mà không làm gián đoạn luồng.
    - Kết nối trực tiếp tới cổng nội bộ 6655 của controller.py để đẩy lệnh STEER_DECISION_REP.
    """
    def __init__(
        self,
        ai_endpoint="tcp://127.0.0.1:5555",
        ryu_steer_host="127.0.0.1",
        ryu_steer_port=6655,
        timeout_ms=50,
        host_switch_map=None,
        stage1_pre_filter_enable=True,
        stage1_min_bytes=1500,
        stage1_min_pkts=3,
        stage2_catchup_enable=True,
        stage2_threshold_bytes=65536,
        stage2_min_delta_bytes=65536,
        direct_dealer_router_enabled=False,
        graph_pub_port=5556,
        proactive_pub_port=5557,
        proactive_weight_table_enabled=False,
        proactive_shm_path="/dev/shm/dcn_proactive_weights.json",
        sharding_enabled=False,
        shard_steer_ports=None,
    ):
        self.ai_endpoint = ai_endpoint
        self.ryu_steer_host = ryu_steer_host
        self.ryu_steer_port = int(ryu_steer_port)
        self.timeout_ms = int(timeout_ms)
        self.host_switch_map = host_switch_map or {}

        # Cấu hình Cổng lọc sơ cấp Lớp 1 (8ms) & Lưới vét Hậu kiểm Lớp 2 (500ms)
        self.stage1_pre_filter_enable = bool(stage1_pre_filter_enable)
        self.stage1_min_bytes = int(stage1_min_bytes)
        self.stage1_min_pkts = int(stage1_min_pkts)
        self.stage2_catchup_enable = bool(stage2_catchup_enable)
        self.stage2_threshold_bytes = int(stage2_threshold_bytes)
        self.stage2_min_delta_bytes = int(stage2_min_delta_bytes)
        self.steered_flows = set()
        self.ecn_k_bytes = 30000.0
        try:
            t_cfg_path = os.path.join(os.path.dirname(__file__), "traffic_config.json")
            if os.path.exists(t_cfg_path):
                with open(t_cfg_path, "r", encoding="utf-8") as tf:
                    self.ecn_k_bytes = float(json.load(tf).get("ecn_settings", {}).get("marking_threshold_k_bytes", 30000))
        except Exception:
            pass

        # Phân tách host/port dự phòng cho chế độ TCP fallback khi chưa cài pyzmq
        ep_clean = ai_endpoint.replace("tcp://", "").strip()
        if ":" in ep_clean:
            h_part, p_part = ep_clean.rsplit(":", 1)
            self.ai_tcp_host = "127.0.0.1" if h_part in ("*", "0.0.0.0") else h_part
            self.ai_tcp_port = int(p_part)
        else:
            self.ai_tcp_host = "127.0.0.1"
            self.ai_tcp_port = 5555

        self.ctx = zmq.Context() if zmq is not None else None
        self.zmq_sock = None
        self.tcp_fallback_sock = None
        # TTS #7: Async ZMQ DEALER + PUB graph_state_gt (:5556) & TTS #11: SUB proactive table (:5557)
        self.direct_dealer_router_enabled = bool(direct_dealer_router_enabled)
        self.graph_pub_port = int(graph_pub_port)
        self.proactive_pub_port = int(proactive_pub_port)
        self.proactive_weight_table_enabled = bool(proactive_weight_table_enabled)
        self.proactive_shm_path = str(proactive_shm_path)
        self.sharding_enabled = bool(sharding_enabled)
        self.shard_steer_ports = list(shard_steer_ports or [6655, 6665, 6675])
        self._shard_ryu_socks = {}
        self._req_id_counter = 0
        self._graph_pub_sock = None
        self._last_graph_pub_ts = 0.0
        self._ai_graph_sub_ready = False
        self._proactive_sub_sock = None
        self._latest_proactive_table = {}
        if self.ctx is not None:
            self._init_zmq_socket()
            if self.direct_dealer_router_enabled:
                try:
                    self._graph_pub_sock = self.ctx.socket(zmq.PUB)
                    self._graph_pub_sock.setsockopt(zmq.SNDHWM, 64)
                    self._graph_pub_sock.setsockopt(zmq.LINGER, 0)
                    self._graph_pub_sock.bind(f"tcp://0.0.0.0:{self.graph_pub_port}")
                except Exception:
                    self._graph_pub_sock = None

        # Kết nối TCP/ZMQ nội bộ giữ sống tới controller.py (Cổng 6655) để đẩy lệnh Steer & WCMP tức thời
        self.ryu_sock = None
        self._ryu_sock_lock = threading.Lock()
        self._connect_ryu_steer_socket()

        # Trạng thái đồ thị mạng G_t được cập nhật định kỳ từ Management Plane
        self._graph_lock = threading.Lock()
        self._latest_graph_state = {
            "node_features": [],
            "edge_index": [[], []],
            "edge_attr_utilization": []
        }

        # Hàng đợi bất đồng bộ để không bao giờ làm nghẽn luồng thu thập Telemetry 6654
        self.infer_queue = queue.Queue(maxsize=5000)
        # Bộ đệm phản hồi nhân quả nhẹ (STEER_COMMITTED & FLOW_ENDED) piggyback sang AI Server (WP06 v3)
        self._causal_lock = threading.Lock()
        self._pending_committed = deque(maxlen=512)
        self._pending_ended = deque(maxlen=512)
        self._last_causal_sync_ts = time.time()
        self.running = True
        self.worker_thread = threading.Thread(
            target=self._infer_worker_loop,
            daemon=True,
            name="ZmqAiBridgeWorker"
        )
        self.worker_thread.start()

    def _init_zmq_socket(self):
        if self.ctx is None:
            return
        try:
            if self.zmq_sock is not None:
                self.zmq_sock.close(linger=0)
        except Exception:
            pass
        try:
            sock_type = zmq.DEALER if getattr(self, "direct_dealer_router_enabled", False) else zmq.REQ
            self.zmq_sock = self.ctx.socket(sock_type)
            self.zmq_sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
            self.zmq_sock.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
            self.zmq_sock.setsockopt(zmq.LINGER, 0)
            self.zmq_sock.connect(self.ai_endpoint)
        except Exception:
            self.zmq_sock = None

    def publish_graph_state_pub(self, graph_state_gt: dict, urgent: bool = False, active_pair_bytes: dict = None):
        """TTS #7/#11: Đẩy graph_state_gt sang AI Server qua ZMQ PUB :5556 (giảm kích thước gói :5555 xuống ~350B)."""
        pub = getattr(self, "_graph_pub_sock", None)
        if pub is None or not graph_state_gt:
            return
        payload = {
            "msg_type": "GRAPH_STATE_SNAPSHOT",
            "timestamp": time.time(),
            "urgent": bool(urgent),
            "graph_state_gt": graph_state_gt,
        }
        if active_pair_bytes:
            payload["active_pair_bytes"] = active_pair_bytes
        try:
            pub.send_json(payload, flags=zmq.NOBLOCK)
            self._last_graph_pub_ts = time.time()
        except Exception:
            pass

    @staticmethod
    def resolve_shard_steer_port(dpid: int, shard_steer_ports=None, default_port: int = 6655) -> int:
        """TTS #12a: Ánh xạ DPID đích sang đúng cổng Steer IPC của Shard Controller (0=Spine, 1=Pod1, 2=Pod2)."""
        ports = list(shard_steer_ports or [6655, 6665, 6675])
        if len(ports) < 3:
            return int(default_port)
        d = int(dpid or 0)
        if 1 <= d <= 4:
            return int(ports[1])
        if 5 <= d <= 8:
            return int(ports[2])
        return int(ports[0])

    def _connect_ryu_steer_socket(self):
        if self.ctx is not None:
            try:
                if self.ryu_sock is not None:
                    self.ryu_sock.close(linger=0)
            except Exception:
                pass
            try:
                push_sock = self.ctx.socket(zmq.PUSH)
                push_sock.setsockopt(zmq.SNDHWM, 10000)
                push_sock.setsockopt(zmq.SNDTIMEO, 50)
                push_sock.setsockopt(zmq.LINGER, 0)
                push_sock.connect(f"tcp://{self.ryu_steer_host}:{self.ryu_steer_port}")
                self.ryu_sock = push_sock
            except Exception:
                self.ryu_sock = None
            return

        try:
            if self.ryu_sock is not None:
                self.ryu_sock.close()
        except Exception:
            pass
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(0.2)
            sock.connect((self.ryu_steer_host, self.ryu_steer_port))
            self.ryu_sock = sock
        except Exception:
            self.ryu_sock = None

    def _infer_switch_tier_norm(self, sw_name: str) -> float:
        """Chuẩn hóa cấp phân tầng switch đồng bộ với dcn_env.py (Access=0.2, Agg=0.6, Core=1.0)."""
        name = str(sw_name).lower()
        if name.startswith("c"):
            return 1.0
        if name.startswith("ag"):
            return 0.6
        return 0.2

    def update_graph_state(self, link_records, health_records, publish_pub: bool = True, urgent: bool = False):
        """
        Cập nhật ma trận trạng thái đồ thị mạng G_t (6D edge_attr + 5D node_features)
        bằng cơ chế hoán đổi con trỏ bất biến (RCU Atomic Swap) cho Zero-Lock Read.
        Hỗ trợ Change-Triggered PUB (:5556) và tín hiệu khẩn urgent=True (0ms PortStatus).
        """
        sw_health_map = {}
        for h in (health_records or []):
            if "Switch" in str(h.get("node_type", "")):
                sw_name = str(h.get("node_name", "")).strip()
                if sw_name:
                    sw_health_map[sw_name] = h

        # Gom danh sách các cạnh liên kết Switch <-> Switch có hướng thực tế
        inter_sw_links = []
        sw_names_from_links = set()
        for lrec in (link_records or []):
            s_node = str(lrec.get("src_node", "")).strip()
            d_node = str(lrec.get("dst_node", "")).strip()
            l_type = str(lrec.get("link_type", ""))
            # Chỉ lấy cạnh giữa các Switch (bỏ qua Access-Host / Core-Inet để đồng nhất đồ thị chuyển mạch)
            if l_type in ("Access-Host", "Core-Inet") or d_node.startswith("h") or d_node == "inet":
                continue
            if s_node and d_node:
                inter_sw_links.append((s_node, d_node, lrec))
                sw_names_from_links.add(s_node)
                sw_names_from_links.add(d_node)

        all_sw_names = sorted(sw_health_map.keys() | sw_names_from_links)
        name_to_idx = {name: i for i, name in enumerate(all_sw_names)}

        # Đặc trưng node chuẩn hóa (5 chiều, bất biến DPID): [tier_norm, cpu_0_1, ram_0_1, tcam_0_1, drop_norm]
        node_feats = []
        for sw_name in all_sw_names:
            h = sw_health_map.get(sw_name, {})
            drops = float(h.get("total_tx_dropped", 0.0)) + float(h.get("total_rx_dropped", 0.0))
            node_feats.append([
                self._infer_switch_tier_norm(sw_name),
                round(min(float(h.get("cpu_usage_pct", 0.0)) / 100.0, 1.0), 4),
                round(min(float(h.get("ram_usage_pct", 0.0)) / 100.0, 1.0), 4),
                round(min(float(h.get("tcam_usage_pct", 0.0)) / 100.0, 1.0), 4),
                round(min(drops / 1000.0, 1.0), 4),
            ])

        q_scale = max(float(getattr(self, "ecn_k_bytes", 30000.0)) * 2.5, 1.0)
        src_nodes, dst_nodes, edge_utils, edge_attrs = [], [], [], []
        for s_node, d_node, lrec in inter_sw_links:
            u_idx = name_to_idx.get(s_node)
            v_idx = name_to_idx.get(d_node)
            if u_idx is None or v_idx is None:
                continue
            util_0_1 = round(min(max(float(lrec.get("utilization_pct", 0.0)) / 100.0, 0.0), 1.0), 4)
            cap_norm = round(min(float(lrec.get("capacity_mbps", 20.0)) / 100.0, 1.0), 4)
            if "drop_norm" in lrec:
                drop_norm = round(min(max(float(lrec["drop_norm"]), 0.0), 1.0), 4)
            else:
                tot_drops = float(lrec.get("tx_dropped_delta", 0.0)) + float(lrec.get("qdisc_drops_delta", 0.0))
                drop_norm = round(min(tot_drops / 100.0, 1.0), 4)
            err_norm = round(min(float(lrec.get("tx_errors_delta", 0.0)) / 100.0, 1.0), 4)

            if "queue_norm" in lrec:
                queue_norm = round(min(max(float(lrec["queue_norm"]), 0.0), 1.0), 4)
            else:
                queue_norm = round(min(max(float(lrec.get("backlog_bytes", 0.0)) / q_scale, 0.0), 1.0), 4)

            if "ecn_norm" in lrec:
                ecn_norm = round(min(max(float(lrec["ecn_norm"]), 0.0), 1.0), 4)
            else:
                ce_pkts = float(lrec.get("ce_packets_delta", 0.0))
                tx_pkts = max(float(lrec.get("tx_packets_delta", 0.0)), 1.0)
                ecn_norm = round(min(max(ce_pkts / (tx_pkts * 0.20), 0.0), 1.0), 4)

            src_nodes.append(u_idx)
            dst_nodes.append(v_idx)
            edge_utils.append(util_0_1)
            edge_attrs.append([util_0_1, cap_norm, drop_norm, err_norm, queue_norm, ecn_norm])

        # Hoán đổi con trỏ nguyên tử RCU (Zero-Lock Read Path cho _build_infer_request)
        self._latest_graph_state = {
            "node_names": all_sw_names,
            "node_features": node_feats,
            "edge_index": [src_nodes, dst_nodes],
            "edge_attr": edge_attrs,
            "edge_attr_utilization": edge_utils,
        }
        # TTS #7/#11 + Fast Graph Telemetry: Chỉ đẩy ZMQ PUB :5556 khi có biến động thật, urgent=True hoặc nhịp heartbeat
        if publish_pub and getattr(self, "_graph_pub_sock", None) is not None:
            self.publish_graph_state_pub(self._latest_graph_state, urgent=bool(urgent))

    def notify_steer_committed(self, flow_instance_id: str, t_commit: float):
        """Ghi nhận luồng đã hoàn tất cài FlowMod (Barrier ACK T11) để piggyback cho Causal Online FT."""
        fid = str(flow_instance_id or "").strip()
        if not fid or fid == "unknown":
            return
        with self._causal_lock:
            self._pending_committed.append({"flow_instance_id": fid, "ts": float(t_commit or time.time())})

    def notify_flow_ended(self, flow_instance_id: str, t_end: float):
        """Ghi nhận luồng đã đóng (FLOW_REMOVED) để AI Server loại trừ các luồng tắt sớm < 150ms."""
        fid = str(flow_instance_id or "").strip()
        if not fid or fid == "unknown":
            return
        with self._causal_lock:
            self._pending_ended.append({"flow_instance_id": fid, "ts": float(t_end or time.time())})

    def _drain_causal_feedback(self):
        """Rút gọn các sự kiện STEER_COMMITTED & FLOW_ENDED chờ gửi sang AI Server (Zero-Extra-Port)."""
        with self._causal_lock:
            if not self._pending_committed and not self._pending_ended:
                return None
            fb = {
                "committed": list(self._pending_committed),
                "ended": list(self._pending_ended),
            }
            self._pending_committed.clear()
            self._pending_ended.clear()
            self._last_causal_sync_ts = time.time()
            return fb

    def _is_intra_rack_flow(self, s_ip: str, d_ip: str, src_dpid=None, dst_dpid=None) -> bool:
        """Kiểm tra luồng 1-hop cùng Access switch (Intra-Rack) để không gửi sang GAT+PPO."""
        sd = int(src_dpid or self.host_switch_map.get(s_ip, 0) or 0)
        dd = int(dst_dpid or self.host_switch_map.get(d_ip, 0) or 0)
        return sd > 0 and dd > 0 and sd == dd

    def enqueue_early_flow(self, evt: dict):
        """Đưa sự kiện EARLY_FLOW_STATS vào hàng đợi suy luận AI không khóa (Zero-blocking)."""
        if not self.running:
            return
        # Chặn tuyệt đối Intra-Rack 1-hop (cùng Access switch) trước khi gửi sang AI Server
        if self._is_intra_rack_flow(evt.get("src_ip", ""), evt.get("dst_ip", ""), src_dpid=evt.get("dpid")):
            return
        # LỚP 1: CỔNG LỌC SƠ CẤP (Fast Mice & Handshake-Only Bypass Gate)
        sb = int(evt.get("sbytes", 0))
        db = int(evt.get("dbytes", 0))
        sp = int(evt.get("Spkts", 0))
        dp = int(evt.get("Dpkts", 0))
        proto = int(evt.get("proto", 6))
        tot_b = sb + db
        tot_p = sp + dp

        # [CHANGED] Chốt 1: Phân biệt rõ Handshake thuần túy / PULL Request với gói dữ liệu thực tế
        # Với TCP: cho phép đi qua nếu sbytes > 230 (Client-Push) HOẶC dbytes > 140 (Client-Pull).
        if proto == 6 and sb <= 230 and db <= 140:
            return
        if proto != 6 and (tot_b <= 214 and tot_p <= 3) and max(sb, db) <= 140:
            return

        # Chốt 2: Bỏ qua nếu luồng rác siêu nhỏ theo ngưỡng cấu hình người dùng
        if self.stage1_pre_filter_enable:
            if tot_b < self.stage1_min_bytes and tot_p < self.stage1_min_pkts:
                return
        try:
            self.infer_queue.put_nowait(evt)
        except queue.Full:
            pass

    def enqueue_stage2_catchup(self, flow_rec: dict, src_dpid=1, dst_dpid=1):
        """Đưa luồng Voi phát hiện ở Lớp 2 (Hậu kiểm 500ms) thẳng vào hàng đợi GAT-PPO (skip_classifier=True)."""
        if not self.running or not self.stage2_catchup_enable:
            return
        s_ip = flow_rec.get("src_ip")
        d_ip = flow_rec.get("dst_ip")
        if self._is_intra_rack_flow(s_ip or "", d_ip or "", src_dpid=src_dpid, dst_dpid=dst_dpid):
            return
        s_pt = int(flow_rec.get("src_port", 0))
        d_pt = int(flow_rec.get("dst_port", 0))
        proto = int(flow_rec.get("protocol", 6))
        pair_key = (
            min((s_ip, s_pt), (d_ip, d_pt)),
            max((s_ip, s_pt), (d_ip, d_pt)),
            proto
        )
        if pair_key in self.steered_flows:
            return
        self.steered_flows.add(pair_key)

        # Đọc Zero-Lock theo mô hình RCU Immutable Snapshot
        graph_gt = self._latest_graph_state

        dur_val = max(float(flow_rec.get("dur", 0.5)), 1e-6)
        sb_val = int(flow_rec.get("sbytes", 0))
        db_val = int(flow_rec.get("dbytes", 0))
        sp_val = int(flow_rec.get("Spkts", 1))
        dp_val = int(flow_rec.get("Dpkts", 0))

        req = {
            "msg_type": "STAGE2_CATCHUP_INFER_REQ",
            "skip_classifier": True,
            "flow_instance_id": flow_rec.get("flow_instance_id", "unknown"),
            "five_tuple": {
                "src_dpid": int(src_dpid),
                "dst_dpid": int(dst_dpid),
                "src_ip": s_ip,
                "dst_ip": d_ip,
                "src_port": s_pt,
                "dst_port": d_pt,
                "proto": proto
            },
            "flow_features_10": {
                "proto": proto,
                "sbytes": sb_val,
                "dbytes": db_val,
                "Spkts": sp_val,
                "Dpkts": dp_val,
                "dur": round(dur_val, 6),
                "Sload": round(sb_val / dur_val, 2),
                "Dload": round(db_val / dur_val, 2),
                "Sjit": 0.0,
                "Djit": 0.0
            },
            "graph_state_gt": graph_gt,
            "timestamps_envelope": {
                "t5_stage2_detect": time.time(),
                "t5_mp_ipc_recv": time.time(),
                "t6_mp_zmq_send": 0.0
            }
        }
        try:
            self.infer_queue.put_nowait(req)
        except queue.Full:
            pass

    def _build_infer_request(self, evt: dict) -> dict:
        s_ip = evt.get("src_ip", "0.0.0.0")
        d_ip = evt.get("dst_ip", "0.0.0.0")
        s_pt = int(evt.get("src_port", 0))
        d_pt = int(evt.get("dst_port", 0))
        proto = int(evt.get("proto", 6))
        sbytes = int(evt.get("sbytes", 0))
        dbytes = int(evt.get("dbytes", 0))
        Spkts = max(int(evt.get("Spkts", 1)), 1 if sbytes > 0 else 0)
        Dpkts = int(evt.get("Dpkts", 0))
        dur = max(float(evt.get("dur", 0.008)), 1e-6)

        Sload = round(sbytes / dur, 2)
        Dload = round(dbytes / dur, 2)
        Sjit = round(dur / max(Spkts - 1, 1), 6) if Spkts > 1 else 0.0
        Djit = round(dur / max(Dpkts - 1, 1), 6) if Dpkts > 1 else 0.0

        src_dpid = int(evt.get("dpid") or self.host_switch_map.get(s_ip, 1))
        dst_dpid = int(self.host_switch_map.get(d_ip, 1))

        ts_env = dict(evt.get("timestamps_envelope") or {})
        now_ts = time.time()
        ts_env.setdefault("t0_packet_in", float(evt.get("timestamp", now_ts)) - dur)
        ts_env.setdefault("t1_flow_init_done", ts_env["t0_packet_in"] + 0.0003)
        ts_env.setdefault("t2_probe_req_sent", float(evt.get("timestamp", now_ts)) - 0.0008)
        ts_env.setdefault("t3_probe_reply_recv", float(evt.get("timestamp", now_ts)))
        ts_env.setdefault("t4_ryu_ipc_send", float(evt.get("timestamp", now_ts)))
        ts_env.setdefault("t5_mp_ipc_recv", now_ts)

        # Đọc Zero-Lock theo mô hình RCU Immutable Snapshot
        graph_gt = self._latest_graph_state

        flow_features = {
            "proto": proto,
            "sbytes": sbytes,
            "dbytes": dbytes,
            "Spkts": Spkts,
            "Dpkts": Dpkts,
            "dur": round(dur, 6),
            "Sload": Sload,
            "Dload": Dload,
            "Sjit": Sjit,
            "Djit": Djit
        }
        for col in DUAL_SCALE_TELEMETRY_COLS:
            flow_features[col] = evt.get(col, 0)

        return {
            "msg_type": "EARLY_FLOW_INFER_REQ",
            "flow_instance_id": evt.get("flow_instance_id") or f"flow_{s_ip}_{s_pt}_{d_ip}_{d_pt}_{proto}",
            "five_tuple": {
                "src_dpid": src_dpid,
                "dst_dpid": dst_dpid,
                "src_ip": s_ip,
                "dst_ip": d_ip,
                "src_port": s_pt,
                "dst_port": d_pt,
                "proto": proto
            },
            "flow_features_10": flow_features,
            "graph_state_gt": graph_gt,
            "timestamps_envelope": ts_env
        }

    def _handle_ai_reply(self, payload_dict: dict, reply):
        """Chuyển tiếp quyết định AI sang Ryu: steer Elephant Candidate hoặc cắt Tap sớm cho Mice."""
        if not isinstance(reply, dict):
            return
        if reply.get("ai_decision", {}).get("is_elephant") == 1:
            self._forward_steer_to_ryu(reply)
            return
        # Với quyết định Mice (is_elephant == 0) ở nhịp Stage 1 (~16ms), gửi tín hiệu cắt Tap ngay
        # cho cả TCP và UDP để giải phóng Table 0 không cần chờ timeout.
        if isinstance(payload_dict, dict) and payload_dict.get("msg_type") == "STAGE2_CATCHUP_INFER_REQ":
            return
        ft = reply.get("five_tuple") or (payload_dict.get("five_tuple") if isinstance(payload_dict, dict) else None)
        if isinstance(ft, dict) and int(ft.get("proto", 6)) in (6, 17):
            self._send_to_ryu_ctrl({
                "msg_type": "FLOW_CUT_THROUGH",
                "five_tuple": ft,
            })

    def request_ai_inference(self, payload_dict: dict):
        # Đính kèm piggyback phản hồi nhân quả (STEER_COMMITTED & FLOW_ENDED) không mở thêm cổng
        causal_fb = self._drain_causal_feedback()
        if causal_fb:
            payload_dict["causal_feedback"] = causal_fb

        # Chốt mốc T6: Ngay trước khi bắn gói tin qua ZeroMQ sang Máy B
        if "timestamps_envelope" in payload_dict:
            payload_dict["timestamps_envelope"]["t6_mp_zmq_send"] = time.time()

        # Ưu tiên 1: Giao thức ZeroMQ (pyzmq — hỗ trợ cả DEALER bất đồng bộ #7 lẫn REQ legacy)
        if self.ctx is not None:
            if self.zmq_sock is None:
                self._init_zmq_socket()
            if self.zmq_sock is not None:
                try:
                    use_dealer = bool(getattr(self, "direct_dealer_router_enabled", False))
                    # Carbon P0-1: CHỈ cắt bản sao graph 8KB khỏi gói :5555 SAU KHI AI Server xác nhận
                    # graph_sub_ready=True (tránh hủy 100% Elephant thành LOCAL_INTRA_RACK nếu quên --graph-sub)!
                    send_payload = payload_dict
                    if (
                        use_dealer
                        and bool(getattr(self, "_ai_graph_sub_ready", False))
                        and getattr(self, "_graph_pub_sock", None) is not None
                        and (time.time() - float(getattr(self, "_last_graph_pub_ts", 0.0))) <= 0.5
                        and payload_dict.get("msg_type") == "EARLY_FLOW_INFER_REQ"
                    ):
                        send_payload = {k: v for k, v in payload_dict.items() if k != "graph_state_gt"}

                    if use_dealer:
                        self._req_id_counter = int(getattr(self, "_req_id_counter", 0)) + 1
                        req_id = self._req_id_counter
                        send_payload = dict(send_payload)
                        send_payload["req_id"] = req_id
                        self.zmq_sock.send_multipart([b"", json.dumps(send_payload).encode("utf-8")])
                        deadline = time.time() + (self.timeout_ms / 1000.0)
                        reply = None
                        while time.time() < deadline:
                            rem_ms = max(1, int((deadline - time.time()) * 1000))
                            if not self.zmq_sock.poll(rem_ms, zmq.POLLIN):
                                break
                            frames = self.zmq_sock.recv_multipart()
                            raw = frames[-1] if frames else b""
                            cand = json.loads(raw.decode("utf-8", errors="ignore"))
                            if isinstance(cand, dict) and cand.get("req_id") in (req_id, None):
                                reply = cand
                                break
                        if reply is None:
                            return None
                    else:
                        self.zmq_sock.send_json(send_payload)
                        reply = self.zmq_sock.recv_json()

                    t9_recv = time.time()
                    if isinstance(reply, dict):
                        reply.setdefault("timestamps_envelope", {})["t9_ai_reply_recv"] = t9_recv
                        if "graph_sub_ready" in reply:
                            self._ai_graph_sub_ready = bool(reply.get("graph_sub_ready", False))
                    self._handle_ai_reply(payload_dict, reply)
                    return reply
                except Exception:
                    # Fail-Open: Quá hạn timeout_ms -> tạo lại socket ZMQ và giữ nguyên ECMP
                    self._init_zmq_socket()
                    return None

        # Ưu tiên 2: Fallback TCP Socket trực tiếp trên cùng cổng 5555 nếu môi trường chưa cài pyzmq
        try:
            if self.tcp_fallback_sock is None:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(self.timeout_ms / 1000.0)
                s.connect((self.ai_tcp_host, self.ai_tcp_port))
                self.tcp_fallback_sock = s
            raw_line = (json.dumps(payload_dict) + "\n").encode("utf-8")
            self.tcp_fallback_sock.sendall(raw_line)
            buf = ""
            while "\n" not in buf:
                chunk = self.tcp_fallback_sock.recv(16384)
                if not chunk:
                    raise ConnectionError("AI TCP Fallback closed")
                buf += chunk.decode("utf-8", errors="ignore")
            reply = json.loads(buf.split("\n", 1)[0].strip())
            t9_recv = time.time()
            if isinstance(reply, dict):
                reply.setdefault("timestamps_envelope", {})["t9_ai_reply_recv"] = t9_recv
            self._handle_ai_reply(payload_dict, reply)
            return reply
        except Exception:
            if self.tcp_fallback_sock is not None:
                try:
                    self.tcp_fallback_sock.close()
                except Exception:
                    pass
                self.tcp_fallback_sock = None
            return None

    def _send_to_ryu_ctrl(self, payload_dict: dict):
        """Gửi thông điệp điều khiển (Steer hoặc WCMP) sang controller.py :6655 an toàn đa luồng."""
        if not isinstance(payload_dict, dict):
            return
        lock = getattr(self, "_ryu_sock_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._ryu_sock_lock = lock
        with lock:
            ctx = getattr(self, "ctx", None)
            # TTS #12a: Khi Sharding bật, định tuyến lệnh Steer/Cut-Through tới đúng Shard (kể cả Client-Pull reverse -> dst_dpid!)
            if getattr(self, "sharding_enabled", False) and ctx is not None:
                ft = payload_dict.get("five_tuple") or {}
                ai_dec = payload_dict.get("ai_decision") or {}
                if str(ai_dec.get("steer_direction", "forward")).lower() == "reverse":
                    tgt_dpid = int(ft.get("dst_dpid") or payload_dict.get("dst_dpid") or ft.get("src_dpid") or 0)
                else:
                    tgt_dpid = int(ft.get("src_dpid") or payload_dict.get("src_dpid") or 0)
                target_port = self.resolve_shard_steer_port(
                    tgt_dpid, getattr(self, "shard_steer_ports", None), getattr(self, "ryu_steer_port", 6655)
                )
                s_socks = getattr(self, "_shard_ryu_socks", None)
                if s_socks is None:
                    s_socks = {}
                    self._shard_ryu_socks = s_socks
                s_sock = s_socks.get(target_port)
                if s_sock is None:
                    try:
                        s_sock = ctx.socket(zmq.PUSH)
                        s_sock.setsockopt(zmq.SNDHWM, 10000)
                        s_sock.setsockopt(zmq.SNDTIMEO, 50)
                        s_sock.setsockopt(zmq.LINGER, 0)
                        s_sock.connect(f"tcp://{getattr(self, 'ryu_steer_host', '127.0.0.1')}:{target_port}")
                        s_socks[target_port] = s_sock
                    except Exception:
                        s_sock = None
                if s_sock is not None:
                    try:
                        s_sock.send_json(payload_dict, flags=zmq.NOBLOCK)
                    except Exception:
                        s_socks.pop(target_port, None)
                return

            ryu_sock = getattr(self, "ryu_sock", None)
            if ctx is not None:
                try:
                    if ryu_sock is None:
                        self._connect_ryu_steer_socket()
                        ryu_sock = getattr(self, "ryu_sock", None)
                    if ryu_sock is not None:
                        ryu_sock.send_json(payload_dict)
                except Exception:
                    self.ryu_sock = None
                return

            if not hasattr(self, "ryu_steer_host"):
                return
            line = (json.dumps(payload_dict) + "\n").encode("utf-8")
            try:
                if ryu_sock is None:
                    self._connect_ryu_steer_socket()
                    ryu_sock = getattr(self, "ryu_sock", None)
                if ryu_sock is not None:
                    ryu_sock.sendall(line)
            except Exception:
                self.ryu_sock = None

    def _forward_steer_to_ryu(self, reply_dict: dict):
        ft = reply_dict.get("five_tuple", {})
        if ft:
            pair_key = (
                min((ft.get("src_ip"), ft.get("src_port")), (ft.get("dst_ip"), ft.get("dst_port"))),
                max((ft.get("src_ip"), ft.get("src_port")), (ft.get("dst_ip"), ft.get("dst_port"))),
                int(ft.get("proto", 6))
            )
            self.steered_flows.add(pair_key)
        self._send_to_ryu_ctrl(reply_dict)

    def send_wcmp_weights(self, port_scores: dict):
        """Đẩy vector điểm sức khỏe cổng uplink (WCMP động cho Mice Table 1) sang controller.py :6655."""
        if not port_scores or not getattr(self, "running", False):
            return
        self._send_to_ryu_ctrl({
            "msg_type": "WCMP_WEIGHTS_UPDATE",
            "timestamp": time.time(),
            "port_scores": port_scores,
        })

    def _infer_worker_loop(self):
        while self.running:
            try:
                evt = self.infer_queue.get(timeout=0.4)
            except queue.Empty:
                # Khi không có luồng mới, tự xả phản hồi nhân quả đang chờ để Online FT chấm điểm kịp thời
                if (time.time() - self._last_causal_sync_ts) >= 0.4:
                    fb = self._drain_causal_feedback()
                    if fb:
                        try:
                            self.request_ai_inference({
                                "msg_type": "CAUSAL_FEEDBACK_SYNC",
                                "causal_feedback": fb,
                                "graph_state_gt": self._latest_graph_state,
                            })
                        except Exception:
                            pass
                continue
            try:
                if isinstance(evt, dict) and evt.get("msg_type") == "STAGE2_CATCHUP_INFER_REQ":
                    req_payload = evt
                else:
                    req_payload = self._build_infer_request(evt)
                    ft = req_payload.get("five_tuple") or {}
                    if self._is_intra_rack_flow(
                        ft.get("src_ip", ""),
                        ft.get("dst_ip", ""),
                        src_dpid=ft.get("src_dpid"),
                        dst_dpid=ft.get("dst_dpid"),
                    ):
                        continue
                self.request_ai_inference(req_payload)
            except Exception:
                pass

    def stop(self):
        self.running = False
        for sock_attr in ("zmq_sock", "ryu_sock", "_graph_pub_sock", "_proactive_sub_sock"):
            s = getattr(self, sock_attr, None)
            if s is not None:
                try:
                    s.close(linger=0) if hasattr(s, "setsockopt") else s.close()
                except Exception:
                    try:
                        s.close()
                    except Exception:
                        pass
        for s in list((getattr(self, "_shard_ryu_socks", None) or {}).values()):
            try:
                s.close(linger=0)
            except Exception:
                pass


class TelemetryIPCClientThread(threading.Thread):
    """
    Luồng nền kết nối tới Ryu ZeroMQ PUSH Server (tcp://127.0.0.1:6654) bằng giao thức ZeroMQ PULL
    để nhận stream sự kiện FlowRemoved & EarlyProbe với độ trễ micro-giây (< 0.15ms).
    Hỗ trợ tự động tái kết nối ở tầng C++ (libzmq), định kỳ chạy TTL Sweeper và tự động fallback
    về TCP Socket nếu môi trường chưa cài đặt pyzmq.
    """
    def __init__(
        self,
        stitcher,
        host="127.0.0.1",
        port=6654,
        ai_bridge=None,
        tts_csv=None,
        on_port_stats_cb=None,
        on_port_status_cb=None,
        on_link_topo_cb=None,
    ):
        """
        Tác dụng  : Khởi tạo luồng client nhận stream ZeroMQ PULL từ Ryu Controller.
        """
        super(TelemetryIPCClientThread, self).__init__(daemon=True, name="TelemetryIPCReceiver")
        self.stitcher = stitcher
        self.host = host
        self.port = port
        self.ai_bridge = ai_bridge
        self.tts_csv = tts_csv
        self.on_port_stats_cb = on_port_stats_cb
        self.on_port_status_cb = on_port_status_cb
        self.on_link_topo_cb = on_link_topo_cb
        self._tts_lock = threading.Lock()
        self._tts_row_buf = []
        self._tts_last_flush_ts = time.time()
        self._tts_flush_batch = 16
        self._tts_flush_interval_sec = 0.5
        self.running = True

    def flush_tts_buffer(self, force: bool = True):
        """TTS #2: Xả bộ đệm dòng TTS bằng csv.writer thay cho pd.DataFrame().to_csv() trên đường nóng."""
        if not self.tts_csv:
            return
        with self._tts_lock:
            now_ts = time.time()
            if not self._tts_row_buf:
                return
            if (not force) and len(self._tts_row_buf) < self._tts_flush_batch and (now_ts - self._tts_last_flush_ts) < self._tts_flush_interval_sec:
                return
            rows_to_write = self._tts_row_buf
            self._tts_row_buf = []
            self._tts_last_flush_ts = now_ts
        try:
            with open(self.tts_csv, "a", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerows(rows_to_write)
        except Exception:
            pass

    def _process_incoming_event(self, evt: dict):
        if not isinstance(evt, dict):
            return
        ev_type = evt.get("type")
        if ev_type == "PORT_STATS_SNAPSHOT":
            if self.on_port_stats_cb is not None:
                self.on_port_stats_cb(evt)
            return
        if ev_type == "PORT_STATUS_EVENT":
            if self.on_port_status_cb is not None:
                self.on_port_status_cb(evt)
            return
        if ev_type == "LINK_TOPOLOGY_EVENT":
            if self.on_link_topo_cb is not None:
                self.on_link_topo_cb(evt)
            return
        if ev_type == "TIME_TO_STEER_COMPLETED":
            if self.ai_bridge is not None:
                self.ai_bridge.notify_steer_committed(
                    evt.get("flow_instance_id", ""),
                    float(evt.get("t11") or evt.get("timestamp") or time.time()),
                )
            if self.tts_csv:
                row_vals = [evt.get(col, "") for col in TTS_CSV_HEADERS]
                with self._tts_lock:
                    self._tts_row_buf.append(row_vals)
                self.flush_tts_buffer(force=False)
            return
        if ev_type == "FLOW_STEER_ACTIVE":
            self.stitcher.add_event(evt)
            return
        if ev_type == "EARLY_FLOW_STATS":
            t5_recv = time.time()
            evt.setdefault("timestamps_envelope", {})["t5_mp_ipc_recv"] = t5_recv
            if self.ai_bridge is not None:
                self.ai_bridge.enqueue_early_flow(evt)
        self.stitcher.add_event(evt)
        # Thông báo FLOW_ENDED cho AI Server khi luồng thực sự kết thúc (bỏ qua 0x950 egress và 0x150 đang chờ 0x1000)
        is_egress_rule = (int(evt.get("cookie", 0) or 0) == 0x950) or bool(evt.get("is_egress_rule", False))
        expect_followup = bool(evt.get("expect_steered_followup", False))
        if ev_type != "EARLY_FLOW_STATS" and not is_egress_rule and not expect_followup and self.ai_bridge is not None:
            s_ip, d_ip = evt.get("src_ip"), evt.get("dst_ip")
            if s_ip and d_ip:
                fid = evt.get("flow_instance_id")
                if not fid:
                    c_key = self.stitcher.make_canonical_key(
                        s_ip, int(evt.get("src_port", 0) or 0),
                        d_ip, int(evt.get("dst_port", 0) or 0),
                        int(evt.get("proto", 0) or 0),
                    )
                    init_inf = self.stitcher.get_initiator(c_key)
                    if init_inf:
                        fid = init_inf.get("flow_instance_id")
                if fid:
                    end_ts = float(
                        evt.get("t_end_epoch")
                        or evt.get("timestamp")
                        or (float(evt.get("timestamp_epoch_ms", 0) or 0) / 1000.0)
                        or time.time()
                    )
                    self.ai_bridge.notify_flow_ended(fid, end_ts)

    def run(self):
        """
        Tác dụng  : Vòng lặp nhận sự kiện viễn trắc qua ZeroMQ PULL (tcp://127.0.0.1:6654).
        Mô tả     : Kết nối ZeroMQ PULL tới Ryu Controller (hoặc fallback TCP nếu thiếu pyzmq),
                    nạp bản ghi vào stitcher.add_event() phục vụ thu thập Dataset và định kỳ sweep_ttl().
        Gọi bởi   : Khởi chạy ngầm khi gọi self.start().
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        last_sweep = time.time()

        # Ưu tiên 1: Sử dụng ZeroMQ PULL (pyzmq) tốc độ cao cho Management Plane
        if zmq is not None:
            ctx = zmq.Context()
            pull_sock = ctx.socket(zmq.PULL)
            pull_sock.setsockopt(zmq.RCVHWM, 50000)
            pull_sock.setsockopt(zmq.RCVTIMEO, 1000)
            pull_sock.setsockopt(zmq.LINGER, 0)
            endpoint = f"tcp://{self.host}:{self.port}"
            try:
                pull_sock.connect(endpoint)
            except Exception:
                pass

            while self.running:
                now = time.time()
                if now - last_sweep >= 1.0:
                    self.stitcher.sweep_ttl()
                    last_sweep = now

                try:
                    evt = pull_sock.recv_json()
                    self._process_incoming_event(evt)
                except zmq.Again:
                    continue
                except Exception:
                    time.sleep(0.05)

            try:
                pull_sock.close(linger=0)
            except Exception:
                pass
            return

        # Ưu tiên 2: Fallback tự động về Raw TCP Socket nếu môi trường chưa cài đặt pyzmq
        buf = ""
        while self.running:
            sock = None
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(2.0)
                sock.connect((self.host, self.port))
                sock.settimeout(1.0)
                buf = ""
                while self.running:
                    now = time.time()
                    if now - last_sweep >= 1.0:
                        self.stitcher.sweep_ttl()
                        last_sweep = now

                    try:
                        data = sock.recv(16384)
                        if not data:
                            break
                        buf += data.decode("utf-8", errors="ignore")
                        while "\n" in buf:
                            line, buf = buf.split("\n", 1)
                            line = line.strip()
                            if line:
                                try:
                                    evt = json.loads(line)
                                    self._process_incoming_event(evt)
                                except Exception:
                                    # [CHANGED] Bỏ qua gói tin JSON lỗi cú pháp hoặc bị cắt ngắn giữa chừng
                                    pass
                    except socket.timeout:
                        # [CHANGED] Tiếp tục vòng lặp khi timeout 1s để kiểm tra cờ running và sweep TTL
                        continue
            except Exception:
                # [CHANGED] Bỏ qua lỗi kết nối khi Ryu IPC Server chưa sẵn sàng hoặc bị gián đoạn
                pass
            finally:
                if sock:
                    try:
                        sock.close()
                    except Exception:
                        # [CHANGED] Bỏ qua lỗi khi đóng socket đã bị ngắt kết nối trước đó
                        pass
                now = time.time()
                if now - last_sweep >= 1.0:
                    self.stitcher.sweep_ttl()
                    last_sweep = now
                time.sleep(1.0)

    def stop(self):
        """
        Tác dụng  : Dừng an toàn luồng nhận tin IPC client và xả nốt bộ đệm CSV TTS.
        """
        self.running = False
        self.flush_tts_buffer(force=True)


class ComprehensiveManagementPlane:
    """
    Tầng Quản trị & Telemetry Toàn Diện (Comprehensive Management Plane):
    - Thu thập toàn diện số liệu luồng (10 Features + Hop-by-Hop paths + Locality).
    - Giám sát sức khỏe hạ tầng phần cứng (Host Docker Containers & Switch OVS).
    - Giám sát băng thông và tỷ lệ chiếm dụng liên kết (Link Telemetry).
    - Đo đạc và đánh giá các chỉ số KPI hiệu năng mạng (Total Throughput, Jain's Fairness, Loss).
    - Quản lý đồng bộ và lưu trữ dữ liệu viễn trắc ra 7 tập tin CSV/JSON chuẩn.
    """
    def __init__(self, rest_url=RYU_REST_URL):
        """
        Tác dụng  : Khởi tạo đối tượng Tầng Quản trị & Telemetry Toàn Diện.
        Mô tả     : Thiết lập các đường dẫn file CSV/JSON, khởi tạo HTTP Session
                    kèm connection pooling, nạp topo từ JSON, khởi động các worker
                    threads (Docker, Queue, IPC) và bộ quản lý eBPF telemetry.
        Gọi bởi   : main().
        Đầu vào   : rest_url (str) — URL REST API của Ryu Controller.
        Đầu ra    : None.
        """
        self.rest_url = rest_url
        self.flow_csv = OUTPUT_FLOW_CSV
        self.completed_flow_csv = OUTPUT_COMPLETED_FLOW_CSV
        self.early_labeled_csv = OUTPUT_EARLY_LABELED_CSV
        self.run_manifest = OUTPUT_RUN_MANIFEST
        self.device_csv = OUTPUT_DEVICE_CSV
        self.health_csv = OUTPUT_HEALTH_CSV
        self.link_csv = OUTPUT_LINK_CSV
        self.kpi_csv = OUTPUT_KPI_CSV
        self.queue_csv = OUTPUT_QUEUE_CSV
        self.tts_csv = OUTPUT_TTS_CSV

        self.topo_graph = nx.DiGraph()

        # Khởi tạo Persistent HTTP Session với Connection Pooling (Keep-Alive)
        self.session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20, max_retries=1)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        # Bộ nhớ đệm tạm thời theo chu kỳ cho Group Table
        self._cycle_group_desc = {}
        self._cycle_group_stats = {}

        # Nạp cấu hình từ topology_config.json
        self._load_topology_config()

        # Bộ nhớ đệm phục vụ tính đạo hàm delta (thông lượng Mbps và drop rate)
        self.last_port_stats = {}  # (dpid, port) -> (time, tx_bytes, rx_bytes, tx_pkts, rx_pkts, tx_dropped, errors)
        self.last_host_stats = {}  # host_name -> (time, rx_bytes, tx_bytes)
        self.last_time = time.time()

        self.flow_cache = {}
        self.flow_tracker = {}  # pair_id -> {'first_seen', 'last_active', 'bytes', 'pkts', 'committed'}
        self.group_bucket_cache = {}
        # [CHANGED] Lưu cache đối tượng psutil.Process của ovs-vswitchd theo PID để tính đúng delta cpu_percent
        self._ovs_proc_cache = {}
        self.switch_cpu_quota_cores = getattr(self, "switch_cpu_quota_cores", 1.0)

        # Khởi tạo CPU tracking
        psutil.cpu_percent(interval=None)

        # Khởi tạo các file CSV nếu chưa tồn tại
        self._init_csv_files()
        self.generate_run_manifest()

        # Khởi tạo và kích hoạt Background Collector cho Docker stats (Zero-timeout, Non-blocking)
        self.docker_collector = DockerStatsCollectorThread(poll_interval=2.0, timeout=8.0)
        self.docker_collector.start()

        # Khởi tạo hạ tầng eBPF / XDP High-Resolution Telemetry Engine (Tự động thích ứng Fallback 3 Tầng)
        self.ebpf_manager = get_ebpf_manager() if get_ebpf_manager else None
        if self.ebpf_manager and self.ebpf_manager.is_active:
            try:
                self.ebpf_manager.attach_mininet_interfaces()
            except Exception:
                # [CHANGED] Bỏ qua lỗi đính kèm eBPF nếu các giao tiếp mạng Mininet chưa sẵn sàng
                pass

        # ======================================================================
        # HẠ TẦNG STREAMING TELEMETRY (RECEIVER, BI-FLOW STITCHER & ZMQ AI BRIDGE)
        # ======================================================================
        self.biflow_stitcher = BiFlowStitcher(
            ttl_sec=3.0,
            s_threshold_bytes=self.s_threshold_bytes or 65536,
            min_elephant_dur_sec=getattr(self, "min_elephant_dur_sec", 0.020)
        )
        if getattr(self, "ai_bridge_enabled", False):
            self.ai_bridge = ZmqAiBridgeClient(
                ai_endpoint=self.ai_server_endpoint,
                ryu_steer_host=self.ryu_steer_ipc_host,
                ryu_steer_port=self.ryu_steer_ipc_port,
                timeout_ms=self.zmq_timeout_ms,
                host_switch_map=self.host_switch_map,
                stage1_pre_filter_enable=self.stage1_pre_filter_enable,
                stage1_min_bytes=self.stage1_min_bytes,
                stage1_min_pkts=self.stage1_min_pkts,
                stage2_catchup_enable=self.stage2_catchup_enable,
                stage2_threshold_bytes=self.stage2_threshold_bytes,
                stage2_min_delta_bytes=self.stage2_min_delta_bytes,
                direct_dealer_router_enabled=getattr(self, "direct_dealer_router_enabled", False),
                graph_pub_port=getattr(self, "graph_pub_port", 5556),
                proactive_pub_port=getattr(self, "proactive_pub_port", 5557),
                proactive_weight_table_enabled=getattr(self, "proactive_weight_table_enabled", False),
                sharding_enabled=getattr(self, "sharding_enabled", False),
                shard_steer_ports=getattr(self, "shard_steer_ports", [6655, 6665, 6675]),
            )
        else:
            self.ai_bridge = None
        # Khởi tạo luồng giám sát độ sâu hàng đợi OVS & nhãn ECN (AF_NETLINK Zero-Fork / tc fallback)
        self.queue_collector = OVSQueueTelemetryCollectorThread(
            output_csv=self.queue_csv,
            poll_interval=getattr(self, "fast_graph_poll_sec", 0.05),
            use_netlink_qdisc=getattr(self, "fast_graph_use_netlink", True),
            csv_flush_interval=getattr(self, "fast_graph_csv_flush_sec", 0.50),
        )
        self.queue_collector.start()

        # Bộ đọc /proc/net/dev Zero-Fork cho FastGraphSynthesizerThread (fallback sạch sang ZMQ :6654)
        self._proc_net_dev_collector = (
            KernelTelemetryCollector(
                use_netlink_qdisc=False,
                use_proc_net_dev=getattr(self, "fast_graph_use_proc_net_dev", True),
            )
            if KernelTelemetryCollector is not None
            else None
        )
        port_backend = (
            self._proc_net_dev_collector.port_backend_name
            if self._proc_net_dev_collector is not None
            else "Tier B: ZMQ :6654 OFPPortStats"
        )
        print(
            f"[FastGraph] Port Backend: {port_backend} | "
            f"Poll: {int(round(getattr(self, 'fast_graph_poll_sec', 0.05) * 1000))}ms | "
            f"PUB Heartbeat: {int(round(getattr(self, 'pub_heartbeat_sec', 0.10) * 1000))}ms"
        )

        # Bộ đệm độc lập cho Kiến trúc Hybrid 3 tầng + FastGraphSynthesizerThread (RCU Zero-Lock)
        self._ipc_port_stats = {}          # dpid -> list[dict] (nhận trực tiếp qua ZeroMQ :6654)
        self._ipc_port_stats_ts = 0.0
        self._ipc_port_name_map = {}       # dpid -> {port_no: dev_name}
        self._ipc_down_ports = set()       # set((dpid, port_no)) cập nhật ở 0ms từ EventOFPPortStatus
        self._fast_ema_util = {}           # (u_dpid, v_dpid) -> smoothed util_0_1 (Time-Aware EMA)
        self._fast_edge_win = {}           # (u_dpid, v_dpid) -> deque((ts, d_pkts, ce_delta, drop_total))
        self._fast_prev_queue_norm = {}    # (u_dpid, v_dpid) -> peak-hold queue_norm
        self._last_pub_edge_state = {}     # (u_dpid, v_dpid) -> (util_smooth, queue_norm, is_down)
        self._last_graph_pub_sent_ts = 0.0
        self._graph_urgent_pending = False
        self._fast_last_port_counters = {} # (dpid, port_no) -> (ts, tx_b, tx_p, tx_d, err)
        self._fast_last_qdisc_state = {}   # dev_name -> (ecn_marked, drops) cho Fast Telemetry
        self._slow_last_qdisc_state = {}   # dev_name -> (ecn_marked, drops) cho CSV 500ms
        self._cached_health_records = []
        self._last_fast_graph_ts = 0.0
        self._graph_wakeup_evt = threading.Event()
        self._fast_graph_running = True

        if self.ebpf_manager and self.ebpf_manager.is_active:
            try:
                self.ebpf_manager.set_burst_wakeup_event(self._graph_wakeup_evt)
            except Exception:
                pass

        self.ipc_client = TelemetryIPCClientThread(
            self.biflow_stitcher,
            host="127.0.0.1",
            port=6654,
            ai_bridge=self.ai_bridge,
            tts_csv=self.tts_csv,
            on_port_stats_cb=self._on_ipc_port_stats,
            on_port_status_cb=self._on_ipc_port_status,
            on_link_topo_cb=self._on_ipc_link_topo,
        )
        self.ipc_client.start()

        self.fast_graph_thread = threading.Thread(
            target=self._fast_graph_synthesizer_loop,
            daemon=True,
            name="FastGraphSynthesizer",
        )
        self.fast_graph_thread.start()

    def _load_topology_config(self):
        """
        Tác dụng  : Nạp thông số hạ tầng topo và băng thông từ topology_config.json.
        Mô tả     : Đọc cấu hình số lượng switch các tầng, hosts/rack, inet_node,
                    băng thông thiết kế, phân cụm cluster, và sinh danh bạ ánh xạ
                    IP sang Switch DPID và Port tương ứng.
        Gọi bởi   : ComprehensiveManagementPlane.__init__().
        Đầu vào   : Không có.
        Đầu ra    : None (Cập nhật các thuộc tính cấu hình nội bộ).
        """
        config_path = os.path.join(os.path.dirname(__file__), "topology_config.json")
        self.num_access = 8
        self.num_agg = 4
        self.num_core = 2
        self.hosts_per_rack = 4
        self.inet_ip = "10.0.0.100"

        # Băng thông các tầng (Mbps)
        self.bw_core_inet = 100.0
        self.bw_core_agg = 100.0
        self.bw_agg_access = 50.0
        self.bw_access_host = 20.0

        # Cấu hình mặc định cho cầu nối ZeroMQ AI Plane (TẮT mặc định trong giai đoạn thu thập Dataset)
        self.ai_bridge_enabled = False
        self.ai_server_endpoint = "tcp://127.0.0.1:5555"
        self.ryu_steer_ipc_host = "127.0.0.1"
        self.ryu_steer_ipc_port = 6655
        self.zmq_timeout_ms = 50
        self.stage1_pre_filter_enable = True
        self.stage1_min_bytes = 1500
        self.stage1_min_pkts = 3
        self.stage2_catchup_enable = True
        self.stage2_threshold_bytes = 65536
        self.stage2_min_delta_bytes = 65536

        # Cấu hình mặc định cho Fast Graph Telemetry (Tầng 1 Zero-Fork + chuẩn hóa bất biến theo dt)
        self.fast_graph_enabled = True
        self.fast_graph_use_netlink = True
        self.fast_graph_use_proc_net_dev = True
        self.fast_graph_poll_sec = 0.05
        self.fast_graph_csv_flush_sec = 0.50
        self.ema_tau_attack_sec = 0.08
        self.ema_tau_decay_sec = 0.14
        self.ecn_drop_window_sec = 0.10
        self.ecn_min_pkts_denom = 8
        self.queue_peak_hold_decay = 0.50
        self.pub_change_util_thresh = 0.04
        self.pub_change_queue_thresh = 0.04
        self.pub_heartbeat_sec = 0.10

        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg_data = json.load(f)
                    sw_cfg = cfg_data.get("switches", {})
                    self.num_access = int(sw_cfg.get("access", {}).get("count", 8))
                    self.num_agg = int(sw_cfg.get("aggregation", {}).get("count", 4))
                    self.num_core = int(sw_cfg.get("core", {}).get("count", 2))
                    self.tcam_capacity_rules = int(sw_cfg.get("tcam_capacity_rules", 1000))

                    hosts_cfg = cfg_data.get("hosts", {})
                    self.hosts_per_rack = int(hosts_cfg.get("hosts_per_rack", 4))
                    raw_inet = hosts_cfg.get("inet_node", {}).get("ip", "10.0.0.100/24")
                    self.inet_ip = raw_inet.split("/")[0]

                    bw_cfg = cfg_data.get("links", {}).get("bandwidth_mbps", {})
                    self.bw_core_inet = float(bw_cfg.get("core_inet", 200.0))
                    self.bw_core_agg = float(bw_cfg.get("core_agg", 200.0))
                    self.bw_agg_access = float(bw_cfg.get("agg_access", 100.0))
                    self.bw_access_host = float(bw_cfg.get("access_host", 100.0))

                    self.clusters_cfg = cfg_data.get("clusters", {})
                    self.is_clustered = self.clusters_cfg.get("enabled", False)

                    ai_cfg = cfg_data.get("ai_plane_bridge", {})
                    self.ai_bridge_enabled = bool(ai_cfg.get("enable", False))
                    self.ai_server_endpoint = str(ai_cfg.get("ai_server_endpoint", "tcp://127.0.0.1:5555"))
                    self.ryu_steer_ipc_host = str(ai_cfg.get("ryu_steer_ipc_host", "127.0.0.1"))
                    self.ryu_steer_ipc_port = int(ai_cfg.get("ryu_steer_ipc_port", 6655))
                    self.zmq_timeout_ms = int(ai_cfg.get("zmq_timeout_ms", 50))
                    self.stage1_pre_filter_enable = bool(ai_cfg.get("stage1_pre_filter_enable", True))
                    self.stage1_min_bytes = int(ai_cfg.get("stage1_min_bytes", 1500))
                    self.stage1_min_pkts = int(ai_cfg.get("stage1_min_pkts", 3))
                    self.stage2_catchup_enable = bool(ai_cfg.get("stage2_catchup_enable", True))
                    self.stage2_threshold_bytes = int(ai_cfg.get("stage2_threshold_bytes", 65536))
                    self.stage2_min_delta_bytes = int(ai_cfg.get("stage2_min_delta_bytes", 65536))

                    tts_cfg = cfg_data.get("tts_optimization", {}) if isinstance(cfg_data, dict) else {}
                    self.tts_profile = str(tts_cfg.get("profile", "legacy_ovs")).strip().lower()
                    is_leg = (self.tts_profile == "legacy_ovs")
                    self.disable_hotpath_rest_poll = (not is_leg) and bool(tts_cfg.get("disable_hotpath_rest_poll", True))
                    self.rest_flow_stats_interval_sec = float(tts_cfg.get("rest_flow_stats_interval_sec", 3.0))
                    self.direct_dealer_router_enabled = (not is_leg) and bool(tts_cfg.get("direct_dealer_router_enabled", True))
                    self.graph_pub_port = int(tts_cfg.get("graph_pub_port", 5556))
                    self.proactive_pub_port = int(tts_cfg.get("proactive_pub_port", 5557))
                    pw_cfg = tts_cfg.get("proactive_weight_table", {}) if isinstance(tts_cfg, dict) else {}
                    self.proactive_weight_table_enabled = (self.tts_profile == "ebpf_proactive") and bool(pw_cfg.get("enabled", False))
                    sh_cfg = tts_cfg.get("sharding", {}) if isinstance(tts_cfg, dict) else {}
                    self.sharding_enabled = bool(sh_cfg.get("enabled", False))
                    self.shard_steer_ports = list(sh_cfg.get("steer_ipc_ports", [6655, 6665, 6675]))
                    self.shard_sync_bus_port = int(sh_cfg.get("sync_bus_port", 6657))

                    fgt_cfg = cfg_data.get("fast_graph_telemetry", {}) if isinstance(cfg_data, dict) else {}
                    self.fast_graph_enabled = bool(fgt_cfg.get("enabled", True))
                    self.fast_graph_use_netlink = self.fast_graph_enabled and bool(fgt_cfg.get("use_netlink_qdisc", True))
                    self.fast_graph_use_proc_net_dev = self.fast_graph_enabled and bool(fgt_cfg.get("use_proc_net_dev", True))
                    self.fast_graph_poll_sec = (
                        max(float(fgt_cfg.get("poll_interval_ms", 50)) / 1000.0, 0.010)
                        if self.fast_graph_enabled
                        else 0.10
                    )
                    self.fast_graph_csv_flush_sec = max(float(fgt_cfg.get("csv_flush_interval_ms", 500)) / 1000.0, 0.10)
                    self.ema_tau_attack_sec = max(float(fgt_cfg.get("ema_tau_attack_sec", 0.08)), 0.005)
                    self.ema_tau_decay_sec = max(float(fgt_cfg.get("ema_tau_decay_sec", 0.14)), 0.005)
                    self.ecn_drop_window_sec = max(float(fgt_cfg.get("ecn_drop_window_ms", 100)) / 1000.0, 0.020)
                    self.ecn_min_pkts_denom = max(int(fgt_cfg.get("ecn_min_pkts_denom", 8)), 1)
                    self.queue_peak_hold_decay = min(max(float(fgt_cfg.get("queue_peak_hold_decay", 0.50)), 0.0), 1.0)
                    self.pub_change_util_thresh = max(float(fgt_cfg.get("pub_change_util_thresh", 0.04)), 0.0)
                    self.pub_change_queue_thresh = max(float(fgt_cfg.get("pub_change_queue_thresh", 0.04)), 0.0)
                    self.pub_heartbeat_sec = max(float(fgt_cfg.get("pub_heartbeat_ms", 100)) / 1000.0, 0.020)
            except Exception as e:
                # [CHANGED] Thông báo lỗi và sử dụng tham số mặc định khi file cấu hình topo bị lỗi
                print(f"[!] Cảnh báo nạp cấu hình: {e}. Sử dụng cấu hình mặc định.")
                self.clusters_cfg = {}
                self.is_clustered = False
        else:
            self.clusters_cfg = {}
            self.is_clustered = False

        # Đọc cấu hình ngưỡng từ traffic_config.json
        traffic_cfg_path = os.path.join(os.path.dirname(__file__), "traffic_config.json")
        self.s_threshold_bytes = None
        self.min_elephant_dur_sec = 0.020
        if os.path.exists(traffic_cfg_path):
            try:
                with open(traffic_cfg_path, "r", encoding="utf-8") as tf:
                    tcfg = json.load(tf)
                    flow_th = tcfg.get("flow_threshold", {})
                    self.s_threshold_bytes = flow_th.get("S_threshold_bytes")
                    self.min_elephant_dur_sec = float(flow_th.get("min_elephant_duration_sec", 0.020))
            except Exception:
                # [CHANGED] Bỏ qua lỗi khi traffic_config.json vắng mặt hoặc sai cấu trúc cú pháp
                pass

        # Xây dựng danh bạ ánh xạ IP -> Switch DPID và Port cắm (Cluster-Aware)
        self.host_switch_map = {}
        self.host_port_map = {}
        for r in range(1, self.num_access + 1):
            uplinks_count = self.num_agg
            if self.is_clustered:
                for cl_key in ["cluster_1", "cluster_2"]:
                    cl_info = self.clusters_cfg.get(cl_key, {})
                    racks = cl_info.get("racks", [])
                    access_names = cl_info.get("access_switches", [])
                    if r in racks or f"a{r}" in access_names:
                        uplinks_count = len(cl_info.get("aggregation_switches", []))
                        break

            for h in range(1, self.hosts_per_rack + 1):
                idx = (r - 1) * self.hosts_per_rack + h
                ip = f"10.0.0.{idx}"
                self.host_switch_map[ip] = r
                self.host_port_map[ip] = uplinks_count + h

        # Node inet ngoài DCN hỗ trợ dual-homing vào toàn bộ Core Switch (c1 DPID 33, c2 DPID 34 — Port 1)
        core_dpids = [32 + i for i in range(1, max(int(self.num_core or 2), 1) + 1)]
        self.host_switch_map[self.inet_ip] = core_dpids[0]
        self.host_port_map[self.inet_ip] = 1
        self.host_switch_dpids_map = {ip: [sw] for ip, sw in self.host_switch_map.items()}
        self.host_switch_dpids_map[self.inet_ip] = list(core_dpids)

    def _init_csv_files(self):
        """
        Tác dụng  : Khởi tạo toàn bộ các tệp tin CSV với header chuẩn nếu chưa có.
        Mô tả     : Kiểm tra 7 tệp tin CSV đầu ra của hệ thống và tạo tệp mới
                    kèm danh sách cột tiêu đề chuẩn nếu tệp chưa tồn tại.
        Gọi bởi   : ComprehensiveManagementPlane.__init__().
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        files_headers = [
            (self.flow_csv, FLOW_CSV_HEADERS, "Dataset luồng thô & viễn trắc (Raw Telemetry Trace)"),
            (self.completed_flow_csv, FLOW_CSV_HEADERS, "Dataset luồng hoàn tất (Completed Flows SSoT)"),
            (self.early_labeled_csv, EARLY_LABELED_CSV_HEADERS, "Dataset huấn luyện AI Classifier (Đặc trưng 8ms + Gán nhãn Ground-Truth)"),
            (self.device_csv, DEVICE_CSV_HEADERS, "Giám sát tài nguyên thiết bị (CPU/RAM/Net IO)"),
            (self.health_csv, HEALTH_CSV_HEADERS, "Sức khỏe hệ thống và switch OVS"),
            (self.link_csv, LINK_CSV_HEADERS, "Giám sát & Đánh giá băng thông liên kết (Link Telemetry)"),
            (self.kpi_csv, KPI_CSV_HEADERS, "Chỉ số KPI đánh giá toàn mạng (Benchmark KPIs)"),
            (self.queue_csv, QUEUE_CSV_HEADERS, "Giám sát độ sâu hàng đợi OVS & nhãn ECN (Queue Occupancy & ECN Backlog)"),
            (self.tts_csv, TTS_CSV_HEADERS, "Đo lường phân rã 11 giai đoạn Time-to-Steer (WP12)")
        ]
        for path, headers, desc in files_headers:
            if not os.path.exists(path):
                pd.DataFrame(columns=headers).to_csv(path, index=False)
                print(f"[+] Khởi tạo file {desc}: {path}")

    def generate_run_manifest(self):
        """
        Tác dụng  : Tự động sinh tập tin run_manifest.json lưu trữ thông tin nguồn gốc.
        Mô tả     : Thu thập Git commit hash, trạng thái dirty, thông số quy mô
                    topo mạng và chính sách gán nhãn để lưu lại tính tái lập.
        Gọi bởi   : ComprehensiveManagementPlane.__init__().
        Đầu vào   : Không có.
        Đầu ra    : None (Ghi tập tin run_manifest.json).
        """
        git_commit = "unknown"
        git_dirty = False
        try:
            git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
            dirty_out = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().strip()
            git_dirty = len(dirty_out) > 0
        except Exception:
            # [CHANGED] Bỏ qua lỗi khi chạy ngoài kho mã nguồn Git hoặc môi trường thiếu git CLI
            pass

        cls_desc = "best_classifier.pkl"
        try:
            import pickle
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            cls_pkl = os.path.join(repo_root, "ml_engine", "classifier", "models", "best_classifier.pkl")
            if os.path.exists(cls_pkl):
                with open(cls_pkl, "rb") as cf:
                    clf_obj = pickle.load(cf)
                n_cols = len(getattr(clf_obj, "feature_names_in_", getattr(clf_obj, "feature_name_", [])) or [])
                tau_val = getattr(clf_obj, "optimal_threshold_", None)
                fset = getattr(clf_obj, "feature_set_name_", "xai")
                cls_desc = f"{type(clf_obj).__name__} {fset} ({n_cols}f, tau*={tau_val})"
        except Exception:
            pass

        manifest_data = {
            "run_id": f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "schema_version": "v2.0_retrospective_direction_locked",
            "created_at": datetime.now().isoformat(),
            "git": {
                "commit": git_commit,
                "dirty": git_dirty
            },
            "topology": {
                "access_switches": self.num_access,
                "aggregation_switches": self.num_agg,
                "core_switches": self.num_core,
                "hosts_per_rack": self.hosts_per_rack,
                "bandwidth_core_inet_mbps": self.bw_core_inet,
                "bandwidth_core_agg_mbps": self.bw_core_agg,
                "bandwidth_agg_access_mbps": self.bw_agg_access,
                "bandwidth_access_host_mbps": self.bw_access_host
            },
            "labeling_policy": {
                "raw_telemetry_label": "Strictly label = -1 (Unlabeled raw telemetry preserved; ground-truth labeling is executed during Data Normalization WP09 via standardize_dataset_v2.py / preprocess.py)",
                "ssot_threshold_bytes": self.s_threshold_bytes or 65536,
                "min_elephant_duration_sec": getattr(self, "min_elephant_dur_sec", 0.020),
                "definition": "Class 0 = Elephant: max(final_sbytes, final_dbytes) >= 65536 bytes (64 KB) AND final_dur > 0.020s; Class 1 = Med/Burst (16-64KB or <=20ms); Class 2 = Small Mice (<16KB)",
                "early_budget": f"WP05 Dual-Scale 16ms Zero-FlowStats: 8ms Awakened Tap Window + 8ms Tail RAM Stats ({cls_desc})",
                "direction_policy": "Client-Initiator Direction Lock (src_ip = Client, dst_ip = Server invariant)"
            },
            "csv_files": {
                "traffic_flow_dataset_with_paths.csv": "Full bi-flow telemetry trace across lifecycle (Early, Polling, Removal) with flow_instance_id",
                "completed_flows_dataset.csv": "SSoT completed flow records emitted upon rule expiry",
                "link_utilization_telemetry.csv": "Hardware link utilization and loss telemetry",
                "network_evaluation_kpis.csv": "Aggregate network KPIs, throughput, and Jain's Fairness Index",
                "queue_occupancy_ecn.csv": "OVS TC queue depth and ECN backlog telemetry",
                "time_to_steer_11_stages.csv": "WP12 11-stage Time-to-Steer latency breakdown with OpenFlow Barrier ACK"
            }
        }
        try:
            with open(self.run_manifest, "w", encoding="utf-8") as mf:
                json.dump(manifest_data, mf, indent=2)
            print(f"[+] Khởi tạo Run Provenance Manifest: {self.run_manifest}")
        except Exception as e:
            # [CHANGED] Ghi log cảnh báo khi không thể xuất tập tin run_manifest.json
            print(f"[!] Cảnh báo tạo run_manifest.json: {e}")

    def format_dpid_name(self, dpid):
        """
        Tác dụng  : Định dạng mã số DPID sang tên switch trực quan (a1..a8, ag1..ag4, c1..c2).
        Mô tả     : Chuyển đổi số nguyên Datapath ID sang định dạng tên phân tầng
                    chuẩn: a{id} cho Access, ag{id} cho Aggregation, c{id} cho Core.
        Gọi bởi   : trace_full_path(), collect_device_telemetry(), collect_link_telemetry().
        Đầu vào   : dpid (int) — Mã định danh Datapath ID của switch.
        Đầu ra    : str — Tên switch trực quan (ví dụ "a1", "ag1", "c1").
        """
        if 1 <= dpid <= self.num_access:
            return f"a{dpid}"
        elif 17 <= dpid <= 16 + self.num_agg:
            return f"ag{dpid - 16}"
        elif dpid in [33, 0x21]:
            return "c1"
        elif dpid in [34, 0x22]:
            return "c2"
        elif dpid >= 33:
            return f"c{dpid - 32}"
        return f"s{dpid}"

    def ip_to_host_name(self, ip):
        """
        Tác dụng  : Chuyển đổi địa chỉ IP sang tên host chuẩn h{rack}_{host} hoặc inet.
        Mô tả     : Phân tích địa chỉ IPv4 10.0.0.x dựa theo số hosts_per_rack để xác định
                    tên host tương ứng, hoặc trả về "inet" nếu là node Internet ngoài.
        Gọi bởi   : trace_full_path(), collect_link_telemetry(), collect_flow_dataset().
        Đầu vào   : ip (str) — Địa chỉ IP nguồn hoặc đích (ví dụ "10.0.0.1").
        Đầu ra    : str — Tên định danh host chuẩn (ví dụ "h1_1", "inet").
        """
        if ip == self.inet_ip:
            return "inet"
        m = re.search(r"10\.0\.0\.(\d+)", ip)
        if m:
            host_idx = int(m.group(1))
            r = (host_idx - 1) // self.hosts_per_rack + 1
            h = (host_idx - 1) % self.hosts_per_rack + 1
            return f"h{r}_{h}"
        return ip

    def get_cluster_by_rack(self, rack_num):
        """
        Tác dụng  : Xác định Cụm (Cluster) tương ứng của một rack Access Switch.
        Mô tả     : Tra cứu cấu hình topology_config.json để phân loại rack vào
                    cluster_1 hoặc cluster_2 phục vụ phân tích phụ tải Locality.
        Gọi bởi   : _load_topology_config(), collect_flow_dataset().
        Đầu vào   : rack_num (int) — Chỉ số rack của Access Switch (1..num_access).
        Đầu ra    : str — Tên cụm ("cluster_1", "cluster_2" hoặc "default").
        """
        if not self.is_clustered:
            return "default"
        for cl_key in ["cluster_1", "cluster_2"]:
            cl_info = self.clusters_cfg.get(cl_key, {})
            racks = cl_info.get("racks", [])
            access_names = cl_info.get("access_switches", [])
            if rack_num in racks or f"a{rack_num}" in access_names:
                return cl_key
        return "cluster_1" if rack_num <= 4 else "cluster_2"

    def get_link_type_and_capacity(self, src_name, dst_name):
        """
        Tác dụng  : Xác định loại liên kết và dung lượng băng thông thiết kế (Capacity Mbps).
        Mô tả     : Phân loại cặp liên kết thành Core-Agg, Core-Inet, Agg-Access
                    hoặc Access-Host và trả về dung lượng Mbps cấu hình tương ứng.
        Gọi bởi   : collect_link_telemetry().
        Đầu vào   : src_name (str) — Tên node đầu nguồn của liên kết.
                    dst_name (str) — Tên node đầu đích của liên kết.
        Đầu ra    : tuple (str, float) — (loại_liên_kết, dung_lượng_băng_thông_mbps).
        """
        s, d = str(src_name).lower(), str(dst_name).lower()
        if (s.startswith("c") and d.startswith("ag")) or (s.startswith("ag") and d.startswith("c")):
            return "Core-Agg", self.bw_core_agg
        elif (s.startswith("c") and "inet" in d) or ("inet" in s and d.startswith("c")):
            return "Core-Inet", self.bw_core_inet
        elif (s.startswith("ag") and d.startswith("a") and not d.startswith("ag")) or (s.startswith("a") and not s.startswith("ag") and d.startswith("ag")):
            return "Agg-Access", self.bw_agg_access
        elif (s.startswith("a") and "h" in d) or ("h" in s and d.startswith("a")):
            return "Access-Host", self.bw_access_host
        return "Internal-Fabric", self.bw_agg_access

    def get_active_switches(self):
        """
        Tác dụng  : Lấy danh sách các Switch đang kết nối tới Ryu Controller.
        Mô tả     : Gửi request GET tới endpoint /stats/switches để lấy danh sách
                    các DPID switch đang online; trả về rỗng nếu timeout hoặc lỗi.
        Gọi bởi   : collect_and_save_all().
        Đầu vào   : Không có.
        Đầu ra    : list[int] — Danh sách DPID các switch đang hoạt động.
        """
        try:
            resp = self.session.get(f"{self.rest_url}/stats/switches", timeout=0.8)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            # [CHANGED] Ryu Controller tạm thời chưa phản hồi hoặc bận, trả về danh sách rỗng
            pass
        return []

    def update_topology_graph(self):
        """
        Tác dụng  : Cập nhật đồ thị liên kết topo chi tiết giữa các switch.
        Mô tả     : Truy vấn /v1.0/topology/links từ Ryu REST API, tái tạo đồ thị
                    DiGraph hai chiều chứa đầy đủ thông tin out_port và in_port.
        Gọi bởi   : collect_and_save_all().
        Đầu vào   : Không có.
        Đầu ra    : None (Cập nhật trực tiếp self.topo_graph).
        """
        try:
            resp = self.session.get(f"{self.rest_url}/v1.0/topology/links", timeout=0.8)
            if resp.status_code == 200:
                self.topo_graph.clear()
                for link in resp.json():
                    src_dpid = int(link["src"]["dpid"], 16)
                    dst_dpid = int(link["dst"]["dpid"], 16)
                    src_port = int(link["src"]["port_no"])
                    dst_port = int(link["dst"]["port_no"])
                    self.topo_graph.add_edge(src_dpid, dst_dpid, out_port=src_port, in_port=dst_port)
                    self.topo_graph.add_edge(dst_dpid, src_dpid, out_port=dst_port, in_port=src_port)
        except Exception:
            # [CHANGED] Topology links chưa thay đổi hoặc Ryu API tạm thời bận
            pass

    def get_group_desc(self, dpid):
        """
        Tác dụng  : Lấy mô tả cấu hình các bảng nhóm (Group Desc) của switch.
        Mô tả     : Truy vấn /stats/groupdesc/{dpid} để đọc danh sách buckets và
                    actions tương ứng, hỗ trợ cơ chế lưu cache trong từng chu kỳ.
        Gọi bởi   : determine_active_out_port().
        Đầu vào   : dpid (int) — Datapath ID của switch cần truy vấn.
        Đầu ra    : list[dict] — Danh sách từ điển mô tả bảng nhóm OpenFlow.
        """
        if hasattr(self, '_cycle_group_desc') and dpid in self._cycle_group_desc:
            return self._cycle_group_desc[dpid]
        try:
            resp = self.session.get(f"{self.rest_url}/stats/groupdesc/{dpid}", timeout=0.5)
            if resp.status_code == 200:
                data = resp.json().get(str(dpid), [])
                if hasattr(self, '_cycle_group_desc'):
                    self._cycle_group_desc[dpid] = data
                return data
        except Exception:
            # [CHANGED] Không có group desc hoặc switch không hỗ trợ group table
            pass
        return []

    def get_group_stats(self, dpid):
        """
        Tác dụng  : Lấy số liệu thống kê gói tin và byte của bảng nhóm (Group Stats).
        Mô tả     : Truy vấn /stats/group/{dpid} để đọc packet_count và byte_count
                    của từng bucket trong group, có lưu đệm theo chu kỳ polling.
        Gọi bởi   : determine_active_out_port().
        Đầu vào   : dpid (int) — Datapath ID của switch cần kiểm tra.
        Đầu ra    : list[dict] — Danh sách từ điển thống kê lưu lượng của nhóm.
        """
        if hasattr(self, '_cycle_group_stats') and dpid in self._cycle_group_stats:
            return self._cycle_group_stats[dpid]
        try:
            resp = self.session.get(f"{self.rest_url}/stats/group/{dpid}", timeout=0.5)
            if resp.status_code == 200:
                data = resp.json().get(str(dpid), [])
                if hasattr(self, '_cycle_group_stats'):
                    self._cycle_group_stats[dpid] = data
                return data
        except Exception:
            # [CHANGED] Không có group stats hoặc nhóm chưa có lưu lượng truyền qua
            pass
        return []

    def _fetch_single_switch_telemetry(self, dpid):
        """
        Thu thập Port Stats (Dual-Mode: ưu tiên đọc RAM từ ZeroMQ :6654 nếu tươi <= 1.0s,
        tự fallback về HTTP REST khi chạy ECMP Baseline) và Flow Stats từ Ryu.
        """
        port_stats = []
        flow_stats = []

        use_ipc_ports = (
            getattr(self, "_ipc_port_stats", None)
            and (time.time() - float(getattr(self, "_ipc_port_stats_ts", 0.0))) <= 1.0
            and dpid in self._ipc_port_stats
        )
        if use_ipc_ports:
            port_stats = list(self._ipc_port_stats.get(dpid, []))
        else:
            try:
                p_resp = self.session.get(f"{self.rest_url}/stats/port/{dpid}", timeout=0.8)
                if p_resp.status_code == 200:
                    port_stats = p_resp.json().get(str(dpid), [])
            except Exception:
                pass

        # TTS #2: Giảm tần suất gọi REST /stats/flow/{dpid} (gây Eventlet Stop-the-World freeze 15-80ms)
        disable_rest_hot = bool(getattr(self, "disable_hotpath_rest_poll", False))
        rest_interval = float(getattr(self, "rest_flow_stats_interval_sec", 3.0))
        now_f = time.time()
        cache_map = getattr(self, "_cached_rest_flow_stats", None)
        cache_ts = getattr(self, "_cached_rest_flow_stats_ts", None)
        if cache_map is None:
            cache_map = {}
            self._cached_rest_flow_stats = cache_map
        if cache_ts is None:
            cache_ts = {}
            self._cached_rest_flow_stats_ts = cache_ts

        if disable_rest_hot and use_ipc_ports and (now_f - float(cache_ts.get(dpid, 0.0))) < rest_interval and dpid in cache_map:
            flow_stats = list(cache_map[dpid])
        else:
            try:
                f_resp = self.session.get(f"{self.rest_url}/stats/flow/{dpid}", timeout=0.8)
                if f_resp.status_code == 200:
                    flow_stats = f_resp.json().get(str(dpid), [])
                    cache_map[dpid] = list(flow_stats)
                    cache_ts[dpid] = now_f
            except Exception:
                if dpid in cache_map:
                    flow_stats = list(cache_map[dpid])

        return dpid, port_stats, flow_stats

    def determine_active_out_port(self, dpid, group_id):
        """
        Tác dụng  : Giải mã cổng vật lý đang chuyển gói trong bảng nhóm ECMP.
        Mô tả     : Phân tích danh sách buckets của group_id, đối chiếu với
                    group_stats để tìm bucket có mức tăng byte delta lớn nhất.
        Gọi bởi   : trace_full_path().
        Đầu vào   : dpid (int) — Datapath ID của switch chứa bảng nhóm ECMP.
                    group_id (int) — Mã định danh bảng nhóm OpenFlow (Group ID).
        Đầu ra    : int | None — Số cổng vật lý đang kích hoạt hoặc None.
        """
        group_desc_list = self.get_group_desc(dpid)
        group_stats_list = self.get_group_stats(dpid)

        bucket_ports = []
        for g_desc in group_desc_list:
            if g_desc.get("group_id") == group_id:
                for b in g_desc.get("buckets", []):
                    for act in b.get("actions", []):
                        try:
                            a_type, a_val = parse_action_helper(act)
                            if a_type == "OUTPUT" and a_val is not None:
                                bucket_ports.append(a_val)
                        except Exception:
                            # [CHANGED] Bỏ qua action bucket không hợp lệ để tránh ngắt quãng giải mã ECMP
                            pass
                break

        if not bucket_ports:
            return None

        chosen_port = bucket_ports[0]
        max_delta = -1

        for g_stat in group_stats_list:
            if g_stat.get("group_id") == group_id:
                for idx, b_stat in enumerate(g_stat.get("bucket_stats", [])):
                    if idx >= len(bucket_ports):
                        break
                    port = bucket_ports[idx]
                    cur_b = b_stat.get("byte_count", 0)
                    cache_key = (dpid, group_id, idx)
                    last_b = self.group_bucket_cache.get(cache_key, cur_b)
                    delta = cur_b - last_b
                    self.group_bucket_cache[cache_key] = cur_b

                    if delta > max_delta and delta > 0:
                        max_delta = delta
                        chosen_port = port
                break

        return chosen_port

    def trace_full_path(self, src_ip, dst_ip, switch_flows_map):
        """
        Tác dụng  : Dò vết toàn bộ đường đi chi tiết nhất (Full End-to-End Hop-by-Hop).
        Mô tả     : Theo dõi lộ trình gói tin từng chặng qua chuỗi switch kèm cổng vào/ra
                    [in:X->out:Y] dựa trên Flow Tables và Group Tables, kèm cơ chế
                    Dijkstra shortest path fallback.
        Gọi bởi   : collect_flow_dataset().
        Đầu vào   : src_ip (str) — Địa chỉ IP nguồn.
                    dst_ip (str) — Địa chỉ IP đích.
                    switch_flows_map (dict) — Bản đồ ánh xạ DPID tới danh sách flow rules.
        Đầu ra    : tuple (int, str) — (hop_count, full_path_string).
        """
        src_name = self.ip_to_host_name(src_ip)
        dst_name = self.ip_to_host_name(dst_ip)

        ingress_dpid = self.host_switch_map.get(src_ip)
        egress_dpid = self.host_switch_map.get(dst_ip)

        if not ingress_dpid or not egress_dpid:
            return 0, f"{src_name} -> Unknown Route -> {dst_name}"

        # Trường hợp 1: Hai host cắm trên cùng một Switch (Intra-Rack)
        if ingress_dpid == egress_dpid:
            sw_name = self.format_dpid_name(ingress_dpid)
            in_p = self.host_port_map.get(src_ip, 5)
            out_p = self.host_port_map.get(dst_ip, 5)
            return 1, f"{src_name} -> {sw_name}[in:{in_p}->out:{out_p}] -> {dst_name}"

        # Trường hợp 2: Lộ trình đa chặng qua Spine-Leaf
        current_dpid = ingress_dpid
        hop_segments = []
        visited = set()
        prev_out_port = None
        current_in_port = self.host_port_map.get(src_ip, 5)

        while current_dpid != egress_dpid and len(hop_segments) < 8:
            visited.add(current_dpid)
            out_port = None
            flows = switch_flows_map.get(current_dpid, [])

            # 1. Tìm action cổng ra trên switch hiện tại (Hỗ trợ cả top-level actions của Ryu ofctl_rest và instructions)
            for f in flows:
                match = f.get("match", {})
                if match.get("ipv4_dst") == dst_ip or match.get("nw_dst") == dst_ip:
                    raw_actions = list(f.get("actions", []))
                    for inst in f.get("instructions", []):
                        if isinstance(inst, dict):
                            raw_actions.extend(inst.get("actions", []))
                    for act in raw_actions:
                        try:
                            a_type, a_val = parse_action_helper(act)
                            if a_type == "GROUP" and a_val is not None:
                                out_port = self.determine_active_out_port(current_dpid, a_val)
                            elif a_type == "OUTPUT" and a_val is not None:
                                out_port = a_val
                        except Exception:
                            # [CHANGED] Bỏ qua action lỗi cú pháp hoặc cổng logic trong quá trình dò vết
                            pass
                    if out_port:
                        break

            # Fallback nếu OVS chưa có group stats: dùng shortest path từ topo graph
            if not out_port:
                if self.topo_graph.has_node(current_dpid) and self.topo_graph.has_node(egress_dpid):
                    try:
                        sp = nx.shortest_path(self.topo_graph, source=current_dpid, target=egress_dpid)
                        if len(sp) > 1:
                            out_port = self.topo_graph[current_dpid][sp[1]]["out_port"]
                    except Exception:
                        # [CHANGED] Dừng tìm đường fallback nếu không tìm thấy đường đi giữa 2 switch trong topo
                        break
                else:
                    break

            sw_name = self.format_dpid_name(current_dpid)
            hop_segments.append(f"{sw_name}[in:{current_in_port}->out:{out_port}]")

            # 2. Xác định Switch kế tiếp và cổng nhận (in_port) của nó
            next_dpid = None
            next_in_port = None

            if self.topo_graph.has_node(current_dpid):
                for neighbor in self.topo_graph.neighbors(current_dpid):
                    if neighbor not in visited:
                        edge = self.topo_graph.get_edge_data(current_dpid, neighbor)
                        if edge and edge.get("out_port") == out_port:
                            next_dpid = neighbor
                            next_in_port = edge.get("in_port")
                            break

            if not next_dpid:
                try:
                    sp = nx.shortest_path(self.topo_graph, source=current_dpid, target=egress_dpid)
                    if len(sp) > 1:
                        next_dpid = sp[1]
                        edge = self.topo_graph.get_edge_data(current_dpid, next_dpid)
                        if edge:
                            next_in_port = edge.get("in_port")
                except Exception:
                    # [CHANGED] Dừng dò đường kế tiếp nếu đồ thị topo bị ngắt quãng
                    break

            current_dpid = next_dpid
            current_in_port = next_in_port or 1

        # Chặng cuối cùng: Egress Switch chuyển tiếp ra Host đích
        egress_sw_name = self.format_dpid_name(egress_dpid)
        final_out_port = self.host_port_map.get(dst_ip, 5)
        hop_segments.append(f"{egress_sw_name}[in:{current_in_port}->out:{final_out_port}]")

        full_path_str = f"{src_name} -> " + " -> ".join(hop_segments) + f" -> {dst_name}"
        return len(hop_segments), full_path_str

    def extract_biflow_stats(self, switch_flows_map):
        """
        Tác dụng  : Ghép cặp Luồng đối xứng (Bidirectional Flow Pairing) từ flow rules.
        Mô tả     : Ghép cặp 2 chiều từ Flow Rules 5-tuple của switch, khóa chiều
                    Client-Initiator, kẹp đơn điệu counter từ early probe, áp dụng
                    Flow State Machine loại trừ trạng thái Zombie Idle-Wait và tính
                    True FCT chính xác.
        Gọi bởi   : collect_flow_dataset().
        Đầu vào   : switch_flows_map (dict) — Bản đồ ánh xạ DPID tới danh sách flow rules.
        Đầu ra    : list[dict] — Danh sách bản ghi luồng đã ghép cặp đang hoạt động.
        """
        raw_flows = {}

        for dpid, flows in switch_flows_map.items():
            for f in flows:
                m = f.get("match", {})
                s_ip = m.get("ipv4_src") or m.get("nw_src")
                d_ip = m.get("ipv4_dst") or m.get("nw_dst")
                proto = int(m.get("ip_proto") or m.get("nw_proto") or 0)
                s_pt = int(m.get("tcp_src") or m.get("udp_src") or m.get("tp_src") or 0)
                d_pt = int(m.get("tcp_dst") or m.get("udp_dst") or m.get("tp_dst") or 0)

                if s_ip and d_ip and s_ip.startswith("10.") and d_ip.startswith("10."):
                    dur_ovs = float(f.get("duration_sec", 0)) + float(f.get("duration_nsec", 0)) / 1e9
                    pkts = int(f.get("packet_count", 0))
                    bytes_ = int(f.get("byte_count", 0))

                    direction_key = (s_ip, d_ip, s_pt, d_pt, proto)
                    if direction_key not in raw_flows or bytes_ > raw_flows[direction_key]["bytes"]:
                        raw_flows[direction_key] = {
                            "dur_ovs": dur_ovs,
                            "pkts": pkts,
                            "bytes": bytes_,
                            "dpid": dpid
                        }

        now_ts = time.time()
        processed_pairs = set()
        active_pairs = set()
        paired_records = []

        for (s_ip, d_ip, s_pt, d_pt, proto), fwd_info in raw_flows.items():
            bwd_key = (d_ip, s_ip, d_pt, s_pt, proto)
            pair_id = tuple(sorted([(s_ip, s_pt), (d_ip, d_pt)])) + (proto,)
            active_pairs.add(pair_id)

            if pair_id in processed_pairs:
                continue
            processed_pairs.add(pair_id)

            bwd_info = raw_flows.get(bwd_key, {"dur_ovs": 0.0, "pkts": 0, "bytes": 0})

            init_info = self.biflow_stitcher.get_initiator(pair_id) if hasattr(self, 'biflow_stitcher') else None
            svc_ports = (5201, 5202, 5203, 5204, 9999)
            if init_info:
                src_ip = init_info["src_ip"]
                dst_ip = init_info["dst_ip"]
                src_port = init_info["src_port"]
                dst_port = init_info["dst_port"]
                flow_instance_id = init_info["flow_instance_id"]
                fwd_flow = raw_flows.get((src_ip, dst_ip, src_port, dst_port, proto), {"bytes": 0, "pkts": 0, "dur_ovs": 0.0})
                bwd_flow = raw_flows.get((dst_ip, src_ip, dst_port, src_port, proto), {"bytes": 0, "pkts": 0, "dur_ovs": 0.0})
                sbytes = fwd_flow["bytes"]
                dbytes = bwd_flow["bytes"]
                Spkts = fwd_flow["pkts"]
                Dpkts = bwd_flow["pkts"]
            else:
                # [CHANGED] Ưu tiên nhận diện Client qua cổng ephemeral vs cổng dịch vụ (5201..5204, 9999)
                # để không bị đảo chiều src_ip <-> dst_ip đối với luồng Client-Pull trên Poller 500ms
                if int(d_pt) in svc_ports and int(s_pt) not in svc_ports:
                    src_ip, dst_ip = s_ip, d_ip
                    src_port, dst_port = s_pt, d_pt
                    sbytes, dbytes = fwd_info["bytes"], bwd_info["bytes"]
                    Spkts, Dpkts = fwd_info["pkts"], bwd_info["pkts"]
                elif int(s_pt) in svc_ports and int(d_pt) not in svc_ports:
                    src_ip, dst_ip = d_ip, s_ip
                    src_port, dst_port = d_pt, s_pt
                    sbytes, dbytes = bwd_info["bytes"], fwd_info["bytes"]
                    Spkts, Dpkts = bwd_info["pkts"], fwd_info["pkts"]
                elif fwd_info["bytes"] >= bwd_info["bytes"]:
                    src_ip, dst_ip = s_ip, d_ip
                    src_port, dst_port = s_pt, d_pt
                    sbytes = fwd_info["bytes"]
                    dbytes = bwd_info["bytes"]
                    Spkts = fwd_info["pkts"]
                    Dpkts = bwd_info["pkts"]
                else:
                    src_ip, dst_ip = d_ip, s_ip
                    src_port, dst_port = d_pt, s_pt
                    sbytes = bwd_info["bytes"]
                    dbytes = fwd_info["bytes"]
                    Spkts = bwd_info["pkts"]
                    Dpkts = fwd_info["pkts"]
                flow_instance_id = f"flow_{src_ip}_{src_port}_{dst_ip}_{dst_port}_{proto}_{int(now_ts*1000)}"

            # Kẹp đơn điệu bảo toàn (Monotonic Clamping): Kế thừa phần bù PacketIn từ early_probe, chống tụt counter
            if hasattr(self, 'biflow_stitcher'):
                early_c = self.biflow_stitcher.get_early_counters(pair_id)
                if early_c:
                    sbytes = max(sbytes, early_c[0])
                    dbytes = max(dbytes, early_c[1])
                    Spkts = max(Spkts, early_c[2])
                    Dpkts = max(Dpkts, early_c[3])

            tot_bytes = sbytes + dbytes
            tot_pkts = Spkts + Dpkts
            if tot_bytes == 0:
                # First-Packet Accounting: Luật 5-tuple Priority 150 chỉ xuất hiện trong OVS khi đã có
                # ít nhất 1 gói tin thực tế kích hoạt Packet-In (ví dụ luồng UDP Memcached 1 gói).
                if d_pt in (5201, 5202, 5203, 5204, 9999) or s_pt >= d_pt:
                    src_ip, dst_ip = s_ip, d_ip
                    src_port, dst_port = s_pt, d_pt
                else:
                    src_ip, dst_ip = d_ip, s_ip
                    src_port, dst_port = d_pt, s_pt
                sbytes = 64
                dbytes = 0
                Spkts = 1
                Dpkts = 0
                tot_bytes = 64
                tot_pkts = 1

            # 1. Flow State Machine: Theo dõi vòng đời luồng và triệt tiêu 100% dòng "Zombie Idle-Wait"
            # Khoảnh khắc đầu đời (< 10ms) đã được chụp chính xác bởi EARLY_FLOW_STATS từ Controller.
            # Tại Poller 500ms, CHỈ ghi nhận bản ghi in-flight khi luồng đang thực sự tăng trưởng dữ liệu (tot_bytes > tracker["bytes"]).
            tracker = self.flow_tracker.get(pair_id)
            is_actively_growing = False
            if not tracker:
                # Luồng mới nhìn thấy lần đầu ở Poller 500ms: khởi tạo tracker để theo dõi độ tăng trưởng ở chu kỳ sau
                tracker = {
                    "first_seen": now_ts,
                    "last_active": now_ts,
                    "bytes": tot_bytes,
                    "pkts": tot_pkts,
                    "committed": True
                }
                self.flow_tracker[pair_id] = tracker
            else:
                # Luồng đã có trong cache: chỉ khi bytes thực sự tăng mới xác nhận luồng còn đang truyền (không phải đang chờ 2.0s idle_timeout)
                if tot_bytes > tracker["bytes"]:
                    delta_bytes = tot_bytes - tracker["bytes"]
                    tracker["last_active"] = now_ts
                    tracker["bytes"] = tot_bytes
                    tracker["pkts"] = tot_pkts
                    tracker["committed"] = False
                    is_actively_growing = True

                    # LỚP 2: HẬU KIỂM SECONDARY ELEPHANT CATCH-UP (Khi AI Bridge được kích hoạt)
                    if getattr(self, "ai_bridge", None) is not None:
                        is_elephant_fact = (tot_bytes >= getattr(self.ai_bridge, "stage2_threshold_bytes", 65536)) or \
                                           (delta_bytes >= getattr(self.ai_bridge, "stage2_min_delta_bytes", 65536))
                        if is_elephant_fact and pair_id not in self.ai_bridge.steered_flows:
                            src_dpid = self.host_switch_map.get(src_ip, 1)
                            dst_dpid = self.host_switch_map.get(dst_ip, 1)
                            self.ai_bridge.enqueue_stage2_catchup({
                                "flow_instance_id": flow_instance_id,
                                "src_ip": src_ip,
                                "dst_ip": dst_ip,
                                "src_port": src_port,
                                "dst_port": dst_port,
                                "protocol": proto,
                                "sbytes": sbytes,
                                "dbytes": dbytes,
                                "Spkts": Spkts,
                                "Dpkts": Dpkts,
                                "dur": fwd_info.get("dur_ovs", 0.5)
                            }, src_dpid=src_dpid, dst_dpid=dst_dpid)

            if not is_actively_growing or tracker["committed"]:
                continue

            # 2. Tính thời gian hoạt động thực tế 100% (Tuyệt đối không dùng công thức nội suy physical_estimate từ sbytes)
            ebpf_fct = None
            if self.ebpf_manager and self.ebpf_manager.is_active:
                f_metrics = self.ebpf_manager.get_flow_fct_records()
                for (es_ip, ed_ip, es_pt, ed_pt, e_proto), m_val in f_metrics.items():
                    if sorted([(es_ip, es_pt), (ed_ip, ed_pt)]) == sorted([(src_ip, src_port), (dst_ip, dst_port)]):
                        if m_val.get("fct_us", 0) > 0:
                            ebpf_fct = m_val["fct_us"] / 1e6
                            break

            ovs_active_dur = max(float(fwd_info.get("dur_ovs", 0.0)), float(bwd_info.get("dur_ovs", 0.0)))
            elapsed_wall = max(now_ts - tracker["first_seen"], 0.001)
            if ebpf_fct is not None and ebpf_fct > 0:
                true_dur = round(ebpf_fct, 4)
                dur_source = "ebpf_hardware"
            elif ovs_active_dur > 0:
                true_dur = round(max(min(ovs_active_dur, elapsed_wall + 0.5), 0.001), 4)
                dur_source = "ovs_active_duration"
            else:
                true_dur = round(elapsed_wall, 4)
                dur_source = "polling_elapsed"

            tracker["committed"] = True
            now_epoch_ms = int(now_ts * 1000)
            now_str_ms = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S.%f")
            paired_records.append({
                "flow_instance_id": flow_instance_id,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": src_port,
                "dst_port": dst_port,
                "protocol": proto,
                "dur": true_dur,
                "sbytes": sbytes,
                "dbytes": dbytes,
                "Spkts": Spkts,
                "Dpkts": Dpkts,
                "record_source": "polling_snapshot",
                "duration_source": dur_source,
                "is_completed": 0,
                "timestamp_epoch_ms": now_epoch_ms,
                "timestamp_str": now_str_ms
            })

        # Dọn dẹp các luồng đã bị OVS xóa sau khi hết timeout
        stale_keys = [k for k in self.flow_tracker.keys() if k not in active_pairs]
        for k in stale_keys:
            del self.flow_tracker[k]

        return paired_records

    # ==========================================================================
    # 2. GIÁM SÁT TÀI NGUYÊN THIẾT BỊ (SWITCH & HOST TELEMETRY)
    # ==========================================================================
    def collect_device_telemetry(self, active_dpids, now_str, dt, raw_port_stats_map=None, switch_flows_map=None):
        """
        Tác dụng  : Thu thập toàn diện tài nguyên Host Containers và Switch OVS.
        Mô tả     : Thu thập CPU %, RAM used/limit, Net I/O từ worker thread Docker;
                    áp dụng mô hình phân bổ tài nguyên động Dynamic Attribution Model
                    cho OVS switches và đếm active rules TCAM.
        Gọi bởi   : collect_and_save_all().
        Đầu vào   : active_dpids (list[int]) — Danh sách DPID các switch đang hoạt động.
                    now_str (str) — Chuỗi nhãn thời gian hiện tại.
                    dt (float) — Khoảng thời gian delta giữa hai chu kỳ thu thập (giây).
                    raw_port_stats_map (dict | None) — Dữ liệu port stats nạp sẵn.
                    switch_flows_map (dict | None) — Dữ liệu flow tables nạp sẵn.
        Đầu ra    : tuple (list[dict], list[dict], dict) — (device_records, health_records, port_stats_by_dpid).
        """
        device_records = []
        health_records = []
        port_stats_by_dpid = {}

        # 1. Thu thập số liệu các Docker Containers từ Background Worker Thread (Zero-Latency, No-Timeout)
        try:
            container_stats = self.docker_collector.get_stats()
            for c_name, c_data in container_stats.items():
                cpu_pct = c_data["cpu_pct"]
                mem_used_mb = c_data["mem_used_mb"]
                mem_limit_mb = c_data["mem_limit_mb"]
                mem_pct = c_data["mem_pct"]
                net_rx_bytes = c_data["net_rx_bytes"]
                net_tx_bytes = c_data["net_tx_bytes"]

                # Tính tốc độ truyền tức thời (Mbps)
                prev_host = self.last_host_stats.get(c_name, (time.time() - dt, net_rx_bytes, net_tx_bytes))
                delta_rx = max(net_rx_bytes - prev_host[1], 0.0)
                delta_tx = max(net_tx_bytes - prev_host[2], 0.0)
                rx_mbps = round((delta_rx * 8.0) / (dt * 1e6), 3)
                tx_mbps = round((delta_tx * 8.0) / (dt * 1e6), 3)
                self.last_host_stats[c_name] = (time.time(), net_rx_bytes, net_tx_bytes)

                is_switch_container = c_name.startswith("a") or c_name.startswith("ag") or c_name.startswith("c")
                node_type = "Switch (OVS)" if is_switch_container else "Host (Container)"

                dev_rec = {
                    "timestamp": now_str,
                    "node_name": c_name,
                    "node_type": node_type,
                    "cpu_percent": round(cpu_pct, 2),
                    "memory_usage_mb": round(mem_used_mb, 2),
                    "memory_limit_mb": round(mem_limit_mb, 2),
                    "memory_percent": round(mem_pct, 2),
                    "network_rx_bytes": int(net_rx_bytes),
                    "network_tx_bytes": int(net_tx_bytes),
                    "network_rx_mbps": rx_mbps,
                    "network_tx_mbps": tx_mbps,
                    "packet_drop_count": 0,
                    "tcam_entries": "-",
                    "tcam_usage_pct": "-"
                }
                device_records.append(dev_rec)

                hlth_rec = {
                    "timestamp": now_str,
                    "node_name": c_name,
                    "node_type": node_type,
                    "cpu_usage_pct": round(cpu_pct, 2),
                    "ram_used_mb": round(mem_used_mb, 2),
                    "ram_limit_mb": round(mem_limit_mb, 2),
                    "ram_usage_pct": round(mem_pct, 2),
                    "tcam_entries": "-",
                    "tcam_usage_pct": "-",
                    "total_tx_bytes": int(net_tx_bytes),
                    "total_rx_bytes": int(net_rx_bytes),
                    "tx_mbps": tx_mbps,
                    "rx_mbps": rx_mbps,
                    "total_tx_dropped": 0,
                    "total_rx_dropped": 0,
                    "total_errors": 0
                }
                health_records.append(hlth_rec)
        except Exception:
            # [CHANGED] Bỏ qua khi collector thread chưa có dữ liệu ban đầu
            pass

        # 2. Thu thập Telemetry Switch OVS từ Ryu REST API theo Dynamic Resource Attribution Model
        # [CHANGED] Lưu cache đối tượng psutil.Process của ovs-vswitchd theo PID để proc.cpu_percent(interval=None)
        # đo chính xác mức sử dụng CPU giữa 2 chu kỳ poll, triệt tiêu hoàn toàn hiện tượng spike ảo >1000%.
        ovs_cpu = 0.0
        ovs_ram_mb = 0.0
        if not hasattr(self, "_ovs_proc_cache"):
            self._ovs_proc_cache = {}
        active_ovs_pids = set()
        for proc in psutil.process_iter(['pid', 'name', 'memory_info']):
            try:
                p_name = proc.info.get('name') or ''
                if 'ovs-vswitchd' in p_name:
                    pid = proc.info['pid']
                    active_ovs_pids.add(pid)
                    cached_proc = self._ovs_proc_cache.get(pid)
                    if cached_proc is None:
                        self._ovs_proc_cache[pid] = proc
                        proc.cpu_percent(interval=None)
                        p_cpu = 0.0
                    else:
                        p_cpu = cached_proc.cpu_percent(interval=None)
                    ovs_cpu += max(0.0, float(p_cpu))
                    mem_info = proc.info.get('memory_info')
                    if mem_info is not None:
                        ovs_ram_mb += mem_info.rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                # [CHANGED] Tiến trình ovs-vswitchd đã kết thúc hoặc không có quyền truy cập
                pass
        for stale_pid in list(self._ovs_proc_cache.keys()):
            if stale_pid not in active_ovs_pids:
                self._ovs_proc_cache.pop(stale_pid, None)

        # PHA 1: Trích xuất số liệu mạng & bảng luồng từ dữ liệu thu thập song song
        sw_metrics = {}
        for dpid in active_dpids:
            sw_name = self.format_dpid_name(dpid)
            tx_bytes, rx_bytes = 0, 0
            tx_pkts, rx_pkts = 0, 0
            tx_dropped, rx_dropped, errors = 0, 0, 0
            port_stats_by_dpid[dpid] = {}

            # TCAM Active Rules: Lấy trực tiếp từ switch_flows_map (không gọi /stats/table/ 254 tables gây nghẽn)
            if switch_flows_map and dpid in switch_flows_map:
                tcam_count = len(switch_flows_map[dpid])
            else:
                tcam_count = 0

            # Đọc port statistics đã nạp song song (hoặc fallback nếu gọi đơn lẻ)
            p_list = raw_port_stats_map.get(dpid, []) if raw_port_stats_map is not None else []
            if raw_port_stats_map is None:
                try:
                    p_resp = self.session.get(f"{self.rest_url}/stats/port/{dpid}", timeout=0.8)
                    if p_resp.status_code == 200:
                        p_list = p_resp.json().get(str(dpid), [])
                except Exception:
                    # [CHANGED] Bỏ qua khi truy vấn port đơn lẻ gặp lỗi hoặc timeout
                    p_list = []

            for ps in p_list:
                p_raw = ps.get("port_no")
                if str(p_raw).upper() == "LOCAL":
                    continue
                try:
                    port_no = int(p_raw)
                    if port_no >= 0xFFFFFF00:
                        continue
                except (ValueError, TypeError):
                    # [CHANGED] Bỏ qua cổng không hợp lệ hoặc cổng ảo đặc biệt
                    continue

                p_tx_b = int(ps.get("tx_bytes", 0))
                p_rx_b = int(ps.get("rx_bytes", 0))
                p_tx_p = int(ps.get("tx_packets", 0))
                p_rx_p = int(ps.get("rx_packets", 0))
                p_tx_d = int(ps.get("tx_dropped", 0))
                p_rx_d = int(ps.get("rx_dropped", 0))
                p_err = int(ps.get("tx_errors", 0)) + int(ps.get("rx_errors", 0))

                tx_bytes += p_tx_b
                rx_bytes += p_rx_b
                tx_pkts += p_tx_p
                rx_pkts += p_rx_p
                tx_dropped += p_tx_d
                rx_dropped += p_rx_d
                errors += p_err

                port_stats_by_dpid[dpid][port_no] = {
                    "tx_bytes": p_tx_b, "rx_bytes": p_rx_b,
                    "tx_packets": p_tx_p, "rx_packets": p_rx_p,
                    "tx_dropped": p_tx_d, "rx_dropped": p_rx_d,
                    "errors": p_err
                }

            # Tính delta throughput & delta packets cho switch
            prev_sw_port = self.last_port_stats.get((dpid, "TOTAL"), (time.time() - dt, tx_bytes, rx_bytes, tx_pkts, rx_pkts, tx_dropped, errors))
            sw_delta_tx_b = max(tx_bytes - prev_sw_port[1], 0)
            sw_delta_rx_b = max(rx_bytes - prev_sw_port[2], 0)
            sw_delta_tx_p = max(tx_pkts - prev_sw_port[3], 0)
            sw_delta_rx_p = max(rx_pkts - prev_sw_port[4], 0)
            sw_tx_mbps = round((sw_delta_tx_b * 8.0) / (dt * 1e6), 3)
            sw_rx_mbps = round((sw_delta_rx_b * 8.0) / (dt * 1e6), 3)

            # Đo đạc PPS: Tận dụng số liệu vi mô từ eBPF Kernel nếu sẵn sàng, nếu không dùng delta OpenFlow
            pps = round((sw_delta_tx_p + sw_delta_rx_p) / dt, 2)
            if self.ebpf_manager and self.ebpf_manager.is_active:
                try:
                    dpid_int = int(str(dpid).lstrip("0") or "0", 16) if isinstance(dpid, str) else int(dpid)
                    k_stats = self.ebpf_manager.get_kernel_switch_stats(dpid_int)
                    if k_stats and k_stats.get("rx_packets", 0) > 0:
                        k_pkts = k_stats["rx_packets"]
                        prev_k = self.last_port_stats.get((dpid, "KERNEL_PKTS"), (time.time() - dt, k_pkts))
                        delta_k_pkts = max(k_pkts - prev_k[1], 0)
                        pps = round(delta_k_pkts / dt, 2)
                        self.last_port_stats[(dpid, "KERNEL_PKTS")] = (time.time(), k_pkts)
                except Exception:
                    # [CHANGED] Bỏ qua khi bộ đo vi mô eBPF chưa sẵn sàng cho dpid này
                    pass
            self.last_port_stats[(dpid, "TOTAL")] = (time.time(), tx_bytes, rx_bytes, tx_pkts, rx_pkts, tx_dropped, errors)

            sw_metrics[dpid] = {
                "sw_name": sw_name,
                "tcam_count": tcam_count,
                "pps": pps,
                "tx_bytes": tx_bytes,
                "rx_bytes": rx_bytes,
                "sw_tx_mbps": sw_tx_mbps,
                "sw_rx_mbps": sw_rx_mbps,
                "tx_dropped": tx_dropped,
                "rx_dropped": rx_dropped,
                "errors": errors
            }

        # PHA 2: Tính toán trọng số phân bổ tài nguyên động (Dynamic Attribution Model)
        num_switches = max(len(active_dpids), 1)
        w_base = 0.10 / num_switches
        w_dynamic_budget = 0.90

        total_pps = sum(m["pps"] for m in sw_metrics.values())
        total_rules = sum(m["tcam_count"] for m in sw_metrics.values())

        w_cpu_map = {}
        w_ram_map = {}

        for dpid, m in sw_metrics.items():
            # 1. Trọng số động CPU (ưu tiên PPS 70%, Rules 30%)
            if total_pps > 0 and total_rules > 0:
                cpu_dyn = 0.70 * (m["pps"] / total_pps) + 0.30 * (m["tcam_count"] / total_rules)
            elif total_rules > 0:
                cpu_dyn = m["tcam_count"] / total_rules
            elif total_pps > 0:
                cpu_dyn = m["pps"] / total_pps
            else:
                cpu_dyn = 1.0 / num_switches

            # 2. Trọng số động RAM (ưu tiên Rules 80%, PPS 20%)
            if total_pps > 0 and total_rules > 0:
                ram_dyn = 0.80 * (m["tcam_count"] / total_rules) + 0.20 * (m["pps"] / total_pps)
            elif total_rules > 0:
                ram_dyn = m["tcam_count"] / total_rules
            elif total_pps > 0:
                ram_dyn = m["pps"] / total_pps
            else:
                ram_dyn = 1.0 / num_switches

            w_cpu_map[dpid] = w_base + w_dynamic_budget * cpu_dyn
            w_ram_map[dpid] = w_base + w_dynamic_budget * ram_dyn

        # Chuẩn hóa hậu kiểm (Post-normalization) bảo toàn chính xác 100% tổng tài nguyên OVS
        sum_w_cpu = sum(w_cpu_map.values())
        if sum_w_cpu > 0:
            w_cpu_map = {d: w / sum_w_cpu for d, w in w_cpu_map.items()}
        sum_w_ram = sum(w_ram_map.values())
        if sum_w_ram > 0:
            w_ram_map = {d: w / sum_w_ram for d, w in w_ram_map.items()}

        # Ghi nhận số liệu vào device_records và health_records
        for dpid, m in sw_metrics.items():
            sw_name = m["sw_name"]
            tcam_count = m["tcam_count"]
            tx_bytes = m["tx_bytes"]
            rx_bytes = m["rx_bytes"]
            sw_tx_mbps = m["sw_tx_mbps"]
            sw_rx_mbps = m["sw_rx_mbps"]
            tx_dropped = m["tx_dropped"]
            rx_dropped = m["rx_dropped"]
            errors = m["errors"]

            # [CHANGED] Kẹp trần vật lý per_switch_cpu theo hạn ngạch CPU của Switch (100% * switch_cpu_quota_cores)
            max_sw_cpu = round(100.0 * float(getattr(self, "switch_cpu_quota_cores", 1.0) or 1.0), 2)
            per_switch_cpu = min(round(ovs_cpu * w_cpu_map.get(dpid, 1.0 / num_switches), 2), max_sw_cpu)
            per_switch_ram = round(ovs_ram_mb * w_ram_map.get(dpid, 1.0 / num_switches), 2)
            per_switch_tcam_pct = round((tcam_count / max(getattr(self, "tcam_capacity_rules", 1000), 1)) * 100.0, 2)

            existing_dev = [r for r in device_records if r["node_name"] == sw_name]
            if existing_dev:
                existing_dev[0]["tcam_entries"] = tcam_count
                existing_dev[0]["tcam_usage_pct"] = per_switch_tcam_pct
                existing_dev[0]["packet_drop_count"] = tx_dropped + rx_dropped
                existing_dev[0]["cpu_percent"] = per_switch_cpu
                existing_dev[0]["memory_usage_mb"] = per_switch_ram
                existing_dev[0]["memory_percent"] = round((per_switch_ram / 1024.0) * 100.0, 2)
            else:
                device_records.append({
                    "timestamp": now_str,
                    "node_name": sw_name,
                    "node_type": "Switch (OVS)",
                    "cpu_percent": per_switch_cpu,
                    "memory_usage_mb": per_switch_ram,
                    "memory_limit_mb": 1024.0,
                    "memory_percent": round((per_switch_ram / 1024.0) * 100.0, 2),
                    "network_rx_bytes": rx_bytes,
                    "network_tx_bytes": tx_bytes,
                    "network_rx_mbps": sw_rx_mbps,
                    "network_tx_mbps": sw_tx_mbps,
                    "packet_drop_count": tx_dropped + rx_dropped,
                    "tcam_entries": tcam_count,
                    "tcam_usage_pct": per_switch_tcam_pct
                })

            existing_hlth = [r for r in health_records if r["node_name"] == sw_name]
            if existing_hlth:
                existing_hlth[0]["tcam_entries"] = tcam_count
                existing_hlth[0]["tcam_usage_pct"] = per_switch_tcam_pct
                existing_hlth[0]["cpu_usage_pct"] = per_switch_cpu
                existing_hlth[0]["ram_used_mb"] = per_switch_ram
                existing_hlth[0]["ram_usage_pct"] = round((per_switch_ram / 1024.0) * 100.0, 2)
            else:
                health_records.append({
                    "timestamp": now_str,
                    "node_name": sw_name,
                    "node_type": "Switch (OVS)",
                    "cpu_usage_pct": per_switch_cpu,
                    "ram_used_mb": per_switch_ram,
                    "ram_limit_mb": 1024.0,
                    "ram_usage_pct": round((per_switch_ram / 1024.0) * 100.0, 2),
                    "tcam_entries": tcam_count,
                    "tcam_usage_pct": per_switch_tcam_pct,
                    "total_tx_bytes": tx_bytes,
                    "total_rx_bytes": rx_bytes,
                    "tx_mbps": sw_tx_mbps,
                    "rx_mbps": sw_rx_mbps,
                    "total_tx_dropped": tx_dropped,
                    "total_rx_dropped": rx_dropped,
                    "total_errors": errors
                })

        return device_records, health_records, port_stats_by_dpid

    # ==========================================================================
    # 3. GIÁM SÁT LIÊN KẾT MẠNG (LINK TELEMETRY CHO GAT / PPO & NGHẼN MẠNG)
    # ==========================================================================
    def collect_link_telemetry(self, active_dpids, port_stats_by_dpid, now_str, dt):
        """
        Tác dụng  : Thu thập dữ liệu viễn trắc chi tiết cho từng đường link mạng.
        Mô tả     : Tính Throughput (Mbps), Capacity (Mbps), Utilization %, Drop delta,
                    Error delta cho toàn bộ liên kết Inter-switch và Access-Host.
        Gọi bởi   : collect_and_save_all().
        Đầu vào   : active_dpids (list[int]) — Danh sách DPID các switch đang hoạt động.
                    port_stats_by_dpid (dict) — Bản đồ thống kê lưu lượng cổng theo switch.
                    now_str (str) — Chuỗi nhãn thời gian thu thập.
                    dt (float) — Khoảng thời gian delta giữa hai chu kỳ (giây).
        Đầu ra    : list[dict] — Danh sách bản ghi viễn trắc liên kết.
        """
        link_records = []

        # 1. Các liên kết Switch <-> Switch từ Topology Graph (kèm dữ liệu Queue tc & eBPF cho 6D edge_attr)
        queue_stats = self.queue_collector.get_queue_stats() if hasattr(self, "queue_collector") else {}
        ebpf_bursts = (
            self.ebpf_manager.get_port_burst_snapshot()
            if getattr(self, "ebpf_manager", None) and self.ebpf_manager.is_active
            else {}
        )
        ipc_pname_map = getattr(self, "_ipc_port_name_map", {})

        for u, v, data in self.topo_graph.edges(data=True):
            src_name = self.format_dpid_name(u)
            dst_name = self.format_dpid_name(v)
            src_port = data.get("out_port", 1)
            dst_port = data.get("in_port", 1)

            link_type, capacity = self.get_link_type_and_capacity(src_name, dst_name)

            # Lấy thống kê cổng xuất tại src_dpid (lọc sentinel OpenFlow 1.3 UINT64_MAX = 2^64-1 lúc teardown)
            _ofp_sentinel = 1 << 63
            p_stat = port_stats_by_dpid.get(u, {}).get(src_port, {})
            raw_tx_bytes = int(p_stat.get("tx_bytes", 0) or 0)
            raw_tx_pkts = int(p_stat.get("tx_packets", 0) or 0)
            raw_tx_drop = int(p_stat.get("tx_dropped", 0) or 0)
            raw_err = int(p_stat.get("errors", 0) or 0)

            cache_key = (u, src_port)
            prev_stat = self.last_port_stats.get(
                cache_key, (time.time() - dt, 0 if raw_tx_bytes >= _ofp_sentinel else raw_tx_bytes,
                            0 if raw_tx_pkts >= _ofp_sentinel else raw_tx_pkts, 0, 0,
                            0 if raw_tx_drop >= _ofp_sentinel else raw_tx_drop,
                            0 if raw_err >= _ofp_sentinel else raw_err)
            )
            cur_tx_bytes = prev_stat[1] if raw_tx_bytes >= _ofp_sentinel else raw_tx_bytes
            prev_tx_pkts = prev_stat[2] if len(prev_stat) > 2 else 0
            cur_tx_pkts = prev_tx_pkts if raw_tx_pkts >= _ofp_sentinel else raw_tx_pkts
            cur_tx_drop = prev_stat[5] if raw_tx_drop >= _ofp_sentinel else raw_tx_drop
            cur_err = prev_stat[6] if raw_err >= _ofp_sentinel else raw_err

            delta_bytes = max(cur_tx_bytes - prev_stat[1], 0)
            delta_pkts = max(cur_tx_pkts - prev_tx_pkts, 0)
            delta_drop = max(cur_tx_drop - prev_stat[5], 0)
            delta_err = max(cur_err - prev_stat[6], 0)

            tx_rate_mbps = round((delta_bytes * 8.0) / (dt * 1e6), 3)
            util_pct = round(min((tx_rate_mbps / max(capacity, 1.0)) * 100.0, 100.0), 2)

            self.last_port_stats[cache_key] = (time.time(), cur_tx_bytes, cur_tx_pkts, 0, 0, cur_tx_drop, cur_err)

            dev_name = ipc_pname_map.get(u, {}).get(src_port) or f"{src_name}-eth{src_port}"
            q_rec = queue_stats.get(dev_name, {})
            backlog_b = float(q_rec.get("backlog_bytes", 0.0) or 0.0)
            q_ecn_total = int(q_rec.get("ecn_marked", 0) or 0)
            q_drops_total = int(q_rec.get("drops", 0) or 0)
            prev_q = self._slow_last_qdisc_state.get(dev_name, (q_ecn_total, q_drops_total))
            ce_delta = max(q_ecn_total - prev_q[0], 0)
            q_drop_delta = max(q_drops_total - prev_q[1], 0)
            self._slow_last_qdisc_state[dev_name] = (q_ecn_total, q_drops_total)

            b_rec = ebpf_bursts.get((u, dev_name))
            if b_rec:
                ce_delta = max(ce_delta, int(b_rec.get("ce_packets", 0) or 0))
                b_rate = float(b_rec.get("rate_mbps", 0.0) or 0.0)
                if b_rate > tx_rate_mbps:
                    util_pct = round(min((b_rate / max(capacity, 1.0)) * 100.0, 100.0), 2)

            link_records.append({
                "timestamp": now_str,
                "src_node": src_name,
                "dst_node": dst_name,
                "src_port": src_port,
                "dst_port": dst_port,
                "link_type": link_type,
                "capacity_mbps": capacity,
                "tx_bytes_delta": delta_bytes,
                "tx_packets_delta": delta_pkts,
                "tx_rate_mbps": tx_rate_mbps,
                "utilization_pct": util_pct,
                "tx_dropped_delta": delta_drop,
                "tx_errors_delta": delta_err,
                "backlog_bytes": backlog_b,
                "qdisc_drops_delta": q_drop_delta,
                "ce_packets_delta": ce_delta,
            })

        # 2. Các liên kết Downlink từ Access Switch xuống Hosts
        for ip, sw_dpid in self.host_switch_map.items():
            if sw_dpid not in active_dpids:
                continue
            sw_name = self.format_dpid_name(sw_dpid)
            host_name = self.ip_to_host_name(ip)
            port_no = self.host_port_map.get(ip, 5)
            link_type = "Core-Inet" if host_name == "inet" else "Access-Host"
            capacity = self.bw_core_inet if host_name == "inet" else self.bw_access_host

            _ofp_sentinel = 1 << 63
            p_stat = port_stats_by_dpid.get(sw_dpid, {}).get(port_no, {})
            raw_tx_bytes = int(p_stat.get("tx_bytes", 0) or 0)
            raw_tx_drop = int(p_stat.get("tx_dropped", 0) or 0)
            raw_err = int(p_stat.get("errors", 0) or 0)

            cache_key = (sw_dpid, port_no)
            prev_stat = self.last_port_stats.get(
                cache_key, (time.time() - dt, 0 if raw_tx_bytes >= _ofp_sentinel else raw_tx_bytes, 0, 0, 0,
                            0 if raw_tx_drop >= _ofp_sentinel else raw_tx_drop,
                            0 if raw_err >= _ofp_sentinel else raw_err)
            )
            cur_tx_bytes = prev_stat[1] if raw_tx_bytes >= _ofp_sentinel else raw_tx_bytes
            cur_tx_drop = prev_stat[5] if raw_tx_drop >= _ofp_sentinel else raw_tx_drop
            cur_err = prev_stat[6] if raw_err >= _ofp_sentinel else raw_err

            delta_bytes = max(cur_tx_bytes - prev_stat[1], 0)
            delta_drop = max(cur_tx_drop - prev_stat[5], 0)
            delta_err = max(cur_err - prev_stat[6], 0)

            tx_rate_mbps = round((delta_bytes * 8.0) / (dt * 1e6), 3)
            util_pct = round(min((tx_rate_mbps / max(capacity, 1.0)) * 100.0, 100.0), 2)
            self.last_port_stats[cache_key] = (time.time(), cur_tx_bytes, 0, 0, 0, cur_tx_drop, cur_err)

            link_records.append({
                "timestamp": now_str,
                "src_node": sw_name,
                "dst_node": host_name,
                "src_port": port_no,
                "dst_port": 1,
                "link_type": link_type,
                "capacity_mbps": capacity,
                "tx_bytes_delta": delta_bytes,
                "tx_rate_mbps": tx_rate_mbps,
                "utilization_pct": util_pct,
                "tx_dropped_delta": delta_drop,
                "tx_errors_delta": delta_err
            })

        return link_records

    # ==========================================================================
    # 4. THU THẬP BỘ ĐẶC TRƯNG LUỒNG (10 FEATURES CHO AI CLASSIFIER)
    # ==========================================================================
    def collect_flow_dataset(self, active_dpids, switch_flows_map, now_str):
        """
        Tác dụng  : Thu thập bộ 10 đặc trưng luồng chuẩn phục vụ AI và lần vết đường đi.
        Mô tả     : Kết hợp luồng hoàn thành từ Kênh Event Push và luồng từ OVS Polling,
                    khử trùng lặp, tính toán 10 features, xác định Locality và lần vết
                    Hop-by-Hop đường đi chi tiết.
        Gọi bởi   : collect_and_save_all().
        Đầu vào   : active_dpids (list[int]) — Danh sách DPID các switch hoạt động.
                    switch_flows_map (dict) — Dữ liệu flow tables của các switch.
                    now_str (str) — Chuỗi nhãn thời gian thu thập.
        Đầu ra    : list[dict] — Danh sách bản ghi luồng hoàn chỉnh đã tính features.
        """
        # 1. Luồng hoàn thành tức thì từ Event-Driven Push (True FCT chuẩn nanosecond)
        pushed_flows = self.biflow_stitcher.drain_committed() if hasattr(self, 'biflow_stitcher') else []

        # 2. Luồng dài hạn từ OVS Polling
        polled_flows = self.extract_biflow_stats(switch_flows_map)

        # Gộp cả 2 nguồn: Lọc trùng lặp tuyệt đối (Deduplication) bằng canonical 5-tuple key, ưu tiên pushed_flows
        seen_keys = set()
        paired_flows = []
        for f in pushed_flows:
            k = (min((f["src_ip"], f["src_port"]), (f["dst_ip"], f["dst_port"])),
                 max((f["src_ip"], f["src_port"]), (f["dst_ip"], f["dst_port"])),
                 f["protocol"])
            seen_keys.add(k)
            paired_flows.append(f)

        for f in polled_flows:
            k = (min((f["src_ip"], f["src_port"]), (f["dst_ip"], f["dst_port"])),
                 max((f["src_ip"], f["src_port"]), (f["dst_ip"], f["dst_port"])),
                 f["protocol"])
            if k not in seen_keys:
                seen_keys.add(k)
                paired_flows.append(f)
        flow_records = []
        eps = 1e-6

        for f in paired_flows:
            src_ip = f["src_ip"]
            dst_ip = f["dst_ip"]
            src_port = f["src_port"]
            dst_port = f["dst_port"]
            proto = f["protocol"]

            dur = f["dur"]
            sbytes = f["sbytes"]
            dbytes = f["dbytes"]
            Spkts = f["Spkts"]
            Dpkts = f["Dpkts"]

            if sbytes == 0 and dbytes == 0:
                continue

            # Chuẩn hóa số gói tin theo giới hạn khung Ethernet vật lý (1514 Bytes)
            # Khắc phục triệt để hiện tượng TSO/GSO gộp siêu khung khiến smeansz > 1518B
            if sbytes > 0:
                Spkts = max(int(Spkts), int(np.ceil(sbytes / 1514.0)))
            else:
                Spkts = 0
            if dbytes > 0:
                Dpkts = max(int(Dpkts), int(np.ceil(dbytes / 1514.0)))
            else:
                Dpkts = 0

            # Tính toán 10 đặc trưng
            Sload = sbytes / max(dur, eps)
            Dload = dbytes / max(dur, eps)
            smeansz = sbytes / max(Spkts, 1)
            dmeansz = dbytes / max(Dpkts, 1)
            Ratio = sbytes / (dbytes + eps)

            # Đặc trưng mở rộng
            pkt_rate = (Spkts + Dpkts) / max(dur, eps)
            byte_rate = (sbytes + dbytes) / max(dur, eps)

            # Lần vết toàn bộ lộ trình cụ thể Hop-by-Hop
            hop_count, path_str = self.trace_full_path(src_ip, dst_ip, switch_flows_map)

            # Xác định phân vùng phụ tải Locality (Tự thích ứng theo cấu hình Cụm)
            src_name = self.ip_to_host_name(src_ip)
            dst_name = self.ip_to_host_name(dst_ip)
            if src_ip == self.inet_ip or dst_ip == self.inet_ip:
                locality = "Extra-DC"
            elif self.host_switch_map.get(src_ip) == self.host_switch_map.get(dst_ip):
                locality = "Intra-Rack"
            elif self.is_clustered:
                src_rack = self.host_switch_map.get(src_ip, 0)
                dst_rack = self.host_switch_map.get(dst_ip, 0)
                if self.get_cluster_by_rack(src_rack) == self.get_cluster_by_rack(dst_rack):
                    locality = "Intra-Cluster"
                else:
                    locality = "Intra-DC"
            else:
                locality = "Extra-Rack"

            flow_instance_id = f.get("flow_instance_id") or f"flow_{min(src_ip, dst_ip)}_{min(src_port, dst_port)}_{max(src_ip, dst_ip)}_{max(src_port, dst_port)}_{proto}_{int(time.time()*1000)}"

            # Bảo toàn tính nguyên bản dữ liệu viễn trắc thô (Raw Telemetry Immutability):
            # Tầng thu thập viễn trắc thô giữ nguyên vẹn label = -1 (Unlabeled).
            # Việc gán nhãn Ground-Truth (Voi/Chuột) được thực hiện ở Giai đoạn Chuẩn hóa Dữ liệu (WP09).
            is_elephant = -1

            t_epoch_ms = int(f.get("timestamp_epoch_ms") or (time.time() * 1000))
            t_str = f.get("timestamp_str") or datetime.fromtimestamp(t_epoch_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S.%f")
            start_time_epoch = float(f.get("start_time_epoch") or f.get("t_birth") or max(0.0, t_epoch_ms / 1000.0 - dur))

            flow_records.append({
                "timestamp": t_str,
                "flow_instance_id": flow_instance_id,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": src_port,
                "dst_port": dst_port,
                "protocol": proto,
                "dur": round(dur, 4),
                "sbytes": sbytes,
                "dbytes": dbytes,
                "Spkts": Spkts,
                "Dpkts": Dpkts,
                "Sload": round(Sload, 2),
                "Dload": round(Dload, 2),
                "smeansz": round(smeansz, 2),
                "dmeansz": round(dmeansz, 2),
                "Ratio": round(Ratio, 4),
                "hop_count": hop_count,
                "path": path_str,
                "label": is_elephant,
                "src_host": src_name,
                "dst_host": dst_name,
                "locality": locality,
                "pkt_rate": round(pkt_rate, 2),
                "byte_rate": round(byte_rate, 2),
                "timestamp_epoch_ms": t_epoch_ms,
                "record_source": f.get("record_source", "polling_snapshot"),
                "duration_source": f.get("duration_source", "polling_elapsed"),
                "is_completed": f.get("is_completed", 0),
                "start_time_epoch": round(start_time_epoch, 6)
            })

        # Sắp xếp đơn điệu tuyệt đối theo timestamp_epoch_ms (triệt tiêu 100% hiện tượng out-of-order)
        flow_records.sort(key=lambda r: r["timestamp_epoch_ms"])
        return flow_records

    # ==========================================================================
    # 5. TÍNH TOÁN CÁC CHỈ SỐ KPI ĐÁNH GIÁ HIỆU NĂNG & BENCHMARK
    # ==========================================================================
    def compute_and_save_kpis(self, flow_records, link_records, health_records, now_str):
        """
        Tác dụng  : Tính toán các chỉ số KPI đánh giá hiệu năng mạng toàn diện.
        Mô tả     : Tính tổng thông lượng mạng, mức chiếm dụng đường cắt ngang Core-Agg,
                    tỷ lệ mất gói toàn mạng, chỉ số công bằng Jain's Fairness Index,
                    độ lệch chuẩn tải và thời gian hoàn thành luồng chuột (Mice FCT).
        Gọi bởi   : collect_and_save_all().
        Đầu vào   : flow_records (list[dict]) — Danh sách bản ghi luồng trong chu kỳ.
                    link_records (list[dict]) — Danh sách bản ghi liên kết trong chu kỳ.
                    health_records (list[dict]) — Danh sách bản ghi sức khỏe hệ thống.
                    now_str (str) — Chuỗi nhãn thời gian chu kỳ.
        Đầu ra    : dict — Từ điển chứa các chỉ số KPI đánh giá mạng.
        """
        active_flows_count = len(flow_records)
        min_dur_th = float(getattr(self, "min_elephant_dur_sec", 0.020) or 0.020)
        if self.s_threshold_bytes is None or self.s_threshold_bytes <= 0:
            active_elephant = 0
            active_mice = 0
            mice_durs = [f["dur"] for f in flow_records]
        else:
            active_elephant = sum(1 for f in flow_records if max(int(f.get("sbytes", 0)), int(f.get("dbytes", 0))) >= self.s_threshold_bytes and float(f.get("dur", 0.0)) > min_dur_th)
            active_mice = sum(1 for f in flow_records if max(int(f.get("sbytes", 0)), int(f.get("dbytes", 0))) < self.s_threshold_bytes or float(f.get("dur", 0.0)) <= min_dur_th)
            mice_durs = [f["dur"] for f in flow_records if max(int(f.get("sbytes", 0)), int(f.get("dbytes", 0))) < self.s_threshold_bytes or float(f.get("dur", 0.0)) <= min_dur_th]

        # 1. Tổng thông lượng mạng (Mbps): Đo chuẩn PortStats tại chặng biên xuống host (KHÔNG dùng fallback flow burst gây đỉnh ảo)
        host_links = [l for l in link_records if l["link_type"] in ["Access-Host", "Core-Inet"]]
        link_throughput = round(sum(float(l.get("tx_rate_mbps", 0.0) or 0.0) for l in host_links), 2) if host_links else 0.0
        total_throughput = link_throughput

        # 2. Mức độ chiếm dụng đường cắt ngang (Core-Agg bisection links)
        core_agg_links = [l for l in link_records if l["link_type"] == "Core-Agg"]
        if core_agg_links:
            core_agg_utils = [float(l.get("utilization_pct", 0.0) or 0.0) for l in core_agg_links]
            bisection_util = round(float(np.mean(core_agg_utils)), 2)

            # 3. Chỉ số công bằng Jain's Fairness Index trên toàn bộ Core-Agg & riêng các link đang có tải (> 1%)
            # J = (sum(u_i))^2 / (n * sum(u_i^2))
            sum_u = sum(core_agg_utils)
            sum_u_sq = sum(u ** 2 for u in core_agg_utils)
            n_links = len(core_agg_utils)
            if sum_u_sq > 0 and n_links > 0:
                jains_idx = round(float((sum_u ** 2) / (n_links * sum_u_sq)), 4)
            else:
                jains_idx = 1.0  # Hoàn toàn công bằng khi mạng đang rỗi

            active_core_agg_utils = [u for u in core_agg_utils if u > 1.0]
            if active_core_agg_utils:
                sum_au = sum(active_core_agg_utils)
                sum_au_sq = sum(u ** 2 for u in active_core_agg_utils)
                jains_active_core_agg = round(
                    float((sum_au ** 2) / (len(active_core_agg_utils) * sum_au_sq)), 4
                ) if sum_au_sq > 0 else 1.0
            else:
                jains_active_core_agg = 1.0

            link_std = round(float(np.std(core_agg_utils)), 2)
        else:
            bisection_util = 0.0
            jains_idx = 1.0
            jains_active_core_agg = 1.0
            link_std = 0.0

        # 4. Tỷ lệ rớt gói toàn mạng (Overall Packet Loss Rate %): tính đủ cả tx_dropped_delta + qdisc_drops_delta trên tx_packets_delta thực
        total_drops = int(sum(
            int(l.get("tx_dropped_delta", 0) or 0) + int(l.get("qdisc_drops_delta", 0) or 0)
            for l in link_records
        ))
        total_pkts_sent = int(sum(int(l.get("tx_packets_delta", 0) or 0) for l in link_records))
        if total_pkts_sent <= 0:
            total_bytes_sent = sum(int(l.get("tx_bytes_delta", 0) or 0) for l in link_records)
            total_pkts_sent = int(total_bytes_sent / 1000.0) if total_bytes_sent > 0 else 0
        if (total_pkts_sent + total_drops) > 0:
            loss_rate_pct = round((total_drops / float(total_pkts_sent + total_drops)) * 100.0, 4)
        else:
            loss_rate_pct = 0.0

        # 5. Số chặng trung bình & Thời gian hoàn thành luồng chuột (Mice FCT indicator)
        avg_hop = round(float(np.mean([f["hop_count"] for f in flow_records])), 2) if flow_records else 0.0
        avg_mice_dur = round(float(np.mean(mice_durs)), 4) if mice_durs else 0.0

        kpi_rec = {
            "timestamp": now_str,
            "active_flows_count": active_flows_count,
            "active_elephant_flows": active_elephant if (self.s_threshold_bytes and self.s_threshold_bytes > 0) else "N/A",
            "active_mice_flows": active_mice if (self.s_threshold_bytes and self.s_threshold_bytes > 0) else "N/A",
            "total_network_throughput_mbps": total_throughput,
            "bisection_utilization_pct": bisection_util,
            "overall_packet_loss_rate_pct": loss_rate_pct,
            "total_network_drops": total_drops,
            "jains_fairness_index": jains_idx,
            "jains_active_core_agg": jains_active_core_agg,
            "link_util_std_dev": link_std,
            "avg_hop_count": avg_hop,
            "avg_mice_duration_sec": avg_mice_dur
        }
        return kpi_rec

    def _print_dashboard(self, now_str, flow_records, device_records, link_records, kpi_record):
        """
        Tác dụng  : In bảng điều khiển (dashboard) trạng thái định kỳ ra màn hình Terminal.
        Mô tả     : Hiển thị tóm tắt trực quan số lượng luồng (Voi/Chuột), tổng throughput,
                    mức độ chiếm dụng Core-Agg, chỉ số Jain's Fairness và số gói rớt.
        Gọi bởi   : collect_and_save_all().
        Đầu vào   : now_str (str) — Chuỗi thời gian hiện tại.
                    flow_records (list[dict]) — Tập bản ghi luồng.
                    device_records (list[dict]) — Tập bản ghi thiết bị.
                    link_records (list[dict]) — Tập bản ghi liên kết.
                    kpi_record (dict) — Bản ghi KPI tổng hợp.
        Đầu ra    : None.
        """
        time_str = now_str.split(" ")[1] if " " in now_str else now_str
        n_flows = len(flow_records)
        n_eleph = kpi_record.get("active_elephant_flows", 0) if kpi_record else 0
        n_mice = kpi_record.get("active_mice_flows", 0) if kpi_record else 0
        n_nodes = len(device_records)
        thru = kpi_record.get("total_network_throughput_mbps", 0.0) if kpi_record else 0.0
        core_util = kpi_record.get("bisection_utilization_pct", 0.0) if kpi_record else 0.0
        jains = kpi_record.get("jains_fairness_index", 1.0) if kpi_record else 1.0
        drops = kpi_record.get("total_network_drops", 0) if kpi_record else 0

        if self.s_threshold_bytes is None or self.s_threshold_bytes <= 0:
            type_str = "Unlabeled"
        else:
            type_str = f"Voi: {n_eleph:2d}, Chuột: {n_mice:2d}"

        print(f"[{time_str}] [Telemetry Poller] Flows: {n_flows:3d} ({type_str}) | Throughput: {thru:6.2f} Mbps | Core-Agg: {core_util:5.1f}% (Jain's: {jains:.3f}) | Nodes: {n_nodes:2d} | Drops: {drops}")

    # ==========================================================================
    # 6. VÒNG LẶP CHÍNH THU THẬP VÀ GHI DỮ LIỆU ĐỒNG THỜI
    # ==========================================================================
    def _on_ipc_port_stats(self, evt: dict):
        """Nhận trực tiếp PORT_STATS_SNAPSHOT từ ZeroMQ :6654 (100ms), cập nhật RAM O(1)."""
        dpid = int(evt.get("dpid", 0) or 0)
        ports = evt.get("ports") or []
        if dpid <= 0 or not ports:
            return
        self._ipc_port_stats[dpid] = ports
        self._ipc_port_stats_ts = float(evt.get("timestamp") or time.time())
        name_map = self._ipc_port_name_map.setdefault(dpid, {})
        for p in ports:
            p_no = int(p.get("port_no", 0) or 0)
            p_name = str(p.get("port_name", "") or "")
            if p_no > 0 and p_name:
                name_map[p_no] = p_name

    def _on_ipc_port_status(self, evt: dict):
        """Nhận sự kiện nóng đứt/nối cổng ở 0ms và đánh thức ngay FastGraphSynthesizerThread với urgent=True."""
        dpid = int(evt.get("dpid", 0) or 0)
        p_no = int(evt.get("port_no", 0) or 0)
        p_name = str(evt.get("port_name", "") or "")
        is_up = bool(evt.get("is_up", True))
        if dpid > 0 and p_no > 0:
            if p_name:
                self._ipc_port_name_map.setdefault(dpid, {})[p_no] = p_name
            if is_up:
                self._ipc_down_ports.discard((dpid, p_no))
            else:
                self._ipc_down_ports.add((dpid, p_no))
        self._graph_urgent_pending = True
        if hasattr(self, "_graph_wakeup_evt"):
            self._graph_wakeup_evt.set()

    def _on_ipc_link_topo(self, evt: dict):
        """Đánh thức tổng hợp lại đồ thị tức thời khi có EventLinkAdd/EventLinkDelete."""
        self._graph_urgent_pending = True
        if hasattr(self, "_graph_wakeup_evt"):
            self._graph_wakeup_evt.set()

    def _synthesize_fast_graph_once(
        self,
        force_urgent: bool = False,
        now_override: float = None,
        proc_counters_override: dict = None,
        q_stats_override: dict = None,
    ):
        """
        Hợp nhất viễn trắc không-fork (/proc/net/dev TX + AF_NETLINK qdisc + 0ms PortStatus)
        với bộ chuẩn hóa bất biến theo dt (Time-Aware Asymmetric EMA, Sliding Window 100ms
        cho ecn_norm/drop_norm, Peak-Hold queue_norm) và Change-Triggered ZMQ PUB :5556.
        """
        if getattr(self, "ai_bridge", None) is None:
            return
        edges = list(self.topo_graph.edges(data=True))
        if not edges:
            return

        if proc_counters_override is not None:
            proc_counters = proc_counters_override
        elif getattr(self, "fast_graph_use_proc_net_dev", False) and getattr(self, "_proc_net_dev_collector", None) is not None:
            proc_counters = self._proc_net_dev_collector.read_port_counters()
        else:
            proc_counters = {}

        if not self._ipc_port_stats and not proc_counters:
            return

        now = float(now_override) if now_override is not None else time.time()
        port_idx = {}
        for dpid, p_list in list(self._ipc_port_stats.items()):
            port_idx[dpid] = {int(p.get("port_no", 0)): p for p in p_list}

        if q_stats_override is not None:
            q_stats = q_stats_override
        else:
            q_stats = self.queue_collector.get_queue_stats() if hasattr(self, "queue_collector") else {}

        fast_enabled = bool(getattr(self, "fast_graph_enabled", True))
        tau_attack = float(getattr(self, "ema_tau_attack_sec", 0.08))
        tau_decay = float(getattr(self, "ema_tau_decay_sec", 0.14))
        win_sec = float(getattr(self, "ecn_drop_window_sec", 0.10))
        min_pkts_denom = int(getattr(self, "ecn_min_pkts_denom", 8))
        q_hold_decay = float(getattr(self, "queue_peak_hold_decay", 0.50))
        util_pub_th = float(getattr(self, "pub_change_util_thresh", 0.04))
        q_pub_th = float(getattr(self, "pub_change_queue_thresh", 0.04))
        heartbeat_sec = float(getattr(self, "pub_heartbeat_sec", 0.10))

        edge_win_map = getattr(self, "_fast_edge_win", None)
        if edge_win_map is None:
            self._fast_edge_win = {}
            edge_win_map = self._fast_edge_win
        prev_q_map = getattr(self, "_fast_prev_queue_norm", None)
        if prev_q_map is None:
            self._fast_prev_queue_norm = {}
            prev_q_map = self._fast_prev_queue_norm
        last_pub_map = getattr(self, "_last_pub_edge_state", None)
        if last_pub_map is None:
            self._last_pub_edge_state = {}
            last_pub_map = self._last_pub_edge_state

        fast_links = []
        wcmp_port_scores = {}
        cur_pub_snapshot = {}
        has_significant_change = False
        q_scale = max(float(getattr(self.ai_bridge, "ecn_k_bytes", 30000.0)) * 2.5, 1.0)

        for u, v, data in edges:
            src_name = self.format_dpid_name(u)
            dst_name = self.format_dpid_name(v)
            src_port = int(data.get("out_port", 1))
            dst_port = int(data.get("in_port", 1))
            link_type, capacity = self.get_link_type_and_capacity(src_name, dst_name)

            if (u, src_port) in self._ipc_down_ports or (v, dst_port) in self._ipc_down_ports:
                fast_links.append({
                    "src_node": src_name,
                    "dst_node": dst_name,
                    "link_type": link_type,
                    "capacity_mbps": 0.0,
                    "utilization_pct": 100.0,
                    "tx_dropped_delta": 100.0,
                    "drop_norm": 1.0,
                    "tx_errors_delta": 0.0,
                    "queue_norm": 1.0,
                    "ecn_norm": 1.0,
                })
                wcmp_port_scores.setdefault(str(int(u)), {})[str(int(src_port))] = 0.001
                cur_pub_snapshot[(u, v)] = (1.0, 1.0, True)
                prev_pub = last_pub_map.get((u, v))
                if prev_pub is None or not prev_pub[2]:
                    has_significant_change = True
                continue

            p_stat = port_idx.get(u, {}).get(src_port, {})
            dev_name = str(
                p_stat.get("port_name")
                or self._ipc_port_name_map.get(u, {}).get(src_port)
                or f"{src_name}-eth{src_port}"
            )

            # Ưu tiên bộ đếm TX trực tiếp từ /proc/net/dev (Zero-Fork, khớp 1-1 chiều egress qdisc)
            proc_rec = proc_counters.get(dev_name)
            if proc_rec is not None:
                from_proc = True
                cur_b = int(proc_rec.get("tx_bytes", 0))
                cur_p = int(proc_rec.get("tx_packets", 0))
                cur_d = int(proc_rec.get("tx_dropped", 0))
                cur_e = int(proc_rec.get("tx_errors", 0)) + int(proc_rec.get("rx_errors", 0))
            else:
                from_proc = False
                cur_b = int(p_stat.get("tx_bytes", 0))
                cur_p = int(p_stat.get("tx_packets", 0))
                cur_d = int(p_stat.get("tx_dropped", 0))
                cur_e = int(p_stat.get("tx_errors", 0)) + int(p_stat.get("rx_errors", 0))

            prev = self._fast_last_port_counters.get((u, src_port))
            dt_for_ema = 0.0
            if prev is None:
                self._fast_last_port_counters[(u, src_port)] = (now, cur_b, cur_p, cur_d, cur_e)
                util_inst = float(self._fast_ema_util.get((u, v), 0.0))
                d_pkts, d_drop, d_err = 0, 0, 0
            else:
                dt_raw = now - prev[0]
                if (not from_proc) and cur_b == prev[1] and cur_p == prev[2] and dt_raw < 0.08:
                    # Đánh thức sớm giữa chu kỳ khi snapshot ZMQ :6654 chưa sang kỳ mới
                    util_inst = float(self._fast_ema_util.get((u, v), 0.0))
                    d_pkts, d_drop, d_err = 0, 0, 0
                elif from_proc and dt_raw < 0.005:
                    # Đánh thức quá sát (< 5ms) từ event wakeup -> tránh chia cho dt quá nhỏ gây gai nhiễu
                    util_inst = float(self._fast_ema_util.get((u, v), 0.0))
                    d_pkts, d_drop, d_err = 0, 0, 0
                else:
                    dt_f = max(dt_raw, 0.005 if from_proc else 0.02)
                    dt_for_ema = dt_f
                    d_bytes = max(cur_b - prev[1], 0)
                    d_pkts = max(cur_p - prev[2], 0)
                    d_drop = max(cur_d - prev[3], 0)
                    d_err = max(cur_e - prev[4], 0)
                    self._fast_last_port_counters[(u, src_port)] = (now, cur_b, cur_p, cur_d, cur_e)
                    rate_mbps = (d_bytes * 8.0) / (dt_f * 1e6)
                    util_inst = min(max(rate_mbps / max(capacity, 1.0), 0.0), 1.0)

            # [FIX 2.4] Không bơm xung XDP Ingress (RX) đè lên util_smooth TX để tránh lệch chiều & nhiễu thô.
            # eBPF chỉ đóng vai trò đánh thức vòng tổng hợp đọc lại bộ đếm Netlink + /proc/net/dev mới nhất.
            prev_ema = float(self._fast_ema_util.get((u, v), util_inst))
            if fast_enabled:
                if dt_for_ema > 0.0:
                    tau = tau_attack if util_inst >= prev_ema else tau_decay
                    alpha_dt = 1.0 - math.exp(-dt_for_ema / max(tau, 1e-3))
                    util_smooth = alpha_dt * util_inst + (1.0 - alpha_dt) * prev_ema
                else:
                    util_smooth = prev_ema
            else:
                util_smooth = 0.50 * util_inst + 0.50 * prev_ema
            self._fast_ema_util[(u, v)] = util_smooth

            q_rec = q_stats.get(dev_name, {})
            backlog_b = float(q_rec.get("backlog_bytes", 0.0) or 0.0)
            q_ecn_total = int(q_rec.get("ecn_marked", 0) or 0)
            q_drops_total = int(q_rec.get("drops", 0) or 0)
            prev_q = self._fast_last_qdisc_state.get(dev_name, (q_ecn_total, q_drops_total))
            ce_delta = max(q_ecn_total - prev_q[0], 0)
            q_drop_delta = max(q_drops_total - prev_q[1], 0)
            self._fast_last_qdisc_state[dev_name] = (q_ecn_total, q_drops_total)

            # Chuẩn hóa bất biến theo dt:
            # 1) Peak-Hold queue_norm (chống bỏ sót gai microburst giữa các nhịp 25-50ms)
            q_inst = min(max(backlog_b / q_scale, 0.0), 1.0)
            if fast_enabled:
                prev_qn = float(prev_q_map.get((u, v), 0.0))
                queue_norm = max(q_inst, q_hold_decay * prev_qn)
                prev_q_map[(u, v)] = queue_norm
            else:
                queue_norm = q_inst

            # 2) Sliding Window 100ms cho ecn_norm & drop_norm (bảo toàn 100% phân phối huấn luyện 100ms)
            if fast_enabled:
                win = edge_win_map.setdefault((u, v), deque())
                win.append((now, int(d_pkts), int(ce_delta), int(d_drop) + int(q_drop_delta)))
                win_cutoff = now - win_sec + 1e-6
                while len(win) > 1 and win[0][0] <= win_cutoff:
                    win.popleft()
                sum_pkts = sum(m[1] for m in win)
                sum_ce = sum(m[2] for m in win)
                sum_drop = sum(m[3] for m in win)
                ecn_norm = min(max(float(sum_ce) / (max(sum_pkts, min_pkts_denom) * 0.20), 0.0), 1.0)
                drop_norm = min(max(float(sum_drop) / 100.0, 0.0), 1.0)
            else:
                ecn_norm = min(max(float(ce_delta) / (max(d_pkts, 1) * 0.20), 0.0), 1.0)
                drop_norm = min(max((float(d_drop) + float(q_drop_delta)) / 100.0, 0.0), 1.0)

            fast_links.append({
                "src_node": src_name,
                "dst_node": dst_name,
                "link_type": link_type,
                "capacity_mbps": capacity,
                "utilization_pct": round(util_smooth * 100.0, 2),
                "tx_dropped_delta": float(d_drop),
                "qdisc_drops_delta": float(q_drop_delta),
                "drop_norm": round(drop_norm, 4),
                "tx_errors_delta": float(d_err),
                "backlog_bytes": backlog_b,
                "queue_norm": round(queue_norm, 4),
                "ce_packets_delta": float(ce_delta),
                "tx_packets_delta": float(max(d_pkts, 1)),
                "ecn_norm": round(ecn_norm, 4),
            })

            # Kiểm tra điều kiện Change-Triggered ZMQ PUB :5556
            cur_pub_snapshot[(u, v)] = (util_smooth, queue_norm, False)
            prev_pub = last_pub_map.get((u, v))
            if (
                prev_pub is None
                or prev_pub[2]
                or abs(util_smooth - prev_pub[0]) >= util_pub_th
                or abs(queue_norm - prev_pub[1]) >= q_pub_th
                or ce_delta > 0
                or d_drop > 0
                or q_drop_delta > 0
            ):
                has_significant_change = True

            # Tính điểm sức khỏe cổng uplink phục vụ WCMP động cho Mice Group Table (hằng số cản 0.01 tăng độ nhạy dải tải thấp)
            cong_cost = util_smooth + 0.35 * queue_norm + 0.25 * ecn_norm + 2.0 * drop_norm
            wcmp_port_scores.setdefault(str(int(u)), {})[str(int(src_port))] = round(1.0 / max(0.01, 0.01 + cong_cost), 4)

        if fast_links:
            is_urgent = bool(force_urgent or getattr(self, "_graph_urgent_pending", False))
            self._graph_urgent_pending = False
            last_pub_ts = float(getattr(self, "_last_graph_pub_sent_ts", 0.0))
            heartbeat_due = (now - last_pub_ts) >= (heartbeat_sec - 1e-6)
            should_publish_pub = (not fast_enabled) or is_urgent or has_significant_change or heartbeat_due

            self.ai_bridge.update_graph_state(
                fast_links,
                list(self._cached_health_records),
                publish_pub=should_publish_pub,
                urgent=is_urgent,
            )
            if should_publish_pub:
                self._last_pub_edge_state = cur_pub_snapshot
                self._last_graph_pub_sent_ts = now
            self._last_fast_graph_ts = now

            # Cập nhật WCMP Mice Group Table định kỳ mỗi 3.0s (tránh invalidation kernel megaflow quá dày)
            if wcmp_port_scores and (now - getattr(self, "_last_wcmp_push_ts", 0.0)) >= 3.0:
                self._last_wcmp_push_ts = now
                self.ai_bridge.send_wcmp_weights(wcmp_port_scores)

    def _fast_graph_synthesizer_loop(self):
        """Luồng tổng hợp đồ thị 6D tốc độ cao (25-50ms định kỳ hoặc thức dậy ở 0ms khi có Event)."""
        while getattr(self, "_fast_graph_running", True):
            poll_sec = float(getattr(self, "fast_graph_poll_sec", 0.05))
            self._graph_wakeup_evt.wait(timeout=poll_sec)
            self._graph_wakeup_evt.clear()
            try:
                self._synthesize_fast_graph_once()
            except Exception:
                pass

    def collect_and_save_all(self):
        """
        Tác dụng  : Điều phối chu kỳ thu thập viễn trắc và lưu trữ dữ liệu đồng thời.
        Mô tả     : Kích hoạt truy vấn song song port/flow stats, thu thập telemetry
                    thiết bị, cập nhật topo, đo đạc liên kết, trích xuất dataset luồng,
                    tính KPI, ghi vào các file CSV và in dashboard thời gian thực.
        Gọi bởi   : main() trong vòng lặp chính.
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        cur_time = time.time()
        dt = max(cur_time - self.last_time, 0.001)
        self.last_time = cur_time
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

        # Reset bộ nhớ đệm Group Table cho chu kỳ mới (chống bão HTTP khi dò vết luồng)
        self._cycle_group_desc = {}
        self._cycle_group_stats = {}

        active_dpids = self.get_active_switches()
        if not active_dpids:
            return

        # 1. Thu thập song song Port Stats và Flow Stats của toàn bộ active switches (Zero-Stall, Multi-threaded)
        raw_port_stats_map = {}
        switch_flows_map = {}
        max_workers = min(len(active_dpids), 16)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = executor.map(self._fetch_single_switch_telemetry, active_dpids)
            for dpid, p_stats, f_stats in results:
                raw_port_stats_map[dpid] = p_stats
                switch_flows_map[dpid] = f_stats

        # 2. Thu thập Telemetry Thiết bị (Host Containers & Switches)
        device_records, health_records, port_stats_by_dpid = self.collect_device_telemetry(
            active_dpids, now_str, dt, raw_port_stats_map=raw_port_stats_map, switch_flows_map=switch_flows_map
        )
        self._cached_health_records = list(health_records)
        if device_records:
            pd.DataFrame(device_records).to_csv(self.device_csv, mode="a", header=False, index=False)
        if health_records:
            pd.DataFrame(health_records).to_csv(self.health_csv, mode="a", header=False, index=False)

        # 3. Cập nhật đồ thị liên kết topo
        self.update_topology_graph()

        # 4. Thu thập Telemetry Liên kết (Throughput, Utilization %, Drops, Queue/ECN)
        link_records = self.collect_link_telemetry(active_dpids, port_stats_by_dpid, now_str, dt)
        if link_records:
            pd.DataFrame(link_records).reindex(columns=LINK_CSV_HEADERS, fill_value=0).to_csv(
                self.link_csv, mode="a", header=False, index=False
            )

        # Fallback: chỉ cập nhật ma trận đồ thị G_t ở vòng chậm nếu FastGraphSynthesizer chưa chạy trong 0.25s qua
        if getattr(self, "ai_bridge", None) is not None and (time.time() - getattr(self, "_last_fast_graph_ts", 0.0)) > 0.25:
            self.ai_bridge.update_graph_state(link_records, health_records)

        # 5. Ghép cặp Bi-flow & Lần vết đường đi Hop-by-Hop (10 Features cho AI Classifier)
        flow_records = self.collect_flow_dataset(active_dpids, switch_flows_map, now_str)
        if flow_records:
            df_flow = pd.DataFrame(flow_records).reindex(columns=FLOW_CSV_HEADERS)
            df_flow.to_csv(self.flow_csv, mode="a", header=False, index=False)

            # Ghi nhận các luồng hoàn tất vào completed_flows_dataset.csv (chỉ khi có luồng hoàn tất thực sự)
            completed_records = [r for r in flow_records if r.get("is_completed", 0) == 1]
            if completed_records:
                pd.DataFrame(completed_records).reindex(columns=FLOW_CSV_HEADERS).to_csv(self.completed_flow_csv, mode="a", header=False, index=False)

        # 5b. Xuất Dataset huấn luyện AI Classifier (Đặc trưng 8ms + Nhãn Ground-Truth sau khi luồng kết thúc)
        early_labeled_recs = self.biflow_stitcher.drain_early_labeled() if hasattr(self, 'biflow_stitcher') else []
        if early_labeled_recs:
            for r in early_labeled_recs:
                s_ip = r.get("src_ip", "")
                d_ip = r.get("dst_ip", "")
                hop_count, path_str = self.trace_full_path(s_ip, d_ip, switch_flows_map)
                r["hop_count"] = hop_count
                r["path"] = path_str
                r["src_host"] = self.ip_to_host_name(s_ip)
                r["dst_host"] = self.ip_to_host_name(d_ip)
                if s_ip == self.inet_ip or d_ip == self.inet_ip:
                    loc = "Extra-DC"
                elif self.host_switch_map.get(s_ip) == self.host_switch_map.get(d_ip):
                    loc = "Intra-Rack"
                elif getattr(self, 'is_clustered', False):
                    src_rack = self.host_switch_map.get(s_ip, 0)
                    dst_rack = self.host_switch_map.get(d_ip, 0)
                    if self.get_cluster_by_rack(src_rack) == self.get_cluster_by_rack(dst_rack):
                        loc = "Intra-Cluster"
                    else:
                        loc = "Intra-DC"
                else:
                    loc = "Extra-Rack"
                r["locality"] = loc
            pd.DataFrame(early_labeled_recs).reindex(columns=EARLY_LABELED_CSV_HEADERS).to_csv(self.early_labeled_csv, mode="a", header=False, index=False)

        # 6. Tính toán và lưu trữ các chỉ số KPI Đánh giá Toàn mạng (Evaluation Benchmarks)
        kpi_record = self.compute_and_save_kpis(flow_records, link_records, health_records, now_str)
        if kpi_record:
            pd.DataFrame([kpi_record]).to_csv(self.kpi_csv, mode="a", header=False, index=False)

        # 7. In Dashboard trạng thái thời gian thực ra màn hình
        self._print_dashboard(now_str, flow_records, device_records, link_records, kpi_record)


def main():
    """
    Tác dụng  : Điểm khởi nhập (Entry Point) của tiến trình Management Plane.
    Mô tả     : Khởi tạo ComprehensiveManagementPlane, in biểu ngữ cấu hình,
                thực thi vòng lặp vô tận theo chu kỳ POLL_INTERVAL_SEC và xử lý
                giải phóng tài nguyên an toàn khi dừng tiến trình.
    Gọi bởi   : Khối thực thi `if __name__ == "__main__":`.
    Đầu vào   : Không có.
    Đầu ra    : None.
    """
    collector = ComprehensiveManagementPlane(RYU_REST_URL)
    print("\n" + "=" * 80)
    print("[*] TẦNG QUẢN TRỊ & TELEMETRY TOÀN DIỆN (COMPREHENSIVE MANAGEMENT PLANE - v3)")
    print(f"    - Cổng Ryu REST API : {RYU_REST_URL}")
    print(f"    - Chu kỳ Polling    : {POLL_INTERVAL_SEC} giây")
    print(f"    - 1. Dataset AI     : {collector.flow_csv} (10 Features + Hop-by-Hop + Locality)")
    print(f"    - 1b. Luồng Hoàn tất: {collector.completed_flow_csv} (Completed Flows SSoT)")
    print(f"    - 1c. Dataset AI 8ms: {collector.early_labeled_csv} (Early 8ms Features + Ground-Truth Labeled)")
    print(f"    - 2. Giám sát Node  : {collector.device_csv} (CPU %, RAM MB, Net IO)")
    print(f"    - 3. Giám sát Link  : {collector.link_csv} (Throughput Mbps, Utilization %, Drops)")
    print(f"    - 4. Benchmark KPIs : {collector.kpi_csv} (Total Throughput, Jain's Fairness, Loss %)")
    print(f"    - 5. Giám sát Hàng đợi: {collector.queue_csv} (Queue Depth & ECN Backlog)")
    ebpf_status = collector.ebpf_manager.active_tier if collector.ebpf_manager else "Disabled (No eBPF module)"
    print(f"    - 6. eBPF Engine    : {ebpf_status}")
    telemetry_bus_mode = "ZeroMQ PULL (tcp://127.0.0.1:6654)" if zmq is not None else "TCP Socket Fallback (127.0.0.1:6654)"
    print(f"    - 7. Telemetry Bus  : {telemetry_bus_mode} [Active]")
    ai_bridge_status = (
        f"Active ({collector.ai_server_endpoint} -> Ryu Steer :{collector.ryu_steer_ipc_port})"
        if getattr(collector, "ai_bridge", None) is not None
        else "Standby / Disabled (Dataset Collection Mode - enable=false)"
    )
    print(f"    - 8. AI ZMQ Bridge  : {ai_bridge_status}")
    print("=" * 80 + "\n")

    try:
        while True:
            cycle_start = time.time()
            try:
                collector.collect_and_save_all()
            except Exception as e:
                # [CHANGED] Bắt toàn cục ngoại lệ chu kỳ để đảm bảo tiến trình Management Plane luôn sống bền vững
                print(f"[!] Lỗi trong chu kỳ thu thập Telemetry: {e}")
                traceback.print_exc()
            elapsed = time.time() - cycle_start
            sleep_time = max(0.05, POLL_INTERVAL_SEC - elapsed)
            time.sleep(sleep_time)
    except KeyboardInterrupt:
        # [CHANGED] Giải phóng tài nguyên session, threads và eBPF an toàn khi người dùng dừng bằng Ctrl+C
        collector._fast_graph_running = False
        if hasattr(collector, "_graph_wakeup_evt"):
            collector._graph_wakeup_evt.set()
        if hasattr(collector, 'session'):
            collector.session.close()
        if collector.ebpf_manager:
            collector.ebpf_manager.cleanup()
        if hasattr(collector, 'docker_collector'):
            collector.docker_collector.stop()
        if hasattr(collector, 'queue_collector'):
            collector.queue_collector.stop()
        if hasattr(collector, 'ipc_client'):
            collector.ipc_client.stop()
        if getattr(collector, 'ai_bridge', None) is not None:
            collector.ai_bridge.stop()
        print("\n[+] Đã dừng tầng Management Plane và giải phóng eBPF/Docker/Queue/IPC/AI-Bridge threads an toàn.")


if __name__ == "__main__":
    main()