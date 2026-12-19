#!/usr/bin/env python3
"""
Tên file: controller.py
Mô tả   : Ryu Controller OpenFlow 1.3 chuyên dụng cho Multi-tier Spine-Leaf (Đã cải tổ toàn diện):
          - Khám phá liên kết LLDP tự động có Debounce Timer (chống bão FlowMod khi khởi động).
          - Đồng bộ an toàn Group Table (khắc phục lỗi OFPGC_MODIFY khi switch reconnect).
          - Dynamic Host Discovery & Proxy ARP thông minh, loại bỏ phụ thuộc bảng tĩnh.
          - Cài đặt cặp Flow Rule 5-tuple đối xứng (Bi-flow) tại Ingress Switch để OVS đếm riêng 2 chiều (sbytes/dbytes, Spkts/Dpkts).
          - Cân bằng tải phần cứng ECMP Group Table (OFPGT_SELECT) cho luồng Mice (Priority 100).
          - Hỗ trợ cơ chế Steering luồng Voi (Elephant - Priority 1000) vào cổng nội bộ proxy-int.
Chạy    : ryu-manager --observe-links controller.py ryu.app.ofctl_rest ryu.app.rest_topology --ofp-tcp-listen-port 6653
"""

# [CHANGED] Chuẩn hóa thứ tự import theo 3 nhóm: Standard Library -> Third-party
# 1. Standard library
from datetime import datetime
import json
import math
import os
import queue
import socket
import struct
import threading
import time

# 2. Third-party
import networkx as nx
from ryu import cfg
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.lib import hub
from ryu.lib.packet import arp, ethernet, ipv4, packet, tcp, udp
from ryu.ofproto import ether, inet, ofproto_v1_3
from ryu.topology import event
from ryu.topology.api import get_link, get_switch

try:
    import zmq
except ImportError:
    zmq = None

try:
    import zmq.green as zmq_green
except Exception:
    zmq_green = None

try:
    from ryu.ofproto import ofproto_v1_4
except Exception:
    ofproto_v1_4 = None


class _FastTcpView:
    """Lightweight TCP header view matching ryu.lib.packet.tcp fields used by _record_micro_packet."""
    __slots__ = ("src_port", "dst_port", "bits", "window_size")

    def __init__(self, src_port: int, dst_port: int, bits: int, window_size: int):
        self.src_port = src_port
        self.dst_port = dst_port
        self.bits = bits
        self.window_size = window_size


def _fast_parse_eth_l3_l4(raw_bytes):
    """
    Fast-Path struct.unpack_from parser (TTS #1) trên memoryview không khởi tạo ryu.lib.packet.Packet.
    Trả về tuple: (eth_type, src_mac, dst_mac, src_ip, dst_ip, proto, src_port, dst_port, tcp_view)
    hoặc None nếu khung lỗi / không phải IPv4/ARP.
    """
    if not raw_bytes or len(raw_bytes) < 14:
        return None
    mv = memoryview(raw_bytes)
    n = len(mv)
    dst_mac = ":".join(f"{b:02x}" for b in mv[0:6])
    src_mac = ":".join(f"{b:02x}" for b in mv[6:12])
    eth_type = struct.unpack_from("!H", mv, 12)[0]
    off = 14
    # Bóc tối đa 2 thẻ IEEE 802.1Q / QinQ
    for _ in range(2):
        if eth_type in (0x8100, 0x88A8) and off + 4 <= n:
            eth_type = struct.unpack_from("!H", mv, off + 2)[0]
            off += 4
        else:
            break
    if eth_type == 0x88CC:  # LLDP
        return (eth_type, src_mac, dst_mac, None, None, 0, 0, 0, None)
    if eth_type == 0x0806:  # ARP -> caller falls back to full packet.Packet for Proxy ARP
        return (eth_type, src_mac, dst_mac, None, None, 0, 0, 0, None)
    if eth_type != 0x0800 or off + 20 > n:
        return None
    ver_ihl = mv[off]
    if (ver_ihl >> 4) != 4:
        return None
    ihl = (ver_ihl & 0x0F) * 4
    if ihl < 20 or off + ihl > n:
        return None
    # Carbon #1: Bỏ qua các mảnh IPv4 phân mảnh không phải mảnh đầu (frag_offset != 0) -> tránh đọc sai cổng L4
    flags_frag = struct.unpack_from("!H", mv, off + 6)[0]
    if (flags_frag & 0x1FFF) != 0:
        return None
    proto = mv[off + 9]
    src_ip = socket.inet_ntoa(bytes(mv[off + 12 : off + 16]))
    dst_ip = socket.inet_ntoa(bytes(mv[off + 16 : off + 20]))
    l4_off = off + ihl
    if proto == 6 and l4_off + 16 <= n:
        s_pt, d_pt = struct.unpack_from("!HH", mv, l4_off)
        tcp_bits = mv[l4_off + 13]
        win_sz = struct.unpack_from("!H", mv, l4_off + 14)[0]
        return (eth_type, src_mac, dst_mac, src_ip, dst_ip, 6, s_pt, d_pt, _FastTcpView(s_pt, d_pt, tcp_bits, win_sz))
    if proto == 17 and l4_off + 4 <= n:
        s_pt, d_pt = struct.unpack_from("!HH", mv, l4_off)
        return (eth_type, src_mac, dst_mac, src_ip, dst_ip, 17, s_pt, d_pt, None)
    return (eth_type, src_mac, dst_mac, src_ip, dst_ip, proto, 0, 0, None)

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Đưa toàn bộ đường dẫn file cấu hình, cổng IPC và hằng số mặc định lên đầu file
TOPOLOGY_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "topology_config.json")

DEFAULT_NUM_ACCESS = 8
DEFAULT_HOSTS_PER_RACK = 4
DEFAULT_NUM_AGG = 4

DEFAULT_INET_IP = "10.0.0.254/24"
DEFAULT_INET_MAC = "00:00:00:00:00:99"
DEFAULT_INET_DPID = 33
DEFAULT_INET_PORT = 1
LEGACY_INET_IP = "10.0.0.100"

DEFAULT_DEBOUNCE_INTERVAL_SEC = 2.0
TELEMETRY_QUEUE_MAXSIZE = 50000
IPC_BIND_HOST = "127.0.0.1"
IPC_BIND_PORT = 6654
IPC_BATCH_MAX = 100
IPC_POLL_SLEEP_SEC = 0.02

STEER_IPC_BIND_HOST = "127.0.0.1"
STEER_IPC_BIND_PORT = 6655

BIFLOW_DEDUP_TTL_SEC = 1.5
EARLY_PROBE_DELAY_SEC = 0.008
EARLY_PROBE_RETRY_SEC = 0.005
EARLY_PROBE_NEXT_SEC = 0.006
# Ngưỡng tuổi tối thiểu để lấy mẫu sớm: 7.5ms (đảm bảo mọi luồng đều có trọn ~8ms tích lũy đặc trưng)
EARLY_PROBE_MIN_AGE_SEC = 0.0075
EARLY_PROBE_MIN_TIMER_SEC = 0.001

# Ép buộc Ryu kích hoạt luồng khám phá liên kết LLDP
CONF = cfg.CONF
try:
    CONF.set_default('observe_links', True)
except Exception:
    # [CHANGED] Bỏ qua lỗi nếu cờ observe_links đã được đăng ký trước đó trong Ryu CLI
    pass


class MultiTierEcmpController(app_manager.RyuApp):
    OFP_VERSIONS = (
        [ofproto_v1_4.OFP_VERSION, ofproto_v1_3.OFP_VERSION]
        if ofproto_v1_4 is not None
        else [ofproto_v1_3.OFP_VERSION]
    )

    def __init__(self, *args, **kwargs):
        """
        Tác dụng  : Khởi tạo ứng dụng Ryu Controller Multi-Tier Spine-Leaf ECMP.
        Mô tả     : Đọc cấu hình topology_config.json, xây dựng danh bạ host mặc định,
                    khởi tạo cấu trúc lưu trữ đồ thị NetworkX, bộ đếm truy vấn sớm (Early Probe)
                    và khởi chạy luồng nền IPC Telemetry Server ở cổng 6654.
        Gọi bởi   : Ryu app_manager khi nạp module controller.
        Đầu vào   : *args, **kwargs — tham số khởi tạo chuẩn của RyuApp.
        Đầu ra    : None.
        """
        super(MultiTierEcmpController, self).__init__(*args, **kwargs)
        self.topo_graph = nx.DiGraph()
        self.datapaths = {}

        # Danh bạ Host động (IP -> {mac, dpid, port})
        # Khởi tạo mặc định cho các host nội bộ (1 rack = 4 hosts) và host inet
        config_path = TOPOLOGY_CONFIG_PATH
        num_access = DEFAULT_NUM_ACCESS
        hosts_per_rack = DEFAULT_HOSTS_PER_RACK
        num_agg = DEFAULT_NUM_AGG
        cfg_data = {}
        clusters_cfg = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg_data = json.load(f)
                    num_access = int(cfg_data.get("switches", {}).get("access", {}).get("count", DEFAULT_NUM_ACCESS))
                    num_agg = int(cfg_data.get("switches", {}).get("aggregation", {}).get("count", DEFAULT_NUM_AGG))
                    hosts_per_rack = int(cfg_data.get("hosts", {}).get("hosts_per_rack", DEFAULT_HOSTS_PER_RACK))
                    clusters_cfg = cfg_data.get("clusters", {})
            except Exception:
                # [CHANGED] Fallback về cấu hình mặc định nếu file JSON lỗi cú pháp hoặc đang bị khóa
                clusters_cfg = {}

        is_clustered = clusters_cfg.get("enabled", False)

        self.host_db = {}
        for r in range(1, num_access + 1):
            # Xác định số đường uplink của switch Access a{r}
            uplinks_count = num_agg
            if is_clustered:
                for cl_key in ["cluster_1", "cluster_2"]:
                    cl_info = clusters_cfg.get(cl_key, {})
                    racks = cl_info.get("racks", [])
                    access_names = cl_info.get("access_switches", [])
                    if r in racks or f"a{r}" in access_names:
                        uplinks_count = len(cl_info.get("aggregation_switches", []))
                        break

            for h in range(1, hosts_per_rack + 1):
                host_num = (r - 1) * hosts_per_rack + h
                self.host_db[f"10.0.0.{host_num}"] = {
                    "mac": f"00:00:00:00:{r:02x}:{h:02x}",
                    "dpid": r,
                    "port": uplinks_count + h
                }

        # Đọc động thông tin node Internet từ topology_config.json (10.0.0.254, dual-homed vào toàn bộ Core c1, c2 - Port 1)
        inet_cfg = cfg_data.get("hosts", {}).get("inet_node", {})
        inet_raw_ip = inet_cfg.get("ip", DEFAULT_INET_IP)
        inet_ip = inet_raw_ip.split("/")[0]
        inet_mac = inet_cfg.get("mac", DEFAULT_INET_MAC)
        core_cfg = cfg_data.get("switches", {}).get("core", {})
        core_cnt = max(int(core_cfg.get("count", 2) or 2), 1)
        try:
            core_base = int(str(core_cfg.get("dpid_base", "0000000000000020")), 16)
        except Exception:
            core_base = DEFAULT_INET_DPID - 1
        inet_dpids = [core_base + idx for idx in range(1, core_cnt + 1)] or [DEFAULT_INET_DPID]
        inet_ports_by_dpid = {int(d): DEFAULT_INET_PORT for d in inet_dpids}
        inet_entry = {
            "mac": inet_mac,
            "dpid": inet_dpids[0],
            "port": DEFAULT_INET_PORT,
            "dpids": list(inet_dpids),
            "ports_by_dpid": dict(inet_ports_by_dpid),
        }
        self.host_db[inet_ip] = dict(inet_entry)
        if inet_ip != LEGACY_INET_IP:
            self.host_db[LEGACY_INET_IP] = {
                "mac": inet_mac,
                "dpid": inet_dpids[0],
                "port": DEFAULT_INET_PORT,
                "dpids": list(inet_dpids),
                "ports_by_dpid": dict(inet_ports_by_dpid),
            }

        self.group_id_map = {ip: idx + 1 for idx, ip in enumerate(self.host_db.keys())}
        self.installed_groups = set()     # Lưu tập hợp (dpid, group_id)
        self.group_meta = {}              # (dpid, group_id) -> {"dst_ip": str, "ports": list[int], "weights": dict[int, int]}
        self.wcmp_port_scores = {}        # dpid -> {port_no: float inverse_congestion_score}
        self.wcmp_enabled = True
        self.wcmp_min_weight = 10
        self.wcmp_max_weight = 1000
        self.wcmp_hysteresis_rel = 0.08
        self.wcmp_allowed_dpids = set()
        self.installed_biflows = {}       # Lưu ánh xạ biflow_signature -> dict metadata khởi tạo luồng
        self.packet_in_accounting = {}    # Bù duy nhất gói #1 đi qua PacketOut: (dpid, s_ip, d_ip, s_pt, d_pt, proto) -> [bytes, pkts, ts]
        # [CHANGED] Bộ đếm gói tin đầu đời từ Dual-Instruction Tap (vượt trễ 500ms của OVS Kernel Revalidator)
        self.early_tap_accounting = {}    # (dpid, s_ip, d_ip, s_pt, d_pt, proto) -> [bytes, pkts, ts_last]
        self.early_micro_stats = {}       # (dpid, biflow_sig) -> {"pkts": [...], "t_syn": ..., "t_syn_ack": ..., "tcp_rwnd_init": ...}
        self.cut_through_promoted = set() # Tập (dpid, biflow_sig) đã thăng cấp sang Cut-Through thuần Kernel
        self.pending_early_probes = {}    # dpid -> {biflow_sig: (t_start, ...)}
        self.active_early_timers = set()  # Tập các dpid đang có hẹn giờ vi mô 8ms chờ bắn OFPFlowStatsRequest
        self.pending_tail_probes = {}     # dpid -> {biflow_sig: {"early_rec": ..., "t_beat1_end": ..., "t_target": ..., "datapath": ...}}
        self.active_tail_timers = set()   # Tập các dpid đang có hẹn giờ Nhịp 2 (~23ms) chờ đọc OVS counter
        # Bảng tra cứu O(1) cổng next-hop: (src_dpid, dst_dpid) -> out_port.
        # Tự động xóa sạch trong update_topology() khi có SwitchEnter/Leave, LinkAdd (phục hồi cáp), LinkDelete (đứt cáp)
        self.next_hop_cache = {}

        # Quản lý Debounce Timer chống bão FlowMod khi LLDP phát hiện link dồn dập
        self.topology_debounce_timer = None
        self.DEBOUNCE_INTERVAL = DEFAULT_DEBOUNCE_INTERVAL_SEC  # Chờ 2 giây sau link cuối cùng mới tính toán toàn mạng

        # Lưu ánh xạ cổng nội bộ proxy-int & bảng chân lý tên cổng <-> port_no của từng switch
        self.proxy_ports = {}
        self.port_name_to_no = {}  # dpid -> {port_name: port_no}
        self.port_no_to_name = {}  # dpid -> {port_no: port_name}
        self.sw_name_to_dpid = {}  # sw_name -> dpid
        for tier_key in ("access", "aggregation", "core"):
            t_cfg = cfg_data.get("switches", {}).get(tier_key, {})
            prefix = str(t_cfg.get("prefix", ""))
            cnt = int(t_cfg.get("count", 0))
            try:
                base_int = int(str(t_cfg.get("dpid_base", "0")), 16)
            except Exception:
                base_int = 0
            for idx in range(1, cnt + 1):
                if prefix:
                    self.sw_name_to_dpid[f"{prefix}{idx}"] = base_int + idx
        # Chỉ cho phép OFPGC_MODIFY WCMP động trên tầng Aggregation (ag1..ag4, mặc định DPID 17..20)
        self.wcmp_allowed_dpids = {
            int(d) for name, d in self.sw_name_to_dpid.items() if str(name).startswith("ag")
        } or {17, 18, 19, 20}
        fgt_cfg = cfg_data.get("fast_graph_telemetry", {}) if isinstance(cfg_data, dict) else {}
        if bool(fgt_cfg.get("enabled", True)):
            self.port_stats_poll_interval_sec = max(
                float(fgt_cfg.get("ryu_port_stats_interval_ms", 250)) / 1000.0,
                0.05,
            )
        else:
            self.port_stats_poll_interval_sec = 0.10
        self.early_probe_timestamps = {}  # (dpid, biflow_sig) -> dict(t0_packet_in, t1_flow_init_done, t2_probe_req_sent)

        # [CHANGED] Cấu hình viễn trắc vi mô động hai chiều đọc từ traffic_config.json (Mở rộng cho Inter-Rack & Client-Pull)
        self.max_stagnant_rounds = 6
        self.max_probe_rounds = 12
        self.handshake_single_dir_bytes = 140
        self.handshake_bidir_bytes = 214
        self.pull_request_wire_bytes = 230
        self.awakened_window_sec = 0.008
        self.burst_packet_ceiling = 64
        self.burst_bytes_ceiling = 65536
        self.max_dormant_idle_sec = 5.0
        self.dual_scale_enabled = True
        self.tail_stats_delay_sec = 0.008
        self.sub_window_split_sec = 0.004

        # [CHANGED] Hạ tầng Kiến trúc Cửa sổ Viễn trắc Đánh thức bởi Payload (Payload-Awakened 8ms Window)
        self.awakened_flows = {}     # (dpid, sig) -> dict(t_data_start, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto, dp)
        self.dormant_flows = {}      # (dpid, sig) -> (t_dormant, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto, dp)
        self.harvested_flows = set() # set((dpid, sig)) chống xung đột kép (zero duplicate)
        self.pending_tcp_tap_tails = {}     # (dpid, sig) -> tail_item (Beat 2 Zero-FlowStats trong RAM)
        self.tcp_tail_harvested = set()     # set((dpid, sig)) đã xong Beat 2 (~16ms)
        self.tcp_tap_cut_deadlines = {}     # (dpid, sig) -> (cut_ts, flow_key, dp, s_ip, d_ip, s_pt, d_pt, proto)
        self.tap_candidate_cut_timeout_sec = 0.100
        self.zero_flowstats_tcp_enabled = True

        # [CHANGED] Cấu hình Two-Stage Gated Steering bảo vệ TCAM switch và triệt tiêu Microburst Ghost Rules
        self.gated_steering_enabled = True
        self.gated_byte_threshold = 32768  # 32 KB
        self.gated_require_active_delta = True
        self.gated_stage1_prob_threshold = 0.40
        self.gated_flowmod_priority = 1000
        self.gated_flowmod_idle_timeout = 60
        self.elephant_candidates = {}       # flow_key -> dict(src_dpid, src_ip, dst_ip, src_port, dst_port, proto, ...)
        self.gated_steered_flows = set()   # flow_key đã kích hoạt FlowMod bẻ lái thành công
        self.steered_biflow_meta = {}       # biflow_sig -> metadata bảo toàn tới khi luật Priority 1000 (0x1000) hết hạn
        self._egress_flow_removed_count = 0
        self.flow_total_bytes = {}          # flow_key -> int total accumulated bytes
        self.flow_gate_meta = {}            # flow_key -> dict(delta_bytes, fin_rst_seen, finished_early, last_ts)
        self.pending_steer_barriers = {}    # (dpid, barrier_xid) -> steer_context_dict (WP12 TTS)
        self._installed_proxy_uplink_rules = set()  # (dpid, uplink_port)
        self._installed_egress_proxy_rules = set()  # (dpid, host_port)
        self._last_flow_stats_req_ts = {}   # dpid -> epoch sec (giảm bão OFPFlowStatsRequest trên Eventlet)
        self._last_flow_stats_reply_ts = {} # dpid -> epoch sec

        nfv_cfg = cfg_data.get("nfv_proxy", {})
        self.nfv_proxy_enabled = bool(nfv_cfg.get("enable", False))
        self.proxy_control_host = str(nfv_cfg.get("control_host", "127.0.0.1"))
        self.proxy_control_port = int(nfv_cfg.get("control_udp_port", 6656))
        try:
            self._proxy_ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._proxy_ctrl_sock.setblocking(False)
        except Exception:
            self._proxy_ctrl_sock = None

        traffic_cfg_path = os.path.join(os.path.dirname(__file__), "traffic_config.json")
        if os.path.exists(traffic_cfg_path):
            try:
                with open(traffic_cfg_path, "r", encoding="utf-8") as tf:
                    tdata = json.load(tf)
                    et_cfg = tdata.get("early_telemetry", {})
                    self.max_stagnant_rounds = int(et_cfg.get("max_stagnant_rounds", 6))
                    self.max_probe_rounds = int(et_cfg.get("max_probe_rounds", 12))
                    self.handshake_single_dir_bytes = int(et_cfg.get("handshake_single_dir_bytes", 140))
                    self.handshake_bidir_bytes = int(et_cfg.get("handshake_bidir_bytes", 214))
                    self.pull_request_wire_bytes = int(et_cfg.get("pull_request_wire_bytes", 230))
                    self.awakened_window_sec = float(et_cfg.get("awakened_window_sec", 0.008))
                    self.burst_packet_ceiling = int(et_cfg.get("burst_packet_ceiling", 64))
                    self.burst_bytes_ceiling = int(et_cfg.get("burst_bytes_ceiling", 65536))
                    self.max_dormant_idle_sec = float(et_cfg.get("max_dormant_idle_sec", 5.0))
                    ds_cfg = tdata.get("dual_scale_telemetry", {})
                    self.dual_scale_enabled = bool(ds_cfg.get("enabled", True))
                    if "tap_window_sec" in ds_cfg:
                        self.awakened_window_sec = float(ds_cfg.get("tap_window_sec", self.awakened_window_sec))
                    self.tail_stats_delay_sec = float(ds_cfg.get("tail_stats_delay_sec", 0.008))
                    self.sub_window_split_sec = float(ds_cfg.get("sub_window_split_sec", 0.004))
                    gs_cfg = tdata.get("gated_steering", {})
                    self.gated_steering_enabled = bool(gs_cfg.get("enabled", True))
                    self.gated_stage1_prob_threshold = float(gs_cfg.get("stage1_candidate_prob_threshold", 0.40))
                    self.gated_byte_threshold = int(gs_cfg.get("stage2_byte_gate_threshold_bytes", 32768))
                    self.gated_require_active_delta = bool(gs_cfg.get("stage2_require_active_delta", True))
                    self.gated_flowmod_priority = int(gs_cfg.get("flowmod_priority", 1000))
                    self.gated_flowmod_idle_timeout = int(gs_cfg.get("flowmod_idle_timeout_sec", 60))
            except Exception:
                # [CHANGED] Giữ nguyên các ngưỡng mặc định nếu file cấu hình vắng mặt hoặc lỗi đọc
                pass

        # Cấu hình tối ưu hóa Time-to-Steer (Tầng 0 + #1..#8 + #10..#12) đọc từ topology_config.json
        tts_cfg = cfg_data.get("tts_optimization", {}) if isinstance(cfg_data, dict) else {}
        self.tts_profile = str(tts_cfg.get("profile", "legacy_ovs")).strip().lower()
        is_legacy = (self.tts_profile == "legacy_ovs")
        self.fast_struct_parser = (not is_legacy) and bool(tts_cfg.get("fast_struct_parser", True))
        self.tap_snaplen_bytes = 128 if is_legacy else max(64, int(tts_cfg.get("tap_snaplen_bytes", 74)))
        self.quiet_hotpath_logs = (not is_legacy) and bool(tts_cfg.get("quiet_hotpath_logs", True))
        self.event_driven_zmq_green = (not is_legacy) and bool(tts_cfg.get("event_driven_zmq_green", True))
        self.steer_priority_queue = (not is_legacy) and bool(tts_cfg.get("steer_priority_queue", True))
        self.defer_cut_through_after_steer = (not is_legacy) and bool(tts_cfg.get("defer_cut_through_after_steer", True))
        if not is_legacy and "tap_candidate_cut_timeout_sec" in tts_cfg:
            self.tap_candidate_cut_timeout_sec = max(0.015, float(tts_cfg.get("tap_candidate_cut_timeout_sec", 0.040)))

        ag_cfg = tts_cfg.get("adaptive_gate", {}) if isinstance(tts_cfg, dict) else {}
        self.adaptive_gate_enabled = (not is_legacy) and bool(ag_cfg.get("enabled", True))
        self.adaptive_gate_high_prob = float(ag_cfg.get("high_prob_threshold", 0.85))
        self.adaptive_gate_min_delta_bytes = int(ag_cfg.get("min_tail_delta_bytes", 8192))
        self.adaptive_gate_low_byte_threshold = int(ag_cfg.get("low_byte_threshold", 16384))

        self.fabric_vlan_path_id_enabled = (not is_legacy) and bool(tts_cfg.get("fabric_vlan_path_id_enabled", False))
        self.of14_bundles_enabled = (not is_legacy) and bool(tts_cfg.get("of14_bundles_enabled", False))
        ebpf_ec_cfg = tts_cfg.get("ebpf_early_classifier", {}) if isinstance(tts_cfg, dict) else {}
        self.ebpf_early_classifier_enabled = (self.tts_profile == "ebpf_proactive") and bool(ebpf_ec_cfg.get("enabled", False))
        self.ebpf_shadow_mode = bool(ebpf_ec_cfg.get("shadow_mode", False))
        self._installed_fabric_vlan_dpids = set()
        self._fabric_ff_groups = {}  # (core_dpid, dst_rack, dst_agg_slot) -> group_id
        self._bundle_id_counter = 1
        self._pending_bundle_steers = {}  # (dpid, bundle_id) -> list[steer_ctx]

        # Cấu hình Sharding (#12a) qua env hoặc topology_config.json
        sh_cfg = tts_cfg.get("sharding", {}) if isinstance(tts_cfg, dict) else {}
        self.sharding_enabled = bool(sh_cfg.get("enabled", False)) or (os.environ.get("SDN_SHARD_ID") is not None)
        self.shard_id = int(os.environ.get("SDN_SHARD_ID", 0))
        self.shard_sync_bus_port = int(sh_cfg.get("sync_bus_port", 6657))
        self.shard_steer_ipc_ports = list(sh_cfg.get("steer_ipc_ports", [6655, 6665, 6675]))

        # Cấu hình cổng IPC nhận lệnh điều hướng trực tiếp từ ZmqAiBridgeClient (Cổng 6655)
        # Mặc định TẮT (enable=False) trong giai đoạn thu thập Dataset trước khi train model AI
        ai_bridge_cfg = cfg_data.get("ai_plane_bridge", {})
        self.ai_bridge_enabled = bool(ai_bridge_cfg.get("enable", False))
        self.steer_ipc_host = ai_bridge_cfg.get("ryu_steer_ipc_host", STEER_IPC_BIND_HOST)
        default_steer_port = int(ai_bridge_cfg.get("ryu_steer_ipc_port", STEER_IPC_BIND_PORT))
        if self.sharding_enabled and 0 <= self.shard_id < len(self.shard_steer_ipc_ports):
            default_steer_port = int(self.shard_steer_ipc_ports[self.shard_id])
        self.steer_ipc_port = int(os.environ.get("SDN_STEER_IPC_PORT", default_steer_port))

        # ======================================================================
        # HẠ TẦNG TELEMETRY SỰ KIỆN THỜI GIAN THỰC (ZERO-BLOCKING EVENTLET HUB IPC STREAMER)
        # ======================================================================
        hub_q_cls = getattr(hub, "Queue", queue.Queue)
        self.telemetry_queue = hub_q_cls(maxsize=TELEMETRY_QUEUE_MAXSIZE)
        self.ipc_running = True
        self.ipc_thread = threading.Thread(
            target=self._ipc_server_loop,
            daemon=True,
            name="RyuTelemetryIPC"
        )
        self.ipc_thread.start()

        # Chỉ khởi chạy luồng nhận lệnh điều hướng AI (Cổng 6655) khi ai_plane_bridge.enable = true
        self.steer_ipc_thread = None
        if self.ai_bridge_enabled:
            self.steer_ipc_thread = threading.Thread(
                target=self._steer_ipc_receiver_loop,
                daemon=True,
                name="RyuSteerIPC"
            )
            self.steer_ipc_thread.start()
            hub.spawn(self._candidate_gate_poller_loop)

        # [CHANGED] Khởi chạy GreenThread dọn dẹp rác định kỳ cho các luồng Dormant không bao giờ phát sinh payload (Soft Eviction)
        hub.spawn(self._dormant_flows_cleaner_loop)
        # [CHANGED] Khởi chạy GreenThread thu thập PortStats trực tiếp (100ms) đẩy qua ZeroMQ :6654
        hub.spawn(self._port_stats_polling_loop)

        self.logger.info(
            f"[+] Multi-Tier Spine-Leaf Controller (Telemetry Push :6654 | AI Bridge: {'ON' if self.ai_bridge_enabled else 'OFF - Dataset Collection Mode'}) đã khởi động thành công."
        )

    # ==========================================================================
    # 1. BẮT TAY SWITCH & ĐỒNG BỘ GROUP TABLE AN TOÀN
    # ==========================================================================
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        """
        Tác dụng  : Xử lý sự kiện bắt tay khi Switch OVS mới kết nối vào Controller.
        Mô tả     : Xóa sạch Group Table cũ trên switch, thiết lập kiến trúc Multi-Table
                    Pipeline (Table 0 lọc ARP/SYN/ECN và Table 1 định tuyến FIB/ECMP),
                    đồng thời gửi yêu cầu truy vấn danh sách cổng để tìm cổng proxy-int.
        Gọi bởi   : Ryu Event Loop khi nhận bản tin OFPT_FEATURES_REPLY (CONFIG_DISPATCHER).
        Đầu vào   : ev (EventOFPSwitchFeatures) — sự kiện chứa thông tin datapath của switch.
        Đầu ra    : None. Side effect: gửi các bản tin OFPGroupMod, OFPFlowMod và OFPPortDescStatsRequest.
        """
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        dpid = datapath.id
        self.datapaths[dpid] = datapath

        # VÁ LỖI QUAN TRỌNG (P0.2.4): Chỉ dọn trạng thái thuộc đúng DPID vừa reconnect,
        # TUYỆT ĐỐI không .clear() toàn mạng làm mất trạng thái 13 switch còn lại.
        self.installed_groups = {item for item in self.installed_groups if item[0] != dpid}
        self.group_meta = {k: v for k, v in self.group_meta.items() if k[0] != dpid}
        self.installed_biflows = {
            k: v for k, v in self.installed_biflows.items()
            if not (isinstance(v, dict) and int(v.get("ingress_dpid", -1)) == int(dpid))
        }
        if isinstance(getattr(self, "steered_biflow_meta", None), dict):
            self.steered_biflow_meta = {
                k: v for k, v in self.steered_biflow_meta.items()
                if not (isinstance(v, dict) and int(v.get("eff_src_dpid", -1)) == int(dpid))
            }
        self.cut_through_promoted = {k for k in self.cut_through_promoted if k[0] != dpid}
        self.harvested_flows = {k for k in self.harvested_flows if k[0] != dpid}
        self.dormant_flows = {k: v for k, v in self.dormant_flows.items() if k[0] != dpid}
        self.awakened_flows = {k: v for k, v in self.awakened_flows.items() if k[0] != dpid}
        self.early_micro_stats = {k: v for k, v in self.early_micro_stats.items() if k[0] != dpid}
        # Carbon P0-2: Dọn cache Fabric VLAN / OFPGT_FF / Proxy split rules cho đúng DPID vừa reconnect
        # vì OFPGroupMod(DELETE, OFPG_ALL) ngay bên dưới xóa sạch nhóm 5000+ trên OVS!
        if hasattr(self, "_installed_fabric_vlan_dpids"):
            self._installed_fabric_vlan_dpids.discard(int(dpid))
        if hasattr(self, "_fabric_ff_groups"):
            self._fabric_ff_groups = {k: v for k, v in self._fabric_ff_groups.items() if int(k[0]) != int(dpid)}
        if hasattr(self, "_installed_proxy_uplink_rules"):
            self._installed_proxy_uplink_rules.discard(int(dpid))
        if hasattr(self, "_installed_egress_proxy_rules"):
            self._installed_egress_proxy_rules = {
                k for k in self._installed_egress_proxy_rules if int(k[0]) != int(dpid)
            }

        # Xóa các Group Table cũ còn tồn đọng trên switch phần cứng
        del_mod = parser.OFPGroupMod(
            datapath=datapath,
            command=ofproto.OFPGC_DELETE,
            type_=ofproto.OFPGT_SELECT,
            group_id=ofproto.OFPG_ALL
        )
        datapath.send_msg(del_mod)

        # ======================================================================
        # CẤU HÌNH MULTI-TABLE PIPELINE (OPENFLOW 1.3):
        # Table 0: Phân loại luồng, Proxy ARP, Bắt 5-tuple Ingress Header (128 bytes)
        # Table 1: Bảng định tuyến phần cứng FIB & Cân bằng tải ECMP Group Table
        # ======================================================================

        # 1. Table 0 - Priority 200: Cô lập gói tin ARP chuyển thẳng lên Controller để Proxy ARP xử lý
        m_arp = parser.OFPMatch(eth_type=ether.ETH_TYPE_ARP)
        self.add_flow(
            datapath,
            priority=200,
            match=m_arp,
            actions=[parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)],
            table_id=0
        )

        # 2. Table 0 - Priority 50: Bắt gói khởi tạo luồng TCP/UDP mới từ cổng cắm Host (Access Switch)
        # Gửi gói đầu tiên (TCP SYN / UDP Pkt #1) lên Controller để nạp luật 5-tuple Priority 150
        # trước khi quá trình truyền tải payload bắt đầu, đảm bảo OVS đếm chính xác 100% sbytes/dbytes
        host_ports = []
        for ip, info in self.host_db.items():
            p_map = info.get("ports_by_dpid")
            if isinstance(p_map, dict) and dpid in p_map:
                hp_val = p_map[dpid]
            elif info.get("dpid") == dpid:
                hp_val = info.get("port")
            else:
                continue
            if hp_val and hp_val not in host_ports:
                host_ports.append(hp_val)
        for hp in host_ports:
            for l4_proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP):
                m_hp = parser.OFPMatch(in_port=hp, eth_type=ether.ETH_TYPE_IP, ip_proto=l4_proto)
                self.add_flow(
                    datapath,
                    priority=50,
                    match=m_hp,
                    actions=[parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)],
                    table_id=0
                )

        # 3. Table 0 - Priority 60: Đếm thống kê và nhận diện các gói tin bị đánh dấu cờ CE (Congestion Experienced - ip_ecn=3)
        # Giúp OVS đếm riêng biệt lưu lượng đang chịu tắc nghẽn tức thời (Microburst) trước khi chuyển tiếp sang Table 1
        m_ce = parser.OFPMatch(eth_type=ether.ETH_TYPE_IP, ip_ecn=3)
        self.add_flow(
            datapath,
            priority=60,
            match=m_ce,
            actions=[],
            instructions=[parser.OFPInstructionGotoTable(1)],
            table_id=0
        )

        # 4. Table 0 - Priority 0: Mặc định Table 0 -> Chuyển tiếp sang Table 1
        self.add_flow(
            datapath,
            priority=0,
            match=parser.OFPMatch(),
            actions=[],
            instructions=[parser.OFPInstructionGotoTable(1)],
            table_id=0
        )

        # 5. Table 1 - Priority 0: Table-Miss Table 1 -> Gửi lên Controller (LLDP link discovery, v.v.)
        self.add_flow(
            datapath,
            priority=0,
            match=parser.OFPMatch(),
            actions=[parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)],
            table_id=1
        )

        # 5. Cài đặt luật chuyển tiếp cục bộ cho các Host cắm trực tiếp vào switch này (vào Table 1)
        self.install_local_host_rules(dpid)

        # Yêu cầu thống kê cổng để phát hiện số hiệu cổng 'proxy-int' nếu có
        req = parser.OFPPortDescStatsRequest(datapath, 0)
        datapath.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPPortDescStatsReply, MAIN_DISPATCHER)
    def port_desc_stats_reply_handler(self, ev):
        """
        Tác dụng  : Nhận danh sách mô tả cổng từ Switch và phát hiện cổng nội bộ 'proxy-int'.
        Mô tả     : Duyệt qua các phần tử OFPPort trong bản tin trả về, nếu tên cổng chứa
                    'proxy-int' thì lưu số hiệu cổng (port_no) vào từ điển self.proxy_ports[dpid].
        Gọi bởi   : Ryu Event Loop khi nhận bản tin OFPMP_PORT_DESC reply.
        Đầu vào   : ev (EventOFPPortDescStatsReply) — sự kiện chứa danh sách mô tả cổng của switch.
        Đầu ra    : None. Cập nhật trực tiếp self.proxy_ports.
        """
        datapath = ev.msg.datapath
        dpid = datapath.id
        name_map = self.port_name_to_no.setdefault(dpid, {})
        no_map = self.port_no_to_name.setdefault(dpid, {})
        for p in ev.msg.body:
            port_name = p.name.decode('utf-8') if isinstance(p.name, bytes) else str(p.name)
            name_map[port_name] = int(p.port_no)
            no_map[int(p.port_no)] = port_name
            if "proxy-int" in port_name:
                self.proxy_ports[dpid] = p.port_no
                self.logger.info(
                    f"[+] Phát hiện cổng NFV Proxy 'proxy-int' trên Switch DPID={dpid}: Port {p.port_no}"
                )

    def _port_stats_polling_loop(self):
        """GreenThread nhẹ (250ms khi bật Fast Graph Telemetry, 100ms legacy) phát OFPPortStatsRequest đẩy về :6654."""
        interval = float(getattr(self, "port_stats_poll_interval_sec", 0.10))
        while getattr(self, "ipc_running", True):
            hub.sleep(interval)
            for _, dp in list(self.datapaths.items()):
                try:
                    parser = dp.ofproto_parser
                    ofproto = dp.ofproto
                    req = parser.OFPPortStatsRequest(dp, 0, ofproto.OFPP_ANY)
                    dp.send_msg(req)
                except Exception:
                    pass

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def fast_port_stats_reply_handler(self, ev):
        """Nhận OFPPortStatsReply trực tiếp từ OVS và đẩy ngay bản tin PORT_STATS_SNAPSHOT qua :6654."""
        msg = ev.msg
        dp = msg.datapath
        dpid = int(dp.id)
        no_map = self.port_no_to_name.get(dpid, {})
        if not no_map:
            try:
                dp.send_msg(dp.ofproto_parser.OFPPortDescStatsRequest(dp, 0))
            except Exception:
                pass
        ports_list = []
        for stat in msg.body:
            p_no = int(stat.port_no)
            if p_no >= 0xFFFFFF00:
                continue
            ports_list.append({
                "port_no": p_no,
                "port_name": no_map.get(p_no, ""),
                "tx_bytes": int(stat.tx_bytes),
                "rx_bytes": int(stat.rx_bytes),
                "tx_packets": int(stat.tx_packets),
                "rx_packets": int(stat.rx_packets),
                "tx_dropped": int(stat.tx_dropped),
                "rx_dropped": int(stat.rx_dropped),
                "tx_errors": int(stat.tx_errors),
                "rx_errors": int(stat.rx_errors),
            })
        if ports_list:
            try:
                self.telemetry_queue.put_nowait({
                    "type": "PORT_STATS_SNAPSHOT",
                    "dpid": dpid,
                    "timestamp": time.time(),
                    "ports": ports_list,
                })
            except Exception:
                pass

    @set_ev_cls(ofp_event.EventOFPPortStatus, MAIN_DISPATCHER)
    def fast_port_status_handler(self, ev):
        """Đón sự kiện đứt/hồi phục cổng OVS ngay ở 0ms và đẩy tức thì qua ZeroMQ :6654."""
        msg = ev.msg
        dpid = int(msg.datapath.id)
        ofproto = msg.datapath.ofproto
        desc = msg.desc
        p_no = int(desc.port_no)
        p_name = desc.name.decode("utf-8") if isinstance(desc.name, bytes) else str(desc.name)
        self.port_name_to_no.setdefault(dpid, {})[p_name] = p_no
        self.port_no_to_name.setdefault(dpid, {})[p_no] = p_name

        is_down = bool(
            msg.reason == ofproto.OFPPR_DELETE
            or (desc.config & ofproto.OFPPC_PORT_DOWN)
            or (desc.state & ofproto.OFPPS_LINK_DOWN)
        )
        if "proxy-int" in p_name:
            if is_down:
                self.proxy_ports.pop(dpid, None)
                if hasattr(self, "_installed_fabric_vlan_dpids"):
                    self._installed_fabric_vlan_dpids.discard(int(dpid))
            else:
                self.proxy_ports[dpid] = p_no
                self.logger.info(
                    f"[+] Phát hiện cổng NFV Proxy '{p_name}' qua PortStatus trên Switch DPID={dpid}: Port {p_no}"
                )
                # Carbon P0-2 & P0-3: Cài ngay luật Proxy Split + Fabric VLAN + đồng bộ SYNC_HOST_PORTS khi proxy-int lên muộn sau net.start()
                dp_cur = self.datapaths.get(dpid)
                if dp_cur is not None:
                    try:
                        self._ensure_proxy_split_rules(dp_cur, dpid)
                        if getattr(self, "fabric_vlan_path_id_enabled", False):
                            self._install_static_fabric_vlan_rules(dp_cur, dpid)
                            self._sync_proxy_host_ports()
                    except Exception:
                        pass
        try:
            self.telemetry_queue.put_nowait({
                "type": "PORT_STATUS_EVENT",
                "dpid": dpid,
                "port_no": p_no,
                "port_name": p_name,
                "is_up": not is_down,
                "timestamp": time.time(),
            })
        except Exception:
            pass

    def install_local_host_rules(self, dpid):
        """
        Tác dụng  : Cài đặt luật chuyển tiếp cục bộ (Table 1, Priority 100) cho các Host cắm trực tiếp vào switch.
        Mô tả     : Duyệt qua self.host_db, tìm các host thuộc về switch có mã dpid tương ứng và
                    nạp luật đẩy gói tin IPv4 khớp ipv4_dst thẳng ra cổng vật lý của host đó.
        Gọi bởi   : switch_features_handler() và learn_host().
        Đầu vào   : dpid (int) — định danh Datapath ID của switch cần nạp luật.
        Đầu ra    : None. Side effect: gửi bản tin OFPFlowMod xuống switch.
        """
        datapath = self.datapaths.get(dpid)
        if not datapath:
            return
        parser = datapath.ofproto_parser
        for ip, info in self.host_db.items():
            p_map = info.get("ports_by_dpid")
            if isinstance(p_map, dict) and dpid in p_map:
                host_port = p_map[dpid]
            elif info.get("dpid") == dpid:
                host_port = info["port"]
            else:
                continue
            m_ip = parser.OFPMatch(eth_type=ether.ETH_TYPE_IP, ipv4_dst=ip)
            self.add_flow(
                datapath,
                priority=100,
                match=m_ip,
                actions=[parser.OFPActionOutput(host_port)],
                table_id=1
            )
            self.logger.info(
                f"[+] Cài luật cục bộ trên Switch DPID={dpid} (Table 1) cho Host {ip} -> Port {host_port}"
            )

    def add_flow(
        self,
        datapath,
        priority,
        match,
        actions,
        instructions=None,
        idle_timeout=0,
        hard_timeout=0,
        flags=0,
        table_id=0,
        cookie=0
    ):
        """
        Tác dụng  : Hàm tiện ích đóng gói và gửi bản tin OFPFlowMod xuống Switch OpenFlow 1.3.
        Mô tả     : Tự động bọc danh sách actions vào OFPInstructionActions(OFPIT_APPLY_ACTIONS)
                    nếu tham số instructions không được truyền riêng, sau đó gửi OFPFlowMod.
        Gọi bởi   : switch_features_handler(), install_local_host_rules(), learn_host(),
                    install_symmetric_biflow(), install_ecmp_for_single_host(), steer_elephant_flow().
        Đầu vào   : datapath (ryu.Datapath) — kết nối tới switch đích.
                    priority (int) — mức độ ưu tiên của luật.
                    match (OFPMatch) — điều kiện khớp gói tin.
                    actions (list) — danh sách hành động thực thi.
                    instructions (list | None) — danh sách chỉ thị OpenFlow tùy chỉnh.
                    idle_timeout (int) — thời gian hết hạn khi không có gói tin (giây).
                    hard_timeout (int) — thời gian hết hạn cứng (giây).
                    flags (int) — cờ OpenFlow (ví dụ OFPFF_SEND_FLOW_REM).
                    table_id (int) — số hiệu bảng luồng (0 hoặc 1).
                    cookie (int) — cookie định danh nhóm luật phục vụ lọc OFPFlowStatsRequest.
        Đầu ra    : None. Side effect: gửi bản tin OFPFlowMod qua kết nối OpenFlow.
        """
        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto
        if instructions is None:
            instructions = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=datapath,
            cookie=cookie,
            table_id=table_id,
            priority=priority,
            match=match,
            instructions=instructions,
            idle_timeout=idle_timeout,
            hard_timeout=hard_timeout,
            flags=flags
        )
        datapath.send_msg(mod)

    # ==========================================================================
    # 2. KHÁM PHÁ TOPO TỰ ĐỘNG & DEBOUNCE TIMER (CHỐNG BÃO FLOWMOD)
    # ==========================================================================
    @set_ev_cls([event.EventSwitchEnter, event.EventSwitchLeave, event.EventLinkAdd, event.EventLinkDelete])
    def update_topology(self, ev):
        """
        Tác dụng  : Cập nhật đồ thị mạng NetworkX khi có sự thay đổi nút Switch hoặc liên kết LLDP.
        Mô tả     : Thu thập danh sách switch và link hiện hành từ Ryu topology API, dựng lại
                    self.topo_graph và đặt lại bộ hẹn giờ Debounce (2.0s) để tránh tính toán lặp lại.
        Gọi bởi   : Ryu Event Loop khi phát sinh sự kiện SwitchEnter/Leave hoặc LinkAdd/Delete.
        Đầu vào   : ev (Event) — đối tượng sự kiện topology từ module ryu.topology.event.
        Đầu ra    : None. Đặt lịch gọi _on_topology_stabilized() sau khoảng DEBOUNCE_INTERVAL.
        """
        switches = [sw.dp.id for sw in get_switch(self, None)]
        # Vô hiệu hóa tức thời bảng tra cứu next-hop khi topo biến động (đứt cáp hoặc phục hồi cáp)
        self.next_hop_cache.clear()
        self.topo_graph.clear()
        self.topo_graph.add_nodes_from(switches)

        links = get_link(self, None)
        active_edges = []
        for link in links:
            src = link.src.dpid
            dst = link.dst.dpid
            self.topo_graph.add_edge(src, dst, port=link.src.port_no)
            self.topo_graph.add_edge(dst, src, port=link.dst.port_no)
            active_edges.append((int(src), int(dst), int(link.src.port_no), int(link.dst.port_no)))

        if isinstance(ev, (event.EventLinkAdd, event.EventLinkDelete)):
            try:
                self.telemetry_queue.put_nowait({
                    "type": "LINK_TOPOLOGY_EVENT",
                    "event": "ADD" if isinstance(ev, event.EventLinkAdd) else "DELETE",
                    "active_edges": active_edges,
                    "timestamp": time.time(),
                })
            except Exception:
                pass

        # Áp dụng cơ chế DEBOUNCE: Chờ topo ổn định rồi mới tính toán và nạp lại ECMP
        if self.topology_debounce_timer:
            self.topology_debounce_timer.cancel()
        self.topology_debounce_timer = hub.spawn_after(
            self.DEBOUNCE_INTERVAL,
            self._on_topology_stabilized,
            len(switches),
            len(links)
        )

    def _on_topology_stabilized(self, num_switches, num_links):
        """
        Tác dụng  : Thực thi nạp đồng loạt bảng định tuyến ECMP sau khi topology đã hội tụ ổn định.
        Mô tả     : Ghi log thông báo số lượng switch/link đã ổn định và gọi install_all_ecmp_paths().
        Gọi bởi   : GreenThread timer do update_topology() khởi tạo qua hub.spawn_after().
        Đầu vào   : num_switches (int) — tổng số switch hiện có trên đồ thị.
                    num_links (int) — tổng số liên kết LLDP đang hoạt động.
        Đầu ra    : None.
        """
        self.logger.info(
            f"[*] Topo đã ổn định: {num_switches} Switches, {num_links} Links LLDP. Bắt đầu nạp luật ECMP..."
        )
        self.install_all_ecmp_paths()
        if getattr(self, "nfv_proxy_enabled", False):
            for sw_dpid, dp in list(self.datapaths.items()):
                if 1 <= int(sw_dpid) <= int(getattr(self, "num_access", DEFAULT_NUM_ACCESS)):
                    self._ensure_proxy_split_rules(dp, sw_dpid)
        if getattr(self, "fabric_vlan_path_id_enabled", False):
            for sw_dpid, dp in list(self.datapaths.items()):
                self._install_static_fabric_vlan_rules(dp, sw_dpid)
            self._sync_proxy_host_ports()

    # ==========================================================================
    # 3. DYNAMIC HOST DISCOVERY, PROXY ARP & 5-TUPLE SYMMETRIC BIFLOW
    # ==========================================================================
    def learn_host(self, ip, mac, dpid, in_port):
        """
        Tác dụng  : Học tự động vị trí của Host (IP, MAC, DPID, Port) từ gói tin đi vào cổng Access.
        Mô tả     : Kiểm tra cổng in_port không phải là cổng liên kết giữa các switch (inter-switch link),
                    cập nhật self.host_db, cấp phát group_id mới và cài đặt luật định tuyến cục bộ + ECMP.
        Gọi bởi   : packet_in_handler() khi nhận gói tin ARP hoặc IPv4.
        Đầu vào   : ip (str) — địa chỉ IPv4 nguồn của host.
                    mac (str) — địa chỉ MAC nguồn của host.
                    dpid (int) — định danh switch nhận gói tin.
                    in_port (int) — cổng vật lý trên switch nhận gói tin.
        Đầu ra    : None. Cập nhật self.host_db và cài đặt luật xuống các switch.
        """
        if not ip or ip == "0.0.0.0" or not mac:
            return

        # Kiểm tra xem in_port có phải cổng liên kết giữa các Switch không
        if self.topo_graph.has_node(dpid):
            for neighbor in self.topo_graph.neighbors(dpid):
                edge = self.topo_graph.get_edge_data(dpid, neighbor)
                if edge and edge.get("port") == in_port:
                    return  # Đây là cổng nối switch khác, không học host tại đây

        current = self.host_db.get(ip)
        if current and isinstance(current.get("ports_by_dpid"), dict) and dpid in current["ports_by_dpid"]:
            # Bảo toàn trạng thái dual-homing (ví dụ node inet cắm song song vào c1 và c2)
            if current["ports_by_dpid"][dpid] == in_port:
                return
            current["ports_by_dpid"][dpid] = in_port
            if current.get("dpid") == dpid:
                current["port"] = in_port
            self.install_local_host_rules(dpid)
            self.install_ecmp_for_single_host(ip)
            if getattr(self, "fabric_vlan_path_id_enabled", False):
                self._sync_proxy_host_ports()
            return
        if not current or current["dpid"] != dpid or current["port"] != in_port:
            self.host_db[ip] = {"mac": mac, "dpid": dpid, "port": in_port}
            if ip not in self.group_id_map:
                self.group_id_map[ip] = len(self.group_id_map) + 1
            self.logger.info(
                f"[+] Dynamic Host Discovery: Nhận diện {ip} (MAC: {mac}) tại Switch DPID={dpid}, Port={in_port}"
            )
            self.install_local_host_rules(dpid)
            self.install_ecmp_for_single_host(ip)
            if getattr(self, "fabric_vlan_path_id_enabled", False):
                self._sync_proxy_host_ports()

            # Cài bổ sung luật bắt Table 0 Priority 50 cho host_port mới
            datapath = self.datapaths.get(dpid)
            if datapath:
                parser = datapath.ofproto_parser
                ofproto = datapath.ofproto
                for l4_proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP):
                    m_hp = parser.OFPMatch(in_port=in_port, eth_type=ether.ETH_TYPE_IP, ip_proto=l4_proto)
                    self.add_flow(
                        datapath,
                        priority=50,
                        match=m_hp,
                        actions=[parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)],
                        table_id=0
                    )

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        """
        Tác dụng  : Xử lý các gói tin đầu tiên gửi lên Controller qua sự kiện Packet-In.
        Mô tả     : Bỏ qua LLDP; trả lời trực tiếp ARP Request bằng Proxy ARP; đối với gói TCP/UDP
                    đầu tiên thì sinh định danh flow_instance_id, cài cặp luật 5-tuple đối xứng
                    Priority 150, đặt lịch truy vấn sớm 8ms (Sub-10ms Early Probe) và đẩy trả PacketOut.
        Gọi bởi   : Ryu Event Loop khi Switch gửi bản tin OFPT_PACKET_IN (MAIN_DISPATCHER).
        Đầu vào   : ev (EventOFPPacketIn) — sự kiện chứa gói tin và metadata cổng vào.
        Đầu ra    : None. Side effect: gửi ARP Reply hoặc cài đặt Bi-flow + gửi OFPPacketOut.
        """
        msg = ev.msg
        datapath = msg.datapath
        dpid = datapath.id
        in_port = msg.match['in_port']

        src_mac = None
        eth_type = 0
        ip_src = None
        ip_dst = None
        ip_proto = 0
        src_port = 0
        dst_port = 0
        tcp_pkt = None
        used_fast_parser = False

        if getattr(self, "fast_struct_parser", False) and msg.data:
            fp = _fast_parse_eth_l3_l4(msg.data)
            if fp is not None:
                eth_type, src_mac, _dst_mac, ip_src, ip_dst, ip_proto, src_port, dst_port, tcp_pkt = fp
                if eth_type == ether.ETH_TYPE_LLDP:
                    return
                if eth_type == 0x0800 and ip_src is not None:
                    used_fast_parser = True

        if not used_fast_parser:
            pkt = packet.Packet(msg.data)
            eth = pkt.get_protocols(ethernet.ethernet)[0]
            eth_type = eth.ethertype
            src_mac = eth.src

            if eth_type == ether.ETH_TYPE_LLDP:
                return

            # 3.1. Xử lý bản tin ARP bằng Proxy ARP + Dynamic Host Learning
            arp_pkt = pkt.get_protocol(arp.arp)
            if arp_pkt:
                src_ip = arp_pkt.src_ip
                dst_ip = arp_pkt.dst_ip
                self.learn_host(src_ip, src_mac, dpid, in_port)

                if arp_pkt.opcode == arp.ARP_REQUEST:
                    if dst_ip in self.host_db:
                        target_mac = self.host_db[dst_ip]["mac"]
                        self.send_arp_reply(datapath, in_port, src_mac, src_ip, target_mac, dst_ip)
                return

            ip_pkt = pkt.get_protocol(ipv4.ipv4)
            if ip_pkt:
                ip_src = ip_pkt.src
                ip_dst = ip_pkt.dst
                ip_proto = ip_pkt.proto
                tcp_pkt = pkt.get_protocol(tcp.tcp)
                udp_pkt = pkt.get_protocol(udp.udp)
                if tcp_pkt:
                    src_port = tcp_pkt.src_port
                    dst_port = tcp_pkt.dst_port
                elif udp_pkt:
                    src_port = udp_pkt.src_port
                    dst_port = udp_pkt.dst_port

        # 3.2. Xử lý gói tin IPv4: Cài đặt 5-tuple Bi-flow đối xứng trên cả Egress và Ingress Switch
        if ip_src is not None:
            src_ip = ip_src
            dst_ip = ip_dst
            proto = ip_proto
            self.learn_host(src_ip, src_mac, dpid, in_port)

            if src_port > 0 and dst_port > 0:
                # [CHANGED] Phân tách rõ Gói khởi tạo đầu tiên (is_first_pkt) và Gói bản sao Dual-Instruction Tap
                biflow_signature = tuple(sorted([(src_ip, src_port), (dst_ip, dst_port)])) + (proto,)
                now_ts = time.time()
                prev_info = self.installed_biflows.get(biflow_signature)
                is_first_pkt = (
                    prev_info is None
                    or (isinstance(prev_info, dict) and prev_info.get("removed_dirs", 0) >= 2)
                    or (now_ts - (prev_info.get("t_birth", 0) if isinstance(prev_info, dict) else prev_info)) >= 30.0
                )
                pkt_wire_len = int(getattr(msg, "total_len", 0) or (len(msg.data) if msg.data else 0))

                if is_first_pkt:
                    now_ts_ms = int(now_ts * 1000)
                    flow_instance_id = f"flow_{src_ip}_{src_port}_{dst_ip}_{dst_port}_{proto}_{now_ts_ms}"
                    if len(self.installed_biflows) > 10000:
                        cutoff_bf = now_ts - 60.0
                        self.installed_biflows = {
                            k: v for k, v in self.installed_biflows.items()
                            if (v.get("t_birth", 0) if isinstance(v, dict) else v) >= cutoff_bf
                        }
                    self.installed_biflows[biflow_signature] = {
                        "flow_instance_id": flow_instance_id,
                        "src_ip": src_ip,
                        "dst_ip": dst_ip,
                        "src_port": src_port,
                        "dst_port": dst_port,
                        "proto": proto,
                        "ingress_dpid": dpid,
                        "t_birth": now_ts,
                        "removed_dirs": 0
                    }

                    # Đảm bảo đã có ECMP group cho dst_ip
                    if (dpid, self.group_id_map.get(dst_ip, 0)) not in self.installed_groups:
                        self.install_ecmp_for_single_host(dst_ip)

                    # [CHANGED] Cài đặt cặp Flow Rule 5-tuple đối xứng tại Table 0:
                    # Khi #10 eBPF Early Classifier bật (và không chạy Shadow-Mode), tắt hoàn toàn Dual-Instruction Tap!
                    skip_tap_for_ebpf = bool(
                        getattr(self, "ebpf_early_classifier_enabled", False)
                        and not getattr(self, "ebpf_shadow_mode", False)
                    )
                    enable_tap = (not skip_tap_for_ebpf) and (proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP))
                    self.install_symmetric_biflow(
                        datapath, dpid, src_ip, dst_ip, src_port, dst_port, proto, enable_tap=enable_tap
                    )
                    self.cut_through_promoted.discard((dpid, biflow_signature))
                    self.harvested_flows.discard((dpid, biflow_signature))
                    self.dormant_flows.pop((dpid, biflow_signature), None)
                    self.awakened_flows.pop((dpid, biflow_signature), None)
                    self.early_micro_stats.pop((dpid, biflow_signature), None)
                    sw_tails = self.pending_tail_probes.get(dpid)
                    if sw_tails:
                        sw_tails.pop(biflow_signature, None)
                    t1_flow_init_done = time.time()

                    # Ghi nhận DUY NHẤT gói #1 vào packet_in_accounting (để cộng bù đúng 1 gói vào FlowRemoved cuối đời)
                    if pkt_wire_len > 0:
                        if len(self.packet_in_accounting) > 10000:
                            cutoff_ts = now_ts - 60.0
                            self.packet_in_accounting = {
                                k: v for k, v in self.packet_in_accounting.items() if v[2] >= cutoff_ts
                            }
                        if len(self.early_tap_accounting) > 10000:
                            cutoff_ts = now_ts - 60.0
                            self.early_tap_accounting = {
                                k: v for k, v in self.early_tap_accounting.items() if v[2] >= cutoff_ts
                            }
                        acct_key = (dpid, src_ip, dst_ip, src_port, dst_port, proto)
                        self.packet_in_accounting[acct_key] = [pkt_wire_len, 1, now_ts]
                        self.early_tap_accounting[acct_key] = [pkt_wire_len, 1, now_ts]
                        self._record_micro_packet(dpid, biflow_signature, now_ts, pkt_wire_len, True, tcp_pkt)

                    if len(self.early_probe_timestamps) > 10000:
                        self.early_probe_timestamps.clear()
                    self.early_probe_timestamps[(dpid, biflow_signature)] = {
                        "t0_packet_in": now_ts,
                        "t1_flow_init_done": t1_flow_init_done,
                        "t2_probe_req_sent": 0.0
                    }

                    # [ZERO-FLOWSTATS] Luồng TCP và UDP đi thẳng vào Awakened Tap (0 OFPFlowStatsRequest):
                    # chờ payload (TCP) hoặc thức dậy ngay từ gói #1 (UDP không có bắt tay) để mở cửa sổ 8ms + 8ms thuần RAM.
                    if enable_tap and proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) and getattr(self, "zero_flowstats_tcp_enabled", True):
                        single_th = getattr(self, "handshake_single_dir_bytes", 140)
                        if proto == inet.IPPROTO_UDP or pkt_wire_len > single_th:
                            # Tầng 0: sửa lỗi UDP t2 = t0 < t1 (đảm bảo t2 >= t1 để không đếm đúp stage1 vào stage3)
                            t2_wake = max(t1_flow_init_done, now_ts)
                            self.early_probe_timestamps[(dpid, biflow_signature)]["t2_probe_req_sent"] = t2_wake
                            self.awakened_flows[(dpid, biflow_signature)] = {
                                "t_data_start": t2_wake,
                                "flow_instance_id": flow_instance_id,
                                "src_ip": src_ip,
                                "dst_ip": dst_ip,
                                "src_port": src_port,
                                "dst_port": dst_port,
                                "proto": proto,
                                "datapath": datapath,
                                "t0_birth": now_ts,
                            }
                            hub.spawn_after(
                                self.awakened_window_sec,
                                self._harvest_awakened_flow,
                                datapath,
                                dpid,
                                biflow_signature,
                                "timer_8ms",
                            )
                        else:
                            self.dormant_flows[(dpid, biflow_signature)] = {
                                "t_dormant": now_ts,
                                "flow_instance_id": flow_instance_id,
                                "src_ip": src_ip,
                                "dst_ip": dst_ip,
                                "src_port": src_port,
                                "dst_port": dst_port,
                                "proto": proto,
                                "datapath": datapath,
                                "t0_birth": now_ts,
                            }
                    elif not skip_tap_for_ebpf:
                        # Đăng ký truy vấn sớm Sub-10ms (8ms kể từ khi luồng xuất hiện) cho giao thức khác trên Ingress Switch
                        sw_probes = self.pending_early_probes.setdefault(dpid, {})
                        if len(sw_probes) > 5000:
                            cutoff_p = now_ts - 10.0
                            self.pending_early_probes[dpid] = {
                                k: v for k, v in sw_probes.items() if v[0] >= cutoff_p
                            }
                            sw_probes = self.pending_early_probes[dpid]
                        # Lưu thông tin theo dõi vi mô: (t_start, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto, last_tot_bytes, stagnant_rounds, round_count)
                        sw_probes[biflow_signature] = (now_ts, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto, 0, 0, 0)
                        if dpid not in self.active_early_timers:
                            self.active_early_timers.add(dpid)
                            hub.spawn_after(EARLY_PROBE_DELAY_SEC, self._fire_early_probe, datapath, dpid)
                else:
                    # [CHANGED] Gói thứ 2..N từ Dual-Instruction Tap trên Ingress Switch:
                    # Switch đã tự chuyển tiếp gói tin ở Kernel qua GotoTable(1), do đó Ryu chỉ cộng bộ đếm
                    # early_tap_accounting và TUYỆT ĐỐI KHÔNG gửi OFPPacketOut (triệt tiêu 100% gói trùng & đảo thứ tự TCP).
                    orig_ingress_dpid = prev_info.get("ingress_dpid", dpid) if isinstance(prev_info, dict) else dpid
                    if dpid == orig_ingress_dpid:
                        if (dpid, biflow_signature) in self.cut_through_promoted:
                            return
                        if proto not in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) and (dpid, biflow_signature) in self.harvested_flows:
                            return
                        if pkt_wire_len > 0:
                            acct_key = (dpid, src_ip, dst_ip, src_port, dst_port, proto)
                            prev_tap = self.early_tap_accounting.get(acct_key)
                            if prev_tap:
                                prev_tap[0] += pkt_wire_len
                                prev_tap[1] += 1
                                prev_tap[2] = now_ts
                            else:
                                self.early_tap_accounting[acct_key] = [pkt_wire_len, 1, now_ts]

                            o_s_ip = prev_info.get("src_ip", src_ip) if isinstance(prev_info, dict) else src_ip
                            o_d_ip = prev_info.get("dst_ip", dst_ip) if isinstance(prev_info, dict) else dst_ip
                            o_s_pt = prev_info.get("src_port", src_port) if isinstance(prev_info, dict) else src_port
                            o_d_pt = prev_info.get("dst_port", dst_port) if isinstance(prev_info, dict) else dst_port
                            is_fwd_pkt = (src_ip == o_s_ip and src_port == o_s_pt)
                            if (dpid, biflow_signature) not in self.harvested_flows:
                                self._record_micro_packet(dpid, biflow_signature, now_ts, pkt_wire_len, is_fwd_pkt, tcp_pkt)

                            tf_f = self.early_tap_accounting.get((dpid, o_s_ip, o_d_ip, o_s_pt, o_d_pt, proto), (0, 0, 0.0))
                            tf_b = self.early_tap_accounting.get((dpid, o_d_ip, o_s_ip, o_d_pt, o_s_pt, proto), (0, 0, 0.0))
                            tot_tap_bytes = tf_f[0] + tf_b[0]
                            tot_tap_pkts = tf_f[1] + tf_b[1]
                            fin_rst_seen = bool(tcp_pkt and (tcp_pkt.bits & 0x05))
                            f_key = (dpid, o_s_ip, o_d_ip, o_s_pt, o_d_pt, proto)
                            if fin_rst_seen:
                                gm = self.flow_gate_meta.setdefault(f_key, {})
                                gm["fin_rst_seen"] = 1
                                gm["last_ts"] = now_ts

                            # [CHANGED] KIẾN TRÚC PAYLOAD-AWAKENED 8ms WINDOW:
                            # Nếu luồng đang trong trạng thái Dormant (chờ sau bắt tay TCP),
                            # kiểm tra sự xuất hiện của gói dữ liệu payload đầu tiên để "Đánh thức" luồng
                            if (dpid, biflow_signature) in self.dormant_flows:
                                single_th = getattr(self, "handshake_single_dir_bytes", 140)
                                pull_wire_th = getattr(self, "pull_request_wire_bytes", 230)
                                # Nhận diện payload cho cả Client-Push (tf_f > 230B hoặc pkt_wire_len > 140B)
                                # và Client-Pull (tf_b > 140B khi Server bắt đầu trả dữ liệu)
                                if (pkt_wire_len > single_th or tot_tap_bytes > pull_wire_th or tf_f[0] > pull_wire_th or tf_b[0] > single_th):
                                    dorm_info = self.dormant_flows.pop((dpid, biflow_signature), None)
                                    if dorm_info:
                                        ep_ts = self.early_probe_timestamps.get((dpid, biflow_signature))
                                        if ep_ts is not None:
                                            ep_ts["t2_probe_req_sent"] = now_ts
                                        self.awakened_flows[(dpid, biflow_signature)] = {
                                            "t_data_start": now_ts,
                                            "flow_instance_id": dorm_info.get("flow_instance_id"),
                                            "src_ip": o_s_ip,
                                            "dst_ip": o_d_ip,
                                            "src_port": o_s_pt,
                                            "dst_port": o_d_pt,
                                            "proto": proto,
                                            "datapath": datapath,
                                            "t0_birth": dorm_info.get("t0_birth", now_ts)
                                        }
                                        # Đặt lịch vi mô thu hoạch chính xác sau awakened_window_sec (8ms)
                                        hub.spawn_after(
                                            self.awakened_window_sec,
                                            self._harvest_awakened_flow,
                                            datapath,
                                            dpid,
                                            biflow_signature,
                                            "timer_8ms"
                                        )

                            # [CHANGED] Kiểm tra Trần bùng nổ (Burst Ceiling): Nếu lưu lượng tích lũy vượt ngưỡng
                            # thì thu hoạch Beat 1 tức thì mà không cần chờ hết chu kỳ hẹn giờ 8ms
                            if proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) and (dpid, biflow_signature) not in self.harvested_flows:
                                if (tot_tap_bytes >= self.burst_bytes_ceiling or tot_tap_pkts >= self.burst_packet_ceiling):
                                    self._harvest_awakened_flow(datapath, dpid, biflow_signature, reason="burst_ceiling")
                            elif proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) and (dpid, biflow_signature) in self.harvested_flows:
                                self._handle_post_beat1_tcp_tap_packet(
                                    datapath, dpid, biflow_signature,
                                    o_s_ip, o_d_ip, o_s_pt, o_d_pt, proto,
                                    tot_tap_bytes, fin_rst_seen, now_ts
                                )
                        return

            # Chuyển tiếp gói tin đầu tiên (TCP SYN / UDP Pkt #1) ngay sau khi FlowMod Priority 150 đã được nạp
            if dst_ip in self.host_db:
                target_dpid = self.host_db[dst_ip]["dpid"]
                if dpid == target_dpid:
                    out_port = self.host_db[dst_ip]["port"]
                else:
                    # Tra cứu O(1) từ next_hop_cache; chỉ giải Dijkstra khi cache trống (lần đầu / vừa đổi topo)
                    out_port = self.next_hop_cache.get((dpid, target_dpid))
                    if out_port is None:
                        if not (self.topo_graph.has_node(dpid) and self.topo_graph.has_node(target_dpid)):
                            return
                        try:
                            p = nx.shortest_path(self.topo_graph, source=dpid, target=target_dpid)
                            out_port = self.topo_graph[dpid][p[1]]["port"]
                            self.next_hop_cache[(dpid, target_dpid)] = out_port
                        except Exception:
                            # [CHANGED] Bỏ qua chuyển tiếp nếu đồ thị chưa có đường đi giữa 2 switch
                            return

                actions = [datapath.ofproto_parser.OFPActionOutput(out_port)]
                out = datapath.ofproto_parser.OFPPacketOut(
                    datapath=datapath,
                    buffer_id=datapath.ofproto.OFP_NO_BUFFER,
                    in_port=in_port,
                    actions=actions,
                    data=msg.data
                )
                datapath.send_msg(out)

    def install_symmetric_biflow(
        self, ingress_dp, ingress_dpid, src_ip, dst_ip, src_port, dst_port, proto, enable_tap=False
    ):
        """
        Tác dụng  : Cài đặt cặp luật 5-tuple đối xứng (Priority 150) tại Table 0 trên Egress và Ingress Switch.
        Mô tả     : Tạo 2 luật khớp chiều đi (forward) và chiều về (backward) chuyển tiếp sang Table 1;
                    khi enable_tap=True trên Ingress Switch (luồng TCP mới), gắn chỉ thị kép
                    [ApplyActions(Output(CONTROLLER, 128)), GotoTable(1)] để bắt chính xác sbytes/dbytes
                    ngay trong cửa sổ Sub-10ms mà không bị chặn bởi chu kỳ 500ms của OVS Revalidator.
        Gọi bởi   : packet_in_handler() khi phát hiện luồng TCP/UDP mới.
        Đầu vào   : ingress_dp (ryu.Datapath) — đối tượng datapath của Ingress Switch.
                    ingress_dpid (int) — mã DPID của Ingress Switch.
                    src_ip (str), dst_ip (str) — địa chỉ IPv4 nguồn và đích.
                    src_port (int), dst_port (int) — cổng L4 nguồn và đích.
                    proto (int) — mã giao thức IP (TCP=6, UDP=17).
                    enable_tap (bool) — bật chế độ sao chép 128B header đầu đời lên Controller.
        Đầu ra    : None. Side effect: gửi các bản tin OFPFlowMod xuống Egress và Ingress Switch.
        """
        target_switches = []

        egress_dpid = self.host_db.get(dst_ip, {}).get("dpid")
        if egress_dpid and egress_dpid != ingress_dpid and egress_dpid in self.datapaths:
            target_switches.append((egress_dpid, self.datapaths[egress_dpid]))

        target_switches.append((ingress_dpid, ingress_dp))

        for sw_dpid, dp in target_switches:
            parser = dp.ofproto_parser
            ofproto = dp.ofproto

            m_fwd = self._build_l4_match(parser, proto, src_ip, dst_ip, src_port, dst_port)
            m_bwd = self._build_l4_match(parser, proto, dst_ip, src_ip, dst_port, src_port)
            if not m_fwd or not m_bwd:
                continue

            is_ingress = (sw_dpid == ingress_dpid)
            if is_ingress and enable_tap and proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP):
                # [CHANGED] Chỉ thị kép (Dual-Instruction Tap): snaplen 74B (TTS #1) hoặc 128B (legacy)
                snaplen = int(getattr(self, "tap_snaplen_bytes", 128))
                tap_act = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, snaplen)]
                fwd_inst = [
                    parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, tap_act),
                    parser.OFPInstructionGotoTable(1)
                ]
                bwd_inst = [
                    parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, tap_act),
                    parser.OFPInstructionGotoTable(1)
                ]
            else:
                # Tại Table 0: Chuyển tiếp thẳng sang Table 1 để xử lý định tuyến FIB/ECMP mà không cần qua Controller
                fwd_inst = [parser.OFPInstructionGotoTable(1)]
                bwd_inst = [parser.OFPInstructionGotoTable(1)]

            # PHÒNG THỦ CHỐNG TRÙNG LẶP: Chỉ Ingress Switch mới kích hoạt cờ OFPFF_SEND_FLOW_REM!
            # Egress Switch chỉ chuyển tiếp (flags=0) để tránh sinh bản tin FlowRemoved kép
            flow_flags = ofproto.OFPFF_SEND_FLOW_REM if is_ingress else 0
            self.add_flow(
                dp, priority=150, match=m_fwd, actions=[],
                instructions=fwd_inst, idle_timeout=2, flags=flow_flags, table_id=0, cookie=0x150
            )
            self.add_flow(
                dp, priority=150, match=m_bwd, actions=[],
                instructions=bwd_inst, idle_timeout=2, flags=flow_flags, table_id=0, cookie=0x150
            )

    def promote_biflow_cut_through(self, dp, src_ip, dst_ip, src_port, dst_port, proto):
        """
        Tác dụng  : Thăng cấp luồng TCP/UDP trên Ingress Switch từ chế độ Tap sang Cut-Through thuần phần cứng.
        Mô tả     : Sử dụng OFPFC_MODIFY_STRICT để cập nhật chỉ thị của cặp luật 5-tuple Priority 150
                    tại Table 0 về thuần [OFPInstructionGotoTable(1)] (ngắt OFPP_CONTROLLER) ngay sau khi
                    thu hoạch xong đặc trưng bắt sớm, bảo toàn 100% bộ đếm byte_count/packet_count tại OVS.
        Gọi bởi   : packet_in_handler() và early_flow_stats_reply_handler().
        Đầu vào   : dp (ryu.Datapath) — đối tượng datapath của Ingress Switch.
                    src_ip (str), dst_ip (str) — địa chỉ IPv4 nguồn và đích.
                    src_port (int), dst_port (int) — cổng L4 nguồn và đích.
                    proto (int) — mã giao thức IP (TCP=6, UDP=17).
        Đầu ra    : None. Side effect: gửi 2 bản tin OFPFlowMod (OFPFC_MODIFY_STRICT) xuống Ingress Switch.
        """
        if not dp or proto not in (inet.IPPROTO_TCP, inet.IPPROTO_UDP):
            return
        parser = dp.ofproto_parser
        ofproto = dp.ofproto
        m_fwd = self._build_l4_match(parser, proto, src_ip, dst_ip, src_port, dst_port)
        m_bwd = self._build_l4_match(parser, proto, dst_ip, src_ip, dst_port, src_port)
        if not m_fwd or not m_bwd:
            return
        cut_inst = [parser.OFPInstructionGotoTable(1)]
        for m in (m_fwd, m_bwd):
            mod = parser.OFPFlowMod(
                datapath=dp,
                cookie=0x150,
                table_id=0,
                command=ofproto.OFPFC_MODIFY_STRICT,
                priority=150,
                match=m,
                instructions=cut_inst,
                idle_timeout=2,
                hard_timeout=0,
                flags=ofproto.OFPFF_SEND_FLOW_REM
            )
            dp.send_msg(mod)

    def send_arp_reply(self, datapath, port, dst_mac, dst_ip, src_mac, src_ip):
        """
        Tác dụng  : Đóng gói và gửi bản tin ARP Reply trực tiếp từ Controller (Proxy ARP).
        Mô tả     : Khởi tạo khung Ethernet + ARP Reply chứa địa chỉ MAC đích tra cứu từ self.host_db
                    và đẩy xuống cổng in_port của Switch yêu cầu thông qua OFPPacketOut.
        Gọi bởi   : packet_in_handler() khi nhận được bản tin ARP_REQUEST.
        Đầu vào   : datapath (ryu.Datapath) — switch gửi yêu cầu ARP.
                    port (int) — cổng vật lý để xuất gói ARP Reply.
                    dst_mac (str), dst_ip (str) — MAC và IP của host đang hỏi ARP.
                    src_mac (str), src_ip (str) — MAC và IP của mục tiêu cần trả lời.
        Đầu ra    : None. Side effect: gửi bản tin OFPPacketOut.
        """
        pkt = packet.Packet()
        pkt.add_protocol(ethernet.ethernet(
            ethertype=ether.ETH_TYPE_ARP,
            dst=dst_mac,
            src=src_mac
        ))
        pkt.add_protocol(arp.arp(
            opcode=arp.ARP_REPLY,
            src_mac=src_mac,
            src_ip=src_ip,
            dst_mac=dst_mac,
            dst_ip=dst_ip
        ))
        pkt.serialize()

        actions = [datapath.ofproto_parser.OFPActionOutput(port)]
        out = datapath.ofproto_parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=datapath.ofproto.OFP_NO_BUFFER,
            in_port=datapath.ofproto.OFPP_CONTROLLER,
            actions=actions,
            data=pkt.data
        )
        datapath.send_msg(out)

    # ==========================================================================
    # 3.3. TIẾP NHẬN SỰ KIỆN ĐẨY EVENT_OFP_FLOW_REMOVED & IPC STREAMING DAEMON
    # ==========================================================================
    @set_ev_cls(ofp_event.EventOFPFlowRemoved, MAIN_DISPATCHER)
    def flow_removed_handler(self, ev):
        """
        Tác dụng  : Đón sự kiện đẩy OpenFlow EventOFPFlowRemoved khi luồng kết thúc trên Ingress Switch.
        Mô tả     : Bóc tách 5-tuple, trừ bù thời gian chờ idle_timeout (2.0s), cộng bù dung lượng
                    gói đầu tiên từ packet_in_accounting, bảo toàn thông tin khởi tạo (orig_src_ip)
                    cho cả hai chiều FlowRemoved và đẩy bản ghi hoàn tất vào telemetry_queue.
        Gọi bởi   : Ryu Event Loop khi Switch gửi bản tin OFPT_FLOW_REMOVED.
        Đầu vào   : ev (EventOFPFlowRemoved) — sự kiện chứa thống kê byte/packet/duration cuối vòng đời luồng.
        Đầu ra    : None. Đưa bản ghi sự kiện FLOW_REMOVED vào self.telemetry_queue.
        """
        msg = ev.msg
        dp = msg.datapath
        dpid = dp.id
        m = msg.match
        s_ip = m.get("ipv4_src") or m.get("nw_src")
        d_ip = m.get("ipv4_dst") or m.get("nw_dst")
        if not (s_ip and d_ip):
            return

        proto = int(m.get("ip_proto") or m.get("nw_proto") or 0)
        s_pt = int(m.get("tcp_src") or m.get("udp_src") or m.get("tp_src") or 0)
        d_pt = int(m.get("tcp_dst") or m.get("udp_dst") or m.get("tp_dst") or 0)
        cookie = int(getattr(msg, "cookie", 0) or 0)

        now_ts = time.time()
        now_str_us = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S.%f")
        now_ts_ms = int(now_ts * 1000)

        # Bù trôi idle_timeout khi bị xóa do hết hạn IDLE_TIMEOUT (2.0s cho 0x150, idle_to cho 0x1000/0x950)
        dur_raw = float(msg.duration_sec) + float(msg.duration_nsec) / 1e9
        if msg.reason == dp.ofproto.OFPRR_IDLE_TIMEOUT:
            default_idle = float(getattr(self, "gated_flowmod_idle_timeout", 60)) if cookie in (0x1000, 0x950) else 2.0
            idle_to = float(msg.idle_timeout) if hasattr(msg, "idle_timeout") and msg.idle_timeout > 0 else default_idle
            true_dur = max(dur_raw - idle_to, 0.001)
            t_end_true = max(now_ts - idle_to, 0.0)
        else:
            true_dur = max(dur_raw, 0.001)
            t_end_true = now_ts

        biflow_sig = tuple(sorted([(s_ip, s_pt), (d_ip, d_pt)])) + (proto,) if (s_pt > 0 and d_pt > 0) else None
        steered_meta_map = getattr(self, "steered_biflow_meta", None)
        if not isinstance(steered_meta_map, dict):
            steered_meta_map = {}
            self.steered_biflow_meta = steered_meta_map

        # Nhánh 1: Luật Egress NFV Proxy (Priority 950, cookie=0x950) — phát sự kiện giám sát, KHÔNG cộng đè byte vào 0x1000
        if cookie == 0x950:
            self._egress_flow_removed_count = int(getattr(self, "_egress_flow_removed_count", 0)) + 1
            meta_ref = (self.installed_biflows.get(biflow_sig) if biflow_sig else None) or (
                steered_meta_map.get(biflow_sig) if biflow_sig else None
            )
            if isinstance(meta_ref, dict):
                flow_instance_id = meta_ref.get(
                    "flow_instance_id",
                    f"flow_{min(s_ip, d_ip)}_{min(s_pt, d_pt)}_{max(s_ip, d_ip)}_{max(s_pt, d_pt)}_{proto}_{now_ts_ms}",
                )
                orig_src_ip = meta_ref.get("src_ip", s_ip)
                orig_dst_ip = meta_ref.get("dst_ip", d_ip)
                orig_src_pt = meta_ref.get("src_port", s_pt)
                orig_dst_pt = meta_ref.get("dst_port", d_pt)
                t_birth = float(meta_ref.get("t_birth", max(t_end_true - true_dur, 0.0)))
            else:
                flow_instance_id = f"flow_{min(s_ip, d_ip)}_{min(s_pt, d_pt)}_{max(s_ip, d_ip)}_{max(s_pt, d_pt)}_{proto}_{now_ts_ms}"
                orig_src_ip, orig_dst_ip, orig_src_pt, orig_dst_pt = s_ip, d_ip, s_pt, d_pt
                t_birth = max(t_end_true - true_dur, 0.0)
            eg_rec = {
                "type": "FLOW_REMOVED",
                "cookie": 0x950,
                "is_steered_rule": False,
                "is_egress_rule": True,
                "expect_steered_followup": False,
                "flow_instance_id": flow_instance_id,
                "orig_src_ip": orig_src_ip,
                "orig_dst_ip": orig_dst_ip,
                "orig_src_port": orig_src_pt,
                "orig_dst_port": orig_dst_pt,
                "dpid": dpid,
                "src_ip": s_ip,
                "dst_ip": d_ip,
                "src_port": s_pt,
                "dst_port": d_pt,
                "proto": proto,
                "bytes": int(msg.byte_count),
                "pkts": int(msg.packet_count),
                "dur": round(true_dur, 6),
                "reason": int(msg.reason),
                "timestamp": now_ts,
                "t_end_epoch": round(t_end_true, 6),
                "timestamp_str": now_str_us,
                "timestamp_epoch_ms": now_ts_ms,
                "start_time_epoch": round(t_birth, 6),
                "start_time_str": datetime.fromtimestamp(t_birth).strftime("%Y-%m-%d %H:%M:%S.%f"),
            }
            try:
                self.telemetry_queue.put_nowait(eg_rec)
            except Exception:
                pass
            return

        # Nhánh 2: Luật Ingress bẻ lái Voi (Priority 1000, cookie=0x1000) — báo toàn bộ byte/packet hậu bẻ lái
        if cookie == 0x1000:
            steered_meta = steered_meta_map.pop(biflow_sig, None) if biflow_sig else None
            biflow_info = (self.installed_biflows.get(biflow_sig) if biflow_sig else None) or steered_meta
            eff_dst_dpid = int(steered_meta.get("eff_dst_dpid", 0)) if isinstance(steered_meta, dict) else int(
                self.host_db.get(d_ip, {}).get("dpid", 0)
            )
            if hasattr(self, "_delete_proxy_flow_rule"):
                self._delete_proxy_flow_rule(
                    src_dpid=dpid,
                    dst_dpid=eff_dst_dpid,
                    src_ip=s_ip,
                    dst_ip=d_ip,
                    src_port=s_pt,
                    dst_port=d_pt,
                    proto=proto,
                )
            for clean_dpid in {dpid, eff_dst_dpid}:
                if clean_dpid <= 0:
                    continue
                for fk_pair in (
                    (clean_dpid, s_ip, d_ip, s_pt, d_pt, proto),
                    (clean_dpid, d_ip, s_ip, d_pt, s_pt, proto),
                ):
                    self.elephant_candidates.pop(fk_pair, None)
                    self.flow_total_bytes.pop(fk_pair, None)
                    self.flow_gate_meta.pop(fk_pair, None)
                    self.gated_steered_flows.discard(fk_pair)

            if isinstance(biflow_info, dict) and "t_birth" in biflow_info:
                t_birth = float(biflow_info["t_birth"])
            else:
                t_birth = max(t_end_true - true_dur, 0.0)
            start_time_epoch = round(t_birth, 6)
            eff_dur = max(t_end_true - t_birth, true_dur, 0.001)

            if isinstance(biflow_info, dict):
                flow_instance_id = biflow_info.get(
                    "flow_instance_id",
                    f"flow_{min(s_ip, d_ip)}_{min(s_pt, d_pt)}_{max(s_ip, d_ip)}_{max(s_pt, d_pt)}_{proto}_{now_ts_ms}",
                )
                orig_src_ip = biflow_info.get("src_ip", s_ip)
                orig_dst_ip = biflow_info.get("dst_ip", d_ip)
                orig_src_pt = biflow_info.get("src_port", s_pt)
                orig_dst_pt = biflow_info.get("dst_port", d_pt)
            else:
                flow_instance_id = f"flow_{min(s_ip, d_ip)}_{min(s_pt, d_pt)}_{max(s_ip, d_ip)}_{max(s_pt, d_pt)}_{proto}_{now_ts_ms}"
                orig_src_ip, orig_dst_ip, orig_src_pt, orig_dst_pt = s_ip, d_ip, s_pt, d_pt

            event_rec = {
                "type": "FLOW_REMOVED",
                "cookie": 0x1000,
                "is_steered_rule": True,
                "is_egress_rule": False,
                "expect_steered_followup": False,
                "flow_instance_id": flow_instance_id,
                "orig_src_ip": orig_src_ip,
                "orig_dst_ip": orig_dst_ip,
                "orig_src_port": orig_src_pt,
                "orig_dst_port": orig_dst_pt,
                "dpid": dpid,
                "src_ip": s_ip,
                "dst_ip": d_ip,
                "src_port": s_pt,
                "dst_port": d_pt,
                "proto": proto,
                "bytes": int(msg.byte_count),
                "pkts": int(msg.packet_count),
                "dur": round(eff_dur, 6),
                "reason": int(msg.reason),
                "timestamp": now_ts,
                "t_end_epoch": round(t_end_true, 6),
                "timestamp_str": now_str_us,
                "timestamp_epoch_ms": now_ts_ms,
                "start_time_epoch": start_time_epoch,
                "start_time_str": datetime.fromtimestamp(start_time_epoch).strftime("%Y-%m-%d %H:%M:%S.%f"),
            }
            try:
                self.telemetry_queue.put_nowait(event_rec)
            except Exception:
                pass
            return

        # Nhánh 3: Luật 5-tuple cơ sở (Priority 150, cookie=0x150 hoặc 0)
        # Bảo toàn installed_biflows qua sự kiện FlowRemoved thứ nhất để cả 2 chiều đều lấy đúng orig_src_ip & flow_instance_id
        has_active_steer = bool(biflow_sig and biflow_sig in steered_meta_map)
        biflow_info = None
        if biflow_sig is not None:
            biflow_info = self.installed_biflows.get(biflow_sig)
            if isinstance(biflow_info, dict):
                biflow_info["removed_dirs"] = int(biflow_info.get("removed_dirs", 0)) + 1
                if biflow_info["removed_dirs"] >= 2:
                    self.installed_biflows.pop(biflow_sig, None)
                    self.cut_through_promoted.discard((dpid, biflow_sig))
                    self.dormant_flows.pop((dpid, biflow_sig), None)
                    self.awakened_flows.pop((dpid, biflow_sig), None)
                    self.early_micro_stats.pop((dpid, biflow_sig), None)
                    self.harvested_flows.discard((dpid, biflow_sig))
            elif has_active_steer:
                biflow_info = steered_meta_map.get(biflow_sig)

            # Chỉ xóa trạng thái Two-Stage Gated Steering khi luồng KHÔNG còn chạy trên luật Priority 1000
            if not has_active_steer:
                for fk_pair in (
                    (dpid, s_ip, d_ip, s_pt, d_pt, proto),
                    (dpid, d_ip, s_ip, d_pt, s_pt, proto),
                ):
                    self.elephant_candidates.pop(fk_pair, None)
                    self.flow_total_bytes.pop(fk_pair, None)
                    self.flow_gate_meta.pop(fk_pair, None)
                    self.gated_steered_flows.discard(fk_pair)
            # Nếu luồng cực ngắn chưa kịp bắn early probe thì dọn dẹp
            sw_probes = self.pending_early_probes.get(dpid)
            if sw_probes:
                sw_probes.pop(biflow_sig, None)
            # Nếu luồng vẫn đang chờ Nhịp 2 mà đã FlowRemoved sớm -> xả ngay với cờ tail_finished_early=1 (0 mất dữ liệu)
            sw_tails = self.pending_tail_probes.get(dpid)
            if sw_tails and biflow_sig in sw_tails:
                tail_item = sw_tails.pop(biflow_sig, None)
                if tail_item:
                    self._apply_tail_stats_and_emit(tail_item, None, time.time(), finished_early=True)

        # [DEFENSIVE] Trích xuất mốc sinh luồng t_birth ở độ phân giải Microsecond với cơ chế Fallback phòng thủ
        if biflow_info and isinstance(biflow_info, dict) and "t_birth" in biflow_info:
            t_birth = float(biflow_info["t_birth"])
        else:
            t_birth = max(t_end_true - true_dur, 0.0)
        start_time_epoch = round(t_birth, 6)

        if biflow_info and isinstance(biflow_info, dict):
            flow_instance_id = biflow_info.get(
                "flow_instance_id",
                f"flow_{min(s_ip, d_ip)}_{min(s_pt, d_pt)}_{max(s_ip, d_ip)}_{max(s_pt, d_pt)}_{proto}_{now_ts_ms}"
            )
            orig_src_ip = biflow_info.get("src_ip", s_ip)
            orig_dst_ip = biflow_info.get("dst_ip", d_ip)
            orig_src_pt = biflow_info.get("src_port", s_pt)
            orig_dst_pt = biflow_info.get("dst_port", d_pt)
        else:
            flow_instance_id = (
                f"flow_{min(s_ip, d_ip)}_{min(s_pt, d_pt)}_{max(s_ip, d_ip)}_{max(s_pt, d_pt)}_{proto}_{now_ts_ms}"
            )
            orig_src_ip = s_ip
            orig_dst_ip = d_ip
            orig_src_pt = s_pt
            orig_dst_pt = d_pt

        acct_key = (dpid, s_ip, d_ip, s_pt, d_pt, proto)
        pi_bytes, pi_pkts, _ = self.packet_in_accounting.pop(acct_key, (0, 0, 0.0))
        tap_bytes, tap_pkts, _ = self.early_tap_accounting.pop(acct_key, (0, 0, 0.0))
        total_bytes = max(int(msg.byte_count) + int(pi_bytes), int(tap_bytes))
        total_pkts = max(int(msg.packet_count) + int(pi_pkts), int(tap_pkts))

        if not has_active_steer:
            self.elephant_candidates.pop(acct_key, None)
            self.flow_total_bytes.pop(acct_key, None)
            self.gated_steered_flows.discard(acct_key)

        event_rec = {
            "type": "FLOW_REMOVED",
            "cookie": cookie if cookie else 0x150,
            "is_steered_rule": False,
            "is_egress_rule": False,
            "expect_steered_followup": has_active_steer,
            "flow_instance_id": flow_instance_id,
            "orig_src_ip": orig_src_ip,
            "orig_dst_ip": orig_dst_ip,
            "orig_src_port": orig_src_pt,
            "orig_dst_port": orig_dst_pt,
            "dpid": dpid,
            "src_ip": s_ip,
            "dst_ip": d_ip,
            "src_port": s_pt,
            "dst_port": d_pt,
            "proto": proto,
            "bytes": total_bytes,
            "pkts": total_pkts,
            "dur": round(true_dur, 6),
            "reason": int(msg.reason),
            "timestamp": now_ts,
            "t_end_epoch": round(t_end_true, 6),
            "timestamp_str": now_str_us,
            "timestamp_epoch_ms": now_ts_ms,
            "start_time_epoch": start_time_epoch,
            "start_time_str": datetime.fromtimestamp(start_time_epoch).strftime("%Y-%m-%d %H:%M:%S.%f")
        }

        try:
            self.telemetry_queue.put_nowait(event_rec)
        except Exception:
            # [CHANGED] Bỏ qua bản ghi mới nếu hàng đợi telemetry_queue chạm trần maxsize=50000 để bảo vệ RAM
            pass

    def _send_biflow_stats_request(self, datapath, dpid):
        """Gửi OFPFlowStatsRequest(table_id=0) lọc theo cookie=0x150 để OVS bỏ qua mọi luật tĩnh/nhóm."""
        if not datapath:
            return
        parser = datapath.ofproto_parser
        try:
            req = parser.OFPFlowStatsRequest(
                datapath,
                flags=0,
                table_id=0,
                cookie=0x150,
                cookie_mask=0xFFFFFFFF,
            )
        except TypeError:
            req = parser.OFPFlowStatsRequest(datapath, flags=0, table_id=0)
        self._last_flow_stats_req_ts[int(dpid)] = time.time()
        datapath.send_msg(req)

    def _complete_beat1_flow_harvest(
        self,
        dp,
        dpid,
        sig,
        flow_instance_id,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        proto,
        sbytes,
        Spkts,
        dbytes,
        Dpkts,
        t_start,
        now_ts,
        fwd_dur=0.0,
        bwd_dur=0.0,
        round_count=0,
        rec_source=None,
        t2_override=None,
    ):
        """Hoàn tất thu hoạch Nhịp 1, thăng cấp Cut-Through phần cứng và lên lịch Nhịp 2."""
        self.harvested_flows.add((dpid, sig))
        self.dormant_flows.pop((dpid, sig), None)
        self.awakened_flows.pop((dpid, sig), None)
        sw_probes = self.pending_early_probes.get(dpid)
        if sw_probes:
            sw_probes.pop(sig, None)
        if proto == inet.IPPROTO_TCP and (dpid, sig) not in self.cut_through_promoted and dp:
            self.cut_through_promoted.add((dpid, sig))
            self.promote_biflow_cut_through(dp, src_ip, dst_ip, src_port, dst_port, proto)

        tot_bytes = int(sbytes) + int(dbytes)
        f_key = (dpid, src_ip, dst_ip, src_port, dst_port, proto)
        prev_tot_early = int(self.flow_total_bytes.get(f_key, 0))
        self.flow_total_bytes[f_key] = max(prev_tot_early, tot_bytes)
        micro_feats = self._summarize_micro_stats(dpid, sig, t_start)
        fin_early_flag = bool(micro_feats.get("fin_rst_seen", 0))
        delta_early = max(0, tot_bytes - prev_tot_early)
        self.flow_gate_meta[f_key] = {
            "delta_bytes": int(delta_early),
            "fin_rst_seen": int(fin_early_flag),
            "finished_early": int(fin_early_flag),
            "last_ts": now_ts,
        }
        self._try_promote_gated_candidate(
            f_key,
            total_bytes=self.flow_total_bytes[f_key],
            delta_bytes=delta_early,
            fin_rst_seen=fin_early_flag,
        )

        dur_early = max(now_ts - t_start, fwd_dur, bwd_dur, 1e-5)
        now_str_us = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S.%f")
        ts_env = self.early_probe_timestamps.pop((dpid, sig), None) or {}
        t0_val = float(ts_env.get("t0_packet_in") or t_start)
        t1_val = float(ts_env.get("t1_flow_init_done") or t0_val)
        if t2_override is not None:
            t2_val = float(t2_override)
        else:
            t2_val = float(ts_env.get("t2_probe_req_sent") or max(t1_val, now_ts - 0.001))

        early_rec = {
            "type": "EARLY_FLOW_STATS",
            "flow_instance_id": flow_instance_id,
            "dpid": dpid,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "proto": proto,
            "sbytes": int(sbytes),
            "dbytes": int(dbytes),
            "Spkts": int(Spkts),
            "Dpkts": int(Dpkts),
            "dur": round(dur_early, 6),
            "record_source": rec_source or f"payload_triggered_round_{round_count + 1}",
            "timestamp": now_ts,
            "timestamp_str": now_str_us,
            "timestamp_epoch_ms": int(now_ts * 1000),
            "start_time_epoch": round(t0_val, 6),
            "start_time_str": datetime.fromtimestamp(t0_val).strftime("%Y-%m-%d %H:%M:%S.%f"),
            "timestamps_envelope": {
                "t0_packet_in": t0_val,
                "t1_flow_init_done": t1_val,
                "t2_probe_req_sent": t2_val,
                "t3_probe_reply_recv": now_ts,
            },
        }
        early_rec.update(micro_feats)
        self._finalize_or_schedule_tail(dp, dpid, sig, early_rec)

    def _fire_early_probe(self, datapath, dpid):
        """
        Tác dụng  : Thu hoạch tức thời từ Tap RAM (0ms Stage 3 cho TCP) hoặc bắn OFPFlowStatsRequest
                    lọc theo cookie=0x150 cho các luồng UDP / TCP chưa thấy payload qua Tap.
        """
        self.active_early_timers.discard(dpid)
        sw_probes = self.pending_early_probes.get(dpid)
        if not sw_probes:
            return
        try:
            now_ts = time.time()
            single_th = int(getattr(self, "handshake_single_dir_bytes", 140))
            pull_wire_th = int(getattr(self, "pull_request_wire_bytes", 230))
            need_ovs_probe = False
            youngest_wait = None

            for sig, probe_info in list(sw_probes.items()):
                if (dpid, sig) in self.harvested_flows:
                    sw_probes.pop(sig, None)
                    continue
                t_start = float(probe_info[0])
                if (now_ts - t_start) < EARLY_PROBE_MIN_AGE_SEC:
                    rem = max(EARLY_PROBE_MIN_TIMER_SEC, EARLY_PROBE_DELAY_SEC - (now_ts - t_start))
                    youngest_wait = rem if youngest_wait is None else min(youngest_wait, rem)
                    continue

                if len(probe_info) >= 10:
                    _, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto, _, _, round_count = probe_info[:10]
                elif len(probe_info) == 7:
                    _, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto = probe_info
                    round_count = 0
                else:
                    _, src_ip, dst_ip, src_port, dst_port, proto = probe_info[:6]
                    flow_instance_id = f"flow_{src_ip}_{src_port}_{dst_ip}_{dst_port}_{proto}_{int(t_start * 1000)}"
                    round_count = 0

                if proto == inet.IPPROTO_TCP:
                    pi_fwd = self.packet_in_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
                    pi_bwd = self.packet_in_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))
                    tap_fwd = self.early_tap_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
                    tap_bwd = self.early_tap_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))
                    sbytes = max(int(tap_fwd[0]), int(pi_fwd[0]))
                    Spkts = max(int(tap_fwd[1]), int(pi_fwd[1]))
                    dbytes = max(int(tap_bwd[0]), int(pi_bwd[0]))
                    Dpkts = max(int(tap_bwd[1]), int(pi_bwd[1]))
                    if sbytes > pull_wire_th or dbytes > single_th:
                        self._complete_beat1_flow_harvest(
                            dp=datapath,
                            dpid=dpid,
                            sig=sig,
                            flow_instance_id=flow_instance_id,
                            src_ip=src_ip,
                            dst_ip=dst_ip,
                            src_port=src_port,
                            dst_port=dst_port,
                            proto=proto,
                            sbytes=sbytes,
                            Spkts=Spkts,
                            dbytes=dbytes,
                            Dpkts=Dpkts,
                            t_start=t_start,
                            now_ts=now_ts,
                            round_count=round_count,
                            rec_source=f"tap_fastpath_round_{round_count + 1}",
                            t2_override=now_ts if round_count == 0 else None,
                        )
                        continue

                need_ovs_probe = True
                ts_env = self.early_probe_timestamps.get((dpid, sig))
                if ts_env and ts_env.get("t2_probe_req_sent", 0.0) == 0.0:
                    ts_env["t2_probe_req_sent"] = now_ts

            if need_ovs_probe:
                self._send_biflow_stats_request(datapath, dpid)
            elif sw_probes and dpid not in self.active_early_timers:
                self.active_early_timers.add(dpid)
                hub.spawn_after(youngest_wait or EARLY_PROBE_MIN_TIMER_SEC, self._fire_early_probe, datapath, dpid)
        except Exception:
            # [CHANGED] Bỏ qua lỗi nếu kết nối socket tới switch vừa bị ngắt giữa chừng
            pass

    def _record_micro_packet(self, dpid, biflow_sig, now_ts, pkt_wire_len, is_fwd, tcp_pkt=None):
        """Ghi nhận gói tin trong cửa sổ Tap 0-8ms ở độ phức tạp O(1) để trích xuất vi mô hành vi."""
        key = (dpid, biflow_sig)
        st = self.early_micro_stats.get(key)
        if st is None:
            if len(self.early_micro_stats) > 10000:
                cutoff_ms = now_ts - 60.0
                self.early_micro_stats = {
                    k: v for k, v in self.early_micro_stats.items()
                    if v.get("last_ts", 0.0) >= cutoff_ms
                }
            st = {
                "pkts": [],
                "t_syn": None,
                "t_syn_ack": None,
                "tcp_rwnd_init": 0,
                "last_ts": now_ts,
            }
            self.early_micro_stats[key] = st

        st["last_ts"] = now_ts
        tcp_bits = int(getattr(tcp_pkt, "bits", 0) or 0) if tcp_pkt is not None else 0
        rwnd = int(getattr(tcp_pkt, "window_size", 0) or 0) if tcp_pkt is not None else 0
        if tcp_pkt is not None:
            if st["t_syn"] is None and (tcp_bits & 0x02) and not (tcp_bits & 0x10):
                st["t_syn"] = now_ts
            elif st["t_syn_ack"] is None and not is_fwd and (tcp_bits & 0x12) == 0x12:
                st["t_syn_ack"] = now_ts
            if st["tcp_rwnd_init"] == 0 and rwnd > 0 and (tcp_bits & 0x08 or pkt_wire_len > 140):
                st["tcp_rwnd_init"] = rwnd
            elif st["tcp_rwnd_init"] == 0 and rwnd > 0 and not is_fwd:
                st["tcp_rwnd_init"] = rwnd

        if len(st["pkts"]) < 64:
            st["pkts"].append((now_ts, int(pkt_wire_len), bool(is_fwd), tcp_bits))

    def _summarize_micro_stats(self, dpid, biflow_sig, t_ref):
        """Tổng hợp các đặc trưng vi mô 0-8ms từ early_micro_stats và giải phóng RAM ngay lập tức."""
        st = self.early_micro_stats.pop((dpid, biflow_sig), None)
        defaults = {
            "iat_mean_us": 0.0,
            "iat_std_us": 0.0,
            "iat_max_us": 0.0,
            "syn_ack_rtt_ms": 0.0,
            "bytes_w1_4ms": 0,
            "bytes_w2_4ms": 0,
            "pkts_w1_4ms": 0,
            "pkts_w2_4ms": 0,
            "psh_count": 0,
            "fin_rst_seen": 0,
            "tcp_rwnd_init": 0,
            "pkt_size_std": 0.0,
            "non_mss_data_pkts": 0,
        }
        if not st or not st.get("pkts"):
            return defaults

        pkts = st["pkts"]
        if st.get("t_syn") is not None and st.get("t_syn_ack") is not None:
            rtt_ms = (st["t_syn_ack"] - st["t_syn"]) * 1000.0
            if rtt_ms >= 0.0:
                defaults["syn_ack_rtt_ms"] = round(rtt_ms, 4)
        defaults["tcp_rwnd_init"] = int(st.get("tcp_rwnd_init", 0))

        # Kiểm tra FIN/RST trên toàn bộ vòng đời Tap đã quan sát
        fin_rst = any((b & 0x05) != 0 for _, _, _, b in pkts)
        defaults["fin_rst_seen"] = 1 if fin_rst else 0

        # Lọc gói thuộc pha payload để tính động học burst & chia 2 nửa 4ms
        split_sec = float(getattr(self, "sub_window_split_sec", 0.004))
        active_pkts = [p for p in pkts if p[0] >= (t_ref - 0.0005)]
        if not active_pkts:
            active_pkts = pkts

        lens = []
        iats_us = []
        prev_ts = None
        w1_b = 0
        w2_b = 0
        w1_p = 0
        w2_p = 0
        psh_cnt = 0
        non_mss_cnt = 0

        for ts, wlen, _, bits in active_pkts:
            lens.append(wlen)
            if bits & 0x08:
                psh_cnt += 1
            if 100 < wlen < 1450:
                non_mss_cnt += 1
            if (ts - t_ref) <= split_sec:
                w1_b += wlen
                w1_p += 1
            else:
                w2_b += wlen
                w2_p += 1
            if prev_ts is not None:
                dt_us = max((ts - prev_ts) * 1e6, 0.0)
                iats_us.append(dt_us)
            prev_ts = ts

        defaults["bytes_w1_4ms"] = int(w1_b)
        defaults["bytes_w2_4ms"] = int(w2_b)
        defaults["pkts_w1_4ms"] = int(w1_p)
        defaults["pkts_w2_4ms"] = int(w2_p)
        defaults["psh_count"] = int(psh_cnt)
        defaults["non_mss_data_pkts"] = int(non_mss_cnt)

        if iats_us:
            mean_iat = sum(iats_us) / len(iats_us)
            var_iat = sum((x - mean_iat) ** 2 for x in iats_us) / len(iats_us)
            defaults["iat_mean_us"] = round(mean_iat, 2)
            defaults["iat_std_us"] = round(math.sqrt(var_iat), 2)
            defaults["iat_max_us"] = round(max(iats_us), 2)

        if len(lens) > 1:
            mean_len = sum(lens) / len(lens)
            var_len = sum((x - mean_len) ** 2 for x in lens) / len(lens)
            defaults["pkt_size_std"] = round(math.sqrt(var_len), 2)

        return defaults

    def _promote_tap_cut_through_once(self, dp, dpid, biflow_sig, src_ip, dst_ip, src_port, dst_port, proto):
        """Thăng cấp Cut-Through an toàn đúng 1 lần trên Ingress Switch để ngắt Tap Table 0 (TCP & UDP)."""
        dl_map = getattr(self, "tcp_tap_cut_deadlines", None)
        if isinstance(dl_map, dict):
            dl_map.pop((dpid, biflow_sig), None)
        if proto not in (inet.IPPROTO_TCP, inet.IPPROTO_UDP):
            return False
        promoted_set = getattr(self, "cut_through_promoted", None)
        if promoted_set is None:
            promoted_set = set()
            self.cut_through_promoted = promoted_set
        if (dpid, biflow_sig) in promoted_set:
            return False
        target_dp = dp or (getattr(self, "datapaths", None) or {}).get(dpid)
        if not target_dp:
            return False
        promoted_set.add((dpid, biflow_sig))
        self.promote_biflow_cut_through(target_dp, src_ip, dst_ip, src_port, dst_port, proto)
        return True

    def _handle_post_beat1_tcp_tap_packet(
        self, datapath, dpid, biflow_sig, src_ip, dst_ip, src_port, dst_port, proto,
        tot_tap_bytes, fin_rst_seen, now_ts
    ):
        """Xử lý gói Tap TCP sau Beat 1: Event-Driven Stage 2 Gate 32KB hoặc cắt Tap Mice quá hạn."""
        f_key = (dpid, src_ip, dst_ip, src_port, dst_port, proto)
        prev_tot = int(self.flow_total_bytes.get(f_key, 0))
        new_tot = max(prev_tot, int(tot_tap_bytes))
        delta_now = max(0, int(tot_tap_bytes) - prev_tot)
        self.flow_total_bytes[f_key] = new_tot

        prev_meta = self.flow_gate_meta.get(f_key, {})
        combined_fin = bool(fin_rst_seen or prev_meta.get("fin_rst_seen", 0))
        # Opus P1 #9: Không ghi đè tail_delta_bytes bằng kích thước 1 gói đơn <=1514B (sẽ vô hiệu hóa Adaptive Gate 8KB!)
        tail_delta = int(prev_meta.get("tail_delta_bytes", prev_meta.get("delta_bytes", 0)) or 0)
        cum_post_delta = int(prev_meta.get("post_beat1_cum_delta", 0) or 0) + int(delta_now)
        gate_delta = max(tail_delta, cum_post_delta)
        self.flow_gate_meta[f_key] = {
            "delta_bytes": int(gate_delta),
            "tail_delta_bytes": int(tail_delta),
            "post_beat1_cum_delta": int(cum_post_delta),
            "last_pkt_delta": int(delta_now),
            "fin_rst_seen": int(combined_fin),
            "finished_early": int(prev_meta.get("finished_early", 0)),
            "last_ts": now_ts,
        }

        if f_key in self.elephant_candidates:
            promoted = self._try_promote_gated_candidate(
                f_key,
                total_bytes=new_tot,
                delta_bytes=gate_delta,
                fin_rst_seen=combined_fin,
                active_delta=delta_now,
            )
            if promoted or combined_fin or (f_key in self.gated_steered_flows):
                self._promote_tap_cut_through_once(
                    datapath, dpid, biflow_sig, src_ip, dst_ip, src_port, dst_port, proto
                )
            return

        if (dpid, biflow_sig) in self.tcp_tail_harvested:
            cut_dl = self.tcp_tap_cut_deadlines.get((dpid, biflow_sig))
            if combined_fin or (f_key in self.gated_steered_flows) or (cut_dl and now_ts >= cut_dl[0]):
                self._promote_tap_cut_through_once(
                    datapath, dpid, biflow_sig, src_ip, dst_ip, src_port, dst_port, proto
                )

    def _fire_tail_probe(self, datapath, dpid):
        """Gửi 1 OFPFlowStatsRequest gom cụm (lọc cookie=0x150) để đọc bộ đếm OVS ở mốc ~16ms (0 Packet-In)."""
        self.active_tail_timers.discard(dpid)
        sw_tails = self.pending_tail_probes.get(dpid)
        if not sw_tails or not datapath:
            return
        try:
            self._send_biflow_stats_request(datapath, dpid)
        except Exception:
            pass

    def _harvest_tcp_tail_from_tap(self, datapath, dpid, biflow_sig):
        """Thu hoạch Beat 2 (~16ms) thuần RAM từ early_tap_accounting cho TCP (0 OFPFlowStatsRequest)."""
        tail_item = self.pending_tcp_tap_tails.pop((dpid, biflow_sig), None)
        if not tail_item:
            return
        if len(self.tcp_tail_harvested) > 20000:
            self.tcp_tail_harvested.clear()
        self.tcp_tail_harvested.add((dpid, biflow_sig))

        rec = tail_item["early_rec"]
        src_ip = rec.get("src_ip")
        dst_ip = rec.get("dst_ip")
        src_port = int(rec.get("src_port", 0))
        dst_port = int(rec.get("dst_port", 0))
        proto = int(rec.get("proto", inet.IPPROTO_TCP))
        now_ts = time.time()

        pi_fwd = self.packet_in_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
        pi_bwd = self.packet_in_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))
        tap_fwd = self.early_tap_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
        tap_bwd = self.early_tap_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))

        sbytes_16 = max(int(tap_fwd[0]), int(pi_fwd[0]), int(rec.get("sbytes", 0)))
        spkts_16 = max(int(tap_fwd[1]), int(pi_fwd[1]), int(rec.get("Spkts", 0)))
        dbytes_16 = max(int(tap_bwd[0]), int(pi_bwd[0]), int(rec.get("dbytes", 0)))
        dpkts_16 = max(int(tap_bwd[1]), int(pi_bwd[1]), int(rec.get("Dpkts", 0)))

        f_key = (dpid, src_ip, dst_ip, src_port, dst_port, proto)
        meta = self.flow_gate_meta.get(f_key, {})
        fin_flag = bool(rec.get("fin_rst_seen", 0) or meta.get("fin_rst_seen", 0))
        if fin_flag:
            rec["fin_rst_seen"] = 1

        self._apply_tail_stats_and_emit(
            tail_item,
            stats_map=None,
            now_ts=now_ts,
            finished_early=False,
            tap_totals=(sbytes_16, spkts_16, dbytes_16, dpkts_16),
        )

        # Ở chế độ thu thập dataset (ai_bridge tắt), hoặc khi luồng đã xong Gate/FIN, cắt Tap ngay tại Beat 2.
        if (not getattr(self, "ai_bridge_enabled", False)) or (f_key in self.gated_steered_flows) or fin_flag:
            self._promote_tap_cut_through_once(
                datapath, dpid, biflow_sig, src_ip, dst_ip, src_port, dst_port, proto
            )
        else:
            if len(self.tcp_tap_cut_deadlines) > 10000:
                self.tcp_tap_cut_deadlines.clear()
            cut_dl = now_ts + float(getattr(self, "tap_candidate_cut_timeout_sec", 0.040))
            self.tcp_tap_cut_deadlines[(dpid, biflow_sig)] = (
                cut_dl, f_key, datapath, src_ip, dst_ip, src_port, dst_port, proto
            )

    def _finalize_or_schedule_tail(self, datapath, dpid, biflow_sig, early_rec):
        """Đẩy ngay bản ghi nếu tắt Dual-Scale, hoặc lưu snapshot 8ms và hẹn Beat 2 (+8ms)."""
        proto = int(early_rec.get("proto", inet.IPPROTO_TCP))
        if not getattr(self, "dual_scale_enabled", True) or not datapath:
            if proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP):
                self._promote_tap_cut_through_once(
                    datapath, dpid, biflow_sig,
                    early_rec.get("src_ip"), early_rec.get("dst_ip"),
                    int(early_rec.get("src_port", 0)), int(early_rec.get("dst_port", 0)), proto
                )
            try:
                self.telemetry_queue.put_nowait(early_rec)
            except Exception:
                pass
            return

        now_ts = time.time()
        delay_sec = float(getattr(self, "tail_stats_delay_sec", 0.008))
        tail_item = {
            "early_rec": early_rec,
            "t_beat1_end": now_ts,
            "t_target": now_ts + delay_sec,
            "datapath": datapath,
        }

        if proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) and getattr(self, "zero_flowstats_tcp_enabled", True):
            if len(self.pending_tcp_tap_tails) > 5000:
                cutoff_t = now_ts - 5.0
                self.pending_tcp_tap_tails = {
                    k: v for k, v in self.pending_tcp_tap_tails.items() if v.get("t_beat1_end", 0.0) >= cutoff_t
                }
            self.pending_tcp_tap_tails[(dpid, biflow_sig)] = tail_item
            hub.spawn_after(delay_sec, self._harvest_tcp_tail_from_tap, datapath, dpid, biflow_sig)
            return

        sw_tails = self.pending_tail_probes.setdefault(dpid, {})
        if len(sw_tails) > 5000:
            cutoff_t = now_ts - 5.0
            self.pending_tail_probes[dpid] = {
                k: v for k, v in sw_tails.items() if v.get("t_beat1_end", 0.0) >= cutoff_t
            }
            sw_tails = self.pending_tail_probes[dpid]

        sw_tails[biflow_sig] = tail_item
        if dpid not in self.active_tail_timers:
            self.active_tail_timers.add(dpid)
            hub.spawn_after(delay_sec, self._fire_tail_probe, datapath, dpid)

    def _apply_tail_stats_and_emit(self, tail_item, stats_map, now_ts, finished_early=False, tap_totals=None):
        """Hợp nhất snapshot 8ms với bộ đếm tại ~16ms (RAM Tap hoặc OVS FlowStats) và phát bản ghi thống nhất."""
        rec = dict(tail_item["early_rec"])
        t_beat1_end = float(tail_item.get("t_beat1_end", now_ts))
        tail_dur = max(round(now_ts - t_beat1_end, 6), 1e-4)

        dpid = int(rec.get("dpid", 1))
        src_ip = rec.get("src_ip")
        dst_ip = rec.get("dst_ip")
        src_port = int(rec.get("src_port", 0))
        dst_port = int(rec.get("dst_port", 0))
        proto = int(rec.get("proto", 6))

        tot_8ms = int(rec.get("sbytes", 0)) + int(rec.get("dbytes", 0))
        tot_pkts_8ms = int(rec.get("Spkts", 0)) + int(rec.get("Dpkts", 0))
        dur_8ms = max(float(rec.get("dur", 0.008)), 1e-5)
        beat1_byte_rate = tot_8ms / dur_8ms

        delta_bytes_tail = 0
        delta_pkts_tail = 0
        tail_byte_rate = 0.0
        tail_pkt_rate = 0.0
        acc_beat2_vs_beat1 = 0.0
        is_stalled_tail = 1
        tail_finished_flag = 1 if finished_early else 0
        tot_16ms = tot_8ms

        sbytes_23 = None
        dbytes_23 = None
        spkts_23 = None
        dpkts_23 = None

        if tap_totals is not None and not finished_early:
            sbytes_23, spkts_23, dbytes_23, dpkts_23 = (
                max(int(tap_totals[0]), int(rec.get("sbytes", 0))),
                max(int(tap_totals[1]), int(rec.get("Spkts", 0))),
                max(int(tap_totals[2]), int(rec.get("dbytes", 0))),
                max(int(tap_totals[3]), int(rec.get("Dpkts", 0))),
            )
            if rec.get("fin_rst_seen"):
                tail_finished_flag = 1
        elif not finished_early and stats_map is not None:
            fwd_b, fwd_p, _ = stats_map.get((src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
            bwd_b, bwd_p, _ = stats_map.get((dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))
            if fwd_b > 0 or bwd_b > 0 or fwd_p > 0 or bwd_p > 0:
                pi_fwd = self.packet_in_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
                pi_bwd = self.packet_in_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))
                sbytes_23 = max(int(fwd_b) + int(pi_fwd[0]), int(rec.get("sbytes", 0)))
                dbytes_23 = max(int(bwd_b) + int(pi_bwd[0]), int(rec.get("dbytes", 0)))
                spkts_23 = max(int(fwd_p) + int(pi_fwd[1]), int(rec.get("Spkts", 0)))
                dpkts_23 = max(int(bwd_p) + int(pi_bwd[1]), int(rec.get("Dpkts", 0)))
            else:
                tail_finished_flag = 1

        if sbytes_23 is not None:
            tot_16ms = sbytes_23 + dbytes_23
            delta_bytes_tail = max(0, tot_16ms - tot_8ms)
            delta_pkts_tail = max(0, (spkts_23 + dpkts_23) - tot_pkts_8ms)
            tail_byte_rate = round(delta_bytes_tail / tail_dur, 2)
            tail_pkt_rate = round(delta_pkts_tail / tail_dur, 2)
            acc_beat2_vs_beat1 = round(tail_byte_rate / max(beat1_byte_rate, 1.0), 4)
            is_stalled_tail = 1 if delta_bytes_tail == 0 else 0

        rec["delta_bytes_tail"] = int(delta_bytes_tail)
        rec["delta_pkts_tail"] = int(delta_pkts_tail)
        rec["tail_dur"] = tail_dur
        rec["tail_byte_rate"] = tail_byte_rate
        rec["tail_pkt_rate"] = tail_pkt_rate
        rec["acc_beat2_vs_beat1"] = acc_beat2_vs_beat1
        rec["is_stalled_tail"] = int(is_stalled_tail)
        rec["tail_finished_early"] = int(tail_finished_flag)

        ts_env = rec.setdefault("timestamps_envelope", {})
        ts_env["t3_tail_stats_recv"] = now_ts
        rec["timestamp"] = now_ts
        rec["timestamp_str"] = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S.%f")
        rec["timestamp_epoch_ms"] = int(now_ts * 1000)

        # Cập nhật bộ đếm Gate Stage 2 tại mốc ~16ms và kích hoạt chuyển hướng nếu đã vượt ngưỡng
        f_key = (dpid, src_ip, dst_ip, src_port, dst_port, proto)
        prev_tot = int(self.flow_total_bytes.get(f_key, 0))
        self.flow_total_bytes[f_key] = max(prev_tot, int(tot_16ms))
        fin_rst_flag = bool(rec.get("fin_rst_seen", 0) or tail_finished_flag)
        prev_meta_t = self.flow_gate_meta.get(f_key, {})
        cum_prev = int(prev_meta_t.get("post_beat1_cum_delta", 0) or 0)
        self.flow_gate_meta[f_key] = {
            "delta_bytes": max(int(delta_bytes_tail), cum_prev),
            "tail_delta_bytes": int(delta_bytes_tail),
            "post_beat1_cum_delta": cum_prev,
            "fin_rst_seen": int(fin_rst_flag),
            "finished_early": int(tail_finished_flag),
            "last_ts": now_ts,
        }
        self._try_promote_gated_candidate(
            f_key,
            total_bytes=self.flow_total_bytes[f_key],
            delta_bytes=int(delta_bytes_tail),
            fin_rst_seen=fin_rst_flag,
        )

        try:
            self.telemetry_queue.put_nowait(rec)
        except Exception:
            pass

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def early_flow_stats_reply_handler(self, ev):
        """
        Tác dụng  : Xử lý bản tin phản hồi OFPFlowStatsReply cho cả Nhịp 1 (<=10ms) và Nhịp 2 (~23ms).
        Mô tả     : Hợp nhất bộ đếm phần cứng OVS (stats_map), gói đầu tiên (packet_in_accounting)
                    và bộ đếm trực tiếp từ Dual-Instruction Tap (early_tap_accounting), trích xuất
                    đặc trưng vi mô 8ms và tăng trưởng đuôi ~23ms trước khi phát EARLY_FLOW_STATS.
        Gọi bởi   : Ryu Event Loop khi nhận bản tin OFPMP_FLOW reply từ Switch.
        Đầu vào   : ev (EventOFPFlowStatsReply) — sự kiện chứa thống kê luồng tại Table 0.
        Đầu ra    : None. Đưa các bản ghi EARLY_FLOW_STATS hoàn chỉnh vào self.telemetry_queue.
        """
        msg = ev.msg
        dp = msg.datapath
        dpid = dp.id
        now_ts = time.time()
        self._last_flow_stats_reply_ts[int(dpid)] = now_ts
        sw_probes = self.pending_early_probes.get(dpid)
        sw_tails = self.pending_tail_probes.get(dpid)
        cand_keys = [k for k in list(self.elephant_candidates.keys()) if k[0] == dpid]
        if not sw_probes and not sw_tails and not cand_keys:
            return
        ready_sigs = (
            [sig for sig, info in list(sw_probes.items()) if (now_ts - info[0]) >= EARLY_PROBE_MIN_AGE_SEC]
            if sw_probes else []
        )
        ready_tail_sigs = (
            [sig for sig, titem in list(sw_tails.items()) if now_ts >= (titem.get("t_target", now_ts) - 0.0005)]
            if sw_tails else []
        )

        if not ready_sigs and not ready_tail_sigs and not cand_keys:
            if sw_probes and dpid not in self.active_early_timers:
                self.active_early_timers.add(dpid)
                oldest_t_start = min(info[0] for info in sw_probes.values())
                remaining_sec = max(EARLY_PROBE_MIN_TIMER_SEC, EARLY_PROBE_DELAY_SEC - (now_ts - oldest_t_start))
                hub.spawn_after(remaining_sec, self._fire_early_probe, dp, dpid)
            if sw_tails and dpid not in self.active_tail_timers:
                self.active_tail_timers.add(dpid)
                earliest_target = min(item.get("t_target", now_ts) for item in sw_tails.values())
                rem_tail = max(0.001, earliest_target - now_ts)
                hub.spawn_after(rem_tail, self._fire_tail_probe, dp, dpid)
            return

        needed_ips = set()
        for fk in cand_keys:
            needed_ips.add(fk[1])
            needed_ips.add(fk[2])
        for sig in ready_sigs:
            if isinstance(sig, tuple) and len(sig) >= 2 and isinstance(sig[0], tuple) and isinstance(sig[1], tuple):
                needed_ips.add(sig[0][0])
                needed_ips.add(sig[1][0])
            info = sw_probes.get(sig) if sw_probes else None
            if info and len(info) >= 4:
                needed_ips.add(info[2])
                needed_ips.add(info[3])
        for sig in ready_tail_sigs:
            titem = sw_tails.get(sig) if sw_tails else None
            if titem and isinstance(titem.get("early_rec"), dict):
                er = titem["early_rec"]
                if er.get("src_ip"):
                    needed_ips.add(er["src_ip"])
                if er.get("dst_ip"):
                    needed_ips.add(er["dst_ip"])

        # Lập chỉ mục nhanh các luật 5-tuple Table 0 trong bản tin phản hồi
        stats_map = {}
        for stat in msg.body:
            if getattr(stat, "table_id", 0) != 0 or getattr(stat, "priority", 0) < 150:
                continue
            m = stat.match
            s_ip = m.get("ipv4_src") or m.get("nw_src")
            if s_ip not in needed_ips:
                continue
            d_ip = m.get("ipv4_dst") or m.get("nw_dst")
            if d_ip not in needed_ips:
                continue
            if not (s_ip and d_ip):
                continue
            proto = int(m.get("ip_proto") or m.get("nw_proto") or 0)
            s_pt = int(m.get("tcp_src") or m.get("udp_src") or m.get("tp_src") or 0)
            d_pt = int(m.get("tcp_dst") or m.get("udp_dst") or m.get("tp_dst") or 0)
            if s_pt > 0 and d_pt > 0:
                dur_ovs = float(stat.duration_sec) + float(stat.duration_nsec) / 1e9
                stats_map[(s_ip, d_ip, s_pt, d_pt, proto)] = (
                    int(stat.byte_count), int(stat.packet_count), dur_ovs
                )

        now_str_us = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S.%f")
        single_th = int(getattr(self, "handshake_single_dir_bytes", 140))
        bidir_th = int(getattr(self, "handshake_bidir_bytes", 214))
        pull_wire_th = int(getattr(self, "pull_request_wire_bytes", 230))

        for sig in ready_sigs:
            if (dpid, sig) in self.harvested_flows:
                sw_probes.pop(sig, None)
                continue

            probe_info = sw_probes.get(sig)
            if not probe_info:
                continue

            last_tot_bytes = 0
            stagnant_rounds = 0
            round_count = 0
            if len(probe_info) >= 10:
                t_start, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto, last_tot_bytes, stagnant_rounds, round_count = probe_info[:10]
            elif len(probe_info) == 7:
                t_start, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto = probe_info
            else:
                t_start, src_ip, dst_ip, src_port, dst_port, proto = probe_info[:6]
                flow_instance_id = f"flow_{src_ip}_{src_port}_{dst_ip}_{dst_port}_{proto}_{int(t_start * 1000)}"

            fwd_b, fwd_p, fwd_dur = stats_map.get((src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
            bwd_b, bwd_p, bwd_dur = stats_map.get((dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))

            # Đọc cộng bù gói đầu tiên đi qua PacketOut VÀ bộ đếm thời gian thực từ Dual-Instruction Tap
            pi_fwd = self.packet_in_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
            pi_bwd = self.packet_in_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))
            tap_fwd = self.early_tap_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
            tap_bwd = self.early_tap_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))

            sbytes = max(int(fwd_b) + int(pi_fwd[0]), int(tap_fwd[0]))
            Spkts = max(int(fwd_p) + int(pi_fwd[1]), int(tap_fwd[1]))
            dbytes = max(int(bwd_b) + int(pi_bwd[0]), int(tap_bwd[0]))
            Dpkts = max(int(bwd_p) + int(pi_bwd[1]), int(tap_bwd[1]))

            if sbytes == 0 and dbytes == 0:
                continue

            tot_bytes = sbytes + dbytes
            max_bytes = max(sbytes, dbytes)

            # KHÓA CỐ ĐỊNH CHIỀU KHỞA TẠO (Client-Initiator Direction Lock):
            # src_ip luôn là Client (Flow Initiator), dst_ip luôn là Server.
            # sbytes luôn là chiều gửi fwd_bytes, dbytes luôn là chiều nhận bwd_bytes.
            # Tuyệt đối không hoán đổi src_ip/dst_ip khi dbytes > sbytes!

            # [CHANGED] KIỂM TRA ĐIỀU KIỆN KÍCH HOẠT PAYLOAD THỰC TẾ PHÂN TÁCH THEO GIAO THỨC:
            # - Với UDP (proto == 17): Gói đầu tiên đã mang dữ liệu thực tế (sbytes > 0).
            # - Với TCP (proto == 6):
            #   + Chế độ Client-Push: sbytes vượt qua ngưỡng bản tin điều khiển PULL (sbytes > 230B).
            #   + Chế độ Client-Pull: dbytes vượt qua ngưỡng gói SYN-ACK đơn thuần (dbytes > 140B),
            #     tức là đợi đến khi Server thực sự xả gói dữ liệu đầu tiên trả về Client!
            if proto == inet.IPPROTO_UDP:
                has_payload = (max_bytes > single_th or tot_bytes > bidir_th or sbytes > 0)
            else:
                has_payload = (sbytes > pull_wire_th or dbytes > single_th)

            if has_payload:
                self._complete_beat1_flow_harvest(
                    dp=dp,
                    dpid=dpid,
                    sig=sig,
                    flow_instance_id=flow_instance_id,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=src_port,
                    dst_port=dst_port,
                    proto=proto,
                    sbytes=sbytes,
                    Spkts=Spkts,
                    dbytes=dbytes,
                    Dpkts=Dpkts,
                    t_start=t_start,
                    now_ts=now_ts,
                    fwd_dur=fwd_dur,
                    bwd_dur=bwd_dur,
                    round_count=round_count,
                )
            else:
                # CHƯA CÓ PAYLOAD: Kiểm tra độ bất động của luồng (Stagnant Check)
                if tot_bytes == last_tot_bytes:
                    new_stagnant = stagnant_rounds + 1
                else:
                    new_stagnant = 0
                new_round = round_count + 1

                max_stag = getattr(self, "max_stagnant_rounds", 6)
                max_rounds = getattr(self, "max_probe_rounds", 12)
                if new_stagnant >= max_stag or new_round >= max_rounds:
                    # [CHANGED] CHUYỂN SANG TRẠNG THÁI DORMANT (Soft Eviction thay vì cắt Tap thô bạo):
                    # Ngừng Polling định kỳ 8ms để giải phóng 100% CPU Controller.
                    # GIỮ NGUYÊN Tap Table 0 để đón gói payload đầu tiên khi ứng dụng thức dậy!
                    sw_probes.pop(sig, None)
                    self.early_probe_timestamps.pop((dpid, sig), None)
                    if proto == inet.IPPROTO_TCP and (dpid, sig) not in self.harvested_flows:
                        self.dormant_flows[(dpid, sig)] = {
                            "t_dormant": now_ts,
                            "flow_instance_id": flow_instance_id,
                            "src_ip": src_ip,
                            "dst_ip": dst_ip,
                            "src_port": src_port,
                            "dst_port": dst_port,
                            "proto": proto,
                            "datapath": dp,
                            "t0_birth": t_start
                        }
                else:
                    # Vẫn trong ngưỡng chờ: Giữ lại để thăm dò ở nhịp kế tiếp
                    sw_probes[sig] = (t_start, flow_instance_id, src_ip, dst_ip, src_port, dst_port, proto, tot_bytes, new_stagnant, new_round)

        # Xử lý các luồng đã đủ thời gian Nhịp 2 (~16ms) từ cùng bản tin stats_map
        for t_sig in ready_tail_sigs:
            if not sw_tails:
                break
            tail_item = sw_tails.pop(t_sig, None)
            if tail_item:
                self._apply_tail_stats_and_emit(tail_item, stats_map, now_ts, finished_early=False)

        # Kiểm tra thăng cấp Stage 2 Gate cho các Elephant Candidates đang theo dõi trên Switch này
        for f_key in cand_keys:
            if f_key not in self.elephant_candidates:
                continue
            _, s_ip, d_ip, s_pt, d_pt, pr = f_key
            fwd_b, _, _ = stats_map.get((s_ip, d_ip, s_pt, d_pt, pr), (0, 0, 0.0))
            bwd_b, _, _ = stats_map.get((d_ip, s_ip, d_pt, s_pt, pr), (0, 0, 0.0))
            pi_fwd = self.packet_in_accounting.get((dpid, s_ip, d_ip, s_pt, d_pt, pr), (0, 0, 0.0))
            pi_bwd = self.packet_in_accounting.get((dpid, d_ip, s_ip, d_pt, s_pt, pr), (0, 0, 0.0))
            tot_now = max(int(fwd_b) + int(pi_fwd[0]), 0) + max(int(bwd_b) + int(pi_bwd[0]), 0)
            prev_tot = int(self.flow_total_bytes.get(f_key, 0))
            if tot_now > 0:
                delta_now = max(0, tot_now - prev_tot)
                self.flow_total_bytes[f_key] = max(prev_tot, tot_now)
                meta = self.flow_gate_meta.get(f_key, {})
                fin_flag = bool(meta.get("fin_rst_seen", 0) or meta.get("finished_early", 0))
                self.flow_gate_meta[f_key] = {
                    "delta_bytes": int(delta_now),
                    "fin_rst_seen": int(fin_flag),
                    "finished_early": int(meta.get("finished_early", 0)),
                    "last_ts": now_ts,
                }
                self._try_promote_gated_candidate(
                    f_key,
                    total_bytes=self.flow_total_bytes[f_key],
                    delta_bytes=delta_now,
                    fin_rst_seen=fin_flag,
                )

        # Nếu vẫn còn luồng trong sw_probes hoặc sw_tails, đặt lịch hẹn kế tiếp
        if sw_probes and dpid not in self.active_early_timers:
            self.active_early_timers.add(dpid)
            hub.spawn_after(EARLY_PROBE_DELAY_SEC, self._fire_early_probe, dp, dpid)
        if sw_tails and dpid not in self.active_tail_timers:
            self.active_tail_timers.add(dpid)
            earliest_target = min(item.get("t_target", now_ts) for item in sw_tails.values())
            rem_tail = max(0.001, earliest_target - now_ts)
            hub.spawn_after(rem_tail, self._fire_tail_probe, dp, dpid)

    def _harvest_awakened_flow(self, dp, dpid, biflow_sig, reason="timer_8ms"):
        """
        Tác dụng  : Thu hoạch đặc trưng viễn trắc vi mô 8ms cho luồng đã thức dậy (Payload-Awakened 8ms Window).
        Mô tả     : Đọc bộ đếm từ early_tap_accounting và packet_in_accounting sau cửa sổ 8ms kể từ gói payload
                    đầu tiên, phát bản tin EARLY_FLOW_STATS chuẩn xác (dur ~ 8ms, không bị cộng dồn thời gian ngủ),
                    và thăng cấp luồng sang Cut-Through thuần Kernel (GotoTable 1) để bảo vệ 100% hiệu năng OVS.
        Gọi bởi   : GreenThread timer (sau 8ms) hoặc packet_in_handler() khi chạm trần bùng nổ (burst ceiling).
        Đầu vào   : dp (ryu.Datapath) — đối tượng datapath của switch (nếu None sẽ tự lấy từ self.datapaths).
                    dpid (int) — mã DPID của switch.
                    biflow_sig (tuple) — chữ ký đối xứng của luồng.
                    reason (str) — lý do kích hoạt ("timer_8ms" hoặc "burst_ceiling").
        Đầu ra    : None. Side effect: đẩy bản tin vào self.telemetry_queue và gọi promote_biflow_cut_through().
        """
        if (dpid, biflow_sig) in self.harvested_flows:
            return
        self.harvested_flows.add((dpid, biflow_sig))

        # Dọn dẹp sw_probes nếu luồng vẫn còn nằm trong hàng đợi polling định kỳ
        sw_probes = self.pending_early_probes.get(dpid)
        if sw_probes:
            sw_probes.pop(biflow_sig, None)

        awakened_info = self.awakened_flows.pop((dpid, biflow_sig), None)
        dormant_info = self.dormant_flows.pop((dpid, biflow_sig), None)
        info = awakened_info or dormant_info
        if not info:
            info = self.installed_biflows.get(biflow_sig)
            if not info or not isinstance(info, dict):
                return

        src_ip = info.get("src_ip")
        dst_ip = info.get("dst_ip")
        src_port = info.get("src_port")
        dst_port = info.get("dst_port")
        proto = info.get("proto", inet.IPPROTO_TCP)
        flow_instance_id = info.get("flow_instance_id") or f"flow_{src_ip}_{src_port}_{dst_ip}_{dst_port}_{proto}_{int(time.time() * 1000)}"
        t_data_start = info.get("t_data_start", time.time() - self.awakened_window_sec)
        t0_birth = info.get("t0_birth", t_data_start)

        now_ts = time.time()
        now_str_us = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S.%f")

        pi_fwd = self.packet_in_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
        pi_bwd = self.packet_in_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))
        tap_fwd = self.early_tap_accounting.get((dpid, src_ip, dst_ip, src_port, dst_port, proto), (0, 0, 0.0))
        tap_bwd = self.early_tap_accounting.get((dpid, dst_ip, src_ip, dst_port, src_port, proto), (0, 0, 0.0))

        sbytes = max(int(tap_fwd[0]), int(pi_fwd[0]))
        Spkts = max(int(tap_fwd[1]), int(pi_fwd[1]))
        dbytes = max(int(tap_bwd[0]), int(pi_bwd[0]))
        Dpkts = max(int(tap_bwd[1]), int(pi_bwd[1]))

        # Đảm bảo Switch Datapath hợp lệ
        target_dp = dp or self.datapaths.get(dpid)

        # Thăng cấp Cut-Through ngay tại Beat 1 chỉ khi không cần giữ Tap TCP/UDP cho Beat 2 / Event-Driven Gate
        if proto not in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) or not getattr(self, "dual_scale_enabled", True) or not getattr(self, "zero_flowstats_tcp_enabled", True):
            self._promote_tap_cut_through_once(
                target_dp, dpid, biflow_sig, src_ip, dst_ip, src_port, dst_port, proto
            )

        if sbytes == 0 and dbytes == 0:
            return

        # Thời gian hoạt động tích cực thực tế kể từ khi xuất hiện payload (không kẹp cứng 0.008)
        dur_active = max(round(now_ts - t_data_start, 6), 1e-5)
        rec_source = f"payload_awakened_{reason}"

        ts_env = self.early_probe_timestamps.pop((dpid, biflow_sig), None) or {}
        t0_val = float(ts_env.get("t0_packet_in") or t0_birth)
        t1_val = float(ts_env.get("t1_flow_init_done") or t0_val)
        t2_val = float(ts_env.get("t2_probe_req_sent") or t_data_start)

        micro_feats = self._summarize_micro_stats(dpid, biflow_sig, t_data_start)
        early_rec = {
            "type": "EARLY_FLOW_STATS",
            "flow_instance_id": flow_instance_id,
            "dpid": dpid,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "proto": proto,
            "sbytes": sbytes,
            "dbytes": dbytes,
            "Spkts": Spkts,
            "Dpkts": Dpkts,
            "dur": round(dur_active, 6),
            "record_source": rec_source,
            "timestamp": now_ts,
            "timestamp_str": now_str_us,
            "timestamp_epoch_ms": int(now_ts * 1000),
            "start_time_epoch": round(t0_val, 6),
            "start_time_str": datetime.fromtimestamp(t0_val).strftime("%Y-%m-%d %H:%M:%S.%f"),
            "timestamps_envelope": {
                "t0_packet_in": t0_val,
                "t1_flow_init_done": t1_val,
                "t2_probe_req_sent": t2_val,
                "t3_probe_reply_recv": now_ts
            }
        }
        early_rec.update(micro_feats)
        f_key_wake = (dpid, src_ip, dst_ip, src_port, dst_port, proto)
        if self.flow_gate_meta.get(f_key_wake, {}).get("fin_rst_seen", 0):
            early_rec["fin_rst_seen"] = 1
        self._finalize_or_schedule_tail(target_dp, dpid, biflow_sig, early_rec)

    def _dormant_flows_cleaner_loop(self):
        """
        Tác dụng  : Quét dọn định kỳ các luồng Dormant không bao giờ phát sinh dữ liệu (Soft Eviction GC).
        Mô tả     : Kiểm tra các luồng trong self.dormant_flows; nếu thời gian ngủ vượt quá max_dormant_idle_sec
                    (mặc định 5.0 giây), tự động thăng cấp Cut-Through và xóa khỏi bộ nhớ để chống rò rỉ RAM.
        Gọi bởi   : GreenThread được khởi tạo bởi hub.spawn() trong __init__().
        Đầu vào   : Không có (sử dụng self.dormant_flows và self.max_dormant_idle_sec).
        Đầu ra    : None.
        """
        while True:
            hub.sleep(2.0)
            now_ts = time.time()
            expired_keys = []
            for k, v in list(self.dormant_flows.items()):
                t_dormant = v.get("t_dormant", now_ts) if isinstance(v, dict) else v[0]
                if (now_ts - t_dormant) >= self.max_dormant_idle_sec:
                    expired_keys.append(k)

            for dpid, sig in expired_keys:
                info = self.dormant_flows.pop((dpid, sig), None)
                if not info:
                    continue
                if (dpid, sig) not in self.harvested_flows:
                    # Đã quá thời hạn chờ mà luồng không hề gửi payload: thăng cấp Cut-Through để giải phóng Table 0
                    dp = info.get("datapath") if isinstance(info, dict) else (info[7] if len(info) > 7 else None)
                    dp = dp or self.datapaths.get(dpid)
                    s_ip = info.get("src_ip") if isinstance(info, dict) else info[2]
                    d_ip = info.get("dst_ip") if isinstance(info, dict) else info[3]
                    s_pt = info.get("src_port") if isinstance(info, dict) else info[4]
                    d_pt = info.get("dst_port") if isinstance(info, dict) else info[5]
                    proto = info.get("proto", inet.IPPROTO_TCP) if isinstance(info, dict) else info[6]
                    if dp and proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) and (dpid, sig) not in self.cut_through_promoted:
                        self.cut_through_promoted.add((dpid, sig))
                        self.promote_biflow_cut_through(dp, s_ip, d_ip, s_pt, d_pt, proto)

            # [ARGON-RECOMMENDATION] Dọn dẹp các ứng viên Elephant Candidate chết yểu trước khi chạm 32KB (Microbursts)
            stale_candidates = [
                fk for fk, cdata in list(self.elephant_candidates.items())
                if (now_ts - cdata.get("candidate_time", now_ts)) >= self.max_dormant_idle_sec * 2.0
            ]
            for fk in stale_candidates:
                self.elephant_candidates.pop(fk, None)

            # Cắt Tap an toàn cho các luồng TCP đã quá hạn chờ quyết định Mice/Candidate sau Beat 2
            for key_dl, dl_val in list(self.tcp_tap_cut_deadlines.items()):
                cut_ts, f_key, dl_dp, s_ip, d_ip, s_pt, d_pt, pr = dl_val
                if now_ts >= cut_ts and (f_key not in self.elephant_candidates):
                    dpid_dl, sig_dl = key_dl
                    self._promote_tap_cut_through_once(
                        dl_dp, dpid_dl, sig_dl, s_ip, d_ip, s_pt, d_pt, pr
                    )

    def _ipc_server_loop(self):
        """
        Tác dụng  : Duy trì máy chủ ZeroMQ PUSH (tcp://127.0.0.1:6654) phát luồng sự kiện Telemetry thời gian thực.
        Mô tả     : Lắng nghe tại 127.0.0.1:6654 bằng giao thức ZeroMQ PUSH (tự động fallback về TCP Socket
                    nếu môi trường chưa cài đặt pyzmq), thức dậy tức thời ngay khi có sự kiện trong
                    self.telemetry_queue (Zero-sleep delay < 0.1ms) và đẩy sang management_plane.py.
        Gọi bởi   : Luồng nền self.ipc_thread được khởi chạy trong __init__().
        Đầu vào   : Không có (sử dụng trạng thái self.ipc_running và self.telemetry_queue).
        Đầu ra    : None.
        """
        ipc_port_eff = int(os.environ.get("SDN_TELEMETRY_IPC_PORT", IPC_BIND_PORT))
        # Ưu tiên 1: Sử dụng ZeroMQ PUSH (pyzmq) tốc độ cao cho Management Plane
        if zmq is not None:
            ctx = zmq.Context()
            push_sock = ctx.socket(zmq.PUSH)
            push_sock.setsockopt(zmq.SNDHWM, TELEMETRY_QUEUE_MAXSIZE)
            push_sock.setsockopt(zmq.SNDTIMEO, 0)
            push_sock.setsockopt(zmq.LINGER, 0)
            zmq_endpoint = f"tcp://{IPC_BIND_HOST}:{ipc_port_eff}"
            try:
                push_sock.bind(zmq_endpoint)
                self.logger.info(
                    f"[+] ZeroMQ Telemetry PUSH Server đã lắng nghe trên {zmq_endpoint} (HWM={TELEMETRY_QUEUE_MAXSIZE})"
                )
            except Exception as e:
                self.logger.warning(f"[!] Không thể mở cổng ZeroMQ Telemetry {zmq_endpoint}: {e}")
                return

            empty_excs = (queue.Empty, getattr(hub, "QueueEmpty", queue.Empty))
            while self.ipc_running:
                try:
                    first_item = self.telemetry_queue.get(timeout=0.01)
                except empty_excs:
                    hub.sleep(0.001)
                    continue

                batch = [first_item]
                while len(batch) < IPC_BATCH_MAX:
                    try:
                        batch.append(self.telemetry_queue.get_nowait())
                    except empty_excs:
                        break

                t4_ipc_send = time.time()
                for idx, item in enumerate(batch):
                    if isinstance(item, dict) and "timestamps_envelope" in item:
                        item["timestamps_envelope"]["t4_ryu_ipc_send"] = t4_ipc_send
                    try:
                        # Non-blocking NOBLOCK để tuyệt đối không khóa Eventlet Hub của Ryu
                        push_sock.send_json(item, flags=zmq.NOBLOCK)
                    except zmq.Again:
                        # Chưa có Management Plane PULL kết nối: trả lại vào queue để bảo toàn 100% sự kiện
                        for rem in batch[idx:]:
                            try:
                                self.telemetry_queue.put_nowait(rem)
                            except Exception:
                                break
                        hub.sleep(0.05)
                        break
                    except Exception:
                        break
                hub.sleep(0)
            return

        # Ưu tiên 2: Fallback tự động về Raw TCP Socket nếu môi trường chưa cài pyzmq
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((IPC_BIND_HOST, IPC_BIND_PORT))
            srv.listen(5)
            srv.setblocking(False)
            self.logger.info(f"[+] Telemetry IPC Server (TCP Fallback) đã lắng nghe trên {IPC_BIND_HOST}:{IPC_BIND_PORT}")
        except Exception as e:
            self.logger.warning(f"[!] Không thể mở cổng IPC {IPC_BIND_PORT}: {e}")
            return

        connected_clients = []

        while self.ipc_running:
            try:
                conn, _ = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.setblocking(True)
                connected_clients.append(conn)
                self.logger.info(f"[+] Client Telemetry đã kết nối tới IPC Server (Tổng: {len(connected_clients)})")
            except (BlockingIOError, socket.error):
                # [CHANGED] Bỏ qua ngoại lệ non-blocking accept khi chưa có kết nối client mới
                pass
            except Exception:
                break

            # Chỉ rút sự kiện khỏi queue khi ĐÃ CÓ client kết nối để tuyệt đối không làm rớt batch khi khởi động
            if not connected_clients:
                time.sleep(IPC_POLL_SLEEP_SEC)
                continue

            # Chờ sự kiện đầu tiên bằng blocking get(timeout=0.02) thay vì sleep cố định để giảm độ trễ
            batch = []
            try:
                first_item = self.telemetry_queue.get(timeout=IPC_POLL_SLEEP_SEC)
                batch.append(first_item)
            except queue.Empty:
                continue

            while len(batch) < IPC_BATCH_MAX:
                try:
                    item = self.telemetry_queue.get_nowait()
                    batch.append(item)
                except queue.Empty:
                    break

            if batch:
                t4_ipc_send = time.time()
                for x in batch:
                    if isinstance(x, dict) and "timestamps_envelope" in x:
                        x["timestamps_envelope"]["t4_ryu_ipc_send"] = t4_ipc_send
                payload = "".join(json.dumps(x) + "\n" for x in batch).encode("utf-8")
                dead_clients = []
                sent_ok = False
                for cl in connected_clients:
                    try:
                        cl.sendall(payload)
                        sent_ok = True
                    except Exception:
                        dead_clients.append(cl)
                for dc in dead_clients:
                    try:
                        dc.close()
                    except Exception:
                        # [CHANGED] Bỏ qua lỗi đóng socket đã ngắt kết nối
                        pass
                    if dc in connected_clients:
                        connected_clients.remove(dc)
                if not sent_ok:
                    # Tất cả client đều đứt kết nối: Đẩy trả lại queue để bảo toàn 100% sự kiện
                    for item in batch:
                        try:
                            self.telemetry_queue.put_nowait(item)
                        except Exception:
                            break

    # ==========================================================================
    # 4. TÍNH TOÁN ĐA ĐƯỜNG & LẬP TRÌNH WCMP/ECMP GROUP TABLE (OFPGT_SELECT)
    # ==========================================================================
    def _compute_wcmp_bucket_weights(self, src_dpid, sorted_ports):
        """Quy đổi điểm sức khỏe cổng uplink từ management_plane sang trọng số nguyên OFPBucket (10..1000) trên Aggregation."""
        ports = [int(p) for p in sorted_ports]
        allowed = getattr(self, "wcmp_allowed_dpids", None)
        if len(ports) <= 1 or not getattr(self, "wcmp_enabled", True) or (allowed and int(src_dpid) not in allowed):
            return {p: 100 for p in ports}
        scores_map = (getattr(self, "wcmp_port_scores", None) or {}).get(int(src_dpid))
        if not scores_map:
            return {p: 100 for p in ports}

        raw_scores = [max(float(scores_map.get(p, 1.0)), 0.001) for p in ports]
        tot_s = sum(raw_scores)
        if tot_s <= 0:
            return {p: 100 for p in ports}

        min_w = int(getattr(self, "wcmp_min_weight", 10))
        max_w = int(getattr(self, "wcmp_max_weight", 1000))
        target_sum = 100.0 * len(ports)
        return {
            p: max(min_w, min(max_w, int(round(target_sum * (sc / tot_s)))))
            for p, sc in zip(ports, raw_scores)
        }

    def _apply_group_mod(self, datapath, src_dpid, group_id, dst_ip, sorted_ports, weights_map):
        """Gửi OFPGroupMod (OFPGT_SELECT) xuống Switch với command ADD hoặc MODIFY và lưu metadata WCMP."""
        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto
        ports = [int(p) for p in sorted_ports]
        buckets = [
            parser.OFPBucket(weight=int(weights_map.get(p, 100)), actions=[parser.OFPActionOutput(p)])
            for p in ports
        ]
        command = (
            ofproto.OFPGC_MODIFY
            if (src_dpid, group_id) in self.installed_groups
            else ofproto.OFPGC_ADD
        )
        group_mod = parser.OFPGroupMod(
            datapath=datapath,
            command=command,
            type_=ofproto.OFPGT_SELECT,
            group_id=group_id,
            buckets=buckets,
        )
        datapath.send_msg(group_mod)
        self.installed_groups.add((src_dpid, group_id))
        self.group_meta[(src_dpid, group_id)] = {
            "dst_ip": dst_ip,
            "ports": ports,
            "weights": {p: int(weights_map.get(p, 100)) for p in ports},
        }

    def _handle_wcmp_weights_update(self, msg):
        """Nhận WCMP_WEIGHTS_UPDATE từ management_plane.py và cập nhật động OFPGT_SELECT cho luồng Mice."""
        if not isinstance(msg, dict) or not getattr(self, "wcmp_enabled", True):
            return 0
        raw_scores = msg.get("port_scores") or {}
        if not isinstance(raw_scores, dict) or not raw_scores:
            return 0

        for dpid_k, port_dict in raw_scores.items():
            try:
                dpid_int = int(dpid_k)
            except Exception:
                continue
            if not isinstance(port_dict, dict):
                continue
            cleaned = {}
            for p_k, s_v in port_dict.items():
                try:
                    cleaned[int(p_k)] = max(float(s_v), 0.001)
                except Exception:
                    continue
            if cleaned:
                self.wcmp_port_scores[dpid_int] = cleaned

        hyst_rel = float(getattr(self, "wcmp_hysteresis_rel", 0.08))
        allowed = getattr(self, "wcmp_allowed_dpids", None)
        updated_groups = 0
        for (src_dpid, group_id), meta in list(self.group_meta.items()):
            if allowed and int(src_dpid) not in allowed:
                continue
            ports = meta.get("ports") or []
            if len(ports) < 2:
                continue
            dp = self.datapaths.get(src_dpid)
            if not dp or (src_dpid, group_id) not in self.installed_groups:
                continue
            new_w = self._compute_wcmp_bucket_weights(src_dpid, ports)
            old_w = meta.get("weights") or {}
            changed = any(
                abs(new_w[p] - int(old_w.get(p, 100))) >= max(8, int(round(max(int(old_w.get(p, 100)), 1) * hyst_rel)))
                for p in ports
            )
            if not changed:
                continue
            try:
                self._apply_group_mod(dp, src_dpid, group_id, meta.get("dst_ip", ""), ports, new_w)
                updated_groups += 1
            except Exception:
                pass
        return updated_groups

    def install_ecmp_for_single_host(self, dst_ip):
        """
        Tác dụng  : Tính toán các đường đi ngắn nhất và cài đặt bảng băm WCMP/ECMP Group Table cho 1 Host đích.
        Mô tả     : Sử dụng nx.all_shortest_paths trên đồ thị topo để tìm tất cả các cổng next-hop
                    có chi phí bằng nhau từ mọi switch khác tới switch chứa dst_ip, sau đó nạp
                    OFPGroupMod (OFPGT_SELECT theo trọng số WCMP hiện hành) và OFPFlowMod (Table 1, Priority 100).
        Gọi bởi   : learn_host(), packet_in_handler(), và install_all_ecmp_paths().
        Đầu vào   : dst_ip (str) — địa chỉ IPv4 của Host đích cần lập trình đường đi.
        Đầu ra    : None. Side effect: gửi OFPGroupMod và OFPFlowMod xuống các switch.
        """
        host_info = self.host_db.get(dst_ip)
        if not host_info:
            return

        target_dpids = [int(d) for d in (host_info.get("dpids") or [host_info["dpid"]])]
        group_id = self.group_id_map.get(dst_ip)
        if not group_id:
            return

        for src_dpid, datapath in self.datapaths.items():
            if src_dpid in target_dpids:
                continue

            if not self.topo_graph.has_node(src_dpid):
                continue

            all_paths = []
            best_hop_len = None
            for t_dpid in target_dpids:
                if not self.topo_graph.has_node(t_dpid):
                    continue
                try:
                    sp = list(nx.all_shortest_paths(self.topo_graph, source=src_dpid, target=t_dpid))
                except Exception:
                    continue
                if not sp:
                    continue
                cur_len = len(sp[0])
                if best_hop_len is None or cur_len < best_hop_len:
                    best_hop_len = cur_len
                    all_paths = list(sp)
                elif cur_len == best_hop_len:
                    all_paths.extend(sp)

            if not all_paths:
                continue

            next_hop_ports = {self.topo_graph[src_dpid][p[1]]["port"] for p in all_paths if len(p) > 1}
            if not next_hop_ports:
                continue

            parser = datapath.ofproto_parser
            ofproto = datapath.ofproto
            sorted_ports = sorted(list(next_hop_ports))
            weights_map = self._compute_wcmp_bucket_weights(src_dpid, sorted_ports)
            self._apply_group_mod(datapath, src_dpid, group_id, dst_ip, sorted_ports, weights_map)

            match_ip = parser.OFPMatch(eth_type=ether.ETH_TYPE_IP, ipv4_dst=dst_ip)
            instructions = [
                parser.OFPInstructionActions(
                    ofproto.OFPIT_APPLY_ACTIONS,
                    [parser.OFPActionGroup(group_id=group_id)]
                )
            ]
            self.add_flow(datapath, priority=100, match=match_ip, actions=[], instructions=instructions, table_id=1)

    def install_all_ecmp_paths(self):
        """
        Tác dụng  : Cài đặt đồng loạt đường đi đa đường ECMP cho toàn bộ Host có trong danh bạ.
        Mô tả     : Lặp qua tất cả địa chỉ IP trong self.host_db và gọi install_ecmp_for_single_host().
        Gọi bởi   : _on_topology_stabilized() sau khi bộ đếm Debounce LLDP kết thúc.
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        for dst_ip in list(self.host_db.keys()):
            self.install_ecmp_for_single_host(dst_ip)

    # ==========================================================================
    # 5. CƠ CHẾ STEERING LUỒNG VOI VÀO CỔNG PROXY-INT & FAST STEER IPC (:6655)
    # ==========================================================================
    def _build_l4_match(self, parser, proto, src_ip, dst_ip, src_port, dst_port, in_port=None):
        """Khởi tạo OFPMatch L3/L4 thống nhất cho TCP hoặc UDP (tùy chọn ràng buộc in_port)."""
        kwargs = {
            "eth_type": ether.ETH_TYPE_IP,
            "ip_proto": int(proto),
            "ipv4_src": src_ip,
            "ipv4_dst": dst_ip,
        }
        if in_port is not None and int(in_port) > 0:
            kwargs["in_port"] = int(in_port)
        if int(proto) == inet.IPPROTO_TCP:
            kwargs["tcp_src"] = int(src_port)
            kwargs["tcp_dst"] = int(dst_port)
        elif int(proto) == inet.IPPROTO_UDP:
            kwargs["udp_src"] = int(src_port)
            kwargs["udp_dst"] = int(dst_port)
        else:
            return None
        return parser.OFPMatch(**kwargs)

    def _get_switch_uplink_ports(self, dpid):
        """Trả về danh sách cổng Uplink vật lý của Switch dựa trên đồ thị LLDP (neighbor DPID lớn hơn)."""
        ports = []
        if self.topo_graph.has_node(dpid):
            for nbr in self.topo_graph.neighbors(dpid):
                if int(nbr) > int(dpid):
                    edge = self.topo_graph.get_edge_data(dpid, nbr) or {}
                    p = edge.get("port")
                    if p is not None and int(p) > 0:
                        ports.append(int(p))
        if not ports and int(dpid) <= DEFAULT_NUM_ACCESS:
            ports = [1, 2]
        return sorted(set(ports))

    def _get_proxy_port(self, dpid):
        """Truy tìm cổng NFV Proxy 'proxy-int' từ cache proxy_ports hoặc bảng port_name_to_no."""
        p = self.proxy_ports.get(dpid)
        if p:
            return int(p)
        for name, p_no in (self.port_name_to_no.get(dpid, {}) or {}).items():
            if "proxy-int" in str(name) and int(p_no) > 0:
                self.proxy_ports[dpid] = int(p_no)
                return int(p_no)
        return None

    def _ensure_proxy_split_rules(self, datapath, dpid):
        """
        Cài đặt sẵn bộ luật chống Loop theo in_port trên Switch có proxy-int:
        - Priority 1010: in_port=proxy-int + VLAN(1000 + u_port) -> PopVlan -> Output(u_port)
        - Priority 1020: in_port=proxy-int + VLAN(2000 + h_port) -> PopVlan -> Output(h_port)
        """
        proxy_port = self._get_proxy_port(dpid)
        if not datapath or not proxy_port:
            return
        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto

        for u_port in self._get_switch_uplink_ports(dpid):
            if (dpid, u_port) in self._installed_proxy_uplink_rules:
                continue
            m_up = parser.OFPMatch(
                in_port=proxy_port,
                vlan_vid=(ofproto.OFPVID_PRESENT | (1000 + int(u_port)))
            )
            acts_up = [parser.OFPActionPopVlan(), parser.OFPActionOutput(int(u_port))]
            self.add_flow(datapath, priority=1010, match=m_up, actions=acts_up, table_id=0)
            self._installed_proxy_uplink_rules.add((dpid, u_port))

        for _, h_info in self.host_db.items():
            if int(h_info.get("dpid", 0)) != int(dpid):
                continue
            h_port = int(h_info.get("port", 0))
            if h_port <= 0 or (dpid, h_port) in self._installed_egress_proxy_rules:
                continue
            m_eg = parser.OFPMatch(
                in_port=proxy_port,
                vlan_vid=(ofproto.OFPVID_PRESENT | (2000 + h_port))
            )
            acts_eg = [parser.OFPActionPopVlan(), parser.OFPActionOutput(h_port)]
            self.add_flow(datapath, priority=1020, match=m_eg, actions=acts_eg, table_id=0)
            self._installed_egress_proxy_rules.add((dpid, h_port))

    def _resolve_sw_name_to_dpid(self, sw_name):
        """Quy đổi tên Switch (vd 'a1', 'ag1', 'c1') sang DPID số nguyên."""
        if not sw_name:
            return 0
        s = str(sw_name).strip()
        if s in self.sw_name_to_dpid:
            return int(self.sw_name_to_dpid[s])
        try:
            if s.startswith("ag"):
                return 16 + int(s[2:])
            if s.startswith("c"):
                return 32 + int(s[1:])
            if s.startswith("a"):
                return int(s[1:])
        except Exception:
            pass
        return 0

    def _resolve_port_for_neighbor(self, src_dpid, dst_sw_name):
        """Tra cứu số hiệu cổng OpenFlow thật trên src_dpid nối tới switch hàng xóm dst_sw_name."""
        dst_dpid = self._resolve_sw_name_to_dpid(dst_sw_name)
        if dst_dpid <= 0 or not self.topo_graph.has_edge(src_dpid, dst_dpid):
            return 0
        edge = self.topo_graph.get_edge_data(src_dpid, dst_dpid) or {}
        return int(edge.get("port", 0) or 0)

    def _install_end_to_end_hop_rules(
        self, explicit_paths, proto, src_ip, dst_ip, src_port, dst_port, idle_to, prio
    ):
        """
        Phần III (End-to-End Hop-by-Hop Steering):
        Cài đặt FlowMod Priority 1000 dọc các switch trung gian (Aggregation & Core)
        theo đúng danh sách `hops` để không bị bảng nhóm ECMP tại Aggregation băm chéo gây đụng Core.
        """
        if not explicit_paths:
            return 0
        installed = 0
        seen_sw_port = set()
        sorted_branches = sorted(
            explicit_paths,
            key=lambda b: float(b.get("weight", 1.0) if isinstance(b, dict) and "weight" in b else 1.0),
            reverse=True,
        )
        for branch in sorted_branches:
            if not isinstance(branch, dict):
                continue
            b_weight = float(branch.get("weight", 1.0) if "weight" in branch else 1.0)
            if b_weight <= 0.01:
                continue
            hops = branch.get("hops") or []
            if len(hops) < 3:
                continue
            # Cài đặt từ hop 1 (Agg) tới hop áp chót (Agg đích / Core -> Agg đích); Access nguồn & đích đã có Proxy/Local
            for idx in range(1, len(hops) - 1):
                cur_sw = hops[idx]
                nxt_sw = hops[idx + 1]
                cur_dpid = self._resolve_sw_name_to_dpid(cur_sw)
                if cur_dpid <= 0 or cur_dpid in seen_sw_port:
                    continue
                dp_mid = self.datapaths.get(cur_dpid)
                out_port = self._resolve_port_for_neighbor(cur_dpid, nxt_sw)
                if not dp_mid or out_port <= 0:
                    continue
                parser_mid = dp_mid.ofproto_parser
                m_mid = self._build_l4_match(
                    parser_mid, proto, src_ip, dst_ip, src_port, dst_port
                )
                if m_mid:
                    self.add_flow(
                        dp_mid,
                        priority=prio,
                        match=m_mid,
                        actions=[parser_mid.OFPActionOutput(out_port)],
                        idle_timeout=idle_to,
                        flags=0,
                        table_id=0,
                        cookie=0x1001,
                    )
                    seen_sw_port.add(cur_dpid)
                    installed += 1
        return installed

    def _register_steered_flow_accounting(
        self, src_dpid, dst_dpid, src_ip, dst_ip, src_port, dst_port, proto, idle_to
    ):
        """
        Ghi nhận metadata cho luồng Voi đã cài Priority 1000 (cookie=0x1000) và đẩy sự kiện
        FLOW_STEER_ACTIVE sang BiFlowStitcher để giữ cộng dồn đầy đủ (0x150 + 0x1000).
        """
        if not (src_ip and dst_ip and int(src_port or 0) > 0 and int(dst_port or 0) > 0):
            return
        now_ts = time.time()
        biflow_sig = tuple(sorted([(src_ip, int(src_port)), (dst_ip, int(dst_port))])) + (int(proto),)
        bf_map = getattr(self, "installed_biflows", {})
        base_info = bf_map.get(biflow_sig) if isinstance(bf_map, dict) else None
        if isinstance(base_info, dict):
            meta = {
                "flow_instance_id": base_info.get(
                    "flow_instance_id",
                    f"flow_{src_ip}_{int(src_port)}_{dst_ip}_{int(dst_port)}_{int(proto)}_{int(now_ts * 1000)}",
                ),
                "src_ip": base_info.get("src_ip", src_ip),
                "dst_ip": base_info.get("dst_ip", dst_ip),
                "src_port": int(base_info.get("src_port", src_port)),
                "dst_port": int(base_info.get("dst_port", dst_port)),
                "proto": int(proto),
                "t_birth": float(base_info.get("t_birth", now_ts)),
                "ingress_dpid": int(base_info.get("ingress_dpid", src_dpid)),
                "eff_src_dpid": int(src_dpid),
                "eff_dst_dpid": int(dst_dpid),
                "steered_dir": (src_ip, int(src_port), dst_ip, int(dst_port)),
                "idle_timeout": int(idle_to),
                "t_steered": now_ts,
            }
        else:
            meta = {
                "flow_instance_id": f"flow_{src_ip}_{int(src_port)}_{dst_ip}_{int(dst_port)}_{int(proto)}_{int(now_ts * 1000)}",
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": int(src_port),
                "dst_port": int(dst_port),
                "proto": int(proto),
                "t_birth": now_ts,
                "ingress_dpid": int(src_dpid),
                "eff_src_dpid": int(src_dpid),
                "eff_dst_dpid": int(dst_dpid),
                "steered_dir": (src_ip, int(src_port), dst_ip, int(dst_port)),
                "idle_timeout": int(idle_to),
                "t_steered": now_ts,
            }
        if not isinstance(getattr(self, "steered_biflow_meta", None), dict):
            self.steered_biflow_meta = {}
        self.steered_biflow_meta[biflow_sig] = meta
        q = getattr(self, "telemetry_queue", None)
        if q is not None:
            try:
                q.put_nowait({
                    "type": "FLOW_STEER_ACTIVE",
                    "flow_instance_id": meta["flow_instance_id"],
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "src_port": int(src_port),
                    "dst_port": int(dst_port),
                    "orig_src_ip": meta["src_ip"],
                    "orig_dst_ip": meta["dst_ip"],
                    "orig_src_port": meta["src_port"],
                    "orig_dst_port": meta["dst_port"],
                    "proto": int(proto),
                    "eff_src_dpid": int(src_dpid),
                    "eff_dst_dpid": int(dst_dpid),
                    "idle_timeout": int(idle_to),
                    "t_birth": meta["t_birth"],
                    "timestamp": now_ts,
                })
            except Exception:
                pass

    def send_flowmods_atomic_bundle(self, datapath, msgs):
        """
        TTS #8: Gửi danh sách bản tin FlowMod/GroupMod theo OpenFlow 1.4 Atomic Bundle
        (OFPBF_ATOMIC | OFPBF_ORDERED) khi có >= 2 lệnh trên cùng switch và switch đàm phán OF1.4;
        nếu chỉ 1 lệnh hoặc switch OF1.3 thì gửi trực tiếp dạng pipelined không overhead.
        Trả về: ("of14_bundle" | "of13_direct" | "empty", bundle_id_or_None).
        """
        if not datapath or not msgs:
            return "empty", None
        if len(msgs) == 1:
            datapath.send_msg(msgs[0])
            return "of13_direct", None

        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto
        can_bundle = (
            bool(getattr(self, "of14_bundles_enabled", False))
            and int(getattr(ofproto, "OFP_VERSION", 0)) >= 0x05
            and hasattr(parser, "OFPBundleCtrlMsg")
            and hasattr(parser, "OFPBundleAddMsg")
        )
        if not can_bundle:
            for m in msgs:
                datapath.send_msg(m)
            return "of13_direct", None

        bid = int(getattr(self, "_bundle_id_counter", 1))
        self._bundle_id_counter = (bid % 0xFFFFFFFE) + 1
        b_flags = getattr(ofproto, "OFPBF_ATOMIC", 1) | getattr(ofproto, "OFPBF_ORDERED", 2)
        try:
            open_req = parser.OFPBundleCtrlMsg(
                datapath, bid, getattr(ofproto, "OFPBCT_OPEN_REQUEST", 0), b_flags, []
            )
            datapath.send_msg(open_req)
            for m in msgs:
                add_req = parser.OFPBundleAddMsg(datapath, bid, b_flags, m, [])
                datapath.send_msg(add_req)
            commit_req = parser.OFPBundleCtrlMsg(
                datapath, bid, getattr(ofproto, "OFPBCT_COMMIT_REQUEST", 4), b_flags, []
            )
            datapath.send_msg(commit_req)
            return "of14_bundle", bid
        except Exception:
            for m in msgs:
                datapath.send_msg(m)
            return "of13_direct", None

    def _encode_fabric_vid(self, dst_rack_id, core_plane_idx=0, dst_agg_slot=0, egress_to_proxy=True):
        """Mã hóa 12-bit Fabric VLAN Path-ID (0xC00..0xFFF) khớp nfv_proxy.flowcell_protocol."""
        r = int(dst_rack_id) & 0x1F
        a = int(dst_agg_slot) & 0x03
        c = int(core_plane_idx) & 0x03
        p = 1 if egress_to_proxy else 0
        return 0xC00 | (p << 9) | (c << 7) | (a << 5) | r

    def _sync_proxy_host_ports(self):
        """TTS #6: Nạp bảng tĩnh dst_ip -> (dpid, host_port) xuống nfv_proxy (:6656) cho Egress Make-Before-Break 0ms."""
        sock = getattr(self, "_proxy_ctrl_sock", None)
        if not sock or not getattr(self, "host_db", None):
            return
        hosts_map = {}
        for ip, info in self.host_db.items():
            if isinstance(info, dict) and int(info.get("dpid", 0) or 0) > 0 and int(info.get("port", 0) or 0) > 0:
                hosts_map[str(ip)] = {"dpid": int(info["dpid"]), "port": int(info["port"])}
        if not hosts_map:
            return
        payload = {"cmd": "SYNC_HOST_PORTS", "hosts": hosts_map, "allow_fallback": True, "timestamp": time.time()}
        try:
            sock.sendto(json.dumps(payload).encode("utf-8"), (self.proxy_control_host, self.proxy_control_port))
        except Exception:
            pass

    def _compute_branch_fabric_vids(self, src_dpid, dst_dpid, explicit_paths=None, uplink_ports=None):
        """
        TTS #6: Tính ánh xạ uplink_port -> Fabric VLAN Path-ID (0xC00..0xFFF) từ explicit_paths
        để Ingress Proxy gắn thẻ cho Flowcell bay xuyên Agg/Core/Egress với 0 Mid-Hop FlowMod.
        """
        is_extra_dc = (int(dst_dpid) >= 33 or int(dst_dpid) <= 0)
        dst_rack_id = 0 if is_extra_dc else int(dst_dpid)
        egress_to_proxy = (not is_extra_dc)
        branch_vids = {}

        if explicit_paths:
            for ep in explicit_paths:
                if not isinstance(ep, dict):
                    continue
                nbr_name = ep.get("uplink_neighbor")
                u_port = self._resolve_port_for_neighbor(src_dpid, nbr_name)
                if u_port <= 0:
                    continue
                hops = ep.get("hops") or []
                core_idx = 0
                dst_agg_slot = 0
                for h_sw in hops:
                    hs = str(h_sw)
                    if hs.startswith("c") and hs[1:].isdigit():
                        core_idx = max(0, int(hs[1:]) - 1)
                # Agg áp chót trước Access đích quyết định dst_agg_slot (0 cho ag1/ag3, 1 cho ag2/ag4)
                if len(hops) >= 2:
                    penult = str(hops[-2])
                    if penult.startswith("ag") and penult[2:].isdigit():
                        dst_agg_slot = (int(penult[2:]) - 1) % 2
                branch_vids[str(u_port)] = self._encode_fabric_vid(
                    dst_rack_id=dst_rack_id,
                    core_plane_idx=core_idx,
                    dst_agg_slot=dst_agg_slot,
                    egress_to_proxy=egress_to_proxy,
                )

        if not branch_vids:
            u_ports = uplink_ports or self._get_switch_uplink_ports(src_dpid)
            for idx, u_p in enumerate(u_ports):
                branch_vids[str(u_p)] = self._encode_fabric_vid(
                    dst_rack_id=dst_rack_id,
                    core_plane_idx=(idx % 2),
                    dst_agg_slot=(idx % 2),
                    egress_to_proxy=egress_to_proxy,
                )
        return branch_vids

    def _install_static_fabric_vlan_rules(self, datapath, dpid):
        """
        TTS #6: Nạp bộ luật tĩnh Fabric VLAN Path-ID (0xC00..0xFFF) 1 lần trên Access/Agg/Core:
        - Access Ingress (Pri 1015): in_port=proxy, vlan=0xC00/0xC00, vlan_pcp=u_port -> Output(u_port) (giữ thẻ!)
        - Access Egress  (Pri 960):  in_port=u_port, vlan=0xE00/0xE00 (P=1) -> PopVlan -> Output(proxy-int)
        - Access Egress  (Pri 955):  in_port=u_port, vlan=0xC00/0xE00 (P=0) -> PopVlan -> GotoTable(1)
        - Agg (Pri 900 > Pri 850):   xuống rack nội cụm (R) ưu tiên hơn lên Core (C) -> 100% Valley-Free
        - Core (Pri 900 inet, Pri 880 OFPGT_FF xuống đúng Agg đích (R, A) có failover 0ms).
        """
        if not datapath or not getattr(self, "fabric_vlan_path_id_enabled", False):
            return 0
        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto
        vid_present = getattr(ofproto, "OFPVID_PRESENT", 0x1000)
        dpid_i = int(dpid)
        installed = 0

        # 1. Access Switches (DPID 1..NUM_ACCESS)
        if 1 <= dpid_i <= int(getattr(self, "num_access", DEFAULT_NUM_ACCESS)):
            proxy_port = self._get_proxy_port(dpid_i)
            u_ports = self._get_switch_uplink_ports(dpid_i)
            if proxy_port:
                for u_p in u_ports:
                    m_ing = parser.OFPMatch(
                        in_port=int(proxy_port),
                        vlan_vid=(vid_present | 0xC00, vid_present | 0xC00),
                        vlan_pcp=(int(u_p) & 0x07),
                    )
                    self.add_flow(datapath, priority=1015, match=m_ing, actions=[parser.OFPActionOutput(int(u_p))], table_id=0)
                    installed += 1
                for u_p in u_ports:
                    # P = 1 -> PopVlan -> dst proxy-int (vượt lọc vlan >= 1000 trong proxy_daemon!)
                    m_eg1 = parser.OFPMatch(
                        in_port=int(u_p),
                        vlan_vid=(vid_present | 0xE00, vid_present | 0xE00),
                    )
                    self.add_flow(
                        datapath,
                        priority=960,
                        match=m_eg1,
                        actions=[parser.OFPActionPopVlan(), parser.OFPActionOutput(int(proxy_port))],
                        table_id=0,
                    )
                    installed += 1
                    # P = 0 -> PopVlan -> GotoTable(1) (Extra-DC Reverse đơn đường)
                    m_eg0 = parser.OFPMatch(
                        in_port=int(u_p),
                        vlan_vid=(vid_present | 0xC00, vid_present | 0xE00),
                    )
                    inst_eg0 = [
                        parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, [parser.OFPActionPopVlan()]),
                        parser.OFPInstructionGotoTable(1),
                    ]
                    self.add_flow(datapath, priority=955, match=m_eg0, actions=[], instructions=inst_eg0, table_id=0)
                    installed += 1
            # Carbon P0-2: Chỉ đánh dấu đã cài khi thực sự có proxy_port & u_ports (installed > 0), tránh boot-race blackhole!
            if installed > 0 and proxy_port and u_ports:
                self._installed_fabric_vlan_dpids.add(dpid_i)
            return installed

        # 2. Aggregation Switches (DPID 17..20)
        if 17 <= dpid_i <= 32:
            if self.topo_graph.has_node(dpid_i):
                for nbr in self.topo_graph.neighbors(dpid_i):
                    edge = self.topo_graph.get_edge_data(dpid_i, nbr) or {}
                    p_no = int(edge.get("port", 0) or 0)
                    if p_no <= 0:
                        continue
                    nbr_i = int(nbr)
                    if 1 <= nbr_i <= int(getattr(self, "num_access", DEFAULT_NUM_ACCESS)):
                        # Xuống Access rack nội cụm (Pri 900 > Pri 850 -> Valley-Free)
                        m_dn = parser.OFPMatch(
                            vlan_vid=(vid_present | 0xC00 | (nbr_i & 0x1F), vid_present | 0xC1F)
                        )
                        self.add_flow(datapath, priority=900, match=m_dn, actions=[parser.OFPActionOutput(p_no)], table_id=0)
                        installed += 1
                    elif nbr_i >= 33:
                        # Lên Core plane C = nbr_i - 33 (Pri 850)
                        c_idx = (nbr_i - 33) & 0x03
                        m_up = parser.OFPMatch(
                            vlan_vid=(vid_present | 0xC00 | (c_idx << 7), vid_present | 0xD80)
                        )
                        self.add_flow(datapath, priority=850, match=m_up, actions=[parser.OFPActionOutput(p_no)], table_id=0)
                        installed += 1
            if installed > 0:
                self._installed_fabric_vlan_dpids.add(dpid_i)
            return installed

        # 3. Core Switches (DPID 33, 34...)
        if dpid_i >= 33:
            # R = 0 (inet Extra-DC) -> PopVlan -> Output(inet_port=1)
            inet_port = int(getattr(self, "inet_port", DEFAULT_INET_PORT))
            m_inet = parser.OFPMatch(vlan_vid=(vid_present | 0xC00, vid_present | 0xC1F))
            self.add_flow(
                datapath,
                priority=900,
                match=m_inet,
                actions=[parser.OFPActionPopVlan(), parser.OFPActionOutput(inet_port)],
                table_id=0,
            )
            installed += 1

            # Xuống đúng Agg đích theo (R, A) sử dụng OFPGT_FF Fast-Failover Group
            n_acc = int(getattr(self, "num_access", DEFAULT_NUM_ACCESS))
            for r_id in range(1, n_acc + 1):
                # Tìm 2 Agg nối với rack r_id
                cand_aggs = sorted(
                    int(nb) for nb in (self.topo_graph.neighbors(r_id) if self.topo_graph.has_node(r_id) else [])
                    if 17 <= int(nb) <= 32 and self.topo_graph.has_edge(dpid_i, nb)
                )
                if not cand_aggs:
                    continue
                for a_slot in range(min(2, len(cand_aggs))):
                    primary_agg = cand_aggs[a_slot]
                    backup_agg = cand_aggs[1 - a_slot] if len(cand_aggs) >= 2 else primary_agg
                    p_pri = int((self.topo_graph.get_edge_data(dpid_i, primary_agg) or {}).get("port", 0) or 0)
                    p_bak = int((self.topo_graph.get_edge_data(dpid_i, backup_agg) or {}).get("port", 0) or 0)
                    if p_pri <= 0:
                        continue
                    gid = 5000 + r_id * 4 + a_slot
                    buckets = [
                        parser.OFPBucket(
                            watch_port=p_pri,
                            watch_group=ofproto.OFPG_ANY,
                            actions=[parser.OFPActionOutput(p_pri)],
                        )
                    ]
                    if p_bak > 0 and p_bak != p_pri:
                        buckets.append(
                            parser.OFPBucket(
                                watch_port=p_bak,
                                watch_group=ofproto.OFPG_ANY,
                                actions=[parser.OFPActionOutput(p_bak)],
                            )
                        )
                    ff_key = (dpid_i, r_id, a_slot)
                    g_cmd = ofproto.OFPGC_MODIFY if ff_key in self._fabric_ff_groups else ofproto.OFPGC_ADD
                    try:
                        req_g = parser.OFPGroupMod(datapath, g_cmd, ofproto.OFPGT_FF, gid, buckets)
                        datapath.send_msg(req_g)
                        self._fabric_ff_groups[ff_key] = gid
                        m_ra = parser.OFPMatch(
                            vlan_vid=(vid_present | 0xC00 | (a_slot << 5) | (r_id & 0x1F), vid_present | 0xC7F)
                        )
                        self.add_flow(
                            datapath, priority=880, match=m_ra, actions=[parser.OFPActionGroup(group_id=gid)], table_id=0
                        )
                        installed += 1
                    except Exception:
                        # Fallback trực tiếp output primary port nếu mock parser không hỗ trợ OFPGT_FF
                        m_ra = parser.OFPMatch(
                            vlan_vid=(vid_present | 0xC00 | (a_slot << 5) | (r_id & 0x1F), vid_present | 0xC7F)
                        )
                        self.add_flow(
                            datapath, priority=880, match=m_ra, actions=[parser.OFPActionOutput(p_pri)], table_id=0
                        )
                        installed += 1
            if installed > 0:
                self._installed_fabric_vlan_dpids.add(dpid_i)
        return installed

    def _push_proxy_flow_rule(
        self, src_dpid, dst_dpid, src_ip, dst_ip, src_port, dst_port, proto,
        path_weights=None, selected_uplink_port=0, dst_host_port=0, explicit_paths=None,
        branch_vids=None
    ):
        """Gửi bản tin UDP JSON cập nhật trọng số phân rải GAT+PPO cho tiến trình nfv_proxy (khớp đúng neighbor port)."""
        if not self._proxy_ctrl_sock:
            return
        uplink_ports = self._get_switch_uplink_ports(src_dpid)
        raw_w = path_weights if isinstance(path_weights, dict) else {}
        port_weights = {}

        # Ưu tiên 1: Ánh xạ chính xác qua explicit_paths (uplink_neighbor -> port vật lý trên topo_graph)
        if explicit_paths:
            for ep in explicit_paths:
                nbr_name = ep.get("uplink_neighbor")
                w_val = max(float(ep.get("weight", 0.0)), 0.0)
                p_no = self._resolve_port_for_neighbor(src_dpid, nbr_name)
                if p_no > 0:
                    port_weights[str(p_no)] = w_val

        # Ưu tiên 2: Ánh xạ theo số cổng hoặc path_c1/path_c2 đã sắp xếp
        if not port_weights and uplink_ports:
            if all(str(p) in raw_w or int(p) in raw_w for p in uplink_ports):
                for p in uplink_ports:
                    port_weights[str(p)] = float(raw_w.get(str(p), raw_w.get(p, 1.0 / len(uplink_ports))))
            else:
                sorted_vals = [float(v) for _, v in sorted(raw_w.items())] if raw_w else []
                for idx, p in enumerate(uplink_ports):
                    port_weights[str(p)] = sorted_vals[idx] if idx < len(sorted_vals) else (1.0 / len(uplink_ports))

        if port_weights:
            tot_w = sum(max(v, 0.0) for v in port_weights.values())
            if tot_w > 0:
                port_weights = {k: round(max(v, 0.0) / tot_w, 4) for k, v in port_weights.items()}
            elif uplink_ports:
                port_weights = {str(p): round(1.0 / len(uplink_ports), 4) for p in uplink_ports}

        payload = {
            "cmd": "UPSERT_FLOW",
            "src_dpid": int(src_dpid),
            "dst_dpid": int(dst_dpid),
            "five_tuple": {
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": int(src_port),
                "dst_port": int(dst_port),
                "proto": int(proto),
            },
            "uplink_weights": port_weights,
            "selected_uplink_port": int(selected_uplink_port),
            "dst_host_port": int(dst_host_port),
            "timestamp": time.time(),
        }
        if branch_vids:
            payload["branch_vids"] = branch_vids
        try:
            self._proxy_ctrl_sock.sendto(
                json.dumps(payload).encode("utf-8"),
                (self.proxy_control_host, self.proxy_control_port)
            )
        except Exception:
            pass

    def _delete_proxy_flow_rule(
        self, src_dpid, dst_dpid, src_ip, dst_ip, src_port, dst_port, proto
    ):
        """Gửi bản tin UDP JSON DELETE_FLOW tới nfv_proxy (:6656) khi luật Priority 1000 (0x1000) hết hạn."""
        sock = getattr(self, "_proxy_ctrl_sock", None)
        if not sock:
            return
        payload = {
            "cmd": "DELETE_FLOW",
            "src_dpid": int(src_dpid),
            "dst_dpid": int(dst_dpid),
            "five_tuple": {
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": int(src_port),
                "dst_port": int(dst_port),
                "proto": int(proto),
            },
            "timestamp": time.time(),
        }
        try:
            sock.sendto(
                json.dumps(payload).encode("utf-8"),
                (self.proxy_control_host, self.proxy_control_port),
            )
        except Exception:
            pass

    def steer_elephant_flow(
        self, src_dpid, src_ip, dst_ip, src_port, dst_port, proto,
        selected_uplink_port=0, path_weights=None, explicit_paths=None
    ):
        """
        Tác dụng  : Cài đặt luật chuyển hướng ưu tiên cao (Priority 1000, Table 0) tách theo in_port
                    để chống loop vào proxy-int (Ingress Slicer + Egress Reassembler), hoặc Fallback
                    đẩy trực tiếp ra uplink nếu nfv_proxy chưa bật.
        """
        datapath = self.datapaths.get(src_dpid)
        if not datapath:
            return False

        src_host_info = self.host_db.get(src_ip, {})
        dst_host_info = self.host_db.get(dst_ip, {})
        dst_dpid = int(dst_host_info.get("dpid", 0))
        dst_host_port = int(dst_host_info.get("port", 0))
        src_ports_by_dpid = src_host_info.get("ports_by_dpid") or {}
        if int(src_dpid) in src_ports_by_dpid:
            src_host_port = src_ports_by_dpid[int(src_dpid)]
        elif int(src_host_info.get("dpid", 0)) == int(src_dpid):
            src_host_port = src_host_info.get("port")
        else:
            src_host_port = None

        # Lưu lượng Intra-Rack (cùng Access Switch) đi 1 hop trực tiếp, không đẩy ra proxy/uplink
        # Trả False để không gửi OFPBarrierRequest giả và không ghi dòng rác vào time_to_steer_11_stages.csv
        if dst_dpid > 0 and dst_dpid == int(src_dpid):
            return False

        parser = datapath.ofproto_parser
        ofproto = datapath.ofproto
        idle_to = int(getattr(self, "gated_flowmod_idle_timeout", 60))
        prio = int(getattr(self, "gated_flowmod_priority", 1000))
        proxy_port = self._get_proxy_port(src_dpid) if getattr(self, "nfv_proxy_enabled", False) else None

        if proxy_port and src_host_port:
            # 0. Kiểm tra và xây dựng match Ingress trước khi lập trình Data Plane
            match_in = self._build_l4_match(
                parser, proto, src_ip, dst_ip, src_port, dst_port, in_port=src_host_port
            )
            if not match_in:
                return False

            # Đảm bảo luật Priority 1010/1020 tách từ proxy-int chống loop trên cả Ingress và Egress
            self._ensure_proxy_split_rules(datapath, src_dpid)
            dst_dp = self.datapaths.get(dst_dpid) if dst_dpid > 0 else None
            dst_proxy_port = self._get_proxy_port(dst_dpid) if dst_dp else None
            if dst_dp and dst_proxy_port and dst_host_port > 0:
                self._ensure_proxy_split_rules(dst_dp, dst_dpid)

            use_fabric_vlan = bool(getattr(self, "fabric_vlan_path_id_enabled", False))
            branch_vids = None
            if use_fabric_vlan:
                if src_dpid not in getattr(self, "_installed_fabric_vlan_dpids", set()):
                    self._install_static_fabric_vlan_rules(datapath, src_dpid)
                if dst_dp and dst_dpid not in getattr(self, "_installed_fabric_vlan_dpids", set()):
                    self._install_static_fabric_vlan_rules(dst_dp, dst_dpid)
                branch_vids = self._compute_branch_fabric_vids(
                    src_dpid=src_dpid, dst_dpid=dst_dpid, explicit_paths=explicit_paths
                )

            # [MAKE-BEFORE-BREAK - P0.2.2]
            # Bước 1: Đẩy trọng số phân tải & vai trò INGRESS/EGRESS cho daemon nfv_proxy (:6656) TRƯỚC TIÊN
            self._push_proxy_flow_rule(
                src_dpid=src_dpid,
                dst_dpid=dst_dpid,
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                proto=proto,
                path_weights=path_weights,
                selected_uplink_port=selected_uplink_port,
                dst_host_port=dst_host_port,
                explicit_paths=explicit_paths,
                branch_vids=branch_vids,
            )

            mid_rules = 0
            if not use_fabric_vlan:
                # Bước 2 (Legacy per-flow): Cài đặt Egress Rule (Priority 950, cookie=0x950) trên dst_dpid
                if dst_dp and dst_proxy_port and dst_host_port > 0:
                    dst_parser = dst_dp.ofproto_parser
                    dst_ofproto = dst_dp.ofproto
                    for u_port in self._get_switch_uplink_ports(dst_dpid):
                        m_eg_in = self._build_l4_match(
                            dst_parser, proto, src_ip, dst_ip, src_port, dst_port, in_port=u_port
                        )
                        if m_eg_in:
                            self.add_flow(
                                dst_dp,
                                priority=950,
                                match=m_eg_in,
                                actions=[dst_parser.OFPActionOutput(dst_proxy_port)],
                                idle_timeout=idle_to,
                                flags=dst_ofproto.OFPFF_SEND_FLOW_REM,
                                table_id=0,
                                cookie=0x950,
                            )

                # Bước 3 (Legacy per-flow): Cài đặt luật End-to-End tại các Switch trung gian (Aggregation & Core)
                mid_rules = self._install_end_to_end_hop_rules(
                    explicit_paths=explicit_paths,
                    proto=proto,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=src_port,
                    dst_port=dst_port,
                    idle_to=idle_to,
                    prio=prio,
                )

            # Bước 4 (SAU CÙNG): Bật Ingress Rule (Priority 1000, cookie=0x1000) dẫn lưu lượng host vào proxy-int
            self.add_flow(
                datapath,
                priority=prio,
                match=match_in,
                actions=[parser.OFPActionOutput(proxy_port)],
                idle_timeout=idle_to,
                flags=ofproto.OFPFF_SEND_FLOW_REM,
                table_id=0,
                cookie=0x1000,
            )
            self._register_steered_flow_accounting(
                src_dpid=src_dpid,
                dst_dpid=dst_dpid,
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                proto=proto,
                idle_to=idle_to,
            )
            log_st = self.logger.debug if getattr(self, "quiet_hotpath_logs", False) else self.logger.info
            log_st(
                f"[STEER-PROXY] Luồng Voi {src_ip}:{src_port} -> {dst_ip}:{dst_port} (DPID {src_dpid}->{dst_dpid}) "
                f"đã bẻ lái an toàn (Make-Before-Break, fabric_vlan={use_fabric_vlan}) qua proxy-int "
                f"(in_port={src_host_port} -> Port {proxy_port}, mid_e2e_rules={mid_rules}, weights={path_weights})."
            )
            return True

        # Fallback an toàn khi chưa bật NFV Proxy: chọn cổng thật từ explicit_paths hoặc selected_uplink_port
        target_port = 0
        best_branch = None
        if explicit_paths:
            best_branch = max(explicit_paths, key=lambda ep: float(ep.get("weight", 0.0)))
            target_port = self._resolve_port_for_neighbor(src_dpid, best_branch.get("uplink_neighbor"))
        if target_port <= 0 and selected_uplink_port and int(selected_uplink_port) > 0:
            target_port = int(selected_uplink_port)
        if target_port > 0:
            match_fb = self._build_l4_match(
                parser, proto, src_ip, dst_ip, src_port, dst_port, in_port=src_host_port
            )
            if not match_fb:
                return False
            self.add_flow(
                datapath,
                priority=prio,
                match=match_fb,
                actions=[parser.OFPActionOutput(target_port)],
                idle_timeout=idle_to,
                flags=ofproto.OFPFF_SEND_FLOW_REM,
                table_id=0,
                cookie=0x1000,
            )
            if best_branch:
                self._install_end_to_end_hop_rules(
                    explicit_paths=[best_branch],
                    proto=proto,
                    src_ip=src_ip,
                    dst_ip=dst_ip,
                    src_port=src_port,
                    dst_port=dst_port,
                    idle_to=idle_to,
                    prio=prio,
                )
            self._register_steered_flow_accounting(
                src_dpid=src_dpid,
                dst_dpid=dst_dpid,
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                proto=proto,
                idle_to=idle_to,
            )
            self.logger.info(
                f"[STEER-UPLINK] Luồng Voi {src_ip}:{src_port} -> {dst_ip}:{dst_port} trên DPID={src_dpid} "
                f"đã chuyển hướng trực tiếp ra uplink Port {target_port}."
            )
            return True

        self.logger.warning(f"[!] Switch DPID={src_dpid} không có cả proxy-int lẫn uplink khả dụng để steer!")
        return False

    def execute_steer_with_barrier(self, steer_ctx):
        """
        Cài đặt luật bẻ lái (hỗ trợ cả Forward Push tại src_dpid và Reverse Pull tại dst_dpid)
        và gửi ngay OFPBarrierRequest để đo chính xác mốc T10/T11 (WP12 Time-to-Steer).
        """
        if not isinstance(steer_ctx, dict):
            return False
        t10_flowmod_sent = time.time()
        orig_src_dpid = int(steer_ctx.get("src_dpid", 0))
        orig_src_ip = steer_ctx.get("src_ip")
        orig_dst_ip = steer_ctx.get("dst_ip")
        orig_src_port = int(steer_ctx.get("src_port", 0))
        orig_dst_port = int(steer_ctx.get("dst_port", 0))
        proto = int(steer_ctx.get("proto", 6))
        steer_dir = str(steer_ctx.get("steer_direction", "forward")).lower()

        eff_src_dpid = orig_src_dpid
        eff_src_ip, eff_dst_ip = orig_src_ip, orig_dst_ip
        eff_src_port, eff_dst_port = orig_src_port, orig_dst_port

        if steer_dir == "reverse":
            cand_rev_dpid = int(
                steer_ctx.get("dst_dpid") or self.host_db.get(orig_dst_ip, {}).get("dpid", 0)
            )
            if cand_rev_dpid > 0 and cand_rev_dpid != orig_src_dpid and cand_rev_dpid in self.datapaths:
                eff_src_dpid = cand_rev_dpid
                eff_src_ip, eff_dst_ip = orig_dst_ip, orig_src_ip
                eff_src_port, eff_dst_port = orig_dst_port, orig_src_port

        datapath = self.datapaths.get(eff_src_dpid)
        if not datapath:
            return False

        ok = self.steer_elephant_flow(
            src_dpid=eff_src_dpid,
            src_ip=eff_src_ip,
            dst_ip=eff_dst_ip,
            src_port=eff_src_port,
            dst_port=eff_dst_port,
            proto=proto,
            selected_uplink_port=int(steer_ctx.get("selected_uplink_port", 0)),
            path_weights=steer_ctx.get("path_weights"),
            explicit_paths=steer_ctx.get("explicit_paths"),
        )
        if not ok:
            return False

        try:
            parser = datapath.ofproto_parser
            barrier_req = parser.OFPBarrierRequest(datapath)
            datapath.set_xid(barrier_req)
            barrier_xid = barrier_req.xid
            t10b_barrier_sent = time.time()
            ctx_copy = dict(steer_ctx)
            ts_env = dict(ctx_copy.get("timestamps_envelope") or {})
            ts_env["t10_flowmod_sent"] = t10_flowmod_sent
            ts_env["t10b_barrier_sent"] = t10b_barrier_sent
            ctx_copy["timestamps_envelope"] = ts_env
            self.pending_steer_barriers[(eff_src_dpid, barrier_xid)] = ctx_copy
            datapath.send_msg(barrier_req)
        except Exception:
            pass
        return True

    @set_ev_cls(ofp_event.EventOFPBarrierReply, MAIN_DISPATCHER)
    def barrier_reply_handler(self, ev):
        """Đón EventOFPBarrierReply (mốc T11), tính 11 giai đoạn TTS và phát sang management_plane."""
        t11_barrier_ack = time.time()
        msg = ev.msg
        dpid = msg.datapath.id
        xid = msg.xid
        steer_ctx = self.pending_steer_barriers.pop((dpid, xid), None)
        if steer_ctx is None:
            return

        env = steer_ctx.get("timestamps_envelope") or {}
        sw = steer_ctx.get("ai_stopwatch_sec") or {}
        t0 = float(env.get("t0_packet_in") or env.get("t5_mp_ipc_recv") or t11_barrier_ack)
        t1 = float(env.get("t1_flow_init_done") or t0)
        t2 = float(env.get("t2_probe_req_sent") or t1)
        t3 = float(env.get("t3_probe_reply_recv") or t2)
        t4 = float(env.get("t4_ryu_ipc_send") or t3)
        t5 = float(env.get("t5_mp_ipc_recv") or t4)
        t6 = float(env.get("t6_mp_zmq_send") or t5)
        t10 = float(env.get("t10_flowmod_sent") or t11_barrier_ack)
        t10b = float(env.get("t10b_barrier_sent") or t10)
        t11 = t11_barrier_ack

        dt_cls = float(sw.get("dt_cls", 0.0))
        dt_gat_ppo = float(sw.get("dt_gat_ppo", 0.0))
        dt_ai = dt_cls + dt_gat_ppo
        t9_recv = env.get("t9_ai_reply_recv")
        t9b_ryu = env.get("t9b_ryu_steer_recv")
        if t9_recv is not None and float(t9_recv) >= t6:
            # Tách bạch chính xác Stage 7 (nửa RTT ZeroMQ :5555) khỏi Stage 10 (IPC :6655 + hàng đợi Ryu + Gate)
            t9_recv_f = float(t9_recv)
            dt_net_one_way = max(0.0, ((t9_recv_f - t6) - dt_ai) / 2.0)
            t7 = t6 + dt_net_one_way
            t8 = t7 + dt_cls
            t9 = t8 + dt_gat_ppo
        elif t9b_ryu is not None and float(t9b_ryu) >= t6:
            t9b_f = float(t9b_ryu)
            dt_net_one_way = max(0.0, ((t9b_f - t6) - dt_ai) / 2.0)
            t7 = t6 + dt_net_one_way
            t8 = t7 + dt_cls
            t9 = t8 + dt_gat_ppo
        else:
            dt_net_one_way = max(0.0, ((t10 - t6) - dt_ai) / 2.0)
            t7 = t6 + dt_net_one_way
            t8 = t7 + dt_cls
            t9 = t8 + dt_gat_ppo

        t9b_eff = float(t9b_ryu) if (t9b_ryu is not None and float(t9b_ryu) >= t9) else min(max(t9, t10), t10)
        stage10_ms = round(max(0.0, t10 - t9) * 1000.0, 4)
        stage10a_ms = round(max(0.0, min(t9b_eff, t10) - t9) * 1000.0, 4)
        stage10b_ms = round(max(0.0, stage10_ms - stage10a_ms), 4)
        stage11_ms = round(max(0.0, t11 - t10) * 1000.0, 4)
        stage11a_ms = round(max(0.0, min(t10b, t11) - t10) * 1000.0, 4)
        stage11b_ms = round(max(0.0, stage11_ms - stage11a_ms), 4)
        active_tts_ms = round(max(0.0, t11 - t2) * 1000.0, 4)
        is_catchup = (abs(t1 - t0) < 1e-6 and abs(t3 - t0) < 1e-6 and abs(t5 - t0) < 1e-6)
        steer_source = str(steer_ctx.get("steer_source") or ("catchup_500ms" if is_catchup else "early"))

        tts_record = {
            "type": "TIME_TO_STEER_COMPLETED",
            "flow_instance_id": steer_ctx.get("flow_instance_id", "unknown"),
            "src_dpid": dpid,
            "src_ip": steer_ctx.get("src_ip", ""),
            "dst_ip": steer_ctx.get("dst_ip", ""),
            "src_port": int(steer_ctx.get("src_port", 0)),
            "dst_port": int(steer_ctx.get("dst_port", 0)),
            "proto": int(steer_ctx.get("proto", 6)),
            "selected_uplink_port": int(steer_ctx.get("selected_uplink_port", 0)),
            "t0": round(t0, 6), "t1": round(t1, 6), "t2": round(t2, 6), "t3": round(t3, 6),
            "t4": round(t4, 6), "t5": round(t5, 6), "t6": round(t6, 6), "t7": round(t7, 6),
            "t8": round(t8, 6), "t9": round(t9, 6), "t10": round(t10, 6), "t11": round(t11, 6),
            "stage1_ms": round(max(0.0, t1 - t0) * 1000.0, 4),
            "stage2_ms": round(max(0.0, t2 - t1) * 1000.0, 4),
            "stage3_ms": round(max(0.0, t3 - t2) * 1000.0, 4),
            "stage4_ms": round(max(0.0, t4 - t3) * 1000.0, 4),
            "stage5_ms": round(max(0.0, t5 - t4) * 1000.0, 4),
            "stage6_ms": round(max(0.0, t6 - t5) * 1000.0, 4),
            "stage7_ms": round(max(0.0, t7 - t6) * 1000.0, 4),
            "stage8_ms": round(dt_cls * 1000.0, 4),
            "stage9_ms": round(dt_gat_ppo * 1000.0, 4),
            "stage10_ms": stage10_ms,
            "stage11_ms": stage11_ms,
            "total_tts_ms": round(max(0.0, t11 - t0) * 1000.0, 4),
            "active_tts_ms": active_tts_ms,
            "stage10a_ipc_ms": stage10a_ms,
            "stage10b_gate_wait_ms": stage10b_ms,
            "stage11a_flowmod_build_ms": stage11a_ms,
            "stage11b_barrier_rtt_ms": stage11b_ms,
            "steer_source": steer_source,
            "timestamp": t11,
        }
        try:
            self.telemetry_queue.put_nowait(tts_record)
        except Exception:
            pass

    def _get_flow_current_bytes(self, dpid, src_ip, dst_ip, src_port, dst_port, proto):
        """Tra cứu dung lượng byte hiện tại của luồng từ bộ đếm viễn trắc."""
        f_key = (dpid, src_ip, dst_ip, src_port, dst_port, proto)
        return int(self.flow_total_bytes.get(f_key, 0))

    def _try_promote_gated_candidate(self, flow_key, total_bytes, delta_bytes=None, fin_rst_seen=False, active_delta=None):
        """
        Kiểm tra hợp nhất Stage 2 Gate:
        Chỉ chuyển hướng khi luồng nằm trong elephant_candidates, tổng byte >= ngưỡng Gate (32KB),
        còn đang truyền tích cực (delta_bytes > 0 nếu bật require_active_delta) và chưa thấy FIN/RST.
        """
        if not getattr(self, "gated_steering_enabled", False):
            return False
        cand = self.elephant_candidates.get(flow_key)
        if not cand or flow_key in self.gated_steered_flows:
            return False
        dpid, s_ip, d_ip, s_pt, d_pt, proto = flow_key
        sig = tuple(sorted([(s_ip, s_pt), (d_ip, d_pt)])) + (proto,)
        if fin_rst_seen:
            self.elephant_candidates.pop(flow_key, None)
            if proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP):
                self._promote_tap_cut_through_once(self.datapaths.get(dpid), dpid, sig, s_ip, d_ip, s_pt, d_pt, proto)
            return False

        gate_thresh = int(getattr(self, "gated_byte_threshold", 32768))
        # TTS #4: Confidence-Adaptive Byte-Gate (Precision OOF 99.50% tại P >= 0.85 trên LightGBM 13f)
        if (
            getattr(self, "adaptive_gate_enabled", False)
            and float(cand.get("elephant_prob", 0.0) or 0.0) >= float(getattr(self, "adaptive_gate_high_prob", 0.85))
            and not fin_rst_seen
        ):
            min_d = int(getattr(self, "adaptive_gate_min_delta_bytes", 8192))
            if delta_bytes is None or int(delta_bytes) >= min_d or int(total_bytes) >= gate_thresh:
                gate_thresh = min(gate_thresh, int(getattr(self, "adaptive_gate_low_byte_threshold", 16384)))

        if int(total_bytes) < gate_thresh:
            return False
        # Giữ chặn active delta cho vùng 32-48KB (chống Ghost Rules), nhưng cho phép thăng cấp
        # nếu đã >= 48KB và chưa FIN/RST (tránh bỏ sót luồng 64-120KB khi bộ đếm OVS trễ 1 nhịp)
        strong_gate_thresh = max(gate_thresh + 16384, 49152)
        eff_active_delta = delta_bytes if active_delta is None else active_delta
        if (
            getattr(self, "gated_require_active_delta", True)
            and int(total_bytes) < strong_gate_thresh
            and eff_active_delta is not None
            and int(eff_active_delta) <= 0
        ):
            return False

        log_fn = self.logger.debug if getattr(self, "quiet_hotpath_logs", False) else self.logger.info
        log_fn(
            f"[GATED-STAGE2] Luồng {cand['src_ip']}:{cand['src_port']} -> {cand['dst_ip']}:{cand['dst_port']} "
            f"trên DPID={cand['src_dpid']} đạt {total_bytes}B >= {gate_thresh}B (delta={delta_bytes}, p={cand.get('elephant_prob', 0.0):.3f}). "
            f"Kích hoạt FlowMod Priority {self.gated_flowmod_priority}!"
        )
        self.gated_steered_flows.add(flow_key)
        self.elephant_candidates.pop(flow_key, None)
        # TTS #5: Tránh gửi 2x OFPFC_MODIFY_STRICT Cut-Through ngay trước Priority 1000 + Barrier trên cùng dpid
        defer_cut = bool(getattr(self, "defer_cut_through_after_steer", False))
        if proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) and not defer_cut:
            self._promote_tap_cut_through_once(self.datapaths.get(dpid), dpid, sig, s_ip, d_ip, s_pt, d_pt, proto)
        res = self.execute_steer_with_barrier(cand)
        if proto in (inet.IPPROTO_TCP, inet.IPPROTO_UDP) and defer_cut:
            # Priority 1000 đã ghi đè chiều forward trên Table 0; chỉ đánh dấu cắt Tap nhẹ cho chiều ngược sau Barrier
            self._promote_tap_cut_through_once(self.datapaths.get(dpid), dpid, sig, s_ip, d_ip, s_pt, d_pt, proto)
        return res

    def _candidate_gate_poller_loop(self):
        """
        GreenThread dự phòng kiểm tra định kỳ (20ms + chống trùng 16ms) CHỈ cho Elephant Candidates
        đã Cut-Through (ví dụ UDP hoặc fallback). Các ứng viên TCP đang mở Tap được kiểm tra
        Event-Driven trực tiếp trong packet_in_handler nên không cần gửi OFPFlowStatsRequest.
        """
        while getattr(self, "ipc_running", True):
            hub.sleep(0.020)
            if not self.elephant_candidates:
                continue
            now_ts = time.time()
            target_dpids = set()
            for fk in list(self.elephant_candidates.keys()):
                dpid_k, s_ip, d_ip, s_pt, d_pt, pr = fk
                sig_k = tuple(sorted([(s_ip, s_pt), (d_ip, d_pt)])) + (pr,)
                if (int(dpid_k), sig_k) in self.cut_through_promoted:
                    target_dpids.add(int(dpid_k))
            for dpid in target_dpids:
                last_req = float(self._last_flow_stats_req_ts.get(dpid, 0.0))
                last_rep = float(self._last_flow_stats_reply_ts.get(dpid, 0.0))
                if (now_ts - max(last_req, last_rep)) < 0.016:
                    continue
                dp = self.datapaths.get(dpid)
                if not dp:
                    continue
                try:
                    self._send_biflow_stats_request(dp, dpid)
                except Exception:
                    pass

    def _handle_flow_cut_through_command(self, msg):
        """Ngắt Tap ngay trên Table 0 khi AI Engine kết luận luồng TCP/UDP là Mice (is_elephant == 0)."""
        if not isinstance(msg, dict):
            return False
        ft = msg.get("five_tuple") or {}
        src_ip = ft.get("src_ip")
        dst_ip = ft.get("dst_ip")
        if not (src_ip and dst_ip):
            return False
        src_dpid = int(ft.get("src_dpid") or self.host_db.get(src_ip, {}).get("dpid", 0))
        src_port = int(ft.get("src_port", 0))
        dst_port = int(ft.get("dst_port", 0))
        proto = int(ft.get("proto", inet.IPPROTO_TCP))
        if src_dpid <= 0 or src_port <= 0 or dst_port <= 0 or proto not in (inet.IPPROTO_TCP, inet.IPPROTO_UDP):
            return False

        flow_key = (src_dpid, src_ip, dst_ip, src_port, dst_port, proto)
        if flow_key in self.elephant_candidates or flow_key in self.gated_steered_flows:
            return False
        sig = tuple(sorted([(src_ip, src_port), (dst_ip, dst_port)])) + (proto,)
        if getattr(self, "dual_scale_enabled", True) and (src_dpid, sig) not in self.tcp_tail_harvested:
            return False
        return self._promote_tap_cut_through_once(
            self.datapaths.get(src_dpid), src_dpid, sig, src_ip, dst_ip, src_port, dst_port, proto
        )

    def apply_cross_shard_sync_event(self, evt):
        """
        TTS #12a: Đồng bộ sự kiện PORT_STATUS_EVENT / HOST_LEARNED giữa 3 Sharded Controllers
        (qua Cross-Shard ZMQ PUB/SUB :6657) để mọi Shard giữ topo_graph & host_db nhất quán < 0.5 ms.
        """
        if not isinstance(evt, dict):
            return False
        etype = evt.get("type")
        if etype == "PORT_STATUS_EVENT":
            dpid_ev = int(evt.get("dpid", 0) or 0)
            port_no = int(evt.get("port_no", 0) or 0)
            is_up = bool(evt.get("is_up", True))
            if dpid_ev > 0 and port_no > 0 and self.topo_graph.has_node(dpid_ev):
                changed = False
                for nbr in list(self.topo_graph.neighbors(dpid_ev)):
                    ed = self.topo_graph.get_edge_data(dpid_ev, nbr) or {}
                    if int(ed.get("port", 0) or 0) == port_no:
                        if not is_up:
                            self.topo_graph.remove_edge(dpid_ev, nbr)
                            changed = True
                if changed:
                    self.next_hop_cache.clear()
                return changed
            return False
        if etype == "HOST_LEARNED":
            ip = evt.get("ip")
            mac = evt.get("mac")
            h_dpid = int(evt.get("dpid", 0) or 0)
            h_port = int(evt.get("port", 0) or 0)
            if ip and h_dpid > 0 and h_port > 0:
                self.host_db[str(ip)] = {"mac": mac or "00:00:00:00:00:00", "dpid": h_dpid, "port": h_port}
                return True
        return False

    def _dispatch_steer_ipc_msg(self, msg):
        """Bộ điều phối thống nhất các bản tin điều khiển gửi từ Management Plane xuống cổng 6655."""
        if not isinstance(msg, dict):
            return
        mtype = msg.get("msg_type")
        if mtype == "WCMP_WEIGHTS_UPDATE":
            self._handle_wcmp_weights_update(msg)
        elif mtype == "FLOW_CUT_THROUGH":
            self._handle_flow_cut_through_command(msg)
        else:
            self._handle_ai_steer_command(msg)

    def _handle_ai_steer_command(self, steer_msg):
        """
        Tác dụng  : Thực thi quyết định điều hướng STEER_DECISION_REP gửi từ ZmqAiBridgeClient.
        Mô tả     : Stage 1 gắn cờ Elephant Candidate trong RAM; Stage 2 đợi đủ ngưỡng Gate (48KB)
                    kèm hoạt động truyền thực tế trước khi cài FlowMod Priority 1000 & đo TTS Barrier.
        """
        if not isinstance(steer_msg, dict):
            return False
        ai_dec = steer_msg.get("ai_decision", {})
        if int(ai_dec.get("is_elephant", 0)) != 1:
            return False

        ft = steer_msg.get("five_tuple", {})
        src_ip = ft.get("src_ip")
        dst_ip = ft.get("dst_ip")
        if not (src_ip and dst_ip):
            return False

        src_dpid = int(ft.get("src_dpid") or self.host_db.get(src_ip, {}).get("dpid", 0))
        dst_dpid = int(ft.get("dst_dpid") or self.host_db.get(dst_ip, {}).get("dpid", 0))
        src_port = int(ft.get("src_port", 0))
        dst_port = int(ft.get("dst_port", 0))
        proto = int(ft.get("proto", 0))
        uplink_port = int(ai_dec.get("selected_uplink_port", 0))
        if src_dpid <= 0 or src_port <= 0 or dst_port <= 0:
            return False
        # Chặn tuyệt đối Intra-Rack 1-hop ngay từ Stage 1
        if dst_dpid > 0 and src_dpid == dst_dpid:
            return False

        flow_key = (src_dpid, src_ip, dst_ip, src_port, dst_port, proto)
        ts_env = dict(steer_msg.get("timestamps_envelope") or {})
        t_ryu_recv = time.time()
        ts_env["t9b_ryu_steer_recv"] = t_ryu_recv
        ts_env.setdefault("t9_ai_reply_recv", t_ryu_recv)
        steer_ctx = {
            "flow_instance_id": steer_msg.get("flow_instance_id", "unknown"),
            "src_dpid": src_dpid,
            "dst_dpid": dst_dpid,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "src_port": src_port,
            "dst_port": dst_port,
            "proto": proto,
            "steer_direction": str(ai_dec.get("steer_direction", "forward")),
            "elephant_prob": float(ai_dec.get("elephant_prob", 0.0) or 0.0),
            "steer_source": str(steer_msg.get("steer_source") or "early"),
            "selected_uplink_port": uplink_port,
            "path_weights": ai_dec.get("path_weights") or {},
            "explicit_paths": ai_dec.get("explicit_paths") or [],
            "timestamps_envelope": ts_env,
            "ai_stopwatch_sec": steer_msg.get("ai_stopwatch_sec") or {},
            "candidate_time": time.time(),
        }

        if getattr(self, "gated_steering_enabled", False):
            if flow_key in self.gated_steered_flows:
                return True

            # Stage 1: Đánh dấu Elephant Candidate mềm trong RAM Controller
            self.elephant_candidates[flow_key] = steer_ctx
            dl_map = getattr(self, "tcp_tap_cut_deadlines", None)
            if isinstance(dl_map, dict):
                sig_cand = tuple(sorted([(src_ip, src_port), (dst_ip, dst_port)])) + (proto,)
                dl_map.pop((src_dpid, sig_cand), None)
            log_s1 = self.logger.debug if getattr(self, "quiet_hotpath_logs", False) else self.logger.info
            log_s1(
                f"[GATED-STAGE1] Gắn cờ Elephant Candidate cho {src_ip}:{src_port} -> {dst_ip}:{dst_port} "
                f"trên DPID={src_dpid}->{dst_dpid} (dir={steer_ctx['steer_direction']}, p={steer_ctx['elephant_prob']:.3f}, chờ Gate {self.gated_byte_threshold}B)."
            )

            current_bytes = self._get_flow_current_bytes(src_dpid, src_ip, dst_ip, src_port, dst_port, proto)
            meta = self.flow_gate_meta.get(flow_key, {})
            delta_b = meta.get("delta_bytes", current_bytes if current_bytes > 0 else 0)
            fin_flag = bool(meta.get("fin_rst_seen", 0) or meta.get("finished_early", 0))
            # Nếu luồng đã vượt mốc 32KB ngay lúc AI trả kết quả và chưa FIN/RST -> thăng cấp tức thì
            if current_bytes >= int(getattr(self, "gated_byte_threshold", 32768)) and not fin_flag:
                delta_b = max(int(delta_b or 0), current_bytes)
            self._try_promote_gated_candidate(
                flow_key,
                total_bytes=current_bytes,
                delta_bytes=delta_b,
                fin_rst_seen=fin_flag,
            )
            return True

        return self.execute_steer_with_barrier(steer_ctx)

    def _steer_ipc_receiver_loop(self):
        """
        Tác dụng  : Lắng nghe kết nối ZeroMQ PULL nội bộ (tcp://127.0.0.1:6655) nhận lệnh điều hướng Luồng Voi tức thời.
        Mô tả     : Duy trì ZeroMQ PULL socket (tự động fallback về TCP nếu chưa cài pyzmq) để ZmqAiBridgeClient
                    trên management_plane.py đẩy thẳng gói STEER_DECISION_REP xuống Ryu với độ trễ micro-giây.
        Gọi bởi   : Luồng nền self.steer_ipc_thread khởi chạy trong __init__() khi ai_plane_bridge.enable = true.
        Đầu vào   : Không có.
        Đầu ra    : None.
        """
        zmq_mod = zmq_green if (getattr(self, "event_driven_zmq_green", False) and zmq_green is not None) else zmq
        if zmq_mod is not None:
            ctx = zmq_mod.Context()
            pull_sock = ctx.socket(zmq_mod.PULL)
            pull_sock.setsockopt(zmq_mod.RCVHWM, 10000)
            use_green_ev = (zmq_mod is zmq_green)
            pull_sock.setsockopt(zmq_mod.RCVTIMEO, 50 if use_green_ev else 0)
            pull_sock.setsockopt(zmq_mod.LINGER, 0)
            endpoint = f"tcp://{self.steer_ipc_host}:{self.steer_ipc_port}"
            try:
                pull_sock.bind(endpoint)
                self.logger.info(
                    f"[+] ZeroMQ Fast Steer PULL Receiver ({'zmq.green event-driven' if use_green_ev else 'noblock'}) đã lắng nghe trên {endpoint}"
                )
            except Exception as e:
                self.logger.warning(f"[!] Không thể mở cổng ZeroMQ Steer {endpoint}: {e}")
                return

            while self.ipc_running:
                batch_msgs = []
                if use_green_ev:
                    try:
                        first_m = pull_sock.recv_json()
                        if isinstance(first_m, dict):
                            batch_msgs.append(first_m)
                    except Exception:
                        continue
                while len(batch_msgs) < 64:
                    try:
                        msg = pull_sock.recv_json(flags=zmq_mod.NOBLOCK)
                        if isinstance(msg, dict):
                            batch_msgs.append(msg)
                    except Exception:
                        break

                if batch_msgs:
                    # TTS #3: Hàng đợi 2 mức ưu tiên — luôn xử lý STEER_DECISION_REP trước FLOW_CUT_THROUGH / WCMP
                    if getattr(self, "steer_priority_queue", True) and len(batch_msgs) > 1:
                        hi_msgs = [m for m in batch_msgs if m.get("msg_type") not in ("FLOW_CUT_THROUGH", "WCMP_WEIGHTS_UPDATE")]
                        lo_msgs = [m for m in batch_msgs if m.get("msg_type") in ("FLOW_CUT_THROUGH", "WCMP_WEIGHTS_UPDATE")]
                        ordered = hi_msgs + lo_msgs
                    else:
                        ordered = batch_msgs
                    for m in ordered:
                        self._dispatch_steer_ipc_msg(m)
                    hub.sleep(0)
                elif not use_green_ev:
                    hub.sleep(0.0005 if getattr(self, "event_driven_zmq_green", False) else 0.002)
            return

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((self.steer_ipc_host, self.steer_ipc_port))
            srv.listen(5)
            srv.settimeout(0.5)
            self.logger.info(
                f"[+] Fast Steer IPC Receiver đã lắng nghe trên {self.steer_ipc_host}:{self.steer_ipc_port}"
            )
        except Exception as e:
            self.logger.warning(f"[!] Không thể mở cổng Steer IPC {self.steer_ipc_port}: {e}")
            return

        clients = {}  # conn -> buffer_str
        while self.ipc_running:
            try:
                conn, _ = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.setblocking(False)
                clients[conn] = ""
            except socket.timeout:
                pass
            except Exception:
                pass

            if not clients:
                time.sleep(0.01)
                continue

            dead = []
            for conn in list(clients.keys()):
                try:
                    data = conn.recv(16384)
                    if not data:
                        dead.append(conn)
                        continue
                    clients[conn] += data.decode("utf-8", errors="ignore")
                    while "\n" in clients[conn]:
                        line, clients[conn] = clients[conn].split("\n", 1)
                        line = line.strip()
                        if line:
                            try:
                                msg = json.loads(line)
                                self._dispatch_steer_ipc_msg(msg)
                            except Exception:
                                pass
                except (BlockingIOError, socket.error):
                    continue
                except Exception:
                    dead.append(conn)

            for dc in dead:
                clients.pop(dc, None)
                try:
                    dc.close()
                except Exception:
                    pass
            time.sleep(0.002)
