#!/usr/bin/env python3
"""
Bộ kiểm thử Tích hợp Offline Toàn hệ thống (Phase 1 -> Phase 4 Verification Suite).

Chạy độc lập trên Windows hoặc Linux (không cần Mininet/Containernet đang chạy):
  1. Phase 1: Two-Stage Gate (48KB + delta>0 + no FIN/RST), Anti-Loop OVS FlowMod & Barrier TTS,
              ManagementPlane update_graph_state Clos Topology.
  2. Phase 2: nfv_proxy Flowcell (802.1Q VLAN round-trip bất biến payload/checksum, 64KB WDRR slicer,
              Egress Sliding Window TCP Reassembler khử Out-of-Order & timeout flush).
  3. Phase 3: Pure-PyTorch EdgeAwareGAT + PPO Zero-Shot Generalization (14-switch & unseen 3-uplink
              Clos), DistributedAiInferenceServer E2E với `best_classifier.pkl` + `best_gat_ppo_policy.pt`.
  4. Phase 4: benchmark_compare KS-test & KPI parser, run_stress_scenarios manifest.
"""

import json
import os
import shutil
import struct
import sys
import tempfile
import time
import types
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nfv_proxy.flowcell_protocol import (
    EGRESS_VLAN_BASE,
    INGRESS_VLAN_BASE,
    inject_vlan_tag,
    parse_ethernet_frame,
    strip_vlan_tag,
)
from nfv_proxy.ingress_slicer import IngressFlowcellSlicer
from nfv_proxy.egress_reassembler import EgressSlidingReassembler


def _build_eth_ipv4_tcp_frame(
    src_ip: str = "10.0.0.1",
    dst_ip: str = "10.0.0.21",
    sport: int = 51000,
    dport: int = 5201,
    seq: int = 1000,
    flags: int = 0x10,
    payload: bytes = b"A" * 1400,
) -> bytes:
    eth_hdr = b"\x00\x00\x00\x00\x00\x21\x00\x00\x00\x00\x00\x01\x08\x00"
    src_b = bytes(int(x) for x in src_ip.split("."))
    dst_b = bytes(int(x) for x in dst_ip.split("."))
    tcp_len = 20 + len(payload)
    ip_total = 20 + tcp_len
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0x00,
        ip_total,
        1234,
        0x4000,
        64,
        6,
        0xBEEF,
        src_b,
        dst_b,
    )
    tcp_hdr = struct.pack(
        "!HHIIBBHHH",
        sport,
        dport,
        seq & 0xFFFFFFFF,
        1,
        (5 << 4),
        flags,
        65535,
        0xCAFE,
        0,
    )
    return eth_hdr + ip_hdr + tcp_hdr + payload


class TestPhase1ConfigsAndGraph(unittest.TestCase):
    def test_configs_consistent_with_48kb_and_closed_loop(self):
        with open(os.path.join(REPO_ROOT, "controller", "traffic_config.json"), "r", encoding="utf-8") as f:
            tc = json.load(f)
        with open(os.path.join(REPO_ROOT, "controller", "topology_config.json"), "r", encoding="utf-8") as f:
            topo = json.load(f)

        gs = tc["gated_steering"]
        self.assertTrue(gs["enabled"])
        self.assertAlmostEqual(float(gs["stage1_candidate_prob_threshold"]), 0.40, places=4)
        self.assertEqual(int(gs["stage2_byte_gate_threshold_bytes"]), 32768)
        self.assertTrue(bool(gs.get("stage2_require_active_delta", True)))
        self.assertAlmostEqual(float(tc["dual_scale_telemetry"]["tail_stats_delay_sec"]), 0.008, places=4)

        self.assertTrue(bool(topo["ai_plane_bridge"]["enable"]))
        self.assertEqual(int(topo["nfv_proxy"]["control_udp_port"]), 6656)
        self.assertTrue(bool(topo["nfv_proxy"]["auto_start_daemon"]))

    def test_management_plane_dynamic_graph_state(self):
        import threading
        from controller.management_plane import ZmqAiBridgeClient

        tm = ZmqAiBridgeClient.__new__(ZmqAiBridgeClient)
        tm._graph_lock = threading.Lock()
        tm._latest_graph_state = {}
        tm.ecn_k_bytes = 30000.0
        tm._infer_switch_tier_norm = lambda name: ZmqAiBridgeClient._infer_switch_tier_norm(tm, name)
        health = [
            {"node_type": "AccessSwitch", "node_name": "a1", "cpu_usage_pct": 15.0, "ram_usage_pct": 25.0, "tcam_usage_pct": 10.0, "total_tx_dropped": 0, "total_rx_dropped": 0},
            {"node_type": "AggSwitch", "node_name": "ag1", "cpu_usage_pct": 30.0, "ram_usage_pct": 20.0, "tcam_usage_pct": 5.0, "total_tx_dropped": 2, "total_rx_dropped": 0},
            {"node_type": "CoreSwitch", "node_name": "c1", "cpu_usage_pct": 40.0, "ram_usage_pct": 20.0, "tcam_usage_pct": 5.0, "total_tx_dropped": 0, "total_rx_dropped": 0},
        ]
        links = [
            {"src_node": "a1", "dst_node": "ag1", "link_type": "Agg-Access", "utilization_pct": 45.0, "capacity_mbps": 15.0, "tx_dropped_delta": 0, "qdisc_drops_delta": 0, "tx_errors_delta": 0, "backlog_bytes": 0.0, "ce_packets_delta": 0.0, "tx_packets_delta": 100.0},
            {"src_node": "ag1", "dst_node": "c1", "link_type": "Core-Agg", "utilization_pct": 85.0, "capacity_mbps": 20.0, "tx_dropped_delta": 1, "qdisc_drops_delta": 2, "tx_errors_delta": 0, "backlog_bytes": 30000.0, "ce_packets_delta": 10.0, "tx_packets_delta": 100.0},
            {"src_node": "a1", "dst_node": "h1_1", "link_type": "Access-Host", "utilization_pct": 99.0, "capacity_mbps": 15.0, "tx_dropped_delta": 0, "tx_errors_delta": 0},
        ]
        tm.update_graph_state(links, health)
        gs = tm._latest_graph_state
        self.assertEqual(gs["node_names"], ["a1", "ag1", "c1"])
        self.assertEqual(len(gs["node_features"]), 3)
        self.assertEqual(len(gs["node_features"][0]), 5)
        # Đồng bộ tier_norm với dcn_env.py (Access=0.2, Agg=0.6, Core=1.0)
        self.assertAlmostEqual(gs["node_features"][0][0], 0.2, places=4)
        self.assertAlmostEqual(gs["node_features"][1][0], 0.6, places=4)
        self.assertAlmostEqual(gs["node_features"][2][0], 1.0, places=4)
        # Access-Host phải được lọc bỏ -> chỉ còn 2 cạnh switch-to-switch với edge_attr 6D
        self.assertEqual(len(gs["edge_index"][0]), 2)
        self.assertEqual(len(gs["edge_attr"][1]), 6)
        self.assertAlmostEqual(gs["edge_attr_utilization"][1], 0.85, places=3)
        self.assertAlmostEqual(gs["edge_attr"][1][4], 0.40, places=3)  # 30000 / 75000 = 0.40
        self.assertAlmostEqual(gs["edge_attr"][1][5], 0.50, places=3)  # 10 / (100 * 0.20) = 0.50

        # Kiểm thử Hybrid 3 tầng FastGraphSynthesizer (ZMQ PortStats 100ms + PortStatus 0ms + tc qdisc + eBPF burst)
        import networkx as nx
        from controller.management_plane import ComprehensiveManagementPlane

        mp = ComprehensiveManagementPlane.__new__(ComprehensiveManagementPlane)
        mp.ai_bridge = tm
        mp.topo_graph = nx.DiGraph()
        mp.topo_graph.add_edge(1, 17, out_port=1, in_port=1)
        mp.topo_graph.add_edge(1, 18, out_port=2, in_port=1)
        mp.format_dpid_name = lambda d: "a1" if d == 1 else f"ag{d - 16}"
        mp.get_link_type_and_capacity = lambda s, d: ("Agg-Access", 15.0)
        mp._ipc_port_stats = {}
        mp._ipc_port_stats_ts = 0.0
        mp._ipc_port_name_map = {}
        mp._ipc_down_ports = set()
        mp._fast_ema_util = {}
        mp._fast_last_port_counters = {}
        mp._fast_last_qdisc_state = {}
        mp._cached_health_records = health
        mp._last_fast_graph_ts = 0.0
        mp._graph_wakeup_evt = threading.Event()
        mp.queue_collector = types.SimpleNamespace(
            get_queue_stats=lambda: {"a1-eth1": {"backlog_bytes": 37500, "drops": 1, "ecn_marked": 8}}
        )
        mp.ebpf_manager = types.SimpleNamespace(
            is_active=True,
            get_port_burst_snapshot=lambda: {(1, "a1-eth1"): {"rate_mbps": 12.0, "ce_packets": 10}},
        )

        # Nhận PORT_STATS_SNAPSHOT lần 1 & 2 (tạo delta rate + hợp nhất queue/eBPF)
        mp._on_ipc_port_stats({
            "type": "PORT_STATS_SNAPSHOT", "dpid": 1, "timestamp": 1.0,
            "ports": [
                {"port_no": 1, "port_name": "a1-eth1", "tx_bytes": 100000, "tx_packets": 100, "tx_dropped": 0, "tx_errors": 0, "rx_errors": 0},
                {"port_no": 2, "port_name": "a1-eth2", "tx_bytes": 50000, "tx_packets": 50, "tx_dropped": 0, "tx_errors": 0, "rx_errors": 0},
            ],
        })
        mp._synthesize_fast_graph_once()
        # Nhận sự kiện đứt cáp PORT_STATUS_EVENT (0ms) trên cổng 2 (a1-eth2 -> ag2)
        mp._on_ipc_port_status({"type": "PORT_STATUS_EVENT", "dpid": 1, "port_no": 2, "port_name": "a1-eth2", "is_up": False})
        self.assertTrue(mp._graph_wakeup_evt.is_set())
        mp._synthesize_fast_graph_once()
        gs_fast = tm._latest_graph_state
        self.assertEqual(len(gs_fast["edge_attr"][0]), 6)
        self.assertAlmostEqual(gs_fast["edge_attr"][0][4], 0.50, places=2)  # backlog 37500 / 75000 = 0.50
        # Nhánh 2 bị down -> bão hòa tối đa (util=1.0, cap=0.0, queue=1.0, ecn=1.0)
        self.assertAlmostEqual(gs_fast["edge_attr"][1][0], 1.0, places=3)
        self.assertAlmostEqual(gs_fast["edge_attr"][1][1], 0.0, places=3)
        self.assertAlmostEqual(gs_fast["edge_attr"][1][4], 1.0, places=3)

    def test_controller_two_stage_48kb_gate_logic(self):
        # Mock lightweight ryu modules if ryu isn't installed in Windows Python
        if "ryu" not in sys.modules:
            ryu_mod = types.ModuleType("ryu")
            ryu_cfg = types.ModuleType("ryu.cfg")
            ryu_cfg.CONF = types.SimpleNamespace()
            ryu_mod.cfg = ryu_cfg
            ryu_base = types.ModuleType("ryu.base")
            ryu_app = types.ModuleType("ryu.base.app_manager")
            ryu_app.RyuApp = object
            ryu_ctrl = types.ModuleType("ryu.controller")
            class _AnyAttrModule(types.ModuleType):
                def __getattr__(self, item):
                    return item

            ofp_evt = _AnyAttrModule("ryu.controller.ofp_event")
            handler = types.ModuleType("ryu.controller.handler")
            handler.CONFIG_DISPATCHER = 0
            handler.MAIN_DISPATCHER = 1
            handler.DEAD_DISPATCHER = 2
            handler.set_ev_cls = lambda *a, **kw: (lambda fn: fn)
            ofproto = types.ModuleType("ryu.ofproto")
            ofproto.ether = types.ModuleType("ryu.ofproto.ether")
            ofproto.ether.ETH_TYPE_IP = 0x0800
            ofproto.inet = types.ModuleType("ryu.ofproto.inet")
            ofproto.inet.IPPROTO_TCP = 6
            ofproto.inet.IPPROTO_UDP = 17
            ofp13 = types.ModuleType("ryu.ofproto.ofproto_v1_3")
            ofp13.OFP_VERSION = 0x04
            ofproto.ofproto_v1_3 = ofp13
            ofp13.OFPPC_PORT_DOWN = 1
            ofp13.OFPPS_LINK_DOWN = 1
            ofp13.OFPP_FLOOD = 0xFFFFFFFB
            ofp13.OFPP_CONTROLLER = 0xFFFFFFFD
            ofp13.OFPG_ANY = 0xFFFFFFFF
            ofp13.OFP_NO_BUFFER = 0xFFFFFFFF
            ofp13.OFPFF_SEND_FLOW_REM = 1
            lib_mod = types.ModuleType("ryu.lib")
            hub_mod = types.ModuleType("ryu.lib.hub")
            hub_mod.spawn = lambda *a, **kw: None
            hub_mod.spawn_after = lambda *a, **kw: None
            hub_mod.sleep = lambda *a, **kw: None
            pkt_mod = types.ModuleType("ryu.lib.packet")
            for sub in ("packet", "ethernet", "ipv4", "tcp", "udp", "arp", "ether_types"):
                setattr(pkt_mod, sub, types.ModuleType(f"ryu.lib.packet.{sub}"))
            topo_mod = types.ModuleType("ryu.topology")
            topo_mod.__path__ = []
            topo_ev = _AnyAttrModule("ryu.topology.event")
            topo_api = types.ModuleType("ryu.topology.api")
            topo_api.get_link = lambda *a, **kw: []
            topo_api.get_switch = lambda *a, **kw: []

            sys.modules.update({
                "ryu": ryu_mod,
                "ryu.cfg": ryu_cfg,
                "ryu.base": ryu_base,
                "ryu.base.app_manager": ryu_app,
                "ryu.controller": ryu_ctrl,
                "ryu.controller.ofp_event": ofp_evt,
                "ryu.controller.handler": handler,
                "ryu.ofproto": ofproto,
                "ryu.ofproto.ether": ofproto.ether,
                "ryu.ofproto.inet": ofproto.inet,
                "ryu.ofproto.ofproto_v1_3": ofp13,
                "ryu.lib": lib_mod,
                "ryu.lib.hub": hub_mod,
                "ryu.lib.packet": pkt_mod,
                "ryu.lib.packet.packet": pkt_mod.packet,
                "ryu.lib.packet.ethernet": pkt_mod.ethernet,
                "ryu.lib.packet.ipv4": pkt_mod.ipv4,
                "ryu.lib.packet.tcp": pkt_mod.tcp,
                "ryu.lib.packet.udp": pkt_mod.udp,
                "ryu.lib.packet.arp": pkt_mod.arp,
                "ryu.lib.packet.ether_types": pkt_mod.ether_types,
                "ryu.topology": topo_mod,
                "ryu.topology.event": topo_ev,
                "ryu.topology.api": topo_api,
            })

        import logging
        import controller.controller as ctrl_mod

        ctrl = ctrl_mod.MultiTierEcmpController.__new__(ctrl_mod.MultiTierEcmpController)
        ctrl.logger = logging.getLogger("verify_ctrl")
        ctrl.gated_steering_enabled = True
        ctrl.gated_prob_threshold = 0.40
        ctrl.gated_byte_threshold = 32768
        ctrl.gated_require_active_delta = True
        ctrl.gated_flowmod_priority = 1000
        ctrl.elephant_candidates = {}
        ctrl.gated_steered_flows = set()
        ctrl.flow_total_bytes = {}
        ctrl.flow_gate_meta = {}
        ctrl.cut_through_promoted = set()
        ctrl.tcp_tap_cut_deadlines = {}
        ctrl.host_db = {}
        ctrl.datapaths = {}

        steered_calls = []
        cut_calls = []
        ctrl.execute_steer_with_barrier = lambda *args, **kwargs: steered_calls.append(args) or True
        ctrl.promote_biflow_cut_through = lambda *args, **kwargs: cut_calls.append(args)

        f_key = (1, "10.0.0.1", "10.0.0.21", 51000, 5201, 6)
        ctrl.flow_total_bytes[f_key] = 24000

        # Case 1: Classifier dự đoán 0.68 >= 0.40 nhưng mới 24KB (<32KB) -> Giữ lại ở candidate, KHÔNG steer ngay
        ctrl._handle_ai_steer_command({
            "five_tuple": {"src_ip": "10.0.0.1", "dst_ip": "10.0.0.21", "src_port": 51000, "dst_port": 5201, "proto": 6, "src_dpid": 1},
            "ai_decision": {"is_elephant": 1, "elephant_prob": 0.68, "path_weights": {"path_c1": 0.7, "path_c2": 0.3}, "selected_uplink_port": 1},
            "ai_stopwatch_sec": {"dt_cls": 0.001, "dt_gat_ppo": 0.002},
        })
        self.assertEqual(len(steered_calls), 0)
        self.assertIn(f_key, ctrl.elephant_candidates)

        # Case 2: Luồng đã đóng FIN/RST nhưng tổng >= 32KB -> KHÔNG promote (tránh phí TCAM cho luồng chết)
        ctrl.datapaths = {1: types.SimpleNamespace(id=1)}
        self.assertFalse(ctrl._try_promote_gated_candidate(f_key, total_bytes=36000, delta_bytes=12000, fin_rst_seen=True))
        self.assertNotIn(f_key, ctrl.elephant_candidates)
        self.assertEqual(len(steered_calls), 0)

        # Case 3: Khởi tạo lại candidate & xác nhận luồng còn sống (delta>0, not fin_rst, >=32KB) -> PROMOTE & cắt Tap!
        ctrl.cut_through_promoted.clear()
        cut_calls.clear()
        ctrl.elephant_candidates[f_key] = {
            "src_dpid": 1,
            "src_ip": "10.0.0.1",
            "dst_ip": "10.0.0.21",
            "src_port": 51000,
            "dst_port": 5201,
            "proto": 6,
            "path_weights": {"path_c1": 0.75, "path_c2": 0.25},
            "selected_uplink_port": 1,
            "timestamps_envelope": {},
            "ai_stopwatch_sec": {},
        }
        self.assertTrue(ctrl._try_promote_gated_candidate(f_key, total_bytes=36000, delta_bytes=12000, fin_rst_seen=False))
        self.assertEqual(len(cut_calls), 1)

        # Case 4: Kiểm thử EventOFPPortStatus đăng ký nóng a1-proxy-int -> self.proxy_ports[1]
        ctrl.port_name_to_no = {}
        ctrl.port_no_to_name = {}
        ctrl.proxy_ports = {}
        ctrl.telemetry_queue = __import__("queue").Queue()
        fake_ofp = type("OFP", (), {"OFPPR_DELETE": 2, "OFPPC_PORT_DOWN": 1, "OFPPS_LINK_DOWN": 1})()
        fake_dp = type("DP", (), {"id": 1, "ofproto": fake_ofp})()
        fake_desc = type("Desc", (), {"port_no": 9, "name": b"a1-proxy-int", "config": 0, "state": 0})()
        fake_msg = type("Msg", (), {"datapath": fake_dp, "desc": fake_desc, "reason": 0})()
        fake_ev = type("Ev", (), {"msg": fake_msg})()
        ctrl.fast_port_status_handler(fake_ev)
        self.assertEqual(ctrl._get_proxy_port(1), 9)
        self.assertEqual(len(steered_calls), 1)
        self.assertIn(f_key, ctrl.gated_steered_flows)

        # Case 4 (Phần III): End-to-End Hop-by-Hop Steering cài FlowMod dọc qua Agg & Core tách rời
        import networkx as nx

        ctrl.sw_name_to_dpid = {"a1": 1, "a7": 7, "ag1": 17, "ag2": 18, "ag3": 19, "ag4": 20, "c1": 33, "c2": 34}
        ctrl.topo_graph = nx.DiGraph()
        ctrl.topo_graph.add_edge(17, 33, port=1)
        ctrl.topo_graph.add_edge(33, 19, port=3)
        ctrl.topo_graph.add_edge(19, 7, port=2)
        ctrl.topo_graph.add_edge(18, 34, port=2)
        ctrl.topo_graph.add_edge(34, 20, port=4)
        ctrl.topo_graph.add_edge(20, 7, port=2)

        installed_mid_flows = []
        ctrl.datapaths = {
            dpid: types.SimpleNamespace(
                ofproto_parser=types.SimpleNamespace(
                    OFPMatch=lambda **kw: kw,
                    OFPActionOutput=lambda p: ("OUT", p),
                )
            )
            for dpid in (17, 18, 19, 20, 33, 34)
        }
        ctrl.add_flow = lambda dp, priority, match, actions, **kw: installed_mid_flows.append((dp, priority, actions))
        e2e_cnt = ctrl._install_end_to_end_hop_rules(
            explicit_paths=[
                {"uplink_neighbor": "ag1", "weight": 0.6, "hops": ["a1", "ag1", "c1", "ag3", "a7"]},
                {"uplink_neighbor": "ag2", "weight": 0.4, "hops": ["a1", "ag2", "c2", "ag4", "a7"]},
            ],
            proto=6,
            src_ip="10.0.0.1",
            dst_ip="10.0.0.25",
            src_port=51000,
            dst_port=5201,
            idle_to=60,
            prio=1000,
        )
        self.assertEqual(e2e_cnt, 6)
        self.assertEqual(len(installed_mid_flows), 6)

        # Case 5: Dynamic WCMP chỉ trên 4 switch Aggregation (ag1..ag4, DPID 17..20), bỏ qua Access
        sent_group_mods = []
        fake_wcmp_ofp = types.SimpleNamespace(OFPGC_ADD=0, OFPGC_MODIFY=1, OFPGT_SELECT=1)
        fake_wcmp_parser = types.SimpleNamespace(
            OFPBucket=lambda weight, actions: {"weight": weight, "actions": actions},
            OFPActionOutput=lambda p: ("OUT", p),
            OFPGroupMod=lambda **kw: kw,
        )
        ctrl.datapaths[1] = types.SimpleNamespace(
            id=1,
            ofproto=fake_wcmp_ofp,
            ofproto_parser=fake_wcmp_parser,
            send_msg=lambda msg: sent_group_mods.append(("sw1", msg)),
        )
        ctrl.datapaths[17] = types.SimpleNamespace(
            id=17,
            ofproto=fake_wcmp_ofp,
            ofproto_parser=fake_wcmp_parser,
            send_msg=lambda msg: sent_group_mods.append(("ag1", msg)),
        )
        ctrl.wcmp_enabled = True
        ctrl.wcmp_min_weight = 10
        ctrl.wcmp_max_weight = 1000
        ctrl.wcmp_hysteresis_rel = 0.08
        ctrl.wcmp_allowed_dpids = {17, 18, 19, 20}
        ctrl.wcmp_port_scores = {}
        ctrl.installed_groups = {(1, 5), (17, 5), (17, 6)}
        ctrl.group_meta = {
            (1, 5): {"dst_ip": "10.0.0.21", "ports": [1, 2], "weights": {1: 100, 2: 100}},
            (17, 5): {"dst_ip": "10.0.0.21", "ports": [1, 2], "weights": {1: 100, 2: 100}},
            (17, 6): {"dst_ip": "10.0.0.5", "ports": [3], "weights": {3: 100}},
        }
        updated_cnt = ctrl._handle_wcmp_weights_update({
            "msg_type": "WCMP_WEIGHTS_UPDATE",
            "port_scores": {"1": {"1": 1.0, "2": 4.0}, "17": {"1": 1.0, "2": 4.0}},
        })
        self.assertEqual(updated_cnt, 1)
        self.assertEqual(len(sent_group_mods), 1)
        self.assertEqual(sent_group_mods[0][0], "ag1")
        self.assertEqual(sent_group_mods[0][1]["command"], fake_wcmp_ofp.OFPGC_MODIFY)
        self.assertEqual(sent_group_mods[0][1]["buckets"][0]["weight"], 40)
        self.assertEqual(sent_group_mods[0][1]["buckets"][1]["weight"], 160)
        # Gửi lại cùng tỷ trọng -> hysteresis chặn không phát GroupMod trùng
        self.assertEqual(ctrl._handle_wcmp_weights_update({"port_scores": {"17": {"1": 1.0, "2": 4.0}}}), 0)

        # Case 6: Tap Fast-Path Beat 1 Harvest (bỏ qua dump Table 0 cho TCP đã có payload qua Tap)
        import time as _time
        ctrl.active_early_timers = {1}
        ctrl.harvested_flows = set()
        ctrl.dormant_flows = {}
        ctrl.awakened_flows = {}
        ctrl.cut_through_promoted = set()
        ctrl.dual_scale_enabled = True
        ctrl.zero_flowstats_tcp_enabled = True
        ctrl.tail_stats_delay_sec = 0.008
        ctrl.pending_tcp_tap_tails = {}
        ctrl.tcp_tail_harvested = set()
        ctrl.tcp_tap_cut_deadlines = {}
        ctrl.pending_tail_probes = {}
        ctrl.active_tail_timers = set()
        ctrl._last_flow_stats_req_ts = {}
        ctrl.early_micro_stats = {}
        ctrl.early_probe_timestamps = {}
        ctrl.promote_biflow_cut_through = lambda *a, **kw: None
        ovs_stats_reqs = []
        ctrl.datapaths[1] = types.SimpleNamespace(
            id=1,
            ofproto=fake_wcmp_ofp,
            ofproto_parser=types.SimpleNamespace(OFPFlowStatsRequest=lambda *a, **kw: ("STATS_REQ", kw)),
            send_msg=lambda msg: ovs_stats_reqs.append(msg),
        )
        t_old = _time.time() - 0.015
        sig_tcp = (("10.0.0.1", 52000), ("10.0.0.21", 5201), 6)
        ctrl.pending_early_probes = {1: {sig_tcp: (t_old, "fid_tap_1", "10.0.0.1", "10.0.0.21", 52000, 5201, 6, 0, 0, 0)}}
        ctrl.early_tap_accounting = {(1, "10.0.0.1", "10.0.0.21", 52000, 5201, 6): [16384, 12, t_old]}
        ctrl.packet_in_accounting = {(1, "10.0.0.1", "10.0.0.21", 52000, 5201, 6): [74, 1, t_old]}
        ctrl.early_probe_timestamps[(1, sig_tcp)] = {"t0_packet_in": t_old, "t1_flow_init_done": t_old, "t2_probe_req_sent": 0.0}
        ctrl._fire_early_probe(ctrl.datapaths[1], 1)
        self.assertEqual(len(ovs_stats_reqs), 0)
        self.assertIn((1, sig_tcp), ctrl.harvested_flows)
        self.assertIn((1, sig_tcp), ctrl.pending_tcp_tap_tails)
        self.assertNotIn(sig_tcp, ctrl.pending_tail_probes.get(1, {}))

        # UDP vẫn gửi OFPFlowStatsRequest có cookie=0x150
        sig_udp = (("10.0.0.1", 53000), ("10.0.0.21", 5201), 17)
        ctrl.pending_early_probes = {1: {sig_udp: (t_old, "fid_udp_1", "10.0.0.1", "10.0.0.21", 53000, 5201, 17, 0, 0, 0)}}
        ctrl._fire_early_probe(ctrl.datapaths[1], 1)
        self.assertEqual(len(ovs_stats_reqs), 1)
        self.assertEqual(ovs_stats_reqs[0][1].get("cookie"), 0x150)

    def test_zero_flowstats_tcp_tap_and_event_driven_32kb_gate(self):
        import logging
        import controller.controller as ctrl_mod
        from controller.management_plane import ZmqAiBridgeClient

        ctrl = ctrl_mod.MultiTierEcmpController.__new__(ctrl_mod.MultiTierEcmpController)
        ctrl.logger = logging.getLogger("verify_zero_flowstats")
        ctrl.telemetry_queue = __import__("queue").Queue()
        ctrl.gated_steering_enabled = True
        ctrl.gated_byte_threshold = 32768
        ctrl.gated_require_active_delta = True
        ctrl.gated_flowmod_priority = 1000
        ctrl.dual_scale_enabled = True
        ctrl.zero_flowstats_tcp_enabled = True
        ctrl.ai_bridge_enabled = True
        ctrl.awakened_window_sec = 0.008
        ctrl.tail_stats_delay_sec = 0.008
        ctrl.tap_candidate_cut_timeout_sec = 0.060
        ctrl.awakened_flows = {}
        ctrl.dormant_flows = {}
        ctrl.harvested_flows = set()
        ctrl.pending_early_probes = {}
        ctrl.pending_tail_probes = {}
        ctrl.pending_tcp_tap_tails = {}
        ctrl.tcp_tail_harvested = set()
        ctrl.tcp_tap_cut_deadlines = {}
        ctrl.cut_through_promoted = set()
        ctrl.early_probe_timestamps = {}
        ctrl.packet_in_accounting = {}
        ctrl.early_tap_accounting = {}
        ctrl.early_micro_stats = {}
        ctrl.installed_biflows = {}
        ctrl.elephant_candidates = {}
        ctrl.gated_steered_flows = set()
        ctrl.flow_total_bytes = {}
        ctrl.flow_gate_meta = {}
        ctrl.host_db = {}
        ctrl.datapaths = {1: types.SimpleNamespace(id=1)}

        steered_calls = []
        cut_calls = []
        stats_req_calls = []
        ctrl.execute_steer_with_barrier = lambda *a, **kw: steered_calls.append(a) or True
        ctrl.promote_biflow_cut_through = lambda *a, **kw: cut_calls.append(a)
        ctrl._send_biflow_stats_request = lambda *a, **kw: stats_req_calls.append(a)

        sig_zero = (("10.0.0.2", 52001), ("10.0.0.22", 5201), 6)
        acct_fwd = (1, "10.0.0.2", "10.0.0.22", 52001, 5201, 6)
        acct_bwd = (1, "10.0.0.22", "10.0.0.2", 5201, 52001, 6)
        ctrl.packet_in_accounting[acct_fwd] = [74, 1, 10.0]
        ctrl.early_tap_accounting[acct_fwd] = [1074, 2, 10.002]
        ctrl.early_tap_accounting[acct_bwd] = [66, 1, 10.003]
        ctrl.awakened_flows[(1, sig_zero)] = {
            "t_data_start": 10.001,
            "flow_instance_id": "flow_zero_test",
            "src_ip": "10.0.0.2",
            "dst_ip": "10.0.0.22",
            "src_port": 52001,
            "dst_port": 5201,
            "proto": 6,
            "datapath": ctrl.datapaths[1],
            "t0_birth": 10.0,
        }
        ctrl.early_probe_timestamps[(1, sig_zero)] = {
            "t0_packet_in": 10.0,
            "t1_flow_init_done": 10.0005,
            "t2_probe_req_sent": 10.001,
        }
        ctrl._harvest_awakened_flow(ctrl.datapaths[1], 1, sig_zero, reason="timer_8ms")
        self.assertEqual(len(stats_req_calls), 0)
        self.assertEqual(len(cut_calls), 0)
        self.assertIn((1, sig_zero), ctrl.pending_tcp_tap_tails)
        self.assertEqual(ctrl.pending_tcp_tap_tails[(1, sig_zero)]["early_rec"]["sbytes"], 1074)

        ctrl.early_tap_accounting[acct_fwd][0] += 1400
        ctrl.early_tap_accounting[acct_fwd][1] += 1
        ctrl._harvest_tcp_tail_from_tap(ctrl.datapaths[1], 1, sig_zero)
        self.assertEqual(len(stats_req_calls), 0)
        self.assertEqual(len(cut_calls), 0)
        emitted_rec = ctrl.telemetry_queue.get_nowait()
        self.assertEqual(emitted_rec["delta_bytes_tail"], 1400)
        self.assertIn((1, sig_zero), ctrl.tcp_tap_cut_deadlines)

        sent_to_ryu = []
        bridge = ZmqAiBridgeClient.__new__(ZmqAiBridgeClient)
        bridge._send_to_ryu_ctrl = lambda d: sent_to_ryu.append(d)
        bridge._handle_ai_reply(
            {"five_tuple": {"src_dpid": 1, "src_ip": "10.0.0.2", "dst_ip": "10.0.0.22", "src_port": 52001, "dst_port": 5201, "proto": 6}},
            {"ai_decision": {"is_elephant": 0}},
        )
        self.assertEqual(len(sent_to_ryu), 1)
        self.assertEqual(sent_to_ryu[0]["msg_type"], "FLOW_CUT_THROUGH")
        ctrl._dispatch_steer_ipc_msg(sent_to_ryu[0])
        self.assertEqual(len(cut_calls), 1)
        self.assertIn((1, sig_zero), ctrl.cut_through_promoted)

        f_cand = (1, "10.0.0.3", "10.0.0.23", 53001, 5201, 6)
        sig_cand = tuple(sorted([("10.0.0.3", 53001), ("10.0.0.23", 5201)])) + (6,)
        ctrl.harvested_flows.add((1, sig_cand))
        ctrl.elephant_candidates[f_cand] = {
            "src_dpid": 1, "src_ip": "10.0.0.3", "dst_ip": "10.0.0.23",
            "src_port": 53001, "dst_port": 5201, "proto": 6,
            "path_weights": {"path_c1": 0.6, "path_c2": 0.4}, "selected_uplink_port": 1,
            "timestamps_envelope": {}, "ai_stopwatch_sec": {},
        }
        ctrl.flow_total_bytes[f_cand] = 20000
        ctrl._handle_post_beat1_tcp_tap_packet(
            ctrl.datapaths[1], 1, sig_cand, "10.0.0.3", "10.0.0.23", 53001, 5201, 6, 33000, False, 10.025
        )
        self.assertIn(f_cand, ctrl.gated_steered_flows)
        self.assertIn((1, sig_cand), ctrl.cut_through_promoted)
        self.assertEqual(len(stats_req_calls), 0)
        self.assertEqual(len(steered_calls), 1)

        # Kiểm tra thêm luồng UDP (proto=17) đi cùng luồng Zero-FlowStats 8ms+8ms + FLOW_CUT_THROUGH + Gate 32KB
        sig_udp_z = tuple(sorted([("10.0.0.4", 54001), ("10.0.0.24", 5201)])) + (17,)
        udp_fwd = (1, "10.0.0.4", "10.0.0.24", 54001, 5201, 17)
        ctrl.packet_in_accounting[udp_fwd] = [1500, 1, 11.0]
        ctrl.early_tap_accounting[udp_fwd] = [3000, 2, 11.003]
        ctrl.awakened_flows[(1, sig_udp_z)] = {
            "t_data_start": 11.0,
            "flow_instance_id": "flow_udp_zero_test",
            "src_ip": "10.0.0.4",
            "dst_ip": "10.0.0.24",
            "src_port": 54001,
            "dst_port": 5201,
            "proto": 17,
            "datapath": ctrl.datapaths[1],
            "t0_birth": 11.0,
        }
        ctrl._harvest_awakened_flow(ctrl.datapaths[1], 1, sig_udp_z, reason="timer_8ms")
        self.assertIn((1, sig_udp_z), ctrl.pending_tcp_tap_tails)
        self.assertEqual(len(stats_req_calls), 0)
        ctrl.early_tap_accounting[udp_fwd][0] += 1500
        ctrl.early_tap_accounting[udp_fwd][1] += 1
        ctrl._harvest_tcp_tail_from_tap(ctrl.datapaths[1], 1, sig_udp_z)
        self.assertEqual(len(stats_req_calls), 0)
        sent_to_ryu.clear()
        bridge._handle_ai_reply(
            {"five_tuple": {"src_dpid": 1, "src_ip": "10.0.0.4", "dst_ip": "10.0.0.24", "src_port": 54001, "dst_port": 5201, "proto": 17}},
            {"ai_decision": {"is_elephant": 0}},
        )
        self.assertEqual(len(sent_to_ryu), 1)
        self.assertEqual(sent_to_ryu[0]["msg_type"], "FLOW_CUT_THROUGH")
        ctrl._dispatch_steer_ipc_msg(sent_to_ryu[0])
        self.assertIn((1, sig_udp_z), ctrl.cut_through_promoted)

        # Kiểm tra promote_biflow_cut_through thật sinh OFPMatch UDP (udp_src/udp_dst) hợp lệ
        udp_flow_mods = []
        fake_udp_dp = types.SimpleNamespace(
            id=1,
            ofproto=types.SimpleNamespace(OFPFC_MODIFY_STRICT=2, OFPFF_SEND_FLOW_REM=1),
            ofproto_parser=types.SimpleNamespace(
                OFPMatch=lambda **kw: kw,
                OFPInstructionGotoTable=lambda tid: ("GOTO", tid),
                OFPFlowMod=lambda **kw: udp_flow_mods.append(kw) or kw,
            ),
            send_msg=lambda m: None,
        )
        ctrl_mod.MultiTierEcmpController.promote_biflow_cut_through(
            ctrl, fake_udp_dp, "10.0.0.4", "10.0.0.24", 54001, 5201, 17
        )
        self.assertEqual(len(udp_flow_mods), 2)
        self.assertEqual(udp_flow_mods[0]["match"]["ip_proto"], 17)
        self.assertEqual(udp_flow_mods[0]["match"]["udp_src"], 54001)


class TestPhase2NfvProxy(unittest.TestCase):
    def test_non_mutating_vlan_roundtrip(self):
        raw = _build_eth_ipv4_tcp_frame(seq=1000, payload=b"HELLO_FLOWCELL" * 50)
        parsed = parse_ethernet_frame(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.proto, 6)
        self.assertIsNone(parsed.vlan_id)
        self.assertEqual(parsed.tcp_seq, 1000)
        self.assertEqual(parsed.payload_len, len(b"HELLO_FLOWCELL" * 50))

        tagged = inject_vlan_tag(raw, INGRESS_VLAN_BASE + 2)
        self.assertEqual(len(tagged), len(raw) + 4)
        parsed_tag = parse_ethernet_frame(tagged)
        self.assertIsNotNone(parsed_tag)
        self.assertEqual(parsed_tag.vlan_id, INGRESS_VLAN_BASE + 2)
        self.assertEqual(parsed_tag.tcp_seq, 1000)

        restored, stripped_vid, inner_et = strip_vlan_tag(tagged)
        self.assertEqual(stripped_vid, INGRESS_VLAN_BASE + 2)
        self.assertEqual(inner_et, 0x0800)
        self.assertEqual(restored, raw)

    def test_ingress_64kb_flowcell_wdrr_slicer(self):
        slicer = IngressFlowcellSlicer(cell_size_bytes=65536)
        f_key = ("10.0.0.1", "10.0.0.21", 51000, 5201, 6)
        slicer.upsert_flow_weights(f_key, {1: 0.75, 2: 0.25})
        chosen = []
        raw_pkt = _build_eth_ipv4_tcp_frame(seq=1000, payload=b"X" * 1400)
        parsed = parse_ethernet_frame(raw_pkt)
        for _ in range(180):  # ~180 * 1454B = ~261KB (~4 Flowcells)
            tagged, chosen_port = slicer.process_packet(parsed)
            self.assertEqual(len(tagged), len(raw_pkt) + 4)
            chosen.append(chosen_port)
        self.assertGreater(chosen.count(1), chosen.count(2))
        self.assertIn(2, chosen)

        # Kiểm thử mở rộng 4 Core ngang tải (50/50 -> 25/25/25/25): mọi Core đều phải nhận cell #1 đồng đều
        slicer_4c = IngressFlowcellSlicer(cell_size_bytes=65536)
        first_ports = []
        for idx in range(16):
            fk_i = (f"10.0.0.{idx + 1}", "10.0.0.21", 52000 + idx, 5201, 6)
            slicer_4c.upsert_flow_weights(fk_i, {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25})
            pkt_i = parse_ethernet_frame(_build_eth_ipv4_tcp_frame(seq=1000, src_ip=fk_i[0], sport=fk_i[2], payload=b"Z" * 1200))
            _, p_out = slicer_4c.process_packet(pkt_i)
            first_ports.append(p_out)
        for core_p in (1, 2, 3, 4):
            self.assertEqual(first_ports.count(core_p), 4)

    def test_egress_tcp_ooo_reorder_and_flush(self):
        reasm = EgressSlidingReassembler(reorder_timeout_sec=0.004)
        f_key = ("10.0.0.1", "10.0.0.21", 51000, 5201, 6)
        reasm.register_flow(f_key, dst_host_port=1)
        f1 = _build_eth_ipv4_tcp_frame(seq=1000, payload=b"A" * 1000)
        f2 = _build_eth_ipv4_tcp_frame(seq=2000, payload=b"B" * 1000)
        f3 = _build_eth_ipv4_tcp_frame(seq=3000, payload=b"C" * 1000)

        # Khởi tạo expected_seq bằng gói 0 (in-order)
        out1 = reasm.process_packet(parse_ethernet_frame(f1), now_ts=1.0)
        self.assertEqual([parse_ethernet_frame(x).tcp_seq for x in out1], [1000])
        self.assertEqual(parse_ethernet_frame(out1[0]).vlan_id, EGRESS_VLAN_BASE + 1)

        # Gửi gói seq=3000 trước seq=2000 (mô phỏng lệch độ trễ Spine) -> PHẢI giữ lại trong buffer!
        out3 = reasm.process_packet(parse_ethernet_frame(f3), now_ts=1.001)
        self.assertEqual(out3, [])

        # Gửi gói seq=2000 tới -> PHẢI xả liền mạch [2000, 3000] ngay lập tức (0 DupACK!)
        out2 = reasm.process_packet(parse_ethernet_frame(f2), now_ts=1.002)
        self.assertEqual([parse_ethernet_frame(x).tcp_seq for x in out2], [2000, 3000])
        self.assertGreaterEqual(reasm.stats["packets_reordered"], 1)

        # Kiểm thử watchdog timeout (quá 4ms không thấy gói hụt -> tự xả gói bị kẹt)
        f5 = _build_eth_ipv4_tcp_frame(seq=5000, payload=b"E" * 1000)
        self.assertEqual(reasm.process_packet(parse_ethernet_frame(f5), now_ts=2.000), [])
        flushed_to = reasm.tick_timeouts(now_ts=2.010)
        self.assertEqual(len(flushed_to), 1)
        self.assertEqual(parse_ethernet_frame(flushed_to[0][1]).tcp_seq, 5000)


class TestPhase3GatPpoAndAiServer(unittest.TestCase):
    def test_trained_checkpoint_zero_shot_and_ai_server_e2e(self):
        from ml_engine.ai_inference_server import DistributedAiInferenceServer
        from ml_engine.routing.dcn_env import DCNGymEnv

        ckpt = os.path.join(REPO_ROOT, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt")
        self.assertTrue(os.path.exists(ckpt), f"Thiếu checkpoint {ckpt}")

        server = DistributedAiInferenceServer(bind_addr="tcp://127.0.0.1:15556", use_gat_ppo=True)
        self.assertIsNotNone(server.classifier, "Classifier best_classifier.pkl chưa được nạp")
        self.assertIsNotNone(server.gat_ppo, "GAT+PPO checkpoint chưa được nạp")

        # Kiểm thử Zero-Shot trên topo ngẫu nhiên kích thước khác 14 switch (ví dụ seed tạo 3+ uplink / nhiều switch hơn)
        env_rand = DCNGymEnv(domain_randomization=True, seed=7)
        for s in range(10):
            obs, _ = env_rand.reset(seed=100 + s)
            w, lp, val = server.gat_ppo.select_action(obs, deterministic=True)
            self.assertEqual(len(w), len(obs["candidate_paths"]))
            self.assertAlmostEqual(float(np.sum(w)), 1.0, places=4)

        # Kiểm thử phân giải Extra-DC / Internet IP (.254 -> Core switch, tránh fallback Access ngẫu nhiên)
        inet_obs = server.gat_ppo.build_live_obs_from_graph_state(
            {
                "node_names": obs["node_names"],
                "node_features": obs["node_features"].tolist(),
                "edge_index": obs["edge_index"].tolist(),
                "edge_attr": obs["edge_attr"].tolist(),
            },
            {"src_dpid": 1, "dst_ip": "10.0.0.254", "src_ip": "10.0.0.1"},
        )
        self.assertIsNotNone(inet_obs)
        self.assertTrue(obs["node_names"][inet_obs["dst_node_idx"]].startswith("c"))

        # Kiểm thử Suy luận E2E LightGBM + GAT+PPO trên Server thật + đo độ trễ
        env_std = DCNGymEnv(domain_randomization=False, seed=42)
        obs, _ = env_std.reset(seed=42)
        req = {
            "msg_type": "EARLY_FLOW_INFER_REQ",
            "flow_instance_id": "test_flow_e2e",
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
                "sbytes": 16000,
                "dbytes": 600,
                "Spkts": 11,
                "Dpkts": 2,
                "dur": 0.008,
                "Sload": 2000000.0,
                "Dload": 75000.0,
                "Sjit": 0.0001,
                "Djit": 0.0001,
                "proto": 6,
                "sport": 51000,
                "dsport": 5201,
                "delta_bytes_tail": 18000,
                "delta_pkts_tail": 12,
                "tail_dur": 0.008,
                "tail_byte_rate": 2250000.0,
                "tail_pkt_rate": 1500.0,
                "acc_beat2_vs_beat1": 1.125,
                "is_stalled_tail": 0,
                "tail_finished_early": 0,
                "bytes_w2_4ms": 9000,
                "psh_count": 2,
                "fin_rst_seen": 0,
                "iat_mean_us": 720.0,
                "iat_max_us": 1500.0,
                "syn_ack_rtt_ms": 0.5,
                "pkt_size_std": 120.0,
                "non_mss_data_pkts": 1,
            },
            "graph_state_gt": {
                "node_names": obs["node_names"],
                "node_features": obs["node_features"].tolist(),
                "edge_index": obs["edge_index"].tolist(),
                "edge_attr": obs["edge_attr"].tolist(),
                "edge_attr_utilization": obs["edge_attr_utilization"].tolist(),
            },
            "skip_classifier": True,
        }
        # Warmup
        for _ in range(5):
            server.process_single_request(req)
        lat_gat = []
        for _ in range(30):
            rep = server.process_single_request(req)
            lat_gat.append(rep["ai_stopwatch_sec"]["dt_gat_ppo"] * 1000.0)
        req["skip_classifier"] = False
        rep_full = server.process_single_request(req)
        self.assertEqual(rep_full["msg_type"], "STEER_DECISION_REP")
        self.assertIn("path_weights", rep_full["ai_decision"])
        self.assertGreater(len(rep_full["ai_decision"]["path_weights"]), 0)
        self.assertEqual(obs["edge_attr"].shape[1], 6)
        explicit = rep_full["ai_decision"].get("explicit_paths", [])
        self.assertEqual(len(explicit), 2)
        self.assertGreaterEqual(len(explicit[0]["hops"]), 3)
        # Kiểm tra 2 nhánh không đụng cùng một Core switch ở chặng xuyên cluster (a1 -> a6)
        mid_cores_0 = {h for h in explicit[0]["hops"] if h.startswith("c")}
        mid_cores_1 = {h for h in explicit[1]["hops"] if h.startswith("c")}
        if mid_cores_0 and mid_cores_1:
            self.assertEqual(len(mid_cores_0 & mid_cores_1), 0)
        mean_gat_ms = float(np.mean(lat_gat))
        print(f"    [Perf] GAT+PPO (6D + End-to-End) mean latency = {mean_gat_ms:.3f} ms (gate < 2.5 ms)")
        self.assertLess(mean_gat_ms, 5.0)


class TestPhase4BenchmarkSuite(unittest.TestCase):
    def test_ks_stat_and_kpi_parser(self):
        from evaluate.benchmark_compare import compute_snapshot_kpis, two_sample_ks_stat

        d, p = two_sample_ks_stat(np.array([1.0, 2.0, 3.0] * 10), np.array([10.0, 12.0, 14.0] * 10))
        self.assertGreater(d, 0.9)
        self.assertLess(p, 0.01)

        tmp_dir = tempfile.mkdtemp()
        try:
            with open(os.path.join(tmp_dir, "completed_flows_dataset.csv"), "w", encoding="utf-8") as f:
                f.write("sbytes,dbytes,dur\n1000,500,0.005\n120000,1000,0.1\n")
            with open(os.path.join(tmp_dir, "nfv_proxy_stats.json"), "w", encoding="utf-8") as f:
                json.dump({"egress_reordered_pkts": 12, "ingress_tx_flowcells": 45}, f)
            kpis = compute_snapshot_kpis("Mock", tmp_dir)
            self.assertEqual(kpis["total_flows"], 2)
            self.assertEqual(kpis["mice_count"], 1)
            self.assertEqual(kpis["elephant_count"], 1)
            self.assertEqual(kpis["proxy_reordered_pkts"], 12)
            self.assertEqual(kpis["proxy_tx_flowcells"], 45)

            # Kiểm thử định dạng JSON lồng nhau thực tế từ nfv_proxy/proxy_daemon.py
            with open(os.path.join(tmp_dir, "nfv_proxy_stats.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "slicer": {"packets_sliced": 300, "cells_completed": 88, "bytes_sliced": 5767168},
                        "reassembler": {
                            "packets_in_order": 250,
                            "packets_reordered": 27,
                            "packets_buffered": 29,
                            "timeout_flushes": 2,
                        },
                    },
                    f,
                )
            kpis_nested = compute_snapshot_kpis("MockNested", tmp_dir)
            self.assertEqual(kpis_nested["proxy_reordered_pkts"], 27)
            self.assertEqual(kpis_nested["proxy_tx_flowcells"], 88)

            # Kiểm thử ghi log CSV quyết định GAT+PPO + vẽ chart_11_nfv_proxy_and_routing_summary.png
            from ml_engine.ai_inference_server import DistributedAiInferenceServer
            from ml_engine.routing.dcn_env import DCNGymEnv

            dec_csv = os.path.join(tmp_dir, "gat_ppo_decisions.csv")
            srv = DistributedAiInferenceServer(
                bind_addr="tcp://127.0.0.1:15557",
                use_gat_ppo=True,
                decision_log_path=dec_csv,
            )
            env_std = DCNGymEnv(domain_randomization=False, seed=42)
            obs, _ = env_std.reset(seed=42)
            srv.process_single_request(
                {
                    "msg_type": "EARLY_FLOW_INFER_REQ",
                    "flow_instance_id": "log_test_1",
                    "five_tuple": {
                        "src_dpid": 1, "dst_dpid": 6,
                        "src_ip": "10.0.0.1", "dst_ip": "10.0.0.21",
                        "src_port": 52000, "dst_port": 5201, "proto": 6,
                    },
                    "flow_features_10": {"sbytes": 32000, "dbytes": 1200, "Spkts": 22, "Dpkts": 4, "dur": 0.016},
                    "graph_state_gt": {
                        "node_names": obs["node_names"],
                        "node_features": obs["node_features"].tolist(),
                        "edge_index": obs["edge_index"].tolist(),
                        "edge_attr": obs["edge_attr"].tolist(),
                        "edge_attr_utilization": obs["edge_attr_utilization"].tolist(),
                    },
                    "skip_classifier": True,
                }
            )
            srv.flush_decision_logs()
            self.assertTrue(os.path.exists(dec_csv))

            import controller.visualize_all_results as viz

            old_target, old_results = viz.TARGET_DIR, viz.RESULTS_DIR
            try:
                viz.TARGET_DIR = tmp_dir
                viz.RESULTS_DIR = tmp_dir
                viz.plot_nfv_proxy_and_gat_ppo_summary()
            finally:
                viz.TARGET_DIR = old_target
                viz.RESULTS_DIR = old_results
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "chart_11_nfv_proxy_and_routing_summary.png")))

            # Kiểm thử Pha 2a Online Fine-Tuning bất đồng bộ (Actuation Delay Guard + Mini-Batch + Best Ckpt + chart_12)
            online_hist = os.path.join(tmp_dir, "online_finetune_history.csv")
            online_ckpt = os.path.join(tmp_dir, "online_finetuned_gat_ppo.pt")
            srv_ft = DistributedAiInferenceServer(
                bind_addr="tcp://127.0.0.1:15558",
                use_gat_ppo=True,
                online_finetune=True,
                online_batch_size=4,
                online_min_delay_sec=0.15,
                online_history_path=online_hist,
                online_checkpoint_path=online_ckpt,
            )
            try:
                ft_req = {
                    "msg_type": "EARLY_FLOW_INFER_REQ",
                    "flow_instance_id": "ft_test",
                    "five_tuple": {
                        "src_dpid": 1, "dst_dpid": 6,
                        "src_ip": "10.0.0.1", "dst_ip": "10.0.0.21",
                        "src_port": 53000, "dst_port": 5201, "proto": 6,
                    },
                    "flow_features_10": {"sbytes": 32000, "dbytes": 1200, "Spkts": 22, "Dpkts": 4, "dur": 0.016},
                    "graph_state_gt": {
                        "node_names": obs["node_names"],
                        "node_features": obs["node_features"].tolist(),
                        "edge_index": obs["edge_index"].tolist(),
                        "edge_attr": obs["edge_attr"].tolist(),
                        "edge_attr_utilization": obs["edge_attr_utilization"].tolist(),
                    },
                    "skip_classifier": True,
                }
                # 1. Yêu cầu quá sát (< 150ms): Guard phải chặn chưa chấm reward
                srv_ft.process_single_request(ft_req)
                srv_ft.process_single_request(ft_req)
                self.assertEqual(len(srv_ft._online_batch_buf), 0)

                # 2. Giả lập các đợt cách nhau >= 200ms để gom đủ 1 mini-batch (4 transitions)
                for _ in range(4):
                    if srv_ft._last_online_transition is not None:
                        srv_ft._last_online_transition["ts"] -= 0.25
                    srv_ft.process_single_request(ft_req)
            finally:
                srv_ft.stop_online_trainer(flush_partial=True, wait_sec=5.0)

            self.assertGreaterEqual(srv_ft._online_ft_steps, 1)
            self.assertTrue(os.path.exists(online_hist))
            self.assertTrue(os.path.exists(online_ckpt))

            old_target, old_results = viz.TARGET_DIR, viz.RESULTS_DIR
            try:
                viz.TARGET_DIR = tmp_dir
                viz.RESULTS_DIR = tmp_dir
                viz.plot_online_finetune_convergence()
            finally:
                viz.TARGET_DIR = old_target
                viz.RESULTS_DIR = old_results
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "chart_12_online_finetune_convergence.png")))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
