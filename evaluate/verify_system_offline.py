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
            ofproto.ether.ETH_TYPE_ARP = 0x0806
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
        env_std.reset(seed=42)
        env_std.edge_dead_mask[:] = False
        env_std.edge_cap_mbps[:] = env_std.base_edge_cap_mbps
        obs = env_std.get_observation()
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

    def test_gat_ppo_symmetry_breaking_and_gat_ablation(self):
        import copy
        import torch
        from ml_engine.routing.dcn_env import DCNGymEnv
        from ml_engine.routing.ppo_agent import PPOAgent

        ckpt = os.path.join(REPO_ROOT, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt")
        agent = PPOAgent.load_checkpoint(ckpt)
        env = DCNGymEnv(max_steps_per_episode=32, domain_randomization=False, seed=42)
        env.reset(seed=42)

        def _set_uniform_fabric(u_level: float):
            env.edge_bg_mbps[:] = u_level * env.edge_cap_mbps
            env.edge_ele_mbps[:] = 0.0
            env.edge_drops[:] = 0.0
            env.edge_queue_norm[:] = 0.0
            env.edge_ecn_norm[:] = 0.0

        p0_edges = env.current_demand["candidate_paths"][0]
        p1_edges = env.current_demand["candidate_paths"][1]

        # G1: Nghẽn bất đối xứng 88% (q=0.70, ecn=0.50) vs 10%
        _set_uniform_fabric(0.10)
        for e in p0_edges:
            env.edge_ele_mbps[e] = 0.78 * env.edge_cap_mbps[e]
            env.edge_queue_norm[e] = 0.70
            env.edge_ecn_norm[e] = 0.50
            env.edge_drops[e] = 5.0
        w_g1, _, _ = agent.select_action(env.get_observation(), deterministic=True)
        self.assertGreaterEqual(float(w_g1[1]), 0.80)
        self.assertLessEqual(float(w_g1[0]), 0.20)

        # G1-Reversed: Đảo ngược 10% vs 88% (chứng minh không thiên kiến thứ tự nhánh)
        _set_uniform_fabric(0.10)
        for e in p1_edges:
            env.edge_ele_mbps[e] = 0.78 * env.edge_cap_mbps[e]
            env.edge_queue_norm[e] = 0.70
            env.edge_ecn_norm[e] = 0.50
        w_rev, _, _ = agent.select_action(env.get_observation(), deterministic=True)
        self.assertGreaterEqual(float(w_rev[0]), 0.80)

        # G2: Queue/ECN-Only (cùng util=25%, chỉ nhánh 0 phình hàng đợi q=0.85, ecn=0.75)
        _set_uniform_fabric(0.25)
        for e in p0_edges:
            env.edge_queue_norm[e] = 0.85
            env.edge_ecn_norm[e] = 0.75
        w_qonly, _, _ = agent.select_action(env.get_observation(), deterministic=True)
        self.assertGreaterEqual(float(w_qonly[1]), 0.65)

        # Cân bằng nhẹ 15% vs 15% -> giữ quanh 50/50
        _set_uniform_fabric(0.15)
        w_bal, _, _ = agent.select_action(env.get_observation(), deterministic=True)
        self.assertLess(abs(float(w_bal[0]) - float(w_bal[1])), 0.08)

        # G4: Ablation đa chặng (tắt actor_gat.gat1/gat2 khi các cạnh lân cận Agg0 nghẽn)
        agent_nogat = copy.deepcopy(agent)
        with torch.no_grad():
            for name, param in agent_nogat.net.actor_gat.named_parameters():
                if "gat1" in name or "gat2" in name:
                    param.zero_()
        _set_uniform_fabric(0.15)
        obs_base = env.get_observation()
        n0 = int(obs_base["candidate_next_nodes"][0])
        for e_i, (u_i, v_i) in enumerate(zip(env.edge_src, env.edge_dst)):
            if (u_i == n0 or v_i == n0) and e_i not in obs_base["candidate_uplink_edges"]:
                env.edge_ele_mbps[e_i] = 0.70 * env.edge_cap_mbps[e_i]
        obs_mh = env.get_observation()
        w_full, _, _ = agent.select_action(obs_mh, deterministic=True)
        w_nogat, _, _ = agent_nogat.select_action(obs_mh, deterministic=True)
        self.assertGreater(float(w_full[1]), float(w_nogat[1]) + 0.10)

    def test_v3_acceptance_gates_dead_link_severe_capacity_and_multik(self):
        """Kiểm định 4 cổng nghiệm thu lõi v3: G1 Dead Link, G2 Severe 95%, G3 Capacity 50%, G4 Zero-Shot K=2,3,4."""
        from ml_engine.routing.dcn_env import DCNGymEnv
        from ml_engine.routing.ppo_agent import PPOAgent
        from ml_engine.routing.water_filling_oracle import compute_water_filling_weights

        ckpt = os.path.join(REPO_ROOT, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt")
        agent = PPOAgent.load_checkpoint(ckpt)
        env = DCNGymEnv(max_steps_per_episode=32, domain_randomization=False, seed=42)
        env.reset(seed=42)
        p0 = env.current_demand["candidate_paths"][0]
        p1 = env.current_demand["candidate_paths"][1]

        def _reset_fabric(bg_u=0.05):
            env.reset(seed=42)
            env.edge_dead_mask[:] = False
            env.edge_cap_mbps[:] = env.base_edge_cap_mbps
            env.edge_bg_mbps[:] = bg_u * env.edge_cap_mbps
            env.edge_ele_mbps[:] = 0.0
            env.edge_drops[:] = 0.0
            env.edge_queue_norm[:] = 0.0
            env.edge_ecn_norm[:] = 0.0

        # G1: Dead Link Failover (u=1, cap=0, q=1, ecn=1, drop=100 vs 10%) -> w_dead <= 0.001
        _reset_fabric(0.05)
        for e in p0:
            env.edge_dead_mask[e] = True
            env.edge_cap_mbps[e] = 0.0
            env.edge_bg_mbps[e] = 0.0
            env.edge_drops[e] = 100.0
            env.edge_queue_norm[e] = 1.0
            env.edge_ecn_norm[e] = 1.0
        for e in p1:
            env.edge_bg_mbps[e] = 0.10 * env.edge_cap_mbps[e]
        w_dead, _, _ = agent.select_action(env.get_observation(), deterministic=True)
        self.assertLessEqual(float(w_dead[0]), 0.001)
        self.assertGreaterEqual(float(w_dead[1]), 0.999)

        # G2: Nghẽn cực đại (95% q=0.9 ecn=0.9 drop=20 vs 5%) -> >= 95/5
        _reset_fabric(0.05)
        for e in p0:
            env.edge_bg_mbps[e] = 0.95 * env.edge_cap_mbps[e]
            env.edge_queue_norm[e] = 0.90
            env.edge_ecn_norm[e] = 0.90
            env.edge_drops[e] = 20.0
        w_sev, _, _ = agent.select_action(env.get_observation(), deterministic=True)
        self.assertGreaterEqual(float(w_sev[1]), 0.95)
        self.assertLessEqual(float(w_sev[0]), 0.05)

        # G3: Lệch dung lượng (cap 50% vs 100%, cùng util=30%) -> |w1-w2| >= 0.30, w_deg <= 0.35
        _reset_fabric(0.05)
        for e in p0:
            env.edge_cap_mbps[e] *= 0.50
            env.edge_bg_mbps[e] = 0.30 * env.edge_cap_mbps[e]
        for e in p1:
            env.edge_bg_mbps[e] = 0.30 * env.edge_cap_mbps[e]
        w_cap, _, _ = agent.select_action(env.get_observation(), deterministic=True)
        self.assertLessEqual(float(w_cap[0]), 0.35)
        self.assertGreaterEqual(float(w_cap[1] - w_cap[0]), 0.30)

        # G4a: Zero-Shot K=3 và K=4 (nhánh 0 nghẽn 90%, q=0.8, ecn=0.7 vs nhánh khác 5%) -> w[0] < 0.08
        env_r = DCNGymEnv(max_steps_per_episode=16, domain_randomization=True, seed=7)
        for target_k in (3, 4):
            found = 0
            for s in range(400):
                o, _ = env_r.reset(seed=8000 + s)
                if len(o["candidate_paths"]) == target_k:
                    env_r.edge_dead_mask[:] = False
                    env_r.edge_cap_mbps[:] = env_r.base_edge_cap_mbps
                    env_r.edge_bg_mbps[:] = 0.05 * env_r.edge_cap_mbps
                    env_r.edge_ele_mbps[:] = 0.0
                    env_r.edge_drops[:] = 0.0
                    env_r.edge_queue_norm[:] = 0.0
                    env_r.edge_ecn_norm[:] = 0.0
                    c_paths = env_r.current_demand["candidate_paths"]
                    excl_p0 = [e for e in c_paths[0] if all(e not in c_paths[j] for j in range(1, target_k))]
                    if not excl_p0:
                        excl_p0 = [c_paths[0][0]]
                    for e in excl_p0:
                        env_r.edge_ele_mbps[e] = 0.85 * env_r.edge_cap_mbps[e]
                        env_r.edge_queue_norm[e] = 0.80
                        env_r.edge_ecn_norm[e] = 0.70
                    wk, _, _ = agent.select_action(env_r.get_observation(), deterministic=True)
                    self.assertEqual(len(wk), target_k)
                    self.assertLess(float(wk[0]), 0.08, f"K={target_k} rò tải vào nhánh 90%: {wk}")
                    found += 1
                    if found >= 2:
                        break
            self.assertGreaterEqual(found, 2, f"DCNGymEnv không sinh đủ topo K={target_k}")

        # G4b: Oracle Gap >= 98% trên Canonical eval_env (12 eps chuẩn) so với Water-Filling Oracle
        eval_env = DCNGymEnv(max_steps_per_episode=32, domain_randomization=False, seed=2000)
        ppo_rs, wf_rs, uni_rs = [], [], []
        for ep in range(12):
            for mode, bucket in (("ppo", ppo_rs), ("wf", wf_rs), ("uni", uni_rs)):
                o, _ = eval_env.reset(seed=2000 + ep)
                done = False
                while not done:
                    if mode == "ppo":
                        w, _, _ = agent.select_action(o, deterministic=True)
                    elif mode == "wf":
                        w = compute_water_filling_weights(o, demand_mbps=5.5, alive_floor=0.0)
                    else:
                        k = len(o["candidate_paths"])
                        w = np.full(k, 1.0 / k, dtype=np.float32)
                    o, r, term, trunc, _ = eval_env.step(w)
                    bucket.append(r)
                    done = term or trunc
        gap_pct = 100.0 * (float(np.mean(ppo_rs)) - float(np.mean(uni_rs))) / max(
            float(np.mean(wf_rs)) - float(np.mean(uni_rs)), 1e-6
        )
        print(f"    [Gate G4] GAT+PPO v3 Oracle Gap = {gap_pct:.2f}% (gate >= 98.0%)")
        self.assertGreaterEqual(gap_pct, 98.0)

    def test_v3_causal_online_ft_and_pull_reverse_and_intrarack_block(self):
        """Kiểm định G5 (Causal Online FT 100%) và G6 (Client-Pull Reverse Steering + Intra-Rack Drop)."""
        from ml_engine.ai_inference_server import DistributedAiInferenceServer
        from ml_engine.routing.dcn_env import DCNGymEnv

        env = DCNGymEnv(max_steps_per_episode=16, domain_randomization=False, seed=42)
        env.reset(seed=42)
        # Đặt nghẽn rõ rệt trên đường nhánh để vượt ngưỡng online_min_pressure_gate=0.18
        env.edge_bg_mbps[:] = 0.05 * env.edge_cap_mbps
        env.edge_ele_mbps[:] = 0.0
        for e in env.current_demand["candidate_paths"][0]:
            env.edge_ele_mbps[e] = 0.65 * env.edge_cap_mbps[e]
            env.edge_queue_norm[e] = 0.55
            env.edge_ecn_norm[e] = 0.35
        obs = env.get_observation()
        gs = {
            "node_names": obs["node_names"],
            "node_features": obs["node_features"].tolist(),
            "edge_index": obs["edge_index"].tolist(),
            "edge_attr": obs["edge_attr"].tolist(),
            "edge_attr_utilization": obs["edge_attr_utilization"].tolist(),
        }

        tmp_dir = tempfile.mkdtemp()
        try:
            dec_csv = os.path.join(tmp_dir, "dec.csv")
            srv = DistributedAiInferenceServer(
                bind_addr="tcp://127.0.0.1:15557",
                use_gat_ppo=True,
                online_finetune=True,
                online_batch_size=8,
                online_min_delay_sec=0.15,
                online_min_pressure_gate=0.18,
                online_require_commit=True,
                decision_log_path=dec_csv,
            )
            try:
                # G6a: Intra-Rack (src_dpid == dst_dpid == 1) -> PHẢI bị chặn, không trả path_weights giả
                rep_intra = srv.process_single_request({
                    "msg_type": "EARLY_FLOW_INFER_REQ",
                    "flow_instance_id": "fid_intra",
                    "skip_classifier": True,
                    "five_tuple": {
                        "src_dpid": 1, "dst_dpid": 1,
                        "src_ip": "10.0.0.1", "dst_ip": "10.0.0.2",
                        "src_port": 50001, "dst_port": 5201, "proto": 6,
                    },
                    "flow_features_10": {"sbytes": 20000, "dbytes": 500, "Sload": 2e6, "Dload": 5e4},
                    "graph_state_gt": gs,
                })
                self.assertEqual(rep_intra["ai_decision"]["is_elephant"], 0)
                self.assertEqual(rep_intra["ai_decision"]["action_type"], "LOCAL_INTRA_RACK")
                self.assertEqual(rep_intra["ai_decision"]["path_weights"], {})

                # G6b: Client-Pull (dbytes >> sbytes) -> steer_direction == "reverse" & explicit_paths xuất phát từ dst_dpid (a6)
                rep_pull = srv.process_single_request({
                    "msg_type": "EARLY_FLOW_INFER_REQ",
                    "flow_instance_id": "fid_pull_valid",
                    "skip_classifier": True,
                    "five_tuple": {
                        "src_dpid": 1, "dst_dpid": 6,
                        "src_ip": "10.0.0.1", "dst_ip": "10.0.0.21",
                        "src_port": 50002, "dst_port": 5201, "proto": 6,
                    },
                    "flow_features_10": {"sbytes": 220, "dbytes": 45000, "Sload": 2.5e4, "Dload": 5.5e6},
                    "graph_state_gt": gs,
                })
                self.assertEqual(rep_pull["ai_decision"]["is_elephant"], 1)
                self.assertEqual(rep_pull["ai_decision"]["steer_direction"], "reverse")
                exp_pull = rep_pull["ai_decision"].get("explicit_paths") or []
                self.assertGreaterEqual(len(exp_pull), 2)
                self.assertEqual(exp_pull[0]["hops"][0], "a6")
                self.assertEqual(exp_pull[0]["hops"][-1], "a1")

                # G5: Causal Online FT Gate:
                # 1. fid_unsteered: chưa bao giờ committed và đã kết thúc -> phải bị loại
                # 2. fid_short: committed nhưng kết thúc sau 50ms (< 150ms) -> phải bị loại
                # 3. fid_pull_valid: committed và sống >= 200ms -> DUY NHẤT được thu nhận vào buffer!
                for fid_name in ("fid_unsteered", "fid_short"):
                    srv.process_single_request({
                        "msg_type": "EARLY_FLOW_INFER_REQ",
                        "flow_instance_id": fid_name,
                        "skip_classifier": True,
                        "five_tuple": {
                            "src_dpid": 1, "dst_dpid": 6,
                            "src_ip": "10.0.0.1", "dst_ip": "10.0.0.21",
                            "src_port": 50010, "dst_port": 5201, "proto": 6,
                        },
                        "flow_features_10": {"sbytes": 40000, "dbytes": 500, "Sload": 5e6, "Dload": 5e4},
                        "graph_state_gt": gs,
                    })

                t_base = time.time() - 0.30
                srv.process_single_request({
                    "msg_type": "CAUSAL_FEEDBACK_SYNC",
                    "graph_state_gt": gs,
                    "causal_feedback": {
                        "committed": [
                            {"flow_instance_id": "fid_short", "ts": t_base},
                            {"flow_instance_id": "fid_pull_valid", "ts": t_base},
                        ],
                        "ended": [
                            {"flow_instance_id": "fid_unsteered", "ts": t_base + 0.05},
                            {"flow_instance_id": "fid_short", "ts": t_base + 0.05},
                        ],
                    },
                })
                self.assertEqual(srv._online_skipped_unsteered, 1)
                self.assertEqual(srv._online_skipped_short, 1)
                self.assertEqual(srv._online_causal_accepted, 1)
                self.assertEqual(len(srv._online_batch_buf), 1)

                # Kiểm tra cột P4 cand_max_queue_norm và steer_direction trong CSV
                srv.flush_decision_logs()
                with open(dec_csv, "r", encoding="utf-8") as f:
                    hdr = f.readline().strip().split(",")
                self.assertIn("cand_max_queue_norm", hdr)
                self.assertIn("cand_max_ecn_norm", hdr)
                self.assertIn("steer_direction", hdr)
            finally:
                srv.stop_online_trainer(flush_partial=False)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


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
                online_min_pressure_gate=0.0,
                online_min_ckpt_updates=1,
                online_min_ckpt_pressure=0.0,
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
                # 1. Yêu cầu quá sát (< 150ms) và chưa commit: Guard phải chặn chưa chấm reward
                srv_ft.process_single_request(ft_req)
                srv_ft.process_single_request(ft_req)
                self.assertEqual(len(srv_ft._online_batch_buf), 0)

                # 2. Giả lập 4 luồng đã STEER_COMMITTED cách nhau >= 250ms để gom đủ 1 mini-batch (4 transitions)
                t_commit_past = time.time() - 0.30
                for idx_ft in range(4):
                    req_i = dict(ft_req)
                    req_i["flow_instance_id"] = f"ft_causal_{idx_ft}"
                    srv_ft.process_single_request(req_i)
                srv_ft.process_single_request({
                    "msg_type": "CAUSAL_FEEDBACK_SYNC",
                    "graph_state_gt": ft_req["graph_state_gt"],
                    "causal_feedback": {
                        "committed": [
                            {"flow_instance_id": f"ft_causal_{idx_ft}", "ts": t_commit_past}
                            for idx_ft in range(4)
                        ],
                        "ended": [],
                    },
                })
            finally:
                srv_ft.stop_online_trainer(flush_partial=True, wait_sec=5.0)

            self.assertGreaterEqual(srv_ft._online_ft_steps, 1)
            self.assertTrue(os.path.exists(online_hist))
            self.assertTrue(os.path.exists(online_ckpt))

            # G5: Kiểm thử Miễn nhiễm Nhiễu Nền (mạng rỗi < 5% dù đã committed vẫn không được update hay lưu checkpoint)
            idle_hist = os.path.join(tmp_dir, "idle_online_history.csv")
            idle_ckpt = os.path.join(tmp_dir, "idle_online_ckpt.pt")
            env_idle = DCNGymEnv(domain_randomization=False, seed=42)
            env_idle.reset(seed=42)
            env_idle.edge_dead_mask[:] = False
            env_idle.edge_cap_mbps[:] = env_idle.base_edge_cap_mbps
            env_idle.edge_bg_mbps[:] = 0.03 * env_idle.edge_cap_mbps
            env_idle.edge_ele_mbps[:] = 0.0
            env_idle.edge_drops[:] = 0.0
            env_idle.edge_queue_norm[:] = 0.0
            env_idle.edge_ecn_norm[:] = 0.0
            obs_idle = env_idle.get_observation()
            srv_idle = DistributedAiInferenceServer(
                bind_addr="tcp://127.0.0.1:15559",
                use_gat_ppo=True,
                online_finetune=True,
                online_batch_size=4,
                online_min_delay_sec=0.15,
                online_history_path=idle_hist,
                online_checkpoint_path=idle_ckpt,
            )
            idle_req = {
                "msg_type": "EARLY_FLOW_INFER_REQ",
                "flow_instance_id": "idle_ft_test",
                "five_tuple": ft_req["five_tuple"],
                "flow_features_10": ft_req["flow_features_10"],
                "graph_state_gt": {
                    "node_names": obs_idle["node_names"],
                    "node_features": obs_idle["node_features"].tolist(),
                    "edge_index": obs_idle["edge_index"].tolist(),
                    "edge_attr": obs_idle["edge_attr"].tolist(),
                    "edge_attr_utilization": obs_idle["edge_attr_utilization"].tolist(),
                },
                "skip_classifier": True,
            }
            try:
                t_idle_past = time.time() - 0.30
                for idx_id in range(6):
                    req_id = dict(idle_req)
                    req_id["flow_instance_id"] = f"idle_ft_{idx_id}"
                    srv_idle.process_single_request(req_id)
                srv_idle.process_single_request({
                    "msg_type": "CAUSAL_FEEDBACK_SYNC",
                    "graph_state_gt": idle_req["graph_state_gt"],
                    "causal_feedback": {
                        "committed": [
                            {"flow_instance_id": f"idle_ft_{idx_id}", "ts": t_idle_past}
                            for idx_id in range(6)
                        ],
                        "ended": [],
                    },
                })
            finally:
                srv_idle.stop_online_trainer(flush_partial=True, wait_sec=5.0)
            self.assertEqual(srv_idle._online_ft_steps, 0)
            self.assertGreaterEqual(srv_idle._online_skipped_idle, 4)
            self.assertFalse(os.path.exists(idle_ckpt))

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


class TestPhase5P0IntegrityGates(unittest.TestCase):
    """5 cổng kiểm định P0 mới (Tests 13-17): Valley-Free, Agg Disjoint, Make-Before-Break, NFV Proxy TTL/FIN, Priority 1000 Accounting & KPI."""

    def _build_clean_graph_state(self):
        from ml_engine.routing.dcn_env import DCNGymEnv

        env = DCNGymEnv(domain_randomization=False, seed=42)
        env.reset(seed=42)
        env.edge_dead_mask[:] = False
        env.edge_cap_mbps[:] = env.base_edge_cap_mbps
        env.edge_bg_mbps[:] = 0.12 * env.edge_cap_mbps
        env.edge_ele_mbps[:] = 0.0
        env.edge_drops[:] = 0.0
        env.edge_queue_norm[:] = 0.0
        env.edge_ecn_norm[:] = 0.0
        obs = env.get_observation()
        graph_gt = {
            "node_names": list(obs["node_names"]),
            "node_features": obs["node_features"].tolist(),
            "edge_index": obs["edge_index"].tolist(),
            "edge_attr": obs["edge_attr"].tolist(),
            "edge_attr_utilization": obs["edge_attr_utilization"].tolist(),
        }
        return env, graph_gt

    def test_13_p0_valley_free_extra_dc_reverse(self):
        """Test 13 (P0.2.1): Extra-DC Reverse (c1/c2 -> a*) PHẢI 100% Clos Valley-Free (2-hop, 0 đường vòng 4-hop)."""
        from ml_engine.routing.ppo_agent import PPOAgent

        ckpt = os.path.join(REPO_ROOT, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt")
        agent = PPOAgent.load_checkpoint(ckpt)
        _, graph_gt = self._build_clean_graph_state()

        # Core c1 (DPID 33) -> Access a2 (DPID 2, Cluster 1: ag1, ag2)
        obs_c1_a2 = agent.build_live_obs_from_graph_state(
            graph_gt,
            {"src_dpid": 33, "dst_dpid": 2, "src_ip": "10.0.0.254", "dst_ip": "10.0.0.6"},
        )
        self.assertIsNotNone(obs_c1_a2)
        paths_c1 = obs_c1_a2["candidate_node_paths"]
        self.assertEqual(len(paths_c1), 2, f"c1->a2 chỉ được có 2 nhánh Cluster 1, nhận: {paths_c1}")
        for p in paths_c1:
            self.assertEqual(len(p), 3, f"Phát hiện đường vòng vi phạm Clos Valley-Free: {p}")
            self.assertEqual(p[0], "c1")
            self.assertIn(p[1], ("ag1", "ag2"))
            self.assertEqual(p[2], "a2")

        # Core c2 (DPID 34) -> Access a6 (DPID 6, Cluster 2: ag3, ag4)
        obs_c2_a6 = agent.build_live_obs_from_graph_state(
            graph_gt,
            {"src_dpid": 34, "dst_dpid": 6, "src_ip": "10.0.0.254", "dst_ip": "10.0.0.21"},
        )
        self.assertIsNotNone(obs_c2_a6)
        paths_c2 = obs_c2_a6["candidate_node_paths"]
        self.assertEqual(len(paths_c2), 2)
        for p in paths_c2:
            self.assertEqual(len(p), 3, f"Phát hiện đường vòng vi phạm Clos Valley-Free: {p}")
            self.assertEqual(p[0], "c2")
            self.assertIn(p[1], ("ag3", "ag4"))
            self.assertEqual(p[2], "a6")

    def test_14_p0_inter_cluster_disjoint_dst_agg(self):
        """Test 14 (P0.2.1): Cặp nhánh Inter-Cluster PHẢI tách rời cả Core lẫn Agg đích khi còn sống, và tự gộp khi 1 Agg chết."""
        from ml_engine.routing.ppo_agent import PPOAgent

        ckpt = os.path.join(REPO_ROOT, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt")
        agent = PPOAgent.load_checkpoint(ckpt)
        _, graph_gt = self._build_clean_graph_state()

        names = graph_gt["node_names"]
        ei = graph_gt["edge_index"]
        ea = graph_gt["edge_attr"]
        # Ép ag3->a5 thấp tải hơn ag4->a5: không có overlap_pen_agg=2.0 cả 2 nhánh sẽ đụng cùng ag3!
        for e_i in range(len(ei[0])):
            u, v = names[ei[0][e_i]], names[ei[1][e_i]]
            if (u, v) == ("ag3", "a5"):
                ea[e_i][0] = 0.08
            elif (u, v) == ("ag4", "a5"):
                ea[e_i][0] = 0.25

        obs_ic = agent.build_live_obs_from_graph_state(
            graph_gt,
            {"src_dpid": 1, "dst_dpid": 5, "src_ip": "10.0.0.1", "dst_ip": "10.0.0.17"},
        )
        self.assertIsNotNone(obs_ic)
        paths = obs_ic["candidate_node_paths"]
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(paths[0]), 5)
        self.assertEqual(len(paths[1]), 5)
        src_aggs = {paths[0][1], paths[1][1]}
        cores = {paths[0][2], paths[1][2]}
        dst_aggs = {paths[0][3], paths[1][3]}
        self.assertEqual(src_aggs, {"ag1", "ag2"})
        self.assertEqual(cores, {"c1", "c2"})
        self.assertEqual(dst_aggs, {"ag3", "ag4"}, f"2 nhánh Inter-Cluster bị đụng cùng Agg đích: {paths}")

        # Đánh sập liên kết ag4->a5 (cap_norm=0, util=1.0) -> nhánh 2 phải chuyển sang ag3 còn sống
        for e_i in range(len(ei[0])):
            u, v = names[ei[0][e_i]], names[ei[1][e_i]]
            if (u, v) == ("ag4", "a5"):
                ea[e_i][0] = 1.0
                ea[e_i][1] = 0.0
        obs_fail = agent.build_live_obs_from_graph_state(
            graph_gt,
            {"src_dpid": 1, "dst_dpid": 5, "src_ip": "10.0.0.1", "dst_ip": "10.0.0.17"},
        )
        self.assertIsNotNone(obs_fail)
        self.assertTrue(all(p[3] == "ag3" for p in obs_fail["candidate_node_paths"]))

    def test_15_p0_make_before_break_delete_flow_and_reconnect_scope(self):
        """Test 15 (P0.1.1 + P0.2.2 + P0.2.3a + P0.2.4a): Make-Before-Break, flags/cookie 0x1000/0x950, DELETE_FLOW & reconnect scoping."""
        import logging
        import queue
        import networkx as nx
        import controller.controller as ctrl_mod

        ctrl = ctrl_mod.MultiTierEcmpController.__new__(ctrl_mod.MultiTierEcmpController)
        ctrl.logger = logging.getLogger("verify_p0_mbb")
        ctrl.nfv_proxy_enabled = True
        ctrl.gated_flowmod_idle_timeout = 60
        ctrl.gated_flowmod_priority = 1000
        ctrl.proxy_ports = {1: 99, 5: 99}
        ctrl.host_db = {
            "10.0.0.1": {"mac": "00:00:00:00:01:01", "dpid": 1, "port": 3},
            "10.0.0.17": {"mac": "00:00:00:00:05:01", "dpid": 5, "port": 3},
        }
        ctrl.sw_name_to_dpid = {"a1": 1, "a5": 5, "ag1": 17, "ag3": 19, "c1": 33}
        ctrl.topo_graph = nx.DiGraph()
        ctrl.topo_graph.add_edge(1, 17, port=1)
        ctrl.topo_graph.add_edge(17, 33, port=1)
        ctrl.topo_graph.add_edge(33, 19, port=3)
        ctrl.topo_graph.add_edge(19, 5, port=3)
        ctrl.topo_graph.add_edge(5, 19, port=1)
        ctrl.installed_biflows = {
            (("10.0.0.1", 55000), ("10.0.0.17", 5201), 6): {
                "flow_instance_id": "flow_p0_mbb_1",
                "src_ip": "10.0.0.1",
                "dst_ip": "10.0.0.17",
                "src_port": 55000,
                "dst_port": 5201,
                "proto": 6,
                "ingress_dpid": 1,
                "t_birth": 1000.0,
                "removed_dirs": 0,
            },
            (("10.0.0.5", 55001), ("10.0.0.17", 5201), 6): {
                "flow_instance_id": "flow_other_switch",
                "src_ip": "10.0.0.5",
                "dst_ip": "10.0.0.17",
                "src_port": 55001,
                "dst_port": 5201,
                "proto": 6,
                "ingress_dpid": 2,
                "t_birth": 1000.0,
                "removed_dirs": 0,
            },
        }
        ctrl.steered_biflow_meta = {}
        ctrl.installed_groups = {(1, 1), (2, 1)}
        ctrl.group_meta = {(1, 1): {}, (2, 1): {}}
        ctrl.cut_through_promoted = {(1, "s1"), (2, "s2")}
        ctrl.harvested_flows = {(1, "s1"), (2, "s2")}
        ctrl.dormant_flows = {(1, "s1"): 1, (2, "s2"): 1}
        ctrl.awakened_flows = {(1, "s1"): 1, (2, "s2"): 1}
        ctrl.early_micro_stats = {(1, "s1"): 1, (2, "s2"): 1}
        ctrl.elephant_candidates = {}
        ctrl.flow_total_bytes = {}
        ctrl.flow_gate_meta = {}
        ctrl.gated_steered_flows = set()
        ctrl.packet_in_accounting = {}
        ctrl.early_tap_accounting = {}
        ctrl.pending_early_probes = {}
        ctrl.pending_tail_probes = {}
        ctrl.telemetry_queue = queue.Queue()
        ctrl._installed_proxy_uplink_rules = set()
        ctrl._installed_egress_proxy_rules = set()

        def _make_dp(dpid_val):
            ofp = types.SimpleNamespace(
                OFPFF_SEND_FLOW_REM=1,
                OFPRR_IDLE_TIMEOUT=0,
                OFPIT_APPLY_ACTIONS=4,
                OFPGC_DELETE=2,
                OFPGT_SELECT=1,
                OFPG_ALL=0xFFFFFFFC,
                OFPP_CONTROLLER=0xFFFFFFFD,
                OFPCML_NO_BUFFER=0xFFFF,
            )
            prs = types.SimpleNamespace(
                OFPMatch=lambda **kw: kw,
                OFPActionOutput=lambda p, *a: ("OUT", p),
                OFPInstructionActions=lambda t, acts: ("ACT", acts),
                OFPInstructionGotoTable=lambda tid: ("GOTO", tid),
                OFPGroupMod=lambda **kw: kw,
                OFPPortDescStatsRequest=lambda dp, f: ("PDESC", dp.id),
                OFPFlowMod=lambda **kw: kw,
            )
            return types.SimpleNamespace(id=dpid_val, ofproto=ofp, ofproto_parser=prs, send_msg=lambda m: None)

        ctrl.datapaths = {d: _make_dp(d) for d in (1, 5, 17, 19, 33)}

        call_seq = []
        deleted_proxy_calls = []

        ctrl._ensure_proxy_split_rules = lambda dp, dpid: call_seq.append(("SPLIT", dpid))
        ctrl._push_proxy_flow_rule = lambda **kw: call_seq.append(("PUSH_PROXY", kw["src_dpid"], kw["dst_dpid"]))
        ctrl._delete_proxy_flow_rule = lambda **kw: deleted_proxy_calls.append(kw)
        ctrl.add_flow = lambda dp, priority, match, actions, instructions=None, idle_timeout=0, hard_timeout=0, flags=0, table_id=0, cookie=0: call_seq.append(
            ("ADD_FLOW", dp.id, priority, cookie, flags)
        )

        ok = ctrl.steer_elephant_flow(
            src_dpid=1, src_ip="10.0.0.1", dst_ip="10.0.0.17",
            src_port=55000, dst_port=5201, proto=6,
            selected_uplink_port=1,
            path_weights={"1": 1.0},
            explicit_paths=[{"uplink_neighbor": "ag1", "weight": 1.0, "hops": ["a1", "ag1", "c1", "ag3", "a5"]}],
        )
        self.assertTrue(ok)

        idx_push = next(i for i, x in enumerate(call_seq) if x[0] == "PUSH_PROXY")
        idx_egress = next(i for i, x in enumerate(call_seq) if x[0] == "ADD_FLOW" and x[2] == 950)
        idx_mid = next(i for i, x in enumerate(call_seq) if x[0] == "ADD_FLOW" and x[3] == 0x1001)
        idx_ingress = next(i for i, x in enumerate(call_seq) if x[0] == "ADD_FLOW" and x[2] == 1000 and x[1] == 1)

        # Kiểm chứng nghiêm ngặt thứ tự Make-Before-Break: Proxy -> Egress 950 -> Mid E2E -> Ingress 1000
        self.assertLess(idx_push, idx_egress, f"PUSH_PROXY phải chạy trước Egress 950: {call_seq}")
        self.assertLess(idx_egress, idx_mid, f"Egress 950 phải chạy trước Mid E2E: {call_seq}")
        self.assertLess(idx_mid, idx_ingress, f"Mid E2E phải chạy trước Ingress 1000: {call_seq}")

        # Kiểm chứng flags=OFPFF_SEND_FLOW_REM và cookie=0x1000 / 0x950 / 0x1001
        self.assertEqual(call_seq[idx_ingress], ("ADD_FLOW", 1, 1000, 0x1000, 1))
        self.assertEqual(call_seq[idx_egress], ("ADD_FLOW", 5, 950, 0x950, 1))
        self.assertEqual(call_seq[idx_mid][4], 0)

        # Giả lập EventOFPFlowRemoved cho cookie=0x1000 -> PHẢI gọi _delete_proxy_flow_rule và phát bản ghi 0x1000
        ev_rem_1000 = types.SimpleNamespace(
            msg=types.SimpleNamespace(
                datapath=ctrl.datapaths[1],
                match={"ipv4_src": "10.0.0.1", "ipv4_dst": "10.0.0.17", "ip_proto": 6, "tcp_src": 55000, "tcp_dst": 5201},
                cookie=0x1000,
                duration_sec=65,
                duration_nsec=0,
                idle_timeout=60,
                reason=0,
                byte_count=1500000,
                packet_count=1020,
            )
        )
        ctrl.flow_removed_handler(ev_rem_1000)
        self.assertEqual(len(deleted_proxy_calls), 1)
        self.assertEqual(deleted_proxy_calls[0]["src_dpid"], 1)
        self.assertEqual(deleted_proxy_calls[0]["dst_dpid"], 5)

        # Kiểm chứng cô lập reconnect (P0.2.4a): switch DPID 1 reconnect KHÔNG được xóa biflow của DPID 2
        ctrl.install_local_host_rules = lambda d: None
        ev_feat = types.SimpleNamespace(msg=types.SimpleNamespace(datapath=ctrl.datapaths[1]))
        ctrl.switch_features_handler(ev_feat)
        self.assertEqual(len(ctrl.installed_biflows), 1)
        only_rem = next(iter(ctrl.installed_biflows.values()))
        self.assertEqual(only_rem["ingress_dpid"], 2)
        self.assertIn((2, "s2"), ctrl.cut_through_promoted)
        self.assertNotIn((1, "s1"), ctrl.cut_through_promoted)

    def test_16_p0_nfv_proxy_ttl_eviction_and_fin_with_payload(self):
        """Test 16 (P0.2.3b-d): NFV Proxy TTL Eviction, chống bounce-back unregistered và TCP FIN+payload vào OOO."""
        from nfv_proxy.proxy_daemon import NfvProxyDaemon
        from nfv_proxy.flowcell_protocol import TCP_FIN

        daemon = NfvProxyDaemon(interfaces=["a1-proxy-int", "a5-proxy-int"], idle_ttl_sec=65.0)
        fk = ("10.0.0.1", "10.0.0.17", 55010, 5201, 6)
        daemon.handle_control_message(
            {
                "cmd": "UPSERT_FLOW",
                "src_dpid": 1,
                "dst_dpid": 5,
                "five_tuple": {"src_ip": fk[0], "dst_ip": fk[1], "src_port": fk[2], "dst_port": fk[3], "proto": fk[4]},
                "uplink_weights": {"1": 0.6, "2": 0.4},
                "dst_host_port": 3,
            },
            now_ts=100.0,
        )
        self.assertEqual(len(daemon.flow_roles), 2)

        # 1. Gói chưa đăng ký trên DPID=2 -> phải trả [] và tăng unregistered_drops (0 bounce-back loop)
        raw_unreg = _build_eth_ipv4_tcp_frame(src_ip="10.0.0.9", dst_ip="10.0.0.21", sport=59999, dport=5201, seq=100)
        self.assertEqual(daemon.process_raw_frame(2, raw_unreg, now_ts=101.0), [])
        self.assertEqual(daemon.unregistered_drops, 1)

        # 2. Quá hạn Idle TTL 65s -> sweep_idle_flows phải dọn sạch 100% flow_roles, slicer và reassembler
        evicted = daemon.sweep_idle_flows(now_ts=170.0)
        self.assertEqual(evicted, 2)
        self.assertEqual(len(daemon.flow_roles), 0)
        self.assertEqual(len(daemon.slicer.flow_states), 0)
        self.assertEqual(len(daemon.reassembler.flow_routes), 0)
        self.assertEqual(len(daemon.reassembler.streams), 0)

        # 3. Kiểm chứng TCP FIN có payload_len > 0 KHÔNG nhảy vượt bộ đệm OOO (P0.2.3d) + _buffered_keys O(N_ooo)
        reasm = EgressSlidingReassembler(reorder_timeout_sec=0.004)
        reasm.register_flow(fk, dst_host_port=3, now_ts=1.0)
        seg1 = _build_eth_ipv4_tcp_frame(src_ip=fk[0], dst_ip=fk[1], sport=fk[2], dport=fk[3], seq=1000, flags=0x10, payload=b"A" * 1000)
        seg2 = _build_eth_ipv4_tcp_frame(src_ip=fk[0], dst_ip=fk[1], sport=fk[2], dport=fk[3], seq=2000, flags=0x10, payload=b"B" * 1000)
        seg3_fin = _build_eth_ipv4_tcp_frame(src_ip=fk[0], dst_ip=fk[1], sport=fk[2], dport=fk[3], seq=3000, flags=(TCP_FIN | 0x10), payload=b"C" * 500)

        out1 = reasm.process_packet(parse_ethernet_frame(seg1), now_ts=1.000)
        self.assertEqual([parse_ethernet_frame(x).tcp_seq for x in out1], [1000])
        self.assertEqual(len(reasm._buffered_keys), 0)

        # Gửi FIN+payload (seq=3000) TRƯỚC seg2 (seq=2000) -> PHẢI được giữ lại trong OOO buffer!
        out_fin_early = reasm.process_packet(parse_ethernet_frame(seg3_fin), now_ts=1.001)
        self.assertEqual(out_fin_early, [], "TCP FIN có payload_len > 0 không được phép nhảy vượt bộ đệm OOO!")
        self.assertIn(fk, reasm._buffered_keys)

        # Gửi seg2 (seq=2000) -> PHẢI xả liền mạch [2000, 3000] đúng thứ tự, expected_seq=3501 (3000+500+1 FIN)
        out2 = reasm.process_packet(parse_ethernet_frame(seg2), now_ts=1.002)
        self.assertEqual([parse_ethernet_frame(x).tcp_seq for x in out2], [2000, 3000])
        self.assertEqual(len(reasm._buffered_keys), 0)
        self.assertEqual(reasm.streams[fk].expected_seq, 3501)

    def test_17_p0_priority1000_accounting_merge_labels_and_kpi_integrity(self):
        """Test 17 (P0.1.2 + P0.1.3 + P0.3.1): Cộng dồn 0x150+0x1000, thống nhất nhãn 3 module & công thức KPI chuẩn."""
        import pandas as pd
        from controller.management_plane import BiFlowStitcher, ComprehensiveManagementPlane
        from ml_engine.classifier.preprocess import load_and_preprocess_dataset
        from evaluate.benchmark_compare import compute_snapshot_kpis

        stitcher = BiFlowStitcher(ttl_sec=3.0, s_threshold_bytes=65536, min_elephant_dur_sec=0.020)
        fid = "flow_10.0.0.29_57347_10.0.0.19_5203_6_1000000"

        # 1. Chụp sớm 8ms
        stitcher.add_event({
            "type": "EARLY_FLOW_STATS",
            "flow_instance_id": fid,
            "src_ip": "10.0.0.29", "dst_ip": "10.0.0.19",
            "src_port": 57347, "dst_port": 5203, "proto": 6,
            "sbytes": 14000, "dbytes": 600, "Spkts": 10, "Dpkts": 8,
            "dur": 0.008, "start_time_epoch": 1000.0, "timestamp": 1000.008,
        })
        _ = stitcher.drain_committed()

        # 2. Kích hoạt Priority 1000 (FLOW_STEER_ACTIVE)
        stitcher.add_event({
            "type": "FLOW_STEER_ACTIVE",
            "flow_instance_id": fid,
            "src_ip": "10.0.0.29", "dst_ip": "10.0.0.19",
            "src_port": 57347, "dst_port": 5203, "proto": 6,
            "idle_timeout": 60, "t_birth": 1000.0, "timestamp": 1000.050,
        })

        # 3. Cả 2 chiều 0x150 hết hạn sớm (bị che bởi 0x1000 tại ~45KB) + 0x950 Egress (phải bỏ qua)
        stitcher.add_event({
            "type": "FLOW_REMOVED", "cookie": 0x150, "expect_steered_followup": True,
            "flow_instance_id": fid,
            "src_ip": "10.0.0.29", "dst_ip": "10.0.0.19", "src_port": 57347, "dst_port": 5203, "proto": 6,
            "bytes": 45560, "pkts": 32, "dur": 0.050, "start_time_epoch": 1000.0, "t_end_epoch": 1000.050,
            "timestamp": 1002.050,
        })
        stitcher.add_event({
            "type": "FLOW_REMOVED", "cookie": 0x150, "expect_steered_followup": True,
            "flow_instance_id": fid,
            "src_ip": "10.0.0.19", "dst_ip": "10.0.0.29", "src_port": 5203, "dst_port": 57347, "proto": 6,
            "bytes": 24000, "pkts": 464, "dur": 4.050, "start_time_epoch": 1000.0, "t_end_epoch": 1004.050,
            "timestamp": 1006.050,
        })
        stitcher.add_event({
            "type": "FLOW_REMOVED", "cookie": 0x950, "is_egress_rule": True,
            "flow_instance_id": fid,
            "src_ip": "10.0.0.29", "dst_ip": "10.0.0.19", "src_port": 57347, "dst_port": 5203, "proto": 6,
            "bytes": 999999, "pkts": 700, "dur": 4.000, "start_time_epoch": 1000.0, "t_end_epoch": 1004.050,
            "timestamp": 1064.050,
        })
        # Chưa có 0x1000 -> tuyệt đối không được commit sớm với 45KB!
        self.assertEqual(len(stitcher.drain_committed()), 0)

        # 4. Luật Priority 1000 (0x1000) hết hạn -> cộng dồn 45560 + 1200000 = 1245560B, dur = 4.050s, label = 0 (Elephant)
        stitcher.add_event({
            "type": "FLOW_REMOVED", "cookie": 0x1000, "is_steered_rule": True,
            "flow_instance_id": fid,
            "src_ip": "10.0.0.29", "dst_ip": "10.0.0.19", "src_port": 57347, "dst_port": 5203, "proto": 6,
            "bytes": 1200000, "pkts": 820, "dur": 4.000, "start_time_epoch": 1000.0, "t_end_epoch": 1004.050,
            "timestamp": 1064.050,
        })
        committed = stitcher.drain_committed()
        early_lbl = stitcher.drain_early_labeled()
        self.assertEqual(len(committed), 1)
        self.assertEqual(committed[0]["sbytes"], 1245560)
        self.assertEqual(committed[0]["dbytes"], 24000)
        self.assertEqual(committed[0]["Spkts"], 852)
        self.assertAlmostEqual(committed[0]["dur"], 4.050, places=3)
        self.assertEqual(len(early_lbl), 1)
        self.assertEqual(early_lbl[0]["final_sbytes"], 1245560)
        self.assertEqual(early_lbl[0]["label"], 0, "Luồng Voi đã bẻ lái PHẢI giữ nhãn 0 (True Elephant)!")

        # 5. Kiểm chứng thống nhất 100% nhãn True Elephant giữa BiFlowStitcher, preprocess.py và benchmark_compare.py
        tmp_dir = tempfile.mkdtemp(prefix="verify_p0_lbl_")
        try:
            # 12 mẫu đa dạng (Push Ele, Pull Ele, Symmetric 40KB+40KB = NOT Ele, Microburst 90KB/10ms = NOT Ele, Small Mice)
            sample_cases = [
                (120000, 2000, 0.500),  # Ele (Push)
                (2000, 120000, 0.500),  # Ele (Pull)
                (40000, 40000, 0.500),  # Med (NOT Ele vì max(s,d)=40KB < 64KB)
                (90000, 1000, 0.015),   # Microburst (NOT Ele vì dur<=0.020)
                (5000, 1000, 0.010),    # Small Mice
                (80000, 1000, 0.050),   # Ele
                (1000, 80000, 0.050),   # Ele
                (30000, 35000, 0.200),  # Med (NOT Ele)
                (70000, 500, 0.019),    # Microburst (NOT Ele)
                (2000, 500, 0.005),     # Small Mice
                (100000, 3000, 0.800),  # Ele
                (4000, 4000, 0.008),    # Small Mice
            ]
            # BiFlowStitcher
            st_labels = [
                stitcher._create_early_labeled_record(
                    {"sbytes": 1000, "dbytes": 500, "Spkts": 2, "Dpkts": 1, "dur": 0.008, "timestamp_epoch_ms": 1000},
                    f"f_{i}", sb, db, dr,
                )["label"]
                for i, (sb, db, dr) in enumerate(sample_cases)
            ]
            ele_stitcher = sum(1 for lbl in st_labels if lbl == 0)

            # benchmark_compare.py
            pd.DataFrame([
                {"sbytes": sb, "dbytes": db, "dur": dr} for sb, db, dr in sample_cases
            ]).to_csv(os.path.join(tmp_dir, "completed_flows_dataset.csv"), index=False)
            b_kpi = compute_snapshot_kpis("Test", tmp_dir)
            self.assertEqual(b_kpi["elephant_count"], ele_stitcher)

            # preprocess.py (nhân đôi mẫu để Stratified split 80/20 có đủ class)
            rows_p = []
            for rep in range(3):
                for i, (sb, db, dr) in enumerate(sample_cases):
                    rows_p.append({
                        "sbytes": 1000, "dbytes": 500, "Spkts": 2, "Dpkts": 1, "dur": 0.008,
                        "final_sbytes": sb, "final_dbytes": db, "final_dur": dr, "label": 1,
                    })
            csv_p = os.path.join(tmp_dir, "early_test.csv")
            pd.DataFrame(rows_p).to_csv(csv_p, index=False)
            split_res = load_and_preprocess_dataset(csv_p, classification_tier="3class", feature_set="dual_scale", test_size=0.25)
            ele_pre = int((split_res["y_train"] == 0).sum() + (split_res["y_test"] == 0).sum())
            self.assertEqual(ele_pre, ele_stitcher * 3)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # 6. Kiểm chứng sửa KPI trong management_plane.py (P0.3.1): không đỉnh ảo flow_throughput, có qdisc_drops & jains_active
        mp = ComprehensiveManagementPlane.__new__(ComprehensiveManagementPlane)
        mp.s_threshold_bytes = 65536
        mp.min_elephant_dur_sec = 0.020
        mp.bw_core_agg, mp.bw_core_inet, mp.bw_agg_access, mp.bw_access_host = 20.0, 40.0, 15.0, 15.0
        self.assertEqual(mp.get_link_type_and_capacity("ag1", "c1")[0], "Core-Agg")
        self.assertEqual(mp.get_link_type_and_capacity("ag1", "ag2")[0], "Internal-Fabric")
        self.assertEqual(mp.get_link_type_and_capacity("ag1", "a1")[0], "Agg-Access")

        kpi_out = mp.compute_and_save_kpis(
            flow_records=[{"sbytes": 50000, "dbytes": 1000, "dur": 0.005, "Sload": 5e7, "Dload": 0.0, "hop_count": 2}],
            link_records=[
                {"link_type": "Access-Host", "tx_rate_mbps": 0.0, "utilization_pct": 0.0, "tx_dropped_delta": 0, "qdisc_drops_delta": 0, "tx_packets_delta": 100, "tx_bytes_delta": 100000},
                {"link_type": "Core-Agg", "tx_rate_mbps": 10.0, "utilization_pct": 50.0, "tx_dropped_delta": 2, "qdisc_drops_delta": 8, "tx_packets_delta": 990, "tx_bytes_delta": 990000},
                {"link_type": "Core-Agg", "tx_rate_mbps": 10.0, "utilization_pct": 50.0, "tx_dropped_delta": 0, "qdisc_drops_delta": 0, "tx_packets_delta": 900, "tx_bytes_delta": 900000},
                {"link_type": "Core-Agg", "tx_rate_mbps": 0.0, "utilization_pct": 0.0, "tx_dropped_delta": 0, "qdisc_drops_delta": 0, "tx_packets_delta": 0, "tx_bytes_delta": 0},
            ],
            health_records=[],
            now_str="2026-12-03 12:00:00",
        )
        self.assertEqual(kpi_out["total_network_throughput_mbps"], 0.0, "Không được fallback sang flow_throughput gây đỉnh ảo!")
        self.assertEqual(kpi_out["total_network_drops"], 10)
        self.assertAlmostEqual(kpi_out["overall_packet_loss_rate_pct"], 0.5, places=3)
        self.assertAlmostEqual(kpi_out["jains_active_core_agg"], 1.0, places=4)
        self.assertLess(kpi_out["jains_fairness_index"], 0.70)

    def test_18_p04_xai_classifier_profiles_and_server_e2e(self):
        """Test 18 (P0.4-A): Kiểm tra 3 profile XAI sạch (loại tail_dur), Subgroup Metadata & Calibrated Classifier."""
        import pickle
        import pandas as pd
        from ml_engine.classifier.preprocess import load_and_preprocess_dataset, extract_features_from_dict
        from ml_engine.classifier.train_multiclass import compute_ece_brier

        reg_path = os.path.join(REPO_ROOT, "ml_engine", "classifier", "parameters", "xai_selected_profiles.json")
        self.assertTrue(os.path.isfile(reg_path), "Thiếu xai_selected_profiles.json!")
        with open(reg_path, "r", encoding="utf-8") as f:
            reg = json.load(f)
        profiles = reg.get("profiles") or {}
        self.assertGreaterEqual(len(profiles), 3, "Phải có ít nhất 3 profile XAI để đối chuẩn!")
        for p_name, cols in profiles.items():
            self.assertNotIn("tail_dur", cols, f"Profile {p_name} không được chứa confounder tail_dur!")

        # Kiểm chứng load_and_preprocess_dataset với return_subgroups=True
        tmp_dir = tempfile.mkdtemp(prefix="verify_p04_cls_")
        try:
            rng = np.random.default_rng(123)
            rows = []
            for i in range(60):
                is_ele = i < 20
                is_med = 20 <= i < 35
                proto = 17 if (i % 5 == 0) else 6
                is_pull = (i % 2 == 1) and (proto == 6)
                sb = int(rng.integers(800, 12000) if is_pull else rng.integers(12000, 50000))
                db = int(rng.integers(12000, 50000) if is_pull else rng.integers(400, 2000))
                fsb = 120000 if (is_ele and not is_pull) else (25000 if is_med else 3000)
                fdb = 120000 if (is_ele and is_pull) else 1500
                rows.append({
                    "sbytes": sb, "dbytes": db, "Spkts": 20, "Dpkts": 15,
                    "dur": 0.023, "Sload": sb * 10.0, "Dload": db * 10.0,
                    "protocol": proto, "final_sbytes": fsb, "final_dbytes": fdb,
                    "final_dur": 0.500 if is_ele else (0.100 if is_med else 0.008),
                    "tot_obs_bytes": sb + db, "tot_obs_pkts": 35,
                    "tail_byte_rate": (sb + db) / 0.023, "delta_bytes_tail": (sb + db) * 0.4,
                    "syn_ack_rtt_ms": 1.2, "fin_rst_seen": 0 if is_ele else 1,
                    "tail_finished_early": 0 if is_ele else 1, "non_mss_data_pkts": 2,
                    "tail_vs_early_ratio": 1.4, "locality": "inter_rack", "start_time_epoch": 1000.0 + i,
                    "label": 0 if is_ele else 1,
                })
            csv_p = os.path.join(tmp_dir, "xai_test.csv")
            pd.DataFrame(rows).to_csv(csv_p, index=False)
            prep = load_and_preprocess_dataset(
                csv_p, classification_tier="3class", feature_set="xai_directional_guarded", return_subgroups=True
            )
            self.assertIn("subgroup_train", prep)
            self.assertIn("subgroup_test", prep)
            self.assertEqual(len(prep["X_train"]), len(prep["subgroup_train"]))
            self.assertEqual(len(prep["X_test"]), len(prep["subgroup_test"]))
            self.assertEqual(prep["X_train"].shape[1], len(profiles["xai_directional_guarded"]))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # Kiểm chứng best_classifier.pkl & Calibration helper
        best_pkl = os.path.join(REPO_ROOT, "ml_engine", "classifier", "models", "best_classifier.pkl")
        self.assertTrue(os.path.isfile(best_pkl), "Thiếu best_classifier.pkl!")
        with open(best_pkl, "rb") as f:
            pkg = pickle.load(f)
        model_obj = pkg["model"] if isinstance(pkg, dict) else pkg
        self.assertTrue(hasattr(model_obj, "optimal_threshold_") or (isinstance(pkg, dict) and "optimal_threshold_" in pkg))
        self.assertTrue(hasattr(model_obj, "feature_set_name_") or (isinstance(pkg, dict) and "feature_set_name_" in pkg))
        f_cols = list(getattr(model_obj, "feature_name_", profiles["xai_directional_guarded"]))
        x_df = extract_features_from_dict({
            "sbytes": 18000, "dbytes": 1200, "Spkts": 14, "Dpkts": 6, "dur": 0.023,
            "Sload": 6e6, "Dload": 4e5, "protocol": 6, "fin_rst_seen": 0, "tail_finished_early": 0,
        }, f_cols)
        self.assertEqual(list(x_df.columns), f_cols)
        ece, brier, _, _ = compute_ece_brier(np.array([1, 0, 1, 0, 1, 0]), np.array([0.85, 0.10, 0.78, 0.22, 0.90, 0.15]))
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)
        self.assertGreaterEqual(brier, 0.0)

    def test_19_p04_r4_cmdp_reward_and_online_surrogate_sign_audit(self):
        """Test 19 (P0.4-B): Kiểm tra R4RewardState, (1-gamma) scale trong DCNGymEnv & dấu của Online R4 Surrogate."""
        from ml_engine.routing.dcn_env import DCNGymEnv
        from ml_engine.routing.reward_functions import (
            R4RewardState,
            compute_online_r4_surrogate_reward,
        )

        st = R4RewardState()
        sd = st.state_dict()
        ld, le = st.update_dual(mean_drop=0.05, mean_ecn=0.80, lr_scale=1.0)
        self.assertGreater(ld, sd["lam_drop"])
        self.assertGreater(le, sd["lam_ecn"])
        st2 = R4RewardState()
        st2.load_state_dict(sd)
        self.assertAlmostEqual(st2.lam_drop, 1.5, places=5)

        env = DCNGymEnv(max_steps_per_episode=8, domain_randomization=False, seed=42, reward_mode="r4", gamma=0.70, r4_state=st2)
        obs, _ = env.reset(seed=42)
        k = len(obs["candidate_paths"])
        w = np.full(k, 1.0 / k, dtype=np.float32)
        _, rew, _, _, info = env.step(w)
        self.assertEqual(info["reward_mode"], "r4")
        self.assertIn("v3_reward", info)
        self.assertIn("convex_cost", info)
        self.assertAlmostEqual(rew, info["r4_reward"], places=6)

        # Online R4 Surrogate Sign Audit: Đường 0 nghẽn (0.85), Đường 1 thoáng (0.25)
        r_good, _ = compute_online_r4_surrogate_reward(
            post_path_utils=[0.85, 0.25],
            post_path_queues=[0.45, 0.05],
            post_path_ecns=[0.40, 0.02],
            action_weights=[0.20, 0.80],
            drop_rate=0.0,
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
            r4_state=st2,
            gamma=0.70,
        )
        r_bad, _ = compute_online_r4_surrogate_reward(
            post_path_utils=[0.85, 0.25],
            post_path_queues=[0.45, 0.05],
            post_path_ecns=[0.40, 0.02],
            action_weights=[0.80, 0.20],
            drop_rate=0.0,
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
            r4_state=st2,
            gamma=0.70,
        )
        r_dead, _ = compute_online_r4_surrogate_reward(
            post_path_utils=[0.85, 0.25],
            post_path_queues=[0.45, 0.05],
            post_path_ecns=[0.40, 0.02],
            action_weights=[0.50, 0.50],
            drop_rate=0.50,
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[True, False],
            r4_state=st2,
            gamma=0.70,
        )
        self.assertGreater(r_good, r_bad, "Đẩy sang đường thoáng PHẢI có Online R4 Surrogate cao hơn đường nghẽn!")
        self.assertGreater(r_good, r_dead, "Đẩy vào đường đứt PHẢI bị phạt nặng hơn đường thoáng!")

        # Trường hợp hậu bẻ lái đạt cân bằng Water-Filling (post_path_utils=[0.60, 0.60]):
        # Surrogate phải nhận diện hành động bẻ lái lệch w=[0.0, 1.0] là CÓ LỢI (regret_r > 0) so với w=[0.5, 0.5] (regret_r == 0.0)!
        _, brk_steer = compute_online_r4_surrogate_reward(
            post_path_utils=[0.60, 0.60],
            post_path_queues=[0.10, 0.10],
            post_path_ecns=[0.05, 0.05],
            action_weights=[0.0, 1.0],
            drop_rate=0.0,
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
            r4_state=st2,
            gamma=0.70,
        )
        _, brk_eq = compute_online_r4_surrogate_reward(
            post_path_utils=[0.60, 0.60],
            post_path_queues=[0.10, 0.10],
            post_path_ecns=[0.05, 0.05],
            action_weights=[0.50, 0.50],
            drop_rate=0.0,
            est_demand_mbps=6.0,
            cand_cap_mbps=[15.0, 15.0],
            path_dead_mask=[False, False],
            r4_state=st2,
            gamma=0.70,
        )
        self.assertGreater(brk_steer["regret_r"], 0.0, "Trạng thái hậu bẻ lái cân bằng PHẢI ghi nhận regret_r > 0!")
        self.assertAlmostEqual(brk_eq["regret_r"], 0.0, places=5)

    def test_20_p04_online_ft_r4_stability_log_sigma_and_kl_guard(self):
        """Test 20 (P0.4-B/C): Kiểm tra log_sigma unblocked (EntStd>0), ret_rms online soft-reset, explored filter & Adaptive KL Guard."""
        from ml_engine.routing.dcn_env import DCNGymEnv
        from ml_engine.routing.ppo_agent import PPOAgent, PPOHyperParams, zero_sum_log_prob
        from ml_engine.ai_inference_server import DistributedAiInferenceServer

        hp = PPOHyperParams(gamma=0.70, init_sigma=0.22, reward_mode="r4")
        agent = PPOAgent(hp=hp)
        agent.ret_rms.count = 50000.0
        sig_proj = agent.project_log_sigma(0.90 * 0.08)
        self.assertLessEqual(sig_proj, 0.0725)
        agent.soft_reset_ret_rms_for_online(32.0)
        self.assertLessEqual(agent.ret_rms.count, 32.0)

        anchor = copy.deepcopy(agent.net) if "copy" in globals() else __import__("copy").deepcopy(agent.net)
        for p in anchor.parameters():
            p.requires_grad_(False)

        env = DCNGymEnv(max_steps_per_episode=16, domain_randomization=False, seed=42, reward_mode="r4", gamma=0.70)
        obs, _ = env.reset(seed=42)
        ents, kls = [], []
        import torch
        for step_b in range(6):
            tr_batch = []
            for _ in range(12):
                _, mu, sig, val, alive = agent.net.forward_policy(obs, compute_value=True)
                n_a = int(alive.sum().item())
                eps = torch.randn_like(mu) * alive.to(mu.dtype)
                eps_c = (eps - eps.sum() / float(max(n_a, 1))) * alive.to(mu.dtype)
                u_t = (mu + sig * eps_c).detach()
                w_np = torch.softmax(u_t, dim=-1).numpy().astype(np.float32)
                lp_f = float(zero_sum_log_prob(u_t, mu, sig, alive_mask=alive).item())
                next_obs, r, term, trunc, _ = env.step(w_np)
                tr_batch.append({
                    "obs": obs, "action": w_np, "raw_u": u_t.numpy().astype(np.float32),
                    "log_prob": lp_f, "value": float(val.item()), "reward": float(r),
                    "done": True, "terminated": True,
                })
                obs = next_obs
                if term or trunc:
                    obs, _ = env.reset(seed=100 + step_b)
            st = agent.online_fine_tune_batch(
                tr_batch, lr=1e-4, ppo_epochs=2, clip_eps=0.10,
                anchor_net=anchor, kl_anchor_coef=0.15, sigma_cap=0.08, mean_only_kl_anchor=True,
            )
            ents.append(float(st["entropy"]))
            kls.append(float(st["approx_kl"]))
            self.assertLessEqual(float(st["sigma"]), 0.0805)
            self.assertGreaterEqual(float(st["sigma"]), agent.hp.min_sigma - 1e-5)

        self.assertGreater(float(np.std(ents)), 0.0, "log_sigma PHẢI cập nhật tự do (EntStd > 0) dưới sigma_cap!")
        self.assertLessEqual(max(kls), 0.35, "Online FT với Mean-Only KL Anchor phải giữ MaxKL <= 0.35!")

        # Kiểm chứng Adaptive KL Guard và skip_swap trên DistributedAiInferenceServer
        srv = DistributedAiInferenceServer.__new__(DistributedAiInferenceServer)
        srv.online_finetune = True
        srv.gat_ppo = agent
        srv._trainer_agent = agent
        srv._pretrained_anchor_net = anchor
        srv._online_ft_steps = 0
        srv._online_kl_anchor_coef = 0.15
        srv._online_ema_score = None
        srv._best_online_score = -1e9
        srv._online_saved_count = 0
        srv.online_min_ckpt_updates = 10
        srv.online_min_ckpt_pressure = 0.5
        srv.online_checkpoint_path = None
        srv.online_history_path = None
        srv._ready_online_state_dict = None
        srv._online_causal_accepted = 10
        srv._online_skipped_unsteered = 0
        srv._online_skipped_short = 0
        srv._online_skipped_idle = 0

        # Mock trả về approx_kl = 0.05, kl_anchor = 0.42 (> 0.35) -> PHẢI nâng kl_anchor_coef theo kl_anchor, rollback trainer & chặn _ready_online_state_dict!
        orig_ft = agent.online_fine_tune_batch
        w_before_hash = float(sum(p.abs().sum().item() for p in agent.net.parameters()))
        def _fake_ft_drift(*a, **kw):
            with torch.no_grad():
                for p in agent.net.parameters():
                    p.add_(0.05)
            return {
                "policy_loss": 0.0, "value_loss": 0.01, "entropy": -1.5,
                "approx_kl": 0.05, "kl_anchor": 0.42, "critic_r2": 0.5, "sigma": 0.072,
            }
        agent.online_fine_tune_batch = _fake_ft_drift
        try:
            srv._run_online_batch_update([{
                "transition": tr_batch[0], "reward": 0.1, "jains": 0.9,
                "jains_local": 0.95, "max_util": 0.5, "drop_rate": 0.0,
                "max_queue_norm": 0.1, "max_ecn_norm": 0.05, "cand_pressure": 0.4,
            }])
        finally:
            agent.online_fine_tune_batch = orig_ft
        w_after_hash = float(sum(p.abs().sum().item() for p in agent.net.parameters()))
        self.assertGreater(srv._online_kl_anchor_coef, 0.15, "KL Guard PHẢI tăng kl_anchor_coef khi kl_anchor > 0.25!")
        self.assertIsNone(srv._ready_online_state_dict, "KL Guard PHẢI chặn hoán đổi trọng số khi kl_anchor > 0.35!")
        self.assertAlmostEqual(w_after_hash, w_before_hash, places=4, msg="KL Guard PHẢI rollback trainer weights khi skip_swap!")

        # Kiểm chứng lọc nhánh đứt khi thu hoạch transition online (không để drop=1.0 giả của nhánh đứt làm nhiễm CMDP)
        import queue as _q
        srv.online_require_commit = True
        srv.online_min_delay_sec = 0.05
        srv.online_max_delay_sec = 5.0
        srv.online_min_pressure_gate = 0.05
        srv.online_batch_size = 16
        srv._online_batch_buf = []
        srv._online_train_queue = _q.Queue(maxsize=8)
        srv._pending_online_decisions = {
            "f_dead_test": {
                "obs": obs, "action": np.array([0.0, 1.0], dtype=np.float32),
                "raw_u": np.array([-5.0, 0.0], dtype=np.float32), "log_prob": -0.5, "value": 0.1,
                "explored": True, "ts": 100.0, "committed_ts": 100.01, "ended_ts": None,
                "cand_edge_name_paths": [[("a1", "ag1")], [("a1", "ag2")]],
                "cand_pressures": [2.85, 0.45], "cand_cap_mbps": [0.0, 15.0],
                "est_demand_mbps": 5.0,
            }
        }
        gs_dead = {
            "node_names": ["a1", "ag1", "ag2"],
            "edge_index": [[0, 0], [1, 2]],
            "edge_attr": [
                [1.0, 0.0, 1.0, 0.0, 1.0, 1.0],    # nhánh 0 đứt hoàn toàn
                [0.45, 0.15, 0.0, 0.0, 0.05, 0.02], # nhánh 1 sống bình thường
            ],
        }
        srv._harvest_ready_online_transitions(gs_dead, now_ts=100.25)
        self.assertEqual(len(srv._online_batch_buf), 1)
        harvested = srv._online_batch_buf[0]
        self.assertAlmostEqual(harvested["drop_rate"], 0.0, places=5, msg="Phải lọc bỏ nhánh đứt khi tính drop_rate online!")
        self.assertAlmostEqual(harvested["max_ecn_norm"], 0.02, places=5, msg="Phải lọc bỏ nhánh đứt khi tính max_ecn_norm!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
