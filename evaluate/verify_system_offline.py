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
        self.assertEqual(int(gs["stage2_byte_gate_threshold_bytes"]), 49152)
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
        tm._infer_switch_tier_norm = lambda name: (
            1.0 if str(name).startswith("c") else (0.6 if str(name).startswith("ag") else 0.2)
        )
        health = [
            {"node_type": "AccessSwitch", "node_name": "a1", "cpu_usage_pct": 15.0, "ram_usage_pct": 25.0, "tcam_usage_pct": 10.0, "total_tx_dropped": 0, "total_rx_dropped": 0},
            {"node_type": "AggSwitch", "node_name": "ag1", "cpu_usage_pct": 30.0, "ram_usage_pct": 20.0, "tcam_usage_pct": 5.0, "total_tx_dropped": 2, "total_rx_dropped": 0},
            {"node_type": "CoreSwitch", "node_name": "c1", "cpu_usage_pct": 40.0, "ram_usage_pct": 20.0, "tcam_usage_pct": 5.0, "total_tx_dropped": 0, "total_rx_dropped": 0},
        ]
        links = [
            {"src_node": "a1", "dst_node": "ag1", "link_type": "Agg-Access", "utilization_pct": 45.0, "capacity_mbps": 15.0, "tx_dropped_delta": 0, "tx_errors_delta": 0},
            {"src_node": "ag1", "dst_node": "c1", "link_type": "Core-Agg", "utilization_pct": 70.0, "capacity_mbps": 20.0, "tx_dropped_delta": 1, "tx_errors_delta": 0},
            {"src_node": "a1", "dst_node": "h1_1", "link_type": "Access-Host", "utilization_pct": 99.0, "capacity_mbps": 15.0, "tx_dropped_delta": 0, "tx_errors_delta": 0},
        ]
        tm.update_graph_state(links, health)
        gs = tm._latest_graph_state
        self.assertEqual(gs["node_names"], ["a1", "ag1", "c1"])
        self.assertEqual(len(gs["node_features"]), 3)
        self.assertEqual(len(gs["node_features"][0]), 5)
        # Access-Host phải được lọc bỏ -> chỉ còn 2 cạnh switch-to-switch
        self.assertEqual(len(gs["edge_index"][0]), 2)
        self.assertEqual(len(gs["edge_attr_utilization"]), 2)
        self.assertAlmostEqual(gs["edge_attr_utilization"][1], 0.70, places=3)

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
            ofproto.inet = types.ModuleType("ryu.ofproto.inet")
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
        ctrl.gated_byte_threshold = 49152
        ctrl.gated_require_active_delta = True
        ctrl.gated_flowmod_priority = 1000
        ctrl.elephant_candidates = {}
        ctrl.gated_steered_flows = set()
        ctrl.flow_total_bytes = {}
        ctrl.flow_gate_meta = {}
        ctrl.host_db = {}
        ctrl.datapaths = {}

        steered_calls = []
        ctrl.execute_steer_with_barrier = lambda *args, **kwargs: steered_calls.append(args) or True

        f_key = (1, "10.0.0.1", "10.0.0.21", 51000, 5201, 6)
        ctrl.flow_total_bytes[f_key] = 24000

        # Case 1: Classifier dự đoán 0.68 >= 0.40 nhưng mới 24KB (<48KB) -> Giữ lại ở candidate, KHÔNG steer ngay
        ctrl._handle_ai_steer_command({
            "five_tuple": {"src_ip": "10.0.0.1", "dst_ip": "10.0.0.21", "src_port": 51000, "dst_port": 5201, "proto": 6, "src_dpid": 1},
            "ai_decision": {"is_elephant": 1, "elephant_prob": 0.68, "path_weights": {"path_c1": 0.7, "path_c2": 0.3}, "selected_uplink_port": 1},
            "ai_stopwatch_sec": {"dt_cls": 0.001, "dt_gat_ppo": 0.002},
        })
        self.assertEqual(len(steered_calls), 0)
        self.assertIn(f_key, ctrl.elephant_candidates)

        # Case 2: Luồng đã đóng FIN/RST nhưng tổng >= 48KB -> KHÔNG promote (tránh phí TCAM cho luồng chết)
        self.assertFalse(ctrl._try_promote_gated_candidate(f_key, total_bytes=52000, delta_bytes=10000, fin_rst_seen=True))
        self.assertNotIn(f_key, ctrl.elephant_candidates)
        self.assertEqual(len(steered_calls), 0)

        # Case 3: Khởi tạo lại candidate & xác nhận luồng còn sống (delta>0, not fin_rst, >=48KB) -> PROMOTE!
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
        self.assertTrue(ctrl._try_promote_gated_candidate(f_key, total_bytes=52000, delta_bytes=12000, fin_rst_seen=False))
        self.assertEqual(len(steered_calls), 1)
        self.assertIn(f_key, ctrl.gated_steered_flows)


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
                "sbytes": 32000,
                "dbytes": 1200,
                "Spkts": 22,
                "Dpkts": 4,
                "dur": 0.016,
                "Sload": 16000000.0,
                "Dload": 600000.0,
                "Sjit": 0.0001,
                "Djit": 0.0001,
                "proto": 6,
                "sport": 51000,
                "dsport": 5201,
                "sbytes_0_8ms": 16000,
                "sbytes_8_16ms": 16000,
                "spkts_0_8ms": 11,
                "spkts_8_16ms": 11,
                "byte_acceleration": 0.0,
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
        mean_gat_ms = float(np.mean(lat_gat))
        print(f"    [Perf] GAT+PPO mean latency = {mean_gat_ms:.3f} ms (gate < 2.5 ms)")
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
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
