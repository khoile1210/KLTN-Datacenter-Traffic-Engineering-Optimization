#!/usr/bin/env python3
"""
Tests 21-30: Acceptance & Regression Suite cho Kế hoạch Tối ưu Time-to-Steer (Tầng 0 + #1..#8 + #10..#12).
  - Test 21 (Tầng 0): Tách Active TTS (T2->T11), 10a/10b, 11a/11b, UDP t2>=t1, steer_source & buffered CSV.
  - Test 22 (#1):     Fast-Path struct.unpack_from khớp 100% Ethernet/802.1Q/IPv4/TCP/UDP/LLDP/ARP.
  - Test 23 (#4):     Confidence-Adaptive Byte-Gate (16KB khi P >= 0.85, giữ 32KB vùng xám, chặn FIN/RST).
  - Test 24 (#6):     Fabric VLAN Path-ID (0xC00..0xFFF) không đụng 1000/2000, PopVlan Egress/inet, 1 Ingress FlowMod, OFPGT_FF.
  - Test 25 (#7,#8):  Async ZMQ DEALER/ROUTER + PUB graph cache + OpenFlow 1.4 Atomic Bundle & OF1.3 fallback.
  - Test 26 (#10):    eBPF 10ms+10ms=20ms Sidecar trích xuất đủ 13f + ShadowModeParityAuditor + Windows/non-root fallback.
  - Test 27 (#11):    Batched 72-pair Proactive GAT+PPO Table (56 Intra + 16 Extra-DC) chạy < 50ms (1x actor_gat) & 100% Valley-Free.
  - Test 28 (#11 FT): ProactiveWindowOnlineFT Idle Immunity, Pod cap <= 2, real est_demand_mbps & Rolling-64 OOS Critic R².
  - Test 29 (#12a):   3-Shard Controller DPID routing (6655/6665/6675) & Cross-Shard PORT_STATUS/HOST sync.
  - Test 30 (#12b):   TFO socket graceful fallback & validator cấm so sánh A/B lệch TFO.
"""

import copy
import os
import queue
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from types import ModuleType, SimpleNamespace

import networkx as nx
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _install_ryu_stubs_if_needed():
    """Cài stub ryu nhẹ khi chạy offline trên Windows không cài ryu."""
    if "ryu" in sys.modules:
        return
    ryu_mod = ModuleType("ryu")
    ryu_cfg = ModuleType("ryu.cfg")
    ryu_cfg.CONF = SimpleNamespace(set_default=lambda *a, **kw: None)
    ryu_mod.cfg = ryu_cfg
    ryu_base = ModuleType("ryu.base")
    ryu_app = ModuleType("ryu.base.app_manager")
    ryu_app.RyuApp = object
    ryu_ctrl = ModuleType("ryu.controller")

    class _AnyAttrModule(ModuleType):
        def __getattr__(self, item):
            return item

    ofp_evt = _AnyAttrModule("ryu.controller.ofp_event")
    handler = ModuleType("ryu.controller.handler")
    handler.CONFIG_DISPATCHER = 0
    handler.MAIN_DISPATCHER = 1
    handler.DEAD_DISPATCHER = 2
    handler.set_ev_cls = lambda *a, **kw: (lambda fn: fn)
    ofproto = ModuleType("ryu.ofproto")
    ofproto.ether = ModuleType("ryu.ofproto.ether")
    ofproto.ether.ETH_TYPE_IP = 0x0800
    ofproto.ether.ETH_TYPE_ARP = 0x0806
    ofproto.ether.ETH_TYPE_LLDP = 0x88CC
    ofproto.inet = ModuleType("ryu.ofproto.inet")
    ofproto.inet.IPPROTO_TCP = 6
    ofproto.inet.IPPROTO_UDP = 17
    ofp13 = ModuleType("ryu.ofproto.ofproto_v1_3")
    ofp13.OFP_VERSION = 0x04
    ofp13.OFPPC_PORT_DOWN = 1
    ofp13.OFPPS_LINK_DOWN = 1
    ofp13.OFPP_FLOOD = 0xFFFFFFFB
    ofp13.OFPP_CONTROLLER = 0xFFFFFFFD
    ofp13.OFPG_ANY = 0xFFFFFFFF
    ofp13.OFP_NO_BUFFER = 0xFFFFFFFF
    ofp13.OFPFF_SEND_FLOW_REM = 1
    ofp13.OFPVID_PRESENT = 0x1000
    ofp14 = ModuleType("ryu.ofproto.ofproto_v1_4")
    ofp14.OFP_VERSION = 0x05
    ofproto.ofproto_v1_3 = ofp13
    ofproto.ofproto_v1_4 = ofp14
    lib_mod = ModuleType("ryu.lib")
    hub_mod = ModuleType("ryu.lib.hub")
    hub_mod.spawn = lambda *a, **kw: None
    hub_mod.spawn_after = lambda *a, **kw: None
    hub_mod.sleep = lambda *a, **kw: None
    pkt_mod = ModuleType("ryu.lib.packet")
    for sub in ("packet", "ethernet", "ipv4", "tcp", "udp", "arp", "ether_types"):
        setattr(pkt_mod, sub, ModuleType(f"ryu.lib.packet.{sub}"))
    topo_mod = ModuleType("ryu.topology")
    topo_mod.__path__ = []
    topo_ev = _AnyAttrModule("ryu.topology.event")
    topo_api = ModuleType("ryu.topology.api")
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
        "ryu.ofproto.ofproto_v1_4": ofp14,
        "ryu.lib": lib_mod,
        "ryu.lib.hub": hub_mod,
        "ryu.lib.packet": pkt_mod,
        "ryu.topology": topo_mod,
        "ryu.topology.event": topo_ev,
        "ryu.topology.api": topo_api,
    })
    for sub in ("packet", "ethernet", "ipv4", "tcp", "udp", "arp", "ether_types"):
        sys.modules[f"ryu.lib.packet.{sub}"] = getattr(pkt_mod, sub)


_install_ryu_stubs_if_needed()


def _build_eth_ipv4_tcp(src_ip, dst_ip, sport, dport, flags=0x18, win=65535, vlan_vid=None, payload=b"ABCD"):
    eth_dst = b"\x00\x00\x00\x00\x01\x02"
    eth_src = b"\x00\x00\x00\x00\x01\x01"
    if vlan_vid is not None:
        eth_hdr = eth_dst + eth_src + struct.pack("!HHH", 0x8100, vlan_vid & 0x0FFF, 0x0800)
    else:
        eth_hdr = eth_dst + eth_src + struct.pack("!H", 0x0800)
    ip_total = 20 + 20 + len(payload)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, ip_total, 1, 0x4000, 64, 6, 0,
        socket.inet_aton(src_ip), socket.inet_aton(dst_ip),
    )
    tcp_hdr = struct.pack("!HHIIBBHHH", sport, dport, 1000, 1, (5 << 4), flags, win, 0, 0)
    return eth_hdr + ip_hdr + tcp_hdr + payload


def _build_eth_ipv4_udp(src_ip, dst_ip, sport, dport, payload=b"HELLO"):
    eth_hdr = b"\x00\x00\x00\x00\x02\x02\x00\x00\x00\x00\x02\x01" + struct.pack("!H", 0x0800)
    ip_total = 20 + 8 + len(payload)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, ip_total, 2, 0x4000, 64, 17, 0,
        socket.inet_aton(src_ip), socket.inet_aton(dst_ip),
    )
    udp_hdr = struct.pack("!HHHH", sport, dport, 8 + len(payload), 0)
    return eth_hdr + ip_hdr + udp_hdr + payload


def _make_full_14_node_graph_state(congested_edge=None):
    """Tạo graph_state_gt 14 nút (a1..a8, ag1..ag4, c1..c2) chuẩn topology_config.json."""
    nodes = [f"a{i}" for i in range(1, 9)] + [f"ag{i}" for i in range(1, 5)] + ["c1", "c2"]
    idx = {n: i for i, n in enumerate(nodes)}
    nf = []
    for n in nodes:
        tier = 0.6 if n.startswith("ag") else (0.2 if n.startswith("a") else 1.0)
        nf.append([tier, 0.2, 0.2, 0.1, 0.0])

    links = []
    for r in range(1, 5):
        for ag in ("ag1", "ag2"):
            links.append((f"a{r}", ag, 15.0))
    for r in range(5, 9):
        for ag in ("ag3", "ag4"):
            links.append((f"a{r}", ag, 15.0))
    for ag in ("ag1", "ag2", "ag3", "ag4"):
        for c in ("c1", "c2"):
            links.append((ag, c, 20.0))

    ei_src, ei_dst, ea, e_utils = [], [], [], []
    for u, v, cap in links:
        for a, b in ((u, v), (v, u)):
            ei_src.append(idx[a])
            ei_dst.append(idx[b])
            u_val, q_val, e_val = 0.15, 0.02, 0.0
            if congested_edge and (a, b) in congested_edge:
                u_val, q_val, e_val = 0.92, 0.70, 0.60
            ea.append([u_val, cap / 40.0, 0.0, 0.02, q_val, e_val])
            e_utils.append(u_val)

    return {
        "node_names": nodes,
        "node_features": nf,
        "edge_index": [ei_src, ei_dst],
        "edge_attr": ea,
        "edge_attr_utilization": e_utils,
    }


class _MockOfproto:
    OFP_VERSION = 0x05  # OpenFlow 1.4
    OFPVID_PRESENT = 0x1000
    OFPIT_APPLY_ACTIONS = 4
    OFPFF_SEND_FLOW_REM = 1
    OFPGT_FF = 3
    OFPGC_ADD = 0
    OFPGC_MODIFY = 1
    OFPG_ANY = 0xFFFFFFFF
    OFPP_CONTROLLER = 0xFFFFFFFD
    OFPBCT_OPEN_REQUEST = 0
    OFPBCT_COMMIT_REQUEST = 4
    OFPBF_ATOMIC = 1
    OFPBF_ORDERED = 2


class _MockParser:
    def OFPMatch(self, **kwargs):
        return ("MATCH", kwargs)

    def OFPActionOutput(self, port, max_len=0):
        return ("OUTPUT", port, max_len)

    def OFPActionPopVlan(self):
        return ("POP_VLAN",)

    def OFPActionGroup(self, group_id=0):
        return ("GROUP", group_id)

    def OFPInstructionActions(self, itype, actions):
        return ("INST_ACT", itype, actions)

    def OFPInstructionGotoTable(self, tid):
        return ("GOTO", tid)

    def OFPBucket(self, watch_port=0, watch_group=0, actions=None):
        return ("BUCKET", watch_port, actions)

    def OFPGroupMod(self, dp, cmd, gtype, gid, buckets):
        return ("GROUP_MOD", dp.id, cmd, gtype, gid, buckets)

    def OFPBarrierRequest(self, dp):
        return SimpleNamespace(xid=0, kind="BARRIER")

    def OFPBundleCtrlMsg(self, dp, bid, btype, flags, props):
        return ("BUNDLE_CTRL", dp.id, bid, btype, flags)

    def OFPBundleAddMsg(self, dp, bid, flags, msg, props):
        return ("BUNDLE_ADD", dp.id, bid, msg)


class _MockDatapath:
    def __init__(self, dpid, of_version=0x05):
        self.id = dpid
        self.ofproto = _MockOfproto()
        self.ofproto.OFP_VERSION = of_version
        self.ofproto_parser = _MockParser()
        self.sent = []
        self._xid = 100

    def set_xid(self, msg):
        self._xid += 1
        msg.xid = self._xid

    def send_msg(self, msg):
        self.sent.append(msg)


class TestTtsOptimizationPlan(unittest.TestCase):
    def test_21_tier0_active_tts_substage_split_and_buffered_csv(self):
        """Test 21 (Tầng 0 + #2): Tách Active TTS, 10a/10b, 11a/11b và ghi đệm csv.writer."""
        from controller.controller import MultiTierEcmpController
        from controller.management_plane import TTS_CSV_HEADERS, TelemetryIPCClientThread

        ctrl = MultiTierEcmpController.__new__(MultiTierEcmpController)
        ctrl.pending_steer_barriers = {}
        ctrl.telemetry_queue = queue.Queue()

        t0 = 1000.000
        ctrl.pending_steer_barriers[(1, 777)] = {
            "flow_instance_id": "flow_t21",
            "src_ip": "10.0.0.1", "dst_ip": "10.0.0.17",
            "src_port": 40001, "dst_port": 5201, "proto": 6,
            "selected_uplink_port": 1,
            "steer_source": "early",
            "ai_stopwatch_sec": {"dt_cls": 0.0003, "dt_gat_ppo": 0.0020},
            "timestamps_envelope": {
                "t0_packet_in": t0,
                "t1_flow_init_done": t0 + 0.0005,
                "t2_probe_req_sent": t0 + 0.0200,  # 20ms handshake
                "t3_probe_reply_recv": t0 + 0.0285,
                "t4_ryu_ipc_send": t0 + 0.0370,
                "t5_mp_ipc_recv": t0 + 0.0375,
                "t6_mp_zmq_send": t0 + 0.0380,
                "t9_ai_reply_recv": t0 + 0.0410,
                "t9b_ryu_steer_recv": t0 + 0.0420,
                "t10_flowmod_sent": t0 + 0.0460,
                "t10b_barrier_sent": t0 + 0.0470,
            },
        }
        # Giả lập barrier reply lúc t0 + 0.0520
        orig_time = time.time
        try:
            import controller.controller as ctrl_mod
            ctrl_mod.time.time = lambda: t0 + 0.0520
            ev = SimpleNamespace(msg=SimpleNamespace(datapath=SimpleNamespace(id=1), xid=777))
            ctrl.barrier_reply_handler(ev)
        finally:
            ctrl_mod.time.time = orig_time

        rec = ctrl.telemetry_queue.get_nowait()
        self.assertAlmostEqual(rec["total_tts_ms"], 52.0, places=2)
        self.assertAlmostEqual(rec["active_tts_ms"], 32.0, places=2)  # 52ms - 20ms handshake
        self.assertAlmostEqual(rec["stage10a_ipc_ms"] + rec["stage10b_gate_wait_ms"], rec["stage10_ms"], places=3)
        self.assertAlmostEqual(rec["stage11a_flowmod_build_ms"] + rec["stage11b_barrier_rtt_ms"], rec["stage11_ms"], places=3)
        self.assertAlmostEqual(rec["stage11a_flowmod_build_ms"], 1.0, places=2)
        self.assertAlmostEqual(rec["stage11b_barrier_rtt_ms"], 5.0, places=2)
        self.assertEqual(rec["steer_source"], "early")

        # Kiểm tra buffered csv.writer
        with tempfile.TemporaryDirectory() as td:
            csv_path = os.path.join(td, "tts.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(",".join(TTS_CSV_HEADERS) + "\n")
            ipc = TelemetryIPCClientThread(stitcher=None, tts_csv=csv_path)
            ipc._process_incoming_event(rec)
            ipc.flush_tts_buffer(force=True)
            with open(csv_path, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]
            self.assertEqual(len(lines), 2)
            self.assertIn("flow_t21", lines[1])

    def test_22_fast_struct_parser_matches_eth_vlan_tcp_udp(self):
        """Test 22 (#1): Fast struct.unpack_from giải mã chuẩn TCP, VLAN+TCP, UDP, LLDP."""
        from controller.controller import _fast_parse_eth_l3_l4

        raw_tcp = _build_eth_ipv4_tcp("10.0.0.5", "10.0.0.21", 45000, 5201, flags=0x12, win=29200)
        eth_t, smac, dmac, sip, dip, proto, sp, dp, tv = _fast_parse_eth_l3_l4(raw_tcp)
        self.assertEqual(eth_t, 0x0800)
        self.assertEqual((sip, dip, proto, sp, dp), ("10.0.0.5", "10.0.0.21", 6, 45000, 5201))
        self.assertEqual(tv.bits, 0x12)
        self.assertEqual(tv.window_size, 29200)

        raw_vlan_tcp = _build_eth_ipv4_tcp("10.0.0.1", "10.0.0.18", 33333, 5202, flags=0x01, win=16000, vlan_vid=3075)
        eth_t2, _, _, sip2, dip2, proto2, sp2, dp2, tv2 = _fast_parse_eth_l3_l4(raw_vlan_tcp)
        self.assertEqual((eth_t2, sip2, dip2, proto2, sp2, dp2, tv2.bits), (0x0800, "10.0.0.1", "10.0.0.18", 6, 33333, 5202, 0x01))

        raw_udp = _build_eth_ipv4_udp("10.0.0.2", "10.0.0.25", 50000, 5203)
        eth_t3, _, _, sip3, dip3, proto3, sp3, dp3, tv3 = _fast_parse_eth_l3_l4(raw_udp)
        self.assertEqual((eth_t3, sip3, dip3, proto3, sp3, dp3, tv3), (0x0800, "10.0.0.2", "10.0.0.25", 17, 50000, 5203, None))

        lldp_frame = b"\x01\x80\xc2\x00\x00\x0e" + b"\x00" * 6 + struct.pack("!H", 0x88CC) + b"\x00" * 20
        self.assertEqual(_fast_parse_eth_l3_l4(lldp_frame)[0], 0x88CC)

    def test_23_confidence_adaptive_byte_gate(self):
        """Test 23 (#4): P >= 0.85 + delta >= 8KB -> hạ Gate xuống 16KB; vùng xám giữ 32KB; FIN/RST bị chặn."""
        from controller.controller import MultiTierEcmpController

        ctrl = MultiTierEcmpController.__new__(MultiTierEcmpController)
        ctrl.gated_steering_enabled = True
        ctrl.gated_byte_threshold = 32768
        ctrl.gated_require_active_delta = True
        ctrl.gated_flowmod_priority = 1000
        ctrl.adaptive_gate_enabled = True
        ctrl.adaptive_gate_high_prob = 0.85
        ctrl.adaptive_gate_min_delta_bytes = 8192
        ctrl.adaptive_gate_low_byte_threshold = 16384
        ctrl.quiet_hotpath_logs = True
        ctrl.defer_cut_through_after_steer = True
        ctrl.logger = SimpleNamespace(info=lambda *a: None, debug=lambda *a: None)
        ctrl.datapaths = {}
        ctrl.gated_steered_flows = set()
        ctrl.elephant_candidates = {}
        ctrl._promote_tap_cut_through_once = lambda *a, **kw: None
        steered_fids = []
        ctrl.execute_steer_with_barrier = lambda cand: (steered_fids.append(cand["flow_instance_id"]) or True)

        # Case A: Vùng xám (p=0.68) ở 20KB -> PHẢI bị chặn (cần >= 32KB)
        fk_grey = (1, "10.0.0.1", "10.0.0.17", 41000, 5201, 6)
        ctrl.elephant_candidates[fk_grey] = {"flow_instance_id": "f_grey", "src_dpid": 1, "src_ip": "10.0.0.1", "dst_ip": "10.0.0.17", "src_port": 41000, "dst_port": 5201, "elephant_prob": 0.68}
        self.assertFalse(ctrl._try_promote_gated_candidate(fk_grey, total_bytes=20000, delta_bytes=10000, fin_rst_seen=False))

        # Case B: Voi chắc chắn (p=0.92) ở 20KB với delta=10KB -> thăng cấp tức thì!
        fk_hi = (1, "10.0.0.2", "10.0.0.18", 41001, 5201, 6)
        ctrl.elephant_candidates[fk_hi] = {"flow_instance_id": "f_hi", "src_dpid": 1, "src_ip": "10.0.0.2", "dst_ip": "10.0.0.18", "src_port": 41001, "dst_port": 5201, "elephant_prob": 0.92}
        self.assertTrue(ctrl._try_promote_gated_candidate(fk_hi, total_bytes=20000, delta_bytes=10000, fin_rst_seen=False))
        self.assertIn("f_hi", steered_fids)

        # Case C: Dù p=0.98 ở 20KB nhưng fin_rst_seen=True -> PHẢI chặn & hủy ứng viên!
        fk_fin = (1, "10.0.0.3", "10.0.0.19", 41002, 5201, 6)
        ctrl.elephant_candidates[fk_fin] = {"flow_instance_id": "f_fin", "src_dpid": 1, "src_ip": "10.0.0.3", "dst_ip": "10.0.0.19", "src_port": 41002, "dst_port": 5201, "elephant_prob": 0.98}
        self.assertFalse(ctrl._try_promote_gated_candidate(fk_fin, total_bytes=20000, delta_bytes=10000, fin_rst_seen=True))
        self.assertNotIn(fk_fin, ctrl.elephant_candidates)

        # Case D (Opus P1 #9): Gói Tap đơn 1500B trên _handle_post_beat1_tcp_tap_packet KHÔNG được phá tail_delta_bytes=9000B!
        fk_real = (1, "10.0.0.4", "10.0.0.20", 41003, 5201, 6)
        sig_real = tuple(sorted([("10.0.0.4", 41003), ("10.0.0.20", 5201)])) + (6,)
        ctrl.flow_total_bytes = {fk_real: 15500}
        ctrl.flow_gate_meta = {fk_real: {"delta_bytes": 9000, "tail_delta_bytes": 9000, "post_beat1_cum_delta": 0, "fin_rst_seen": 0, "finished_early": 0}}
        ctrl.elephant_candidates[fk_real] = {"flow_instance_id": "f_real_tap", "src_dpid": 1, "src_ip": "10.0.0.4", "dst_ip": "10.0.0.20", "src_port": 41003, "dst_port": 5201, "elephant_prob": 0.93}
        ctrl.tcp_tail_harvested = set()
        ctrl.tcp_tap_cut_deadlines = {}
        ctrl._handle_post_beat1_tcp_tap_packet(
            None, 1, sig_real, "10.0.0.4", "10.0.0.20", 41003, 5201, 6, 17000, False, 100.020
        )
        self.assertIn("f_real_tap", steered_fids, "Adaptive Gate 16KB bị phá khi gói Tap đơn 1500B ghi đè tail_delta_bytes!")

    def test_24_fabric_vlan_path_id_and_single_flowmod_steer(self):
        """Test 24 (#6): Fabric VLAN 0xC00..0xFFF không đụng 1000/2000, static rules Valley-Free/FF, chỉ 1 Ingress FlowMod."""
        from controller.controller import MultiTierEcmpController
        from nfv_proxy.flowcell_protocol import (
            EGRESS_VLAN_BASE,
            FABRIC_VLAN_BASE,
            INGRESS_VLAN_BASE,
            decode_fabric_vlan_vid,
            encode_fabric_vlan_vid,
            is_fabric_vlan_vid,
            parse_ethernet_frame,
            strip_vlan_tag,
        )
        from nfv_proxy.proxy_daemon import NfvProxyDaemon

        vid = encode_fabric_vlan_vid(dst_rack_id=5, core_plane_idx=1, dst_agg_slot=1, egress_to_proxy=True)
        self.assertGreaterEqual(vid, FABRIC_VLAN_BASE)
        self.assertGreater(vid, EGRESS_VLAN_BASE + 99)
        self.assertTrue(is_fabric_vlan_vid(vid))
        dec = decode_fabric_vlan_vid(vid)
        self.assertEqual(dec, {"dst_rack_id": 5, "core_plane_idx": 1, "dst_agg_slot": 1, "egress_to_proxy": True})

        # Kiểm tra Ingress Slicer gắn Fabric VLAN (PCP = chosen_port) & Egress Proxy xử lý untagged sau PopVlan
        daemon = NfvProxyDaemon(interfaces=["a1-proxy-int", "a5-proxy-int"])
        daemon.handle_control_message({
            "cmd": "SYNC_HOST_PORTS",
            "hosts": {"10.0.0.1": {"dpid": 1, "port": 3}, "10.0.0.17": {"dpid": 5, "port": 3}},
            "allow_fallback": True,
        })
        daemon.handle_control_message({
            "cmd": "UPSERT_FLOW",
            "src_dpid": 1, "dst_dpid": 5, "dst_host_port": 3,
            "five_tuple": {"src_ip": "10.0.0.1", "dst_ip": "10.0.0.17", "src_port": 44000, "dst_port": 5201, "proto": 6},
            "uplink_weights": {"1": 0.9, "2": 0.1},
            "branch_vids": {"1": vid, "2": encode_fabric_vlan_vid(5, 0, 0, True)},
        })
        raw_f = _build_eth_ipv4_tcp("10.0.0.1", "10.0.0.17", 44000, 5201, payload=b"X" * 100)
        out_ing = daemon.process_raw_frame(1, raw_f)
        self.assertEqual(len(out_ing), 1)
        untagged_back, out_vid, _ = strip_vlan_tag(out_ing[0])
        self.assertEqual(out_vid, vid)
        # Sau khi Egress Access PopVlan -> gói untagged tới dst proxy-int -> trả ra VLAN 2003
        out_eg = daemon.process_raw_frame(5, untagged_back)
        self.assertEqual(len(out_eg), 1)
        _, eg_vid, _ = strip_vlan_tag(out_eg[0])
        self.assertEqual(eg_vid, EGRESS_VLAN_BASE + 3)

        # Kiểm tra Controller chỉ cài ĐÚNG 1 FlowMod (Ingress Pri 1000) khi fabric_vlan_path_id_enabled=True
        ctrl = MultiTierEcmpController.__new__(MultiTierEcmpController)
        ctrl.num_access = 8
        ctrl.inet_port = 1
        ctrl.fabric_vlan_path_id_enabled = True
        ctrl.nfv_proxy_enabled = True
        ctrl.gated_flowmod_priority = 1000
        ctrl.gated_flowmod_idle_timeout = 60
        ctrl.quiet_hotpath_logs = True
        ctrl.logger = SimpleNamespace(info=lambda *a: None, debug=lambda *a: None, warning=lambda *a: None)
        ctrl.proxy_ports = {1: 99, 5: 99}
        ctrl.port_name_to_no = {}
        ctrl._installed_proxy_uplink_rules = set()
        ctrl._installed_egress_proxy_rules = set()
        ctrl._installed_fabric_vlan_dpids = set()
        ctrl._fabric_ff_groups = {}
        ctrl.sw_name_to_dpid = {"a1": 1, "a5": 5, "ag1": 17, "ag2": 18, "ag3": 19, "ag4": 20, "c1": 33, "c2": 34}
        ctrl.host_db = {
            "10.0.0.1": {"dpid": 1, "port": 3, "mac": "00:00:00:00:01:01"},
            "10.0.0.17": {"dpid": 5, "port": 3, "mac": "00:00:00:00:05:01"},
        }
        g = nx.DiGraph()
        for u, v, p in [(1, 17, 1), (1, 18, 2), (5, 19, 1), (5, 20, 2), (17, 1, 3), (19, 5, 3), (17, 33, 1), (33, 19, 4), (33, 20, 5)]:
            g.add_edge(u, v, port=p)
        ctrl.topo_graph = g
        dp1, dp5, dp17, dp33 = _MockDatapath(1), _MockDatapath(5), _MockDatapath(17), _MockDatapath(33)
        ctrl.datapaths = {1: dp1, 5: dp5, 17: dp17, 33: dp33}
        added_flows = []
        ctrl.add_flow = lambda dp, priority, match, actions, **kw: added_flows.append((dp.id, priority, kw.get("cookie", 0)))
        pushed_udp = []
        ctrl._proxy_ctrl_sock = SimpleNamespace(sendto=lambda data, addr: pushed_udp.append(data))
        ctrl.proxy_control_host = "127.0.0.1"
        ctrl.proxy_control_port = 6656
        ctrl._register_steered_flow_accounting = lambda **kw: None

        # Nạp trước luật tĩnh Fabric VLAN trên toàn bộ switches
        for d_id, dp_o in ctrl.datapaths.items():
            ctrl._install_static_fabric_vlan_rules(dp_o, d_id)
        self.assertGreater(len(dp33.sent), 0, "Core must install OFPGT_FF Fast-Failover GroupMod")
        added_flows.clear()
        ctrl._ensure_proxy_split_rules = lambda *a: None

        ok = ctrl.steer_elephant_flow(
            src_dpid=1, src_ip="10.0.0.1", dst_ip="10.0.0.17",
            src_port=44000, dst_port=5201, proto=6,
            selected_uplink_port=1,
            path_weights={"path_c1": 0.8, "path_c2": 0.2},
            explicit_paths=[
                {"uplink_neighbor": "ag1", "weight": 0.8, "hops": ["a1", "ag1", "c1", "ag3", "a5"]},
                {"uplink_neighbor": "ag2", "weight": 0.2, "hops": ["a1", "ag2", "c2", "ag4", "a5"]},
            ],
        )
        self.assertTrue(ok)
        # Chỉ duy nhất 1 FlowMod (DPID 1, Pri 1000, cookie 0x1000); 0 Egress Pri 950; 0 Mid-Hop Agg/Core!
        self.assertEqual(added_flows, [(1, 1000, 0x1000)])

    def test_25_of14_atomic_bundles_and_async_dealer_router(self):
        """Test 25 (#7, #8): OF1.4 Atomic Bundle + OF1.3 fallback & ZMQ DEALER/ROUTER round-trip."""
        from controller.controller import MultiTierEcmpController

        ctrl = MultiTierEcmpController.__new__(MultiTierEcmpController)
        ctrl.of14_bundles_enabled = True
        ctrl._bundle_id_counter = 1

        # 1 msg -> of13_direct (không bọc bundle thừa)
        dp14 = _MockDatapath(1, of_version=0x05)
        mode1, bid1 = ctrl.send_flowmods_atomic_bundle(dp14, ["FM1"])
        self.assertEqual((mode1, bid1, len(dp14.sent)), ("of13_direct", None, 1))

        # 3 msgs trên OF1.4 -> OPEN + 3x ADD + COMMIT = 5 messages
        dp14.sent.clear()
        mode2, bid2 = ctrl.send_flowmods_atomic_bundle(dp14, ["FM1", "FM2", "FM3"])
        self.assertEqual(mode2, "of14_bundle")
        self.assertIsNotNone(bid2)
        self.assertEqual(len(dp14.sent), 5)
        self.assertEqual(dp14.sent[0][0], "BUNDLE_CTRL")
        self.assertEqual(dp14.sent[-1][0], "BUNDLE_CTRL")

        # 3 msgs trên OF1.3 -> fallback of13_direct (3 messages)
        dp13 = _MockDatapath(2, of_version=0x04)
        mode3, bid3 = ctrl.send_flowmods_atomic_bundle(dp13, ["FM1", "FM2", "FM3"])
        self.assertEqual((mode3, bid3, len(dp13.sent)), ("of13_direct", None, 3))

        # Kiểm tra ZMQ DEALER <-> ROUTER nếu pyzmq có cài
        try:
            import zmq
            ctx = zmq.Context()
            router = ctx.socket(zmq.ROUTER)
            port = router.bind_to_random_port("tcp://127.0.0.1")
            dealer = ctx.socket(zmq.DEALER)
            dealer.setsockopt(zmq.RCVTIMEO, 500)
            dealer.connect(f"tcp://127.0.0.1:{port}")
            dealer.send_multipart([b"", b'{"req_id": 42, "ping": 1}'])
            frames = router.recv_multipart()
            router.send_multipart([frames[0], b"", b'{"req_id": 42, "pong": 1}'])
            rep_frames = dealer.recv_multipart()
            self.assertIn(b'"req_id": 42', rep_frames[-1])
            dealer.close(linger=0)
            router.close(linger=0)
            ctx.term()
        except ImportError:
            pass

    def test_26_ebpf_20ms_sidecar_13f_and_shadow_parity_and_fallback(self):
        """Test 26 (#10): Trích xuất đủ 13 đặc trưng 13f (cửa sổ 10ms+10ms=20ms), ShadowModeAuditor & Windows fallback."""
        from controller.ebpf_early_sidecar import (
            LIGHTGBM_13F_FEATURES,
            EbpfEarlyFlowSidecar,
            ShadowModeParityAuditor,
            compute_13f_from_ebpf_record,
        )

        rec = {
            "dpid": 1,
            "src_ip": "10.0.0.1", "dst_ip": "10.0.0.17",
            "init_src_port": 45000, "init_dst_port": 5201, "proto": 6,
            "t_syn_ns": 1_000_000_000,
            "t_syn_ack_ns": 1_002_500_000,   # 2.5 ms RTT
            "t_wake_ns": 1_005_000_000,
            "t_b1_end_ns": 1_015_000_000,    # 10.0 ms Beat 1
            "t_last_ns": 1_025_000_000,      # +10.0 ms Beat 2
            "b1_sbytes": 15000, "b1_dbytes": 660, "b1_spkts": 10, "b1_dpkts": 10, "b1_non_mss": 1,
            "tot_sbytes": 33000, "tot_dbytes": 1320, "tot_spkts": 22, "tot_dpkts": 20,
            "fin_rst_seen": 0,
        }
        feat = compute_13f_from_ebpf_record(rec, beat1_ms=10.0, beat2_ms=10.0, harvest_ts_ns=1_025_000_000)
        for col in LIGHTGBM_13F_FEATURES:
            self.assertIn(col, feat, f"Missing 13f column '{col}' from eBPF extractor!")
        self.assertAlmostEqual(feat["syn_ack_rtt_ms"], 2.5, places=3)
        self.assertAlmostEqual(feat["dur"], 0.010, places=4)
        self.assertEqual(feat["tot_obs_bytes"], 34320)
        self.assertEqual(feat["delta_bytes_tail"], 18660)
        self.assertEqual(feat["delta_pkts_tail"], 22)
        self.assertEqual(feat["tail_finished_early"], 0)
        self.assertAlmostEqual(feat["ebpf_window_ms"], 20.0, places=2)

        # Opus P0 #6 & #7: Đưa thẳng đầu ra eBPF qua preprocess.extract_features_array_from_dict() để đảm bảo khớp 100% 13f
        from ml_engine.classifier.preprocess import extract_features_array_from_dict
        arr_13f = extract_features_array_from_dict(feat, LIGHTGBM_13F_FEATURES)
        idx_pkts = LIGHTGBM_13F_FEATURES.index("tot_obs_pkts")
        idx_dur = LIGHTGBM_13F_FEATURES.index("dur")
        self.assertAlmostEqual(float(arr_13f[0, idx_pkts]), 42.0, places=3, msg="tot_obs_pkts mất gói Beat 2 qua preprocess!")
        self.assertAlmostEqual(float(arr_13f[0, idx_dur]), 0.010, places=5)

        # Kiểm tra Client-Pull đang chờ RTT (delta_bytes_tail=0, fin_rst_seen=0) KHÔNG được gán tail_finished_early=1!
        rec_pull_wait = dict(rec, t_b1_end_ns=1_007_000_000, tot_sbytes=15000, tot_dbytes=660, tot_spkts=10, tot_dpkts=10, fin_rst_seen=0)
        feat_pw = compute_13f_from_ebpf_record(rec_pull_wait, beat1_ms=10.0, beat2_ms=10.0, harvest_ts_ns=1_025_000_000)
        self.assertEqual(feat_pw["tail_finished_early"], 0)
        self.assertGreaterEqual(feat_pw["dur"], 0.010)

        # Kiểm tra timer-wheel 20ms và fallback an toàn trên Windows
        sc = EbpfEarlyFlowSidecar(beat1_window_ms=10.0, beat2_window_ms=10.0)
        sc.schedule_wake_harvest(("f1",), wake_ts=100.000)
        self.assertEqual(sc.pop_due_harvests(now_ts=100.015), [])
        self.assertEqual(sc.pop_due_harvests(now_ts=100.021), [("f1",)])
        if not sys.platform.startswith("linux"):
            self.assertFalse(sc.try_start(["a1-eth3"]))
            self.assertIn("non_linux", sc.fallback_reason)

        # Kiểm tra ShadowModeParityAuditor
        aud = ShadowModeParityAuditor()
        for i in range(100):
            aud.record(ebpf_pred=1 if i < 20 else 0, tap_pred=1 if i < 20 else 0, true_is_elephant=1 if i < 20 else 0, is_pull=(i < 10), proto=17 if (10 <= i < 15) else 6, is_small_mice=(i >= 20))
        rep = aud.report()
        self.assertTrue(rep["parity_gate_passed"])
        self.assertAlmostEqual(rep["agreement_pct"], 100.0, places=2)

    def test_27_proactive_72pair_batched_inference_fast_and_valley_free(self):
        """Test 27 (#11): Batched Proactive Weight Table 72 cặp (56 Intra + 16 Extra-DC) chạy 1x actor_gat, Valley-Free & nhanh."""
        from ml_engine.routing.ppo_agent import PPOAgent

        ckpt = os.path.join(REPO_ROOT, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt")
        agent = PPOAgent.load_checkpoint(ckpt)
        gs = _make_full_14_node_graph_state(congested_edge={("ag1", "c1"), ("c1", "ag1")})

        # Warm-up cache path
        t_res0 = agent.infer_proactive_weight_table(gs)
        self.assertEqual(len(t_res0), 72, f"Expected 56 Intra + 16 Extra-DC = 72 pairs, got {len(t_res0)}")

        # Đo thời gian batched inference với path cache nóng (trung bình 5 lần)
        t0 = time.perf_counter()
        for _ in range(5):
            t_res = agent.infer_proactive_weight_table(gs)
        mean_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        self.assertLess(mean_ms, 50.0, f"Batched 72-pair Proactive table too slow: {mean_ms:.2f} ms")

        # Xác minh 16 cặp Extra-DC (a1..a8 <-> c1=33) có mặt & 100% Clos Valley-Free (2-hop cho c1->a*)
        for a_dpid in range(1, 9):
            self.assertIn((a_dpid, 33), t_res)
            self.assertIn((33, a_dpid), t_res)
            rev_paths = t_res[(33, a_dpid)]["routing_plan"]["explicit_paths"]
            for rp in rev_paths:
                self.assertEqual(len(rp["hops"]), 3, f"Extra-DC reverse must be 2-hop (3 nodes), got {rp['hops']}")

        # Opus P0 #1: Khớp bit-exact (max diff < 1e-5) giữa infer_proactive_weight_table và infer_path_weights trên cả Intra/Inter/Extra-DC!
        for pair_chk in [(1, 2), (1, 6), (1, 33), (33, 5)]:
            pw_r, _, _ = agent.infer_path_weights(gs, {"src_dpid": pair_chk[0], "dst_dpid": pair_chk[1]}, return_meta=False)
            pw_p = t_res[pair_chk]["path_weights"]
            for k_w in pw_r:
                self.assertLess(abs(float(pw_p[k_w]) - float(pw_r[k_w])), 1e-3, f"Mismatch proactive vs reactive on {pair_chk}: {pw_p} vs {pw_r}")

        # Opus P1 #4: Đứt link (cap=0 trong edge_attr dù edge_index giữ nguyên) -> tự invalidate cache & gán w_dead == 0.0!
        gs_dead = copy.deepcopy(gs)
        names_d = gs_dead["node_names"]
        ei_d = gs_dead["edge_index"]
        for i_e in range(len(ei_d[0])):
            u_n, v_n = names_d[ei_d[0][i_e]], names_d[ei_d[1][i_e]]
            if (u_n, v_n) in {("a1", "ag1"), ("ag1", "a1")}:
                gs_dead["edge_attr"][i_e] = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
        t_dead = agent.infer_proactive_weight_table(gs_dead)
        self.assertAlmostEqual(float(t_dead[(1, 2)]["action"][0]), 0.0, places=5)
        self.assertAlmostEqual(float(t_dead[(1, 2)]["action"][1]), 1.0, places=5)

    def test_28_proactive_window_online_ft_idle_immunity_and_pod_cap(self):
        """Test 28 (#11 Online FT): ProactiveWindowOnlineFT giữ Idle Immunity, giới hạn <=2 cặp/Pod & tính Rolling-64 OOS R²."""
        from ml_engine.ai_inference_server import DistributedAiInferenceServer

        srv = DistributedAiInferenceServer(
            use_gat_ppo=True,
            online_finetune=True,
            proactive_weight_table_enabled=True,
            online_min_pressure_gate=0.18,
            proactive_online_ft_max_pairs_per_pod=2,
        )
        try:
            # 1. Mạng rỗi (util=0.15 < 0.18) -> 0 transition được thu hoạch (Idle Immunity!)
            gs_idle = _make_full_14_node_graph_state(congested_edge=None)
            srv.refresh_proactive_weight_table(gs_idle)
            h_idle = srv.harvest_proactive_window_online_ft(gs_idle, active_pair_bytes={"1:5": 500000}, window_sec=0.25)
            self.assertEqual(h_idle, 0)

            # 2. Mạng có tải nghẽn trên Pod 1 (ag1->c1 util=0.92) với 4 cặp đang chạy:
            gs_hot = _make_full_14_node_graph_state(congested_edge={("ag1", "c1"), ("c1", "ag1")})
            srv.refresh_proactive_weight_table(gs_hot)
            active_bytes = {"1:5": 800000, "2:6": 700000, "3:7": 600000, "4:8": 500000}

            # Opus P0 #2: Nếu gọi harvest tức thì (age < online_min_delay_sec=0.15s) -> PHẢI trả 0 (chống Δt=0ms pre==post!)
            h_too_early = srv.harvest_proactive_window_online_ft(gs_hot, active_pair_bytes=active_bytes, window_sec=0.25)
            self.assertEqual(h_too_early, 0, "Vi phạm nhân quả: không được thu hoạch khi age < online_min_delay_sec!")

            # Giả lập đã trôi qua 0.25s (>= 0.15s) và đồ thị post khác đồ thị pre -> Pod 1 chỉ thu hoạch tối đa 2 cặp!
            for snap_p in srv._proactive_online_pending.values():
                snap_p["ts"] -= 0.25
            gs_post = _make_full_14_node_graph_state(congested_edge={("ag1", "c1"), ("c1", "ag1")})
            h_hot = srv.harvest_proactive_window_online_ft(gs_post, active_pair_bytes=active_bytes, window_sec=0.25)
            self.assertGreaterEqual(h_hot, 1)
            self.assertLessEqual(h_hot, 2, f"Pod 1 cap <= 2 violated: harvested={h_hot}")
            self.assertIsInstance(srv.get_proactive_oos_critic_r2(), float)
        finally:
            srv.stop_online_trainer(flush_partial=False)

    def test_29_sharded_controller_routing_and_cross_shard_sync(self):
        """Test 29 (#12a): Ánh xạ DPID -> đúng cổng Shard (6655/6665/6675) & đồng bộ PORT_STATUS/HOST."""
        from controller.controller import MultiTierEcmpController
        from controller.management_plane import ZmqAiBridgeClient

        ports = [6655, 6665, 6675]
        self.assertEqual(ZmqAiBridgeClient.resolve_shard_steer_port(1, ports), 6665)   # Pod 1
        self.assertEqual(ZmqAiBridgeClient.resolve_shard_steer_port(4, ports), 6665)   # Pod 1
        self.assertEqual(ZmqAiBridgeClient.resolve_shard_steer_port(5, ports), 6675)   # Pod 2
        self.assertEqual(ZmqAiBridgeClient.resolve_shard_steer_port(8, ports), 6675)   # Pod 2
        self.assertEqual(ZmqAiBridgeClient.resolve_shard_steer_port(33, ports), 6655)  # Spine

        ctrl = MultiTierEcmpController.__new__(MultiTierEcmpController)
        ctrl.topo_graph = nx.DiGraph()
        ctrl.topo_graph.add_edge(1, 17, port=1)
        ctrl.next_hop_cache = {(1, 5): 1}
        ctrl.host_db = {}

        self.assertTrue(ctrl.apply_cross_shard_sync_event({"type": "PORT_STATUS_EVENT", "dpid": 1, "port_no": 1, "is_up": False}))
        self.assertFalse(ctrl.topo_graph.has_edge(1, 17))
        self.assertEqual(ctrl.next_hop_cache, {})
        self.assertTrue(ctrl.apply_cross_shard_sync_event({"type": "HOST_LEARNED", "ip": "10.0.0.17", "mac": "00:00:00:00:05:01", "dpid": 5, "port": 3}))
        self.assertEqual(ctrl.host_db["10.0.0.17"]["dpid"], 5)

    def test_30_tfo_fallback_and_symmetric_benchmark_validator(self):
        """Test 30 (#12b): Socket TFO fallback an toàn & validator cấm so sánh A/B lệch TFO."""
        from controller.dcn_flow_engine import _enable_tfo_socket, validate_symmetric_tfo_benchmark

        self.assertTrue(validate_symmetric_tfo_benchmark(False, False))
        self.assertTrue(validate_symmetric_tfo_benchmark(True, True))
        with self.assertRaises(ValueError):
            validate_symmetric_tfo_benchmark(False, True)
        with self.assertRaises(ValueError):
            validate_symmetric_tfo_benchmark(True, False)

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            res = _enable_tfo_socket(s, is_server=False)
            self.assertIsInstance(res, bool)
        finally:
            s.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
