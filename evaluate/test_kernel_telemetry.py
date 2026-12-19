#!/usr/bin/env python3
"""
Bộ kiểm thử Offline cho Tầng 1 Zero-Fork Kernel Telemetry & Chuẩn hóa Bất biến dt:
  1. Giải mã nhị phân AF_NETLINK RTM_NEWQDISC (htb -> netem -> red, TCA_STATS2, TCA_STATS_APP/XSTATS, legacy TCA_STATS).
  2. Giải mã /proc/net/dev (TX/RX counters, lọc lo & proxy-int).
  3. Tính bất biến theo dt (25ms vs 50ms vs 100ms) cho Time-Aware Asymmetric EMA, Sliding Window 100ms (ecn_norm, drop_norm), Peak-Hold queue_norm.
  4. Change-Triggered ZMQ PUB (:5556) & urgent=True khi EventOFPPortStatus.
  5. Buffered csv.writer (0 Pandas trong vòng poll), Tier C Windows fallback, cấu hình topology_config.json & ebpf_telemetry.c.
"""

import csv
import json
import os
import struct
import sys
import tempfile
import threading
from collections import deque

import networkx as nx

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from controller.kernel_telemetry import (
    GNET_STATS_QUEUE_FMT,
    NLMSG_DONE,
    NLMSGHDR_FMT,
    RTAHDR_FMT,
    RTM_NEWQDISC,
    TC_RED_XSTATS_FMT,
    TC_STATS_LEGACY_FMT,
    TCA_KIND,
    TCA_STATS,
    TCA_STATS2,
    TCA_STATS_APP,
    TCA_STATS_QUEUE,
    TCA_XSTATS,
    TCMSG_FMT,
    KernelTelemetryCollector,
    _align4,
    parse_netlink_qdisc_messages,
    parse_proc_net_dev_text,
)
from controller.management_plane import (
    QUEUE_CSV_HEADERS,
    ComprehensiveManagementPlane,
    OVSQueueTelemetryCollectorThread,
    ZmqAiBridgeClient,
)


def _pack_rta(rta_type: int, payload: bytes) -> bytes:
    raw_len = 4 + len(payload)
    padded_len = _align4(raw_len)
    return struct.pack(RTAHDR_FMT, raw_len, rta_type) + payload + (b"\x00" * (padded_len - raw_len))


def _pack_nlmsg(nl_type: int, payload: bytes, seq: int = 1, pid: int = 1234) -> bytes:
    raw_len = 16 + len(payload)
    padded_len = _align4(raw_len)
    hdr = struct.pack(NLMSGHDR_FMT, raw_len, nl_type, 0, seq, pid)
    return hdr + payload + (b"\x00" * (padded_len - raw_len))


def _pack_qdisc_msg(ifindex: int, kind: str, attrs: bytes) -> bytes:
    tcmsg = struct.pack(TCMSG_FMT, 0, 0, 0, ifindex, 0x00010000, 0xFFFFFFFF, 0)
    kind_attr = _pack_rta(TCA_KIND, kind.encode("ascii") + b"\x00")
    return _pack_nlmsg(RTM_NEWQDISC, tcmsg + kind_attr + attrs)


def test_1_netlink_binary_parser_and_multitier_merge():
    # a1-eth1 (ifindex=10): htb (backlog=42000, overlimits=77) + netem (legacy TCA_STATS drops=5) + red (TCA_STATS_APP marked=19, drops=12)
    htb_stats2 = _pack_rta(
        TCA_STATS2 | 0x8000,
        _pack_rta(TCA_STATS_QUEUE, struct.pack(GNET_STATS_QUEUE_FMT, 28, 42000, 3, 0, 77)),
    )
    msg_htb = _pack_qdisc_msg(10, "htb", htb_stats2)

    netem_legacy = _pack_rta(
        TCA_STATS,
        struct.pack(TC_STATS_LEGACY_FMT, 999999, 700, 5, 10, 1000, 10, 4, 6000),
    )
    msg_netem = _pack_qdisc_msg(10, "netem", netem_legacy)

    red_stats2 = _pack_rta(
        TCA_STATS2 | 0x8000,
        _pack_rta(TCA_STATS_QUEUE, struct.pack(GNET_STATS_QUEUE_FMT, 15, 31500, 12, 0, 9))
        + _pack_rta(TCA_STATS_APP, struct.pack(TC_RED_XSTATS_FMT, 2, 1, 0, 19)),
    )
    msg_red = _pack_qdisc_msg(10, "red", red_stats2)

    # ag1-eth2 (ifindex=11): red với top-level TCA_XSTATS, marked=0, early=7 -> ecn_marked phải fallback sang early=7
    ag_red_attrs = (
        _pack_rta(
            TCA_STATS2 | 0x8000,
            _pack_rta(TCA_STATS_QUEUE, struct.pack(GNET_STATS_QUEUE_FMT, 6, 9000, 1, 0, 2)),
        )
        + _pack_rta(TCA_XSTATS, struct.pack(TC_RED_XSTATS_FMT, 7, 0, 0, 0))
    )
    msg_ag_red = _pack_qdisc_msg(11, "red", ag_red_attrs)

    # lo (ifindex=1) phải bị bỏ qua
    msg_lo = _pack_qdisc_msg(1, "noqueue", b"")
    msg_done = _pack_nlmsg(NLMSG_DONE, struct.pack("<i", 0))

    raw = msg_htb + msg_netem + msg_red + msg_ag_red + msg_lo + msg_done
    ifmap = {1: "lo", 10: "a1-eth1", 11: "ag1-eth2"}
    recs, merged = parse_netlink_qdisc_messages(raw, ifmap, timestamp_str="2026-12-15 16:30:00")

    assert len(recs) == 4, f"Expected 4 non-lo records, got {len(recs)}"
    assert "lo" not in merged
    assert "a1-eth1" in merged and "ag1-eth2" in merged

    a1 = merged["a1-eth1"]
    assert a1["qdisc_kind"] == "red"
    assert a1["backlog_bytes"] == 42000, f"Expected max backlog 42000, got {a1['backlog_bytes']}"
    assert a1["qlen"] == 28
    assert a1["drops"] == 12
    assert a1["overlimits"] == 77
    assert a1["ecn_marked"] == 19

    ag1 = merged["ag1-eth2"]
    assert ag1["ecn_marked"] == 7
    assert ag1["backlog_bytes"] == 9000
    print("[PASS] Test 1: AF_NETLINK binary parser & multi-tier htb->netem->red merge")


def test_2_proc_net_dev_parser():
    sample = """Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo: 100000    1000    0    0    0     0          0         0   100000    1000    0    0    0     0       0          0
a1-eth1:  55000     400    1    2    0     0          0         0  1234567    1024    3    4    0     0       0          0
a1-proxy-int: 1000   10    0    0    0     0          0         0     2000      20    0    0    0     0       0          0
ag1-eth2: 88000     600    0    0    0     0          0         0  9876543    8192    0    5    0     0       0          0
c1-eth1:  11000      80    0    0    0     0          0         0   555555     500    0    0    0     0       0          0
eth0:    999999    9000    0    0    0     0          0         0   888888    8000    0    0    0     0       0          0
"""
    parsed = parse_proc_net_dev_text(sample)
    assert set(parsed.keys()) == {"a1-eth1", "ag1-eth2", "c1-eth1"}, f"Unexpected keys: {parsed.keys()}"
    assert parsed["a1-eth1"]["tx_bytes"] == 1234567
    assert parsed["a1-eth1"]["tx_packets"] == 1024
    assert parsed["a1-eth1"]["tx_errors"] == 3
    assert parsed["a1-eth1"]["tx_dropped"] == 4
    assert parsed["a1-eth1"]["rx_errors"] == 1
    assert parsed["ag1-eth2"]["tx_bytes"] == 9876543
    print("[PASS] Test 2: /proc/net/dev parser (TX counters & interface filtering)")


def _make_mock_mgmt(poll_sec: float = 0.05):
    mgmt = ComprehensiveManagementPlane.__new__(ComprehensiveManagementPlane)
    mgmt.topo_graph = nx.DiGraph()
    mgmt.topo_graph.add_edge(1, 17, out_port=1, in_port=1)  # a1 -> ag1 (15 Mbps)
    mgmt.bw_agg_access = 15.0
    mgmt.bw_core_agg = 20.0
    mgmt.bw_core_inet = 20.0
    mgmt.bw_access_host = 20.0
    mgmt.num_access = 8
    mgmt.num_agg = 4
    mgmt.num_core = 2

    mgmt.fast_graph_enabled = True
    mgmt.fast_graph_use_netlink = True
    mgmt.fast_graph_use_proc_net_dev = True
    mgmt.fast_graph_poll_sec = poll_sec
    mgmt.ema_tau_attack_sec = 0.08
    mgmt.ema_tau_decay_sec = 0.14
    mgmt.ecn_drop_window_sec = 0.10
    mgmt.ecn_min_pkts_denom = 8
    mgmt.queue_peak_hold_decay = 0.50
    mgmt.pub_change_util_thresh = 0.04
    mgmt.pub_change_queue_thresh = 0.04
    mgmt.pub_heartbeat_sec = 0.10

    mgmt._ipc_port_stats = {}
    mgmt._ipc_port_name_map = {1: {1: "a1-eth1"}}
    mgmt._ipc_down_ports = set()
    mgmt._fast_ema_util = {}
    mgmt._fast_edge_win = {}
    mgmt._fast_prev_queue_norm = {}
    mgmt._last_pub_edge_state = {}
    mgmt._last_graph_pub_sent_ts = 0.0
    mgmt._graph_urgent_pending = False
    mgmt._fast_last_port_counters = {}
    mgmt._fast_last_qdisc_state = {}
    mgmt._cached_health_records = []
    mgmt._last_fast_graph_ts = 0.0
    mgmt._last_wcmp_push_ts = 1e12  # Không push WCMP trong unit test
    mgmt._proc_net_dev_collector = None

    bridge = ZmqAiBridgeClient.__new__(ZmqAiBridgeClient)
    bridge.ecn_k_bytes = 30000.0
    bridge._latest_graph_state = None
    bridge.pub_calls = []

    class DummyPubSock:
        pass

    bridge._graph_pub_sock = DummyPubSock()

    def _record_pub(state, urgent=False, active_pair_bytes=None):
        bridge.pub_calls.append({"state": state, "urgent": bool(urgent)})

    bridge.publish_graph_state_pub = _record_pub
    bridge.send_wcmp_weights = lambda w: None
    mgmt.ai_bridge = bridge
    return mgmt, bridge


def test_3_dt_invariance_across_25_50_100ms():
    """
    Chứng minh ở cùng 1 kịch bản vật lý (12 Mbps = 80% trên link 15 Mbps, 1000 pkt/s,
    20 gói ECN CE/s, 100 drops/s), đồ thị 6D sinh ra ở dt = 25ms, 50ms, 100ms khớp cùng thang đo:
      - util_smooth tại t = 0.40s sai lệch < 0.015 (Time-Aware EMA)
      - ecn_norm tại t = 0.40s khớp chính xác (Sliding Window 100ms)
      - drop_norm tại t = 0.40s khớp chính xác (Sliding Window 100ms)
    """
    results = {}
    rate_bps = 12.0e6 / 8.0  # 1,500,000 B/s = 80% của 15 Mbps
    pkts_per_sec = 1000.0
    ce_per_sec = 100.0       # 10 CE trong 100ms / (100 pkts * 0.20) = 0.50
    drops_per_sec = 200.0    # 20 drops trong 100ms / 100.0 = 0.20

    for dt_ms in (25, 50, 100):
        dt = dt_ms / 1000.0
        mgmt, bridge = _make_mock_mgmt(poll_sec=dt)
        t0 = 1000.0
        # Khởi tạo t=0 tại 0 tải
        mgmt._synthesize_fast_graph_once(
            now_override=t0,
            proc_counters_override={"a1-eth1": {"tx_bytes": 0, "tx_packets": 0, "tx_dropped": 0, "tx_errors": 0, "rx_errors": 0}},
            q_stats_override={"a1-eth1": {"backlog_bytes": 0, "ecn_marked": 0, "drops": 0}},
        )
        steps = int(round(0.40 / dt))
        for k in range(1, steps + 1):
            elapsed = k * dt
            tx_b = int(round(rate_bps * elapsed))
            tx_p = int(round(pkts_per_sec * elapsed))
            ce_tot = int(round(ce_per_sec * elapsed))
            dr_tot = int(round(drops_per_sec * elapsed))
            mgmt._synthesize_fast_graph_once(
                now_override=t0 + elapsed,
                proc_counters_override={"a1-eth1": {"tx_bytes": tx_b, "tx_packets": tx_p, "tx_dropped": 0, "tx_errors": 0, "rx_errors": 0}},
                q_stats_override={"a1-eth1": {"backlog_bytes": 30000, "ecn_marked": ce_tot, "drops": dr_tot}},
            )
        attr = bridge._latest_graph_state["edge_attr"][0]  # [util, cap, drop, err, queue, ecn]
        results[dt_ms] = attr

    u25, _, d25, _, q25, e25 = results[25]
    u50, _, d50, _, q50, e50 = results[50]
    u100, _, d100, _, q100, e100 = results[100]

    assert abs(u25 - u100) < 0.015 and abs(u50 - u100) < 0.015, f"EMA drift: {u25}, {u50}, {u100}"
    assert abs(e25 - 0.50) < 1e-3 and abs(e50 - 0.50) < 1e-3 and abs(e100 - 0.50) < 1e-3, f"ECN drift: {e25}, {e50}, {e100}"
    assert abs(d25 - 0.20) < 1e-3 and abs(d50 - 0.20) < 1e-3 and abs(d100 - 0.20) < 1e-3, f"Drop drift: {d25}, {d50}, {d100}"
    assert abs(q25 - 0.40) < 1e-3 and abs(q50 - 0.40) < 1e-3 and abs(q100 - 0.40) < 1e-3, f"Queue drift: {q25}, {q50}, {q100}"

    # Kiểm tra Peak-Hold queue_norm: sau gai 0.80 -> tick kế backlog=0 phải giữ >= 0.40 (0.50 * 0.80)
    mgmt_ph, bridge_ph = _make_mock_mgmt(poll_sec=0.025)
    mgmt_ph._synthesize_fast_graph_once(
        now_override=2000.0,
        proc_counters_override={"a1-eth1": {"tx_bytes": 0, "tx_packets": 0, "tx_dropped": 0, "tx_errors": 0, "rx_errors": 0}},
        q_stats_override={"a1-eth1": {"backlog_bytes": 60000, "ecn_marked": 0, "drops": 0}},
    )
    assert abs(bridge_ph._latest_graph_state["edge_attr"][0][4] - 0.80) < 1e-3
    mgmt_ph._synthesize_fast_graph_once(
        now_override=2000.025,
        proc_counters_override={"a1-eth1": {"tx_bytes": 0, "tx_packets": 0, "tx_dropped": 0, "tx_errors": 0, "rx_errors": 0}},
        q_stats_override={"a1-eth1": {"backlog_bytes": 0, "ecn_marked": 0, "drops": 0}},
    )
    assert abs(bridge_ph._latest_graph_state["edge_attr"][0][4] - 0.40) < 1e-3
    print(f"[PASS] Test 3: dt-Invariance verified (25ms={results[25]} | 50ms={results[50]} | 100ms={results[100]})")


def test_4_change_triggered_zmq_pub_and_urgent_port_status():
    mgmt, bridge = _make_mock_mgmt(poll_sec=0.025)
    t0 = 3000.0
    idle_proc = {"a1-eth1": {"tx_bytes": 0, "tx_packets": 0, "tx_dropped": 0, "tx_errors": 0, "rx_errors": 0}}
    idle_q = {"a1-eth1": {"backlog_bytes": 0, "ecn_marked": 0, "drops": 0}}

    # t=0.000: lần đầu -> phát PUB (count=1)
    mgmt._synthesize_fast_graph_once(now_override=t0, proc_counters_override=idle_proc, q_stats_override=idle_q)
    assert len(bridge.pub_calls) == 1

    # t=0.025, 0.050, 0.075: mạng êm -> KHÔNG phát PUB (bảo toàn _actor_embed_cache!)
    for step in (0.025, 0.050, 0.075):
        mgmt._synthesize_fast_graph_once(now_override=t0 + step, proc_counters_override=idle_proc, q_stats_override=idle_q)
    assert len(bridge.pub_calls) == 1, f"Expected quiet cache hold (1 pub), got {len(bridge.pub_calls)}"

    # t=0.100: đến hạn heartbeat 100ms -> phát PUB (count=2)
    mgmt._synthesize_fast_graph_once(now_override=t0 + 0.100, proc_counters_override=idle_proc, q_stats_override=idle_q)
    assert len(bridge.pub_calls) == 2

    # t=0.125: biến động queue_norm tăng từ 0 -> 0.40 (>= 0.04) -> phát PUB NGAY ở 25ms (count=3, urgent=False)
    mgmt._synthesize_fast_graph_once(
        now_override=t0 + 0.125,
        proc_counters_override=idle_proc,
        q_stats_override={"a1-eth1": {"backlog_bytes": 30000, "ecn_marked": 0, "drops": 0}},
    )
    assert len(bridge.pub_calls) == 3 and bridge.pub_calls[-1]["urgent"] is False

    # t=0.130: EventOFPPortStatus đứt cổng -> phát PUB NGAY với urgent=True (count=4)
    mgmt._graph_wakeup_evt = threading.Event()
    mgmt._on_ipc_port_status({"dpid": 1, "port_no": 1, "port_name": "a1-eth1", "is_up": False})
    mgmt._synthesize_fast_graph_once(now_override=t0 + 0.130, proc_counters_override=idle_proc, q_stats_override=idle_q)
    assert len(bridge.pub_calls) == 4 and bridge.pub_calls[-1]["urgent"] is True
    assert bridge.pub_calls[-1]["state"]["edge_attr"][0][0] == 1.0  # Down link = util 1.0
    print("[PASS] Test 4: Change-Triggered ZMQ PUB (quiet=100ms heartbeat, spike=25ms, PortStatus=0ms urgent=True)")


def test_5_buffered_csv_writer_config_and_ebpf_fix():
    # 5a. Buffered csv.writer không dùng Pandas
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "queue_occupancy_ecn.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(QUEUE_CSV_HEADERS)

        collector = KernelTelemetryCollector(use_netlink_qdisc=True, use_proc_net_dev=True)
        # Trên Windows trả về rỗng sạch không crash
        if not sys.platform.startswith("linux"):
            assert collector.read_qdisc() == ([], {})
            assert collector.read_port_counters() == {}
        collector.close()

        th = OVSQueueTelemetryCollectorThread(output_csv=csv_path, poll_interval=0.05, csv_flush_interval=0.5)
        th._csv_buffer.append({
            "timestamp": "2026-12-15 16:35:00",
            "interface": "a1-eth1",
            "qdisc_kind": "red",
            "backlog_bytes": 15000,
            "backlog_packets": 10,
            "qlen": 10,
            "drops": 0,
            "ecn_marked": 3,
            "overlimits": 12,
        })
        th._flush_csv_buffer()
        th.stop()

        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["interface"] == "a1-eth1" and rows[0]["ecn_marked"] == "3"

    # 5b. Kiểm tra topology_config.json có khối fast_graph_telemetry hợp lệ
    cfg_path = os.path.join(REPO_ROOT, "controller", "topology_config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    fgt = cfg.get("fast_graph_telemetry", {})
    assert fgt.get("enabled") is True
    assert fgt.get("poll_interval_ms") == 50
    assert fgt.get("ryu_port_stats_interval_ms") == 250
    assert fgt.get("use_netlink_qdisc") is True
    assert fgt.get("use_proc_net_dev") is True

    # 5c. Kiểm tra 2 bản vá trong ebpf_telemetry.c
    ebpf_c = os.path.join(REPO_ROOT, "controller", "ebpf_telemetry.c")
    with open(ebpf_c, "r", encoding="utf-8") as f:
        src = f.read()
    assert "BURST_THRESHOLD_BYTES 13000ULL" in src
    assert "w->ce_packets >= 2" in src
    print("[PASS] Test 5: Buffered csv.writer, Windows Tier C fallback, topology_config.json & ebpf_telemetry.c fixes")


def main():
    test_1_netlink_binary_parser_and_multitier_merge()
    test_2_proc_net_dev_parser()
    test_3_dt_invariance_across_25_50_100ms()
    test_4_change_triggered_zmq_pub_and_urgent_port_status()
    test_5_buffered_csv_writer_config_and_ebpf_fix()
    print("\nALL 5/5 KERNEL TELEMETRY TESTS PASSED!")


if __name__ == "__main__":
    main()
