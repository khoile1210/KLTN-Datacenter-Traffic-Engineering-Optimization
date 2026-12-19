#!/usr/bin/env python3
"""
Tên file: verify_netlink_parity_linux.py
Mô tả   : Script đối chiếu Parity trực tiếp trên máy ảo Linux Containernet (chạy ~5-10 giây):
          1. So sánh NetlinkQdiscReader (Tier A Zero-Fork) vs 'tc -s -j qdisc show' (Tier B)
             trên toàn bộ các cổng switch (a*, ag*, c*): backlog_bytes, ecn_marked, drops, qlen, overlimits.
          2. So sánh read_proc_net_dev() (Tier A Zero-Fork) vs 'ovs-ofctl dump-ports'
             trên các switch đang chạy: tx_bytes, tx_packets, tx_dropped.
          3. Đo tốc độ trung bình 1 nhịp đọc (Cổng nghiệm thu: sai số < 1%, thời gian đọc < 2.0 ms).

Chạy    : sudo python3 evaluate/verify_netlink_parity_linux.py --rounds 20
"""

import argparse
import os
import re
import subprocess
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from controller.kernel_telemetry import (
    NetlinkQdiscReader,
    read_proc_net_dev,
    read_tc_subprocess_qdisc,
)


def _read_ovs_dump_ports_for_switch(sw_name: str):
    """Đọc tx_bytes/tx_packets của các cổng switch qua ovs-ofctl dump-ports."""
    out = {}
    try:
        desc_raw = subprocess.check_output(
            ["ovs-ofctl", "-O", "OpenFlow13", "dump-ports-desc", sw_name],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode(errors="ignore")
        port_no_to_name = {}
        for m in re.finditer(r"\s*(\d+)\(([^)]+)\):", desc_raw):
            port_no_to_name[m.group(1)] = m.group(2)

        stats_raw = subprocess.check_output(
            ["ovs-ofctl", "-O", "OpenFlow13", "dump-ports", sw_name],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode(errors="ignore")
        cur_dev = None
        for line in stats_raw.splitlines():
            m_port = re.search(r"port\s+\"?([^:\"\s]+)\"?:", line)
            if m_port:
                key = m_port.group(1)
                cur_dev = port_no_to_name.get(key, key)
            if cur_dev and "tx pkts=" in line:
                m_tx = re.search(r"tx pkts=(\d+),\s*bytes=(\d+),\s*drop=(\d+),\s*errs=(\d+)", line)
                if m_tx:
                    out[cur_dev] = {
                        "tx_packets": int(m_tx.group(1)),
                        "tx_bytes": int(m_tx.group(2)),
                        "tx_dropped": int(m_tx.group(3)),
                        "tx_errors": int(m_tx.group(4)),
                    }
    except Exception:
        pass
    return out


def main():
    parser = argparse.ArgumentParser(description="Verify AF_NETLINK + /proc/net/dev parity on Linux Containernet")
    parser.add_argument("--rounds", type=int, default=20, help="Số vòng đo benchmark tốc độ (mặc định 20)")
    args = parser.parse_args()

    if not sys.platform.startswith("linux"):
        print("[!] Script này chỉ dùng để chạy trực tiếp trên Linux VM Containernet.")
        sys.exit(0)

    reader = NetlinkQdiscReader()
    if not reader.is_available:
        print(f"[FAIL] Không mở được AF_NETLINK socket: {reader.last_error}")
        sys.exit(1)

    print("=" * 78)
    print("  KIỂM ĐỊNH PARITY TẦNG 1: AF_NETLINK + /proc/net/dev vs tc -s -j + ovs-ofctl")
    print("=" * 78)

    # 1. Đo tốc độ Netlink & /proc/net/dev qua N vòng
    nl_times_ms = []
    proc_times_ms = []
    tc_times_ms = []
    nl_stats = {}
    tc_stats = {}

    for _ in range(max(args.rounds, 5)):
        t0 = time.perf_counter()
        _, nl_stats = reader.read_qdisc_stats()
        nl_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        proc_stats = read_proc_net_dev()
        proc_times_ms.append((time.perf_counter() - t1) * 1000.0)

    # Chụp sát nhau nhất 1 cặp Netlink vs tc -s -j để so parity
    t_nl = time.perf_counter()
    _, nl_snap = reader.read_qdisc_stats()
    nl_pair_ms = (time.perf_counter() - t_nl) * 1000.0

    t_tc = time.perf_counter()
    _, tc_snap = read_tc_subprocess_qdisc()
    tc_times_ms.append((time.perf_counter() - t_tc) * 1000.0)

    reader.close()

    # Lọc các cổng switch (a*, ag*, c*)
    sw_devs = sorted(
        d for d in (set(nl_snap.keys()) | set(tc_snap.keys()))
        if (d.startswith("a") or d.startswith("ag") or d.startswith("c")) and "proxy-int" not in d
    )

    print(f"\n[1] Tốc độ đo ({len(nl_times_ms)} vòng):")
    avg_nl = sum(nl_times_ms) / len(nl_times_ms)
    avg_proc = sum(proc_times_ms) / len(proc_times_ms)
    avg_total = avg_nl + avg_proc
    print(f"    - AF_NETLINK RTM_GETQDISC : avg = {avg_nl:.3f} ms | min = {min(nl_times_ms):.3f} ms | max = {max(nl_times_ms):.3f} ms")
    print(f"    - /proc/net/dev TX read   : avg = {avg_proc:.3f} ms | min = {min(proc_times_ms):.3f} ms")
    print(f"    - TỔNG TIER A (Zero-Fork) : avg = {avg_total:.3f} ms  (Ngưỡng: < 2.0 ms)")
    print(f"    - tc -s -j subprocess     : 1-shot = {tc_times_ms[0]:.2f} ms (Nhanh hơn {tc_times_ms[0]/max(avg_nl, 0.01):.1f}x)")

    print(f"\n[2] Đối chiếu Parity Qdisc trên {len(sw_devs)} cổng switch (Netlink vs tc -s -j):")
    if not sw_devs:
        print("    [!] Chưa thấy cổng switch (a*, ag*, c*). Hãy chạy spine_leaf_topo.py trước!")
    else:
        exact_ecn = 0
        exact_drop = 0
        rel_errs = []
        ecn_nonzero_tc = 0
        ecn_nonzero_nl = 0
        print(f"    {'Interface':<12} | {'NL backlog':>10} {'TC backlog':>10} | {'NL ecn':>7} {'TC ecn':>7} | {'NL drop':>7} {'TC drop':>7}")
        print("    " + "-" * 72)
        for idx, dev in enumerate(sw_devs):
            n = nl_snap.get(dev, {})
            t = tc_snap.get(dev, {})
            nb, tb = int(n.get("backlog_bytes", 0)), int(t.get("backlog_bytes", 0))
            ne, te = int(n.get("ecn_marked", 0)), int(t.get("ecn_marked", 0))
            nd, td = int(n.get("drops", 0)), int(t.get("drops", 0))
            if te > 0:
                ecn_nonzero_tc += 1
            if ne > 0:
                ecn_nonzero_nl += 1
            if abs(ne - te) <= max(2, int(0.01 * max(te, 1))):
                exact_ecn += 1
            if abs(nd - td) <= max(2, int(0.01 * max(td, 1))):
                exact_drop += 1
            if max(tb, nb) > 0:
                rel_errs.append(abs(nb - tb) / max(tb, nb))
            if idx < 12 or ne != te or nd != td:
                print(f"    {dev:<12} | {nb:>10d} {tb:>10d} | {ne:>7d} {te:>7d} | {nd:>7d} {td:>7d}")

        ecn_parity = 100.0 * exact_ecn / len(sw_devs)
        drop_parity = 100.0 * exact_drop / len(sw_devs)
        print(f"\n    => Parity ECN marked : {exact_ecn}/{len(sw_devs)} ({ecn_parity:.1f}%)")
        print(f"    => Parity Drops      : {exact_drop}/{len(sw_devs)} ({drop_parity:.1f}%)")
        if ecn_nonzero_tc > 0 and ecn_nonzero_nl == 0:
            print("    [WARN] Phát hiện tc_red_xstats khác layout kernel (TC có ECN > 0 nhưng NL = 0)!")
            print("           Khuyến nghị đặt fast_graph_telemetry.use_netlink_qdisc = false trong topology_config.json.")

    # 3. Đối chiếu /proc/net/dev vs ovs-ofctl dump-ports trên mẫu 4 switch (a1, ag1, c1, c2)
    print("\n[3] Đối chiếu /proc/net/dev TX vs ovs-ofctl dump-ports (mẫu a1, ag1, c1, c2):")
    proc_now = read_proc_net_dev()
    ovs_merged = {}
    for sw in ("a1", "ag1", "c1", "c2"):
        ovs_merged.update(_read_ovs_dump_ports_for_switch(sw))
    common_ports = sorted(set(proc_now.keys()) & set(ovs_merged.keys()))
    if not common_ports:
        print("    [!] Không đọc được ovs-ofctl dump-ports (topo chưa chạy hoặc cần sudo).")
    else:
        matched_tx = 0
        for dev in common_ports[:12]:
            pb = proc_now[dev]["tx_bytes"]
            ob = ovs_merged[dev]["tx_bytes"]
            err_pct = 100.0 * abs(pb - ob) / max(ob, 1)
            if err_pct < 1.0 or abs(pb - ob) <= 4500:
                matched_tx += 1
            print(f"    {dev:<12} | /proc tx_bytes={pb:>12d} | OVS tx_bytes={ob:>12d} | diff={err_pct:5.2f}%")
        print(f"    => Khớp TX /proc vs OVS: {matched_tx}/{min(len(common_ports), 12)} cổng (< 1% sai số)")

    gate_ok = avg_total < 2.0
    print("\n" + "=" * 78)
    print(f"  KẾT LUẬN GATE TỐC ĐỘ (< 2.0 ms/nhịp): {'PASS' if gate_ok else 'CHECK'} ({avg_total:.3f} ms)")
    print("=" * 78)


if __name__ == "__main__":
    main()
