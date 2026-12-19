#!/usr/bin/env python3
"""
Tên file: ebpf_early_sidecar.py
Mô tả   : Userspace Sidecar cho TTS #10 (eBPF tc-bpf clsact + BPF_MAP_TYPE_RINGBUF):
          - Đọc sự kiện EVT_WAKE / EVT_BURST_CEILING / EVT_GATE_HIT từ kernel C.
          - Quản lý timer-wheel `heapq` chính xác cho cửa sổ 10ms + 10ms = 20ms (chốt chống Feature Drift #10A).
          - Trích xuất đủ 13 đặc trưng chuẩn LightGBM 13f từ struct ebpf_early_biflow_t.
          - Hỗ trợ ShadowModeParityAuditor kiểm định đối chiếu song song với Ryu Tap (N >= 2,000 luồng).
          - Tự động Fallback sạch (is_active=False -> chuyển về fast_openflow) trên Windows hoặc Linux không có root/libbpf.
"""

import heapq
import os
import platform
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple


LIGHTGBM_13F_FEATURES = [
    "fin_rst_seen",
    "tot_obs_bytes",
    "delta_bytes_tail",
    "tot_obs_pkts",
    "syn_ack_rtt_ms",
    "tail_finished_early",
    "tail_byte_rate",
    "non_mss_data_pkts",
    "tail_vs_early_ratio",
    "smeansz",
    "dur",
    "pkt_rate",
    "Dload",
]


def _int_to_ipv4(ip_int: int) -> str:
    return socket.inet_ntoa(struct.pack("!I", int(ip_int) & 0xFFFFFFFF))


def compute_13f_from_ebpf_record(
    rec: Dict,
    beat1_ms: float = 10.0,
    beat2_ms: float = 10.0,
    harvest_ts_ns: Optional[int] = None,
) -> Dict:
    """
    Chuyển đổi bản ghi thô từ `ebpf_early_biflow_t` thành bản tin EARLY_FLOW_STATS
    chứa đầy đủ 13 đặc trưng chuẩn của LightGBM 13f (khớp 100% preprocess.py).
    """
    b1_sb = max(int(rec.get("b1_sbytes", 0)), 0)
    b1_db = max(int(rec.get("b1_dbytes", 0)), 0)
    b1_sp = max(int(rec.get("b1_spkts", 0)), 1 if b1_sb > 0 else 0)
    b1_dp = max(int(rec.get("b1_dpkts", 0)), 0)
    tot_sb = max(int(rec.get("tot_sbytes", b1_sb)), b1_sb)
    tot_db = max(int(rec.get("tot_dbytes", b1_db)), b1_db)
    tot_sp = max(int(rec.get("tot_spkts", b1_sp)), b1_sp)
    tot_dp = max(int(rec.get("tot_dpkts", b1_dp)), b1_dp)

    t_syn = int(rec.get("t_syn_ns", 0) or 0)
    t_syn_ack = int(rec.get("t_syn_ack_ns", 0) or 0)
    t_wake = int(rec.get("t_wake_ns", 0) or 0)
    t_b1_end = int(rec.get("t_b1_end_ns", 0) or 0)
    t_last = int(rec.get("t_last_ns", 0) or 0)

    beat1_sec_nom = max(float(beat1_ms) / 1000.0, 1e-4)
    beat2_sec_nom = max(float(beat2_ms) / 1000.0, 1e-4)
    if t_wake > 0 and t_b1_end > t_wake:
        # Opus P0 #7 (Feature Drift #1): Dùng độ rộng cửa sổ quan sát >= beat1_sec_nom giống Ryu Tap,
        # tránh dur co về 1-2ms trên burst ngắn làm phóng đại pkt_rate & Dload tới 5x!
        b1_span = (t_b1_end - t_wake) / 1e9
        dur = max(min(max(b1_span, beat1_sec_nom), beat1_sec_nom * 1.5), beat1_sec_nom)
    else:
        dur = beat1_sec_nom

    if harvest_ts_ns is not None and t_wake > 0 and int(harvest_ts_ns) > t_wake:
        total_win_sec = max((int(harvest_ts_ns) - t_wake) / 1e9, dur + beat2_sec_nom * 0.5)
        tail_dur = max(total_win_sec - dur, 1e-4)
    else:
        tail_dur = beat2_sec_nom

    tot_b1 = b1_sb + b1_db
    tot_p1 = b1_sp + b1_dp
    tot_obs_bytes = tot_sb + tot_db
    tot_obs_pkts = tot_sp + tot_dp
    delta_bytes_tail = max(0, tot_obs_bytes - tot_b1)
    delta_pkts_tail = max(0, tot_obs_pkts - tot_p1)
    fin_rst_seen = 1 if int(rec.get("fin_rst_seen", 0)) else 0
    # Opus P0 #7 (Feature Drift #2): Chỉ đặt tail_finished_early = 1 khi thấy FIN/RST (giống Ryu Tap),
    # tuyệt đối không gán = 1 khi delta_bytes_tail == 0 do Client-Pull đang chờ RTT!
    tail_finished_early = 1 if fin_rst_seen else 0

    syn_ack_rtt_ms = 0.0
    if t_syn > 0 and t_syn_ack >= t_syn:
        syn_ack_rtt_ms = round((t_syn_ack - t_syn) / 1e6, 4)

    sload = round(b1_sb / dur, 2)
    dload = round(b1_db / dur, 2)
    smeansz = round(b1_sb / max(b1_sp, 1), 4)
    dmeansz = round(b1_db / max(b1_dp, 1), 4) if b1_dp > 0 else 0.0
    pkt_rate = round((b1_sp + b1_dp) / dur, 4)
    byte_rate = round(tot_b1 / dur, 4)
    tail_byte_rate = round(delta_bytes_tail / tail_dur, 4)
    # Khớp đúng công thức (delta_bytes_tail + 1.0) / (tot_b1 + 1.0) của preprocess.py
    tail_vs_early_ratio = round((delta_bytes_tail + 1.0) / (float(tot_b1) + 1.0), 6)

    src_ip = rec.get("src_ip") or _int_to_ipv4(int(rec.get("init_src_ip", 0)))
    dst_ip = rec.get("dst_ip") or _int_to_ipv4(int(rec.get("init_dst_ip", 0)))
    src_port = int(rec.get("init_src_port", rec.get("src_port", 0)))
    dst_port = int(rec.get("init_dst_port", rec.get("dst_port", 0)))
    proto = int(rec.get("proto", 6))

    return {
        "type": "EARLY_FLOW_STATS",
        "source": "ebpf_tc_ringbuf",
        "dpid": int(rec.get("dpid", 1)),
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "src_port": src_port,
        "dst_port": dst_port,
        "proto": proto,
        "sbytes": b1_sb,
        "dbytes": b1_db,
        "Spkts": b1_sp,
        "Dpkts": b1_dp,
        "dur": round(dur, 6),
        "Sload": sload,
        "Dload": dload,
        "smeansz": smeansz,
        "dmeansz": dmeansz,
        "pkt_rate": pkt_rate,
        "byte_rate": byte_rate,
        "fin_rst_seen": fin_rst_seen,
        "tot_obs_bytes": tot_obs_bytes,
        "delta_bytes_tail": delta_bytes_tail,
        "delta_pkts_tail": delta_pkts_tail,
        "tail_dur": round(tail_dur, 6),
        "tot_obs_pkts": tot_obs_pkts,
        "syn_ack_rtt_ms": syn_ack_rtt_ms,
        "tail_finished_early": tail_finished_early,
        "tail_byte_rate": tail_byte_rate,
        "non_mss_data_pkts": int(rec.get("b1_non_mss", 0)),
        "tail_vs_early_ratio": tail_vs_early_ratio,
        "ebpf_window_ms": round(float(beat1_ms) + float(beat2_ms), 2),
    }


class ShadowModeParityAuditor:
    """
    Cổng kiểm định Shadow-Mode Parity (#10A):
    So sánh song song quyết định của eBPF 13f (20ms) với Ryu Tap + nhãn hậu nghiệm thực tế.
    Ngưỡng đậu: Agreement >= 94%, Elephant Recall >= 96%, Pull Recall >= 95%, UDP Recall >= 95%, SM-Safe >= 99.5%.
    """

    def __init__(self):
        self.total = 0
        self.agree = 0
        self.ele_tot = 0
        self.ele_hit = 0
        self.pull_tot = 0
        self.pull_hit = 0
        self.udp_tot = 0
        self.udp_hit = 0
        self.sm_tot = 0
        self.sm_safe = 0

    def record(
        self,
        ebpf_pred: int,
        tap_pred: int,
        true_is_elephant: Optional[int] = None,
        is_pull: bool = False,
        proto: int = 6,
        is_small_mice: bool = False,
    ):
        self.total += 1
        if int(ebpf_pred) == int(tap_pred):
            self.agree += 1
        if true_is_elephant is not None:
            if int(true_is_elephant) == 1:
                self.ele_tot += 1
                if int(ebpf_pred) == 1:
                    self.ele_hit += 1
                if is_pull:
                    self.pull_tot += 1
                    if int(ebpf_pred) == 1:
                        self.pull_hit += 1
                if int(proto) == 17:
                    self.udp_tot += 1
                    if int(ebpf_pred) == 1:
                        self.udp_hit += 1
            elif is_small_mice:
                self.sm_tot += 1
                if int(ebpf_pred) == 0:
                    self.sm_safe += 1

    def report(self) -> Dict[str, float]:
        agr = (self.agree / max(self.total, 1)) * 100.0
        el_r = (self.ele_hit / max(self.ele_tot, 1)) * 100.0 if self.ele_tot > 0 else 100.0
        pl_r = (self.pull_hit / max(self.pull_tot, 1)) * 100.0 if self.pull_tot > 0 else 100.0
        ud_r = (self.udp_hit / max(self.udp_tot, 1)) * 100.0 if self.udp_tot > 0 else 100.0
        sm_s = (self.sm_safe / max(self.sm_tot, 1)) * 100.0 if self.sm_tot > 0 else 100.0
        passed = (agr >= 94.0 and el_r >= 96.0 and pl_r >= 95.0 and ud_r >= 95.0 and sm_s >= 99.5)
        return {
            "total": self.total,
            "agreement_pct": round(agr, 2),
            "elephant_recall_pct": round(el_r, 2),
            "pull_recall_pct": round(pl_r, 2),
            "udp_recall_pct": round(ud_r, 2),
            "sm_safe_pct": round(sm_s, 3),
            "parity_gate_passed": bool(passed),
        }


class EbpfEarlyFlowSidecar:
    """
    Quản lý vòng đời nạp `tc-bpf clsact` + `BPF_MAP_TYPE_RINGBUF` (10ms + 10ms = 20ms).
    Tự động hạ cấp sạch (is_active=False -> fallback fast_openflow) khi không ở trên Linux root >= 5.8.
    """

    def __init__(
        self,
        beat1_window_ms: float = 10.0,
        beat2_window_ms: float = 10.0,
        c_src_path: Optional[str] = None,
        on_early_flow_cb: Optional[Callable[[Dict], None]] = None,
        on_gate_hit_cb: Optional[Callable[[Dict], None]] = None,
    ):
        self.beat1_window_ms = max(float(beat1_window_ms), 2.0)
        self.beat2_window_ms = max(float(beat2_window_ms), 2.0)
        self.c_src_path = c_src_path or os.path.join(os.path.dirname(__file__), "ebpf_early_classifier.c")
        self.obj_path = os.path.splitext(self.c_src_path)[0] + ".o"
        self.on_early_flow_cb = on_early_flow_cb
        self.on_gate_hit_cb = on_gate_hit_cb
        self.is_active = False
        self.fallback_reason = ""
        self.attached_devs: List[str] = []
        self._timer_heap: List[Tuple[float, Tuple]] = []
        self._lock = threading.Lock()
        self.parity_auditor = ShadowModeParityAuditor()

    @staticmethod
    def check_linux_ebpf_support() -> Tuple[bool, str]:
        if not sys.platform.startswith("linux"):
            return False, f"non_linux_platform:{sys.platform}"
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            return False, "requires_root_cap_bpf"
        rel = platform.release().split("-")[0]
        try:
            parts = [int(x) for x in rel.split(".")[:2]]
            if tuple(parts) < (5, 8):
                return False, f"kernel_below_5_8:{rel}"
        except Exception:
            pass
        for tool in ("clang", "tc"):
            if subprocess.run(["which", tool], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
                return False, f"missing_tool:{tool}"
        return True, "ok"

    def try_start(self, host_facing_devs: Optional[List[str]] = None, disable_offloads: bool = True) -> bool:
        """Thử biên dịch/nạp tc-bpf clsact trên Linux; trả False (fallback an toàn) trên Windows/non-root."""
        ok, reason = self.check_linux_ebpf_support()
        if not ok:
            self.is_active = False
            self.fallback_reason = reason
            return False
        if not os.path.exists(self.c_src_path):
            self.is_active = False
            self.fallback_reason = "missing_c_source"
            return False
        try:
            if not os.path.exists(self.obj_path):
                cmd = [
                    "clang", "-O2", "-g", "-target", "bpf",
                    "-D__TARGET_ARCH_x86", "-c", self.c_src_path, "-o", self.obj_path,
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            for dev in (host_facing_devs or []):
                if disable_offloads:
                    subprocess.run(
                        ["ethtool", "-K", dev, "tso", "off", "gso", "off", "gro", "off"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                subprocess.run(["tc", "qdisc", "replace", "dev", dev, "clsact"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(
                    ["tc", "filter", "replace", "dev", dev, "ingress", "bpf", "da", "obj", self.obj_path, "sec", "classifier/ingress"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    ["tc", "filter", "replace", "dev", dev, "egress", "bpf", "da", "obj", self.obj_path, "sec", "classifier/egress"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                self.attached_devs.append(dev)
            self.is_active = True
            self.fallback_reason = ""
            return True
        except Exception as e:
            self.is_active = False
            self.fallback_reason = f"attach_failed:{e}"
            return False

    def schedule_wake_harvest(self, flow_key: Tuple, wake_ts: Optional[float] = None):
        """Đặt lịch timer-wheel heapq đúng (beat1_window_ms + beat2_window_ms = 20ms) cho luồng vừa thức dậy."""
        t0 = time.time() if wake_ts is None else float(wake_ts)
        due = t0 + (self.beat1_window_ms + self.beat2_window_ms) / 1000.0
        with self._lock:
            heapq.heappush(self._timer_heap, (due, flow_key))

    def pop_due_harvests(self, now_ts: Optional[float] = None) -> List[Tuple]:
        t = time.time() if now_ts is None else float(now_ts)
        due_keys = []
        with self._lock:
            while self._timer_heap and self._timer_heap[0][0] <= t:
                _, fk = heapq.heappop(self._timer_heap)
                due_keys.append(fk)
        return due_keys

    def stop(self):
        if sys.platform.startswith("linux"):
            for dev in list(self.attached_devs):
                try:
                    subprocess.run(["tc", "qdisc", "del", "dev", dev, "clsact"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except Exception:
                    pass
        self.attached_devs.clear()
        self.is_active = False
