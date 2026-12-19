#!/usr/bin/env python3
"""
Tên file: kernel_telemetry.py
Mô tả   : Bộ thu thập Viễn trắc Nhân Linux Không-Fork (Zero-Fork Kernel Telemetry)
          100% Python Standard Library (0 phụ thuộc bên ngoài) cho SDN-AI DCN:
          - Tier A (Linux Production, ~0.8-1.5 ms/nhịp):
            1. NetlinkQdiscReader: Đọc trực tiếp toàn bộ hàng đợi OVS/tc (htb -> netem -> red)
               qua raw AF_NETLINK (NETLINK_ROUTE, RTM_GETQDISC | NLM_F_DUMP), bóc tách nhị phân
               TCA_KIND, TCA_STATS2 -> TCA_STATS_QUEUE (gnet_stats_queue) & TCA_STATS_APP /
               TCA_XSTATS (tc_red_xstats.marked / early).
            2. read_proc_net_dev: Đọc trực tiếp bộ đếm TX/RX của các giao diện switch từ
               /proc/net/dev trong 1 lần mở tệp (~0.15-0.25 ms), khớp 1-1 với chiều Egress của
               cây qdisc htb -> netem -> red.
          - Tier B (Fallback Linux):
            Lùi an toàn về subprocess 'tc -s -j qdisc show' và ZMQ :6654 OFPPortStats nếu
            socket Netlink gặp sự cố hoặc bị tắt qua cấu hình topology_config.json.
          - Tier C (Windows / Unit Test):
            Trả về dữ liệu rỗng sạch, không ném ngoại lệ, đồng thời cung cấp hàm thuần túy
            parse_netlink_qdisc_messages() & parse_proc_net_dev_text() để kiểm thử nhị phân
            độc lập hệ điều hành.
"""

import json
import os
import socket
import struct
import subprocess
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ==============================================================================
# HẰNG SỐ LINUX NETLINK / RTNETLINK / GEN_STATS UAPI
# Tham chiếu: <linux/netlink.h>, <linux/rtnetlink.h>, <linux/gen_stats.h>, <linux/pkt_sched.h>
# ==============================================================================
AF_NETLINK = getattr(socket, "AF_NETLINK", 16)
NETLINK_ROUTE = getattr(socket, "NETLINK_ROUTE", 0)

# Netlink message types & flags
NLMSG_NOOP = 1
NLMSG_ERROR = 2
NLMSG_DONE = 3
NLMSG_OVERRUN = 4

NLM_F_REQUEST = 0x0001
NLM_F_MULTI = 0x0002
NLM_F_ROOT = 0x0100
NLM_F_MATCH = 0x0200
NLM_F_DUMP = NLM_F_ROOT | NLM_F_MATCH  # 0x0300

# RTNetlink Traffic Control Qdisc message types
RTM_NEWQDISC = 36
RTM_DELQDISC = 37
RTM_GETQDISC = 38

# Top-level TCA_* attribute types (<linux/rtnetlink.h>)
TCA_UNSPEC = 0
TCA_KIND = 1
TCA_OPTIONS = 2
TCA_STATS = 3
TCA_XSTATS = 4
TCA_RATE = 5
TCA_FCNT = 6
TCA_STATS2 = 7

# Nested TCA_STATS_* attribute types inside TCA_STATS2 (<linux/gen_stats.h>)
TCA_STATS_UNSPEC = 0
TCA_STATS_BASIC = 1
TCA_STATS_RATE_EST = 2
TCA_STATS_QUEUE = 3
TCA_STATS_APP = 4
TCA_STATS_RATE_EST64 = 5

NLA_TYPE_MASK = 0x3FFF  # Loại bỏ cờ NLA_F_NESTED (0x8000) và NLA_F_NET_BYTEORDER (0x4000)

# Struct formats (little-endian chuẩn x86_64 / ARM64 Linux)
NLMSGHDR_FMT = "<IHHII"        # 16 bytes: len, type, flags, seq, pid
NLMSGHDR_SIZE = struct.calcsize(NLMSGHDR_FMT)

TCMSG_FMT = "<BBHiIII"         # 20 bytes: family, pad1, pad2, ifindex, handle, parent, info
TCMSG_SIZE = struct.calcsize(TCMSG_FMT)

RTAHDR_FMT = "<HH"             # 4 bytes: rta_len, rta_type
RTAHDR_SIZE = struct.calcsize(RTAHDR_FMT)

GNET_STATS_QUEUE_FMT = "<IIIII"    # 20 bytes: qlen, backlog, drops, requeues, overlimits
GNET_STATS_QUEUE_SIZE = struct.calcsize(GNET_STATS_QUEUE_FMT)

TC_RED_XSTATS_FMT = "<IIII"        # 16 bytes: early, pdrop, other, marked
TC_RED_XSTATS_SIZE = struct.calcsize(TC_RED_XSTATS_FMT)

TC_STATS_LEGACY_FMT = "<QIIIIIII"  # 36 bytes: bytes, packets, drops, overlimits, bps, pps, qlen, backlog
TC_STATS_LEGACY_SIZE = struct.calcsize(TC_STATS_LEGACY_FMT)


def _align4(length: int) -> int:
    """Căn lề 4-byte chuẩn NLMSG_ALIGN / RTA_ALIGN / NLA_ALIGN của Linux Netlink."""
    return (length + 3) & ~3


def _iter_rtattrs(buf: bytes, start: int, end: int):
    """Duyệt các cặp (rta_type_masked, payload_bytes) trong vùng đệm Netlink."""
    off = start
    while off + RTAHDR_SIZE <= end:
        rta_len, rta_type = struct.unpack_from(RTAHDR_FMT, buf, off)
        if rta_len < RTAHDR_SIZE or (off + rta_len) > end:
            break
        val_start = off + RTAHDR_SIZE
        val_end = off + rta_len
        yield (rta_type & NLA_TYPE_MASK), buf[val_start:val_end]
        step = _align4(rta_len)
        if step <= 0:
            break
        off += step


def _merge_qdisc_record(parsed_stats: Dict[str, dict], dev: str, rec: dict) -> None:
    """
    Gộp thông minh các tầng qdisc (htb -> netem -> red) trên cùng một cổng dev
    để bảo toàn đồng thời ecn_marked của RED và backlog_bytes/overlimits/drops của HTB/netem.
    Khớp 100% ngữ nghĩa gốc của OVSQueueTelemetryCollectorThread.
    """
    prev_dev = parsed_stats.get(dev)
    if prev_dev is None:
        parsed_stats[dev] = dict(rec)
        return

    kind = str(rec.get("qdisc_kind", ""))
    if kind == "red":
        prev_dev["qdisc_kind"] = "red"
    prev_dev["backlog_bytes"] = max(int(prev_dev.get("backlog_bytes", 0)), int(rec.get("backlog_bytes", 0)))
    prev_dev["backlog_packets"] = max(int(prev_dev.get("backlog_packets", 0)), int(rec.get("backlog_packets", 0)))
    prev_dev["qlen"] = max(int(prev_dev.get("qlen", 0)), int(rec.get("qlen", 0)))
    prev_dev["drops"] = max(int(prev_dev.get("drops", 0)), int(rec.get("drops", 0)))
    prev_dev["ecn_marked"] = max(int(prev_dev.get("ecn_marked", 0)), int(rec.get("ecn_marked", 0)))
    prev_dev["overlimits"] = max(int(prev_dev.get("overlimits", 0)), int(rec.get("overlimits", 0)))


def parse_netlink_qdisc_chunk(
    raw_bytes: bytes,
    ifindex_to_name: Dict[int, str],
    timestamp_str: str = "",
) -> Tuple[List[dict], Dict[str, dict], bool, Optional[int], List[int]]:
    """
    Giải mã 1 gói/khối nhị phân Netlink trả về từ RTM_GETQDISC | NLM_F_DUMP.

    Trả về:
        (records, parsed_stats, saw_done, nl_error_code, unknown_ifindices)
    """
    records: List[dict] = []
    parsed_stats: Dict[str, dict] = {}
    saw_done = False
    nl_error_code: Optional[int] = None
    unknown_ifindices: List[int] = []

    buf_len = len(raw_bytes)
    off = 0
    while off + NLMSGHDR_SIZE <= buf_len:
        nl_len, nl_type, _nl_flags, _nl_seq, _nl_pid = struct.unpack_from(NLMSGHDR_FMT, raw_bytes, off)
        if nl_len < NLMSGHDR_SIZE or (off + nl_len) > buf_len:
            break

        msg_end = off + nl_len
        if nl_type == NLMSG_DONE:
            saw_done = True
            break
        elif nl_type == NLMSG_ERROR:
            if off + NLMSGHDR_SIZE + 4 <= msg_end:
                err_code = struct.unpack_from("<i", raw_bytes, off + NLMSGHDR_SIZE)[0]
                if err_code != 0:
                    nl_error_code = err_code
            saw_done = True
            break
        elif nl_type == RTM_NEWQDISC:
            tc_off = off + NLMSGHDR_SIZE
            if tc_off + TCMSG_SIZE <= msg_end:
                _fam, _p1, _p2, ifindex, _handle, _parent, _info = struct.unpack_from(
                    TCMSG_FMT, raw_bytes, tc_off
                )
                dev = ifindex_to_name.get(ifindex, "")
                if not dev:
                    if ifindex > 0:
                        unknown_ifindices.append(ifindex)
                elif dev != "lo":
                    kind = ""
                    backlog_b = 0
                    qlen = 0
                    drops = 0
                    overlimits = 0
                    has_queue_stats2 = False
                    red_marked = 0
                    red_early = 0
                    legacy_stats: Optional[Tuple[int, int, int, int]] = None

                    attr_start = tc_off + TCMSG_SIZE
                    for rta_type, payload in _iter_rtattrs(raw_bytes, attr_start, msg_end):
                        if rta_type == TCA_KIND:
                            kind = payload.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
                        elif rta_type == TCA_STATS2:
                            for sub_type, sub_val in _iter_rtattrs(payload, 0, len(payload)):
                                if sub_type == TCA_STATS_QUEUE and len(sub_val) >= GNET_STATS_QUEUE_SIZE:
                                    q_qlen, q_backlog, q_drops, _q_req, q_over = struct.unpack_from(
                                        GNET_STATS_QUEUE_FMT, sub_val, 0
                                    )
                                    qlen = int(q_qlen)
                                    backlog_b = int(q_backlog)
                                    drops = int(q_drops)
                                    overlimits = int(q_over)
                                    has_queue_stats2 = True
                                elif sub_type == TCA_STATS_APP and len(sub_val) >= TC_RED_XSTATS_SIZE:
                                    # Lưu tạm; chỉ áp dụng khi kind == "red"
                                    early, _pdrop, _other, marked = struct.unpack_from(
                                        TC_RED_XSTATS_FMT, sub_val, 0
                                    )
                                    red_marked = max(red_marked, int(marked))
                                    red_early = max(red_early, int(early))
                        elif rta_type == TCA_XSTATS and len(payload) >= TC_RED_XSTATS_SIZE:
                            early, _pdrop, _other, marked = struct.unpack_from(
                                TC_RED_XSTATS_FMT, payload, 0
                            )
                            red_marked = max(red_marked, int(marked))
                            red_early = max(red_early, int(early))
                        elif rta_type == TCA_STATS and len(payload) >= TC_STATS_LEGACY_SIZE:
                            _b, _p, l_drops, l_over, _bps, _pps, l_qlen, l_backlog = struct.unpack_from(
                                TC_STATS_LEGACY_FMT, payload, 0
                            )
                            legacy_stats = (int(l_backlog), int(l_qlen), int(l_drops), int(l_over))

                    if not has_queue_stats2 and legacy_stats is not None:
                        backlog_b, qlen, drops, overlimits = legacy_stats

                    ecn_marked = int(red_marked or red_early) if kind == "red" else 0

                    rec = {
                        "timestamp": timestamp_str,
                        "interface": dev,
                        "qdisc_kind": kind,
                        "backlog_bytes": backlog_b,
                        "backlog_packets": qlen,
                        "qlen": qlen,
                        "drops": drops,
                        "ecn_marked": ecn_marked,
                        "overlimits": overlimits,
                    }
                    records.append(rec)
                    _merge_qdisc_record(parsed_stats, dev, rec)

        step = _align4(nl_len)
        if step <= 0:
            break
        off += step

    return records, parsed_stats, saw_done, nl_error_code, unknown_ifindices


def parse_netlink_qdisc_messages(
    raw_bytes: bytes,
    ifindex_to_name: Dict[int, str],
    timestamp_str: str = "",
) -> Tuple[List[dict], Dict[str, dict]]:
    """
    Hàm giải mã thuần túy bản tin nhị phân AF_NETLINK RTM_NEWQDISC (dùng chung cho Linux & Unit Test Windows).
    """
    records, parsed_stats, _saw_done, _err, _unk = parse_netlink_qdisc_chunk(
        raw_bytes, ifindex_to_name, timestamp_str=timestamp_str
    )
    return records, parsed_stats


def parse_proc_net_dev_text(
    text: str,
    allowed_prefixes: Optional[Sequence[str]] = ("a", "ag", "c"),
    allowed_devs: Optional[Iterable[str]] = None,
    exclude_substrings: Sequence[str] = ("proxy-int",),
) -> Dict[str, Dict[str, int]]:
    """
    Giải mã nội dung văn bản của /proc/net/dev thành từ điển bộ đếm TX/RX theo tên giao diện.
    Hàm thuần túy cho phép chạy unit test trên cả Windows và Linux.

    Định dạng chuẩn Linux /proc/net/dev (16 cột sau dấu ':'):
      RX (0..7): bytes, packets, errs, drop, fifo, frame, compressed, multicast
      TX (8..15): bytes, packets, errs, drop, fifo, colls, carrier, compressed
    """
    allowed_set = set(allowed_devs) if allowed_devs is not None else None
    result: Dict[str, Dict[str, int]] = {}
    lines = text.splitlines()
    for line in lines[2:]:
        if ":" not in line:
            continue
        dev_part, stats_part = line.split(":", 1)
        dev = dev_part.strip()
        if not dev or dev == "lo":
            continue
        if exclude_substrings and any(sub in dev for sub in exclude_substrings):
            continue
        if allowed_set is not None:
            if dev not in allowed_set:
                continue
        elif allowed_prefixes is not None:
            if not any(dev.startswith(pfx) for pfx in allowed_prefixes):
                continue

        cols = stats_part.split()
        if len(cols) < 16:
            continue
        try:
            result[dev] = {
                "rx_bytes": int(cols[0]),
                "rx_packets": int(cols[1]),
                "rx_errors": int(cols[2]),
                "rx_dropped": int(cols[3]),
                "tx_bytes": int(cols[8]),
                "tx_packets": int(cols[9]),
                "tx_errors": int(cols[10]),
                "tx_dropped": int(cols[11]),
            }
        except (ValueError, IndexError):
            continue
    return result


def read_proc_net_dev(
    proc_path: str = "/proc/net/dev",
    allowed_prefixes: Optional[Sequence[str]] = ("a", "ag", "c"),
    allowed_devs: Optional[Iterable[str]] = None,
    exclude_substrings: Sequence[str] = ("proxy-int",),
) -> Dict[str, Dict[str, int]]:
    """
    Đọc 1 lần duy nhất tệp /proc/net/dev (~0.15-0.25 ms trên Linux) và trả về bộ đếm TX/RX.
    Trả về {} sạch trên Windows hoặc nếu tệp không tồn tại.
    """
    if not os.path.exists(proc_path):
        return {}
    try:
        with open(proc_path, "r", encoding="ascii", errors="ignore") as f:
            text = f.read()
        return parse_proc_net_dev_text(
            text,
            allowed_prefixes=allowed_prefixes,
            allowed_devs=allowed_devs,
            exclude_substrings=exclude_substrings,
        )
    except Exception:
        return {}


class NetlinkQdiscReader:
    """
    Đọc toàn bộ thống kê qdisc nhân Linux (htb -> netem -> red) qua 1 socket AF_NETLINK giữ sống.
    Không fork tiến trình con, tốn ~0.6-1.2 ms cho ~80 qdisc trên Containernet.
    """

    def __init__(self, rcvbuf_bytes: int = 2 * 1024 * 1024, timeout_sec: float = 0.2):
        self._sock: Optional[socket.socket] = None
        self._seq: int = 1
        self._pid: int = os.getpid() & 0xFFFFFFFF
        self._ifindex_to_name: Dict[int, str] = {}
        self._last_ifmap_refresh: float = 0.0
        self._available: bool = False
        self._last_error: str = ""

        if sys.platform.startswith("linux") and hasattr(socket, "AF_NETLINK"):
            try:
                sock = socket.socket(AF_NETLINK, socket.SOCK_RAW, NETLINK_ROUTE)
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, int(rcvbuf_bytes))
                except Exception:
                    pass
                sock.settimeout(float(timeout_sec))
                sock.bind((0, 0))
                self._pid = int(sock.getsockname()[0])
                self._sock = sock
                self.refresh_ifindex_map()
                self._available = True
            except Exception as exc:
                self._last_error = str(exc)
                self.close()

    @property
    def is_available(self) -> bool:
        return bool(self._available and self._sock is not None)

    @property
    def last_error(self) -> str:
        return self._last_error

    def refresh_ifindex_map(self) -> Dict[int, str]:
        """Làm mới ánh xạ ifindex -> dev_name từ nhân Linux (socket.if_nameindex hoặc /sys/class/net)."""
        mapping: Dict[int, str] = {}
        try:
            if hasattr(socket, "if_nameindex"):
                for idx, name in socket.if_nameindex():
                    mapping[int(idx)] = str(name)
        except Exception:
            pass

        if not mapping and os.path.isdir("/sys/class/net"):
            try:
                for dev in os.listdir("/sys/class/net"):
                    idx_path = os.path.join("/sys/class/net", dev, "ifindex")
                    try:
                        with open(idx_path, "r", encoding="ascii") as f:
                            mapping[int(f.read().strip())] = dev
                    except Exception:
                        continue
            except Exception:
                pass

        if mapping:
            self._ifindex_to_name = mapping
            self._last_ifmap_refresh = time.time()
        return self._ifindex_to_name

    def _build_getqdisc_dump_request(self) -> bytes:
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        if self._seq == 0:
            self._seq = 1
        nl_len = NLMSGHDR_SIZE + TCMSG_SIZE
        hdr = struct.pack(
            NLMSGHDR_FMT,
            nl_len,
            RTM_GETQDISC,
            NLM_F_REQUEST | NLM_F_DUMP,
            self._seq,
            self._pid,
        )
        tc = struct.pack(TCMSG_FMT, socket.AF_UNSPEC, 0, 0, 0, 0, 0, 0)
        return hdr + tc

    def read_qdisc_stats(self, timestamp_str: str = "") -> Tuple[List[dict], Dict[str, dict]]:
        """
        Gửi 1 yêu cầu RTM_GETQDISC | NLM_F_DUMP và giải mã toàn bộ danh sách qdisc trong kernel.
        """
        if not self.is_available or self._sock is None:
            return [], {}

        now = time.time()
        if (not self._ifindex_to_name) or (now - self._last_ifmap_refresh >= 5.0):
            self.refresh_ifindex_map()

        req = self._build_getqdisc_dump_request()
        self._sock.sendall(req)

        chunks: List[bytes] = []
        all_records: List[dict] = []
        merged_stats: Dict[str, dict] = {}
        unknown_found = False

        # Đọc đa khung cho tới NLMSG_DONE
        max_reads = 256
        for _ in range(max_reads):
            data = self._sock.recv(262144)
            if not data:
                break
            chunks.append(data)
            recs, stats, saw_done, err_code, unk = parse_netlink_qdisc_chunk(
                data, self._ifindex_to_name, timestamp_str=timestamp_str
            )
            if err_code is not None:
                raise OSError(f"Netlink RTM_GETQDISC error code: {err_code}")
            if unk:
                unknown_found = True
            all_records.extend(recs)
            for dev, rec in stats.items():
                _merge_qdisc_record(merged_stats, dev, rec)
            if saw_done:
                break

        # Nếu có giao diện mới tạo (ifindex lạ), làm mới map và giải mã lại đúng buffer vừa nhận (0 syscall gửi thêm)
        if unknown_found and chunks:
            self.refresh_ifindex_map()
            all_records, merged_stats = parse_netlink_qdisc_messages(
                b"".join(chunks), self._ifindex_to_name, timestamp_str=timestamp_str
            )

        return all_records, merged_stats

    def close(self) -> None:
        self._available = False
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


def read_tc_subprocess_qdisc(timestamp_str: str = "", timeout_sec: float = 2.0) -> Tuple[List[dict], Dict[str, dict]]:
    """
    Tier B Fallback: Truy vấn batch 'tc -s -j qdisc show' và gộp đa tầng htb -> netem -> red.
    """
    cmd = ["tc", "-s", "-j", "qdisc", "show"]
    raw = subprocess.check_output(cmd, shell=False, stderr=subprocess.DEVNULL, timeout=timeout_sec).decode()
    qdisc_data = json.loads(raw)
    records: List[dict] = []
    parsed_stats: Dict[str, dict] = {}

    for entry in qdisc_data:
        dev = entry.get("dev", "")
        if not dev or dev == "lo":
            continue
        kind = entry.get("kind", "")
        backlog_b = int(entry.get("backlog", 0) or 0)
        qlen = int(entry.get("qlen", 0) or 0)
        drops = int(entry.get("drops", 0) or 0)
        overlimits = int(entry.get("overlimits", 0) or 0)

        options = entry.get("options", {})
        opt_marked = 0
        if isinstance(options, dict):
            opt_marked = (
                options.get("marked")
                or options.get("early")
                or options.get("ecn_mark")
                or 0
            )
        ecn_marked = int(
            opt_marked
            or entry.get("marked")
            or entry.get("early")
            or entry.get("ecn_mark")
            or 0
        )

        rec = {
            "timestamp": timestamp_str,
            "interface": dev,
            "qdisc_kind": kind,
            "backlog_bytes": backlog_b,
            "backlog_packets": qlen,
            "qlen": qlen,
            "drops": drops,
            "ecn_marked": ecn_marked,
            "overlimits": overlimits,
        }
        records.append(rec)
        _merge_qdisc_record(parsed_stats, dev, rec)

    return records, parsed_stats


class KernelTelemetryCollector:
    """
    Bộ điều phối Fallback 3 tầng tự động cho viễn trắc hàng đợi và bộ đếm cổng:
      - Tier A (Linux Production): AF_NETLINK Zero-Fork + /proc/net/dev
      - Tier B (Fallback Linux): subprocess('tc -s -j') + ZMQ :6654 OFPPortStats
      - Tier C (Windows / Unit Test): Trả về rỗng sạch, không ném ngoại lệ
    """

    def __init__(
        self,
        use_netlink_qdisc: bool = True,
        use_proc_net_dev: bool = True,
        proc_net_dev_path: str = "/proc/net/dev",
        max_consecutive_netlink_errors: int = 3,
    ):
        self.use_netlink_qdisc = bool(use_netlink_qdisc)
        self.use_proc_net_dev = bool(use_proc_net_dev)
        self.proc_net_dev_path = str(proc_net_dev_path)
        self.max_consecutive_netlink_errors = max(int(max_consecutive_netlink_errors), 1)
        self._nl_error_streak = 0
        self._is_linux = sys.platform.startswith("linux")

        self.netlink_reader: Optional[NetlinkQdiscReader] = None
        if self._is_linux and self.use_netlink_qdisc:
            reader = NetlinkQdiscReader()
            if reader.is_available:
                self.netlink_reader = reader
            else:
                reader.close()

        self._proc_available = bool(
            self._is_linux and self.use_proc_net_dev and os.path.exists(self.proc_net_dev_path)
        )

    @property
    def qdisc_backend_name(self) -> str:
        if self.netlink_reader is not None and self.netlink_reader.is_available:
            return "Tier A: AF_NETLINK Zero-Fork"
        if self._is_linux:
            return "Tier B: Fallback tc subprocess"
        return "Tier C: Windows/Mock (Inactive)"

    @property
    def port_backend_name(self) -> str:
        if self._proc_available:
            return "Tier A: /proc/net/dev TX Zero-Fork"
        if self._is_linux:
            return "Tier B: ZMQ :6654 OFPPortStats"
        return "Tier C: Windows/Mock (ZMQ Fallback)"

    def read_qdisc(self, timestamp_str: str = "") -> Tuple[List[dict], Dict[str, dict]]:
        if not self._is_linux:
            return [], {}

        if self.netlink_reader is not None and self.netlink_reader.is_available:
            try:
                recs, stats = self.netlink_reader.read_qdisc_stats(timestamp_str=timestamp_str)
                self._nl_error_streak = 0
                return recs, stats
            except Exception:
                self._nl_error_streak += 1
                if self._nl_error_streak >= self.max_consecutive_netlink_errors:
                    self.netlink_reader.close()
                    self.netlink_reader = None

        try:
            return read_tc_subprocess_qdisc(timestamp_str=timestamp_str)
        except Exception:
            return [], {}

    def read_port_counters(
        self,
        allowed_prefixes: Optional[Sequence[str]] = ("a", "ag", "c"),
        allowed_devs: Optional[Iterable[str]] = None,
    ) -> Dict[str, Dict[str, int]]:
        if not self._proc_available:
            return {}
        return read_proc_net_dev(
            proc_path=self.proc_net_dev_path,
            allowed_prefixes=allowed_prefixes,
            allowed_devs=allowed_devs,
        )

    def close(self) -> None:
        if self.netlink_reader is not None:
            self.netlink_reader.close()
            self.netlink_reader = None
