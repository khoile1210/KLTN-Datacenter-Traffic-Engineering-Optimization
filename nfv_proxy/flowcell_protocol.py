"""Fast zero-overhead Ethernet/802.1Q/IPv4/TCP/UDP parser and VLAN tag helpers for NFV Proxy (WP07)."""

from dataclasses import dataclass
import socket
import struct
from typing import Optional, Tuple

ETH_TYPE_IPV4 = 0x0800
ETH_TYPE_VLAN = 0x8100
IPPROTO_TCP = 6
IPPROTO_UDP = 17

TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04

INGRESS_VLAN_BASE = 1000
EGRESS_VLAN_BASE = 2000


@dataclass(slots=True)
class ParsedPacket:
    """Lightweight view of a captured Ethernet frame without mutating L3/L4 payload."""
    raw_frame: bytes
    untagged_frame: bytes
    vlan_id: Optional[int]
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: int
    tcp_seq: int
    tcp_flags: int
    payload_len: int

    @property
    def flow_key(self) -> Tuple[str, str, int, int, int]:
        return (self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.proto)


def strip_vlan_tag(frame: bytes) -> Tuple[bytes, Optional[int], int]:
    """Strip IEEE 802.1Q tag if present and return (untagged_frame, vid, inner_eth_type)."""
    if len(frame) < 14:
        return frame, None, 0
    eth_type = struct.unpack("!H", frame[12:14])[0]
    if eth_type == ETH_TYPE_VLAN and len(frame) >= 18:
        tci, inner_type = struct.unpack("!HH", frame[14:18])
        vid = tci & 0x0FFF
        return frame[:12] + frame[16:], vid, inner_type
    return frame, None, eth_type


def inject_vlan_tag(untagged_frame: bytes, vid: int, pcp: int = 0) -> bytes:
    """Insert IEEE 802.1Q tag (TPID=0x8100) without touching IP/TCP headers or checksums."""
    if len(untagged_frame) < 14:
        return untagged_frame
    tci = ((pcp & 0x07) << 13) | (int(vid) & 0x0FFF)
    return untagged_frame[:12] + struct.pack("!HH", ETH_TYPE_VLAN, tci) + untagged_frame[12:]


def parse_ethernet_frame(frame: bytes) -> Optional[ParsedPacket]:
    """Parse raw Ethernet frame into L3/L4 fields; return None for non-IPv4/L4 or malformed frames."""
    if not frame or len(frame) < 34:
        return None
    untagged, vid, eth_type = strip_vlan_tag(frame)
    if eth_type != ETH_TYPE_IPV4 or len(untagged) < 34:
        return None

    l3_off = 14
    ver_ihl = untagged[l3_off]
    if (ver_ihl >> 4) != 4:
        return None
    ihl = (ver_ihl & 0x0F) * 4
    if ihl < 20 or len(untagged) < l3_off + ihl:
        return None

    ip_total_len = struct.unpack("!H", untagged[l3_off + 2:l3_off + 4])[0]
    proto = untagged[l3_off + 9]
    src_ip = socket.inet_ntoa(untagged[l3_off + 12:l3_off + 16])
    dst_ip = socket.inet_ntoa(untagged[l3_off + 16:l3_off + 20])

    l4_off = l3_off + ihl
    ip_end = min(len(untagged), l3_off + ip_total_len) if ip_total_len >= ihl else len(untagged)

    if proto == IPPROTO_TCP:
        if len(untagged) < l4_off + 20:
            return None
        s_pt, d_pt, seq, _ack, off_flags = struct.unpack("!HHIIH", untagged[l4_off:l4_off + 14])
        data_off = ((off_flags >> 12) & 0x0F) * 4
        if data_off < 20:
            data_off = 20
        payload_len = max(0, ip_end - (l4_off + data_off))
        return ParsedPacket(
            raw_frame=frame,
            untagged_frame=untagged,
            vlan_id=vid,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=s_pt,
            dst_port=d_pt,
            proto=proto,
            tcp_seq=seq,
            tcp_flags=(off_flags & 0x3F),
            payload_len=payload_len,
        )

    if proto == IPPROTO_UDP:
        if len(untagged) < l4_off + 8:
            return None
        s_pt, d_pt = struct.unpack("!HH", untagged[l4_off:l4_off + 4])
        payload_len = max(0, ip_end - (l4_off + 8))
        return ParsedPacket(
            raw_frame=frame,
            untagged_frame=untagged,
            vlan_id=vid,
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=s_pt,
            dst_port=d_pt,
            proto=proto,
            tcp_seq=0,
            tcp_flags=0,
            payload_len=payload_len,
        )

    return None
