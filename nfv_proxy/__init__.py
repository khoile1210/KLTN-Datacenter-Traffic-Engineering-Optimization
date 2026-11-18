"""
In-Network NFV Proxy Package (WP07):
- IngressFlowcellSlicer: 64KB Flowcell-boundary Weighted Deficit Round-Robin (WDRR) spraying via 802.1Q in_port split.
- EgressSlidingReassembler: TCP Sequence-number sliding reorder buffer eliminating 3-DupACK cwnd collapse.
"""

from .flowcell_protocol import ParsedPacket, inject_vlan_tag, parse_ethernet_frame, strip_vlan_tag
from .ingress_slicer import IngressFlowcellSlicer
from .egress_reassembler import EgressSlidingReassembler

__all__ = [
    "ParsedPacket",
    "parse_ethernet_frame",
    "inject_vlan_tag",
    "strip_vlan_tag",
    "IngressFlowcellSlicer",
    "EgressSlidingReassembler",
]
