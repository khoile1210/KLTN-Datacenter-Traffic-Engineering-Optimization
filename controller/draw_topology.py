#!/usr/bin/env python3
"""
Tên file: draw_topology.py
Mô tả   : Vẽ sơ đồ kiến trúc Topology Multi-tier Spine-Leaf Docker DCN (Containernet)
          dựa trên controller/spine_leaf_topo.py và controller/topology_config.json.
          Tạo ảnh chất lượng cao 300 DPI (PNG), vector (SVG), và cập nhật .Assets.
Chạy    : python controller/draw_topology.py
"""

# 1. Standard library
import json
import os
import sys

# 2. Third-party
import matplotlib
os.environ['MPLCONFIGDIR'] = os.environ.get('TEMP', 'C:/Users/USER/AppData/Local/Temp')
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Khai báo tập trung đường dẫn tệp cấu hình và đích xuất sơ đồ topology
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "topology_config.json")
OUTPUT_PNG = os.path.join(BASE_DIR, "topology.png")
OUTPUT_SVG = os.path.join(BASE_DIR, "topology.svg")
ASSETS_PNG = os.path.abspath(os.path.join(BASE_DIR, "..", ".Assets", "spine_leaf_topology.png"))


def load_config():
    """
    Tác dụng  : Nạp thông số kiến trúc mạng từ topology_config.json.
    Mô tả     : Kiểm tra tệp cấu hình tồn tại, đọc và parse định dạng JSON;
                trả về dictionary rỗng nếu tệp bị thiếu hoặc có lỗi cú pháp.
    Gọi bởi   : draw_topology() trước khi khởi tạo kích thước và thông số đồ họa.
    Đầu vào   : None.
    Đầu ra    : dict — Dữ liệu cấu hình topology.
    """
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            # [CHANGED] Ghi log cảnh báo khi gặp sự cố đọc file cấu hình JSON
            print(f"[!] Warning reading config: {e}")
    return {}


def draw_topology():
    """
    Tác dụng  : Khởi tạo và kết xuất toàn bộ sơ đồ kiến trúc Spine-Leaf DCN.
    Mô tả     : Vẽ các tầng Core, Aggregation, Access, 32 Host containers, Gateway
                và kênh điều khiển OpenFlow; xuất file PNG 300 DPI và vector SVG.
    Gọi bởi   : Khối __main__ khi thực thi script trực tiếp.
    Đầu vào   : None.
    Đầu ra    : None.
    """
    cfg = load_config()

    # Kích thước khung hình tỷ lệ 16:9 cực rộng để hiển thị rõ 32 Hosts
    fig_w, fig_h = 28, 16.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc") # Nền Slate 50 hiện đại

    # -------------------------------------------------------------
    # 0. HEADER & TITLE BANNER
    # -------------------------------------------------------------
    header_box = FancyBboxPatch(
        (2.0, 91.8), 96.0, 6.8,
        boxstyle="round,pad=0.3,rounding_size=0.7",
        facecolor="#0f172a", edgecolor="#1e293b", linewidth=1.5, zorder=1
    )
    ax.add_patch(header_box)

    # Accent color line inside header
    accent_bar = FancyBboxPatch(
        (2.3, 91.9), 0.9, 6.6,
        boxstyle="round,pad=0.1,rounding_size=0.3",
        facecolor="#38bdf8", edgecolor="none", zorder=2
    )
    ax.add_patch(accent_bar)

    ax.text(
        4.2, 95.8, "DATACENTER SDN SPINE-LEAF ARCHITECTURE",
        fontsize=20, fontweight="bold", color="#ffffff", va="center"
    )
    ax.text(
        4.2, 93.3,
        "Containernet Docker DCN  •  Facebook Fabric Reference (Wedge 40 ToR + 6-pack CSW/FSW)  •  OpenFlow 1.3  •  RED/ECN Marking",
        fontsize=10.5, color="#94a3b8", va="center"
    )

    # Header badge info
    ax.text(
        96.2, 95.7, "3-TIER SPINE-LEAF FABRIC",
        fontsize=12, fontweight="bold", color="#38bdf8", ha="right", va="center"
    )
    ax.text(
        96.2, 93.4, "2 Core (Spine) | 4 Agg (Pod) | 8 Access (Leaf) | 32 Docker Hosts",
        fontsize=9.5, color="#cbd5e1", ha="right", va="center"
    )

    # -------------------------------------------------------------
    # 1. TỌA ĐỘ VÀ VÙNG QUY HOẠCH CÁC TẦNG (LAYERS)
    # -------------------------------------------------------------
    y_ctrl = 84.8
    y_inet = 84.8
    y_core = 72.8
    y_agg  = 54.5
    y_acc  = 35.5
    y_h_row1 = 20.0
    y_h_row2 = 11.5

    # CLUSTER 1 CONTAINER (Left)
    c1_box = FancyBboxPatch(
        (2.2, 4.0), 46.8, 55.5,
        boxstyle="round,pad=0.4,rounding_size=1.0",
        facecolor="#f0fdf4", edgecolor="#86efac", linewidth=1.8, linestyle="--", alpha=0.85, zorder=0
    )
    ax.add_patch(c1_box)

    # CLUSTER 1 TAB (Placed at top-left corner x=8.0 where no link lines ever cross)
    c1_tab = FancyBboxPatch(
        (3.5, 56.4), 14.0, 2.3,
        boxstyle="round,pad=0.2,rounding_size=0.4",
        facecolor="#dcfce7", edgecolor="#22c55e", linewidth=1.4, zorder=3
    )
    ax.add_patch(c1_tab)
    ax.text(
        10.5, 57.55, "CLUSTER 1 (POD 1)",
        fontsize=10.0, fontweight="bold", color="#15803d", ha="center", va="center", zorder=4
    )

    # CLUSTER 2 CONTAINER (Right)
    c2_box = FancyBboxPatch(
        (51.0, 4.0), 46.8, 55.5,
        boxstyle="round,pad=0.4,rounding_size=1.0",
        facecolor="#faf5ff", edgecolor="#d8b4fe", linewidth=1.8, linestyle="--", alpha=0.85, zorder=0
    )
    ax.add_patch(c2_box)

    # CLUSTER 2 TAB (Placed at top-right corner x=92.0 where no link lines ever cross)
    c2_tab = FancyBboxPatch(
        (82.5, 56.4), 14.0, 2.3,
        boxstyle="round,pad=0.2,rounding_size=0.4",
        facecolor="#f3e8ff", edgecolor="#a855f7", linewidth=1.4, zorder=3
    )
    ax.add_patch(c2_tab)
    ax.text(
        89.5, 57.55, "CLUSTER 2 (POD 2)",
        fontsize=10.0, fontweight="bold", color="#7e22ce", ha="center", va="center", zorder=4
    )

    # -------------------------------------------------------------
    # 2. TỌA ĐỘ CỤ THỂ CỦA CÁC THIẾT BỊ (NODE POSITIONS)
    # -------------------------------------------------------------
    pos_c0   = (35.0, y_ctrl)
    pos_inet = (65.0, y_inet)

    pos_core = {
        "c1": (35.0, y_core),
        "c2": (65.0, y_core)
    }

    pos_agg = {
        "ag1": (15.5, y_agg),
        "ag2": (35.5, y_agg),
        "ag3": (64.5, y_agg),
        "ag4": (84.5, y_agg)
    }

    rack_x = {
        1: 8.0,
        2: 19.5,
        3: 31.5,
        4: 43.0,
        5: 57.0,
        6: 68.5,
        7: 80.5,
        8: 92.0
    }
    pos_acc = {f"a{r}": (rack_x[r], y_acc) for r in range(1, 9)}

    pos_hosts = {}
    for r in range(1, 9):
        rx = rack_x[r]
        pos_hosts[f"h{r}_1"] = (rx - 2.5, y_h_row1)
        pos_hosts[f"h{r}_2"] = (rx + 2.5, y_h_row1)
        pos_hosts[f"h{r}_3"] = (rx - 2.5, y_h_row2)
        pos_hosts[f"h{r}_4"] = (rx + 2.5, y_h_row2)

    # -------------------------------------------------------------
    # 3. VẼ CÁC ĐƯỜNG LIÊN KẾT (LINKS)
    # -------------------------------------------------------------

    # A. OpenFlow Control Channel (c0 -> Switches)
    for sw_name, pos in {**pos_core, **pos_agg}.items():
        ax.plot([pos_c0[0], pos[0]], [pos_c0[1] - 2.1, pos[1] + 2.1],
                color="#0284c7", linestyle=":", linewidth=1.1, alpha=0.35, zorder=1)

    # B. Internet -> Core Switches (c1, c2) - 200 Mbps
    # c2 is directly below inet (vertical line)
    ax.plot([pos_inet[0], pos_core["c2"][0]], [pos_inet[1] - 2.3, pos_core["c2"][1] + 2.2],
            color="#dc2626", linewidth=2.4, alpha=0.85, zorder=2)
    # c1 is diagonal
    ax.plot([pos_inet[0], pos_core["c1"][0]], [pos_inet[1] - 2.3, pos_core["c1"][1] + 2.2],
            color="#dc2626", linewidth=2.4, alpha=0.85, zorder=2)

    # Label Internet Link
    ax.text(50.0, 79.8, "Core - Internet Uplink: 200 Mbps (Delay: 1ms)",
            fontsize=8.5, fontweight="bold", color="#b91c1c", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5", alpha=0.98), zorder=4)

    # C. Core <-> Aggregation (Full-Mesh 2 Core x 4 Agg = 8 links) - 200 Mbps
    for c_name, p_c in pos_core.items():
        for ag_name, p_ag in pos_agg.items():
            ax.plot([p_c[0], p_ag[0]], [p_c[1] - 2.2, p_ag[1] + 2.1],
                    color="#2563eb", linewidth=1.8, alpha=0.7, zorder=2)

    # Badge chú thích Core-Agg Link (ở giữa không gian thông thoáng)
    ax.text(50.0, 65.5, "Core - Agg Fabric: 200 Mbps | Delay: 1ms | Buffer: 12MB (Full-Mesh)",
            fontsize=9.5, fontweight="bold", color="#1d4ed8", ha="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#93c5fd", linewidth=1.2, alpha=0.98), zorder=4)

    # D. Aggregation <-> Access (Dual-Homed Cluster Bipartite Mesh) - 100 Mbps
    # Cluster 1: ag1, ag2 <-> a1, a2, a3, a4 (8 links)
    for ag_name in ["ag1", "ag2"]:
        p_ag = pos_agg[ag_name]
        for a_idx in range(1, 5):
            p_a = pos_acc[f"a{a_idx}"]
            ax.plot([p_ag[0], p_a[0]], [p_ag[1] - 2.1, p_a[1] + 2.3],
                    color="#059669", linewidth=1.5, alpha=0.65, zorder=2)

    # Cluster 2: ag3, ag4 <-> a5, a6, a7, a8 (8 links)
    for ag_name in ["ag3", "ag4"]:
        p_ag = pos_agg[ag_name]
        for a_idx in range(5, 9):
            p_a = pos_acc[f"a{a_idx}"]
            ax.plot([p_ag[0], p_a[0]], [p_ag[1] - 2.1, p_a[1] + 2.3],
                    color="#9333ea", linewidth=1.5, alpha=0.65, zorder=2)

    # Combined Banner: Cluster Role & Agg-Access Link Specs
    ax.text(25.5, 45.2, "CLUSTER 1 : FRONTEND WEB (Racks 1 - 4)\nAgg - Access Fabric: 100 Mbps (Dual-Homed Full-Mesh)",
            fontsize=9.0, fontweight="bold", color="#047857", ha="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#6ee7b7", linewidth=1.2, alpha=0.98), zorder=4)

    ax.text(74.5, 45.2, "CLUSTER 2 : BACKEND CACHE & DB (Racks 5 - 8)\nAgg - Access Fabric: 100 Mbps (Dual-Homed Full-Mesh)",
            fontsize=9.0, fontweight="bold", color="#7e22ce", ha="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#faf5ff", edgecolor="#d8b4fe", linewidth=1.2, alpha=0.98), zorder=4)

    # E. Access <-> Hosts (100 Mbps) - 4 links per rack (32 links total)
    for r in range(1, 9):
        p_a = pos_acc[f"a{r}"]
        for h in range(1, 5):
            p_h = pos_hosts[f"h{r}_{h}"]
            ax.plot([p_a[0], p_h[0]], [p_a[1] - 2.3, p_h[1] + 1.6],
                    color="#64748b", linewidth=1.1, alpha=0.55, zorder=2)

    # Subtitle cards at bottom of clusters
    ax.text(25.5, 5.5, "Cluster 1 Scope: 16 Hosts (10.0.0.1 - 10.0.0.16)  |  NFV Proxy Ports: 10.255.0.1 - 10.255.0.4",
            fontsize=8.5, color="#15803d", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#dcfce7", edgecolor="#86efac", alpha=0.9), zorder=3)
    ax.text(74.5, 5.5, "Cluster 2 Scope: 16 Hosts (10.0.0.17 - 10.0.0.32)  |  NFV Proxy Ports: 10.255.0.5 - 10.255.0.8",
            fontsize=8.5, color="#6b21a8", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f3e8ff", edgecolor="#d8b4fe", alpha=0.9), zorder=3)

    # -------------------------------------------------------------
    # 4. VẼ CÁC KHỐI NODE THIẾT BỊ (DEVICE NODES)
    # -------------------------------------------------------------

    def draw_switch_node(x, y, label, subtext, dpid, role_col, bg_col, width=9.6, height=4.3):
        """
        Tác dụng  : Vẽ một khối hộp đại diện cho node switch OpenFlow.
        Mô tả     : Tạo FancyBboxPatch với màu sắc theo tầng (Core, Agg, Access),
                    hiển thị tên switch, mô tả vai trò và DPID hex 16 ký tự.
        Gọi bởi   : draw_topology() cho từng switch trong mạng.
        Đầu vào   : x, y (float) — Tọa độ tâm của switch node trên canvas.
                    label (str) — Tên switch (vd: Core Switch c1).
                    subtext (str) — Chú thích vai trò phần cứng (vd: Facebook 6-pack).
                    dpid (str) — Mã định danh DPID OpenFlow.
                    role_col (str) — Màu viền và chữ đại diện cho tầng switch.
                    bg_col (str) — Màu nền khối hộp.
                    width, height (float) — Kích thước hình học khối hộp.
        Đầu ra    : None. Vẽ trực tiếp lên ax.
        """
        box = FancyBboxPatch(
            (x - width/2, y - height/2), width, height,
            boxstyle="round,pad=0.25,rounding_size=0.5",
            facecolor=bg_col, edgecolor=role_col, linewidth=1.8, zorder=4
        )
        ax.add_patch(box)
        ax.text(x, y + 0.95, label, fontsize=10.5, fontweight="bold", color="#0f172a", ha="center", va="center", zorder=5)
        ax.text(x, y - 0.05, subtext, fontsize=8, color="#334155", ha="center", va="center", zorder=5)
        ax.text(x, y - 1.15, f"DPID: {dpid}", fontsize=7.2, fontfamily="monospace", color=role_col, fontweight="bold", ha="center", va="center", zorder=5)

    # Ryu Remote Controller c0
    c0_box = FancyBboxPatch(
        (pos_c0[0] - 13.0, pos_c0[1] - 2.5), 26.0, 5.0,
        boxstyle="round,pad=0.3,rounding_size=0.6",
        facecolor="#0284c7", edgecolor="#0369a1", linewidth=2.0, zorder=4
    )
    ax.add_patch(c0_box)
    ax.text(pos_c0[0], pos_c0[1] + 1.1, "RYU REMOTE CONTROLLER (c0)",
            fontsize=12, fontweight="bold", color="#ffffff", ha="center", va="center", zorder=5)
    ax.text(pos_c0[0], pos_c0[1] - 0.15, "IP: 127.0.0.1 : 6653 | Protocol: OpenFlow 1.3",
            fontsize=9.2, color="#e0f2fe", ha="center", va="center", zorder=5)
    ax.text(pos_c0[0], pos_c0[1] - 1.3, "LLDP Discovery • Dynamic Routing • Telemetry Collector • ECN Monitor",
            fontsize=8, color="#bae6fd", ha="center", va="center", zorder=5)

    # Internet Host inet
    inet_box = FancyBboxPatch(
        (pos_inet[0] - 11.0, pos_inet[1] - 2.5), 22.0, 5.0,
        boxstyle="round,pad=0.3,rounding_size=0.6",
        facecolor="#dc2626", edgecolor="#991b1b", linewidth=2.0, zorder=4
    )
    ax.add_patch(inet_box)
    ax.text(pos_inet[0], pos_inet[1] + 1.1, "INTERNET GATEWAY (inet)",
            fontsize=12, fontweight="bold", color="#ffffff", ha="center", va="center", zorder=5)
    ax.text(pos_inet[0], pos_inet[1] - 0.15, "IP: 10.0.0.254/24 | MAC: 00:00:00:00:00:99",
            fontsize=8.5, fontfamily="monospace", color="#fee2e2", ha="center", va="center", zorder=5)
    ax.text(pos_inet[0], pos_inet[1] - 1.3, "Docker Container: dcn-host:latest (GW: inet-eth0)",
            fontsize=7.8, color="#fecaca", ha="center", va="center", zorder=5)

    # Core Switches: c1, c2
    draw_switch_node(pos_core["c1"][0], pos_core["c1"][1], "Core Switch c1",
                     "Fabric FSW (Facebook 6-pack)", "0000000000000021", "#1d4ed8", "#dbeafe", width=13.0, height=4.4)
    draw_switch_node(pos_core["c2"][0], pos_core["c2"][1], "Core Switch c2",
                     "Fabric FSW (Facebook 6-pack)", "0000000000000022", "#1d4ed8", "#dbeafe", width=13.0, height=4.4)

    # Aggregation Switches: ag1..ag4
    draw_switch_node(pos_agg["ag1"][0], pos_agg["ag1"][1], "Agg Switch ag1",
                     "Cluster CSW (6-pack)", "0000000000000011", "#0284c7", "#e0f2fe", width=10.2, height=4.2)
    draw_switch_node(pos_agg["ag2"][0], pos_agg["ag2"][1], "Agg Switch ag2",
                     "Cluster CSW (6-pack)", "0000000000000012", "#0284c7", "#e0f2fe", width=10.2, height=4.2)
    draw_switch_node(pos_agg["ag3"][0], pos_agg["ag3"][1], "Agg Switch ag3",
                     "Cluster CSW (6-pack)", "0000000000000013", "#7e22ce", "#f3e8ff", width=10.2, height=4.2)
    draw_switch_node(pos_agg["ag4"][0], pos_agg["ag4"][1], "Agg Switch ag4",
                     "Cluster CSW (6-pack)", "0000000000000014", "#7e22ce", "#f3e8ff", width=10.2, height=4.2)

    # Access Switches a1..a8 (Top-of-Rack / Leaf)
    for r in range(1, 9):
        sw_name = f"a{r}"
        px, py = pos_acc[sw_name]
        dpid = f"000000000000000{r}"
        border_col = "#059669" if r <= 4 else "#9333ea"
        bg_col = "#d1fae5" if r <= 4 else "#ede9fe"

        # Khung Switch Access
        sw_box = FancyBboxPatch(
            (px - 4.9, py - 2.3), 9.8, 4.6,
            boxstyle="round,pad=0.2,rounding_size=0.4",
            facecolor=bg_col, edgecolor=border_col, linewidth=1.6, zorder=4
        )
        ax.add_patch(sw_box)
        ax.text(px, py + 1.3, f"Access {sw_name} (Rack {r})",
                fontsize=9.5, fontweight="bold", color="#0f172a", ha="center", va="center", zorder=5)
        ax.text(px, py + 0.45, "Wedge 40 ToR Switch",
                fontsize=7.6, color="#334155", ha="center", va="center", zorder=5)
        ax.text(px, py - 0.35, f"DPID: {dpid[-8:]}",
                fontsize=7.0, fontfamily="monospace", color=border_col, fontweight="bold", ha="center", va="center", zorder=5)

        # NFV Proxy internal port tag
        proxy_ip = f"10.255.0.{r}/24"
        ax.text(px, py - 1.35, f"proxy-int: {proxy_ip}",
                fontsize=6.8, fontfamily="monospace", color="#0369a1", fontweight="bold",
                ha="center", va="center", zorder=5)

    # -------------------------------------------------------------
    # 5. VẼ CÁC HOSTS (32 DOCKER CONTAINERS)
    # -------------------------------------------------------------
    for r in range(1, 9):
        for h in range(1, 5):
            h_name = f"h{r}_{h}"
            host_idx = (r - 1) * 4 + h
            hx, hy = pos_hosts[h_name]
            ip_str = f"10.0.0.{host_idx}"
            mac_str = f"00:00:00:00:{r:02x}:{h:02x}"

            # Host Container Box
            h_box = FancyBboxPatch(
                (hx - 2.2, hy - 1.6), 4.4, 3.2,
                boxstyle="round,pad=0.15,rounding_size=0.3",
                facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.2, zorder=4
            )
            ax.add_patch(h_box)

            # Container header tag
            tag_color = "#e0f2fe" if r <= 4 else "#f3e8ff"
            tag_text_col = "#0369a1" if r <= 4 else "#7e22ce"
            h_tag = FancyBboxPatch(
                (hx - 2.0, hy + 0.5), 4.0, 0.9,
                boxstyle="round,pad=0.05,rounding_size=0.15",
                facecolor=tag_color, edgecolor="none", zorder=5
            )
            ax.add_patch(h_tag)
            ax.text(hx, hy + 0.95, f"Docker {h_name}",
                    fontsize=7.8, fontweight="bold", color=tag_text_col, ha="center", va="center", zorder=6)

            # IP & MAC
            ax.text(hx, hy - 0.15, ip_str,
                    fontsize=7.2, fontfamily="monospace", fontweight="bold", color="#0f172a", ha="center", va="center", zorder=5)
            ax.text(hx, hy - 0.95, mac_str[-11:],
                    fontsize=6.2, fontfamily="monospace", color="#64748b", ha="center", va="center", zorder=5)

    # -------------------------------------------------------------
    # 6. THẺ CHÚ THÍCH & THÔNG SỐ (SPECS & LEGEND BAR)
    # -------------------------------------------------------------
    card_box = FancyBboxPatch(
        (2.0, 0.5), 96.0, 3.0,
        boxstyle="round,pad=0.25,rounding_size=0.4",
        facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=1.4, zorder=3
    )
    ax.add_patch(card_box)

    legend_items = [
        ("Core / Spine Switch (FSW)", "#dbeafe", "#1d4ed8"),
        ("Aggregation / Pod Switch (CSW)", "#e0f2fe", "#0284c7"),
        ("Access / Leaf Switch (RSW/ToR)", "#d1fae5", "#059669"),
        ("Docker Host Container", "#ffffff", "#cbd5e1"),
        ("Internet Gateway Node", "#dc2626", "#991b1b"),
        ("Ryu Controller (c0)", "#0284c7", "#0369a1")
    ]

    start_lx = 3.5
    for name, fc, ec in legend_items:
        l_patch = FancyBboxPatch(
            (start_lx, 1.7), 2.0, 0.95,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=4
        )
        ax.add_patch(l_patch)
        ax.text(start_lx + 2.4, 2.15, name, fontsize=8.0, color="#1e293b", va="center", zorder=5)
        start_lx += 15.6

    ax.text(
        3.5, 1.0,
        "Specs: Core-Inet 200M | Core-Agg 200M | Agg-Access 100M | Access-Host 100M | Delay 1ms | Queue 1000 pkt | RED/ECN K=30KB | Container CPU 1.0, RAM 1GB",
        fontsize=8.2, color="#64748b", va="center", zorder=5
    )
    ax.text(
        96.2, 1.0,
        "Total: 1 Controller | 1 Inet Host | 14 OVS Switches | 32 Internal Docker Hosts (8 Racks x 4 Hosts)",
        fontsize=8.2, fontweight="bold", color="#334155", ha="right", va="center", zorder=5
    )

    # Xuất ảnh
    os.makedirs(os.path.dirname(OUTPUT_PNG), exist_ok=True)
    os.makedirs(os.path.dirname(ASSETS_PNG), exist_ok=True)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none", bbox_inches="tight")
    plt.savefig(OUTPUT_SVG, format="svg", facecolor=fig.get_facecolor(), edgecolor="none", bbox_inches="tight")
    plt.savefig(ASSETS_PNG, dpi=300, facecolor=fig.get_facecolor(), edgecolor="none", bbox_inches="tight")
    plt.close()

    print(f"[+] Tao anh topology hoan tat:")
    print(f"    - PNG (Controller) : {OUTPUT_PNG}")
    print(f"    - SVG (Controller) : {OUTPUT_SVG}")
    print(f"    - PNG (.Assets)    : {ASSETS_PNG}")


if __name__ == "__main__":
    draw_topology()
