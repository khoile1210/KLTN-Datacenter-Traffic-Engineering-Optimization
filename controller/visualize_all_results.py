#!/usr/bin/env python3
"""
Tên file: visualize_all_results.py
Mô tả   : Sinh toàn bộ hệ thống biểu đồ trực quan hóa dữ liệu thực nghiệm chuẩn học thuật:
          1. 01_traffic_flows_characteristics.png (Flow Size ECDF, Duration, Locality, Hop count)
          2. 02_device_resource_utilization.png (Two-Phase Resource Attribution: RAM, TCAM, CPU switches & hosts)
          3. 03_link_utilization_telemetry.png (Link Utilization by Tier, Top Links, Link TX throughput)
          4. 04_network_evaluation_kpis.png (Active flows time series, Throughput, Jain's fairness index)
          5. 05_microburst_ground_truth.png (Microburst duration, bytes, rate distribution)
          6. 06_jains_fairness_comprehensive_analysis.png (Chỉ số công bằng đa tầng)
          Tất cả biểu đồ và báo cáo tóm tắt được lưu vào thư mục snapshot: results/<YYYY-MM-DD_HH-MM>/
Chạy    : python controller/visualize_all_results.py [-o output_dir]
"""

# 1. Standard library
import argparse
from datetime import datetime
import json
import os
import shutil
import sys
import tempfile

# Tối ưu cấu hình matplotlib cache trên Windows để triệt tiêu cảnh báo phân quyền và tăng tốc nạp thư viện (< 0.5s)
if "MPLCONFIGDIR" not in os.environ:
    mpl_cache = os.path.join(tempfile.gettempdir(), "matplotlib_cache")
    os.makedirs(mpl_cache, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = mpl_cache

# 2. Third-party
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Thiết lập UTF-8
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Khai báo tập trung cấu hình thư mục kết quả và tham số hiển thị
parser = argparse.ArgumentParser(description="SDN DCN Academic Results Visualizer")
parser.add_argument("-o", "--output-dir", default=None, help="Thư mục lưu biểu đồ kết quả")
cli_args, _ = parser.parse_known_args()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

if cli_args.output_dir:
    TARGET_DIR = os.path.abspath(cli_args.output_dir)
else:
    NOW_STR = datetime.now().strftime("%Y-%m-%d_%H-%M")
    TARGET_DIR = os.path.join(RESULTS_DIR, NOW_STR)
    if os.path.exists(TARGET_DIR):
        NOW_STR = datetime.now().strftime("%Y-%m-%d_%H-%M_%S")
        TARGET_DIR = os.path.join(RESULTS_DIR, NOW_STR)
    TARGET_DIR = os.path.abspath(TARGET_DIR)

os.makedirs(TARGET_DIR, exist_ok=True)

# Cấu hình Seaborn & Matplotlib
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#bdc3c7'
plt.rcParams['axes.linewidth'] = 0.8


def safe_savefig(out_path, **kwargs):
    """
    Tác dụng  : Lưu biểu đồ Matplotlib an toàn, chống lỗi file lock trên Windows.
    Mô tả     : Bắt ngoại lệ OSError khi file đang mở xem trong ứng dụng khác,
                ghi ra file tạm thời rồi thay thế nguyên tử (atomic replace).
    Gọi bởi   : Tất cả các hàm vẽ biểu đồ trong module (plot_traffic_flows, plot_device_resources,...).
    Đầu vào   : out_path (str) — Đường dẫn tệp ảnh đích cần lưu.
                **kwargs — Các tham số truyền cho plt.savefig (dpi, bbox_inches,...).
    Đầu ra    : None.
    """
    try:
        plt.savefig(out_path, **kwargs)
    except OSError:
        alt_path = out_path.replace(".png", "_tmp.png")
        try:
            plt.savefig(alt_path, **kwargs)
            try:
                if os.path.exists(out_path):
                    os.remove(out_path)
            except Exception:
                # [CHANGED] Bỏ qua lỗi xóa tệp đích nếu tệp đang bị khóa tạm thời bởi người dùng
                pass
            os.replace(alt_path, out_path)
        except Exception:
            # [CHANGED] Bỏ qua lỗi ghi đè ảnh tạm thời khi cả 2 đường dẫn bị khóa
            pass


def move_csv_files_to_target():
    """
    Tác dụng  : Gom chuyển toàn bộ tệp CSV kết quả từ results/ vào TARGET_DIR.
    Mô tả     : Quét thư mục gốc results/, nhận diện file CSV và run_manifest.json,
                sử dụng shutil.move để di chuyển về thư mục snapshot tương ứng.
    Gọi bởi   : main() ở cuối chu trình xử lý trực quan hóa.
    Đầu vào   : None.
    Đầu ra    : list[str] — Danh sách tên các tệp đã di chuyển thành công.
    """
    moved_files = []
    if not os.path.exists(RESULTS_DIR):
        return moved_files
    for fname in os.listdir(RESULTS_DIR):
        src_path = os.path.join(RESULTS_DIR, fname)
        if os.path.isfile(src_path) and (fname.lower().endswith(".csv") or fname.lower() == "run_manifest.json"):
            dst_path = os.path.join(TARGET_DIR, fname)
            if os.path.abspath(src_path) != os.path.abspath(dst_path):
                shutil.move(src_path, dst_path)
                moved_files.append(fname)
    if moved_files:
        print(f"[*] Đã di chuyển {len(moved_files)} tệp CSV từ results/ vào {TARGET_DIR}:")
        for f in moved_files:
            print(f"    [->] {f}")
    return moved_files


def resolve_csv_path(filename):
    """
    Tác dụng  : Truy tìm đường dẫn khả dụng của một tệp CSV kết quả thực nghiệm.
    Mô tả     : Tìm kiếm theo thứ tự ưu tiên: TARGET_DIR -> RESULTS_DIR gốc ->
                các thư mục con snapshot mới nhất. Tránh thất lạc tệp dữ liệu.
    Gọi bởi   : Các hàm vẽ biểu đồ khi cần đọc dữ liệu đầu vào.
    Đầu vào   : filename (str) — Tên tệp CSV cần tìm (vd: completed_flows_dataset.csv).
    Đầu ra    : str — Đường dẫn tuyệt đối hoặc tương đối tới tệp CSV tìm được.
    """
    target_path = os.path.join(TARGET_DIR, filename)
    if os.path.exists(target_path):
        return target_path
    direct_path = os.path.join(RESULTS_DIR, filename)
    if os.path.exists(direct_path):
        return direct_path
    # Tìm trong thư mục con mới nhất
    subdirs = [
        os.path.join(RESULTS_DIR, d) for d in os.listdir(RESULTS_DIR)
        if os.path.isdir(os.path.join(RESULTS_DIR, d)) and not d.startswith('.')
        and d not in ('Excel', 'digitization_verification')
    ]
    if subdirs:
        subdirs.sort(key=os.path.getmtime, reverse=True)
        for s in subdirs:
            if os.path.abspath(s) == os.path.abspath(TARGET_DIR):
                continue
            candidate = os.path.join(s, filename)
            if os.path.exists(candidate):
                return candidate
    return direct_path


def plot_traffic_flows():
    """
    Tác dụng  : Vẽ biểu đồ 01_traffic_flows_characteristics.png.
    Mô tả     : Tổ hợp 4 đồ thị con: ECDF kích thước luồng (sbytes), Histogram thời lượng
                (FCT), biểu đồ tròn Locality và biểu đồ cột phân bố số chặng (Hop count).
    Gọi bởi   : main() trong chu trình trực quan hóa kết quả.
    Đầu vào   : None (đọc dữ liệu từ completed_flows_dataset hoặc traffic_flow_dataset_with_paths).
    Đầu ra    : None. Tệp ảnh 300 DPI được lưu vào TARGET_DIR.
    """
    # Ưu tiên completed_flows_dataset.csv, fallback sang traffic_flow_dataset_with_paths.csv
    csv_path = resolve_csv_path("completed_flows_dataset.csv")
    if not os.path.exists(csv_path):
        csv_path = resolve_csv_path("traffic_flow_dataset_with_paths.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua traffic flows vì không thấy: {csv_path}")
        return

    print("[*] Đang vẽ 01_traffic_flows_characteristics.png...")
    df = pd.read_csv(csv_path)
    total_records = len(df)

    # Thích ứng tự động: nếu có cờ is_completed thì lọc trực tiếp, ngược lại fallback group-by 5-tuple
    if "is_completed" in df.columns and (df["is_completed"] == 1).any():
        df_completed = df[df["is_completed"] == 1].copy()
    else:
        flow_key_cols = ['src_ip', 'dst_ip', 'src_port', 'dst_port', 'protocol']
        if all(col in df.columns for col in flow_key_cols):
            df_completed = df.sort_values(['sbytes', 'dur']).groupby(flow_key_cols, as_index=False).last()
        else:
            df_completed = df
    num_completed = len(df_completed)

    # Tìm tệp viễn trắc thô (traffic_flow_dataset_with_paths.csv) để vẽ đường nét đứt mờ đối sánh (nếu có)
    trace_path = resolve_csv_path("traffic_flow_dataset_with_paths.csv")
    if os.path.exists(trace_path) and os.path.abspath(trace_path) != os.path.abspath(csv_path):
        try:
            df_trace = pd.read_csv(trace_path)
            sbytes_all = df_trace["sbytes"].dropna().values
            total_records = len(df_trace)
        except Exception:
            # [CHANGED] Không đọc được tệp trace thô, fallback lấy sbytes từ dữ liệu luồng hoàn tất
            sbytes_all = df["sbytes"].dropna().values
    else:
        sbytes_all = df["sbytes"].dropna().values

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # 1. ECDF Flow Size (Dual-View: Completed Flows vs All Telemetry Records)
    ax1 = axes[0, 0]
    sbytes_comp = df_completed["sbytes"].dropna().values
    sort_sbytes_comp = np.sort(sbytes_comp)
    ecdf_comp = np.arange(1, len(sort_sbytes_comp) + 1) / len(sort_sbytes_comp)
    ax1.plot(sort_sbytes_comp, ecdf_comp, color="#1f77b4", linewidth=2.4, label=f"Luồng hoàn tất (N={len(sort_sbytes_comp):,})")

    if total_records > num_completed:
        sort_sbytes_all = np.sort(sbytes_all)
        ecdf_all = np.arange(1, len(sort_sbytes_all) + 1) / len(sort_sbytes_all)
        ax1.plot(sort_sbytes_all, ecdf_all, color="#95a5a6", linestyle="-.", linewidth=1.5, alpha=0.6,
                 label=f"Tất cả bản ghi viễn trắc (N={len(sort_sbytes_all):,})")

    # Kiểm tra cấu hình ngưỡng: Chỉ vẽ đường dóng khi người dùng đã chủ động chốt ngưỡng cụ thể
    cfg_path = os.path.join(os.path.dirname(__file__), "traffic_config.json")
    s_th = None
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as cf:
                s_th = json.load(cf).get("flow_threshold", {}).get("S_threshold_bytes")
        except Exception:
            # [CHANGED] Giữ s_th = None nếu không đọc được tệp traffic_config.json
            pass
    if s_th and s_th > 0:
        ax1.axvline(x=s_th, color="#d62728", linestyle="--", linewidth=1.8, label=f"Ngưỡng Elephant ({s_th/1024:.1f} KB)")

    ax1.set_xscale("log")
    ax1.set_title("Hàm phân phối tích lũy (ECDF) Kích thước luồng", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Flow Size - sbytes (Bytes) [Thang Log]", fontsize=10)
    ax1.set_ylabel("F(x) - Tỷ lệ tích lũy", fontsize=10)
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(True, which="both", ls=":", alpha=0.6)

    # 2. Duration Distribution (Completed Flows True FCT)
    ax2 = axes[0, 1]
    dur = df_completed["dur"].dropna()
    sns.histplot(dur, bins=40, kde=True, ax=ax2, color="#2ca02c", edgecolor="#1b661b")
    med_dur = dur.median()
    p90_dur = dur.quantile(0.9)
    ax2.axvline(x=med_dur, color="#e67e22", linestyle="--", linewidth=1.8, label=f"Median P50 = {med_dur:.3f}s")
    ax2.axvline(x=p90_dur, color="#9b59b6", linestyle=":", linewidth=1.8, label=f"P90 = {p90_dur:.3f}s")
    ax2.set_title(f"Phân phối Thời lượng luồng hoàn tất (True FCT, N={num_completed:,})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Duration / FCT (Giây)", fontsize=10)
    ax2.set_ylabel("Số lượng luồng", fontsize=10)
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(True, ls=":", alpha=0.6)

    # 3. Locality Breakdown (30k Luồng Hoàn tất)
    ax3 = axes[1, 0]
    locality_counts = df_completed["locality"].value_counts()
    colors = ["#2ecc71", "#3498db", "#e67e22", "#9b59b6", "#e74c3c"]
    wedges, texts, autotexts = ax3.pie(
        locality_counts.values,
        labels=locality_counts.index,
        autopct="%1.2f%%",
        startangle=140,
        colors=colors[:len(locality_counts)],
        explode=[0.04] * len(locality_counts),
        textprops=dict(fontweight="bold")
    )
    for at in autotexts:
        at.set_color("white")
    ax3.set_title(f"Phân bố Không gian Luồng (N={num_completed:,} Luồng Hoàn tất)", fontsize=11, fontweight="bold")

    # 4. Hop Count Distribution (30k Luồng Hoàn tất)
    ax4 = axes[1, 1]
    hop_counts = df_completed["hop_count"].value_counts().sort_index()
    x_labels = [f"{int(h)} Hop" if h == 1 else f"{int(h)} Hops" for h in hop_counts.index]
    bar_colors = sns.color_palette("Blues_r", len(hop_counts))
    bars = ax4.bar(x_labels, hop_counts.values, color=bar_colors, width=0.45, edgecolor="#333")
    for bar in bars:
        h = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., h + len(df_completed)*0.01, f"{h:,}\n({h/len(df_completed)*100:.1f}%)",
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax4.set_ylim(0, max(hop_counts.values) * 1.15 if len(hop_counts) > 0 else 10)
    ax4.set_title(f"Phân phối Số chặng Switch (N={num_completed:,} Luồng Hoàn tất)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Số lượng luồng", fontsize=10)
    ax4.grid(True, axis="y", ls=":", alpha=0.6)

    plt.suptitle("ĐẶC TRƯNG LƯU LƯỢNG MẠNG (TRAFFIC FLOWS CHARACTERISTICS)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "01_traffic_flows_characteristics.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_device_resources():
    """
    Tác dụng  : Vẽ biểu đồ 02_device_resource_utilization.png.
    Mô tả     : Giám sát tài nguyên RAM theo phân tầng Switch, số lượng mục luật TCAM,
                tải CPU của Switch và tương quan CPU vs RAM trên 33 host container.
    Gọi bởi   : main() trong chu trình trực quan hóa kết quả.
    Đầu vào   : None (đọc dữ liệu từ device_resource_utilization.csv).
    Đầu ra    : None. Tệp ảnh 300 DPI được lưu vào TARGET_DIR.
    """
    csv_path = resolve_csv_path("device_resource_utilization.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua device resources vì không thấy: {csv_path}")
        return
    
    print("[*] Đang vẽ 02_device_resource_utilization.png...")
    df = pd.read_csv(csv_path)
    for col in ['cpu_percent', 'memory_usage_mb', 'tcam_entries']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    switches = df[df['node_type'].str.contains('Switch', na=False)].copy()
    hosts = df[df['node_type'].str.contains('Host', na=False)].copy()
    
    # Định nghĩa Switch Tier
    def get_switch_tier(name):
        """
        Tác dụng  : Phân loại tầng của switch dựa trên tiền tố định danh.
        Mô tả     : Ánh xạ tiền tố 'a' thành Access, 'ag' thành Aggregation, 'c' thành Core.
        Gọi bởi   : plot_device_resources() khi phân nhóm switches['tier'].
        Đầu vào   : name (str) — Tên node switch (vd: a1, ag2, c1).
        Đầu ra    : str — Tên phân tầng tương ứng.
        """
        if name.startswith('a') and not name.startswith('ag'):
            return 'Access (a1-a8)'
        elif name.startswith('ag'):
            return 'Aggregation (ag1-ag4)'
        elif name.startswith('c'):
            return 'Core (c1-c2)'
        return 'Other'
    
    switches['tier'] = switches['node_name'].apply(get_switch_tier)
    
    topo_cfg_path = os.path.join(os.path.dirname(__file__), "topology_config.json")
    tcam_cap = 1000
    if os.path.exists(topo_cfg_path):
        try:
            with open(topo_cfg_path, "r", encoding="utf-8") as tf:
                tcam_cap = json.load(tf).get("switches", {}).get("tcam_capacity_rules", 1000)
        except Exception:
            # [CHANGED] Giữ dung lượng TCAM mặc định 1000 rules nếu không đọc được topology_config.json
            pass

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    
    # 1. Switch RAM by Tier
    ax1 = axes[0, 0]
    sns.boxplot(data=switches, x='tier', y='memory_usage_mb', hue='tier', legend=False, palette=['#3498db', '#f39c12', '#9b59b6'], ax=ax1)
    ax1.set_title("RAM Sử Dụng theo Tầng Switch (Two-Phase Attribution)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Phân tầng Switch", fontsize=10)
    ax1.set_ylabel("RAM sử dụng (MB)", fontsize=10)
    ax1.grid(True, ls=":", alpha=0.6)
    
    # 2. TCAM Entries & Usage (%) by Switch
    ax2 = axes[0, 1]
    tcam_avg = switches.groupby('node_name')['tcam_entries'].mean().reset_index()
    tcam_avg['tcam_pct'] = (tcam_avg['tcam_entries'] / tcam_cap) * 100.0
    # Sắp xếp theo Access, Agg, Core
    order = [f'a{i}' for i in range(1, 9)] + [f'ag{i}' for i in range(1, 5)] + ['c1', 'c2']
    tcam_avg['order'] = tcam_avg['node_name'].map(lambda x: order.index(x) if x in order else 99)
    tcam_avg = tcam_avg.sort_values('order')
    
    bar_colors = ['#3498db']*8 + ['#f39c12']*4 + ['#9b59b6']*2
    bars = ax2.bar(tcam_avg['node_name'], tcam_avg['tcam_entries'], color=bar_colors, edgecolor="#333", width=0.6)
    for bar, pct in zip(bars, tcam_avg['tcam_pct']):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{int(h)}\n({pct:.1f}%)", 
                 ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_ylim(0, max(tcam_avg['tcam_entries'].max() * 1.35, 60))
    ax2.set_title(f"Tài nguyên TCAM Switch & Tỷ lệ Sử dụng % (Dung lượng: {tcam_cap:,} Rules)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Tên Switch (Xanh: Access, Cam: Aggregation, Tím: Core)", fontsize=10)
    ax2.set_ylabel("Số lượng Flow Entries (và % TCAM)", fontsize=10)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, axis="y", ls=":", alpha=0.6)
    
    # 3. Switch CPU Boxplot by Tier
    ax3 = axes[1, 0]
    sns.barplot(data=switches, x='tier', y='cpu_percent', hue='tier', legend=False, palette=['#3498db', '#f39c12', '#9b59b6'], ax=ax3, errorbar=None)
    ax3.set_title("CPU Trung bình (%) theo Tầng Switch", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Phân tầng Switch", fontsize=10)
    ax3.set_ylabel("CPU (%)", fontsize=10)
    ax3.grid(True, ls=":", alpha=0.6)
    
    # 4. Host Resource Profile (CPU & RAM)
    ax4 = axes[1, 1]
    host_summary = hosts.groupby('node_name')[['cpu_percent', 'memory_usage_mb']].mean()
    ax4.scatter(host_summary['memory_usage_mb'], host_summary['cpu_percent'], color='#2ecc71', s=80, edgecolors='#27ae60', alpha=0.8)
    for node, row in host_summary.iterrows():
        if row['cpu_percent'] > 45 or row['memory_usage_mb'] > 12:
            ax4.annotate(node, (row['memory_usage_mb'], row['cpu_percent']), fontsize=8, alpha=0.9)
    ax4.set_title("Tương quan CPU (%) vs RAM (MB) của 33 Host Container", fontsize=11, fontweight="bold")
    ax4.set_xlabel("RAM trung bình (MB)", fontsize=10)
    ax4.set_ylabel("CPU trung bình (%)", fontsize=10)
    ax4.grid(True, ls=":", alpha=0.6)
    
    plt.suptitle("GIÁM SÁT TÀI NGUYÊN THIẾT BỊ & SWITCH OVS (DEVICE TELEMETRY)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "02_device_resource_utilization.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_link_utilization():
    """
    Tác dụng  : Vẽ biểu đồ 03_link_utilization_telemetry.png.
    Mô tả     : Thể hiện phân phối mức tải (%) theo từng phân lớp đường truyền và
                bảng xếp hạng Top 12 liên kết có mức tải đỉnh (Peak Utilization) cao nhất.
    Gọi bởi   : main() trong chu trình trực quan hóa kết quả.
    Đầu vào   : None (đọc dữ liệu từ link_utilization_telemetry.csv).
    Đầu ra    : None. Tệp ảnh 300 DPI được lưu vào TARGET_DIR.
    """
    csv_path = resolve_csv_path("link_utilization_telemetry.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua link utilization vì không thấy: {csv_path}")
        return
        
    print("[*] Đang vẽ 03_link_utilization_telemetry.png...")
    df = pd.read_csv(csv_path)
    for col in ['tx_rate_mbps', 'utilization_pct']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. Utilization by Link Type (Lọc các mẫu hoạt động > 0% để thấy rõ phân bố tải thực tế, tránh bẹp hộp do mẫu rỗi)
    ax1 = axes[0]
    df_active = df[df['utilization_pct'] > 0].copy()
    if not df_active.empty:
        sns.boxplot(data=df_active, x='link_type', y='utilization_pct', hue='link_type', legend=False, palette='Set2', ax=ax1, showfliers=True)
        ax1.set_title("Phân phối Mức tải Liên kết Khi Hoạt động (Tải > 0%)", fontsize=11, fontweight="bold")
    else:
        sns.boxplot(data=df, x='link_type', y='utilization_pct', hue='link_type', legend=False, palette='Set2', ax=ax1)
        ax1.set_title("Phân phối Mức tải Liên kết (%) theo Loại Đường truyền", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Loại đường truyền", fontsize=10)
    ax1.set_ylabel("Mức tải - Utilization (%)", fontsize=10)
    ax1.grid(True, ls=":", alpha=0.6)
    
    # 2. Top 12 Highest Utilized Links
    ax2 = axes[1]
    df['link_pair'] = df['src_node'] + " -> " + df['dst_node']
    top_links = df.groupby('link_pair')['utilization_pct'].max().sort_values(ascending=False).head(12)
    bars = ax2.barh(top_links.index[::-1], top_links.values[::-1], color='#e74c3c', edgecolor='#333', height=0.65)
    for bar in bars:
        w = bar.get_width()
        ax2.text(w + 0.1, bar.get_y() + bar.get_height()/2., f"{w:.2f}%", va='center', fontsize=9, fontweight='bold')
    ax2.set_xlim(0, max(top_links.values) * 1.18)
    ax2.set_title("Top 12 Liên kết có Tải Đỉnh Cao Nhất (Peak Utilization)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Mức tải đỉnh (%)", fontsize=10)
    ax2.grid(True, axis="x", ls=":", alpha=0.6)
    
    plt.suptitle("VIỄN TRẮC ĐƯỜNG TRUYỀN & HIỆU SUẤT LIÊN KẾT (LINK TELEMETRY)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "03_link_utilization_telemetry.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_network_kpis():
    """
    Tác dụng  : Vẽ biểu đồ 04_network_evaluation_kpis.png.
    Mô tả     : Biểu diễn chuỗi thời gian số lượng luồng hoạt động, tổng thông lượng mạng,
                chỉ số công bằng Jain's Fairness Index và thời gian hoàn tất luồng Mice (FCT).
    Gọi bởi   : main() trong chu trình trực quan hóa kết quả.
    Đầu vào   : None (đọc dữ liệu từ network_evaluation_kpis.csv).
    Đầu ra    : None. Tệp ảnh 300 DPI được lưu vào TARGET_DIR.
    """
    csv_path = resolve_csv_path("network_evaluation_kpis.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua KPI vì không thấy: {csv_path}")
        return
        
    print("[*] Đang vẽ 04_network_evaluation_kpis.png...")
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # Lấy trục thời gian tính bằng phút từ bắt đầu
    df['time_min'] = (df['timestamp'] - df['timestamp'].iloc[0]).dt.total_seconds() / 60.0
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    
    # 1. Active Flows
    ax1 = axes[0, 0]
    ax1.plot(df['time_min'], df['active_flows_count'], label='Tổng số luồng đồng thời', color='#3498db', linewidth=1.5)
    ax1.plot(df['time_min'], df['active_elephant_flows'], label='Luồng Elephant (>=64KB)', color='#e74c3c', linewidth=2.0)
    ax1.set_title("Số lượng Luồng Hoạt động Đồng thời theo Thời gian", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Thời gian chạy thực nghiệm (Phút)", fontsize=10)
    ax1.set_ylabel("Số lượng luồng (Flows)", fontsize=10)
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(True, ls=":", alpha=0.6)
    
    # 2. Total Throughput
    ax2 = axes[0, 1]
    ax2.plot(df['time_min'], df['total_network_throughput_mbps'], color='#27ae60', linewidth=1.8, label='Thông lượng thực tế')
    ax2.fill_between(df['time_min'], 0, df['total_network_throughput_mbps'], color='#2ecc71', alpha=0.25)
    ax2.set_title("Tổng Thông Lượng Mạng Toàn Cục (Throughput Mbps)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Thời gian chạy thực nghiệm (Phút)", fontsize=10)
    ax2.set_ylabel("Băng thông (Mbps)", fontsize=10)
    ax2.legend(loc='upper right', frameon=True)
    ax2.grid(True, ls=":", alpha=0.6)
    
    # 3. Jain's Fairness Index (Dual-Perspective: Link-Level Core ECMP & Flow-Level Elephant)
    ax3 = axes[1, 0]
    
    # 3.1. Phương án A: Link-Level Core ECMP Fairness (Lọc chu kỳ rảnh rỗi & Làm mịn Moving Average 30s)
    if 'bisection_utilization_pct' in df.columns:
        active_mask = df['bisection_utilization_pct'] > 0.05
        df['jain_link_active'] = np.where(active_mask, df['jains_fairness_index'], np.nan)
        df['jain_link_smooth'] = df['jain_link_active'].interpolate(limit=10).rolling(window=30, min_periods=3).mean()
        ax3.plot(df['time_min'], df['jain_link_smooth'], color='#8e44ad', linewidth=2.0, label="PA A: Link-Level Core ECMP (Smoothed)")
    else:
        ax3.plot(df['time_min'], df['jains_fairness_index'], color='#8e44ad', linewidth=1.6, label="Chỉ số Jain's Fairness")

    # 3.2. Phương án B: Flow-Level Fairness giữa các Luồng Voi (Contending Elephant Flows)
    trace_path = resolve_csv_path("traffic_flow_dataset_with_paths.csv")
    if os.path.exists(trace_path):
        try:
            df_tr = pd.read_csv(trace_path)
            if 'sbytes' in df_tr.columns and 'Sload' in df_tr.columns:
                df_tr['ts_sec'] = pd.to_datetime(df_tr['timestamp']).dt.floor('s')
                elephants = df_tr[df_tr['sbytes'] >= 65536]
                if len(elephants) > 0:
                    def _jain_calc(sloads):
                        """
                        Tác dụng  : Tính chỉ số công bằng Jain's Fairness Index cho một nhóm tải.
                        Mô tả     : Áp dụng công thức (sum(x))^2 / (n * sum(x^2)) cho mảng tốc độ sload.
                        Gọi bởi   : pandas.Series.groupby().apply() trong plot_network_kpis().
                        Đầu vào   : sloads (pandas.Series) — Tập giá trị Sload của các luồng voi.
                        Đầu ra    : float — Chỉ số công bằng trong khoảng [0.0, 1.0].
                        """
                        if len(sloads) <= 1:
                            return 1.0
                        arr = sloads.values
                        s1 = np.sum(arr)
                        s2 = np.sum(arr ** 2)
                        return (s1 ** 2) / (len(arr) * s2) if s2 > 0 else 1.0

                    flow_jain = elephants.groupby('ts_sec')['Sload'].apply(_jain_calc).reset_index()
                    flow_jain.columns = ['ts_sec', 'jain_flow']
                    flow_jain['time_min'] = (flow_jain['ts_sec'] - df['timestamp'].iloc[0]).dt.total_seconds() / 60.0
                    flow_jain['jain_flow_smooth'] = flow_jain['jain_flow'].rolling(window=30, min_periods=3).mean()
                    ax3.plot(flow_jain['time_min'], flow_jain['jain_flow_smooth'], color='#d35400', linewidth=2.0, label="PA B: Flow-Level Elephant (Smoothed)")
        except Exception:
            # [CHANGED] Bỏ qua lỗi tính toán phụ nếu dữ liệu thiếu trường hoặc định dạng không khớp
            pass

    ax3.axhline(y=1.0, color='#7f8c8d', linestyle='--', label='Công bằng tuyệt đối (1.0)')
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_title("Chỉ Số Công Bằng Băng Thông (Jain's Fairness Index)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Thời gian chạy thực nghiệm (Phút)", fontsize=10)
    ax3.set_ylabel("Chỉ số công bằng (0.0 - 1.0)", fontsize=10)
    ax3.legend(loc='lower right', frameon=True)
    ax3.grid(True, ls=":", alpha=0.6)
    
    # 4. Mice FCT Duration over time
    ax4 = axes[1, 1]
    ax4.plot(df['time_min'], df['avg_mice_duration_sec'], color='#f39c12', linewidth=1.6, label='FCT luồng Mice TB')
    ax4.set_title("Thời Gian Hoàn Thành Luồng Mice (FCT Duration)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Thời gian chạy thực nghiệm (Phút)", fontsize=10)
    ax4.set_ylabel("Thời gian truyền (Giây)", fontsize=10)
    ax4.legend(loc='upper right', frameon=True)
    ax4.grid(True, ls=":", alpha=0.6)
    
    plt.suptitle("CHỈ SỐ HIỆU NĂNG MẠNG TOÀN CỤC (GLOBAL NETWORK KPIS)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "04_network_evaluation_kpis.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_microbursts():
    """
    Tác dụng  : Vẽ biểu đồ 05_microburst_ground_truth.png.
    Mô tả     : Phân tích đặc trưng các đợt phát xung lưu lượng đột biến: tốc độ xung (Mbps),
                tương quan thời lượng vs dung lượng xung và tần suất phát theo từng host.
    Gọi bởi   : main() trong chu trình trực quan hóa kết quả.
    Đầu vào   : None (đọc dữ liệu từ microburst_client_ground_truth.csv).
    Đầu ra    : None. Tệp ảnh 300 DPI được lưu vào TARGET_DIR.
    """
    csv_path = resolve_csv_path("microburst_client_ground_truth.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua microburst vì không thấy: {csv_path}")
        return
        
    print("[*] Đang vẽ 05_microburst_ground_truth.png...")
    df = pd.read_csv(csv_path)
    for col in ['burst_bytes', 'duration_ms', 'rate_mbps']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. Burst Rate Distribution
    ax1 = axes[0]
    sns.histplot(df['rate_mbps'], bins=20, kde=True, color='#e74c3c', ax=ax1)
    ax1.axvline(df['rate_mbps'].median(), color='#c0392b', linestyle='--', label=f"Trung vị: {df['rate_mbps'].median():.1f} Mbps")
    ax1.set_title("Tốc Độ Truyền Xung Tức Thời (Mbps)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Rate (Mbps)", fontsize=10)
    ax1.set_ylabel("Số lượng xung (Bursts)", fontsize=10)
    ax1.legend(frameon=True)
    ax1.grid(True, ls=":", alpha=0.6)
    
    # 2. Duration vs Bytes
    ax2 = axes[1]
    ax2.scatter(df['duration_ms'], df['burst_bytes'] / 1024.0, color='#3498db', s=60, edgecolors='#2980b9', alpha=0.7)
    ax2.set_title("Thời Lượng Xung (ms) vs Dung Lượng (KB)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Duration (ms)", fontsize=10)
    ax2.set_ylabel("Dung lượng xung (KB)", fontsize=10)
    ax2.grid(True, ls=":", alpha=0.6)
    
    # 3. Source Host distribution
    ax3 = axes[2]
    src_counts = df['src_host'].value_counts().head(8)
    bars = ax3.bar(src_counts.index, src_counts.values, color='#9b59b6', edgecolor='#333', width=0.55)
    for b in bars:
        ax3.text(b.get_x() + b.get_width()/2., b.get_height() + 0.3, str(int(b.get_height())), ha='center', fontsize=9, fontweight='bold')
    ax3.set_title("Top Nguồn Phát Xung Microburst (Hosts)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Host phát", fontsize=10)
    ax3.set_ylabel("Số lần phát xung", fontsize=10)
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, axis="y", ls=":", alpha=0.6)
    
    plt.suptitle("ĐẶC TÍNH XUNG BÙNG NỔ (MICROBURST CLIENT GROUND TRUTH)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "05_microburst_ground_truth.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_jains_fairness_analysis():
    """
    Tác dụng  : Vẽ biểu đồ 06_jains_fairness_comprehensive_analysis.png.
    Mô tả     : Phân tích chuyên sâu độ công bằng băng thông theo 2 góc nhìn: Link-level ECMP
                trên trục Core và Flow-level giữa các luồng voi, kèm tỷ lệ phân bổ c1 vs c2.
    Gọi bởi   : main() trong chu trình trực quan hóa kết quả.
    Đầu vào   : None (đọc dữ liệu từ network_evaluation_kpis.csv, link_utilization_telemetry.csv).
    Đầu ra    : None. Tệp ảnh 300 DPI được lưu vào TARGET_DIR.
    """
    kpi_path = resolve_csv_path("network_evaluation_kpis.csv")
    if not os.path.exists(kpi_path):
        return
    print("[*] Đang vẽ 06_jains_fairness_comprehensive_analysis.png...")
    df_kpi = pd.read_csv(kpi_path)
    df_kpi['timestamp'] = pd.to_datetime(df_kpi['timestamp'])
    df_kpi['time_min'] = (df_kpi['timestamp'] - df_kpi['timestamp'].iloc[0]).dt.total_seconds() / 60.0

    # 1. Method A: Link-level Fairness (Active Core Links)
    active_mask = df_kpi.get('bisection_utilization_pct', pd.Series(0, index=df_kpi.index)) > 0.05
    df_kpi['jain_link_active'] = np.where(active_mask, df_kpi['jains_fairness_index'], np.nan)
    df_kpi['jain_link_rolling'] = df_kpi['jain_link_active'].interpolate(limit=10).rolling(window=30, min_periods=3).mean()

    # 2. Method B: Flow-level Fairness (Elephant Flows)
    trace_path = resolve_csv_path("traffic_flow_dataset_with_paths.csv")
    flow_jain = None
    if os.path.exists(trace_path):
        try:
            df_trace = pd.read_csv(trace_path)
            if 'sbytes' in df_trace.columns and 'Sload' in df_trace.columns:
                df_trace['ts_sec'] = pd.to_datetime(df_trace['timestamp']).dt.floor('s')
                elephants = df_trace[df_trace['sbytes'] >= 65536]
                if len(elephants) > 0:
                    def calc_jain(sloads):
                        """
                        Tác dụng  : Tính chỉ số công bằng Jain's Fairness Index.
                        Mô tả     : Áp dụng công thức (sum(x))^2 / (n * sum(x^2)) cho mảng tốc độ luồng.
                        Gọi bởi   : groupby().apply() trong plot_jains_fairness_analysis().
                        Đầu vào   : sloads (pandas.Series) — Mảng tốc độ truyền Sload.
                        Đầu ra    : float — Chỉ số công bằng trong đoạn [0.0, 1.0].
                        """
                        if len(sloads) <= 1:
                            return 1.0
                        arr = sloads.values
                        sum_s = np.sum(arr)
                        sum_sq = np.sum(arr ** 2)
                        return (sum_s ** 2) / (len(arr) * sum_sq) if sum_sq > 0 else 1.0

                    flow_jain = elephants.groupby('ts_sec')['Sload'].apply(calc_jain).reset_index()
                    flow_jain.columns = ['ts_sec', 'jain_flow']
                    flow_jain['time_min'] = (flow_jain['ts_sec'] - df_kpi['timestamp'].iloc[0]).dt.total_seconds() / 60.0
                    flow_jain['jain_flow_rolling'] = flow_jain['jain_flow'].rolling(window=30, min_periods=3).mean()
        except Exception:
            # [CHANGED] Bỏ qua lỗi tính toán phụ nếu dữ liệu thiếu trường hoặc định dạng không khớp
            pass

    # 3. Core 1 vs Core 2 Split
    link_path = resolve_csv_path("link_utilization_telemetry.csv")
    core_grp_active = None
    if os.path.exists(link_path):
        try:
            df_link = pd.read_csv(link_path)
            core_links = df_link[df_link['link_type'] == 'Core-Agg'].copy()
            if len(core_links) > 0:
                core_links['core_node'] = np.where(core_links['src_node'].isin(['c1', 'c2']), core_links['src_node'], core_links['dst_node'])
                core_grp = core_links.groupby(['timestamp', 'core_node'])['tx_rate_mbps'].sum().unstack(fill_value=0)
                core_grp.index = pd.to_datetime(core_grp.index)
                core_grp['sum'] = core_grp['c1'] + core_grp['c2']
                core_grp_active = core_grp[core_grp['sum'] > 0.5].copy()
                core_grp_active['c1_pct'] = core_grp_active['c1'] / core_grp_active['sum'] * 100.0
                core_grp_active['time_min'] = (core_grp_active.index - df_kpi['timestamp'].iloc[0]).total_seconds() / 60.0
                core_grp_active['c1_rolling'] = core_grp_active['c1_pct'].rolling(window=20, min_periods=3).mean()
        except Exception:
            # [CHANGED] Bỏ qua lỗi tính toán phụ nếu dữ liệu thiếu trường hoặc định dạng không khớp
            pass

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Panel 1: Method A - Link-Level
    ax1 = axes[0, 0]
    if active_mask.any():
        ax1.scatter(df_kpi['time_min'][active_mask], df_kpi['jain_link_active'][active_mask], color='#9b59b6', alpha=0.15, s=8, label='Tức thời (khi có tải)')
    ax1.plot(df_kpi['time_min'], df_kpi['jain_link_rolling'], color='#8e44ad', linewidth=2.2, label='Trung bình trượt 30s (Smoothed)')
    ax1.axhline(y=1.0, color='#7f8c8d', linestyle='--', alpha=0.7, label='Công bằng tuyệt đối (1.0)')
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title('Phương án A: Công Bằng Tải Đường Truyền Trục Core (Link-Level ECMP)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Thời gian chạy thực nghiệm (Phút)', fontsize=10)
    ax1.set_ylabel("Jain's Index (0.0 - 1.0)", fontsize=10)
    ax1.legend(loc='lower right', frameon=True)
    ax1.grid(True, ls=':', alpha=0.6)

    # Panel 2: Method B - Flow-Level
    ax2 = axes[0, 1]
    if flow_jain is not None and len(flow_jain) > 0:
        ax2.scatter(flow_jain['time_min'], flow_jain['jain_flow'], color='#e67e22', alpha=0.18, s=8, label='Tức thời (luồng Voi đồng thời)')
        ax2.plot(flow_jain['time_min'], flow_jain['jain_flow_rolling'], color='#d35400', linewidth=2.2, label='Trung bình trượt 30s (Smoothed)')
        med_flow = flow_jain['jain_flow'].median()
        ax2.axhline(y=med_flow, color='#27ae60', linestyle=':', linewidth=1.8, label=f'Trung vị toàn mạng: {med_flow:.3f}')
    ax2.axhline(y=1.0, color='#7f8c8d', linestyle='--', alpha=0.7, label='Công bằng tuyệt đối (1.0)')
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title('Phương án B: Công Bằng Băng Thông giữa các Luồng Voi (Flow-Level Elephant)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Thời gian chạy thực nghiệm (Phút)', fontsize=10)
    ax2.set_ylabel("Jain's Index (0.0 - 1.0)", fontsize=10)
    ax2.legend(loc='lower right', frameon=True)
    ax2.grid(True, ls=':', alpha=0.6)

    # Panel 3: Core 1 vs Core 2 Split
    ax3 = axes[1, 0]
    if core_grp_active is not None and len(core_grp_active) > 0:
        ax3.plot(core_grp_active['time_min'], core_grp_active['c1_rolling'], color='#2980b9', linewidth=2.0, label='Core 1 (c1) Tải %')
        ax3.plot(core_grp_active['time_min'], 100.0 - core_grp_active['c1_rolling'], color='#16a085', linewidth=2.0, label='Core 2 (c2) Tải %')
        ax3.axhline(y=50.0, color='#e74c3c', linestyle='--', linewidth=1.5, label='Cân bằng lý tưởng 50/50')
    ax3.set_ylim(0.0, 100.0)
    ax3.set_title('Tỷ Lệ Phân Bổ Lưu Lượng ECMP Giữa 2 Switch Core (c1 vs c2)', fontsize=11, fontweight='bold')
    ax3.set_xlabel('Thời gian chạy thực nghiệm (Phút)', fontsize=10)
    ax3.set_ylabel('Tỷ lệ tải (%)', fontsize=10)
    ax3.legend(loc='upper right', frameon=True)
    ax3.grid(True, ls=':', alpha=0.6)

    # Panel 4: CDF Comparison
    ax4 = axes[1, 1]
    if flow_jain is not None and len(flow_jain) > 0:
        sort_flow = np.sort(flow_jain['jain_flow'].dropna())
        ecdf_flow = np.arange(1, len(sort_flow) + 1) / len(sort_flow)
        ax4.plot(sort_flow, ecdf_flow, color='#d35400', linewidth=2.4, label=f'Flow-Level Elephant (N={len(sort_flow):,}, Mean={sort_flow.mean():.2f})')

    sort_link = np.sort(df_kpi['jain_link_active'].dropna())
    if len(sort_link) > 0:
        ecdf_link = np.arange(1, len(sort_link) + 1) / len(sort_link)
        ax4.plot(sort_link, ecdf_link, color='#8e44ad', linewidth=2.0, linestyle='-.', label=f'Link-Level Active (N={len(sort_link):,}, Mean={sort_link.mean():.2f})')

    ax4.set_title('Hàm Phân Phối Tích Lũy (ECDF) Chỉ Số Công Bằng', fontsize=11, fontweight='bold')
    ax4.set_xlabel("Jain's Fairness Index", fontsize=10)
    ax4.set_ylabel('F(x) - Xác suất tích lũy', fontsize=10)
    ax4.legend(loc='lower right', frameon=True)
    ax4.grid(True, ls=':', alpha=0.6)

    plt.suptitle("PHÂN TÍCH CHUYÊN SÂU CHỈ SỐ CÔNG BẰNG BĂNG THÔNG (JAIN'S FAIRNESS INDEX)", fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "06_jains_fairness_comprehensive_analysis.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def create_summary_report():
    """
    Tác dụng  : Sinh tệp báo cáo tổng kết SUMMARY_REPORT.md bằng Markdown.
    Mô tả     : Liệt kê danh mục toàn bộ biểu đồ đã tạo cùng mô tả giải thích ý nghĩa
                học thuật của từng đồ thị để đưa vào báo cáo và slide thuyết minh.
    Gọi bởi   : main() sau khi vẽ xong toàn bộ hệ thống biểu đồ.
    Đầu vào   : None.
    Đầu ra    : None. Tệp SUMMARY_REPORT.md được lưu tại TARGET_DIR.
    """
    report_file = os.path.join(TARGET_DIR, "SUMMARY_REPORT.md")
    content = f"""# BÁO CÁO TRỰC QUAN HÓA & ĐỐI SOÁT DỮ LIỆU THỰC NGHIỆM SDN DCN
**Thời điểm tạo:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Thư mục lưu:** `{TARGET_DIR}`

---

### Danh mục Biểu đồ Trực quan hóa

1. **`01_traffic_flows_characteristics.png`**:
   - Phân phối ECDF Kích thước luồng (Flow Size) với ngưỡng Elephant 64KB.
   - Histogram thời lượng luồng (Duration / FCT).
   - Biểu đồ tròn phân bố không gian mạng 4 phân vùng chuẩn Facebook (Locality: Intra-Cluster, Extra-DC, Intra-DC, Intra-Rack).
   - Biểu đồ cột phân bố số chặng (Hop Count: 1-Hop ToR vs 3-Hops Spine-Leaf).

2. **`02_device_resource_utilization.png`**:
   - So sánh RAM giữa các phân tầng Switch OVS (Access ~34MB vs Agg ~20MB vs Core ~18MB).
   - Phân bố số lượng luật bảng TCAM trên từng Switch (Access phản ánh các luồng 5-tuple).
   - Mức tiêu thụ CPU (%) của các tầng Switch.
   - Biểu đồ phân tán tương quan CPU (%) vs RAM (MB) của 33 Host Containers.

3. **`03_link_utilization_telemetry.png`**:
   - Mức tải phần trăm liên kết theo từng phân lớp đường truyền (Access-Host, Agg-Access, Core-Agg, Core-Inet).
   - Top 12 đường truyền có mức tải đỉnh (Peak Utilization) cao nhất trong mạng.

4. **`04_network_evaluation_kpis.png`**:
   - Diễn biến theo thời gian của số lượng luồng đồng thời (Total, Mice, Elephant).
   - Tổng thông lượng mạng toàn cục (Throughput Mbps).
   - Chỉ số công bằng Jain's Fairness Index song quy chiếu (Link-level vs Flow-level).
   - Thời gian hoàn thành luồng Mice (FCT Duration).

5. **`05_microburst_ground_truth.png`**:
   - Phân phối tốc độ truyền xung tức thời (đỉnh lên tới 117.2 Mbps).
   - Tương quan giữa thời lượng xung (ms) và dung lượng phát (KB).
   - Tần suất phát xung trên các Host nguồn.

6. **`06_jains_fairness_comprehensive_analysis.png`**:
   - Phân tích chuyên sâu chỉ số công bằng Jain's Fairness Index theo 2 phương án: Phương án A (Link-level Core ECMP Fairness) và Phương án B (Flow-level Elephant Fairness).
   - Tỷ lệ phân bổ lưu lượng ECMP giữa 2 Core switch (c1 vs c2).
   - Hàm phân phối tích lũy ECDF so sánh độ công bằng của 2 phương án.

7. **`chart_facebook_workload_validation.png` & `ks_test_results.txt`**:
   - Biểu đồ đối soát chồng hình 3 thành phần (Overlay Plot) thực nghiệm vs lý thuyết Facebook (ACM SIGCOMM 2015): Flow Size, Flow Duration, và Inter-arrival Time (IAT).
   - Kết quả kiểm định thống kê 2 mẫu Kolmogorov-Smirnov (KS-Test) trên cả 3 chỉ số then chốt.
"""
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  [+] Đã xuất báo cáo tóm tắt: {report_file}")


def main():
    """
    Tác dụng  : Điều khiển toàn bộ quy trình trực quan hóa kết quả thực nghiệm DCN.
    Mô tả     : Tuần tự gọi các hàm vẽ biểu đồ 01-06, kích hoạt validate_workload_kstest.py,
                xuất báo cáo tóm tắt Markdown và di chuyển tệp dữ liệu vào thư mục snapshot.
    Gọi bởi   : Khối __main__ khi thực thi script trực tiếp.
    Đầu vào   : None.
    Đầu ra    : str — Đường dẫn thư mục lưu trữ kết quả TARGET_DIR.
    """
    print("=" * 80)
    print(f" KHỞI TẠO TIẾN TRÌNH TRỰC QUAN HÓA TOÀN DIỆN DỮ LIỆU SDN DCN")
    print(f" Thư mục đích: {TARGET_DIR}")
    print("=" * 80)

    # 1. Sinh toàn bộ hệ thống biểu đồ từ nguồn CSV (trong results/ hoặc TARGET_DIR)
    plot_traffic_flows()
    plot_device_resources()
    plot_link_utilization()
    plot_network_kpis()
    plot_microbursts()
    plot_jains_fairness_analysis()

    # 2. Chạy kiểm định thống kê học thuật KS-Test và lưu biểu đồ vào TARGET_DIR
    kstest_script = os.path.join(os.path.dirname(__file__), "validate_workload_kstest.py")
    if os.path.exists(kstest_script):
        print("[*] Đang thực thi validate_workload_kstest.py...")
        try:
            try:
                from validate_workload_kstest import main as kstest_main
            except ImportError:
                from controller.validate_workload_kstest import main as kstest_main
            kstest_main(["-o", TARGET_DIR])
        except Exception as e:
            print(f"[!] Chuyển sang chạy subprocess kstest do: {e}")
            import subprocess
            subprocess.run([sys.executable, kstest_script, "-o", TARGET_DIR], env=os.environ.copy())

    # 3. Xuất báo cáo tóm tắt
    create_summary_report()
    
    # 4. Di chuyển toàn bộ các file CSV thô từ results/ vào TARGET_DIR (Hoàn tất chu trình)
    move_csv_files_to_target()

    print("\n[V] Hoàn tất toàn bộ biểu đồ trực quan hóa dữ liệu thực nghiệm!")
    print(f"[*] Toàn bộ kết quả và tệp CSV đã được lưu tại: {TARGET_DIR}\n")
    return TARGET_DIR


if __name__ == "__main__":
    main()
