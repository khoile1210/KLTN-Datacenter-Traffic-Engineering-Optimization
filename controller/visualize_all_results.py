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
parser.add_argument("--no-trim", action="store_true", help="Không cắt bỏ phần đuôi idle toàn 0 ở cuối các tệp CSV")
parser.add_argument("--gold-dir", default=None, help="Thư mục chuẩn BC+PPO để vẽ đường ngang tham chiếu trên chart_14")
parser.add_argument("--window-min", type=float, default=5.0, help="Kích thước cửa sổ thời gian (phút) cho chart_14 (mặc định: 5.0)")
parser.add_argument("--progression", nargs="*", default=None, help="Danh sách các mốc Pha 2 dạng Label=Path (vd ECMP=results/... Init=results/... BC_PPO=results/...) để vẽ bộ biểu đồ đường chart_15a..i")
parser.add_argument("--warmup-sec", type=float, default=30.0, help="Số giây warm-up bỏ qua đầu mỗi mốc trong --progression (mặc định: 30.0)")
parser.add_argument("--bin-sec", type=float, default=15.0, help="Độ rộng cửa sổ trượt (giây) cho bộ biểu đồ đường --progression (mặc định: 15.0)")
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
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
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
    Tác dụng  : Gom chuyển toàn bộ tệp kết quả & thư mục checkpoint từ results/ vào TARGET_DIR.
    Mô tả     : Quét thư mục gốc results/, di chuyển toàn bộ file CSV, run_manifest.json,
                nfv_proxy_stats.json, file *.pt, thư mục checkpoint (vd: scratch_ckpts)
                và thư mục logs/ về thư mục snapshot tương ứng.
    Gọi bởi   : main() ở cuối chu trình xử lý trực quan hóa.
    Đầu vào   : None.
    Đầu ra    : list[str] — Danh sách tên các tệp/thư mục đã di chuyển thành công.
    """
    moved_files = []
    if not os.path.exists(RESULTS_DIR):
        return moved_files
    for fname in os.listdir(RESULTS_DIR):
        src_path = os.path.join(RESULTS_DIR, fname)
        dst_path = os.path.join(TARGET_DIR, fname)
        if os.path.abspath(src_path) == os.path.abspath(dst_path):
            continue
        is_target_file = os.path.isfile(src_path) and (
            fname.lower().endswith((".csv", ".pt"))
            or fname.lower() in ("run_manifest.json", "nfv_proxy_stats.json")
        )
        is_target_dir = os.path.isdir(src_path) and (
            fname.lower() in ("scratch_ckpts", "logs") or fname.lower().endswith("_ckpts")
        )
        if is_target_file or is_target_dir:
            if os.path.exists(dst_path):
                if os.path.isdir(dst_path):
                    shutil.rmtree(dst_path)
                else:
                    os.remove(dst_path)
            shutil.move(src_path, dst_path)
            moved_files.append(fname + ("/" if is_target_dir else ""))
    if moved_files:
        print(f"[*] Đã di chuyển {len(moved_files)} mục kết quả từ results/ vào {TARGET_DIR}:")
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
    # Chỉ tìm ngược vào thư mục snapshot cũ khi CẢ TARGET_DIR lẫn RESULTS_DIR đều không có bất kỳ CSV hiện hành nào
    has_current_run = any(
        os.path.isfile(os.path.join(d, f))
        for d in (TARGET_DIR, RESULTS_DIR)
        for f in ("completed_flows_dataset.csv", "traffic_flow_dataset_with_paths.csv", "network_evaluation_kpis.csv")
    )
    if has_current_run:
        return target_path
    # Tìm trong thư mục con mới nhất (chế độ đọc lại khi không có dữ liệu mới)
    subdirs = [
        os.path.join(RESULTS_DIR, d) for d in os.listdir(RESULTS_DIR)
        if os.path.isdir(os.path.join(RESULTS_DIR, d)) and not d.startswith('.')
        and d not in ('Excel', 'digitization_verification', 'scratch_ckpts')
        and not d.endswith('_ckpts')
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


POLLING_IDLE_TAIL_CSVS = (
    "network_evaluation_kpis.csv",
    "link_utilization_telemetry.csv",
    "device_resource_utilization.csv",
    "system_and_network_health.csv",
    "queue_occupancy_ecn.csv",
)

FLOW_BOUNDARY_CSVS = (
    "completed_flows_dataset.csv",
    "traffic_flow_dataset_with_paths.csv",
    "early_8ms_labeled_dataset.csv",
    "microburst_client_ground_truth.csv",
)


def _parse_timestamp_fast(ts_str):
    """
    Tác dụng  : Chuyển chuỗi timestamp ISO thành đối tượng datetime nhanh và an toàn.
    Mô tả     : Ưu tiên datetime.fromisoformat để tối ưu tốc độ khi quét file hàng triệu dòng,
                dự phòng bằng pandas.to_datetime nếu định dạng lạ.
    Gọi bởi   : _detect_active_cutoff_timestamp(), _read_last_csv_timestamp(), _trim_csv_after_timestamp().
    Đầu vào   : ts_str (str) — Chuỗi thời gian cần phân tích.
    Đầu ra    : datetime | None — Đối tượng datetime tương ứng hoặc None nếu không hợp lệ.
    """
    s = (ts_str or "").strip().strip('"').strip("'")
    if not s:
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        ts = pd.to_datetime(s, errors="coerce")
        if pd.isna(ts):
            return None
        return ts.to_pydatetime()


def _read_last_csv_timestamp(csv_path, ts_col=0):
    """
    Tác dụng  : Đọc timestamp của dòng dữ liệu cuối cùng trong tệp CSV mà không nạp cả tệp.
    Mô tả     : Đọc khối 16KB cuối tệp theo kiểu nhị phân để kiểm tra nhanh ngưỡng thời gian cuối.
    Gọi bởi   : _detect_active_cutoff_timestamp() và _trim_csv_after_timestamp().
    Đầu vào   : csv_path (str) — Đường dẫn tệp CSV; ts_col (int) — Chỉ số cột timestamp.
    Đầu ra    : datetime | None — Timestamp cuối cùng trong tệp.
    """
    try:
        file_size = os.path.getsize(csv_path)
        if file_size <= 0:
            return None
        with open(csv_path, "rb") as fh:
            if file_size > 16384:
                fh.seek(-16384, os.SEEK_END)
            tail_lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        if not tail_lines:
            return None
        last_line = tail_lines[-1].decode("utf-8", errors="ignore")
        parts = last_line.split(",")
        if len(parts) <= ts_col:
            return None
        if parts[ts_col].strip().lower() == "timestamp":
            return None
        return _parse_timestamp_fast(parts[ts_col])
    except Exception:
        return None


def _detect_active_cutoff_timestamp():
    """
    Tác dụng  : Xác định mốc thời gian cuối cùng có lưu lượng thực nghiệm hoạt động.
    Mô tả     : Kết hợp mốc cuối cùng có active_flows_count > 0 trong network_evaluation_kpis.csv
                với timestamp tối đa của các tệp luồng thực tế để không cắt nhầm luồng hợp lệ.
    Gọi bởi   : trim_idle_csv_tails(), plot_network_kpis(), plot_jains_fairness_analysis().
    Đầu vào   : None.
    Đầu ra    : datetime | None — Mốc thời gian kết thúc pha chạy traffic (cutoff).
    """
    candidates = []

    kpi_path = resolve_csv_path("network_evaluation_kpis.csv")
    if os.path.exists(kpi_path):
        try:
            df_kpi = pd.read_csv(kpi_path)
            if len(df_kpi) > 0 and "timestamp" in df_kpi.columns:
                if "active_flows_count" in df_kpi.columns:
                    act_mask = pd.to_numeric(df_kpi["active_flows_count"], errors="coerce").fillna(0) > 0
                elif "total_network_throughput_mbps" in df_kpi.columns:
                    # Fallback tránh nhiễu ARP/LLDP nền ~0.01 Mbps
                    act_mask = pd.to_numeric(df_kpi["total_network_throughput_mbps"], errors="coerce").fillna(0) > 0.1
                else:
                    act_mask = pd.Series(False, index=df_kpi.index)

                if act_mask.any():
                    last_ts = _parse_timestamp_fast(str(df_kpi.loc[act_mask, "timestamp"].iloc[-1]))
                    if last_ts is not None:
                        candidates.append(last_ts)
        except Exception:
            pass

    for fname in FLOW_BOUNDARY_CSVS:
        fpath = resolve_csv_path(fname)
        if os.path.exists(fpath):
            last_ts = _read_last_csv_timestamp(fpath, ts_col=0)
            if last_ts is not None:
                candidates.append(last_ts)

    return max(candidates) if candidates else None


def _trim_csv_after_timestamp(csv_path, cutoff_dt):
    """
    Tác dụng  : Cắt bỏ các dòng có timestamp > cutoff_dt ở phần cuối tệp CSV (streaming in-place).
    Mô tả     : Đọc từng dòng ở chế độ nhị phân để bảo toàn nguyên vẹn định dạng gốc của các dòng giữ lại,
                ghi ra tệp tạm rồi thay thế nguyên tử khi thực sự có dòng bị cắt bỏ.
    Gọi bởi   : trim_idle_csv_tails().
    Đầu vào   : csv_path (str) — Đường dẫn CSV cần cắt; cutoff_dt (datetime) — Ngưỡng thời gian giữ lại.
    Đầu ra    : tuple[int, int, int] — (total_data_rows, kept_rows, trimmed_rows).
    """
    with open(csv_path, "rb") as fin:
        header = fin.readline()
    if not header:
        return (0, 0, 0)

    header_cols = [c.strip().lower() for c in header.decode("utf-8", errors="ignore").split(",")]
    if "timestamp" not in header_cols:
        return (0, 0, 0)
    ts_col = header_cols.index("timestamp")

    # Nếu dòng cuối đã nằm trước hoặc tại cutoff_dt thì không cần ghi lại tệp
    last_dt = _read_last_csv_timestamp(csv_path, ts_col=ts_col)
    if last_dt is not None and last_dt <= cutoff_dt:
        return (0, 0, 0)

    tmp_path = csv_path + ".trim_tmp"
    total_rows = 0
    kept_rows = 0
    trimmed_rows = 0

    try:
        with open(csv_path, "rb") as fin, open(tmp_path, "wb") as fout:
            hdr_line = fin.readline()
            fout.write(hdr_line)
            for raw_line in fin:
                if not raw_line.strip():
                    continue
                total_rows += 1
                if ts_col == 0:
                    ts_bytes = raw_line.split(b",", 1)[0]
                else:
                    parts = raw_line.split(b",")
                    ts_bytes = parts[ts_col] if len(parts) > ts_col else b""
                row_dt = _parse_timestamp_fast(ts_bytes.decode("ascii", errors="ignore"))
                if row_dt is None or row_dt <= cutoff_dt:
                    fout.write(raw_line)
                    kept_rows += 1
                else:
                    trimmed_rows += 1

        if trimmed_rows > 0:
            os.replace(tmp_path, csv_path)
        else:
            os.remove(tmp_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        raise

    return (total_rows, kept_rows, trimmed_rows)


def trim_idle_csv_tails():
    """
    Tác dụng  : Tự động dọn bỏ phần dữ liệu idle ở cuối các tệp CSV polling trước khi vẽ biểu đồ.
    Mô tả     : Chỉ áp dụng cho các tệp nằm trong TARGET_DIR hoặc RESULTS_DIR hiện hành nhằm đảm bảo an toàn,
                giữ nguyên toàn bộ pha chạy traffic thực tế và loại bỏ các dòng 0 sau khi traffic đã dừng.
    Gọi bởi   : main() trước bước vẽ toàn bộ biểu đồ.
    Đầu vào   : None.
    Đầu ra    : datetime | None — Mốc cutoff đã dùng (hoặc None nếu không cần/không cắt được).
    """
    cutoff_dt = _detect_active_cutoff_timestamp()
    if cutoff_dt is None:
        return None

    allowed_dirs = {os.path.abspath(TARGET_DIR), os.path.abspath(RESULTS_DIR)}
    trimmed_any = False

    print(f"[*] Kiểm tra & cắt đuôi dữ liệu idle sau mốc traffic cuối ({cutoff_dt.strftime('%Y-%m-%d %H:%M:%S.%f')})...")
    for fname in POLLING_IDLE_TAIL_CSVS:
        csv_path = resolve_csv_path(fname)
        if not os.path.exists(csv_path):
            continue
        if os.path.dirname(os.path.abspath(csv_path)) not in allowed_dirs:
            continue
        try:
            total, kept, trimmed = _trim_csv_after_timestamp(csv_path, cutoff_dt)
            if trimmed > 0:
                trimmed_any = True
                print(f"    [-] {fname}: cắt {trimmed:,}/{total:,} dòng idle cuối -> còn {kept:,} dòng")
        except Exception as e:
            print(f"    [!] Không thể cắt {fname}: {e}")

    if not trimmed_any:
        print("    [=] Không có dữ liệu idle dư thừa ở cuối các tệp CSV.")
    return cutoff_dt


def _slice_active_window(df):
    """
    Tác dụng  : Cắt bỏ phần đuôi idle trong DataFrame KPI trước khi tính toán và vẽ biểu đồ.
    Mô tả     : Giữ dữ liệu đến thời điểm cuối cùng còn active_flows_count > 0 (hoặc mốc cutoff chung)
                nhằm tránh kéo dài trục thời gian sang pha rỗi ngay cả khi bật --no-trim.
    Gọi bởi   : plot_network_kpis(), plot_jains_fairness_analysis().
    Đầu vào   : df (pd.DataFrame) — DataFrame đã có cột timestamp dạng datetime.
    Đầu ra    : pd.DataFrame — DataFrame đã loại bỏ phần đuôi idle.
    """
    if len(df) == 0 or "timestamp" not in df.columns:
        return df
    last_ts = None
    if "active_flows_count" in df.columns:
        act = pd.to_numeric(df["active_flows_count"], errors="coerce").fillna(0) > 0
        if act.any():
            last_ts = df.loc[act, "timestamp"].iloc[-1]
    if last_ts is not None:
        return df[df["timestamp"] <= last_ts].copy()
    return df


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
    if total_records == 0:
        print(f"[!] Tệp {csv_path} rỗng (0 bản ghi). Bỏ qua vẽ traffic flows.")
        return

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
    if num_completed == 0:
        print(f"[!] Tệp {csv_path} không có luồng hoàn tất hợp lệ (0 bản ghi). Bỏ qua vẽ traffic flows.")
        return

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

    # 2. Duration Distribution (Completed Flows True FCT — cắt trục X tại P99 tránh 1 outlier ép dẹt biểu đồ)
    ax2 = axes[0, 1]
    dur = pd.to_numeric(df_completed["dur"], errors="coerce").dropna()
    med_dur = dur.median()
    p90_dur = dur.quantile(0.90)
    p99_dur = dur.quantile(0.99)
    dur_plot = dur[dur <= p99_dur] if (len(dur) > 100 and float(dur.max()) > max(float(p99_dur) * 3.0, 2.0)) else dur
    sns.histplot(dur_plot, bins=40, kde=True, ax=ax2, color="#2ca02c", edgecolor="#1b661b")
    ax2.axvline(x=med_dur, color="#e67e22", linestyle="--", linewidth=1.8, label=f"Median P50 = {med_dur:.3f}s")
    ax2.axvline(x=p90_dur, color="#9b59b6", linestyle=":", linewidth=1.8, label=f"P90 = {p90_dur:.3f}s")
    if len(dur_plot) < len(dur):
        ax2.axvline(x=p99_dur, color="#7f8c8d", linestyle="-.", linewidth=1.3, label=f"P99 clip = {p99_dur:.3f}s (max={dur.max():.1f}s)")
    ax2.set_title(f"Phân phối Thời lượng luồng hoàn tất (True FCT, N={num_completed:,})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Duration / FCT (Giây)", fontsize=10)
    ax2.set_ylabel("Số lượng luồng", fontsize=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.grid(True, ls=":", alpha=0.6)

    # 3. Locality Breakdown (tránh chồng chữ nhãn khi có phân vùng < 3%)
    ax3 = axes[1, 0]
    locality_counts = df_completed["locality"].value_counts()
    tot_loc = max(int(locality_counts.sum()), 1)
    pcts = [100.0 * v / tot_loc for v in locality_counts.values]
    has_tiny_slice = any(p < 3.0 for p in pcts)
    colors = ["#2ecc71", "#3498db", "#e67e22", "#9b59b6", "#e74c3c"]
    wedges, texts, autotexts = ax3.pie(
        locality_counts.values,
        labels=None if has_tiny_slice else locality_counts.index,
        autopct=(lambda p: f"{p:.2f}%" if p >= 3.0 else "") if has_tiny_slice else "%1.2f%%",
        startangle=140,
        colors=colors[:len(locality_counts)],
        explode=[0.04] * len(locality_counts),
        textprops=dict(fontweight="bold")
    )
    for at in autotexts:
        at.set_color("white")
    if has_tiny_slice:
        leg_labels = [f"{name}: {cnt:,} ({100.0 * cnt / tot_loc:.2f}%)" for name, cnt in zip(locality_counts.index, locality_counts.values)]
        ax3.legend(wedges, leg_labels, title="Phân vùng Không gian", loc="lower left", fontsize=8.5, frameon=True)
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
    # [CHANGED] Kiểm tra phòng thủ: bỏ qua nếu file rỗng (0 bản ghi)
    if len(df) == 0:
        print(f"[!] Bỏ qua device resources vì file rỗng: {csv_path}")
        return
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


def _read_link_csv_safe(csv_path):
    """Đọc link_utilization_telemetry.csv an toàn cho cả định dạng 12 cột cũ và 16 cột 6D mới."""
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            hdr_line = f.readline().strip()
            first_row = f.readline().strip()
        if hdr_line and first_row and len(hdr_line.split(",")) == 12 and len(first_row.split(",")) == 16:
            cols16 = [
                "timestamp", "src_node", "dst_node", "src_port", "dst_port",
                "link_type", "capacity_mbps", "tx_bytes_delta", "tx_packets_delta",
                "tx_rate_mbps", "utilization_pct", "tx_dropped_delta", "tx_errors_delta",
                "backlog_bytes", "qdisc_drops_delta", "ce_packets_delta",
            ]
            return pd.read_csv(csv_path, names=cols16, skiprows=1, low_memory=False)
    except Exception:
        pass
    return pd.read_csv(csv_path, low_memory=False)


def plot_link_utilization():
    """
    Tác dụng  : Vẽ biểu đồ 03_link_utilization_telemetry.png.
    Mô tả     : Thể hiện chuỗi thời gian mức tải liên kết (Max từng tầng & P99 toàn mạng),
                phân phối mức tải khi hoạt động và Top 12 liên kết đối chiếu Peak (.max) vs P99.
    Gọi bởi   : main() trong chu trình trực quan hóa kết quả.
    Đầu vào   : None (đọc dữ liệu từ link_utilization_telemetry.csv).
    Đầu ra    : None. Tệp ảnh 300 DPI được lưu vào TARGET_DIR.
    """
    csv_path = resolve_csv_path("link_utilization_telemetry.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua link utilization vì không thấy: {csv_path}")
        return

    print("[*] Đang vẽ 03_link_utilization_telemetry.png...")
    df = _read_link_csv_safe(csv_path)
    # [CHANGED] Kiểm tra phòng thủ: bỏ qua nếu file rỗng (0 bản ghi)
    if len(df) == 0:
        print(f"[!] Bỏ qua link utilization vì file rỗng: {csv_path}")
        return
    for col in ['tx_rate_mbps', 'utilization_pct']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.22)

    # 1. Time-Series Link Utilization (%) theo thời gian thực nghiệm
    ax_ts = fig.add_subplot(gs[0, :])
    ts_parsed = pd.to_datetime(df['timestamp'], errors='coerce')
    valid_ts = df[ts_parsed.notna()].copy()
    valid_ts['_dt'] = ts_parsed[ts_parsed.notna()]
    if not valid_ts.empty:
        t0 = valid_ts['_dt'].min()
        valid_ts['elapsed_min'] = (valid_ts['_dt'] - t0).dt.total_seconds() / 60.0
        global_p99 = float(valid_ts['utilization_pct'].dropna().quantile(0.99))

        edge_mask = valid_ts['link_type'].astype(str).isin(['Access-Host', 'Agg-Access'])
        core_mask = valid_ts['link_type'].astype(str).eq('Core-Agg')

        # Gom theo cửa sổ ~2s (0.033 phút) để thấy rõ cả xung tức thời lẫn xu hướng bền vững
        valid_ts['time_bin'] = (valid_ts['elapsed_min'] * 30.0).round() / 30.0
        if edge_mask.any():
            edge_max = valid_ts[edge_mask].groupby('time_bin')['utilization_pct'].max()
            ax_ts.plot(
                edge_max.index, edge_max.values,
                color='#e74c3c', alpha=0.55, lw=1.0,
                label='Max Tức thời Biên (Access-Host / Agg-Access 15 Mbps)'
            )
        if core_mask.any():
            core_max = valid_ts[core_mask].groupby('time_bin')['utilization_pct'].max()
            ax_ts.plot(
                core_max.index, core_max.values,
                color='#8e44ad', lw=1.5, alpha=0.88,
                label=f'Max Tức thời Trục Lõi (Core-Agg 20 Mbps, Đỉnh={core_max.max():.2f}%)'
            )
        all_mean = valid_ts.groupby('time_bin')['utilization_pct'].mean()
        ax_ts.plot(
            all_mean.index, all_mean.values,
            color='#27ae60', lw=1.8,
            label=f'Trung bình Toàn mạng ({valid_ts["utilization_pct"].mean():.2f}%)'
        )
        ax_ts.axhline(
            global_p99, color='#2980b9', ls='--', lw=1.8,
            label=f'Ngưỡng P99 Toàn mạng = {global_p99:.2f}% (99% mẫu ≤ {global_p99:.2f}%)'
        )
        ax_ts.set_ylim(-2, 106)
        ax_ts.set_title("Diễn biến Mức tải Đường truyền Theo Thời gian (Gai Microburst vs P99 Bền vững)", fontsize=11.5, fontweight="bold")
        ax_ts.set_xlabel("Thời gian chạy thực nghiệm (Phút)", fontsize=10)
        ax_ts.set_ylabel("Mức tải - Utilization (%)", fontsize=10)
        ax_ts.legend(loc='upper right', fontsize=8.8, ncol=2)
        ax_ts.grid(True, ls=":", alpha=0.6)

    # 2. Utilization by Link Type (Lọc các mẫu hoạt động > 0% để thấy rõ phân bố tải thực tế, tránh bẹp hộp do mẫu rỗi)
    ax1 = fig.add_subplot(gs[1, 0])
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

    # 3. Diễn biến Mức tải theo Thời gian của Top 5 Liên kết (theo P99 cao nhất) - thay thế hoàn toàn biểu đồ cột max 100%
    ax2 = fig.add_subplot(gs[1, 1])
    df['link_pair'] = df['src_node'].astype(str) + " -> " + df['dst_node'].astype(str)
    top5_pairs = (
        df.groupby('link_pair')['utilization_pct']
        .apply(lambda s: s.dropna().quantile(0.99) if len(s.dropna()) > 0 else 0.0)
        .sort_values(ascending=False)
        .head(5)
    )

    if not valid_ts.empty and len(top5_pairs) > 0:
        valid_ts['link_pair'] = valid_ts['src_node'].astype(str) + " -> " + valid_ts['dst_node'].astype(str)
        # Gom theo cửa sổ ~10s (6 bins/phút) để đường thời gian của từng liên kết dễ quan sát, không bị rối
        valid_ts['time_bin_10s'] = (valid_ts['elapsed_min'] * 6.0).round() / 6.0
        pal = ['#e74c3c', '#2980b9', '#27ae60', '#f39c12', '#8e44ad']
        for idx, (lp_name, p99_val) in enumerate(top5_pairs.items()):
            sub_lp = valid_ts[valid_ts['link_pair'] == lp_name]
            series_lp = sub_lp.groupby('time_bin_10s')['utilization_pct'].mean()
            ax2.plot(
                series_lp.index,
                series_lp.values,
                color=pal[idx % len(pal)],
                lw=1.7,
                alpha=0.9,
                label=f"{lp_name} (P99={p99_val:.1f}%)"
            )
        ax2.set_title("Diễn biến Mức tải Theo Thời gian: Top 5 Liên kết Bận nhất (theo P99)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Thời gian chạy thực nghiệm (Phút)", fontsize=10)
        ax2.set_ylabel("Mức tải TB cửa sổ 10s (%)", fontsize=10)
        ax2.legend(loc='upper right', fontsize=8.2)
        ax2.grid(True, ls=":", alpha=0.6)
    else:
        ax2.text(0.5, 0.5, "Không đủ dữ liệu chuỗi thời gian", ha="center", va="center", transform=ax2.transAxes)

    plt.suptitle("VIỄN TRẮC ĐƯỜNG TRUYỀN & HIỆU SUẤT LIÊN KẾT (LINK TELEMETRY)", fontsize=14, fontweight="bold", y=0.98)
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
    # [CHANGED] Kiểm tra phòng thủ: bỏ qua nếu file rỗng (0 bản ghi)
    if len(df) == 0:
        print(f"[!] Bỏ qua KPI vì file rỗng: {csv_path}")
        return
    df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed', errors='coerce')
    df = df.dropna(subset=['timestamp']).copy()
    df = _slice_active_window(df)
    # Lọc bỏ dòng sentinel OpenFlow UINT64_MAX (2^64-1) & xả rác lúc teardown OVS cuối phiên
    if 'total_network_throughput_mbps' in df.columns:
        df = df[pd.to_numeric(df['total_network_throughput_mbps'], errors='coerce').fillna(0.0) <= 1e4].copy()
    if 'total_network_drops' in df.columns:
        df = df[pd.to_numeric(df['total_network_drops'], errors='coerce').fillna(0.0) < 1e12].copy()
    if len(df) > 20 and 'avg_mice_duration_sec' in df.columns:
        t_end_kpi = df['timestamp'].iloc[-1]
        is_tail_flush = ((t_end_kpi - df['timestamp']).dt.total_seconds() <= 10.0) & (
            pd.to_numeric(df['avg_mice_duration_sec'], errors='coerce').fillna(0.0) > 5.0
        )
        df = df[~is_tail_flush].copy()
    if len(df) == 0:
        print(f"[!] Bỏ qua KPI vì không còn bản ghi hợp lệ sau khi lọc sentinel: {csv_path}")
        return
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
    # [CHANGED] Kiểm tra phòng thủ: bỏ qua nếu file rỗng (0 bản ghi)
    if len(df) == 0:
        print(f"[!] Bỏ qua microburst vì file rỗng: {csv_path}")
        return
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
    # [CHANGED] Kiểm tra phòng thủ: bỏ qua nếu file rỗng (0 bản ghi)
    if len(df_kpi) == 0:
        print(f"[!] Bỏ qua jains fairness vì file rỗng: {kpi_path}")
        return
    df_kpi['timestamp'] = pd.to_datetime(df_kpi['timestamp'])
    df_kpi = _slice_active_window(df_kpi)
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
            df_link = _read_link_csv_safe(link_path)
            df_link['tx_rate_mbps'] = pd.to_numeric(df_link['tx_rate_mbps'], errors='coerce').fillna(0.0)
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


def plot_early_8ms_classifier_dataset():
    """
    Tác dụng  : Vẽ biểu đồ 07_early_8ms_classifier_dataset.png.
    Mô tả     : Phân tích toàn diện Dataset Dual-Scale (8ms + 8ms ~16ms) phục vụ AI Classifier:
                Hỗ trợ đồng thời định dạng chuẩn 3 lớp (0=Elephant, 1=Med/Burst, 2=Small Mice)
                và định dạng 2 lớp cũ (0=Elephant, 1=Mice).
    """
    csv_path = resolve_csv_path("early_8ms_labeled_dataset.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua biểu đồ Dataset AI 16ms vì chưa tìm thấy: {csv_path}")
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"[!] Lỗi đọc {csv_path}: {e}")
        return

    if df.empty or "label" not in df.columns or len(df) < 5:
        print(f"[!] Dataset {csv_path} chưa đủ số lượng bản ghi để vẽ biểu đồ (N={len(df)}).")
        return

    print("[*] Đang vẽ 07_early_8ms_classifier_dataset.png...")
    df = df.copy()
    has_fin_pair = "final_sbytes" in df.columns and "final_dbytes" in df.columns
    fin_tot = (df["final_sbytes"].fillna(0) + df["final_dbytes"].fillna(0)) if has_fin_pair else df["sbytes"].fillna(0)
    obs_tot = df["sbytes"].fillna(0) + df["dbytes"].fillna(0)

    # Phân tầng 3 lớp theo chuẩn SSoT (0=Elephant >=64KB & dur>20ms; 1=Med/Burst; 2=Small <16KB)
    is_3class = (df["label"] == 2).any()
    if is_3class:
        tier_label = df["label"]
    elif has_fin_pair and "final_dur" in df.columns:
        tier_label = np.where(
            (fin_tot >= 65536) & (df["final_dur"] > 0.020),
            0,
            np.where(fin_tot >= 16384, 1, 2)
        )
    else:
        tier_label = np.where(df["label"] == 0, 0, 2)
    df["_tier"] = tier_label

    total_n = len(df)
    n_eleph = int((df["_tier"] == 0).sum())
    n_med = int((df["_tier"] == 1).sum())
    n_small = int((df["_tier"] == 2).sum())

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Phân bố nhãn Ground-Truth (3 lớp hoặc 2 lớp)
    ax1 = axes[0, 0]
    if n_med > 0:
        labels_pie = [
            f"Small Mice (<16KB)\nN={n_small:,} ({n_small/total_n*100:.1f}%)",
            f"Med / Burst (16-64KB / <=20ms)\nN={n_med:,} ({n_med/total_n*100:.1f}%)",
            f"Elephant (>=64KB & >20ms)\nN={n_eleph:,} ({n_eleph/total_n*100:.1f}%)"
        ]
        counts_pie = [n_small, n_med, n_eleph]
        colors_pie = ["#2ecc71", "#f39c12", "#e74c3c"]
        explode_pie = [0.0, 0.03, 0.08] if n_eleph > 0 else [0.0, 0.0, 0.0]
    else:
        labels_pie = [
            f"Luồng Chuột (Mice)\nN={n_small:,} ({n_small/total_n*100:.1f}%)",
            f"Luồng Voi (Elephant)\nN={n_eleph:,} ({n_eleph/total_n*100:.1f}%)"
        ]
        counts_pie = [n_small, n_eleph]
        colors_pie = ["#2ecc71", "#e74c3c"]
        explode_pie = [0.0, 0.08] if n_eleph > 0 else [0.0, 0.0]

    _, _, autotexts = ax1.pie(
        counts_pie,
        labels=labels_pie,
        autopct=lambda p: f"{p:.1f}%" if p >= 1.0 else "",
        startangle=140,
        colors=colors_pie,
        explode=explode_pie,
        textprops=dict(fontweight="bold", fontsize=9.5)
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontweight("bold")
    imbalance_ratio = round((n_small + n_med) / max(n_eleph, 1), 2)
    ax1.set_title(f"Phân bố 3 Tầng Lưu lượng Dual-Scale 16ms (Tổng N={total_n:,})\nTỷ lệ Non-Elephant : Elephant = {imbalance_ratio}:1",
                  fontsize=11, fontweight="bold")

    # 2. ECDF Tổng dung lượng quan sát sớm (~16ms)
    ax2 = axes[0, 1]
    for tid, tname, tcol in [(2, "Small Mice", "#2ecc71"), (1, "Med/Burst", "#f39c12"), (0, "Elephant", "#e74c3c")]:
        vals = obs_tot[df["_tier"] == tid].dropna()
        vals = vals[vals > 0]
        if len(vals) > 0:
            sv = np.sort(vals)
            ecdf = np.arange(1, len(sv) + 1) / len(sv)
            ax2.plot(sv, ecdf, color=tcol, linewidth=2.3, label=f"{tname} (P50={vals.median():,.0f} B)")

    # Đọc động ngưỡng Stage 2 Byte-Gate thực tế từ traffic_config.json (mặc định 32 KB) + Adaptive Gate 16 KB
    gate_bytes = 32768
    try:
        t_cfg_p = os.path.join(os.path.dirname(__file__), "traffic_config.json")
        if os.path.exists(t_cfg_p):
            with open(t_cfg_p, "r", encoding="utf-8") as _tf:
                gate_bytes = int(json.load(_tf).get("gated_steering", {}).get("stage2_byte_gate_threshold_bytes", 32768))
    except Exception:
        pass
    ax2.axvline(x=16384, color="#2980b9", linestyle=":", linewidth=1.4, label="Adaptive Gate (16 KB, P≥0.85)")
    ax2.axvline(x=gate_bytes, color="#8e44ad", linestyle="--", linewidth=1.6, label=f"Stage 2 Gate ({gate_bytes // 1024} KB)")
    ax2.set_xscale("log")
    ax2.set_title("ECDF Dung lượng Tích lũy Sớm (~16ms Bi-flow)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Early Observed Bytes (sbytes + dbytes) [Thang Log]", fontsize=10)
    ax2.set_ylabel("F(x) - Xác suất tích lũy", fontsize=10)
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(True, which="both", ls=":", alpha=0.6)

    # 3. Phân tách đặc trưng: tail_byte_rate (hoặc pkt_rate) vs smeansz
    ax3 = axes[1, 0]
    sample_df = df.sample(min(len(df), 2500), random_state=42) if len(df) > 2500 else df
    y_col = "tail_byte_rate" if "tail_byte_rate" in sample_df.columns else "pkt_rate"
    for tid, tname, tcol, alp in [(2, "Small", "#2ecc71", 0.35), (1, "Med/Burst", "#f39c12", 0.5), (0, "Elephant", "#e74c3c", 0.7)]:
        sub = sample_df[sample_df["_tier"] == tid]
        if len(sub) > 0 and "smeansz" in sub.columns:
            ax3.scatter(sub["smeansz"], sub[y_col], color=tcol, alpha=alp, s=28, label=f"{tname} (N={len(sub):,})")

    ax3.axvline(x=1500, color="#2980b9", linestyle="--", linewidth=1.2, alpha=0.7, label="Ethernet MTU (1500B)")
    ax3.set_title(f"Không gian Đặc trưng: smeansz vs {y_col}", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Mean Packet Size - smeansz (Bytes/Packet)", fontsize=10)
    ax3.set_ylabel(f"{y_col}", fontsize=10)
    ax3.legend(loc="upper left", frameon=True)
    ax3.grid(True, ls=":", alpha=0.6)

    # 4. Tương quan Tải sớm Sload (Mbps) vs Tổng dung lượng cả đời (KB)
    ax4 = axes[1, 1]
    sload_mbps = (sample_df["Sload"] * 8.0) / 1e6
    sample_fin_tot = (sample_df["final_sbytes"] + sample_df["final_dbytes"]) if has_fin_pair else sample_df["sbytes"]
    final_kb = np.maximum(sample_fin_tot / 1024.0, 0.05)

    for tid, tname, tcol in [(2, "Small", "#2ecc71"), (1, "Med/Burst", "#f39c12"), (0, "Elephant", "#e74c3c")]:
        mask = sample_df["_tier"] == tid
        if mask.any():
            ax4.scatter(sload_mbps[mask], final_kb[mask], color=tcol, alpha=0.55, s=28, label=tname)

    ax4.axhline(y=64, color="#d35400", linestyle="--", linewidth=1.8, label="Ngưỡng Elephant SSoT (64 KB)")
    ax4.set_yscale("log")
    ax4.set_title("Tương quan: Tốc độ Sớm Sload vs Dung lượng Tổng Cả đời", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Early Send Load - Sload (Mbps)", fontsize=10)
    ax4.set_ylabel("Final Total Bytes (KB) [Thang Log]", fontsize=10)
    ax4.legend(loc="upper left", frameon=True)
    ax4.grid(True, which="both", ls=":", alpha=0.6)

    plt.suptitle("PHÂN TÍCH ĐẶC THÙ DATASET DUAL-SCALE 16MS & GROUND-TRUTH 3 PHÂN TẦNG", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "07_early_8ms_classifier_dataset.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_time_to_steer_11_stages():
    """
    Vẽ biểu đồ chart_10_time_to_steer_11_stage_breakdown.png (WP12) từ time_to_steer_11_stages.csv.
    """
    csv_path = resolve_csv_path("time_to_steer_11_stages.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua chart_10 Time-to-Steer vì chưa tìm thấy: {csv_path}")
        return
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"[!] Lỗi đọc {csv_path}: {e}")
        return
    if df.empty or len(df) < 1:
        print(f"[!] Dataset {csv_path} chưa có dữ liệu Time-to-Steer.")
        return

    print("[*] Đang vẽ chart_10_time_to_steer_11_stage_breakdown.png...")
    stage_cols = [f"stage{i}_ms" for i in range(1, 12)]
    stage_labels = [
        "1. Packet-In -> Init",
        "2. Handshake -> Payload Wake",
        "3. Beat 1 Tap (8ms)",
        "4. Beat 2 Tail (8ms) -> IPC",
        "5. IPC 6654 Recv",
        "6. Pre-filter -> ZMQ",
        "7. ZMQ Net -> AI",
        "8. LightGBM 13f",
        "9. GAT+PPO Infer",
        "10. AI Reply -> Gate/IPC",
        "11. FlowMod + Barrier ACK"
    ]
    means = [float(pd.to_numeric(df[c], errors="coerce").dropna().mean() or 0.0) for c in stage_cols if c in df.columns]
    p95s = [float(pd.to_numeric(df[c], errors="coerce").dropna().quantile(0.95) or 0.0) for c in stage_cols if c in df.columns]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    ax1, ax2 = axes
    y_pos = np.arange(len(means))
    ax1.barh(y_pos - 0.18, means, height=0.35, color="#3498db", label="Mean (ms)")
    ax1.barh(y_pos + 0.18, p95s, height=0.35, color="#e67e22", label="P95 (ms)")
    max_bar = max(max(p95s, default=1.0), max(means, default=1.0), 1.0)
    for yi, (mv, pv) in enumerate(zip(means, p95s)):
        ax1.text(max(mv, pv) + max_bar * 0.015, yi, f"{mv:.2f} / {pv:.2f} ms", va="center", fontsize=8.0, color="#2c3e50")
    ax1.set_xlim(0, max_bar * 1.24)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stage_labels[:len(means)], fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Độ trễ (ms)", fontsize=10)
    ax1.set_title("Phân rã 11 Giai đoạn Time-to-Steer (Mean vs P95)", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right")
    ax1.grid(True, axis="x", ls=":", alpha=0.6)

    tot_tts = pd.to_numeric(df.get("total_tts_ms", pd.Series(dtype=float)), errors="coerce").dropna()
    act_tts = (
        pd.to_numeric(df["active_tts_ms"], errors="coerce").dropna()
        if "active_tts_ms" in df.columns
        else (tot_tts - pd.to_numeric(df.get("stage2_ms", 0.0), errors="coerce").fillna(0.0)).clip(lower=0.0)
    )
    if len(tot_tts) > 0:
        sv = np.sort(tot_tts)
        ecdf = np.arange(1, len(sv) + 1) / len(sv)
        ax2.plot(sv, ecdf, color="#8e44ad", linewidth=2.4, label=f"Flow-Birth TTS T0->T11 (Mean={tot_tts.mean():.2f}ms, P95={tot_tts.quantile(0.95):.2f}ms)")
        ax2.axvline(x=tot_tts.median(), color="#8e44ad", ls=":", lw=1.2, alpha=0.7)
    if len(act_tts) > 0:
        sv_a = np.sort(act_tts)
        ecdf_a = np.arange(1, len(sv_a) + 1) / len(sv_a)
        ax2.plot(sv_a, ecdf_a, color="#27ae60", linewidth=2.4, label=f"Active TTS T2->T11 (Mean={act_tts.mean():.2f}ms, P95={act_tts.quantile(0.95):.2f}ms)")
        ax2.axvline(x=act_tts.median(), color="#27ae60", ls="--", lw=1.4)
    if len(tot_tts) > 0 or len(act_tts) > 0:
        ax2.legend(loc="lower right", fontsize=8.5)
    ax2.set_title(f"ECDF Tổng Độ trễ Điều hướng Đầu-Cuối (N={len(df):,})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Total Time-to-Steer (ms)", fontsize=10)
    ax2.set_ylabel("F(x) - Xác suất tích lũy", fontsize=10)
    ax2.grid(True, ls=":", alpha=0.6)

    plt.suptitle("WP12: TIME-TO-STEER 11-STAGE TELEMETRY BREAKDOWN", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "chart_10_time_to_steer_11_stage_breakdown.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_nfv_proxy_and_gat_ppo_summary():
    """
    Vẽ biểu đồ chart_11_nfv_proxy_and_routing_summary.png tổng hợp:
      - NFV Proxy Slicer (64KB Flowcell) & Egress Reassembler (TCP OOO Reorder) từ nfv_proxy_stats.json
      - Quyết định định tuyến GAT+PPO 6D (phân bổ trọng số, độ nhạy hàng đợi/ECN, chọn Core, độ trễ suy luận) từ gat_ppo_decisions.csv
    """
    proxy_path = resolve_csv_path("nfv_proxy_stats.json")
    dec_path = resolve_csv_path("gat_ppo_decisions.csv")
    has_proxy = os.path.exists(proxy_path)
    has_dec = os.path.exists(dec_path)
    if not has_proxy and not has_dec:
        print("[!] Bỏ qua chart_11 NFV Proxy & GAT+PPO vì chưa tìm thấy nfv_proxy_stats.json hoặc gat_ppo_decisions.csv.")
        return

    proxy_stats = {}
    if has_proxy:
        try:
            with open(proxy_path, "r", encoding="utf-8") as f:
                proxy_stats = json.load(f) or {}
        except Exception:
            proxy_stats = {}

    dec_df = pd.DataFrame()
    if has_dec:
        try:
            dec_df = pd.read_csv(dec_path)
        except Exception:
            dec_df = pd.DataFrame()

    if not proxy_stats and dec_df.empty:
        return

    print("[*] Đang vẽ chart_11_nfv_proxy_and_routing_summary.png...")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10))
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    # Panel 1: NFV Proxy Slicer & Egress Reassembler Counters
    if proxy_stats:
        slicer_blk = proxy_stats.get("slicer") if isinstance(proxy_stats.get("slicer"), dict) else {}
        reasm_blk = proxy_stats.get("reassembler") if isinstance(proxy_stats.get("reassembler"), dict) else {}
        pkt_sliced = int(slicer_blk.get("packets_sliced", 0) or 0)
        cells_done = int(slicer_blk.get("cells_completed", proxy_stats.get("ingress_tx_flowcells", 0)) or 0)
        bytes_sliced_mb = float(slicer_blk.get("bytes_sliced", 0) or 0) / 1e6
        pkt_inorder = int(reasm_blk.get("packets_in_order", 0) or 0)
        pkt_reordered = int(reasm_blk.get("packets_reordered", proxy_stats.get("egress_reordered_pkts", 0)) or 0)
        pkt_buffered = int(reasm_blk.get("packets_buffered", 0) or 0)
        timeout_flushes = int(reasm_blk.get("timeout_flushes", 0) or 0)

        labels = [
            "Timeout Flushes (4ms)",
            "Packets Buffered (OOO)",
            "Packets Reordered (Fixed)",
            "Packets In-Order",
            "64KB Flowcells Completed",
            "Packets Sliced (Ingress)",
        ]
        vals = [timeout_flushes, pkt_buffered, pkt_reordered, pkt_inorder, cells_done, pkt_sliced]
        bar_colors = ["#e74c3c", "#f39c12", "#2ecc71", "#1abc9c", "#9b59b6", "#3498db"]
        y_pos = np.arange(len(labels))
        ax1.barh(y_pos, vals, color=bar_colors, height=0.58)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels, fontsize=9.5)
        for yi, val in enumerate(vals):
            ax1.text(val + max(max(vals) * 0.015, 0.2), yi, f"{val:,}", va="center", fontsize=9)
        tot_rx = max(pkt_inorder + pkt_reordered, 1)
        ooo_pct = 100.0 * pkt_reordered / tot_rx
        ax1.set_xlabel("Số lượng gói / Flowcell", fontsize=10)
        ax1.set_title(
            f"NFV Proxy 64KB Flowcell & TCP Reorder\n(Sliced: {bytes_sliced_mb:.2f} MB | OOO Recovered: {ooo_pct:.2f}%)",
            fontsize=10.5, fontweight="bold"
        )
        ax1.grid(axis="x", ls=":", alpha=0.55)
    else:
        ax1.text(0.5, 0.5, "Chưa có dữ liệu nfv_proxy_stats.json\n(Chạy Full System kèm NFV Proxy để thu)", ha="center", va="center", fontsize=10)
        ax1.set_title("NFV Proxy 64KB Flowcell & TCP Reorder", fontsize=10.5, fontweight="bold")

    # Panel 2, 3, 4: GAT+PPO Routing Decisions
    ele_df = pd.DataFrame()
    if not dec_df.empty and "is_elephant" in dec_df.columns:
        ele_df = dec_df[pd.to_numeric(dec_df["is_elephant"], errors="coerce") == 1].copy()

    if not ele_df.empty and "top_weight" in ele_df.columns:
        tw = pd.to_numeric(ele_df["top_weight"], errors="coerce").dropna()
        tw_valid = tw[tw > 0.0]
        if len(tw_valid) > 0:
            bins = np.linspace(0.5, 1.0, 11)
            counts_h, _, _ = ax2.hist(tw_valid, bins=bins, color="#2980b9", edgecolor="white", alpha=0.88)
            ax2.axvline(tw_valid.mean(), color="#e74c3c", ls="--", lw=1.8, label=f"Mean Top Weight = {tw_valid.mean():.3f}")
            ax2.set_ylim(0, max(float(counts_h.max()), 1.0) * 1.18)
            ax2.legend(loc="upper right")
        ax2.set_xlabel("Trọng số nhánh ưu tiên (top_weight: 0.5=cân bằng, 1.0=dồn 1 nhánh)", fontsize=9.5)
        ax2.set_ylabel("Số luồng Voi", fontsize=10)
        ax2.set_title(f"Phân bố Tỷ lệ Phân rải Đa đường GAT+PPO (N={len(tw_valid):,})", fontsize=10.5, fontweight="bold")
        ax2.grid(axis="y", ls=":", alpha=0.55)

        # Panel 3: Congestion awareness (ưu tiên cand_max_queue_norm cục bộ trên nhánh ứng viên v3; fallback max_queue_norm v2)
        if ("cand_max_queue_norm" in ele_df.columns or "max_queue_norm" in ele_df.columns) and "secondary_weight" in ele_df.columns:
            use_cand_q = "cand_max_queue_norm" in ele_df.columns
            q_col = "cand_max_queue_norm" if use_cand_q else "max_queue_norm"
            ecn_col = "cand_max_ecn_norm" if "cand_max_ecn_norm" in ele_df.columns else "max_ecn_norm"
            q_norm = pd.to_numeric(ele_df[q_col], errors="coerce").fillna(0.0)
            w1 = pd.to_numeric(ele_df["top_weight"], errors="coerce").fillna(0.5)
            w2 = pd.to_numeric(ele_df["secondary_weight"], errors="coerce").fillna(0.5)
            skew = (w1 - w2).abs()
            ecn_norm = pd.to_numeric(ele_df.get(ecn_col, 0.0), errors="coerce").fillna(0.0)
            sc = ax3.scatter(q_norm, skew, c=ecn_norm, cmap="YlOrRd", vmin=0.0, vmax=1.0, alpha=0.80, s=30, edgecolors="#7f8c8d", linewidths=0.35)
            plt.colorbar(sc, ax=ax3, label=ecn_col)
            ax3.axvline(0.40, color="#c0392b", ls=":", lw=1.5, label="Ngưỡng ECN K=30KB (0.40)")
            ax3.legend(loc="lower right", fontsize=8.5)
        ax3.set_xlabel(
            "Áp suất hàng đợi nhánh ứng viên (cand_max_queue_norm)"
            if "cand_max_queue_norm" in ele_df.columns
            else "Áp suất hàng đợi cực đại (max_queue_norm)",
            fontsize=10,
        )
        ax3.set_ylabel("Độ lệch trọng số bẻ tải |w1 - w2|", fontsize=10)
        ax3.set_title("Phản ứng Bẻ tải GAT+PPO theo Nghẽn Hàng đợi & ECN (6D)", fontsize=10.5, fontweight="bold")
        ax3.grid(True, ls=":", alpha=0.55)

        # Panel 4: Latency + Core distribution
        lat_s = pd.to_numeric(ele_df.get("dt_gat_ppo_ms", pd.Series(dtype=float)), errors="coerce").dropna()
        if len(lat_s) > 1:
            sv = np.sort(lat_s)
            cdf = np.arange(1, len(sv) + 1) / float(len(sv))
            ax4.plot(sv, cdf, color="#8e44ad", lw=2.2, label=f"Mean={lat_s.mean():.2f}ms | P95={lat_s.quantile(0.95):.2f}ms")
            ax4.axvline(2.5, color="#e74c3c", ls="--", lw=1.5, label="Ngưỡng mục tiêu (< 2.5 ms)")
            ax4.legend(loc="lower right", fontsize=9)
        ax4.set_xlabel("Độ trễ suy luận GAT+PPO (ms)", fontsize=10)
        ax4.set_ylabel("ECDF F(x)", fontsize=10)
        ax4.set_title("ECDF Tốc độ Suy luận Live GAT+PPO 6D", fontsize=10.5, fontweight="bold")
        ax4.grid(True, ls=":", alpha=0.55)
    else:
        for ax, ttl in (
            (ax2, "Phân bố Trọng số Đa đường GAT+PPO"),
            (ax3, "Phản ứng GAT+PPO theo Queue & ECN 6D"),
            (ax4, "ECDF Tốc độ Suy luận Live GAT+PPO"),
        ):
            ax.text(0.5, 0.5, "Chưa có dữ liệu gat_ppo_decisions.csv", ha="center", va="center", fontsize=10)
            ax.set_title(ttl, fontsize=10.5, fontweight="bold")

    plt.suptitle("WP06 & WP07: NFV PROXY FLOWCELL & GAT+PPO 6D ROUTING DIAGNOSTICS", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "chart_11_nfv_proxy_and_routing_summary.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_online_finetune_convergence():
    """
    Vẽ biểu đồ chart_12_online_finetune_convergence.png (Pha 2a Online Fine-Tuning trên Containernet)
    từ results/online_finetune_history.csv.
    """
    csv_path = resolve_csv_path("online_finetune_history.csv")
    if not os.path.exists(csv_path):
        print(f"[!] Bỏ qua chart_12 Online Fine-Tuning vì chưa tìm thấy: {csv_path}")
        return
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"[!] Lỗi đọc {csv_path}: {e}")
        return
    if df.empty or len(df) < 1:
        print(f"[!] Dataset {csv_path} chưa có dữ liệu Online Fine-Tuning.")
        return

    print("[*] Đang vẽ chart_12_online_finetune_convergence.png...")
    steps = pd.to_numeric(df.get("update_step", pd.Series(range(1, len(df) + 1))), errors="coerce").fillna(0)
    rew = pd.to_numeric(df.get("mean_reward", 0.0), errors="coerce").fillna(0.0)
    ema_s = pd.to_numeric(df.get("ema_score", rew), errors="coerce").fillna(0.0)
    use_j_local = "mean_jains_local" in df.columns
    jains = pd.to_numeric(
        df["mean_jains_local"] if use_j_local else df.get("mean_jains", 1.0),
        errors="coerce",
    ).fillna(1.0)
    use_cand_p = "mean_cand_pressure" in df.columns
    if use_cand_p:
        sat_series = pd.to_numeric(df["mean_cand_pressure"], errors="coerce").fillna(0.0) * 100.0
        sat_label = "Mean Cand Pressure (%)"
    else:
        sat_series = pd.to_numeric(df.get("mean_max_util", 0.0), errors="coerce").fillna(0.0) * 100.0
        sat_label = "Max Link Util (%)"
    q_norm = pd.to_numeric(df.get("mean_max_queue_norm", 0.0), errors="coerce").fillna(0.0)
    ecn_norm = pd.to_numeric(df.get("mean_max_ecn_norm", 0.0), errors="coerce").fillna(0.0)
    saved_flag = pd.to_numeric(df.get("saved_best_ckpt", 0), errors="coerce").fillna(0)
    v_loss = pd.to_numeric(df.get("value_loss", 0.0), errors="coerce").fillna(0.0)
    p_loss = pd.to_numeric(df.get("policy_loss", 0.0), errors="coerce").fillna(0.0)
    m_drop = pd.to_numeric(df.get("mean_drop", 0.0), errors="coerce").fillna(0.0)
    kl_anchor = pd.to_numeric(df["kl_anchor"], errors="coerce").fillna(0.0) if "kl_anchor" in df.columns else None
    causal_ratio = (
        pd.to_numeric(df["causal_valid_ratio"], errors="coerce").dropna()
        if "causal_valid_ratio" in df.columns
        else pd.Series(dtype=float)
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6))
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    few_pts = len(steps) <= 3
    many_pts = len(steps) > 120
    ms_std = 6.5 if few_pts else (0.0 if many_pts else 3.5)
    roll_w = max(15, len(steps) // 40) if many_pts else 1

    # Panel 1: Online Reward & EMA Score + Best Checkpoint Markers
    if many_pts:
        rew_ma = rew.rolling(roll_w, min_periods=1).mean()
        ax1.plot(steps, rew, color="#3498db", alpha=0.22, lw=0.75, label="_nolegend_")
        ax1.plot(steps, rew_ma, color="#2980b9", lw=1.9, label=f"Batch Reward MA-{roll_w} (end={rew_ma.iloc[-1]:.3f})")
        ax1.plot(steps, ema_s, color="#2ecc71", lw=2.2, label=f"EMA Quality Score (end={ema_s.iloc[-1]:.3f})")
    else:
        ax1.plot(steps, rew, color="#3498db", marker="o", ms=ms_std, alpha=0.75, lw=1.6, label=f"Batch Mean Reward ({rew.iloc[-1]:.3f})")
        ax1.plot(steps, ema_s, color="#2ecc71", marker="D", ms=ms_std - 0.5 if few_pts else 2.5, lw=2.4, label=f"EMA Quality Score ({ema_s.iloc[-1]:.3f})")
    best_mask = saved_flag == 1
    if best_mask.any():
        star_s = 50 if best_mask.sum() > 20 else 110
        ax1.scatter(
            steps[best_mask], ema_s[best_mask],
            color="#e74c3c", marker="*", s=star_s, alpha=0.85, zorder=5,
            label=f"Saved Best Checkpoint ({int(best_mask.sum())}x)"
        )
    p1_title = "Online RL Reward & EMA Score"
    if len(causal_ratio) > 0:
        p1_title += f"\n(Causal Accepted Ratio: {causal_ratio.iloc[-1]*100:.1f}%, N_updates={len(steps):,})"
    ax1.set_title(p1_title, fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Mini-Batch PPO Update Step")
    ax1.set_ylabel("Reward / Score")
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(True, ls=":", alpha=0.55)

    # Panel 2: Live Candidate-Local Jain's Index & Candidate Pressure (%)
    ax2_r = ax2.twinx()
    j_label = "Jain's Fairness Local (Left)" if use_j_local else "Jain's Fairness Global (Left)"
    if many_pts:
        j_ma = jains.rolling(roll_w, min_periods=1).mean()
        sat_ma = sat_series.rolling(roll_w, min_periods=1).mean()
        ax2.plot(steps, jains, color="#27ae60", lw=0.6, alpha=0.18)
        l1 = ax2.plot(steps, j_ma, color="#27ae60", lw=2.1, label=f"{j_label} MA-{roll_w} ({j_ma.iloc[-1]:.3f})")
        ax2_r.plot(steps, sat_series, color="#e67e22", lw=0.6, alpha=0.18)
        l2 = ax2_r.plot(steps, sat_ma, color="#e67e22", lw=1.9, ls="--", label=f"{sat_label} MA-{roll_w} ({sat_ma.iloc[-1]:.1f}%)")
    else:
        l1 = ax2.plot(steps, jains, color="#27ae60", lw=2.0, marker="s", ms=ms_std, label=j_label)
        l2 = ax2_r.plot(steps, sat_series, color="#e67e22", lw=1.8, ls="--", marker="^", ms=ms_std, label=f"{sat_label} (Right)")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Mini-Batch PPO Update Step")
    ax2.set_ylabel(j_label.replace(" (Left)", ""), color="#27ae60")
    ax2_r.set_ylabel(sat_label, color="#e67e22")
    ax2.set_title("Live Candidate Path Balance & Pressure", fontsize=11, fontweight="bold")
    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=8.2)
    ax2.grid(True, ls=":", alpha=0.55)

    # Panel 3: 6D Queue, ECN Pressure & KL Anchor Drift
    if many_pts:
        q_ma = q_norm.rolling(roll_w, min_periods=1).mean()
        e_ma = ecn_norm.rolling(roll_w, min_periods=1).mean()
        ax3.plot(steps, q_norm, color="#8e44ad", alpha=0.18, lw=0.6)
        ax3.plot(steps, q_ma, color="#8e44ad", lw=2.0, label=f"Mean Max queue_norm MA-{roll_w} ({q_ma.iloc[-1]:.4f})")
        ax3.plot(steps, ecn_norm, color="#c0392b", alpha=0.18, lw=0.6)
        ax3.plot(steps, e_ma, color="#c0392b", lw=1.9, ls="--", label=f"Mean Max ecn_norm MA-{roll_w} ({e_ma.iloc[-1]:.4f})")
        if kl_anchor is not None and float(kl_anchor.max()) > 0.0:
            kl_ma = kl_anchor.rolling(roll_w, min_periods=1).mean()
            ax3.plot(steps, kl_ma, color="#2980b9", lw=1.7, ls="-.", label=f"KL Anchor Drift MA-{roll_w} ({kl_ma.iloc[-1]:.4f})")
        elif "approx_kl" in df.columns:
            akl = pd.to_numeric(df["approx_kl"], errors="coerce").fillna(0.0)
            akl_ma = akl.rolling(roll_w, min_periods=1).mean()
            ax3.plot(steps, akl_ma, color="#2980b9", lw=1.7, ls="-.", label=f"PPO Approx KL MA-{roll_w} ({akl_ma.iloc[-1]:.4f})")
    else:
        ax3.plot(steps, q_norm, color="#8e44ad", marker="o", ms=ms_std, lw=2.0, label=f"Mean Max queue_norm ({q_norm.iloc[-1]:.4f})")
        ax3.plot(steps, ecn_norm, color="#c0392b", marker="s", ms=ms_std - 0.5 if few_pts else 3.0, lw=1.8, ls="--", label=f"Mean Max ecn_norm ({ecn_norm.iloc[-1]:.4f})")
        if kl_anchor is not None:
            ax3.plot(steps, kl_anchor, color="#2980b9", marker="^", ms=ms_std, lw=1.6, ls="-.", label=f"KL Anchor Drift ({kl_anchor.iloc[-1]:.4f})")
    ax3.axhline(0.40, color="#7f8c8d", ls=":", lw=1.3, label="ECN Threshold K=30KB (0.40)")
    ymax_p3 = max(1.05, float(kl_anchor.max()) * 1.15 if (kl_anchor is not None and len(kl_anchor) and not many_pts) else 1.05)
    ax3.set_ylim(-0.04, ymax_p3)
    ax3.set_xlabel("Mini-Batch PPO Update Step")
    ax3.set_ylabel("Normalized Pressure / KL")
    ax3.set_title("6D Queue/ECN Pressure & KL Guard", fontsize=11, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=8.0)
    ax3.grid(True, ls=":", alpha=0.55)

    # Panel 4: GAT Actor & Critic Training Losses (Live PPO) + Packet Drop
    if many_pts:
        vl_ma = v_loss.rolling(roll_w, min_periods=1).mean()
        pl_ma = p_loss.rolling(roll_w, min_periods=1).mean()
        dr_ma = m_drop.rolling(roll_w, min_periods=1).mean()
        ax4.plot(steps, v_loss, color="#e67e22", alpha=0.16, lw=0.6)
        ax4.plot(steps, vl_ma, color="#e67e22", lw=2.1, label=f"Critic Value Loss MA-{roll_w} (end={vl_ma.iloc[-1]:.4f})")
        ax4.plot(steps, pl_ma, color="#2980b9", lw=1.7, alpha=0.9, label=f"Actor Policy Loss MA-{roll_w} (mean={p_loss.mean():.4f})")
        ax4.plot(steps, dr_ma, color="#c0392b", lw=1.6, ls=":", label=f"Batch Drop Rate MA-{roll_w} (mean={m_drop.mean():.4f})")
    else:
        ax4.plot(steps, v_loss, color="#e67e22", marker="o", ms=ms_std, lw=2.1, label=f"Critic GAT Value Loss (mean={v_loss.mean():.4f})")
        ax4.plot(steps, p_loss, color="#2980b9", marker="s", ms=ms_std, lw=1.7, alpha=0.85, label=f"Actor GAT Policy Loss (mean={p_loss.mean():.4f})")
        ax4.plot(steps, m_drop, color="#c0392b", marker="^", ms=ms_std - 0.5 if few_pts else 3.0, lw=1.5, ls=":", label=f"Batch Drop Rate (mean={m_drop.mean():.4f})")
    ax4.axhline(0.0, color="#7f8c8d", ls="--", lw=0.9)
    ax4.set_xlabel("Mini-Batch PPO Update Step")
    ax4.set_ylabel("Loss / Drop Rate")
    ax4.set_title("GAT Actor & Critic Losses During Online Adaptation", fontsize=11, fontweight="bold")
    ax4.legend(loc="upper right", fontsize=8.0)
    ax4.grid(True, ls=":", alpha=0.55)

    if len(steps) <= 6:
        int_ticks = sorted(set(int(round(x)) for x in steps))
        for ax_i in (ax1, ax2, ax3, ax4):
            ax_i.set_xticks(int_ticks)
            if len(int_ticks) == 1:
                ax_i.set_xlim(int_ticks[0] - 0.5, int_ticks[0] + 0.5)

    plt.suptitle("PHA 2a: ASYNCHRONOUS ONLINE FINE-TUNING CONVERGENCE & GAT LOSSES (LIVE)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "chart_12_online_finetune_convergence.png")
    safe_savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [+] Đã lưu: {out_file}")


def plot_gat_routing_quality_audit():
    """
    Vẽ biểu đồ chart_13_gat_routing_quality_audit.png đánh giá trực tiếp chất lượng quyết định định tuyến
    của GAT+PPO trên dữ liệu live (tương thích cả dữ liệu mới có counterfactual pressures lẫn dữ liệu cũ):
      - Panel 1: Asymmetric Accuracy hoặc Top Weight theo cand_util_spread (tách Push forward vs Pull reverse)
      - Panel 2: ECDF Áp suất chịu tải GAT+PPO vs Uniform 50/50 (hoặc Idle vs Congested |w1-w2|)
      - Panel 3: Phân bố độ lệch trọng số |w1 - w2| qua 3 chế độ mạng (Idle / Moderate / High Spread)
      - Panel 4: Phễu lọc nhân quả Online Fine-Tuning (Total -> Committed -> Causal Accepted vs Skipped)
    """
    dec_path = resolve_csv_path("gat_ppo_decisions.csv")
    onl_path = resolve_csv_path("online_finetune_history.csv")
    if not os.path.exists(dec_path):
        print(f"[!] Bỏ qua chart_13 GAT Routing Quality Audit vì chưa tìm thấy: {dec_path}")
        return
    try:
        dec_df = pd.read_csv(dec_path, low_memory=False)
    except Exception as e:
        print(f"[!] Lỗi đọc {dec_path}: {e}")
        return
    if dec_df.empty or "is_elephant" not in dec_df.columns:
        return

    ele_df = dec_df[pd.to_numeric(dec_df["is_elephant"], errors="coerce") == 1].copy()
    if ele_df.empty:
        return

    onl_df = pd.DataFrame()
    if os.path.exists(onl_path):
        try:
            onl_df = pd.read_csv(onl_path)
        except Exception:
            onl_df = pd.DataFrame()

    print("[*] Đang vẽ chart_13_gat_routing_quality_audit.png...")
    ele_df["w1"] = pd.to_numeric(ele_df.get("top_weight", 0.5), errors="coerce").fillna(0.5)
    ele_df["w2"] = pd.to_numeric(ele_df.get("secondary_weight", 0.5), errors="coerce").fillna(0.5)
    ele_df["skew"] = (ele_df["w1"] - ele_df["w2"]).abs()
    ele_df["spread"] = pd.to_numeric(ele_df.get("cand_util_spread", 0.0), errors="coerce").fillna(0.0)
    q_col = "cand_max_queue_norm" if "cand_max_queue_norm" in ele_df.columns else "max_queue_norm"
    ele_df["q_val"] = pd.to_numeric(ele_df.get(q_col, 0.0), errors="coerce").fillna(0.0)
    if "steer_direction" not in ele_df.columns:
        ele_df["steer_direction"] = "forward"

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel 1: Asymmetric Steering Accuracy (nếu có picked_best_path) hoặc Top Weight Push vs Pull
    has_picked = "picked_best_path" in ele_df.columns and "best_cand_pressure" in ele_df.columns and "worst_cand_pressure" in ele_df.columns
    if has_picked:
        ele_df["picked_best"] = pd.to_numeric(ele_df["picked_best_path"], errors="coerce").fillna(0.0)
        ele_df["p_spread"] = (
            pd.to_numeric(ele_df["worst_cand_pressure"], errors="coerce").fillna(0.0)
            - pd.to_numeric(ele_df["best_cand_pressure"], errors="coerce").fillna(0.0)
        )
        bins_p = [("Spread ≥ 0.05", 0.05), ("Spread ≥ 0.15", 0.15), ("Spread ≥ 0.30", 0.30)]
        x_b = np.arange(len(bins_p))
        acc_fwd, acc_rev, cnt_fwd, cnt_rev = [], [], [], []
        for _, th in bins_p:
            sub_f = ele_df[(ele_df["p_spread"] >= th) & (ele_df["steer_direction"] == "forward")]
            sub_r = ele_df[(ele_df["p_spread"] >= th) & (ele_df["steer_direction"] == "reverse")]
            cnt_fwd.append(len(sub_f))
            cnt_rev.append(len(sub_r))
            acc_fwd.append(float(sub_f["picked_best"].mean() * 100.0) if len(sub_f) > 0 else 0.0)
            acc_rev.append(float(sub_r["picked_best"].mean() * 100.0) if len(sub_r) > 0 else 0.0)
        ax1.bar(x_b - 0.18, acc_fwd, width=0.35, color="#2980B9", label="Push (forward)")
        ax1.bar(x_b + 0.18, acc_rev, width=0.35, color="#16A085", label="Pull (reverse)")
        for xi, (vf, vr, cf_n, cr_n) in enumerate(zip(acc_fwd, acc_rev, cnt_fwd, cnt_rev)):
            if cf_n > 0:
                ax1.text(xi - 0.18, vf + 1.8, f"{vf:.1f}%\n(n={cf_n})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            else:
                ax1.text(xi - 0.18, 2.5, "N/A\n(n=0)", ha="center", va="bottom", fontsize=7.8, color="#7f8c8d")
            if cr_n > 0:
                ax1.text(xi + 0.18, vr + 1.8, f"{vr:.1f}%\n(n={cr_n})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            else:
                ax1.text(xi + 0.18, 2.5, "N/A\n(n=0)", ha="center", va="bottom", fontsize=7.8, color="#7f8c8d")
        ax1.set_xticks(x_b)
        ax1.set_xticklabels([b[0] for b in bins_p])
        ax1.set_ylim(0, 132)
        ax1.set_ylabel("Chọn đúng nhánh áp suất thấp nhất (%)")
        ax1.set_title("Độ chính xác Chọn nhánh (Push vs Pull)", fontsize=11, fontweight="bold")
        ax1.legend(loc="upper left", ncol=2, fontsize=8.3, frameon=True)
        ax1.grid(axis="y", ls=":", alpha=0.5)
    else:
        regimes = [
            ("Idle (<0.05)", ele_df["spread"] < 0.05),
            ("Moderate (0.05-0.20)", (ele_df["spread"] >= 0.05) & (ele_df["spread"] < 0.20)),
            ("High (≥0.20)", ele_df["spread"] >= 0.20),
        ]
        x_b = np.arange(len(regimes))
        w_fwd = [float(ele_df.loc[m & (ele_df["steer_direction"] == "forward"), "w1"].mean()) if (m & (ele_df["steer_direction"] == "forward")).any() else 0.5 for _, m in regimes]
        w_rev = [float(ele_df.loc[m & (ele_df["steer_direction"] == "reverse"), "w1"].mean()) if (m & (ele_df["steer_direction"] == "reverse")).any() else 0.5 for _, m in regimes]
        ax1.bar(x_b - 0.18, w_fwd, width=0.35, color="#2980B9", label="Push (forward)")
        ax1.bar(x_b + 0.18, w_rev, width=0.35, color="#16A085", label="Pull (reverse)")
        for xi, (vf, vr) in enumerate(zip(w_fwd, w_rev)):
            ax1.text(xi - 0.18, vf + 0.015, f"{vf:.3f}", ha="center", fontsize=8.5, fontweight="bold")
            ax1.text(xi + 0.18, vr + 0.015, f"{vr:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        ax1.set_xticks(x_b)
        ax1.set_xticklabels([r[0] for r in regimes])
        ax1.set_ylim(0.45, 1.02)
        ax1.set_ylabel("Mean Top Weight (0.5=cân bằng, 1.0=bẻ tải)")
        ax1.set_title("Phân hóa Top Weight: Push vs Pull theo Độ lệch Tải", fontsize=11, fontweight="bold")
        ax1.legend(loc="upper left", fontsize=8.5)
        ax1.grid(axis="y", ls=":", alpha=0.5)

    # Panel 2: Chosen vs Uniform Pressure ECDF (hoặc Idle vs Congested Skew ECDF cho dataset cũ)
    has_pressures = "weighted_chosen_pressure" in ele_df.columns and "uniform_pressure" in ele_df.columns
    if has_pressures:
        cp = pd.to_numeric(ele_df["weighted_chosen_pressure"], errors="coerce").dropna()
        up = pd.to_numeric(ele_df["uniform_pressure"], errors="coerce").dropna()
        wp = pd.to_numeric(ele_df.get("worst_cand_pressure", up), errors="coerce").dropna()
        for vals, col, ls, lbl in [
            (cp, "#2ECC71", "-", f"GAT+PPO Chosen (mean={cp.mean():.3f})"),
            (up, "#17A2B8", "-.", f"Uniform 50/50 (mean={up.mean():.3f})"),
            (wp, "#E74C3C", "--", f"Worst Path (mean={wp.mean():.3f})"),
        ]:
            sv = np.sort(vals)
            cdf = np.arange(1, len(sv) + 1) / float(max(len(sv), 1))
            ax2.plot(sv, cdf, color=col, ls=ls, lw=2.1, label=lbl)
        ax2.set_xlabel("Áp suất nhánh ứng viên")
        ax2.set_ylabel("ECDF F(x)")
        ax2.set_title("ECDF Giảm Áp suất Live: GAT+PPO vs Uniform 50/50", fontsize=11, fontweight="bold")
        ax2.legend(loc="lower right", fontsize=8.5)
        ax2.grid(True, ls=":", alpha=0.5)
    else:
        idle_sk = ele_df.loc[(ele_df["q_val"] < 0.05) & (ele_df["spread"] < 0.05), "skew"].dropna()
        cong_sk = ele_df.loc[(ele_df["q_val"] >= 0.20) | (ele_df["spread"] >= 0.20), "skew"].dropna()
        for vals, col, ls, lbl in [
            (idle_sk, "#3498DB", "-", f"Idle (n={len(idle_sk):,}, mean={idle_sk.mean():.3f})"),
            (cong_sk, "#E74C3C", "-", f"Congested/Skewed (n={len(cong_sk):,}, mean={cong_sk.mean():.3f})"),
        ]:
            if len(vals) > 0:
                sv = np.sort(vals)
                cdf = np.arange(1, len(sv) + 1) / float(len(sv))
                ax2.plot(sv, cdf, color=col, ls=ls, lw=2.2, label=lbl)
        ax2.set_xlabel("Độ lệch trọng số |w1 - w2|")
        ax2.set_ylabel("ECDF F(x)")
        ax2.set_title("Phân tách Hành vi Bẻ tải: Trạng thái Rỗi vs Nghẽn", fontsize=11, fontweight="bold")
        ax2.legend(loc="lower right", fontsize=8.5)
        ax2.grid(True, ls=":", alpha=0.5)

    # Panel 3: Boxplot |w1 - w2| qua 3 chế độ cand_util_spread
    m_idle = ele_df["spread"] < 0.05
    m_mid = (ele_df["spread"] >= 0.05) & (ele_df["spread"] < 0.20)
    m_high = ele_df["spread"] >= 0.20
    box_data = [
        ele_df.loc[m_idle, "skew"].values if m_idle.any() else np.array([0.0]),
        ele_df.loc[m_mid, "skew"].values if m_mid.any() else np.array([0.0]),
        ele_df.loc[m_high, "skew"].values if m_high.any() else np.array([0.0]),
    ]
    bp = ax3.boxplot(
        box_data,
        patch_artist=True,
        showfliers=False,
    )
    ax3.set_xticks([1, 2, 3])
    ax3.set_xticklabels([
        f"Idle\n(<0.05)\nn={m_idle.sum():,}",
        f"Moderate\n(0.05-0.20)\nn={m_mid.sum():,}",
        f"High Skew\n(≥0.20)\nn={m_high.sum():,}",
    ])
    for patch, color in zip(bp["boxes"], ["#85C1E9", "#F8C471", "#EC7063"]):
        patch.set_facecolor(color)
    ax3.set_ylabel("Độ lệch trọng số |w1 - w2|")
    ax3.set_title("Phân bố Bẻ tải |w1 - w2| theo Chênh lệch Tải Ứng viên", fontsize=11, fontweight="bold")
    ax3.grid(axis="y", ls=":", alpha=0.5)

    # Panel 4: Causal Audit Funnel (từ online_finetune_history.csv)
    if not onl_df.empty and "skipped_unsteered_count" in onl_df.columns:
        last_row = onl_df.iloc[-1]
        if "batch_size" in onl_df.columns:
            causal_acc = int(pd.to_numeric(onl_df["batch_size"], errors="coerce").fillna(16).sum())
        else:
            causal_acc = int(len(onl_df) * 16)
        skip_un = int(float(last_row.get("skipped_unsteered_count", 0) or 0))
        skip_sh = int(float(last_row.get("skipped_short_flow_count", 0) or 0))
        skip_id = int(float(last_row.get("skipped_idle_count", 0) or 0))
        tot_seen = causal_acc + skip_un + skip_sh + skip_id
        f_labels = [
            "Tổng Voi vào\nOnline Buffer",
            "Loại: Chưa Steer\n(Stage 2 Gate)",
            "Loại: Rỗi\n(Idle Gate)",
            "Loại: Ngắn\n(< 150 ms)",
            "Học PPO Thật\n(100% Nhân quả)",
        ]
        f_vals = [tot_seen, skip_un, skip_id, skip_sh, causal_acc]
        f_cols = ["#34495E", "#E67E22", "#95A5A6", "#E74C3C", "#2ECC71"]
        y_f = np.arange(len(f_labels))
        ax4.barh(y_f, f_vals, color=f_cols, height=0.55)
        ax4.set_yticks(y_f)
        ax4.set_yticklabels(f_labels, fontsize=9)
        for yi, fv in enumerate(f_vals):
            pct = 100.0 * fv / max(tot_seen, 1)
            ax4.text(fv + max(tot_seen * 0.015, 1), yi, f"{fv:,} ({pct:.1f}%)", va="center", fontsize=8.8, fontweight="bold")
        ax4.set_xlim(0, max(tot_seen * 1.24, 10))
        ax4.set_xlabel("Số quyết định luồng Voi")
        ax4.set_title("Phễu Lọc Nhân quả Online Fine-Tuning (WP06 v3)", fontsize=11, fontweight="bold")
        ax4.grid(axis="x", ls=":", alpha=0.5)
    else:
        dir_counts = ele_df["steer_direction"].value_counts()
        ax4.bar(dir_counts.index.astype(str), dir_counts.values, color=["#2980B9", "#16A085"], width=0.45)
        for xi, dv in enumerate(dir_counts.values):
            ax4.text(xi, dv + max(dir_counts.values) * 0.02, f"{dv:,}", ha="center", fontsize=9.5, fontweight="bold")
        ax4.set_ylabel("Số luồng Voi")
        ax4.set_title("Phân bố Chiều Điều hướng (Push vs Pull)", fontsize=11, fontweight="bold")
        ax4.grid(axis="y", ls=":", alpha=0.5)

    plt.suptitle("WP06 v3: KIỂM ĐỊNH CHẤT LƯỢNG ĐỊNH TUYẾN GAT+PPO TRÊN CONTAINERNET LIVE", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    out_file = os.path.join(TARGET_DIR, "chart_13_gat_routing_quality_audit.png")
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

7. **`07_early_8ms_classifier_dataset.png`**:
   - Phân tích đặc thù Dataset huấn luyện AI Classifier (Early 8ms Features + Ground-Truth Label).
   - Tỷ lệ mất cân bằng nhãn (Class Balance: Elephant vs Mice) phục vụ cấu hình `scale_pos_weight` cho XGBoost/LightGBM.
   - Hàm ECDF so sánh dung lượng sớm `sbytes` lúc 8ms giữa Voi và Chuột.
   - Không gian đặc trưng phân tách `smeansz` (Mean Packet Size) vs `pkt_rate` (Packet Rate).
   - Tương quan giữa tốc độ bơm sớm `Sload` (Mbps) và tổng dung lượng thực tế cả đời luồng (`final_sbytes`).

8. **`chart_facebook_workload_validation.png` & `ks_test_results.txt`**:
   - Biểu đồ đối soát chồng hình 3 thành phần (Overlay Plot) thực nghiệm vs lý thuyết Facebook (ACM SIGCOMM 2015): Flow Size, Flow Duration, và Inter-arrival Time (IAT).
   - Kết quả kiểm định thống kê 2 mẫu Kolmogorov-Smirnov (KS-Test) trên cả 3 chỉ số then chốt.

9. **`chart_10_time_to_steer_11_stage_breakdown.png` & `nfv_proxy_stats.json`**:
   - Phân rã độ trễ điều hướng 11 giai đoạn End-to-End (WP12: Packet-In -> OVS Probe -> IPC -> LightGBM 16ms 13f -> GAT+PPO -> FlowMod -> Barrier ACK).
   - Thống kê cắt/tái hợp gói Flowcell 64KB từ `nfv_proxy` (khi chạy Closed-loop).

10. **`chart_11_nfv_proxy_and_routing_summary.png` (`gat_ppo_decisions.csv` & `nfv_proxy_stats.json`)**:
   - Thống kê chi tiết số Flowcell 64KB, số gói OOO được NFV Proxy tái hợp, phân bố tỷ lệ tách tải GAT+PPO và độ nhạy nghẽn `queue_norm`/`ecn_norm` 6D.

11. **`chart_12_online_finetune_convergence.png` (`online_finetune_history.csv`)**:
   - Đường hội tụ Reward, EMA Quality Score, mốc lưu Best Checkpoint (`online_finetuned_gat_ppo.pt`), Jain's Fairness Local, áp suất 6D Queue/ECN, KL Anchor và **GAT Actor/Critic Losses (`value_loss`, `policy_loss`)** trong Pha 2a Online Fine-Tuning.

12. **`chart_13_gat_routing_quality_audit.png` (`gat_ppo_decisions.csv` & `online_finetune_history.csv`)**:
   - Kiểm định chất lượng định tuyến GAT+PPO live: Độ chính xác chọn nhánh (Push vs Pull), ECDF giảm áp suất so với `Uniform 50/50`, phân bố bẻ tải `|w1 - w2|` theo `cand_util_spread`, và Phễu lọc nhân quả Online FT.

13. **`chart_14_live_learning_health_evolution.png` *(tự động vẽ các panel tương ứng file CSV hiện có)***:
   - Diễn biến sức khỏe toàn hệ thống mạng theo cửa sổ trượt thời gian (Online R5 Reward, GAT Best-Branch Acc, Mice FCT P50/P95, Elephant Goodput, Packet Drops & ECN, Link Utilization & Queue P95, Jain's Fairness & Exploration Sigma).

14. **`chart_15_unseen_6stage_health_progression.png` & `LEARNING_HEALTH_SUMMARY.md` *(khi truyền `--progression`)***:
   - Đối chiếu 6 mốc kiểm định trên cùng Unseen Seed (`ECMP → Init → Early → Mid → Final → BC+PPO R5 v2`), lọc bỏ `30s` warm-up đầu tiên và kiểm toán độ công bằng tải đầu vào (`< 3%` sai lệch).
"""
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  [+] Đã xuất báo cáo tóm tắt: {report_file}")


def main():
    """
    Tác dụng  : Điều khiển toàn bộ quy trình trực quan hóa kết quả thực nghiệm DCN.
    Mô tả     : Tuần tự gọi các hàm vẽ biểu đồ 01-07, kích hoạt validate_workload_kstest.py,
                xuất báo cáo tóm tắt Markdown và di chuyển tệp dữ liệu vào thư mục snapshot.
    Gọi bởi   : Khối __main__ khi thực thi script trực tiếp.
    Đầu vào   : None.
    Đầu ra    : str — Đường dẫn thư mục lưu trữ kết quả TARGET_DIR.
    """
    print("=" * 80)
    print(f" KHỞI TẠO TIẾN TRÌNH TRỰC QUAN HÓA TOÀN DIỆN DỮ LIỆU SDN DCN")
    print(f" Thư mục đích: {TARGET_DIR}")
    print("=" * 80)
    os.makedirs(TARGET_DIR, exist_ok=True)

    # 0. Nếu chỉ truyền --progression (so sánh nhiều thư mục mốc Pha 2) mà không có CSV lẻ ở results/
    has_single_run_csvs = any(
        os.path.isfile(os.path.join(d, f))
        for d in (TARGET_DIR, RESULTS_DIR)
        for f in ("completed_flows_dataset.csv", "traffic_flow_dataset_with_paths.csv", "network_evaluation_kpis.csv", "time_to_steer_11_stages.csv")
    )
    if getattr(cli_args, "progression", None):
        try:
            try:
                from visualize_learning_health import parse_progression_args, plot_unseen_progression_comparison
            except ImportError:
                from controller.visualize_learning_health import parse_progression_args, plot_unseen_progression_comparison
            specs = parse_progression_args(cli_args.progression)
            plot_unseen_progression_comparison(
                specs,
                out_dir=TARGET_DIR,
                warmup_sec=float(getattr(cli_args, "warmup_sec", 30.0)),
                bin_sec=float(getattr(cli_args, "bin_sec", 15.0)),
                save_fn=safe_savefig,
            )
        except Exception as e:
            print(f"  [!] Lỗi vẽ chart_15 (--progression): {e}")
        if not has_single_run_csvs:
            print(f"\n[V] Hoàn tất biểu đồ so sánh --progression tại: {TARGET_DIR}\n")
            return TARGET_DIR

    # 0b. Cắt bỏ dữ liệu idle toàn 0 ở phần cuối các file CSV polling (nếu không truyền --no-trim)
    if not getattr(cli_args, "no_trim", False):
        trim_idle_csv_tails()

    # 1. Sinh toàn bộ hệ thống biểu đồ từ nguồn CSV hiện có (file nào có vẽ biểu đồ tương ứng, an toàn khi thiếu CSV)
    for _plot_fn in (
        plot_traffic_flows,
        plot_device_resources,
        plot_link_utilization,
        plot_network_kpis,
        plot_microbursts,
        plot_jains_fairness_analysis,
        plot_early_8ms_classifier_dataset,
        plot_time_to_steer_11_stages,
        plot_nfv_proxy_and_gat_ppo_summary,
        plot_online_finetune_convergence,
        plot_gat_routing_quality_audit,
    ):
        try:
            _plot_fn()
        except Exception as _pe:
            print(f"  [!] Bỏ qua {_plot_fn.__name__} do thiếu/lệch dữ liệu CSV: {_pe}")

    # 1b. Tự động vẽ biểu đồ Tiến hóa Sức khỏe Toàn mạng theo thời gian (chart_14) từ các CSV hiện có
    try:
        try:
            from visualize_learning_health import plot_live_learning_health_evolution
        except ImportError:
            from controller.visualize_learning_health import plot_live_learning_health_evolution
        plot_live_learning_health_evolution(
            [TARGET_DIR, RESULTS_DIR],
            out_dir=TARGET_DIR,
            window_min=float(getattr(cli_args, "window_min", 5.0)),
            gold_dir=getattr(cli_args, "gold_dir", None),
            save_fn=safe_savefig,
        )
    except Exception as _he:
        print(f"  [!] Bỏ qua chart_14_live_learning_health_evolution.png: {_he}")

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
