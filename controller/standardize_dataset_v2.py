#!/usr/bin/env python3
"""
Tên file: standardize_dataset_v2.py
Mô tả   : Chuẩn hóa toàn diện Dataset Viễn trắc SDN DCN theo 5 Giải pháp Kiến trúc chuẩn quốc tế:
          1. Khóa Cố định Chiều Khởi tạo (Client-Initiator Direction Lock).
          2. Cấp phát Định danh Phiên Duy nhất (flow_instance_id) xuyên suốt vòng đời.
          3. Kẹp Đơn điệu Bộ đếm (Monotonic Counter Clamping) - triệt tiêu sụt giảm counter.
          4. Gán nhãn Hồi cứu Chuẩn Học máy (Retrospective Ground-Truth Labeling).
          5. Minh bạch hóa Nhãn Nguồn Bắt sớm (early_probe_sub10ms vs early_probe_extended).
          6. Đồng bộ hóa Tuyệt đối Timestamp và Epoch ms, sắp xếp đơn điệu.
          7. Tự động xuất Dataset Chuyên biệt 1-1: early_flow_classification_dataset.csv.
          8. Tự động xuất Provenance & Reproducibility Manifest: run_manifest.json.
Chạy    : python controller/standardize_dataset_v2.py [target_dir]
"""

# 1. Standard library
from datetime import datetime
import json
import os
import subprocess
import sys

# 2. Third-party
import numpy as np
import pandas as pd

# Đảm bảo UTF-8
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Khai báo tập trung cấu hình đường dẫn, ngưỡng SSoT và header CSV chuẩn hóa
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")

SSOT_THRESHOLD_BYTES = 65536  # 64 KB (Presto / SIGCOMM 2015)

FLOW_CSV_HEADERS_V2 = [
    "timestamp", "flow_instance_id", "src_ip", "dst_ip", "src_port", "dst_port", "protocol",
    "dur", "sbytes", "dbytes", "Spkts", "Dpkts",
    "Sload", "Dload", "smeansz", "dmeansz", "Ratio",
    "hop_count", "path", "label",
    "src_host", "dst_host", "locality", "pkt_rate", "byte_rate",
    "timestamp_epoch_ms", "record_source", "duration_source", "is_completed"
]

EARLY_AI_CSV_HEADERS = [
    "flow_instance_id", "timestamp",
    "src_ip", "dst_ip", "src_port", "dst_port", "protocol",
    "src_host", "dst_host", "locality", "hop_count", "path",
    "early_dur", "early_sbytes", "early_dbytes", "early_Spkts", "early_Dpkts",
    "early_Sload", "early_Dload", "early_smeansz", "early_dmeansz", "early_Ratio",
    "early_pkt_rate", "early_byte_rate", "record_source",
    "final_dur_sec", "final_sbytes", "final_dbytes", "final_Spkts", "final_Dpkts",
    "final_total_bytes", "label"
]


def make_canonical_key(s_ip, s_pt, d_ip, d_pt, proto):
    """
    Tác dụng  : Tạo khóa canonical vô hướng đại diện cho phiên kết nối 2 chiều.
    Mô tả     : Sắp xếp hai đầu mút (IP, Port) theo thứ tự từ điển min-max kết hợp
                với mã giao thức L4 (protocol) để gom nhóm dữ liệu song chiều.
    Gọi bởi   : standardize_directory() khi quét gom nhóm các bản ghi thành phiên luồng.
    Đầu vào   : s_ip (str) — IP nguồn.
                s_pt (int/str) — Cổng nguồn.
                d_ip (str) — IP đích.
                d_pt (int/str) — Cổng đích.
                proto (int/str) — Mã giao thức tầng truyền vận (vd: 6 cho TCP).
    Đầu ra    : tuple — ((min_ip, min_pt), (max_ip, max_pt), proto_int).
    """
    end_a = (s_ip, int(s_pt))
    end_b = (d_ip, int(d_pt))
    return (min(end_a, end_b), max(end_a, end_b), int(proto))


def generate_provenance_manifest(target_dir, total_records, total_sessions, total_elephants, total_mice):
    """
    Tác dụng  : Sinh tệp run_manifest.json ghi nhận tham số và metadata thực nghiệm.
    Mô tả     : Ghi lại thông tin git commit, trạng thái working directory, thống kê
                tổng số bản ghi, phiên luồng, tỷ lệ Elephant/Mice và chính sách gán nhãn.
    Gọi bởi   : standardize_directory() sau khi hoàn thành chuẩn hóa dữ liệu.
    Đầu vào   : target_dir (str) — Thư mục chứa dataset cần xuất manifest.
                total_records (int) — Tổng số bản ghi viễn trắc đã chuẩn hóa.
                total_sessions (int) — Tổng số phiên luồng độc lập nhận diện được.
                total_elephants (int) — Số lượng luồng Voi (>= 64 KB).
                total_mice (int) — Số lượng luồng Chuột (< 64 KB).
    Đầu ra    : None. Tệp run_manifest.json được ghi vào target_dir.
    """
    git_commit = "unknown"
    git_dirty = False
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        dirty_out = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().strip()
        git_dirty = len(dirty_out) > 0
    except Exception:
        # [CHANGED] Giữ nguyên git_commit='unknown' nếu không chạy trong git repository
        pass

    manifest = {
        "run_id": os.path.basename(target_dir),
        "schema_version": "v2.0_retrospective_direction_locked",
        "standardized_at": datetime.now().isoformat(),
        "git": {
            "commit": git_commit,
            "dirty": git_dirty
        },
        "statistics": {
            "total_telemetry_records": total_records,
            "total_independent_sessions": total_sessions,
            "total_elephant_flows": total_elephants,
            "total_mice_flows": total_mice,
            "elephant_ratio_pct": round((total_elephants / max(total_sessions, 1)) * 100.0, 2)
        },
        "labeling_policy": {
            "raw_telemetry_label": "Strictly label = -1 (Unlabeled raw telemetry preserved; ground-truth labeling is executed during Data Normalization WP09 via prepare_dataset.py)",
            "ssot_threshold_bytes": SSOT_THRESHOLD_BYTES,
            "definition": "Elephant: final_sbytes >= 65536 bytes (64 KB); Mice: final_sbytes < 65536 bytes",
            "early_budget": "WP05: dur <= 0.010s OR (Spkts + Dpkts) <= 10 packets",
            "direction_policy": "Client-Initiator Direction Lock (src_ip = Client, dst_ip = Server invariant)"
        },
        "csv_files": {
            "traffic_flow_dataset_with_paths.csv": "Full bi-flow telemetry trace across lifecycle (Early, Polling, Removal) with flow_instance_id",
            "early_flow_classification_dataset.csv": "1-1 paired dataset for AI training: early features (t <= 10ms) mapped to ground-truth final labels",
            "completed_flows_dataset.csv": "SSoT completed flow records emitted upon rule expiry",
            "link_utilization_telemetry.csv": "Hardware link utilization and loss telemetry",
            "network_evaluation_kpis.csv": "Aggregate network KPIs, throughput, and Jain's Fairness Index",
            "queue_occupancy_ecn.csv": "OVS TC queue depth and ECN backlog telemetry"
        }
    }

    manifest_path = os.path.join(target_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"  [+] Đã xuất Run Manifest: {manifest_path}")


def standardize_directory(target_dir):
    """
    Tác dụng  : Thực hiện toàn bộ quy trình chuẩn hóa dataset viễn trắc trong thư mục.
    Mô tả     : Đọc traffic_flow_dataset_with_paths.csv, khóa chiều Client-Initiator,
                kẹp đơn điệu monotonic counters, gán nhãn retrospective, phân loại
                early probe và xuất completed_flows, early_flow_classification, manifest.
    Gọi bởi   : main() khi thực thi script từ dòng lệnh hoặc pipeline tự động.
    Đầu vào   : target_dir (str) — Đường dẫn thư mục chứa dataset viễn trắc.
    Đầu ra    : None. Ghi đè dataset chuẩn hóa và xuất các tệp phái sinh liên quan.
    """
    flow_csv = os.path.join(target_dir, "traffic_flow_dataset_with_paths.csv")
    if not os.path.exists(flow_csv):
        print(f"[!] Không tìm thấy file: {flow_csv}")
        return

    print(f"\n[*] Đang tiến hành chuẩn hóa dataset tại: {target_dir}")
    df = pd.read_csv(flow_csv)
    print(f"  - Dữ liệu thô ban đầu: {len(df):,} dòng, {len(df.columns)} cột.")

    # 1. Nhóm thành các Phiên Luồng Độc lập (Session-Aware Grouping)
    # Tự động tách biệt các phiên tái sử dụng Ephemeral Port (cách nhau > 2s hoặc có Early Probe mới)
    df_sorted = df.sort_values(by="timestamp_epoch_ms") if "timestamp_epoch_ms" in df.columns else df
    active_sessions = {}
    sessions = []

    for idx, row in df_sorted.iterrows():
        c_key = make_canonical_key(row["src_ip"], row["src_port"], row["dst_ip"], row["dst_port"], row["protocol"])
        cur_epoch = int(row.get("timestamp_epoch_ms", 0))
        is_early = "early" in str(row.get("record_source", ""))

        if c_key in active_sessions:
            prev_items = active_sessions[c_key]
            last_item = prev_items[-1][1]
            last_epoch = int(last_item.get("timestamp_epoch_ms", 0))
            last_completed = (last_item.get("is_completed", 0) == 1 or "flow_removed" in str(last_item.get("record_source", "")))

            if is_early or (last_completed and cur_epoch - last_epoch > 2000):
                sessions.append(prev_items)
                active_sessions[c_key] = [(idx, row)]
            else:
                active_sessions[c_key].append((idx, row))
        else:
            active_sessions[c_key] = [(idx, row)]

    for prev_items in active_sessions.values():
        sessions.append(prev_items)

    print(f"  - Tổng số phiên luồng độc lập (Sessions): {len(sessions):,}")

    standardized_rows = []
    paired_ai_rows = []

    total_elephants = 0
    total_mice = 0

    eps = 1e-6

    for group_items in sessions:
        # Phân tách các giai đoạn quan sát
        early_items = [item for item in group_items if "early" in str(item[1].get("record_source", ""))]
        removal_items = [item for item in group_items if item[1].get("is_completed", 0) == 1 or "flow_removed" in str(item[1].get("record_source", ""))]
        polling_items = [item for item in group_items if item not in early_items and item not in removal_items]

        # Xác định bản ghi Early và Removal đại diện
        early_row = early_items[0][1] if early_items else None
        removal_row = removal_items[0][1] if removal_items else None

        # 1. KHÓA CỐ ĐỊNH CHIỀU KHỞI TẠO (Client-Initiator Direction Lock)
        # Ưu tiên lấy theo bản ghi Early (là bản ghi tại thời điểm khởi tạo t <= 10ms)
        if early_row is not None:
            init_src_ip = early_row["src_ip"]
            init_dst_ip = early_row["dst_ip"]
            init_src_port = int(early_row["src_port"])
            init_dst_port = int(early_row["dst_port"])
            proto = int(early_row["protocol"])
            birth_epoch = int(early_row.get("timestamp_epoch_ms", 0))
            if birth_epoch <= 0:
                try:
                    birth_epoch = int(pd.to_datetime(early_row["timestamp"]).timestamp() * 1000)
                except Exception:
                    # [CHANGED] Sử dụng mốc epoch fallback cố định nếu chuỗi timestamp lỗi định dạng
                    birth_epoch = 1792470000000
        elif removal_row is not None:
            init_src_ip = removal_row["src_ip"]
            init_dst_ip = removal_row["dst_ip"]
            init_src_port = int(removal_row["src_port"])
            init_dst_port = int(removal_row["dst_port"])
            proto = int(removal_row["protocol"])
            birth_epoch = int(removal_row.get("timestamp_epoch_ms", 0))
        else:
            first_r = group_items[0][1]
            init_src_ip = first_r["src_ip"]
            init_dst_ip = first_r["dst_ip"]
            init_src_port = int(first_r["src_port"])
            init_dst_port = int(first_r["dst_port"])
            proto = int(first_r["protocol"])
            birth_epoch = int(first_r.get("timestamp_epoch_ms", 0))

        # 2. CẤP PHÁT FLOW_INSTANCE_ID DUY NHẤT
        flow_instance_id = f"flow_{init_src_ip}_{init_src_port}_{init_dst_ip}_{init_dst_port}_{proto}_{birth_epoch}"

        # 3. XÁC ĐỊNH GROUND-TRUTH FINAL LABELS (Retrospective Ground-Truth)
        if removal_row is not None:
            # Nếu removal bị lật ngược chiều so với initiator, đảo lại số byte cho đúng chiều
            if removal_row["src_ip"] == init_dst_ip and int(removal_row["src_port"]) == init_dst_port:
                final_sbytes = int(removal_row["dbytes"])
                final_dbytes = int(removal_row["sbytes"])
                final_Spkts = int(removal_row["Dpkts"])
                final_Dpkts = int(removal_row["Spkts"])
            else:
                final_sbytes = int(removal_row["sbytes"])
                final_dbytes = int(removal_row["dbytes"])
                final_Spkts = int(removal_row["Spkts"])
                final_Dpkts = int(removal_row["Dpkts"])
            final_dur = float(removal_row["dur"])
        else:
            # Fallback lấy max bytes của group nếu thiếu removal
            final_sbytes = max(int(item[1]["sbytes"]) for item in group_items)
            final_dbytes = max(int(item[1]["dbytes"]) for item in group_items)
            final_Spkts = max(int(item[1]["Spkts"]) for item in group_items)
            final_Dpkts = max(int(item[1]["Dpkts"]) for item in group_items)
            final_dur = max(float(item[1]["dur"]) for item in group_items)

        final_label = 1 if final_sbytes >= SSOT_THRESHOLD_BYTES else 0
        if final_label == 1:
            total_elephants += 1
        else:
            total_mice += 1

        # Lấy mốc counter cơ sở từ early để kẹp đơn điệu
        early_base_sbytes = int(early_row["sbytes"]) if early_row is not None else 0
        early_base_dbytes = int(early_row["dbytes"]) if early_row is not None else 0
        early_base_Spkts = int(early_row["Spkts"]) if early_row is not None else 0
        early_base_Dpkts = int(early_row["Dpkts"]) if early_row is not None else 0

        # 4. CHUẨN HÓA TỪNG BẢN GHI TRONG GROUP
        running_sbytes = early_base_sbytes
        running_dbytes = early_base_dbytes
        running_Spkts = early_base_Spkts
        running_Dpkts = early_base_Dpkts

        # Sắp xếp nội bộ group: Early trước -> Polling theo timestamp -> Removal cuối
        def _sort_group_key(item):
            """
            Tác dụng  : Khóa sắp xếp bản ghi nội bộ trong từng phiên luồng.
            Mô tả     : Ưu tiên Early probe (0) -> Polling checkpoints (1) -> Removal (2),
                        kết hợp timestamp_epoch_ms tăng dần.
            Gọi bởi   : sorted() khi sắp xếp group_items trong standardize_directory().
            Đầu vào   : item (tuple) — Tuple dạng (idx, row_series/dict).
            Đầu ra    : tuple — (stage_priority, timestamp_epoch_ms).
            """
            src = str(item[1].get("record_source", ""))
            if "early" in src:
                return (0, item[1].get("timestamp_epoch_ms", 0))
            elif item[1].get("is_completed", 0) == 1 or "removal" in src or "flow_removed" in src:
                return (2, item[1].get("timestamp_epoch_ms", 0))
            return (1, item[1].get("timestamp_epoch_ms", 0))

        sorted_group = sorted(group_items, key=_sort_group_key)

        for _, r in sorted_group:
            row_dict = dict(r)

            # Căn chỉnh cùng chiều Initiator (Client -> Server)
            is_reversed = (row_dict["src_ip"] == init_dst_ip and int(row_dict["src_port"]) == init_dst_port)
            if is_reversed:
                raw_sb = int(row_dict["dbytes"])
                raw_db = int(row_dict["sbytes"])
                raw_sp = int(row_dict["Dpkts"])
                raw_dp = int(row_dict["Spkts"])
            else:
                raw_sb = int(row_dict["sbytes"])
                raw_db = int(row_dict["dbytes"])
                raw_sp = int(row_dict["Spkts"])
                raw_dp = int(row_dict["Dpkts"])

            # 3. KẸP ĐƠN ĐIỆU BỘ ĐẾM (Monotonic Counter Clamping)
            running_sbytes = max(running_sbytes, raw_sb)
            running_dbytes = max(running_dbytes, raw_db)
            running_Spkts = max(running_Spkts, raw_sp)
            running_Dpkts = max(running_Dpkts, raw_dp)

            # Gán lại thông tin initiator cố định
            row_dict["flow_instance_id"] = flow_instance_id
            row_dict["src_ip"] = init_src_ip
            row_dict["dst_ip"] = init_dst_ip
            row_dict["src_port"] = init_src_port
            row_dict["dst_port"] = init_dst_port
            row_dict["protocol"] = proto

            row_dict["sbytes"] = running_sbytes
            row_dict["dbytes"] = running_dbytes
            row_dict["Spkts"] = running_Spkts
            row_dict["Dpkts"] = running_Dpkts

            # Bảo toàn dữ liệu viễn trắc thô nguyên bản (Raw Telemetry Immutability):
            # Tầng thu thập viễn trắc thô giữ nguyên vẹn label = -1 (Unlabeled).
            # Việc gán nhãn Ground-Truth (Elephant/Mice) được thực hiện ở Giai đoạn Chuẩn hóa Dữ liệu (WP09).
            row_dict["label"] = -1

            # 5. MINH BẠCH HÓA NHÃN NGUỒN BẮT SỚM
            rec_src = str(row_dict.get("record_source", ""))
            dur_val = float(row_dict["dur"])
            if "early" in rec_src:
                tot_pkts = running_Spkts + running_Dpkts
                if dur_val <= 0.010 or tot_pkts <= 10:
                    row_dict["record_source"] = "early_probe_sub10ms"
                else:
                    row_dict["record_source"] = "early_probe_extended"

            # 6. ĐỒNG BỘ HÓA TIMESTAMP CHUỖI VÀ EPOCH MS
            e_ms = int(row_dict.get("timestamp_epoch_ms", 0))
            if e_ms <= 0:
                e_ms = int(pd.to_datetime(row_dict["timestamp"]).timestamp() * 1000)
            row_dict["timestamp_epoch_ms"] = e_ms
            row_dict["timestamp"] = datetime.fromtimestamp(e_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S.%f")

            # Tính lại các feature phái sinh chính xác
            dur_safe = max(dur_val, eps)
            row_dict["Sload"] = round(running_sbytes / dur_safe, 2)
            row_dict["Dload"] = round(running_dbytes / dur_safe, 2)
            row_dict["smeansz"] = round(running_sbytes / max(running_Spkts, 1), 2)
            row_dict["dmeansz"] = round(running_dbytes / max(running_Dpkts, 1), 2)
            row_dict["Ratio"] = round(running_sbytes / (running_dbytes + eps), 4)
            row_dict["pkt_rate"] = round((running_Spkts + running_Dpkts) / dur_safe, 2)
            row_dict["byte_rate"] = round((running_sbytes + running_dbytes) / dur_safe, 2)

            standardized_rows.append(row_dict)

        # 7. XUẤT BẢN GHI 1-1 CHO DATASET HỌC MÁY BẮT SỚM (Zero Target Leakage)
        if early_row is not None:
            e_dur = float(early_row["dur"])
            e_sb = int(early_row["sbytes"])
            e_db = int(early_row["dbytes"])
            e_sp = int(early_row["Spkts"])
            e_dp = int(early_row["Dpkts"])
            e_tot_pkts = e_sp + e_dp
            e_rec_src = "early_probe_sub10ms" if (e_dur <= 0.010 or e_tot_pkts <= 10) else "early_probe_extended"

            e_safe_dur = max(e_dur, eps)
            paired_ai_rows.append({
                "flow_instance_id": flow_instance_id,
                "timestamp": datetime.fromtimestamp(birth_epoch / 1000.0).strftime("%Y-%m-%d %H:%M:%S.%f"),
                "src_ip": init_src_ip,
                "dst_ip": init_dst_ip,
                "src_port": init_src_port,
                "dst_port": init_dst_port,
                "protocol": proto,
                "src_host": early_row.get("src_host", ""),
                "dst_host": early_row.get("dst_host", ""),
                "locality": early_row.get("locality", ""),
                "hop_count": early_row.get("hop_count", 0),
                "path": early_row.get("path", ""),
                "early_dur": round(e_dur, 4),
                "early_sbytes": e_sb,
                "early_dbytes": e_db,
                "early_Spkts": e_sp,
                "early_Dpkts": e_dp,
                "early_Sload": round(e_sb / e_safe_dur, 2),
                "early_Dload": round(e_db / e_safe_dur, 2),
                "early_smeansz": round(e_sb / max(e_sp, 1), 2),
                "early_dmeansz": round(e_db / max(e_dp, 1), 2),
                "early_Ratio": round(e_sb / (e_db + eps), 4),
                "early_pkt_rate": round(e_tot_pkts / e_safe_dur, 2),
                "early_byte_rate": round((e_sb + e_db) / e_safe_dur, 2),
                "record_source": e_rec_src,
                "final_dur_sec": round(final_dur, 6),
                "final_sbytes": final_sbytes,
                "final_dbytes": final_dbytes,
                "final_Spkts": final_Spkts,
                "final_Dpkts": final_Dpkts,
                "final_total_bytes": final_sbytes + final_dbytes,
                "label": final_label
            })

    # Sắp xếp toàn bộ tệp theo timestamp_epoch_ms tăng dần (0 inversions!)
    standardized_rows.sort(key=lambda r: r["timestamp_epoch_ms"])
    df_std = pd.DataFrame(standardized_rows).reindex(columns=FLOW_CSV_HEADERS_V2)

    # Ghi đè file chính
    df_std.to_csv(flow_csv, index=False)
    print(f"  [+] Đã ghi đè dataset chuẩn hóa: {flow_csv} ({len(df_std):,} dòng, {len(df_std.columns)} cột)")

    # Ghi file completed_flows_dataset.csv
    completed_csv = os.path.join(target_dir, "completed_flows_dataset.csv")
    df_completed = df_std[df_std["is_completed"] == 1]
    df_completed.to_csv(completed_csv, index=False)
    print(f"  [+] Đã cập nhật SSoT completed flows: {completed_csv} ({len(df_completed):,} dòng)")

    # Ghi file early_flow_classification_dataset.csv
    ai_csv = os.path.join(target_dir, "early_flow_classification_dataset.csv")
    df_ai = pd.DataFrame(paired_ai_rows).reindex(columns=EARLY_AI_CSV_HEADERS)
    df_ai.sort_values(by="timestamp", inplace=True)
    df_ai.to_csv(ai_csv, index=False)
    print(f"  [+] Đã xuất Dataset AI Bắt sớm 1-1 (Zero Leakage): {ai_csv} ({len(df_ai):,} dòng)")

    # Ghi file run_manifest.json
    generate_provenance_manifest(target_dir, len(df_std), len(sessions), total_elephants, total_mice)


def main():
    """
    Tác dụng  : Điểm khởi nhập điều khiển thực thi script từ giao diện dòng lệnh.
    Mô tả     : Tiếp nhận tham số đường dẫn target_dir từ sys.argv hoặc tự động
                tìm thư mục kết quả thực nghiệm mới nhất trong results/ để chuẩn hóa.
    Gọi bởi   : Khối __main__ khi chạy trực tiếp file script.
    Đầu vào   : None (đọc trực tiếp sys.argv).
    Đầu ra    : None.
    """
    if len(sys.argv) > 1:
        target = sys.argv[1]
    else:
        # Tự động tìm thư mục kết quả mới nhất trong results/
        subdirs = [os.path.join(RESULTS_DIR, d) for d in os.listdir(RESULTS_DIR) if os.path.isdir(os.path.join(RESULTS_DIR, d)) and d.startswith("2026-")]
        if subdirs:
            subdirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            target = subdirs[0]
        else:
            target = RESULTS_DIR

    standardize_directory(target)


if __name__ == "__main__":
    main()
