#!/usr/bin/env python3
"""
Tên file: preprocess.py
Mô tả   : Module Tiền xử lý Dữ liệu & Trích xuất Đặc trưng cho AI Early Flow Classifier:
          - Nạp dữ liệu từ tệp early_8ms_labeled_dataset.csv.
          - Trích xuất 13 đặc trưng quan sát sớm tại mốc 8ms (dur, sbytes, dbytes, Spkts,
            Dpkts, Sload, Dload, smeansz, dmeansz, Ratio, pkt_rate, byte_rate, protocol).
          - Chuẩn hóa đặc trưng tỷ số bất đối xứng Ratio theo hàm log10:
            Ratio = log10((sbytes + 1.0) / (dbytes + 1.0)) = log10(sbytes + 1.0) - log10(dbytes + 1.0)
            giúp khử hoàn toàn lỗi chia cho 0 ở luồng UDP đơn chiều và hội tụ đối xứng [-6, +6].
          - Phân chia Stratified Train/Test (80/20) giữ nguyên phân phối tự nhiên trên tập Test.
          - Hỗ trợ tính trọng số Cost-Sensitive (scale_pos_weight) xử lý mất cân bằng Mice/Elephant.
          - Cung cấp hàm extract_features_from_dict() phục vụ suy luận thời gian thực (Online Inference).
"""

# ==============================================================================
# 1. Standard library
# ==============================================================================
import json
import os
import sys

# Đảm bảo UTF-8 trên Windows / Linux console
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ==============================================================================
# 2. Third-party
# ==============================================================================
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ==============================================================================
# 3. Hằng số Đặc trưng & Cấu hình Mặc định
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DATASET_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "results",
        "2026-11-06_12-34",
        "early_8ms_labeled_dataset.csv",
    )
)

# Danh sách 12 đặc trưng đầu vào tinh gọn cho mô hình phân loại luồng sớm (8ms)
# Loại bỏ các cột dư/trùng cộng tuyến tuyệt đối (protocol, log_sbytes, log_Sload, full_pkt_ratio, ack_efficiency, Dload)
CLASSIFIER_FEATURE_COLS = [
    "byte_rate",   # Tốc độ dữ liệu tổng thể (Bytes/s)
    "Spkts",       # Số gói tin chiều đi
    "smeansz",     # Kích thước gói tin trung bình chiều đi (Bytes/pkt)
    "dmeansz",     # Kích thước gói tin trung bình chiều về (Bytes/pkt)
    "Ratio",       # Tỷ số bất đối xứng dung lượng 2 chiều theo thang log10
    "sbytes",      # Dung lượng byte chiều đi (Forward)
    "pkt_rate",    # Tốc độ gói tin tổng thể (Packets/s)
    "dur",         # Thời lượng quan sát sớm (~0.008s - 0.030s)
    "pkt_ratio",   # Tỷ số số lượng gói tin 2 chiều (Spkts / max(Dpkts, 1))
    "Sload",       # Tốc độ bơm dữ liệu chiều đi (Bytes/s)
    "dbytes",      # Dung lượng byte chiều về (Backward ACK)
    "Dpkts",       # Số gói tin chiều về
]

# Danh sách 10 đặc trưng hành vi & tốc độ (Kịch bản B trong WP09: Loại bỏ sbytes, Spkts để đối chứng thuần hành vi)
BEHAVIORAL_FEATURE_COLS = [
    "dur",
    "dbytes",
    "Dpkts",
    "Sload",
    "smeansz",
    "dmeansz",
    "Ratio",
    "pkt_rate",
    "byte_rate",
    "pkt_ratio",
]

# Danh sách Top 8 đặc trưng cốt lõi ("Golden 8 Features") được tinh lọc sau Feature Importance:
# Chiếm > 82.6% tổng trọng số quyết định, triệt tiêu nhiễu ảo hóa/chiều về, vừa vặn 64B L1 Cache Line.
GOLDEN_8_FEATURE_COLS = [
    "byte_rate",
    "pkt_rate",
    "sbytes",
    "dmeansz",
    "smeansz",
    "log_Sload",
    "ack_efficiency",
    "full_pkt_ratio",
]

# Danh sách đặc trưng thô thu nhận trực tiếp từ Viễn trắc Dual-Scale (0-8ms Tap + ~23ms OVS Counter)
DUAL_SCALE_TELEMETRY_NUMERIC_COLS = [
    "iat_mean_us", "iat_std_us", "iat_max_us", "syn_ack_rtt_ms",
    "bytes_w1_4ms", "bytes_w2_4ms", "pkts_w1_4ms", "pkts_w2_4ms",
    "psh_count", "fin_rst_seen", "tcp_rwnd_init", "pkt_size_std", "non_mss_data_pkts",
    "delta_bytes_tail", "delta_pkts_tail", "tail_dur",
    "tail_byte_rate", "tail_pkt_rate", "acc_beat2_vs_beat1",
    "is_stalled_tail", "tail_finished_early",
]

# Bộ 25 đặc trưng Dual-Scale tinh gọn cho Model 3-Class (8 cột 0-8ms + 8 vi mô 0-8ms + 9 đuôi/tích lũy; loại bỏ tcp_rwnd_init, tail_dur, is_stalled_tail)
DUAL_SCALE_FEATURE_COLS = [
    # 1. Đặc trưng 0-8ms cốt lõi (8 cột)
    "byte_rate", "Spkts", "dur", "sbytes",
    "smeansz", "dmeansz", "Ratio", "pkt_rate",
    # 2. Đặc trưng vi mô hành vi gói tin trong 0-8ms (8 cột)
    "fin_rst_seen", "bytes_w2_4ms", "non_mss_data_pkts",
    "pkt_size_std", "iat_mean_us", "iat_max_us", "syn_ack_rtt_ms",
    "psh_ratio",
    # 3. Đặc trưng tăng trưởng đuôi & tích lũy phần cứng (9 cột)
    "delta_bytes_tail", "delta_pkts_tail", "tail_pkt_rate",
    "tail_byte_rate", "acc_beat2_vs_beat1",
    "tail_finished_early",
    "tot_obs_bytes", "tot_obs_pkts", "tail_vs_early_ratio",
]

DUAL_SCALE_15_FEATURE_COLS = [
    "tot_obs_bytes", "fin_rst_seen", "tail_byte_rate", "delta_bytes_tail",
    "tot_obs_pkts", "non_mss_data_pkts", "smeansz", "tail_vs_early_ratio",
    "tail_finished_early", "delta_pkts_tail", "Spkts", "tail_pkt_rate",
    "dur", "pkt_rate", "psh_ratio",
]

DUAL_SCALE_13_FEATURE_COLS = DUAL_SCALE_15_FEATURE_COLS[:13]

DUAL_SCALE_22_NO_TOT_FEATURE_COLS = [
    c for c in DUAL_SCALE_FEATURE_COLS
    if c not in ("tot_obs_bytes", "tot_obs_pkts", "tail_finished_early")
]

# Dự phòng an toàn cho các tập XAI nếu chưa có xai_selected_profiles.json (đã loại tail_finished_early trùng 100% với fin_rst_seen)
XAI_FALLBACK_PROFILES = {
    "xai_minimal_1se": [
        "fin_rst_seen", "tot_obs_bytes", "delta_bytes_tail", "tot_obs_pkts",
        "syn_ack_rtt_ms", "tail_byte_rate", "non_mss_data_pkts",
        "tail_vs_early_ratio", "smeansz", "dur", "pkt_rate", "Dload",
    ],
    "xai_ratio_guarded": [
        "fin_rst_seen", "tot_obs_bytes", "delta_bytes_tail", "tot_obs_pkts",
        "syn_ack_rtt_ms", "tail_byte_rate", "non_mss_data_pkts",
        "tail_vs_early_ratio", "smeansz", "dur", "pkt_rate", "Dload", "Ratio",
    ],
    "xai_directional_guarded": [
        "fin_rst_seen", "tot_obs_bytes", "delta_bytes_tail", "tot_obs_pkts",
        "syn_ack_rtt_ms", "tail_byte_rate", "non_mss_data_pkts",
        "tail_vs_early_ratio", "smeansz", "dur", "pkt_rate", "Dload", "Ratio", "dmeansz",
    ],
    "xai_clean_full": [
        "fin_rst_seen", "tot_obs_bytes", "delta_bytes_tail", "tot_obs_pkts",
        "syn_ack_rtt_ms", "tail_byte_rate", "non_mss_data_pkts",
        "tail_vs_early_ratio", "smeansz", "Ratio", "dmeansz",
    ],
}


def _load_xai_selected_profiles() -> dict:
    """Đọc động danh sách đặc trưng từ parameters/xai_selected_profiles.json (P0.4)."""
    profiles = {k: list(v) for k, v in XAI_FALLBACK_PROFILES.items()}
    reg_path = os.path.join(BASE_DIR, "parameters", "xai_selected_profiles.json")
    if os.path.exists(reg_path):
        try:
            with open(reg_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            for k, cols in (raw.get("profiles") or {}).items():
                if isinstance(cols, list) and cols:
                    profiles[str(k)] = [str(c) for c in cols]
        except Exception:
            pass
    return profiles


def _populate_derived_feature_columns(X: pd.DataFrame) -> pd.DataFrame:
    """Tính đồng nhất các đặc trưng dẫn xuất (Ratio, framing, gia tốc 4ms, PSH ratio, tích lũy tail) cho cả Offline và Online."""
    X["Ratio"] = compute_log10_ratio(X["sbytes"].values, X["dbytes"].values)

    spkts_safe = np.maximum(X["Spkts"].values, 1.0)
    dpkts_safe = np.maximum(X["Dpkts"].values, 1.0)
    tot_pkts_safe = np.maximum(X["Spkts"].values + X["Dpkts"].values, 1.0)

    X["full_pkt_ratio"] = np.clip(X["sbytes"].values / (spkts_safe * 1460.0 + 1e-5), 0.0, 1.0).astype(np.float32)
    X["ack_efficiency"] = np.clip(X["dbytes"].values / dpkts_safe, 0.0, 1500.0).astype(np.float32)
    X["pkt_ratio"] = np.clip(X["Spkts"].values / dpkts_safe, 0.0, 50.0).astype(np.float32)
    X["log_sbytes"] = np.log10(X["sbytes"].values + 1.0).astype(np.float32)
    X["log_Sload"] = np.log10(X["Sload"].values + 1.0).astype(np.float32)

    w1_b = np.maximum(X["bytes_w1_4ms"].values, 0.0)
    w2_b = np.maximum(X["bytes_w2_4ms"].values, 0.0)
    w1_p = np.maximum(X["pkts_w1_4ms"].values, 0.0)
    w2_p = np.maximum(X["pkts_w2_4ms"].values, 0.0)
    X["accel_byte_ratio"] = np.clip((w2_b + 1.0) / (w1_b + 1.0), 0.0, 100.0).astype(np.float32)
    X["accel_pkt_ratio"] = np.clip((w2_p + 1.0) / (w1_p + 1.0), 0.0, 100.0).astype(np.float32)
    X["psh_ratio"] = np.clip(X["psh_count"].values / tot_pkts_safe, 0.0, 1.0).astype(np.float32)

    tot_early_bytes = np.maximum(X["sbytes"].values + X["dbytes"].values, 0.0)
    tot_early_pkts = np.maximum(X["Spkts"].values + X["Dpkts"].values, 0.0)
    tail_bytes = np.maximum(X["delta_bytes_tail"].values, 0.0)
    tail_pkts = np.maximum(X["delta_pkts_tail"].values, 0.0)
    X["tot_obs_bytes"] = (tot_early_bytes + tail_bytes).astype(np.float32)
    X["tot_obs_pkts"] = (tot_early_pkts + tail_pkts).astype(np.float32)
    X["tail_vs_early_ratio"] = np.clip((tail_bytes + 1.0) / (tot_early_bytes + 1.0), 0.0, 100.0).astype(np.float32)
    return X


def compute_log10_ratio(sbytes_arr, dbytes_arr):
    """
    Tác dụng  : Tính tỷ số bất đối xứng dung lượng 2 chiều theo hàm log10.
    Công thức : Ratio = log10((sbytes + 1.0) / (dbytes + 1.0))
                      = log10(sbytes + 1.0) - log10(dbytes + 1.0)
    Ưu điểm   : - Không bao giờ chia cho 0 khi dbytes = 0 (luồng UDP đơn chiều).
                - Luồng đối xứng (sbytes == dbytes) có Ratio = 0.0.
                - Luồng chiều đi lớn hơn chiều về có Ratio > 0; ngược lại Ratio < 0.
    """
    sb = np.maximum(np.asarray(sbytes_arr, dtype=np.float64), 0.0)
    db = np.maximum(np.asarray(dbytes_arr, dtype=np.float64), 0.0)
    return (np.log10(sb + 1.0) - np.log10(db + 1.0)).astype(np.float32)


def extract_features_from_dataframe(df: pd.DataFrame, feature_cols=None) -> pd.DataFrame:
    """
    Tác dụng  : Trích xuất và tiền xử lý ma trận đặc trưng X từ DataFrame thô.
    Đầu vào   : df (pd.DataFrame) — Bảng dữ liệu đọc từ early_8ms_labeled_dataset.csv.
                feature_cols (list[str] | None) — Danh sách cột đặc trưng cần lấy.
    Đầu ra    : pd.DataFrame — Ma trận đặc trưng X kiểu float32 sạch, không chứa NaN/Inf.
    """
    if feature_cols is None:
        feature_cols = CLASSIFIER_FEATURE_COLS

    X = pd.DataFrame(index=df.index)

    # 1. Các đặc trưng số học trực tiếp và tốc độ (bao gồm cả Dual-Scale 0-8ms + ~23ms)
    numeric_cols = [
        "dur", "sbytes", "dbytes", "Spkts", "Dpkts",
        "Sload", "Dload", "smeansz", "dmeansz", "pkt_rate", "byte_rate"
    ] + DUAL_SCALE_TELEMETRY_NUMERIC_COLS
    for col in numeric_cols:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).values
            X[col] = np.maximum(vals, 0.0).astype(np.float32)
        else:
            X[col] = np.float32(0.0)

    # 2. Mã giao thức tầng 4 (protocol: 6=TCP, 17=UDP)
    if "protocol" in df.columns:
        X["protocol"] = pd.to_numeric(df["protocol"], errors="coerce").fillna(6.0).astype(np.float32)
    elif "proto" in df.columns:
        X["protocol"] = pd.to_numeric(df["proto"], errors="coerce").fillna(6.0).astype(np.float32)
    else:
        X["protocol"] = np.float32(6.0)

    # 3. Tính toán đồng nhất toàn bộ đặc trưng dẫn xuất
    X = _populate_derived_feature_columns(X)

    # Khử triệt để mọi giá trị NaN hoặc Inf tiềm ẩn
    X = X.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return X[feature_cols]


def extract_features_from_dict(flow_dict: dict, feature_cols=None) -> pd.DataFrame:
    """
    Tác dụng  : Trích xuất DataFrame đặc trưng từ gói tin JSON thời gian thực.
    Gọi bởi   : ml_engine/ai_inference_server.py khi nhận yêu cầu EARLY_FLOW_INFER_REQ.
    Đầu vào   : flow_dict (dict) — Từ điển chứa các trường viễn trắc của luồng.
                feature_cols (list[str] | None) — Danh sách cột đặc trưng cần lấy.
    Đầu ra    : pd.DataFrame kiểu float32 đúng thứ tự cột yêu cầu.
    """
    sbytes = max(float(flow_dict.get("sbytes", 0.0)), 0.0)
    dbytes = max(float(flow_dict.get("dbytes", 0.0)), 0.0)
    spkts = max(float(flow_dict.get("Spkts", 1.0)), 1.0 if sbytes > 0 else 0.0)
    dpkts = max(float(flow_dict.get("Dpkts", 0.0)), 0.0)
    dur = max(float(flow_dict.get("dur", 0.008)), 1e-5)

    row_dict = {
        "dur": dur,
        "sbytes": sbytes,
        "dbytes": dbytes,
        "Spkts": spkts,
        "Dpkts": dpkts,
        "Sload": float(flow_dict.get("Sload", sbytes / dur)),
        "Dload": float(flow_dict.get("Dload", dbytes / dur)),
        "smeansz": float(flow_dict.get("smeansz", sbytes / max(spkts, 1.0))),
        "dmeansz": float(flow_dict.get("dmeansz", dbytes / max(dpkts, 1.0))),
        "pkt_rate": float(flow_dict.get("pkt_rate", (spkts + dpkts) / dur)),
        "byte_rate": float(flow_dict.get("byte_rate", (sbytes + dbytes) / dur)),
        "protocol": float(flow_dict.get("protocol", flow_dict.get("proto", 6.0))),
    }
    for col in DUAL_SCALE_TELEMETRY_NUMERIC_COLS:
        row_dict[col] = max(float(flow_dict.get(col, 0.0) or 0.0), 0.0)

    df_single = pd.DataFrame([row_dict])
    target_cols = list(feature_cols) if feature_cols is not None else CLASSIFIER_FEATURE_COLS
    return extract_features_from_dataframe(df_single, feature_cols=target_cols)


def extract_features_array_from_dict(flow_dict: dict, feature_cols=None) -> np.ndarray:
    """
    Phiên bản trích xuất trực tiếp NumPy float32 shape (1, F) không qua pandas DataFrame
    giúp giảm độ trễ suy luận LightGBM/XGBoost từ ~50ms xuống < 0.3ms trên mỗi luồng.
    """
    import math

    sbytes = max(float(flow_dict.get("sbytes", 0.0) or 0.0), 0.0)
    dbytes = max(float(flow_dict.get("dbytes", 0.0) or 0.0), 0.0)
    spkts = max(float(flow_dict.get("Spkts", 1.0) or 0.0), 1.0 if sbytes > 0 else 0.0)
    dpkts = max(float(flow_dict.get("Dpkts", 0.0) or 0.0), 0.0)
    dur = max(float(flow_dict.get("dur", 0.008) or 0.008), 1e-5)

    vals = {
        "dur": dur,
        "sbytes": sbytes,
        "dbytes": dbytes,
        "Spkts": spkts,
        "Dpkts": dpkts,
        "Sload": max(float(flow_dict.get("Sload", sbytes / dur) or 0.0), 0.0),
        "Dload": max(float(flow_dict.get("Dload", dbytes / dur) or 0.0), 0.0),
        "smeansz": max(float(flow_dict.get("smeansz", sbytes / max(spkts, 1.0)) or 0.0), 0.0),
        "dmeansz": max(float(flow_dict.get("dmeansz", dbytes / max(dpkts, 1.0)) or 0.0), 0.0),
        "pkt_rate": max(float(flow_dict.get("pkt_rate", (spkts + dpkts) / dur) or 0.0), 0.0),
        "byte_rate": max(float(flow_dict.get("byte_rate", (sbytes + dbytes) / dur) or 0.0), 0.0),
        "protocol": float(flow_dict.get("protocol", flow_dict.get("proto", 6.0)) or 6.0),
    }
    for col in DUAL_SCALE_TELEMETRY_NUMERIC_COLS:
        vals[col] = max(float(flow_dict.get(col, 0.0) or 0.0), 0.0)

    spkts_safe = max(spkts, 1.0)
    dpkts_safe = max(dpkts, 1.0)
    tot_pkts_safe = max(spkts + dpkts, 1.0)
    w1_b, w2_b = vals["bytes_w1_4ms"], vals["bytes_w2_4ms"]
    w1_p, w2_p = vals["pkts_w1_4ms"], vals["pkts_w2_4ms"]
    tot_early_b = sbytes + dbytes
    tot_early_p = spkts + dpkts
    tail_b = vals["delta_bytes_tail"]
    tail_p = vals["delta_pkts_tail"]

    vals["Ratio"] = math.log10(sbytes + 1.0) - math.log10(dbytes + 1.0)
    vals["full_pkt_ratio"] = min(max(sbytes / (spkts_safe * 1460.0 + 1e-5), 0.0), 1.0)
    vals["ack_efficiency"] = min(max(dbytes / dpkts_safe, 0.0), 1500.0)
    vals["pkt_ratio"] = min(max(spkts / dpkts_safe, 0.0), 50.0)
    vals["log_sbytes"] = math.log10(sbytes + 1.0)
    vals["log_Sload"] = math.log10(vals["Sload"] + 1.0)
    vals["accel_byte_ratio"] = min(max((w2_b + 1.0) / (w1_b + 1.0), 0.0), 100.0)
    vals["accel_pkt_ratio"] = min(max((w2_p + 1.0) / (w1_p + 1.0), 0.0), 100.0)
    vals["psh_ratio"] = min(max(vals["psh_count"] / tot_pkts_safe, 0.0), 1.0)
    vals["tot_obs_bytes"] = tot_early_b + tail_b
    vals["tot_obs_pkts"] = tot_early_p + tail_p
    vals["tail_vs_early_ratio"] = min(max((tail_b + 1.0) / (tot_early_b + 1.0), 0.0), 100.0)

    target_cols = list(feature_cols) if feature_cols is not None else CLASSIFIER_FEATURE_COLS
    out = [vals.get(c, 0.0) for c in target_cols]
    arr = np.asarray([out], dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def load_and_preprocess_dataset(
    dataset_path: str = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    balance_strategy: str = "cost_sensitive",
    undersample_ratio: float = 2.0,
    feature_cols: list = None,
    feature_set: str = None,
    classification_tier: str = "binary",
    return_subgroups: bool = False,
):
    """
    Tác dụng  : Nạp file CSV, tiền xử lý đặc trưng và chia tập Train/Test chuẩn Stratified.
    Đầu vào   : - dataset_path (str)     : Đường dẫn tới file CSV.
                - test_size (float)      : Tỷ lệ chia tập Test (mặc định 0.2 = 20%).
                - random_state (int)     : Hạt giống ngẫu nhiên cố định để so sánh công bằng.
                - balance_strategy (str) : Chiến lược xử lý mất cân bằng dữ liệu:
                    + 'cost_sensitive' (Mặc định khuyên dùng): Giữ nguyên 100% mẫu tự nhiên,
                      dùng trọng số scale_pos_weight = N_mice / N_elephant để phạt lỗi bỏ sót Voi.
                    + 'undersample_train': Giảm mẫu Mice trên tập Train theo tỷ lệ undersample_ratio:1 với Elephant,
                      nhưng giữ nguyên 100% phân phối tự nhiên thực tế trên tập Test.
                    + 'none': Không cân bằng, scale_pos_weight = 1.0.
                - undersample_ratio (float) : Tỷ lệ số mẫu Chuột trên mỗi mẫu Voi trong tập Train khi dùng undersample_train (mặc định 2.0).
                - feature_cols (list | None): Danh sách cụ thể các đặc trưng cần trích xuất.
                - feature_set (str | None)  : Bộ đặc trưng định sẵn ('golden_8', 'behavioral', 'default_12', 'dual_scale').
                - classification_tier (str) : Cơ chế phân tầng ('binary' = 2 lớp chuẩn hóa [0: Elephant, 1: Mice];
                                              '3class' = 3 lớp [0: True Elephant >=64KB >20ms, 1: Medium/Microburst 16-64KB, 2: Small Mice <16KB]).
    Đầu ra    : dict chứa X_train, X_test, y_train, y_test, scale_pos_weight, metadata.
    """
    abs_path = os.path.abspath(dataset_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu tại: {abs_path}")

    df_raw = pd.read_csv(abs_path)
    if "label" not in df_raw.columns:
        raise ValueError(f"Tệp dữ liệu {abs_path} không có cột 'label'.")

    # Xác định tập đặc trưng mục tiêu
    target_features = CLASSIFIER_FEATURE_COLS
    if feature_cols is not None and isinstance(feature_cols, (list, tuple)):
        target_features = list(feature_cols)
    elif feature_set:
        f_set_lower = str(feature_set).lower()
        if f_set_lower in ["golden_8", "golden_top8", "top8", "golden8"]:
            target_features = GOLDEN_8_FEATURE_COLS
        elif f_set_lower in ["behavioral", "rate_behavioral"]:
            target_features = BEHAVIORAL_FEATURE_COLS
        elif f_set_lower in ["dual_scale_15", "dual_scale_top15"]:
            target_features = DUAL_SCALE_15_FEATURE_COLS
        elif f_set_lower in ["dual_scale_13", "dual_scale_top13"]:
            target_features = DUAL_SCALE_13_FEATURE_COLS
        elif f_set_lower in ["dual_scale_22", "dual_scale_no_tot", "dual_scale_behavioral"]:
            target_features = DUAL_SCALE_22_NO_TOT_FEATURE_COLS
        elif f_set_lower in ["dual_scale", "dual_scale_23ms", "micro_tail"]:
            target_features = DUAL_SCALE_FEATURE_COLS
        else:
            xai_profiles = _load_xai_selected_profiles()
            if f_set_lower in xai_profiles:
                target_features = xai_profiles[f_set_lower]
            elif f_set_lower in ["dual_scale_xai_14", "xai_14", "xai_guarded"]:
                target_features = xai_profiles["xai_directional_guarded"]
            elif f_set_lower in ["xai_13", "xai_ratio"]:
                target_features = xai_profiles["xai_ratio_guarded"]
            elif f_set_lower in ["xai_12", "xai_minimal"]:
                target_features = xai_profiles["xai_minimal_1se"]
            elif f_set_lower in ["xai_clean", "xai_clean_confirmed_tentative"]:
                target_features = xai_profiles["xai_clean_full"]

    X_all = extract_features_from_dataframe(df_raw, target_features)

    # Tách metadata phân nhóm phục vụ hiệu chỉnh ngưỡng Pooled OOF & báo cáo TCP-Push/Pull/UDP (không đưa vào X)
    proto_col = df_raw["protocol"] if "protocol" in df_raw.columns else pd.Series(6, index=df_raw.index)
    proto_series = pd.to_numeric(proto_col, errors="coerce").fillna(6).astype(int)
    sb_col = df_raw["sbytes"] if "sbytes" in df_raw.columns else pd.Series(0.0, index=df_raw.index)
    sb_raw = pd.to_numeric(sb_col, errors="coerce").fillna(0.0)
    db_col = df_raw["dbytes"] if "dbytes" in df_raw.columns else pd.Series(0.0, index=df_raw.index)
    db_raw = pd.to_numeric(db_col, errors="coerce").fillna(0.0)
    ratio_log = np.log10(np.maximum(sb_raw.values, 0.0) + 1.0) - np.log10(np.maximum(db_raw.values, 0.0) + 1.0)
    ts_col = df_raw["start_time_epoch"] if "start_time_epoch" in df_raw.columns else pd.Series(0.0, index=df_raw.index)
    subgroup_all = pd.DataFrame({
        "protocol": proto_series.values,
        "is_pull": (ratio_log < 0.0),
        "locality": df_raw["locality"].astype(str).values if "locality" in df_raw.columns else np.full(len(df_raw), "unknown"),
        "start_time_epoch": pd.to_numeric(ts_col, errors="coerce").fillna(0.0).values,
    }, index=df_raw.index)

    # Xác định nhãn phân loại (2 lớp hoặc 3 phân tầng — cố định Class 0 = Elephant)
    tier_lower = str(classification_tier).lower()
    if tier_lower in ["3class", "multiclass", "three_tier"] and ("final_sbytes" in df_raw.columns and "final_dbytes" in df_raw.columns):
        # Thống nhất chuẩn Ground-Truth toàn hệ thống (P0.1.3): max(final_sbytes, final_dbytes) >= 64KB VÀ dur > 20ms
        max_dir_bytes = np.maximum(
            pd.to_numeric(df_raw["final_sbytes"], errors="coerce").fillna(0),
            pd.to_numeric(df_raw["final_dbytes"], errors="coerce").fillna(0),
        )
        dur = pd.to_numeric(
            df_raw["final_dur"] if "final_dur" in df_raw.columns else df_raw["dur"],
            errors="coerce",
        ).fillna(0.0)
        # Phân hoạch 3 lớp (cố định Class 0 = Elephant):
        # Class 0: True Elephant Flows (max(sbytes, dbytes) >= 64KB VÀ dur > 20ms)
        # Class 1: Medium Flows & Microbursts (16KB <= max_dir_bytes < 64KB HOẶC >= 64KB nhưng dur <= 20ms)
        # Class 2: Small Mice (< 16KB) — Hoàn tất trong 1 RTT (IW10)
        c0 = (max_dir_bytes >= 65536) & (dur > 0.020)
        c1 = (max_dir_bytes >= 16384) & ((max_dir_bytes < 65536) | (dur <= 0.020))
        y_all = np.full(len(df_raw), 2, dtype=int)
        y_all[c1] = 1
        y_all[c0] = 0
        y_all = pd.Series(y_all, index=df_raw.index)
    else:
        y_all = df_raw["label"].astype(int)

    total_samples = len(df_raw)
    is_3class = tier_lower in ["3class", "multiclass", "three_tier"]
    ele_total = int((y_all == 0).sum())
    mice_total = int((y_all == (2 if is_3class else 1)).sum())

    # Chia Stratified 80% Train / 20% Test bảo toàn tỷ lệ phân lớp tự nhiên
    idx_all = np.arange(len(X_all))
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=test_size, random_state=random_state, stratify=y_all
    )
    X_train = X_all.iloc[idx_tr].reset_index(drop=True)
    X_test = X_all.iloc[idx_te].reset_index(drop=True)
    y_train = y_all.iloc[idx_tr].reset_index(drop=True)
    y_test = y_all.iloc[idx_te].reset_index(drop=True)
    subgroup_train = subgroup_all.iloc[idx_tr].reset_index(drop=True)
    subgroup_test = subgroup_all.iloc[idx_te].reset_index(drop=True)

    # Xử lý chiến lược cân bằng trên tập Train (Tập Test luôn giữ nguyên 100% thực tế)
    sample_weight_train = np.ones(len(y_train), dtype=np.float32)
    if balance_strategy == "undersample_train" and not is_3class:
        train_df = X_train.copy()
        train_df["__label__"] = y_train.values
        df_ele = train_df[train_df["__label__"] == 0]
        n_mice_available = int((train_df["__label__"] == 1).sum())
        n_target_mice = int(min(len(df_ele) * max(undersample_ratio, 1.0), n_mice_available))
        df_mice = train_df[train_df["__label__"] == 1].sample(
            n=n_target_mice, random_state=random_state
        )
        df_bal = pd.concat([df_ele, df_mice]).sample(frac=1.0, random_state=random_state)
        y_train = df_bal["__label__"].astype(int)
        X_train = df_bal.drop(columns=["__label__"])
        subgroup_train = subgroup_train.loc[df_bal.index].reset_index(drop=True)
        X_train = X_train.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        scale_pos_weight = float(n_target_mice / max(len(df_ele), 1))
        sample_weight_train = np.where(y_train.to_numpy() == 0, scale_pos_weight, 1.0).astype(np.float32)
    elif balance_strategy == "none":
        scale_pos_weight = 1.0
    else:
        # Mặc định: Cost-Sensitive Learning
        if is_3class:
            # Cân bằng tần suất 3 lớp tuyến tính (w_1/w_0 = 1.44x bảo vệ Med/Burst không tràn sang Elephant)
            counts_tr = y_train.value_counts().to_dict()
            n_tr = float(len(y_train))
            num_cls = float(len(counts_tr))
            class_weights = {cls_id: float(n_tr / (num_cls * max(cnt, 1))) for cls_id, cnt in counts_tr.items()}
            sample_weight_train = y_train.map(class_weights).astype(np.float32).values
            scale_pos_weight = float(class_weights.get(0, 1.0) / max(class_weights.get(2, 1.0), 1e-6))
        else:
            n_mice_tr = int((y_train == 1).sum())
            n_ele_tr = int((y_train == 0).sum())
            scale_pos_weight = float(n_mice_tr / max(n_ele_tr, 1))
            sample_weight_train = np.where(y_train.to_numpy() == 0, scale_pos_weight, 1.0).astype(np.float32)

    metadata = {
        "dataset_path": abs_path,
        "total_samples": total_samples,
        "mice_total": mice_total,
        "elephant_total": ele_total,
        "mice_ratio_pct": round(mice_total / max(total_samples, 1) * 100.0, 2),
        "elephant_ratio_pct": round(ele_total / max(total_samples, 1) * 100.0, 2),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "train_mice": int((y_train == (2 if is_3class else 1)).sum()),
        "train_elephant": int((y_train == 0).sum()),
        "test_mice": int((y_test == (2 if is_3class else 1)).sum()),
        "test_elephant": int((y_test == 0).sum()),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "balance_strategy": balance_strategy,
        "undersample_ratio": float(undersample_ratio),
        "feature_columns": target_features,
        "num_features": len(target_features),
        "feature_set": feature_set or f"default_{len(target_features)}",
        "random_state": random_state,
        "test_size": test_size,
        "classification_tier": classification_tier,
        "class_counts_all": {int(k): int(v) for k, v in y_all.value_counts().to_dict().items()},
        "class_counts_train": {int(k): int(v) for k, v in y_train.value_counts().to_dict().items()},
        "class_counts_test": {int(k): int(v) for k, v in y_test.value_counts().to_dict().items()},
    }

    out_dict = {
        "df_raw": df_raw,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": target_features,
        "sample_weight_train": sample_weight_train,
        "scale_pos_weight": scale_pos_weight,
        "metadata": metadata,
    }
    if return_subgroups:
        out_dict["subgroup_train"] = subgroup_train
        out_dict["subgroup_test"] = subgroup_test
    return out_dict
