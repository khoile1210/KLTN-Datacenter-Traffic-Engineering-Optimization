#!/usr/bin/env python3
"""
Tên file: feature_importance.py
Mô tả   : Module Phân tích & Đánh giá Độ quan trọng Đặc trưng (Feature Importance Analysis):
          - Gọi trực tiếp module preprocess.py để nạp và chuẩn hóa dữ liệu.
          - Thực hiện khảo sát Feature Importance theo 2 kịch bản đối chứng chuẩn WP09:
            1. Kịch bản A (Full 13 Features): Đánh giá toàn bộ 13 đặc trưng tại mốc 8ms.
            2. Kịch bản B (Behavioral/Rate Features - Không có sbytes & Spkts): Đánh giá
               sức mạnh phân loại của các đặc trưng hành vi (smeansz, Ratio log10, Sload, dbytes...).
          - Tổng hợp điểm đóng góp từ 3 thuật toán độc lập: XGBoost (Gain), LightGBM (Gain),
            và Random Forest (Gini Importance).
          - Lưu bảng xếp hạng CSV, báo cáo JSON và biểu đồ trực quan hóa 300 DPI vào
            thư mục ml_engine/classifier/results/{Date-time}/.
Chạy    : python ml_engine/classifier/feature_importance.py [--dataset ...] [--output-dir ...]
"""

# ==============================================================================
# 1. Standard library
# ==============================================================================
import argparse
import json
import os
import sys
from datetime import datetime

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ==============================================================================
# 2. Third-party
# ==============================================================================
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

# ==============================================================================
# 3. Project-local
# ==============================================================================
try:
    from preprocess import (
        BEHAVIORAL_FEATURE_COLS,
        CLASSIFIER_FEATURE_COLS,
        DEFAULT_DATASET_PATH,
        extract_features_from_dataframe,
        load_and_preprocess_dataset,
    )
except ImportError:
    from ml_engine.classifier.preprocess import (
        BEHAVIORAL_FEATURE_COLS,
        CLASSIFIER_FEATURE_COLS,
        DEFAULT_DATASET_PATH,
        extract_features_from_dataframe,
        load_and_preprocess_dataset,
    )


def compute_importance_table(X_train: pd.DataFrame, y_train: pd.Series, scale_pos_weight: float) -> pd.DataFrame:
    """
    Tác dụng  : Tính toán và chuẩn hóa tỷ trọng đóng góp (%) của từng đặc trưng qua 3 mô hình:
                XGBoost (Gain), LightGBM (Gain) và Random Forest (Gini).
    Đầu vào   : X_train (pd.DataFrame), y_train (pd.Series), scale_pos_weight (float).
    Đầu ra    : pd.DataFrame sắp xếp giảm dần theo điểm trung bình (mean_importance_pct).
    """
    feature_names = list(X_train.columns)
    # Trọng số cho lớp Elephant (class 0) truyền qua sample_weight; giữ scale_pos_weight=1.0
    sw_train = np.where(np.asarray(y_train) == 0, float(scale_pos_weight), 1.0).astype(np.float32)

    # 1. XGBoost Importance (Gain)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1.0,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss",
    )
    xgb_clf.fit(X_train, y_train, sample_weight=sw_train)
    xgb_imp = xgb_clf.feature_importances_.astype(np.float64)
    xgb_pct = (xgb_imp / max(xgb_imp.sum(), 1e-12)) * 100.0

    # 2. LightGBM Importance (Gain)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=150,
        num_leaves=31,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1.0,
        importance_type="gain",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_clf.fit(X_train, y_train, sample_weight=sw_train)
    lgb_imp = lgb_clf.feature_importances_.astype(np.float64)
    lgb_pct = (lgb_imp / max(lgb_imp.sum(), 1e-12)) * 100.0

    # 3. Random Forest Importance (Gini Balanced)
    rf_clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_clf.fit(X_train, y_train)
    rf_imp = rf_clf.feature_importances_.astype(np.float64)
    rf_pct = (rf_imp / max(rf_imp.sum(), 1e-12)) * 100.0

    # Tổng hợp bảng xếp hạng
    mean_pct = (xgb_pct + lgb_pct + rf_pct) / 3.0
    df_rank = pd.DataFrame({
        "feature": feature_names,
        "xgboost_gain_pct": np.round(xgb_pct, 2),
        "lightgbm_gain_pct": np.round(lgb_pct, 2),
        "random_forest_gini_pct": np.round(rf_pct, 2),
        "mean_importance_pct": np.round(mean_pct, 2),
    })
    df_rank = df_rank.sort_values(by="mean_importance_pct", ascending=False).reset_index(drop=True)
    df_rank["rank"] = np.arange(1, len(df_rank) + 1)
    return df_rank[["rank", "feature", "xgboost_gain_pct", "lightgbm_gain_pct", "random_forest_gini_pct", "mean_importance_pct"]]


def plot_feature_importance_comparison(df_full: pd.DataFrame, df_behav: pd.DataFrame, chart_path: str):
    """
    Tác dụng  : Vẽ biểu đồ đối chiếu Feature Importance giữa Kịch bản A (13 Features)
                và Kịch bản B (11 Behavioral Features) độ phân giải 300 DPI.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # Khung 1: Kịch bản A (Full Features)
    ax1 = axes[0]
    y1 = np.arange(len(df_full))
    w = 0.26
    ax1.barh(y1 - w, df_full["xgboost_gain_pct"], height=w, label="XGBoost (Gain %)", color="#e67e22", alpha=0.9)
    ax1.barh(y1, df_full["lightgbm_gain_pct"], height=w, label="LightGBM (Gain %)", color="#2980b9", alpha=0.9)
    ax1.barh(y1 + w, df_full["random_forest_gini_pct"], height=w, label="Random Forest (Gini %)", color="#27ae60", alpha=0.9)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(df_full["feature"], fontsize=10, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Tỷ trọng đóng góp (%)", fontsize=10)
    ax1.set_title(f"Kịch bản A: Toàn bộ {len(df_full)} Đặc trưng Quan sát Sớm (8ms)", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(True, axis="x", ls=":", alpha=0.6)

    # Khung 2: Kịch bản B (Behavioral & Rate Features - Không có sbytes & Spkts)
    ax2 = axes[1]
    y2 = np.arange(len(df_behav))
    ax2.barh(y2 - w, df_behav["xgboost_gain_pct"], height=w, label="XGBoost (Gain %)", color="#e67e22", alpha=0.9)
    ax2.barh(y2, df_behav["lightgbm_gain_pct"], height=w, label="LightGBM (Gain %)", color="#2980b9", alpha=0.9)
    ax2.barh(y2 + w, df_behav["random_forest_gini_pct"], height=w, label="Random Forest (Gini %)", color="#27ae60", alpha=0.9)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(df_behav["feature"], fontsize=10, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Tỷ trọng đóng góp (%)", fontsize=10)
    ax2.set_title(f"Kịch bản B: {len(df_behav)} Đặc trưng Hành vi & Tốc độ", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(True, axis="x", ls=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()


def run_feature_importance(dataset_path: str, output_dir: str, test_size: float = 0.2, random_state: int = 42):
    """
    Hàm thực thi chính của module phân tích Feature Importance.
    Lưu toàn bộ bảng kết quả và biểu đồ vào output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 85)
    print(" BƯỚC 1: PHÂN TÍCH ĐỘ QUAN TRỌNG ĐẶC TRƯNG (FEATURE IMPORTANCE ANALYSIS)")
    print(f" - Dataset   : {dataset_path}")
    print(f" - Output Dir: {output_dir}")
    print("=" * 85)

    # 1. Gọi preprocess.py nạp dữ liệu
    prep = load_and_preprocess_dataset(
        dataset_path=dataset_path,
        test_size=test_size,
        random_state=random_state,
        balance_strategy="cost_sensitive",
    )
    X_train_full = prep["X_train"]
    y_train = prep["y_train"]
    scale_pos_weight = prep["scale_pos_weight"]

    # 2. Tính Feature Importance cho Kịch bản A (Full Features)
    print(f"[*] Đang tính toán Feature Importance cho Kịch bản A (Full {X_train_full.shape[1]} Features)...")
    df_full = compute_importance_table(X_train_full, y_train, scale_pos_weight)

    # 3. Tính Feature Importance cho Kịch bản B (Đặc trưng Hành vi - Bỏ sbytes & Spkts)
    behav_cols = [c for c in BEHAVIORAL_FEATURE_COLS if c in X_train_full.columns]
    print(f"[*] Đang tính toán Feature Importance cho Kịch bản B ({len(behav_cols)} Behavioral Features)...")
    X_train_behav = X_train_full[behav_cols].copy()
    df_behav = compute_importance_table(X_train_behav, y_train, scale_pos_weight)

    # 4. Lưu kết quả ra CSV, JSON và Biểu đồ PNG
    full_csv_path = os.path.join(output_dir, f"feature_importance_full_{len(df_full)}.csv")
    full_csv_compat = os.path.join(output_dir, "feature_importance_full_13.csv")
    behav_csv_path = os.path.join(output_dir, f"feature_importance_behavioral_{len(df_behav)}.csv")
    behav_csv_compat = os.path.join(output_dir, "feature_importance_behavioral_11.csv")
    json_path = os.path.join(output_dir, "feature_importance_summary.json")
    chart_path = os.path.join(output_dir, "feature_importance_analysis.png")

    df_full.to_csv(full_csv_path, index=False, encoding="utf-8")
    df_full.to_csv(full_csv_compat, index=False, encoding="utf-8")
    df_behav.to_csv(behav_csv_path, index=False, encoding="utf-8")
    df_behav.to_csv(behav_csv_compat, index=False, encoding="utf-8")
    plot_feature_importance_comparison(df_full, df_behav, chart_path)

    summary_payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_metadata": prep["metadata"],
        "scenario_a_full_features": df_full.to_dict(orient="records"),
        "scenario_b_behavioral_features": df_behav.to_dict(orient="records"),
        "artifacts": {
            "full_csv": full_csv_path,
            "behavioral_csv": behav_csv_path,
            "chart_png": chart_path,
        },
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    # In bảng xếp hạng ra màn hình
    print(f"\n--- BẢNG XẾP HẠNG KỊCH BẢN A (TOÀN BỘ {len(df_full)} ĐẶC TRƯNG) ---")
    print(df_full.to_string(index=False))
    print(f"\n--- BẢNG XẾP HẠNG KỊCH BẢN B ({len(df_behav)} ĐẶC TRƯNG HÀNH VI - KHÔNG CÓ SBYTES & SPKTS) ---")
    print(df_behav.to_string(index=False))
    print(f"\n[V] Đã lưu kết quả Feature Importance tại: {output_dir}\n")
    return summary_payload


def main():
    parser = argparse.ArgumentParser(description="Chạy phân tích Feature Importance cho Flow Classifier")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH, help="Đường dẫn tới file CSV")
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục lưu kết quả ml_engine/classifier/results/{Date-time}")
    parser.add_argument("--test-size", type=float, default=0.2, help="Tỷ lệ tập Test (mặc định: 0.2)")
    parser.add_argument("--random-state", type=int, default=42, help="Seed ngẫu nhiên (mặc định: 42)")
    args = parser.parse_args()

    if not args.output_dir:
        ts_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        args.output_dir = os.path.join(os.path.dirname(__file__), "results", ts_str)

    run_feature_importance(
        dataset_path=args.dataset,
        output_dir=os.path.abspath(args.output_dir),
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
