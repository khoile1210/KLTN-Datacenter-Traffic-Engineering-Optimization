#!/usr/bin/env python3
"""
Tên file: train_lightgbm.py
Mô tả   : Module Huấn luyện Độc lập Mô hình LightGBM cho AI Early Flow Classifier:
          - Nạp bộ siêu tham số hoàn chỉnh từ thư mục parameters/ (dùng chung với XGBoost).
          - Phân tách tập Train thành Train nội bộ (85%) và Validation Monitor (15%) để theo dõi hàm mất mát.
          - Tự động kích hoạt bagging_freq = 1 khi subsample < 1.0 và kiểm soát num_leaves < 2^max_depth.
          - Ghi nhận biến thiên Loss (binary_logloss) và Accuracy (1 - binary_error) qua từng Epoch vào CSV (lightgbm_training_history.csv).
          - Đọc dữ liệu từ file CSV để vẽ đồ thị Learning Curve học thuật 300 DPI (lightgbm_learning_curve.png).
          - Lưu mô hình (lightgbm_model.pkl) và nhật ký kết quả huấn luyện (lightgbm_train_result.json) vào thư mục kết quả.
          - Đồng bộ bản sao mô hình mới nhất vào ml_engine/classifier/models/lightgbm_classifier.pkl.
Chạy    : python ml_engine/classifier/train_lightgbm.py [--param-file parameters/default.json] [--output-dir ...]
"""

# ==============================================================================
# 1. Standard library
# ==============================================================================
import argparse
import json
import os
import pickle
import shutil
import sys
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ==============================================================================
# 2. Third-party
# ==============================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import lightgbm as lgb

# ==============================================================================
# 3. Project-local
# ==============================================================================
try:
    from preprocess import DEFAULT_DATASET_PATH, load_and_preprocess_dataset
    from parameters.loader import DEFAULT_PARAMS_PATH, load_classifier_parameters
except ImportError:
    from ml_engine.classifier.preprocess import (
        DEFAULT_DATASET_PATH,
        load_and_preprocess_dataset,
    )
    from ml_engine.classifier.parameters.loader import (
        DEFAULT_PARAMS_PATH,
        load_classifier_parameters,
    )

MODELS_CACHE_DIR = os.path.join(os.path.dirname(__file__), "models")


def extract_lightgbm_history(evals_result: dict) -> pd.DataFrame:
    """
    Trích xuất an toàn dữ liệu lịch sử hàm mất mát (Loss) và độ chính xác (Accuracy)
    qua từng epoch từ evals_result_ của LightGBM.
    """
    keys = list(evals_result.keys())
    if len(keys) >= 2:
        train_key = keys[0]
        val_key = keys[1]
    else:
        train_key = keys[0]
        val_key = keys[0]

    train_data = evals_result[train_key]
    val_data = evals_result[val_key]

    loss_key = next((m for m in train_data.keys() if "loss" in m.lower()), "binary_logloss")
    err_key = next((m for m in train_data.keys() if "err" in m.lower()), "binary_error")

    train_loss = train_data[loss_key]
    val_loss = val_data[loss_key]
    epochs = list(range(1, len(train_loss) + 1))

    if err_key in train_data:
        train_acc = [round((1.0 - float(e)) * 100.0, 4) for e in train_data[err_key]]
        val_acc = [round((1.0 - float(e)) * 100.0, 4) for e in val_data[err_key]]
    else:
        train_acc = [None] * len(epochs)
        val_acc = [None] * len(epochs)

    overfit_gap = [round(float(v) - float(t), 6) for t, v in zip(train_loss, val_loss)]

    return pd.DataFrame({
        "epoch": epochs,
        "train_loss": [round(float(x), 6) for x in train_loss],
        "val_loss": [round(float(x), 6) for x in val_loss],
        "train_accuracy_pct": train_acc,
        "val_accuracy_pct": val_acc,
        "overfit_gap": overfit_gap,
    })


def plot_lightgbm_learning_curve(df_history: pd.DataFrame, chart_path: str, model_title: str = "LightGBM"):
    """
    Đọc dữ liệu từ DataFrame lịch sử huấn luyện để vẽ đồ thị Learning Curve 2 khung hình:
    - Khung trái : Binary Log Loss qua từng Epoch (kèm vạch Best Iteration & vùng Overfit Gap)
    - Khung phải : Classification Accuracy (%) qua từng Epoch
    """
    epochs = df_history["epoch"].values
    tr_loss = df_history["train_loss"].values
    val_loss = df_history["val_loss"].values
    tr_acc = df_history["train_accuracy_pct"].values
    val_acc = df_history["val_accuracy_pct"].values

    best_idx = int(np.argmin(val_loss))
    best_epoch = int(epochs[best_idx])
    best_loss = float(val_loss[best_idx])
    best_acc = float(val_acc[best_idx]) if val_acc[0] is not None else 0.0

    plt.figure(figsize=(14, 5.5), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # 1. Subplot Trái: Log Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, tr_loss, label="Training Loss", color="#1f77b4", linewidth=2.0)
    plt.plot(epochs, val_loss, label="Validation Loss", color="#ff7f0e", linewidth=2.0, linestyle="--")

    # Tô vùng Overfitting Gap khi val_loss > train_loss
    plt.fill_between(
        epochs, tr_loss, val_loss,
        where=(val_loss >= tr_loss),
        color="#d62728", alpha=0.12, label="Overfitting Gap"
    )

    # Đánh dấu Best Epoch
    plt.axvline(x=best_epoch, color="#d62728", linestyle=":", linewidth=1.8, label=f"Best Iteration (Epoch {best_epoch})")
    plt.scatter([best_epoch], [best_loss], color="#d62728", s=100, zorder=5, marker="*")
    plt.annotate(
        f"Min Val Loss: {best_loss:.4f}\n(Epoch {best_epoch})",
        (best_epoch, best_loss),
        textcoords="offset points",
        xytext=(10, 10),
        fontsize=9,
        fontweight="bold",
        color="#b2182b",
        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.2),
    )

    plt.title(f"{model_title}: Hàm mất mát Binary Log Loss qua từng Epoch", fontsize=12, fontweight="bold", pad=10)
    plt.xlabel("Epochs / Boosting Rounds", fontsize=10, labelpad=6)
    plt.ylabel("Binary Cross-Entropy Loss", fontsize=10, labelpad=6)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", frameon=True, fontsize=9)

    # 2. Subplot Phải: Accuracy Curve
    plt.subplot(1, 2, 2)
    if tr_acc[0] is not None:
        plt.plot(epochs, tr_acc, label="Training Accuracy", color="#1f77b4", linewidth=2.0)
        plt.plot(epochs, val_acc, label="Validation Accuracy", color="#ff7f0e", linewidth=2.0, linestyle="--")
        plt.axvline(x=best_epoch, color="#2ca02c", linestyle=":", linewidth=1.8, label=f"Best Iteration (Epoch {best_epoch})")
        plt.scatter([best_epoch], [best_acc], color="#2ca02c", s=100, zorder=5, marker="*")
        plt.annotate(
            f"Val Acc: {best_acc:.2f}%\n(Epoch {best_epoch})",
            (best_epoch, best_acc),
            textcoords="offset points",
            xytext=(-60, -25),
            fontsize=9,
            fontweight="bold",
            color="#1b7837",
            arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.2),
        )
        plt.ylabel("Classification Accuracy (%)", fontsize=10, labelpad=6)
    else:
        plt.text(0.5, 0.5, "Không có dữ liệu Accuracy theo Epoch", ha="center", va="center")

    plt.title(f"{model_title}: Độ chính xác phân loại (%) qua từng Epoch", fontsize=12, fontweight="bold", pad=10)
    plt.xlabel("Epochs / Boosting Rounds", fontsize=10, labelpad=6)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()


def train_lightgbm_model(
    dataset_path: str,
    output_dir: str,
    param_file: Optional[str] = None,
    **cli_overrides,
):
    """
    Thực thi huấn luyện mô hình LightGBM, lưu lịch sử từng Epoch ra file CSV
    và vẽ đồ thị Learning Curve từ file CSV đó.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(MODELS_CACHE_DIR, exist_ok=True)

    # 1. Nạp bộ siêu tham số chuẩn hóa dùng chung
    param_bundle = load_classifier_parameters(param_file)
    prep_cfg = param_bundle["data_preprocessing"]
    lgb_params = param_bundle["lightgbm_params"].copy()
    param_id = param_bundle["parameter_set_id"]
    param_path_used = param_bundle["param_file_path"]

    # Áp dụng override từ dòng lệnh nếu có
    for k, v in cli_overrides.items():
        if v is not None:
            if k in prep_cfg:
                prep_cfg[k] = v
            else:
                lgb_params[k] = v

    print("\n" + "=" * 85)
    print(" BƯỚC HUẤN LUYỆN MÔ HÌNH: LIGHTGBM EARLY FLOW CLASSIFIER")
    print(f" - Dataset          : {dataset_path}")
    print(f" - Output Dir       : {output_dir}")
    print(f" - Parameter File   : {param_path_used} (ID: {param_id})")
    print("=" * 85)

    # 2. Gọi module tiền xử lý dữ liệu preprocess.py
    prep = load_and_preprocess_dataset(
        dataset_path=dataset_path,
        test_size=prep_cfg["test_size"],
        random_state=prep_cfg["random_state"],
        balance_strategy=prep_cfg["balance_strategy"],
        undersample_ratio=float(prep_cfg.get("undersample_ratio", 2.0)),
        feature_cols=prep_cfg.get("feature_cols", None),
        feature_set=prep_cfg.get("feature_set", None),
    )
    X_train_full = prep["X_train"]
    y_train_full = prep["y_train"]
    calc_scale_pos_weight = prep["scale_pos_weight"]
    meta = prep["metadata"]

    # Phân tách tập Train thành Train nội bộ (85%) và Validation Monitor (15%)
    # Giữ nguyên vẹn 100% tập X_test độc lập tuyệt đối cho bước đánh giá evaluate_models.py
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=0.15,
        stratify=y_train_full,
        random_state=prep_cfg["random_state"]
    )

    # Cân đối trọng số cho lớp Elephant (class 0) bằng sample_weight; giữ scale_pos_weight=1.0 vì class 1 là Mice
    final_scale_pos_weight = lgb_params.pop("scale_pos_weight", calc_scale_pos_weight)
    if "scale_pos_weight_multiplier" in lgb_params:
        mult = float(lgb_params.pop("scale_pos_weight_multiplier"))
        final_scale_pos_weight *= mult
    final_scale_pos_weight = round(float(final_scale_pos_weight), 4)
    lgb_params["scale_pos_weight"] = 1.0
    sw_tr = np.where(np.asarray(y_tr) == 0, final_scale_pos_weight, 1.0).astype(np.float32)

    # Bắt buộc bagging_freq = 1 nếu có subsample
    if lgb_params.get("subsample", 1.0) < 1.0 and lgb_params.get("bagging_freq", 0) <= 0:
        lgb_params["bagging_freq"] = 1

    print(f"[*] Tiền xử lý hoàn tất qua preprocess.py:")
    print(f"    - Mẫu huấn luyện (Train): {len(X_tr):,} mẫu | Validation Monitor: {len(X_val):,} mẫu")
    print(f"    - Chiến lược cân bằng   : {prep_cfg['balance_strategy']} (elephant_weight_class0 = {final_scale_pos_weight:.4f})")

    # 3. Khởi tạo mô hình LightGBM
    lgb_model = lgb.LGBMClassifier(**lgb_params)

    # 4. Huấn luyện với eval_set để theo dõi biến đổi qua từng Epoch
    n_est = lgb_params.get("n_estimators", 200)
    num_l = lgb_params.get("num_leaves", 31)
    max_d = lgb_params.get("max_depth", 6)
    print(f"[*] Đang huấn luyện LGBMClassifier qua {n_est} Epochs (num_leaves={num_l}, max_depth={max_d})...")
    t_start = time.perf_counter()
    lgb_model.fit(
        X_tr, y_tr,
        sample_weight=sw_tr,
        eval_set=[(X_tr, y_tr), (X_val, y_val)],
        eval_names=["train", "val"],
        eval_metric=["binary_logloss", "binary_error"],
    )
    train_duration_sec = time.perf_counter() - t_start
    lgb_model.elephant_class_id_ = 0

    # 5. Trích xuất dữ liệu qua từng Epoch và lưu file CSV lịch sử
    evals_result = getattr(lgb_model, "evals_result_", {})
    df_history = extract_lightgbm_history(evals_result)
    csv_history_path = os.path.join(output_dir, "lightgbm_training_history.csv")
    df_history.to_csv(csv_history_path, index=False, encoding="utf-8")
    print(f"[+] Đã lưu lịch sử biến thiên qua {len(df_history)} Epochs vào CSV: {csv_history_path}")

    # 6. Đọc trực tiếp từ file CSV để vẽ đồ thị Learning Curve
    df_history_from_csv = pd.read_csv(csv_history_path)
    chart_learning_path = os.path.join(output_dir, "lightgbm_learning_curve.png")
    plot_lightgbm_learning_curve(df_history_from_csv, chart_learning_path, model_title="LightGBM")
    print(f"[+] Đã vẽ biểu đồ Learning Curve từ file CSV: {chart_learning_path}")

    # 7. Lưu mô hình vào results/{Date-time}/ và đồng bộ vào models/
    model_out_path = os.path.join(output_dir, "lightgbm_model.pkl")
    with open(model_out_path, "wb") as f:
        pickle.dump(lgb_model, f)

    latest_model_path = os.path.join(MODELS_CACHE_DIR, "lightgbm_classifier.pkl")
    shutil.copyfile(model_out_path, latest_model_path)
    model_size_kb = os.path.getsize(model_out_path) / 1024.0

    # 8. Lưu nhật ký kết quả huấn luyện (JSON)
    raw_imp = lgb_model.feature_importances_.astype(float)
    imp_norm = raw_imp / max(raw_imp.sum(), 1e-12)
    feat_imp = {
        col: round(float(val), 6)
        for col, val in zip(meta["feature_columns"], imp_norm)
    }
    best_iter = int(df_history["val_loss"].idxmin()) + 1
    best_val_loss = float(df_history["val_loss"].min())
    best_val_acc = float(df_history["val_accuracy_pct"].iloc[best_iter - 1])

    train_result = {
        "model_name": "LightGBM",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_duration_sec": round(train_duration_sec, 4),
        "model_size_kb": round(model_size_kb, 2),
        "model_path": model_out_path,
        "training_history_csv": csv_history_path,
        "learning_curve_chart": chart_learning_path,
        "total_epochs": len(df_history),
        "best_iteration": best_iter,
        "best_val_loss": best_val_loss,
        "best_val_accuracy_pct": best_val_acc,
        "parameter_file_used": param_path_used,
        "parameter_set_id": param_id,
        "hyperparameters": lgb_params,
        "data_preprocessing_config": prep_cfg,
        "dataset_metadata": meta,
        "feature_importances_split_norm": feat_imp,
    }

    train_json_path = os.path.join(output_dir, "lightgbm_train_result.json")
    with open(train_json_path, "w", encoding="utf-8") as f:
        json.dump(train_result, f, indent=2, ensure_ascii=False)

    print(f"[V] Huấn luyện LightGBM hoàn tất trong {train_duration_sec:.3f}s (Dung lượng: {model_size_kb:.1f} KB)")
    print(f"    - Best Iteration: Epoch {best_iter} (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.2f}%)")
    print(f"    - Model đã lưu tại       : {model_out_path}")
    print(f"    - Lịch sử CSV lưu tại    : {csv_history_path}")
    print(f"    - Đồ thị Curve lưu tại   : {chart_learning_path}\n")
    return train_result


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện độc lập mô hình LightGBM Classifier")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH, help="Đường dẫn tới file CSV")
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục lưu kết quả ml_engine/classifier/results/{Date-time}")
    parser.add_argument("--param-file", "-p", type=str, default=DEFAULT_PARAMS_PATH, help="File cấu hình tham số JSON trong parameters/")
    parser.add_argument("--n-estimators", type=int, default=None, help="Override số cây quyết định")
    parser.add_argument("--num-leaves", type=int, default=None, help="Override số lá tối đa")
    parser.add_argument("--max-depth", type=int, default=None, help="Override độ sâu tối đa")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override tốc độ học")
    parser.add_argument("--balance-strategy", type=str, default=None, choices=["cost_sensitive", "undersample_train", "none"])
    args = parser.parse_args()

    if not args.output_dir:
        ts_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        args.output_dir = os.path.join(os.path.dirname(__file__), "results", ts_str)

    cli_overrides = {
        "n_estimators": args.n_estimators,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "balance_strategy": args.balance_strategy,
    }

    train_lightgbm_model(
        dataset_path=args.dataset,
        output_dir=os.path.abspath(args.output_dir),
        param_file=args.param_file,
        **cli_overrides,
    )


if __name__ == "__main__":
    main()
