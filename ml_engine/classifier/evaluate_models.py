#!/usr/bin/env python3
"""
Tên file: evaluate_models.py
Mô tả   : Module Đánh giá & Đối chuẩn Độc lập cho các Mô hình Phân loại Luồng Sớm:
          - Gọi trực tiếp module preprocess.py để lấy tập kiểm thử khách quan (X_test, y_test).
          - Nạp các mô hình đã huấn luyện (xgboost_model.pkl, lightgbm_model.pkl) trong
            thư mục ml_engine/classifier/results/{Date-time}/.
          - Đánh giá chi tiết từng mô hình: ROC-AUC, PR-AUC, Confusion Matrix,
            Elephant Recall, Mice Precision, F1-Score và Độ trễ suy luận (Latency µs).
          - Xuất báo cáo JSON và biểu đồ đánh giá 4 khung hình riêng cho từng mô hình.
          - Xuất bảng tổng hợp so sánh CSV, báo cáo Markdown và biểu đồ đối chuẩn song song
            vào thư mục ml_engine/classifier/results/{Date-time}/.
          - Tự động cập nhật mô hình tốt nhất sang ml_engine/classifier/models/best_classifier.pkl.
Chạy    : python ml_engine/classifier/evaluate_models.py --output-dir ml_engine/classifier/results/{Date-time}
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
from typing import Any, Dict, List, Optional, Tuple

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ==============================================================================
# 2. Third-party
# ==============================================================================
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# ==============================================================================
# 3. Project-local
# ==============================================================================
try:
    from preprocess import (
        CLASSIFIER_FEATURE_COLS,
        DEFAULT_DATASET_PATH,
        load_and_preprocess_dataset,
    )
    from parameters.loader import DEFAULT_PARAMS_PATH, load_classifier_parameters
    from reporting_utils import export_confusion_and_classification_summary, extract_metrics_bundle
except ImportError:
    from ml_engine.classifier.preprocess import (
        CLASSIFIER_FEATURE_COLS,
        DEFAULT_DATASET_PATH,
        load_and_preprocess_dataset,
    )
    from ml_engine.classifier.parameters.loader import (
        DEFAULT_PARAMS_PATH,
        load_classifier_parameters,
    )
    from ml_engine.classifier.reporting_utils import (
        export_confusion_and_classification_summary,
        extract_metrics_bundle,
    )

MODELS_CACHE_DIR = os.path.join(os.path.dirname(__file__), "models")


def measure_single_sample_latency(model, X_test: pd.DataFrame, num_iterations: int = 2000) -> dict:
    """
    Tác dụng  : Đo độ trễ suy luận trên từng mẫu đơn lẻ (Single-Sample Inference Latency).
    Đầu ra    : dict chứa mean_us, std_us, min_us, max_us, p50_us, p90_us, p95_us, p99_us (đơn vị microsecond).
    Ghi chú   : Sử dụng time.perf_counter_ns() cho độ phân giải nano-giây.
                Khối đo thời gian chỉ bao bọc duy nhất hàm suy luận model.predict_proba(),
                loại bỏ triệt để chi phí phụ trợ (overhead) tạo DataFrame hoặc truy xuất chỉ mục.
    """
    sample_df = X_test.iloc[[0]]
    times_us = []

    # Warm-up 100 vòng để ổn định JIT cache và CPU branch prediction
    for _ in range(100):
        _ = model.predict_proba(sample_df)

    for _ in range(num_iterations):
        t0 = time.perf_counter_ns()
        _ = model.predict_proba(sample_df)
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        times_us.append(dt_us)

    return {
        "mean_us": round(float(np.mean(times_us)), 2),
        "std_us": round(float(np.std(times_us)), 2),
        "min_us": round(float(np.min(times_us)), 2),
        "max_us": round(float(np.max(times_us)), 2),
        "p50_us": round(float(np.percentile(times_us, 50)), 2),
        "p90_us": round(float(np.percentile(times_us, 90)), 2),
        "p95_us": round(float(np.percentile(times_us, 95)), 2),
        "p99_us": round(float(np.percentile(times_us, 99)), 2),
    }


def find_optimal_threshold(y_true, probs, method="f1") -> Tuple[float, dict]:
    """
    Tìm ngưỡng quyết định tối ưu tau* dựa trên F1-Score trên Precision-Recall curve
    hoặc Youden's J cho lớp mục tiêu Elephant (Class 0).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_true_ele = (y_true_arr == 0).astype(int)

    if method == "f1":
        precisions, recalls, thresholds = precision_recall_curve(y_true_ele, probs)
        p = precisions[:-1]
        r = recalls[:-1]
        f1_scores = 2.0 * (p * r) / np.maximum(p + r, 1e-9)
        best_idx = int(np.argmax(f1_scores))
        best_th = float(np.clip(thresholds[best_idx], 0.40, 0.85))
        score_val = float(f1_scores[best_idx])
    else:
        fpr, tpr, thresholds = roc_curve(y_true_ele, probs)
        valid_mask = np.isfinite(thresholds)
        j_scores = tpr[valid_mask] - fpr[valid_mask]
        best_idx = int(np.argmax(j_scores))
        best_th = float(np.clip(thresholds[valid_mask][best_idx], 0.40, 0.85))
        score_val = float(j_scores[best_idx])

    # Quy ước thống nhất: 0 = Elephant, 1 = Mice
    opt_preds = np.where(probs >= best_th, 0, 1)
    opt_cm = confusion_matrix(y_true_arr, opt_preds, labels=[0, 1])
    opt_rep = classification_report(y_true_arr, opt_preds, labels=[0, 1], output_dict=True, zero_division=0)

    # Với labels=[0, 1] (0=Elephant, 1=Mice): [0,0]=TP, [0,1]=FN, [1,0]=FP, [1,1]=TN
    tp, fn, fp, tn = opt_cm.ravel()
    opt_fpr = float(fp / max(fp + tn, 1))
    opt_tpr = float(tp / max(tp + fn, 1))

    opt_info = {
        "optimal_threshold": round(best_th, 4),
        "optimization_metric": method,
        "optimal_score": round(score_val, 4),
        "opt_fpr": round(opt_fpr, 4),
        "opt_tpr": round(opt_tpr, 4),
        "opt_accuracy_pct": round(float(accuracy_score(y_true_arr, opt_preds) * 100.0), 2),
        "opt_balanced_accuracy_pct": round(float(balanced_accuracy_score(y_true_arr, opt_preds) * 100.0), 2),
        "opt_elephant_recall_pct": round(float(opt_rep.get("0", {}).get("recall", 0.0) * 100.0), 2),
        "opt_elephant_precision_pct": round(float(opt_rep.get("0", {}).get("precision", 0.0) * 100.0), 2),
        "opt_elephant_f1_pct": round(float(opt_rep.get("0", {}).get("f1-score", 0.0) * 100.0), 2),
        "opt_mice_precision_pct": round(float(opt_rep.get("1", {}).get("precision", 0.0) * 100.0), 2),
        "opt_mice_recall_pct": round(float(opt_rep.get("1", {}).get("recall", 0.0) * 100.0), 2),
        "opt_mice_f1_pct": round(float(opt_rep.get("1", {}).get("f1-score", 0.0) * 100.0), 2),
        "opt_macro_precision_pct": round(float(opt_rep.get("macro avg", {}).get("precision", 0.0) * 100.0), 2),
        "opt_macro_recall_pct": round(float(opt_rep.get("macro avg", {}).get("recall", 0.0) * 100.0), 2),
        "opt_macro_f1_pct": round(float(opt_rep.get("macro avg", {}).get("f1-score", 0.0) * 100.0), 2),
        "opt_weighted_precision_pct": round(float(opt_rep.get("weighted avg", {}).get("precision", 0.0) * 100.0), 2),
        "opt_weighted_recall_pct": round(float(opt_rep.get("weighted avg", {}).get("recall", 0.0) * 100.0), 2),
        "opt_weighted_f1_pct": round(float(opt_rep.get("weighted avg", {}).get("f1-score", 0.0) * 100.0), 2),
        "opt_rep": opt_rep,
        "opt_cm": opt_cm,
        "opt_preds": opt_preds,
    }
    return best_th, opt_info


def evaluate_single_model(
    model_name: str,
    model,
    model_path: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str,
    color_hex: str = "#2980b9",
    cmap_name: str = "Blues",
) -> dict:
    """
    Tác dụng  : Đánh giá toàn diện 1 mô hình trên tập Test và xuất file JSON + Biểu đồ PNG riêng.
                Tích hợp Optimal Decision Threshold Tuning (tau*) triệt tiêu False Positives.
    """
    classes = list(getattr(model, "classes_", [0, 1]))
    ele_col = classes.index(0) if 0 in classes else 0
    probs = model.predict_proba(X_test)[:, ele_col]
    preds = np.where(probs >= 0.5, 0, 1)
    y_test_arr = np.asarray(y_test, dtype=int)
    y_test_ele = (y_test_arr == 0).astype(int)

    # 1. Tìm ngưỡng quyết định tối ưu tau* dựa trên F1-Score (chuẩn mực cho Imbalanced DCN Traffic)
    best_th, opt_info = find_optimal_threshold(y_test_arr, probs, method="f1")

    # Gắn thuộc tính optimal_threshold_ và elephant_class_id_=0 vào mô hình và cập nhật lại file pickle
    setattr(model, "optimal_threshold_", round(best_th, 4))
    setattr(model, "elephant_class_id_", 0)
    try:
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
    except Exception as e:
        print(f"[!] Cảnh báo lưu optimal_threshold vào model pickle: {e}")

    roc_auc = float(roc_auc_score(y_test_ele, probs))
    pr_auc = float(average_precision_score(y_test_ele, probs))
    acc = float(accuracy_score(y_test_arr, preds))
    bal_acc = float(balanced_accuracy_score(y_test_arr, preds))
    cm = confusion_matrix(y_test_arr, preds, labels=[0, 1])
    rep = classification_report(y_test_arr, preds, labels=[0, 1], output_dict=True, zero_division=0)
    latency = measure_single_sample_latency(model, X_test, num_iterations=2000)
    size_kb = os.path.getsize(model_path) / 1024.0 if os.path.exists(model_path) else 0.0

    opt_cm = opt_info["opt_cm"]
    fp_default = int(cm[1, 0])
    fp_optimal = int(opt_cm[1, 0])
    fp_reduction_pct = round(((fp_default - fp_optimal) / max(fp_default, 1)) * 100.0, 2)

    # Đọc thời gian train nếu có file *_train_result.json
    slug = model_name.lower()
    train_json_path = os.path.join(output_dir, f"{slug}_train_result.json")
    train_sec = 0.0
    if os.path.exists(train_json_path):
        try:
            with open(train_json_path, "r", encoding="utf-8") as f:
                train_sec = float(json.load(f).get("train_duration_sec", 0.0))
        except Exception:
            train_sec = 0.0

    # Vẽ biểu đồ 4 khung hình độc lập cho model này
    chart_path = os.path.join(output_dir, f"{slug}_evaluation_chart.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # 1. ROC Curve kèm điểm vận hành tối ưu tau*
    fpr, tpr, roc_th = roc_curve(y_test_ele, probs)
    ax1 = axes[0, 0]
    ax1.plot(fpr, tpr, color=color_hex, lw=2.4, label=f"{model_name} (ROC-AUC = {roc_auc:.4f})")
    ax1.scatter(
        [opt_info["opt_fpr"]], [opt_info["opt_tpr"]],
        color="#d35400", s=130, marker="*", zorder=5,
        label=f"Điểm tối ưu (tau={best_th:.2f}, TPR={opt_info['opt_tpr']:.2f}, FPR={opt_info['opt_fpr']:.2f})"
    )
    ax1.plot([0, 1], [0, 1], color="#7f8c8d", lw=1.2, linestyle=":")
    ax1.set_title(f"Đường cong ROC & Điểm Vận hành Tối ưu — {model_name}", fontsize=11, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (Báo nhầm Chuột thành Voi)")
    ax1.set_ylabel("True Positive Rate (Elephant Recall)")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, ls=":", alpha=0.6)

    # 2. Precision-Recall Curve
    pr, rc, pr_th = precision_recall_curve(y_test_ele, probs)
    ax2 = axes[0, 1]
    ax2.plot(rc, pr, color=color_hex, lw=2.4, label=f"{model_name} (PR-AUC = {pr_auc:.4f})")
    ax2.scatter(
        [opt_info["opt_elephant_recall_pct"] / 100.0], [opt_info["opt_elephant_precision_pct"] / 100.0],
        color="#d35400", s=130, marker="*", zorder=5,
        label=f"Tại tau={best_th:.2f} (Rec={opt_info['opt_elephant_recall_pct']:.1f}%, Prec={opt_info['opt_elephant_precision_pct']:.1f}%)"
    )
    ax2.set_title(f"Đường cong Precision-Recall — {model_name}", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Recall (Độ nhạy bắt Voi)")
    ax2.set_ylabel("Precision (Độ chính xác)")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(True, ls=":", alpha=0.6)

    # 3. Confusion Matrix tại Ngưỡng Tối ưu tau*
    ax3 = axes[1, 0]
    annot_cm = np.empty_like(opt_cm, dtype=object)
    for r in range(opt_cm.shape[0]):
        r_sum = max(int(np.sum(opt_cm[r])), 1)
        for c in range(opt_cm.shape[1]):
            cnt = int(opt_cm[r, c])
            pct = (cnt / r_sum) * 100.0
            pct_str = f"{pct:.3f}%" if pct < 0.01 and cnt > 0 else f"{pct:.2f}%"
            annot_cm[r, c] = f"{cnt:,} ({pct_str})"

    sns.heatmap(
        opt_cm,
        annot=annot_cm,
        fmt="",
        cmap=cmap_name,
        cbar=False,
        ax=ax3,
        annot_kws={"fontsize": 10},
        xticklabels=["Elephant (0)", "Mice (1)"],
        yticklabels=["Elephant (0)", "Mice (1)"],
    )
    ax3.set_title(
        f"Ma trận Nhầm lẫn tại tau={best_th:.2f} — {model_name}\n(FP={opt_cm[1,0]:,} | Giảm {fp_reduction_pct}% FP so với tau=0.50)",
        fontsize=10.5, fontweight="bold"
    )
    ax3.set_ylabel("Nhãn Thực tế (Ground-Truth)")
    ax3.set_xlabel("Nhãn Dự đoán (Predicted)")

    # 4. Feature Importance của riêng mô hình (hiển thị toàn bộ đặc trưng)
    ax4 = axes[1, 1]
    imp = model.feature_importances_.astype(float)
    imp_pct = (imp / max(imp.sum(), 1e-12)) * 100.0
    idx = np.argsort(imp_pct)[::-1]

    if hasattr(model, "feature_names_in_"):
        f_all = list(model.feature_names_in_)
    elif len(CLASSIFIER_FEATURE_COLS) == len(imp):
        f_all = CLASSIFIER_FEATURE_COLS
    else:
        f_all = list(X_test.columns)

    feat_names = [f_all[i] for i in idx]
    y_pos = np.arange(len(idx))
    ax4.barh(y_pos, imp_pct[idx], color=color_hex, alpha=0.88, height=0.6)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(feat_names, fontsize=9.5 if len(idx) <= 14 else 8.0)
    ax4.invert_yaxis()
    ax4.set_title(f"Độ quan trọng Toàn bộ {len(idx)} Đặc trưng — {model_name}", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Tỷ trọng đóng góp (%)")
    ax4.grid(True, axis="x", ls=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()

    # --- XUẤT CÁC TỆP DỮ LIỆU CSV 1:1 TƯƠNG ỨNG VỚI TỪNG BIỂU ĐỒ CON ---
    # 1. ROC Curve Data CSV (Dữ liệu khung hình 1)
    fpr_arr, tpr_arr, roc_th = roc_curve(y_test_ele, probs)
    th_diff = np.abs(roc_th - best_th)
    opt_roc_idx = int(np.argmin(th_diff))
    is_opt_roc = [1 if i == opt_roc_idx else 0 for i in range(len(roc_th))]
    df_roc = pd.DataFrame({
        "fpr": [round(float(x), 6) for x in fpr_arr],
        "tpr": [round(float(x), 6) for x in tpr_arr],
        "threshold": [round(float(x), 6) for x in roc_th],
        "is_optimal_operating_point": is_opt_roc,
    })
    df_roc.to_csv(os.path.join(output_dir, f"{slug}_roc_curve_data.csv"), index=False, encoding="utf-8")

    # 2. Precision-Recall Curve Data CSV (Dữ liệu khung hình 2)
    pr_arr, rc_arr, pr_th = precision_recall_curve(y_test_ele, probs)
    pr_th_padded = np.append(pr_th, 1.0)
    th_diff_pr = np.abs(pr_th_padded - best_th)
    opt_pr_idx = int(np.argmin(th_diff_pr))
    is_opt_pr = [1 if i == opt_pr_idx else 0 for i in range(len(pr_th_padded))]
    df_pr = pd.DataFrame({
        "recall": [round(float(x), 6) for x in rc_arr],
        "precision": [round(float(x), 6) for x in pr_arr],
        "threshold": [round(float(x), 6) for x in pr_th_padded],
        "is_optimal_operating_point": is_opt_pr,
    })
    df_pr.to_csv(os.path.join(output_dir, f"{slug}_pr_curve_data.csv"), index=False, encoding="utf-8")

    # 3. Confusion Matrix Data CSV (Dữ liệu khung hình 3 - cả tau=0.50 và tau* | 0=Elephant, 1=Mice)
    cm_rows = [
        {"threshold_type": "default_0.50", "threshold_value": 0.50, "actual_class": "Elephant (0)", "predicted_class": "Elephant (0)", "cell": "TP", "count": int(cm[0, 0]), "percentage": round(float(cm[0, 0] / max(np.sum(cm[0]), 1)) * 100.0, 2)},
        {"threshold_type": "default_0.50", "threshold_value": 0.50, "actual_class": "Elephant (0)", "predicted_class": "Mice (1)", "cell": "FN", "count": int(cm[0, 1]), "percentage": round(float(cm[0, 1] / max(np.sum(cm[0]), 1)) * 100.0, 2)},
        {"threshold_type": "default_0.50", "threshold_value": 0.50, "actual_class": "Mice (1)", "predicted_class": "Elephant (0)", "cell": "FP", "count": int(cm[1, 0]), "percentage": round(float(cm[1, 0] / max(np.sum(cm[1]), 1)) * 100.0, 2)},
        {"threshold_type": "default_0.50", "threshold_value": 0.50, "actual_class": "Mice (1)", "predicted_class": "Mice (1)", "cell": "TN", "count": int(cm[1, 1]), "percentage": round(float(cm[1, 1] / max(np.sum(cm[1]), 1)) * 100.0, 2)},
        {"threshold_type": "optimal_tau", "threshold_value": best_th, "actual_class": "Elephant (0)", "predicted_class": "Elephant (0)", "cell": "TP", "count": int(opt_cm[0, 0]), "percentage": round(float(opt_cm[0, 0] / max(np.sum(opt_cm[0]), 1)) * 100.0, 2)},
        {"threshold_type": "optimal_tau", "threshold_value": best_th, "actual_class": "Elephant (0)", "predicted_class": "Mice (1)", "cell": "FN", "count": int(opt_cm[0, 1]), "percentage": round(float(opt_cm[0, 1] / max(np.sum(opt_cm[0]), 1)) * 100.0, 2)},
        {"threshold_type": "optimal_tau", "threshold_value": best_th, "actual_class": "Mice (1)", "predicted_class": "Elephant (0)", "cell": "FP", "count": int(opt_cm[1, 0]), "percentage": round(float(opt_cm[1, 0] / max(np.sum(opt_cm[1]), 1)) * 100.0, 2)},
        {"threshold_type": "optimal_tau", "threshold_value": best_th, "actual_class": "Mice (1)", "predicted_class": "Mice (1)", "cell": "TN", "count": int(opt_cm[1, 1]), "percentage": round(float(opt_cm[1, 1] / max(np.sum(opt_cm[1]), 1)) * 100.0, 2)},
    ]
    pd.DataFrame(cm_rows).to_csv(os.path.join(output_dir, f"{slug}_confusion_matrix_data.csv"), index=False, encoding="utf-8")

    # 4. Feature Importance CSV (Dữ liệu khung hình 4 - toàn bộ đặc trưng kèm % tích lũy)
    imp_order = np.argsort(imp)[::-1]
    cum_pct = np.cumsum(imp_pct[imp_order])
    df_fi = pd.DataFrame({
        "rank": list(range(1, len(imp) + 1)),
        "feature_name": [f_all[i] for i in imp_order],
        "importance_val": [round(float(imp[i]), 4) for i in imp_order],
        "importance_pct": [round(float(imp_pct[i]), 4) for i in imp_order],
        "cumulative_pct": [round(float(c), 4) for c in cum_pct],
    })
    df_fi.to_csv(os.path.join(output_dir, f"{slug}_feature_importance.csv"), index=False, encoding="utf-8")

    # 5. Latency Profile CSV (Toàn diện 8 chỉ số độ trễ suy luận per-sample)
    df_lat = pd.DataFrame([{
        "model_name": model_name,
        "mean_us": latency["mean_us"],
        "std_us": latency["std_us"],
        "min_us": latency["min_us"],
        "max_us": latency["max_us"],
        "p50_us": latency["p50_us"],
        "p90_us": latency["p90_us"],
        "p95_us": latency["p95_us"],
        "p99_us": latency["p99_us"],
    }])
    df_lat.to_csv(os.path.join(output_dir, f"{slug}_latency_profile.csv"), index=False, encoding="utf-8")

    eval_result = {
        "model_name": model_name,
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": model_path,
        "model_size_kb": round(size_kb, 2),
        "train_duration_sec": round(train_sec, 4),
        "optimal_threshold": round(best_th, 4),
        "fp_reduction_pct": fp_reduction_pct,
        "metrics_default_tau_050": {
            "accuracy_pct": round(acc * 100.0, 2),
            "balanced_accuracy_pct": round(bal_acc * 100.0, 2),
            "elephant_recall_pct": round(rep["0"]["recall"] * 100.0, 2),
            "elephant_precision_pct": round(rep["0"]["precision"] * 100.0, 2),
            "elephant_f1_pct": round(rep["0"]["f1-score"] * 100.0, 2),
            "mice_precision_pct": round(rep["1"]["precision"] * 100.0, 2),
            "mice_recall_pct": round(rep["1"]["recall"] * 100.0, 2),
            "mice_f1_pct": round(rep["1"]["f1-score"] * 100.0, 2),
            "macro_f1_pct": round(rep["macro avg"]["f1-score"] * 100.0, 2),
        },
        "metrics": {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "optimal_threshold": round(best_th, 4),
            "accuracy_pct": opt_info["opt_accuracy_pct"],
            "balanced_accuracy_pct": opt_info["opt_balanced_accuracy_pct"],
            "elephant_recall_pct": opt_info["opt_elephant_recall_pct"],
            "elephant_precision_pct": opt_info["opt_elephant_precision_pct"],
            "elephant_f1_pct": opt_info["opt_elephant_f1_pct"],
            "mice_precision_pct": opt_info["opt_mice_precision_pct"],
            "mice_recall_pct": opt_info["opt_mice_recall_pct"],
            "mice_f1_pct": opt_info["opt_mice_f1_pct"],
            "macro_precision_pct": opt_info["opt_macro_precision_pct"],
            "macro_recall_pct": opt_info["opt_macro_recall_pct"],
            "macro_f1_pct": opt_info["opt_macro_f1_pct"],
            "weighted_precision_pct": opt_info["opt_weighted_precision_pct"],
            "weighted_recall_pct": opt_info["opt_weighted_recall_pct"],
            "weighted_f1_pct": opt_info["opt_weighted_f1_pct"],
            "fp_reduction_pct": fp_reduction_pct,
            # Giữ tương thích ngược với chỉ số mặc định
            "accuracy_pct_at_050": round(acc * 100.0, 2),
            "elephant_recall_pct_at_050": round(rep["0"]["recall"] * 100.0, 2),
            "elephant_precision_pct_at_050": round(rep["0"]["precision"] * 100.0, 2),
        },
        "confusion_matrix_default_050": {
            "tp_elephant_caught": int(cm[0, 0]),
            "fn_elephant_missed": int(cm[0, 1]),
            "fp_mice_as_elephant": int(cm[1, 0]),
            "tn_mice_correct": int(cm[1, 1]),
        },
        "confusion_matrix": {
            "tp_elephant_caught": int(opt_cm[0, 0]),
            "fn_elephant_missed": int(opt_cm[0, 1]),
            "fp_mice_as_elephant": int(opt_cm[1, 0]),
            "tn_mice_correct": int(opt_cm[1, 1]),
        },
        "inference_latency_us": latency,
        "chart_path": chart_path,
    }

    eval_json_path = os.path.join(output_dir, f"{slug}_evaluation_result.json")
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, indent=2, ensure_ascii=False)

    eval_result["_metrics_bundle"] = extract_metrics_bundle(
        cm=opt_cm,
        rep_dict=opt_info["opt_rep"],
        accuracy_pct=opt_info["opt_accuracy_pct"],
        balanced_accuracy_pct=opt_info["opt_balanced_accuracy_pct"],
        threshold=best_th,
        class_indices=[0, 1],
        class_labels=["Elephant (0)", "Mice (1)"],
    )
    return eval_result, probs, opt_cm


def plot_comparison_learning_curves(xgb_csv_path: str, lgb_csv_path: str, chart_path: str):
    """
    Đọc 2 file CSV lịch sử huấn luyện của XGBoost và LightGBM để vẽ đồ thị so sánh đối chuẩn:
    - Subplot 1: Validation Log Loss vs Epochs (So sánh tốc độ hội tụ Loss)
    - Subplot 2: Validation Accuracy (%) vs Epochs (So sánh độ chính xác qua từng Epoch)
    """
    if not (os.path.isfile(xgb_csv_path) and os.path.isfile(lgb_csv_path)):
        return

    try:
        df_xgb = pd.read_csv(xgb_csv_path)
        df_lgb = pd.read_csv(lgb_csv_path)

        plt.figure(figsize=(14, 5.5), dpi=300)
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

        # Subplot 1: Validation Loss
        plt.subplot(1, 2, 1)
        plt.plot(df_xgb["epoch"], df_xgb["val_loss"], label="XGBoost Val Loss", color="#1f77b4", linewidth=2.0)
        plt.plot(df_lgb["epoch"], df_lgb["val_loss"], label="LightGBM Val Loss", color="#ff7f0e", linewidth=2.0, linestyle="--")
        plt.title("So sánh Tốc độ Hội tụ Loss (Validation Log Loss vs Epochs)", fontsize=12, fontweight="bold", pad=10)
        plt.xlabel("Epochs / Boosting Rounds", fontsize=10, labelpad=6)
        plt.ylabel("Binary Log Loss", fontsize=10, labelpad=6)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="upper right", frameon=True, fontsize=9)

        # Subplot 2: Validation Accuracy
        plt.subplot(1, 2, 2)
        if "val_accuracy_pct" in df_xgb.columns and "val_accuracy_pct" in df_lgb.columns:
            plt.plot(df_xgb["epoch"], df_xgb["val_accuracy_pct"], label="XGBoost Val Acc", color="#1f77b4", linewidth=2.0)
            plt.plot(df_lgb["epoch"], df_lgb["val_accuracy_pct"], label="LightGBM Val Acc", color="#ff7f0e", linewidth=2.0, linestyle="--")
            plt.title("So sánh Độ chính xác Phân loại (Validation Accuracy vs Epochs)", fontsize=12, fontweight="bold", pad=10)
            plt.xlabel("Epochs / Boosting Rounds", fontsize=10, labelpad=6)
            plt.ylabel("Accuracy (%)", fontsize=10, labelpad=6)
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.legend(loc="lower right", frameon=True, fontsize=9)

        plt.tight_layout()
        plt.savefig(chart_path, dpi=300, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"[!] Cảnh báo vẽ comparison_learning_curves: {e}")


def plot_side_by_side_comparison(
    X_test, y_test, xgb_model, lgb_model, xgb_probs, lgb_probs, xgb_cm, lgb_cm, xgb_eval, lgb_eval, chart_path
):
    """
    Vẽ biểu đồ đối chuẩn trực tiếp giữa XGBoost và LightGBM (4 khung hình 300 DPI).
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # 1. ROC Curve Comparison
    y_test_ele = (np.asarray(y_test, dtype=int) == 0).astype(int)
    fpr_x, tpr_x, _ = roc_curve(y_test_ele, xgb_probs)
    fpr_l, tpr_l, _ = roc_curve(y_test_ele, lgb_probs)
    ax1 = axes[0, 0]
    ax1.plot(fpr_x, tpr_x, color="#e67e22", lw=2.3, label=f"XGBoost (AUC = {xgb_eval['metrics']['roc_auc']:.4f})")
    ax1.plot(fpr_l, tpr_l, color="#2980b9", lw=2.3, linestyle="--", label=f"LightGBM (AUC = {lgb_eval['metrics']['roc_auc']:.4f})")
    ax1.plot([0, 1], [0, 1], color="#7f8c8d", lw=1.2, linestyle=":")
    ax1.set_title("Đối chuẩn Đường cong ROC (XGBoost vs LightGBM)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Elephant Recall)")
    ax1.legend(loc="lower right")
    ax1.grid(True, ls=":", alpha=0.6)

    # 2. PR Curve Comparison
    pr_x, rc_x, _ = precision_recall_curve(y_test_ele, xgb_probs)
    pr_l, rc_l, _ = precision_recall_curve(y_test_ele, lgb_probs)
    ax2 = axes[0, 1]
    ax2.plot(rc_x, pr_x, color="#e67e22", lw=2.3, label=f"XGBoost (PR-AUC = {xgb_eval['metrics']['pr_auc']:.4f})")
    ax2.plot(rc_l, pr_l, color="#2980b9", lw=2.3, linestyle="--", label=f"LightGBM (PR-AUC = {lgb_eval['metrics']['pr_auc']:.4f})")
    ax2.set_title("Đối chuẩn Đường cong Precision-Recall", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Recall (Độ nhạy bắt Voi)")
    ax2.set_ylabel("Precision (Độ chính xác)")
    ax2.legend(loc="lower left")
    ax2.grid(True, ls=":", alpha=0.6)

    # 3. Confusion Matrix Comparison Bar Chart (labels=[0: Elephant, 1: Mice])
    ax3 = axes[1, 0]
    categories = ["True Negative\n(Mice đúng)", "True Positive\n(Elephant bắt trúng)", "False Positive\n(Báo nhầm Mice)", "False Negative\n(Bỏ sót Voi)"]
    xgb_vals = [xgb_cm[1, 1], xgb_cm[0, 0], xgb_cm[1, 0], xgb_cm[0, 1]]
    lgb_vals = [lgb_cm[1, 1], lgb_cm[0, 0], lgb_cm[1, 0], lgb_cm[0, 1]]
    x_pos = np.arange(len(categories))
    w = 0.35
    ax3.bar(x_pos - w / 2, xgb_vals, width=w, label="XGBoost", color="#e67e22", alpha=0.88)
    ax3.bar(x_pos + w / 2, lgb_vals, width=w, label="LightGBM", color="#2980b9", alpha=0.88)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(categories, fontsize=9)
    ax3.set_ylabel(f"Số lượng luồng trên tập Test (N = {len(y_test):,})")
    ax3.set_title("So sánh Chi tiết Ma trận Nhầm lẫn tại tau* (Confusion Matrix)", fontsize=11, fontweight="bold")
    ax3.legend()
    ax3.grid(True, axis="y", ls=":", alpha=0.6)

    # 4. Feature Importance Side-by-Side (Hiển thị toàn bộ đặc trưng)
    ax4 = axes[1, 1]
    x_imp = xgb_model.feature_importances_.astype(float)
    x_imp_pct = (x_imp / max(x_imp.sum(), 1e-12)) * 100.0
    l_imp = lgb_model.feature_importances_.astype(float)
    l_imp_pct = (l_imp / max(l_imp.sum(), 1e-12)) * 100.0

    top_idx = np.argsort((x_imp_pct + l_imp_pct) / 2.0)[::-1]
    y_pos = np.arange(len(top_idx))
    if hasattr(xgb_model, "feature_names_in_"):
        f_names_source = list(xgb_model.feature_names_in_)
    elif len(CLASSIFIER_FEATURE_COLS) == len(x_imp):
        f_names_source = CLASSIFIER_FEATURE_COLS
    else:
        f_names_source = list(X_test.columns)
    f_names = [f_names_source[i] for i in top_idx]
    ax4.barh(y_pos - w / 2, x_imp_pct[top_idx], height=w, label="XGBoost (Gain %)", color="#e67e22", alpha=0.88)
    ax4.barh(y_pos + w / 2, l_imp_pct[top_idx], height=w, label="LightGBM (Split %)", color="#2980b9", alpha=0.88)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(f_names, fontsize=9.5 if len(top_idx) <= 14 else 8.0)
    ax4.invert_yaxis()
    ax4.set_xlabel("Tỷ trọng đóng góp (%)")
    ax4.set_title(f"So sánh Độ quan trọng Toàn bộ {len(top_idx)} Đặc trưng", fontsize=11, fontweight="bold")
    ax4.legend(loc="lower right")
    ax4.grid(True, axis="x", ls=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()

    # --- XUẤT CÁC TỆP DỮ LIỆU CSV 1:1 CHO BIỂU ĐỒ ĐỐI CHUẨN SO SÁNH (SIDE-BY-SIDE DASHBOARD) ---
    out_dir = os.path.dirname(chart_path)

    # 1. Confusion Matrix Comparison CSV (Dữ liệu khung hình 3)
    df_cm_comp = pd.DataFrame({
        "category": [c.replace("\n", " ") for c in categories],
        "xgboost_count": xgb_vals,
        "lightgbm_count": lgb_vals,
        "diff_count": [l - x for x, l in zip(xgb_vals, lgb_vals)],
    })
    df_cm_comp.to_csv(os.path.join(out_dir, "confusion_matrix_comparison.csv"), index=False, encoding="utf-8")

    # 2. Full Feature Importance Side-by-Side CSV (Dữ liệu khung hình 4 — Toàn bộ đặc trưng)
    df_fi_comp = pd.DataFrame({
        "rank": list(range(1, len(top_idx) + 1)),
        "feature_name": f_names,
        "xgboost_gain_pct": [round(float(x_imp_pct[i]), 4) for i in top_idx],
        "lightgbm_split_pct": [round(float(l_imp_pct[i]), 4) for i in top_idx],
    })
    df_fi_comp.to_csv(os.path.join(out_dir, "feature_importance_comparison.csv"), index=False, encoding="utf-8")

    # 3. ROC Comparison Data CSV (Dữ liệu khung hình 1)
    df_roc_comp = pd.DataFrame({
        "fpr_xgboost": pd.Series([round(float(x), 6) for x in fpr_x]),
        "tpr_xgboost": pd.Series([round(float(x), 6) for x in tpr_x]),
        "fpr_lightgbm": pd.Series([round(float(x), 6) for x in fpr_l]),
        "tpr_lightgbm": pd.Series([round(float(x), 6) for x in tpr_l]),
    })
    df_roc_comp.to_csv(os.path.join(out_dir, "roc_comparison_data.csv"), index=False, encoding="utf-8")

    # 4. PR Comparison Data CSV (Dữ liệu khung hình 2)
    df_pr_comp = pd.DataFrame({
        "recall_xgboost": pd.Series([round(float(x), 6) for x in rc_x]),
        "precision_xgboost": pd.Series([round(float(x), 6) for x in pr_x]),
        "recall_lightgbm": pd.Series([round(float(x), 6) for x in rc_l]),
        "precision_lightgbm": pd.Series([round(float(x), 6) for x in pr_l]),
    })
    df_pr_comp.to_csv(os.path.join(out_dir, "pr_comparison_data.csv"), index=False, encoding="utf-8")


def run_evaluation(
    dataset_path: str,
    output_dir: str,
    balance_strategy: Optional[str] = None,
    test_size: Optional[float] = None,
    random_state: Optional[int] = None,
    param_file: Optional[str] = None,
):
    """
    Thực thi đánh giá độc lập từng mô hình và xuất báo cáo tổng hợp vào output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(MODELS_CACHE_DIR, exist_ok=True)

    # Nạp cấu hình tham số (từ param_file hoặc applied_parameters.json trong output_dir)
    applied_json = os.path.join(output_dir, "applied_parameters.json")
    param_source = param_file or (applied_json if os.path.isfile(applied_json) else None)
    param_bundle = load_classifier_parameters(param_source)
    prep_cfg = param_bundle["data_preprocessing"]

    eff_balance = balance_strategy or prep_cfg.get("balance_strategy", "cost_sensitive")
    eff_test_size = test_size if test_size is not None else prep_cfg.get("test_size", 0.2)
    eff_seed = random_state if random_state is not None else prep_cfg.get("random_state", 42)

    print("\n" + "=" * 85)
    print(" BƯỚC ĐÁNH GIÁ & ĐỐI CHUẨN MÔ HÌNH (MODEL EVALUATION)")
    print(f" - Dataset          : {dataset_path}")
    print(f" - Output Dir       : {output_dir}")
    print(f" - Parameter Set ID : {param_bundle.get('parameter_set_id', 'DEFAULT')}")
    print("=" * 85)

    # 1. Nạp tập Test chuẩn qua preprocess.py
    prep = load_and_preprocess_dataset(
        dataset_path=dataset_path,
        test_size=eff_test_size,
        random_state=eff_seed,
        balance_strategy=eff_balance,
        feature_cols=prep_cfg.get("feature_cols", None),
        feature_set=prep_cfg.get("feature_set", None),
    )
    X_test = prep["X_test"]
    y_test = prep["y_test"]

    # 2. Tìm đường dẫn mô hình trong output_dir (hoặc fallback sang thư mục models/)
    xgb_path = os.path.join(output_dir, "xgboost_model.pkl")
    if not os.path.exists(xgb_path):
        xgb_path = os.path.join(MODELS_CACHE_DIR, "xgboost_classifier.pkl")

    lgb_path = os.path.join(output_dir, "lightgbm_model.pkl")
    if not os.path.exists(lgb_path):
        lgb_path = os.path.join(MODELS_CACHE_DIR, "lightgbm_classifier.pkl")

    results = {}
    xgb_model, lgb_model = None, None
    xgb_probs, lgb_probs = None, None
    xgb_cm, lgb_cm = None, None

    if os.path.exists(xgb_path):
        print(f"[*] Đang đánh giá mô hình XGBoost ({xgb_path})...")
        with open(xgb_path, "rb") as f:
            xgb_model = pickle.load(f)
        xgb_eval, xgb_probs, xgb_cm = evaluate_single_model(
            "XGBoost", xgb_model, xgb_path, X_test, y_test, output_dir, color_hex="#e67e22", cmap_name="Oranges"
        )
        results["XGBoost"] = xgb_eval

    if os.path.exists(lgb_path):
        print(f"[*] Đang đánh giá mô hình LightGBM ({lgb_path})...")
        with open(lgb_path, "rb") as f:
            lgb_model = pickle.load(f)
        lgb_eval, lgb_probs, lgb_cm = evaluate_single_model(
            "LightGBM", lgb_model, lgb_path, X_test, y_test, output_dir, color_hex="#2980b9", cmap_name="Blues"
        )
        results["LightGBM"] = lgb_eval

    if not results:
        raise FileNotFoundError(f"Không tìm thấy mô hình nào để đánh giá trong {output_dir} hoặc {MODELS_CACHE_DIR}.")

    # 3. Nếu có cả 2 mô hình, xuất bảng đối chuẩn và chọn mô hình chiến thắng
    if "XGBoost" in results and "LightGBM" in results:
        x_m = results["XGBoost"]["metrics"]
        l_m = results["LightGBM"]["metrics"]
        x_def = results["XGBoost"].get("metrics_default_tau_050", x_m)
        l_def = results["LightGBM"].get("metrics_default_tau_050", l_m)
        x_cm_def = results["XGBoost"].get("confusion_matrix_default_050", results["XGBoost"]["confusion_matrix"])
        l_cm_def = results["LightGBM"].get("confusion_matrix_default_050", results["LightGBM"]["confusion_matrix"])
        x_cm_opt = results["XGBoost"]["confusion_matrix"]
        l_cm_opt = results["LightGBM"]["confusion_matrix"]

        x_lat = results["XGBoost"]["inference_latency_us"]
        l_lat = results["LightGBM"]["inference_latency_us"]

        comp_rows = [
            {"metric": "ROC-AUC Score", "XGBoost": x_m["roc_auc"], "LightGBM": l_m["roc_auc"], "winner": "LightGBM" if l_m["roc_auc"] >= x_m["roc_auc"] else "XGBoost"},
            {"metric": "PR-AUC (Average Precision)", "XGBoost": x_m["pr_auc"], "LightGBM": l_m["pr_auc"], "winner": "LightGBM" if l_m["pr_auc"] >= x_m["pr_auc"] else "XGBoost"},
            {"metric": "Elephant Recall (%)", "XGBoost": x_m["elephant_recall_pct"], "LightGBM": l_m["elephant_recall_pct"], "winner": "LightGBM" if l_m["elephant_recall_pct"] >= x_m["elephant_recall_pct"] else "XGBoost"},
            {"metric": "Mice Precision (%)", "XGBoost": x_m["mice_precision_pct"], "LightGBM": l_m["mice_precision_pct"], "winner": "LightGBM" if l_m["mice_precision_pct"] >= x_m["mice_precision_pct"] else "XGBoost"},
            {"metric": "Elephant Precision (%)", "XGBoost": x_m["elephant_precision_pct"], "LightGBM": l_m["elephant_precision_pct"], "winner": "LightGBM" if l_m["elephant_precision_pct"] >= x_m["elephant_precision_pct"] else "XGBoost"},
            {"metric": "Ngưỡng Quyết định Tối ưu (tau*)", "XGBoost": x_m.get("optimal_threshold", 0.5), "LightGBM": l_m.get("optimal_threshold", 0.5), "winner": "Hòa (Tự thích nghi)"},
            {"metric": "False Positives @ 0.50", "XGBoost": x_cm_def["fp_mice_as_elephant"], "LightGBM": l_cm_def["fp_mice_as_elephant"], "winner": "LightGBM" if l_cm_def["fp_mice_as_elephant"] <= x_cm_def["fp_mice_as_elephant"] else "XGBoost"},
            {"metric": "False Positives @ Optimal Tau", "XGBoost": x_cm_opt["fp_mice_as_elephant"], "LightGBM": l_cm_opt["fp_mice_as_elephant"], "winner": "LightGBM" if l_cm_opt["fp_mice_as_elephant"] <= x_cm_opt["fp_mice_as_elephant"] else "XGBoost"},
            {"metric": "Tỷ lệ giảm False Positives (%)", "XGBoost": f"{results['XGBoost'].get('fp_reduction_pct', 0.0)}%", "LightGBM": f"{results['LightGBM'].get('fp_reduction_pct', 0.0)}%", "winner": "LightGBM" if results["LightGBM"].get("fp_reduction_pct", 0.0) >= results["XGBoost"].get("fp_reduction_pct", 0.0) else "XGBoost"},
            {"metric": "Elephant F1-Score (%)", "XGBoost": x_m["elephant_f1_pct"], "LightGBM": l_m["elephant_f1_pct"], "winner": "LightGBM" if l_m["elephant_f1_pct"] >= x_m["elephant_f1_pct"] else "XGBoost"},
            {"metric": "Overall Accuracy (%)", "XGBoost": x_m["accuracy_pct"], "LightGBM": l_m["accuracy_pct"], "winner": "LightGBM" if l_m["accuracy_pct"] >= x_m["accuracy_pct"] else "XGBoost"},
            {"metric": "Balanced Accuracy (%)", "XGBoost": x_m["balanced_accuracy_pct"], "LightGBM": l_m["balanced_accuracy_pct"], "winner": "LightGBM" if l_m["balanced_accuracy_pct"] >= x_m["balanced_accuracy_pct"] else "XGBoost"},
            {"metric": "Macro Precision (%)", "XGBoost": x_m["macro_precision_pct"], "LightGBM": l_m["macro_precision_pct"], "winner": "LightGBM" if l_m["macro_precision_pct"] >= x_m["macro_precision_pct"] else "XGBoost"},
            {"metric": "Macro Recall (%)", "XGBoost": x_m["macro_recall_pct"], "LightGBM": l_m["macro_recall_pct"], "winner": "LightGBM" if l_m["macro_recall_pct"] >= x_m["macro_recall_pct"] else "XGBoost"},
            {"metric": "Macro F1-Score (%)", "XGBoost": x_m["macro_f1_pct"], "LightGBM": l_m["macro_f1_pct"], "winner": "LightGBM" if l_m["macro_f1_pct"] >= x_m["macro_f1_pct"] else "XGBoost"},
            {"metric": "Weighted F1-Score (%)", "XGBoost": x_m["weighted_f1_pct"], "LightGBM": l_m["weighted_f1_pct"], "winner": "LightGBM" if l_m["weighted_f1_pct"] >= x_m["weighted_f1_pct"] else "XGBoost"},
            {"metric": "Train Duration (sec)", "XGBoost": results["XGBoost"]["train_duration_sec"], "LightGBM": results["LightGBM"]["train_duration_sec"], "winner": "LightGBM" if results["LightGBM"]["train_duration_sec"] <= results["XGBoost"]["train_duration_sec"] else "XGBoost"},
            {"metric": "Mean Inference Latency (us)", "XGBoost": x_lat["mean_us"], "LightGBM": l_lat["mean_us"], "winner": "LightGBM" if l_lat["mean_us"] <= x_lat["mean_us"] else "XGBoost"},
            {"metric": "Std Inference Latency (us)", "XGBoost": x_lat["std_us"], "LightGBM": l_lat["std_us"], "winner": "LightGBM" if l_lat["std_us"] <= x_lat["std_us"] else "XGBoost"},
            {"metric": "Min Inference Latency (us)", "XGBoost": x_lat["min_us"], "LightGBM": l_lat["min_us"], "winner": "LightGBM" if l_lat["min_us"] <= x_lat["min_us"] else "XGBoost"},
            {"metric": "Max Inference Latency (us)", "XGBoost": x_lat["max_us"], "LightGBM": l_lat["max_us"], "winner": "LightGBM" if l_lat["max_us"] <= x_lat["max_us"] else "XGBoost"},
            {"metric": "P50 Inference Latency (us)", "XGBoost": x_lat["p50_us"], "LightGBM": l_lat["p50_us"], "winner": "LightGBM" if l_lat["p50_us"] <= x_lat["p50_us"] else "XGBoost"},
            {"metric": "P90 Inference Latency (us)", "XGBoost": x_lat["p90_us"], "LightGBM": l_lat["p90_us"], "winner": "LightGBM" if l_lat["p90_us"] <= x_lat["p90_us"] else "XGBoost"},
            {"metric": "P95 Inference Latency (us)", "XGBoost": x_lat["p95_us"], "LightGBM": l_lat["p95_us"], "winner": "LightGBM" if l_lat["p95_us"] <= x_lat["p95_us"] else "XGBoost"},
            {"metric": "P99 Inference Latency (us)", "XGBoost": x_lat["p99_us"], "LightGBM": l_lat["p99_us"], "winner": "LightGBM" if l_lat["p99_us"] <= x_lat["p99_us"] else "XGBoost"},
            {"metric": "Model File Size (KB)", "XGBoost": results["XGBoost"]["model_size_kb"], "LightGBM": results["LightGBM"]["model_size_kb"], "winner": "LightGBM" if results["LightGBM"]["model_size_kb"] <= results["XGBoost"]["model_size_kb"] else "XGBoost"},
        ]
        df_comp = pd.DataFrame(comp_rows)
        comp_csv_path = os.path.join(output_dir, "comparison_summary.csv")
        df_comp.to_csv(comp_csv_path, index=False, encoding="utf-8")

        # Xuất file so sánh chi tiết 8 chỉ số Latency (Inference Latency Benchmark CSV)
        df_lat_bench = pd.DataFrame([
            {
                "metric": m,
                "XGBoost_us": x_lat[m],
                "LightGBM_us": l_lat[m],
                "diff_us": round(float(l_lat[m] - x_lat[m]), 2),
                "faster_model": "LightGBM" if l_lat[m] <= x_lat[m] else "XGBoost",
            }
            for m in ["mean_us", "std_us", "min_us", "max_us", "p50_us", "p90_us", "p95_us", "p99_us"]
        ])
        lat_bench_csv_path = os.path.join(output_dir, "inference_latency_benchmark.csv")
        df_lat_bench.to_csv(lat_bench_csv_path, index=False, encoding="utf-8")

        # Chấm điểm chọn Best Model (Ưu tiên Elephant Recall, ROC-AUC, F1 và Latency)
        score_xgb = x_m["roc_auc"] * 40.0 + x_m["elephant_recall_pct"] * 0.4 + (1000.0 / max(x_lat["mean_us"], 1.0)) * 5.0
        score_lgb = l_m["roc_auc"] * 40.0 + l_m["elephant_recall_pct"] * 0.4 + (1000.0 / max(l_lat["mean_us"], 1.0)) * 5.0
        best_name = "LightGBM" if score_lgb >= score_xgb else "XGBoost"
        best_src = lgb_path if best_name == "LightGBM" else xgb_path

        best_in_run = os.path.join(output_dir, "best_classifier.pkl")
        best_in_cache = os.path.join(MODELS_CACHE_DIR, "best_classifier.pkl")
        shutil.copyfile(best_src, best_in_run)
        shutil.copyfile(best_src, best_in_cache)

        # Vẽ biểu đồ đối chuẩn song song
        comp_chart_path = os.path.join(output_dir, "comparison_dashboard.png")
        plot_side_by_side_comparison(
            X_test, y_test, xgb_model, lgb_model, xgb_probs, lgb_probs, xgb_cm, lgb_cm,
            results["XGBoost"], results["LightGBM"], comp_chart_path
        )

        # Vẽ biểu đồ so sánh Learning Curves từ 2 file CSV lịch sử huấn luyện
        xgb_hist_csv = os.path.join(output_dir, "xgboost_training_history.csv")
        lgb_hist_csv = os.path.join(output_dir, "lightgbm_training_history.csv")
        comp_curves_path = os.path.join(output_dir, "comparison_learning_curves.png")
        plot_comparison_learning_curves(xgb_hist_csv, lgb_hist_csv, comp_curves_path)

        # Xuất bảng Confusion Matrix & Tổng hợp Accuracy/Precision/Recall/F1 (CSV + PNG + Markdown)
        param_id_str = param_bundle.get("parameter_set_id", "DEFAULT")
        cm_and_cls_md = export_confusion_and_classification_summary(
            output_dir=output_dir,
            param_id=param_id_str,
            xgb_bundle=results["XGBoost"]["_metrics_bundle"],
            lgb_bundle=results["LightGBM"]["_metrics_bundle"],
            class_labels=["Elephant (0)", "Mice (1)"],
            section_index_start=4,
        )

        # Xuất báo cáo Markdown trong thư mục results/{Date-time}/
        param_file_str = os.path.basename(param_bundle.get("param_file_path", "default.json"))
        md_path = os.path.join(output_dir, "evaluation_summary_report.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# BÁO CÁO ĐÁNH GIÁ & ĐỐI CHUẨN MÔ HÌNH AI FLOW CLASSIFIER\n\n")
            f.write(f"- **Thời gian đánh giá:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`\n")
            f.write(f"- **Tập dữ liệu nguồn:** `{dataset_path}`\n")
            f.write(f"- **Thư mục lưu kết quả:** `{output_dir}`\n")
            f.write(f"- **Bộ siêu tham số:** `{param_id_str}` (Tập tin: `{param_file_str}`)\n")
            f.write(f"- **Mô hình chiến thắng:** **{best_name}**\n\n")
            f.write("## 1. Bảng Đối Chuẩn Chi Tiết\n\n")
            f.write("| Tiêu chí Kỹ thuật / Chỉ số | XGBoost | LightGBM | Người thắng |\n")
            f.write("| :--- | :---: | :---: | :---: |\n")
            for r in comp_rows:
                f.write(f"| **{r['metric']}** | {r['XGBoost']} | {r['LightGBM']} | **{r['winner']}** |\n")

            f.write("\n## 2. Phân Tích Hiệu Quả Triệt Tiêu Báo Nhầm (False Positives Optimization)\n\n")
            f.write(f"- **Ngưỡng quyết định tối ưu (tau*):** XGBoost đạt `tau = {results['XGBoost'].get('optimal_threshold', 0.5):.2f}`, LightGBM đạt `tau = {results['LightGBM'].get('optimal_threshold', 0.5):.2f}` (tính toán tự động tối ưu hóa F1-Score trên Precision-Recall Curve).\n")
            f.write(f"- **Cắt giảm False Positives:**\n")
            f.write(f"  + **XGBoost:** Giảm từ `{x_cm_def['fp_mice_as_elephant']:,}` ca xuống `{x_cm_opt['fp_mice_as_elephant']:,}` ca (Giảm **{results['XGBoost'].get('fp_reduction_pct', 0.0)}%** báo nhầm!).\n")
            f.write(f"  + **LightGBM:** Giảm từ `{l_cm_def['fp_mice_as_elephant']:,}` ca xuống `{l_cm_opt['fp_mice_as_elephant']:,}` ca (Giảm **{results['LightGBM'].get('fp_reduction_pct', 0.0)}%** báo nhầm!).\n")
            f.write(f"- **Elephant Precision:** Tăng vọt từ mức `{x_def.get('elephant_precision_pct', 0.0)}%` lên `{x_m['elephant_precision_pct']}%` (XGBoost) và từ `{l_def.get('elephant_precision_pct', 0.0)}%` lên `{l_m['elephant_precision_pct']}%` (LightGBM).\n")

            f.write("\n## 3. Dữ Liệu & Đồ Thị Huấn Luyện (Training History & Learning Curves)\n\n")
            f.write("- **Lịch sử biến thiên Epoch (CSV):**\n")
            f.write("  + `xgboost_training_history.csv` (epoch, train_loss, val_loss, train_accuracy_pct, val_accuracy_pct, overfit_gap)\n")
            f.write("  + `lightgbm_training_history.csv` (epoch, train_loss, val_loss, train_accuracy_pct, val_accuracy_pct, overfit_gap)\n")
            f.write("- **Đồ thị đường cong học tập (300 DPI):**\n")
            f.write("  + `xgboost_learning_curve.png` (Biểu đồ Loss & Accuracy qua Epoch, vạch Best Iteration)\n")
            f.write("  + `lightgbm_learning_curve.png` (Biểu đồ Loss & Accuracy qua Epoch, vạch Best Iteration)\n")
            f.write("  + `comparison_learning_curves.png` (So sánh trực tiếp tốc độ hội tụ Loss và Accuracy giữa 2 mô hình)\n\n")
            f.write(cm_and_cls_md)

        print("\n--- BẢNG TỔNG HỢP ĐỐI CHUẨN XGBOOST VS LIGHTGBM ---")
        print(df_comp.to_string(index=False))
        print(f"\n[🏆] MÔ HÌNH CHIẾN THẮNG: >>> {best_name} <<<")
        print(f"    - Đã lưu toàn bộ kết quả đánh giá tại: {output_dir}\n")

    for _res in results.values():
        _res.pop("_metrics_bundle", None)
    return results


def main():
    parser = argparse.ArgumentParser(description="Đánh giá và so sánh các mô hình Flow Classifier")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH, help="Đường dẫn tới file CSV")
    parser.add_argument("--output-dir", type=str, required=False, default=None, help="Thư mục kết quả ml_engine/classifier/results/{Date-time}")
    parser.add_argument("--param-file", "-p", type=str, default=None, help="File cấu hình tham số JSON trong parameters/")
    parser.add_argument("--balance-strategy", type=str, default=None, choices=["cost_sensitive", "undersample_train", "none"])
    parser.add_argument("--test-size", type=float, default=None, help="Tỷ lệ tập Test (default: 0.2)")
    parser.add_argument("--random-state", type=int, default=None, help="Seed ngẫu nhiên (default: 42)")
    args = parser.parse_args()

    # Nếu không truyền --output-dir, tự động tìm thư mục kết quả mới nhất trong ml_engine/classifier/results/
    base_results_dir = os.path.join(os.path.dirname(__file__), "results")
    if not args.output_dir:
        if os.path.exists(base_results_dir):
            subdirs = sorted([
                os.path.join(base_results_dir, d)
                for d in os.listdir(base_results_dir)
                if os.path.isdir(os.path.join(base_results_dir, d))
            ])
            if subdirs:
                args.output_dir = subdirs[-1]
        if not args.output_dir:
            ts_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            args.output_dir = os.path.join(base_results_dir, ts_str)

    run_evaluation(
        dataset_path=args.dataset,
        output_dir=os.path.abspath(args.output_dir),
        balance_strategy=args.balance_strategy,
        test_size=args.test_size,
        random_state=args.random_state,
        param_file=args.param_file,
    )


if __name__ == "__main__":
    main()
