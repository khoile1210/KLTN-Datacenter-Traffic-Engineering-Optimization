#!/usr/bin/env python3
"""
Tên file: train_multiclass.py
Mô tả   : Module Huấn luyện & Đánh giá Mô hình 3 Phân tầng Luồng (3-Tier Traffic Flow Classifier):
          - Class 0: True Elephant Flows (Bytes >= 64 KB VÀ dur > 20ms).
          - Class 1: Medium Flows & Microbursts (16 KB <= Bytes < 64 KB, hoặc Bytes >= 64KB nhưng dur <= 20ms).
          - Class 2: Small Mice (< 16 KB) — Hoàn tất trong 1 RTT (IW10, RFC 6928).
          - Hỗ trợ bộ đặc trưng Dual-Scale 38 cột (8ms Tap Micro + ~23ms OVS Counter) hoặc golden_8.
          - Huấn luyện LightGBM Multiclass và XGBoost Multi-softprob kèm cost-sensitive sample_weight
            và tinh chỉnh ngưỡng optimal_threshold_ trên tập validation (không rò rỉ tập test).
          - Xuất ma trận nhầm lẫn 3x3, feature importance và toàn bộ tệp CSV đối chuẩn.
"""
import argparse
from datetime import datetime
import json
import os
import pickle
import shutil
import sys
import time

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize
import lightgbm as lgb
import xgboost as xgb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from preprocess import load_and_preprocess_dataset
from parameters.loader import load_classifier_parameters
from reporting_utils import export_confusion_and_classification_summary, extract_metrics_bundle

DEFAULT_DATASET = os.path.abspath(
    os.path.join(BASE_DIR, "..", "..", "results", "2026-12-03_14-48", "early_8ms_labeled_dataset.csv")
)
DEFAULT_PARAM_FILE = os.path.join(BASE_DIR, "parameters", "tiered_3class.json")
OUTPUT_DIR = os.path.abspath(
    os.path.join(BASE_DIR, "results", f"tiered_3class_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
)
MODELS_DIR = os.path.join(BASE_DIR, "models")
CLASS_NAMES = [
    "True Elephant (>=64KB >20ms)",
    "Medium / Microburst (16-64KB)",
    "Small Mice (<16KB)",
]
CLASS_SHORT_LABELS = ["Elephant (>=64K)", "Med/Burst (16-64K)", "Small (<16K)"]


def measure_latency_multiclass(model, X_test, num_iterations=2000):
    sample_df = X_test.iloc[[0]]
    sample_np = np.ascontiguousarray(sample_df.values, dtype=np.float32)
    times_us = []
    # Warm-up 100 vòng
    for _ in range(100):
        _ = model.predict_proba(sample_df)
    for _ in range(num_iterations):
        t0 = time.perf_counter_ns()
        _ = model.predict_proba(sample_df)
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        times_us.append(dt_us)

    # Đo trực tiếp đường suy luận C-API NumPy 1D dùng trong Production (ai_inference_server.py)
    c_times_us = []
    booster_lgb = getattr(model, "booster_", None)
    booster_xgb = None if booster_lgb is not None else (model.get_booster() if hasattr(model, "get_booster") else None)
    if booster_lgb is not None:
        pred_fn = lambda: booster_lgb.predict(sample_np, num_threads=1)
    elif booster_xgb is not None:
        import xgboost as xgb
        dm = xgb.DMatrix(sample_np)
        pred_fn = lambda: booster_xgb.inplace_predict(sample_np) if hasattr(booster_xgb, "inplace_predict") else booster_xgb.predict(dm)
    else:
        pred_fn = lambda: model.predict_proba(sample_np)

    for _ in range(100):
        _ = pred_fn()
    for _ in range(num_iterations):
        t0 = time.perf_counter_ns()
        _ = pred_fn()
        c_times_us.append((time.perf_counter_ns() - t0) / 1000.0)

    return {
        "mean_us": round(float(np.mean(times_us)), 2),
        "std_us": round(float(np.std(times_us)), 2),
        "min_us": round(float(np.min(times_us)), 2),
        "max_us": round(float(np.max(times_us)), 2),
        "p50_us": round(float(np.percentile(times_us, 50)), 2),
        "p90_us": round(float(np.percentile(times_us, 90)), 2),
        "p95_us": round(float(np.percentile(times_us, 95)), 2),
        "p99_us": round(float(np.percentile(times_us, 99)), 2),
        "c_api_mean_us": round(float(np.mean(c_times_us)), 2),
        "c_api_p95_us": round(float(np.percentile(c_times_us, 95)), 2),
        "c_api_p99_us": round(float(np.percentile(c_times_us, 99)), 2),
    }


def apply_elephant_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Chuyển xác suất 3 lớp thành nhãn (0, 1, 2) nhất quán với logic inference ngưỡng Class 0 = True Elephant."""
    non_ele_preds = np.argmax(probs[:, 1:], axis=1) + 1
    return np.where(probs[:, 0] >= float(threshold), 0, non_ele_preds)


def compute_ece_brier(y_bin: np.ndarray, probs_c0: np.ndarray, n_bins: int = 10):
    """Tính Expected Calibration Error (ECE) và Brier Score cho Class 0 (Elephant)."""
    y_b = np.asarray(y_bin, dtype=int)
    p = np.clip(np.asarray(probs_c0, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(y_b, p))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_b), 1)
    bin_confs, bin_accs = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (p >= b0) & (p < b1 if b1 < 1.0 else p <= b1)
        if mask.any():
            acc = float(y_b[mask].mean())
            conf = float(p[mask].mean())
            ece += (float(mask.sum()) / float(n)) * abs(acc - conf)
            bin_confs.append(conf)
            bin_accs.append(acc)
    return round(float(ece), 5), round(float(brier), 5), bin_confs, bin_accs


def compute_subgroup_metrics(y_true: np.ndarray, preds: np.ndarray, probs_c0: np.ndarray, subgroup_df: pd.DataFrame) -> dict:
    """Tính phân rã hiệu năng trên TCP-Push, TCP-Pull, UDP và Calibration (ECE, Brier)."""
    y_arr = np.asarray(y_true, dtype=int)
    pred_ele = (np.asarray(preds, dtype=int) == 0).astype(int)
    y_bin = (y_arr == 0).astype(int)
    ece, brier, b_conf, b_acc = compute_ece_brier(y_bin, probs_c0)

    if subgroup_df is None or len(subgroup_df) != len(y_arr):
        return {
            "pull_recall_pct": 0.0, "push_recall_pct": 0.0, "udp_recall_pct": 0.0,
            "sm_safe_pct": round(float((pred_ele[y_arr == 2] == 0).mean() * 100.0) if (y_arr == 2).any() else 100.0, 3),
            "ece": ece, "brier_score": brier, "bin_confs": b_conf, "bin_accs": b_acc, "subgroups": [],
        }

    proto = pd.to_numeric(subgroup_df["protocol"], errors="coerce").fillna(6).astype(int).values
    is_pull = subgroup_df["is_pull"].astype(bool).values
    masks = [
        ("TCP-Push", (proto == 6) & (~is_pull)),
        ("TCP-Pull", (proto == 6) & is_pull),
        ("UDP", (proto == 17)),
        ("All-Flows", np.ones(len(y_arr), dtype=bool)),
    ]
    sub_rows = []
    rec_map = {}
    for name, m in masks:
        m_ele = m & (y_arr == 0)
        n_tot = int(m.sum())
        n_ele = int(m_ele.sum())
        tp = int((pred_ele[m_ele] == 1).sum()) if n_ele > 0 else 0
        fp = int((pred_ele[m & (y_arr != 0)] == 1).sum()) if (m & (y_arr != 0)).any() else 0
        rec = (tp / max(n_ele, 1)) * 100.0 if n_ele > 0 else 100.0
        prec = (tp / max(tp + fp, 1)) * 100.0 if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / max(prec + rec, 1e-9)) if (prec + rec) > 0 else 0.0
        rec_map[name] = round(float(rec), 2)
        sub_rows.append({
            "subgroup": name,
            "total_flows": n_tot,
            "elephant_count": n_ele,
            "precision_pct": round(float(prec), 2),
            "recall_pct": round(float(rec), 2),
            "f1_pct": round(float(f1), 2),
        })
    sm_m = (y_arr == 2)
    sm_safe = float((pred_ele[sm_m] == 0).mean() * 100.0) if sm_m.any() else 100.0
    return {
        "pull_recall_pct": rec_map["TCP-Pull"],
        "push_recall_pct": rec_map["TCP-Push"],
        "udp_recall_pct": rec_map["UDP"],
        "sm_safe_pct": round(sm_safe, 3),
        "ece": ece,
        "brier_score": brier,
        "bin_confs": b_conf,
        "bin_accs": b_acc,
        "subgroups": sub_rows,
    }


def tune_threshold_and_record_history(
    model_name: str,
    params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight_train,
    random_state: int = 42,
    beta: float = 0.68,
    subgroup_train: pd.DataFrame = None,
    min_pull_recall: float = 0.985,
    min_sm_safe: float = 0.996,
):
    """
    1) Tách 15% validation từ X_train để ghi lịch sử hội tụ Loss/Accuracy qua từng epoch.
    2) Chạy 5-Fold Stratified Pooled OOF trên X_train để tìm 1 ngưỡng optimal_threshold_ duy nhất
       tối ưu F1 Class 0 dưới ràng buộc bảo vệ Client-Pull Recall & Small-Mice Safe (P0.4).
    """
    empty_hist = pd.DataFrame(columns=["epoch", "train_loss", "val_loss", "train_error_pct", "val_error_pct", "train_accuracy_pct", "val_accuracy_pct"])
    if len(X_train) < 60 or len(np.unique(y_train)) < 3 or np.min(np.bincount(np.asarray(y_train, dtype=int))) < 4:
        return 0.5, empty_hist

    indices = np.arange(len(X_train))
    tr_idx, val_idx = train_test_split(
        indices, test_size=0.15, stratify=y_train, random_state=random_state
    )
    X_tr = X_train.iloc[tr_idx]
    X_val = X_train.iloc[val_idx]
    y_tr = y_train.iloc[tr_idx]
    y_val = y_train.iloc[val_idx]
    y_val_bin = (y_val.to_numpy() == 0).astype(int)
    sw_tr = sample_weight_train[tr_idx] if sample_weight_train is not None else None
    sw_val = sample_weight_train[val_idx] if sample_weight_train is not None else None

    if model_name == "LightGBM":
        evals_res = {}
        val_model = lgb.LGBMClassifier(**params)
        fit_kw = {
            "eval_set": [(X_tr.copy(), y_tr.copy()), (X_val, y_val)],
            "eval_names": ["train", "val"],
            "eval_sample_weight": [
                np.ones(len(X_tr), dtype=np.float32),
                np.ones(len(X_val), dtype=np.float32),
            ],
            "eval_metric": ["multi_logloss", "multi_error"],
            "callbacks": [lgb.record_evaluation(evals_res)],
        }
        if sw_tr is not None:
            fit_kw["sample_weight"] = sw_tr
        val_model.fit(X_tr, y_tr, **fit_kw)
        tr_loss = evals_res["train"]["multi_logloss"]
        va_loss = evals_res["val"]["multi_logloss"]
        tr_err = evals_res["train"]["multi_error"]
        va_err = evals_res["val"]["multi_error"]
    else:
        xgb_p = dict(params)
        xgb_p["eval_metric"] = ["mlogloss", "merror"]
        val_model = xgb.XGBClassifier(**xgb_p)
        fit_kw = {"eval_set": [(X_tr, y_tr), (X_val, y_val)], "verbose": False}
        if sw_tr is not None:
            fit_kw["sample_weight"] = sw_tr
        val_model.fit(X_tr, y_tr, **fit_kw)
        evals_res = val_model.evals_result()
        tr_loss = evals_res["validation_0"]["mlogloss"]
        va_loss = evals_res["validation_1"]["mlogloss"]
        tr_err = evals_res["validation_0"]["merror"]
        va_err = evals_res["validation_1"]["merror"]

    epochs = list(range(1, len(tr_loss) + 1))
    df_hist = pd.DataFrame({
        "epoch": epochs,
        "train_loss": [round(float(v), 5) for v in tr_loss],
        "val_loss": [round(float(v), 5) for v in va_loss],
        "train_error_pct": [round(float(v) * 100.0, 3) for v in tr_err],
        "val_error_pct": [round(float(v) * 100.0, 3) for v in va_err],
        "train_accuracy_pct": [round((1.0 - float(v)) * 100.0, 3) for v in tr_err],
        "val_accuracy_pct": [round((1.0 - float(v)) * 100.0, 3) for v in va_err],
    })

    val_probs = val_model.predict_proba(X_val)
    if val_probs.shape[1] < 3:
        return 0.5, df_hist

    # 2. 5-Fold Stratified Pooled OOF trên X_train để hiệu chỉnh ngưỡng toàn cục có ràng buộc (P0.4)
    y_tr_np = np.asarray(y_train, dtype=int)
    oof_p0 = np.zeros(len(X_train), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    for tr_i, va_i in skf.split(X_train, y_tr_np):
        X_f_tr, X_f_va = X_train.iloc[tr_i], X_train.iloc[va_i]
        y_f_tr = y_tr_np[tr_i]
        sw_f = sample_weight_train[tr_i] if sample_weight_train is not None else None
        if model_name == "LightGBM":
            clf_f = lgb.LGBMClassifier(**params)
        else:
            xgb_pf = dict(params)
            clf_f = xgb.XGBClassifier(**xgb_pf)
        if sw_f is not None:
            clf_f.fit(X_f_tr, y_f_tr, sample_weight=sw_f)
        else:
            clf_f.fit(X_f_tr, y_f_tr)
        oof_p0[va_i] = clf_f.predict_proba(X_f_va)[:, 0]

    y_bin_all = (y_tr_np == 0).astype(int)
    has_sub = subgroup_train is not None and len(subgroup_train) == len(y_tr_np)
    pull_mask_ele = (
        (subgroup_train["is_pull"].astype(bool).values & (y_tr_np == 0))
        if has_sub else (y_tr_np == 0)
    )
    sm_mask = (y_tr_np == 2)

    best_thr, best_score = 0.5, -1.0
    found_feasible = False
    for thr in np.linspace(0.15, 0.70, 111):
        pred_bin = (oof_p0 >= thr).astype(int)
        if np.sum(pred_bin) == 0:
            continue
        pull_rec = float(pred_bin[pull_mask_ele].mean()) if pull_mask_ele.any() else 1.0
        sm_safe = float((pred_bin[sm_mask] == 0).mean()) if sm_mask.any() else 1.0
        if pull_rec >= float(min_pull_recall) and sm_safe >= float(min_sm_safe):
            score = float(f1_score(y_bin_all, pred_bin, zero_division=0))
            if not found_feasible or score > best_score:
                found_feasible = True
                best_score = score
                best_thr = float(round(thr, 3))

    if not found_feasible:
        print(
            f"[!] Cảnh báo ({model_name}): Không có ngưỡng thỏa đồng thời PullRec>={min_pull_recall:.3f} & SM>={min_sm_safe:.3f}; "
            f"fallback sang tối ưu F_beta (beta={beta}) trên Pooled OOF."
        )
        for thr in np.linspace(0.15, 0.75, 121):
            pred_bin = (oof_p0 >= thr).astype(int)
            if np.sum(pred_bin) == 0:
                continue
            score = float(fbeta_score(y_bin_all, pred_bin, beta=beta, zero_division=0))
            if score > best_score:
                best_score = score
                best_thr = float(round(thr, 3))
    return best_thr, df_hist


def plot_learning_curve(df_history: pd.DataFrame, chart_path: str, model_name: str, color_hex: str):
    """Vẽ đồ thị Learning Curve (Loss & Accuracy theo epoch) chuẩn 300 DPI cho 3-class."""
    if df_history.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    epochs = df_history["epoch"]
    axes[0].plot(epochs, df_history["train_loss"], label="Training Loss", color="#7f8c8d", lw=1.8, linestyle="--")
    axes[0].plot(epochs, df_history["val_loss"], label="Validation Loss", color=color_hex, lw=2.2)
    best_idx = int(df_history["val_loss"].idxmin())
    axes[0].scatter([epochs.iloc[best_idx]], [df_history["val_loss"].iloc[best_idx]], color="#c0392b", s=90, zorder=5,
                    label=f"Best Val (Epoch {epochs.iloc[best_idx]}: {df_history['val_loss'].iloc[best_idx]:.4f})")
    axes[0].set_title(f"Quá trình Hội tụ Hàm mất mát (Loss) — {model_name}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch / Iteration")
    axes[0].set_ylabel("Multiclass Cross-Entropy Loss")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, ls=":", alpha=0.6)

    axes[1].plot(epochs, df_history["train_accuracy_pct"], label="Train Accuracy", color="#7f8c8d", lw=1.8, linestyle="--")
    axes[1].plot(epochs, df_history["val_accuracy_pct"], label="Validation Accuracy", color=color_hex, lw=2.2)
    best_acc_idx = int(df_history["val_accuracy_pct"].idxmax())
    axes[1].scatter([epochs.iloc[best_acc_idx]], [df_history["val_accuracy_pct"].iloc[best_acc_idx]], color="#27ae60", s=90, zorder=5,
                    label=f"Max Val Acc (Epoch {epochs.iloc[best_acc_idx]}: {df_history['val_accuracy_pct'].iloc[best_acc_idx]:.2f}%)")
    axes[1].set_title(f"Độ chính xác phân loại theo Vòng lặp — {model_name}", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch / Iteration")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, ls=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_comparison_learning_curves(df_xgb: pd.DataFrame, df_lgb: pd.DataFrame, chart_path: str):
    """Vẽ đồ thị so sánh đường cong hội tụ Loss & Accuracy giữa XGBoost và LightGBM."""
    if df_xgb.empty or df_lgb.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    axes[0].plot(df_xgb["epoch"], df_xgb["val_loss"], label="XGBoost Val Loss", color="#e67e22", lw=2.2)
    axes[0].plot(df_lgb["epoch"], df_lgb["val_loss"], label="LightGBM Val Loss", color="#2980b9", lw=2.2)
    axes[0].set_title("So sánh Hội tụ Hàm mất mát (Validation Loss)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Multiclass Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, ls=":", alpha=0.6)

    axes[1].plot(df_xgb["epoch"], df_xgb["val_accuracy_pct"], label="XGBoost Val Acc", color="#e67e22", lw=2.2)
    axes[1].plot(df_lgb["epoch"], df_lgb["val_accuracy_pct"], label="LightGBM Val Acc", color="#2980b9", lw=2.2)
    axes[1].set_title("So sánh Độ chính xác Tổng quát (Validation Accuracy %)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, ls=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()


def _compute_macro_roc(y_bin: np.ndarray, probs: np.ndarray):
    """Tính đường cong Macro-ROC trung bình 3 lớp và Macro ROC-AUC."""
    fpr_dict, tpr_dict = {}, {}
    for i in range(3):
        fpr_dict[i], tpr_dict[i], _ = roc_curve(y_bin[:, i], probs[:, i])
    all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(3)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(3):
        mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
    mean_tpr /= 3.0
    return all_fpr, mean_tpr, float(auc(all_fpr, mean_tpr))


def plot_evaluation_chart(
    model_name: str,
    y_test: np.ndarray,
    probs: np.ndarray,
    cm: np.ndarray,
    feat_names: list,
    feat_importances: np.ndarray,
    thr: float,
    color_hex: str,
    output_dir: str,
):
    """Vẽ dashboard đánh giá 4 ô (ROC OvR, PR OvR, Confusion Matrix 3x3, Top-15 Features) & xuất CSV 1:1."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=300)
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    slug = model_name.lower()

    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    class_colors = ["#e74c3c", "#f39c12", "#2ecc71"]

    # 1. One-vs-Rest ROC
    ax1 = axes[0, 0]
    roc_rows = []
    for i in range(3):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        auc_v = auc(fpr, tpr)
        ax1.plot(fpr, tpr, color=class_colors[i], lw=2.0, label=f"{CLASS_NAMES[i]} (AUC={auc_v:.4f})")
        step = max(len(fpr) // 25, 1)
        for f_v, t_v in zip(fpr[::step], tpr[::step]):
            roc_rows.append({"model": model_name, "class_id": i, "class_name": CLASS_NAMES[i], "fpr": round(float(f_v), 5), "tpr": round(float(t_v), 5), "auc": round(float(auc_v), 4)})
    ax1.plot([0, 1], [0, 1], color="#7f8c8d", lw=1.2, linestyle=":")
    ax1.set_title(f"Đường cong ROC One-vs-Rest — {model_name}", fontsize=11, fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, ls=":", alpha=0.6)
    pd.DataFrame(roc_rows).to_csv(os.path.join(output_dir, f"{slug}_roc_curve_data.csv"), index=False, encoding="utf-8")

    # 2. One-vs-Rest Precision-Recall
    ax2 = axes[0, 1]
    pr_rows = []
    for i in range(3):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        ap_v = average_precision_score(y_bin[:, i], probs[:, i])
        ax2.plot(rec, prec, color=class_colors[i], lw=2.0, label=f"{CLASS_NAMES[i]} (AP={ap_v:.4f})")
        step = max(len(rec) // 25, 1)
        for r_v, p_v in zip(rec[::step], prec[::step]):
            pr_rows.append({"model": model_name, "class_id": i, "class_name": CLASS_NAMES[i], "recall": round(float(r_v), 5), "precision": round(float(p_v), 5), "pr_auc": round(float(ap_v), 4)})
    ax2.set_title(f"Đường cong Precision-Recall One-vs-Rest — {model_name}", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(True, ls=":", alpha=0.6)
    pd.DataFrame(pr_rows).to_csv(os.path.join(output_dir, f"{slug}_pr_curve_data.csv"), index=False, encoding="utf-8")

    # 3. 3x3 Confusion Matrix
    ax3 = axes[1, 0]
    cm_rows, annot_cm = _build_cm_rows_and_annot(cm)
    sns.heatmap(
        cm, annot=annot_cm, fmt="", cmap="Blues" if slug == "lightgbm" else "Oranges", ax=ax3, cbar=False,
        annot_kws={"fontsize": 9.5}, xticklabels=CLASS_SHORT_LABELS, yticklabels=CLASS_SHORT_LABELS,
    )
    ax3.set_title(f"Ma trận Nhầm lẫn 3x3 — {model_name} (thr={thr})", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Nhãn Thực tế (Ground-Truth)")
    ax3.set_xlabel("Nhãn Dự đoán (Predicted)")
    pd.DataFrame(cm_rows).to_csv(os.path.join(output_dir, f"{slug}_confusion_matrix_data.csv"), index=False, encoding="utf-8")

    # 4. Feature Importance (hiển thị toàn bộ đặc trưng trên cả biểu đồ và CSV)
    ax4 = axes[1, 1]
    imp_pct = (feat_importances / max(float(feat_importances.sum()), 1e-12)) * 100.0
    sorted_idx = np.argsort(imp_pct)[::-1]
    top_idx = sorted_idx
    y_pos = np.arange(len(top_idx))
    ax4.barh(y_pos, imp_pct[top_idx], color=color_hex, alpha=0.88)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([feat_names[i] for i in top_idx], fontsize=9.5 if len(top_idx) <= 15 else 7.8)
    ax4.invert_yaxis()
    ax4.set_xlabel("Tỷ trọng Đóng góp (%)")
    ax4.set_title(f"Độ quan trọng Toàn bộ {len(top_idx)} Đặc trưng — {model_name}", fontsize=11, fontweight="bold")
    ax4.grid(True, axis="x", ls=":", alpha=0.6)

    fi_rows = [
        {"feature_name": feat_names[i], "importance_weight_norm": round(float(imp_pct[i] / 100.0), 6), "importance_percentage": round(float(imp_pct[i]), 2)}
        for i in sorted_idx
    ]
    pd.DataFrame(fi_rows).to_csv(os.path.join(output_dir, f"{slug}_feature_importance.csv"), index=False, encoding="utf-8")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{slug}_evaluation_chart.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_comparison_dashboard(
    y_test: np.ndarray,
    lgb_probs: np.ndarray,
    xgb_probs: np.ndarray,
    lgb_cm: np.ndarray,
    xgb_cm: np.ndarray,
    lgb_imp: np.ndarray,
    xgb_imp: np.ndarray,
    feat_names: list,
    output_dir: str,
):
    """Vẽ Dashboard 4 ô đối chuẩn trực tiếp XGBoost vs LightGBM & xuất các CSV so sánh 1:1."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    y_bin = label_binarize(y_test, classes=[0, 1, 2])

    # 1. Macro ROC Comparison
    ax1 = axes[0, 0]
    roc_comp_rows = []
    macro_aucs = {}
    for name, probs, color, ls in [("XGBoost", xgb_probs, "#e67e22", "-"), ("LightGBM", lgb_probs, "#2980b9", "--")]:
        all_fpr, mean_tpr, m_auc = _compute_macro_roc(y_bin, probs)
        macro_aucs[name] = round(m_auc, 4)
        ax1.plot(all_fpr, mean_tpr, color=color, lw=2.2, linestyle=ls, label=f"{name} (Macro ROC-AUC = {m_auc:.4f})")
        step = max(len(all_fpr) // 25, 1)
        for f_v, t_v in zip(all_fpr[::step], mean_tpr[::step]):
            roc_comp_rows.append({"model": name, "macro_fpr": round(float(f_v), 5), "macro_tpr": round(float(t_v), 5), "macro_auc": round(float(m_auc), 4)})
    ax1.plot([0, 1], [0, 1], color="#7f8c8d", lw=1.2, linestyle=":")
    ax1.set_title("So sánh Đường cong Macro-ROC (XGBoost vs LightGBM)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right")
    ax1.grid(True, ls=":", alpha=0.6)
    pd.DataFrame(roc_comp_rows).to_csv(os.path.join(output_dir, "roc_comparison_data.csv"), index=False, encoding="utf-8")

    # 2. Elephant PR-AUC Comparison
    ax2 = axes[0, 1]
    pr_comp_rows = []
    pr_aucs = {}
    for name, probs, color, ls in [("XGBoost", xgb_probs, "#e67e22", "-"), ("LightGBM", lgb_probs, "#2980b9", "--")]:
        pr_v, rc_v, _ = precision_recall_curve(y_bin[:, 0], probs[:, 0])
        ap_v = float(average_precision_score(y_bin[:, 0], probs[:, 0]))
        pr_aucs[name] = round(ap_v, 4)
        ax2.plot(rc_v, pr_v, color=color, lw=2.2, linestyle=ls, label=f"{name} (Elephant PR-AUC = {ap_v:.4f})")
        step = max(len(rc_v) // 25, 1)
        for r_item, p_item in zip(rc_v[::step], pr_v[::step]):
            pr_comp_rows.append({"model": name, "elephant_recall": round(float(r_item), 5), "elephant_precision": round(float(p_item), 5), "pr_auc": round(ap_v, 4)})
    ax2.set_title("Đối chuẩn Precision-Recall Luồng Voi (Class 0: True Elephant)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Elephant Recall")
    ax2.set_ylabel("Elephant Precision")
    ax2.legend(loc="lower left")
    ax2.grid(True, ls=":", alpha=0.6)
    pd.DataFrame(pr_comp_rows).to_csv(os.path.join(output_dir, "pr_comparison_data.csv"), index=False, encoding="utf-8")

    # 3. Per-class Recall Comparison
    ax3 = axes[1, 0]
    xgb_recalls = [xgb_cm[i, i] / max(np.sum(xgb_cm[i]), 1) * 100.0 for i in range(3)]
    lgb_recalls = [lgb_cm[i, i] / max(np.sum(lgb_cm[i]), 1) * 100.0 for i in range(3)]
    x_pos = np.arange(len(CLASS_SHORT_LABELS))
    w = 0.35
    ax3.bar(x_pos - w / 2, xgb_recalls, width=w, label="XGBoost", color="#e67e22", alpha=0.88)
    ax3.bar(x_pos + w / 2, lgb_recalls, width=w, label="LightGBM", color="#2980b9", alpha=0.88)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(CLASS_SHORT_LABELS, fontsize=9.5)
    ax3.set_ylabel("Độ thu hồi Recall (%)")
    ax3.set_title("So sánh Độ thu hồi từng Phân tầng (Class 0, 1, 2)", fontsize=11, fontweight="bold")
    ax3.set_ylim(0, 110)
    ax3.legend()
    ax3.grid(True, axis="y", ls=":", alpha=0.6)
    cm_comp_rows = [
        {
            "class_name": CLASS_NAMES[i],
            "xgboost_recall_pct": round(float(xgb_recalls[i]), 2),
            "lightgbm_recall_pct": round(float(lgb_recalls[i]), 2),
            "xgboost_correct_flows": int(xgb_cm[i, i]),
            "lightgbm_correct_flows": int(lgb_cm[i, i]),
            "total_actual_flows": int(np.sum(lgb_cm[i])),
        }
        for i in range(3)
    ]
    pd.DataFrame(cm_comp_rows).to_csv(os.path.join(output_dir, "confusion_matrix_comparison.csv"), index=False, encoding="utf-8")

    # 4. Full Feature Importance Comparison
    ax4 = axes[1, 1]
    xgb_imp_pct = (xgb_imp / max(float(xgb_imp.sum()), 1e-12)) * 100.0
    lgb_imp_pct = (lgb_imp / max(float(lgb_imp.sum()), 1e-12)) * 100.0
    sort_idx = np.argsort((xgb_imp_pct + lgb_imp_pct) / 2.0)[::-1]
    top_idx = sort_idx
    y_pos = np.arange(len(top_idx))
    ax4.barh(y_pos - w / 2, xgb_imp_pct[top_idx], height=w, label="XGBoost (Gain %)", color="#e67e22", alpha=0.88)
    ax4.barh(y_pos + w / 2, lgb_imp_pct[top_idx], height=w, label="LightGBM (Gain %)", color="#2980b9", alpha=0.88)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([feat_names[i] for i in top_idx], fontsize=9.5 if len(top_idx) <= 15 else 7.8)
    ax4.invert_yaxis()
    ax4.set_xlabel("Tỷ trọng đóng góp (%)")
    ax4.set_title(f"So sánh Độ quan trọng Toàn bộ {len(top_idx)} Đặc trưng (Gain %)", fontsize=11, fontweight="bold")
    ax4.legend(loc="lower right")
    ax4.grid(True, axis="x", ls=":", alpha=0.6)
    fi_comp_rows = [
        {"feature_name": feat_names[i], "xgboost_gain_pct": round(float(xgb_imp_pct[i]), 2), "lightgbm_gain_pct": round(float(lgb_imp_pct[i]), 2)}
        for i in sort_idx
    ]
    pd.DataFrame(fi_comp_rows).to_csv(os.path.join(output_dir, "feature_importance_comparison.csv"), index=False, encoding="utf-8")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_dashboard.png"), dpi=300, bbox_inches="tight")
    plt.close()
    return macro_aucs, pr_aucs


def tune_elephant_threshold(
    estimator_cls,
    params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight_train,
    random_state: int = 42,
    beta: float = 0.68,
) -> float:
    """Wrapper giữ tương thích ngược nếu được import bên ngoài."""
    name = "LightGBM" if "LGBM" in estimator_cls.__name__ else "XGBoost"
    thr, _ = tune_threshold_and_record_history(name, params, X_train, y_train, sample_weight_train, random_state, beta)
    return thr


def _build_cm_rows_and_annot(cm: np.ndarray):
    """Tạo bảng CSV hàng-cột và nhãn text (count + %) cho ma trận nhầm lẫn 3x3."""
    rows = []
    annot = np.empty_like(cm, dtype=object)
    for r in range(3):
        r_sum = max(int(np.sum(cm[r])), 1)
        for c in range(3):
            cnt = int(cm[r, c])
            pct = (cnt / r_sum) * 100.0
            pct_str = f"{pct:.3f}%" if pct < 0.01 and cnt > 0 else f"{pct:.2f}%"
            annot[r, c] = f"{cnt:,} ({pct_str})"
            rows.append({
                "actual_class": CLASS_NAMES[r],
                "predicted_class": CLASS_NAMES[c],
                "count": cnt,
                "percentage_within_actual": round(float(pct), 2),
            })
    return rows, annot


def _elephant_metrics_from_cm(cm: np.ndarray) -> dict:
    """Tính TP, FP và Precision/Recall/F1 cho lớp Elephant (Class 0)."""
    fp_med = int(cm[1, 0])
    fp_mice = int(cm[2, 0])
    fp_total = fp_mice + fp_med
    tp = int(cm[0, 0])
    fn = int(cm[0, 1]) + int(cm[0, 2])
    prec = (tp / max(tp + fp_total, 1)) * 100.0
    rec = (tp / max(tp + fn, 1)) * 100.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "fp_mice": fp_mice,
        "fp_med": fp_med,
        "fp_total": fp_total,
        "tp": tp,
        "fn": fn,
        "precision_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "f1_pct": round(f1, 2),
    }


def _save_pickle(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện 3-Tier Traffic Flow Classifier (Dual-Scale / Golden-8)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Đường dẫn tới early_8ms_labeled_dataset.csv")
    parser.add_argument("--param-file", default=DEFAULT_PARAM_FILE, help="File JSON cấu hình tham số phân tầng 3 lớp")
    parser.add_argument("--feature-set", default=None, help="Ghi đè feature_set (vd: dual_scale, golden_8)")
    parser.add_argument("--balance-strategy", default=None, help="Ghi đè balance_strategy (vd: cost_sensitive, none)")
    parser.add_argument("--n-estimators", type=int, default=None, help="Ghi đè số vòng boosting n_estimators")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Thư mục xuất kết quả CSV & biểu đồ")
    parser.add_argument("--no-save-best", action="store_true", help="Không ghi đè best_classifier.pkl trong models/")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    param_bundle = load_classifier_parameters(args.param_file)
    with open(args.param_file, "r", encoding="utf-8") as f:
        raw_param_cfg = json.load(f)
    data_cfg = raw_param_cfg.get("data_preprocessing", {})

    feature_set = args.feature_set or data_cfg.get("feature_set", "dual_scale")
    balance_strategy = args.balance_strategy or data_cfg.get("balance_strategy", "cost_sensitive")
    test_size = float(data_cfg.get("test_size", 0.2))
    random_state = int(data_cfg.get("random_state", 42))
    tier = data_cfg.get("classification_tier", "3class")
    beta = float(data_cfg.get("beta", 0.68))
    min_pull_recall = float(data_cfg.get("min_pull_recall", 0.985))
    min_sm_safe = float(data_cfg.get("min_sm_safe", 0.996))

    print("\n" + "=" * 85)
    print(f" HUẤN LUYỆN & ĐỐI CHUẨN MÔ HÌNH 3 PHÂN TẦNG ({raw_param_cfg.get('parameter_set_id', 'TIERED_3CLASS')})")
    print("=" * 85)
    print(f" - Dataset         : {args.dataset}")
    print(f" - Feature Set     : {feature_set} | Balance: {balance_strategy} | Tier: {tier}")

    # 1. Nạp dữ liệu 3 phân tầng + metadata phân nhóm (không đưa vào X)
    print("[*] Đang nạp dữ liệu và phân tầng nhãn 3 lớp (0: True Elephant, 1: Medium/Microburst, 2: Small Mice)...")
    prep = load_and_preprocess_dataset(
        dataset_path=args.dataset,
        test_size=test_size,
        random_state=random_state,
        balance_strategy=balance_strategy,
        feature_set=feature_set,
        classification_tier=tier,
        return_subgroups=True,
    )
    X_train, X_test = prep["X_train"], prep["X_test"]
    y_train, y_test = prep["y_train"], prep["y_test"]
    subgroup_train = prep.get("subgroup_train")
    subgroup_test = prep.get("subgroup_test")
    sample_weight_train = prep.get("sample_weight_train")
    feature_cols = prep.get("feature_cols", list(X_train.columns))

    print(f" - Số đặc trưng nạp: {len(feature_cols)} cột")
    print(f" - Tổng số luồng Train: {len(X_train):,}")
    print(f" - Tổng số luồng Test : {len(X_test):,}")
    print(f" - Phân phối Train    : Class 0={int((y_train==0).sum()):,}, Class 1={int((y_train==1).sum()):,}, Class 2={int((y_train==2).sum()):,}")
    print(f" - Phân phối Test     : Class 0={int((y_test==0).sum()):,}, Class 1={int((y_test==1).sum()):,}, Class 2={int((y_test==2).sum()):,}")

    meta = prep.get("metadata", {})
    param_id = raw_param_cfg.get("parameter_set_id", "TIERED_3CLASS")
    applied_dest = os.path.join(args.output_dir, "applied_parameters.json")
    if not os.path.exists(applied_dest):
        try:
            shutil.copyfile(args.param_file, applied_dest)
        except Exception:
            pass

    lgb_params = dict(param_bundle["lightgbm_params"])
    xgb_params = dict(param_bundle["xgboost_params"])

    # Xóa scale_pos_weight vì chỉ dùng cho binary
    for p in (lgb_params, xgb_params):
        p.pop("scale_pos_weight", None)
        p["num_class"] = 3
        if args.n_estimators is not None:
            p["n_estimators"] = int(args.n_estimators)

    lgb_params["objective"] = "multiclass"
    lgb_params["importance_type"] = "gain"
    xgb_params["objective"] = "multi:softprob"
    fit_kwargs = {"sample_weight": sample_weight_train} if sample_weight_train is not None else {}

    # 2. Huấn luyện LightGBM Multiclass + ghi lịch sử epoch & tinh chỉnh ngưỡng trên Pooled OOF
    print("\n[*] Đang huấn luyện mô hình LightGBM Multiclass & tìm ngưỡng Elephant Pooled OOF tối ưu...")
    lgb_thresh, df_lgb_hist = tune_threshold_and_record_history(
        "LightGBM", lgb_params, X_train, y_train, sample_weight_train,
        random_state=random_state, beta=beta, subgroup_train=subgroup_train,
        min_pull_recall=min_pull_recall, min_sm_safe=min_sm_safe,
    )
    if not df_lgb_hist.empty:
        df_lgb_hist.to_csv(os.path.join(args.output_dir, "lightgbm_training_history.csv"), index=False, encoding="utf-8")
        plot_learning_curve(df_lgb_hist, os.path.join(args.output_dir, "lightgbm_learning_curve.png"), "LightGBM", "#2980b9")

    lgb_clf = lgb.LGBMClassifier(**lgb_params)
    t0_lgb = time.time()
    lgb_clf.fit(X_train, y_train, **fit_kwargs)
    t_lgb = time.time() - t0_lgb
    lgb_clf.optimal_threshold_ = lgb_thresh
    lgb_clf.elephant_class_id_ = 0
    lgb_clf.feature_set_name_ = feature_set
    print(f"[+] LightGBM hoàn thành huấn luyện trong {t_lgb:.2f}s (optimal_threshold_={lgb_thresh})")

    # 3. Huấn luyện XGBoost Multiclass + ghi lịch sử epoch & tinh chỉnh ngưỡng trên Pooled OOF
    print("\n[*] Đang huấn luyện mô hình XGBoost Multiclass & tìm ngưỡng Elephant Pooled OOF tối ưu...")
    xgb_thresh, df_xgb_hist = tune_threshold_and_record_history(
        "XGBoost", xgb_params, X_train, y_train, sample_weight_train,
        random_state=random_state, beta=beta, subgroup_train=subgroup_train,
        min_pull_recall=min_pull_recall, min_sm_safe=min_sm_safe,
    )
    if not df_xgb_hist.empty:
        df_xgb_hist.to_csv(os.path.join(args.output_dir, "xgboost_training_history.csv"), index=False, encoding="utf-8")
        plot_learning_curve(df_xgb_hist, os.path.join(args.output_dir, "xgboost_learning_curve.png"), "XGBoost", "#e67e22")

    if not df_xgb_hist.empty and not df_lgb_hist.empty:
        plot_comparison_learning_curves(
            df_xgb_hist, df_lgb_hist, os.path.join(args.output_dir, "comparison_learning_curves.png")
        )

    xgb_clf = xgb.XGBClassifier(**xgb_params)
    t0_xgb = time.time()
    xgb_clf.fit(X_train, y_train, **fit_kwargs)
    t_xgb = time.time() - t0_xgb
    xgb_clf.optimal_threshold_ = xgb_thresh
    xgb_clf.elephant_class_id_ = 0
    xgb_clf.feature_set_name_ = feature_set
    print(f"[+] XGBoost hoàn thành huấn luyện trong {t_xgb:.2f}s (optimal_threshold_={xgb_thresh})")

    # 4. Đánh giá trên tập Test theo đúng ngưỡng suy luận thực tế
    y_test_arr = y_test.values if hasattr(y_test, "values") else np.asarray(y_test)
    lgb_probs = lgb_clf.predict_proba(X_test)
    xgb_probs = xgb_clf.predict_proba(X_test)
    lgb_preds = apply_elephant_threshold(lgb_probs, lgb_thresh)
    xgb_preds = apply_elephant_threshold(xgb_probs, xgb_thresh)

    # So sánh FP tại ngưỡng mặc định 0.50 để tính tỷ lệ giảm FP (%)
    lgb_cm_050 = confusion_matrix(y_test_arr, apply_elephant_threshold(lgb_probs, 0.50), labels=[0, 1, 2])
    xgb_cm_050 = confusion_matrix(y_test_arr, apply_elephant_threshold(xgb_probs, 0.50), labels=[0, 1, 2])
    lgb_fp_050 = int(lgb_cm_050[1, 0] + lgb_cm_050[2, 0])
    xgb_fp_050 = int(xgb_cm_050[1, 0] + xgb_cm_050[2, 0])

    lgb_cm = confusion_matrix(y_test_arr, lgb_preds, labels=[0, 1, 2])
    xgb_cm = confusion_matrix(y_test_arr, xgb_preds, labels=[0, 1, 2])

    lgb_rep = classification_report(y_test_arr, lgb_preds, labels=[0, 1, 2], output_dict=True, zero_division=0)
    xgb_rep = classification_report(y_test_arr, xgb_preds, labels=[0, 1, 2], output_dict=True, zero_division=0)

    lgb_lat = measure_latency_multiclass(lgb_clf, X_test, 2000)
    xgb_lat = measure_latency_multiclass(xgb_clf, X_test, 2000)

    lgb_ele = _elephant_metrics_from_cm(lgb_cm)
    xgb_ele = _elephant_metrics_from_cm(xgb_cm)

    best_name, best_clf, best_ele, best_lat = (
        ("LightGBM", lgb_clf, lgb_ele, lgb_lat)
        if (lgb_ele["f1_pct"], -lgb_lat["mean_us"]) >= (xgb_ele["f1_pct"], -xgb_lat["mean_us"])
        else ("XGBoost", xgb_clf, xgb_ele, xgb_lat)
    )

    # 5. Lưu mô hình Pickle (cả tên chuẩn profile lẫn tên tiered_3class)
    lgb_model_path = os.path.join(args.output_dir, "lightgbm_model.pkl")
    xgb_model_path = os.path.join(args.output_dir, "xgboost_model.pkl")
    _save_pickle(lgb_clf, lgb_model_path)
    _save_pickle(xgb_clf, xgb_model_path)
    _save_pickle(best_clf, os.path.join(args.output_dir, "best_classifier.pkl"))
    _save_pickle(lgb_clf, os.path.join(args.output_dir, "tiered_3class_lightgbm.pkl"))
    _save_pickle(xgb_clf, os.path.join(args.output_dir, "tiered_3class_xgboost.pkl"))
    _save_pickle(best_clf, os.path.join(args.output_dir, "tiered_3class_best.pkl"))
    _save_pickle(lgb_clf, os.path.join(MODELS_DIR, "tiered_3class_lightgbm.pkl"))
    _save_pickle(xgb_clf, os.path.join(MODELS_DIR, "tiered_3class_xgboost.pkl"))
    if not args.no_save_best:
        _save_pickle(best_clf, os.path.join(MODELS_DIR, "best_classifier.pkl"))
        print(f"[+] Đã cập nhật models/best_classifier.pkl -> {best_name} (Elephant F1={best_ele['f1_pct']}%)")

    lgb_size_kb = round(os.path.getsize(lgb_model_path) / 1024.0, 2)
    xgb_size_kb = round(os.path.getsize(xgb_model_path) / 1024.0, 2)

    lgb_train_res = {
        "model_name": "LightGBM",
        "parameter_set_id": param_id,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_duration_sec": round(t_lgb, 4),
        "model_size_kb": lgb_size_kb,
        "total_epochs": int(len(df_lgb_hist)),
        "hyperparameters": lgb_params,
        "dataset_metadata": meta,
    }
    xgb_train_res = {
        "model_name": "XGBoost",
        "parameter_set_id": param_id,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_duration_sec": round(t_xgb, 4),
        "model_size_kb": xgb_size_kb,
        "total_epochs": int(len(df_xgb_hist)),
        "hyperparameters": xgb_params,
        "dataset_metadata": meta,
    }
    with open(os.path.join(args.output_dir, "lightgbm_train_result.json"), "w", encoding="utf-8") as f:
        json.dump(lgb_train_res, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output_dir, "xgboost_train_result.json"), "w", encoding="utf-8") as f:
        json.dump(xgb_train_res, f, indent=2, ensure_ascii=False)

    # 6. Xuất biểu đồ Evaluation 4 ô từng model + Comparison Dashboard + Ma trận 3x3
    lgb_imp = lgb_clf.feature_importances_.astype(float)
    xgb_imp = xgb_clf.feature_importances_.astype(float)
    plot_evaluation_chart("LightGBM", y_test_arr, lgb_probs, lgb_cm, feature_cols, lgb_imp, lgb_thresh, "#2980b9", args.output_dir)
    plot_evaluation_chart("XGBoost", y_test_arr, xgb_probs, xgb_cm, feature_cols, xgb_imp, xgb_thresh, "#e67e22", args.output_dir)
    macro_aucs, pr_aucs = plot_comparison_dashboard(
        y_test_arr, lgb_probs, xgb_probs, lgb_cm, xgb_cm, lgb_imp, xgb_imp, feature_cols, args.output_dir
    )

    lgb_cm_rows, annot_lgb = _build_cm_rows_and_annot(lgb_cm)
    xgb_cm_rows, annot_xgb = _build_cm_rows_and_annot(xgb_cm)
    pd.DataFrame(lgb_cm_rows).to_csv(os.path.join(args.output_dir, "lightgbm_confusion_matrix_3x3.csv"), index=False, encoding="utf-8")
    pd.DataFrame(xgb_cm_rows).to_csv(os.path.join(args.output_dir, "xgboost_confusion_matrix_3x3.csv"), index=False, encoding="utf-8")

    # 7. Xuất CSV Báo cáo chi tiết từng lớp & Feature Importance
    rep_rows = []
    for c_idx, c_name in enumerate(CLASS_NAMES):
        c_str = str(c_idx)
        rep_rows.append({
            "class_id": c_idx,
            "class_name": c_name,
            "lgb_precision_pct": round(float(lgb_rep[c_str]["precision"]) * 100.0, 2),
            "lgb_recall_pct": round(float(lgb_rep[c_str]["recall"]) * 100.0, 2),
            "lgb_f1_pct": round(float(lgb_rep[c_str]["f1-score"]) * 100.0, 2),
            "lgb_support": int(lgb_rep[c_str]["support"]),
            "xgb_precision_pct": round(float(xgb_rep[c_str]["precision"]) * 100.0, 2),
            "xgb_recall_pct": round(float(xgb_rep[c_str]["recall"]) * 100.0, 2),
            "xgb_f1_pct": round(float(xgb_rep[c_str]["f1-score"]) * 100.0, 2),
            "xgb_support": int(xgb_rep[c_str]["support"]),
        })
    pd.DataFrame(rep_rows).to_csv(os.path.join(args.output_dir, "tiered_3class_classification_report.csv"), index=False, encoding="utf-8")

    if hasattr(best_clf, "feature_importances_"):
        imp_arr = np.asarray(best_clf.feature_importances_, dtype=float)
        imp_norm = imp_arr / max(float(imp_arr.sum()), 1e-12)
        fi_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": [float(v) for v in imp_norm],
        }).sort_values("importance", ascending=False)
        fi_df.to_csv(os.path.join(args.output_dir, "tiered_3class_feature_importance.csv"), index=False, encoding="utf-8")

    # 8. Xuất CSV Benchmark Độ trễ & Latency Profile từng model
    pd.DataFrame([lgb_lat]).to_csv(os.path.join(args.output_dir, "lightgbm_latency_profile.csv"), index=False, encoding="utf-8")
    pd.DataFrame([xgb_lat]).to_csv(os.path.join(args.output_dir, "xgboost_latency_profile.csv"), index=False, encoding="utf-8")
    lat_rows = [
        {"metric": m, "XGBoost_us": xgb_lat[m], "LightGBM_us": lgb_lat[m], "diff_us": round(float(lgb_lat[m] - xgb_lat[m]), 2), "faster_model": "LightGBM" if lgb_lat[m] <= xgb_lat[m] else "XGBoost"}
        for m in ["mean_us", "std_us", "min_us", "max_us", "p50_us", "p90_us", "p95_us", "p99_us", "c_api_mean_us", "c_api_p95_us", "c_api_p99_us"]
    ]
    pd.DataFrame(lat_rows).to_csv(os.path.join(args.output_dir, "inference_latency_benchmark.csv"), index=False, encoding="utf-8")

    # 8b. Xuất comparison_summary.csv, *_evaluation_result.json và evaluation_summary_report.md khớp chuẩn run_pipeline.py
    lgb_acc = round(float(accuracy_score(y_test_arr, lgb_preds)) * 100.0, 2)
    xgb_acc = round(float(accuracy_score(y_test_arr, xgb_preds)) * 100.0, 2)
    lgb_macro_p = round(float(lgb_rep["macro avg"]["precision"]) * 100.0, 2)
    xgb_macro_p = round(float(xgb_rep["macro avg"]["precision"]) * 100.0, 2)
    lgb_macro_r = round(float(lgb_rep["macro avg"]["recall"]) * 100.0, 2)
    xgb_macro_r = round(float(xgb_rep["macro avg"]["recall"]) * 100.0, 2)
    lgb_macro_f1 = round(float(lgb_rep["macro avg"]["f1-score"]) * 100.0, 2)
    xgb_macro_f1 = round(float(xgb_rep["macro avg"]["f1-score"]) * 100.0, 2)
    lgb_weighted_f1 = round(float(lgb_rep["weighted avg"]["f1-score"]) * 100.0, 2)
    xgb_weighted_f1 = round(float(xgb_rep["weighted avg"]["f1-score"]) * 100.0, 2)
    lgb_bal_acc = round(float(balanced_accuracy_score(y_test_arr, lgb_preds)) * 100.0, 2)
    xgb_bal_acc = round(float(balanced_accuracy_score(y_test_arr, xgb_preds)) * 100.0, 2)
    lgb_mice_prec = round(float(lgb_rep["2"]["precision"]) * 100.0, 2)
    xgb_mice_prec = round(float(xgb_rep["2"]["precision"]) * 100.0, 2)
    lgb_fp_red = round((lgb_fp_050 - lgb_ele["fp_total"]) / max(lgb_fp_050, 1) * 100.0, 2)
    xgb_fp_red = round((xgb_fp_050 - xgb_ele["fp_total"]) / max(xgb_fp_050, 1) * 100.0, 2)

    lgb_sub = compute_subgroup_metrics(y_test_arr, lgb_preds, lgb_probs[:, 0], subgroup_test)
    xgb_sub = compute_subgroup_metrics(y_test_arr, xgb_preds, xgb_probs[:, 0], subgroup_test)

    sub_csv_rows = []
    for m_lbl, s_res in [("LightGBM", lgb_sub), ("XGBoost", xgb_sub)]:
        for sr in s_res["subgroups"]:
            sub_csv_rows.append({"model": m_lbl, **sr, "ece": s_res["ece"], "brier_score": s_res["brier_score"]})
    if sub_csv_rows:
        pd.DataFrame(sub_csv_rows).to_csv(
            os.path.join(args.output_dir, "subgroup_calibration_report.csv"), index=False, encoding="utf-8"
        )

    # Biểu đồ Calibration + Subgroup Recall (TCP-Push / TCP-Pull / UDP)
    fig_cs, (ax_cal, ax_sub) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)
    ax_cal.plot([0, 1], [0, 1], "k--", lw=1.2, label="Hiệu chuẩn Lý tưởng")
    if lgb_sub["bin_confs"]:
        ax_cal.plot(lgb_sub["bin_confs"], lgb_sub["bin_accs"], marker="o", lw=2.0, color="#2980b9",
                    label=f"LightGBM (ECE={lgb_sub['ece']:.4f}, Brier={lgb_sub['brier_score']:.4f})")
    if xgb_sub["bin_confs"]:
        ax_cal.plot(xgb_sub["bin_confs"], xgb_sub["bin_accs"], marker="s", lw=2.0, color="#e67e22",
                    label=f"XGBoost (ECE={xgb_sub['ece']:.4f}, Brier={xgb_sub['brier_score']:.4f})")
    ax_cal.set_title("Độ Hiệu chuẩn Xác suất Class 0 (Reliability Diagram)", fontsize=11, fontweight="bold")
    ax_cal.set_xlabel("Xác suất dự đoán trung bình P(Elephant)")
    ax_cal.set_ylabel("Tỷ lệ Elephant thực tế")
    ax_cal.legend(fontsize=8.5)
    ax_cal.grid(alpha=0.25)

    sub_names = ["TCP-Push", "TCP-Pull", "UDP"]
    x_s = np.arange(len(sub_names))
    lgb_recs = [lgb_sub["push_recall_pct"], lgb_sub["pull_recall_pct"], lgb_sub["udp_recall_pct"]]
    xgb_recs = [xgb_sub["push_recall_pct"], xgb_sub["pull_recall_pct"], xgb_sub["udp_recall_pct"]]
    ax_sub.bar(x_s - 0.18, lgb_recs, width=0.35, color="#2980b9", label="LightGBM")
    ax_sub.bar(x_s + 0.18, xgb_recs, width=0.35, color="#e67e22", label="XGBoost")
    ax_sub.axhline(98.5, color="#27ae60", ls="--", lw=1.1, label="Mục tiêu Pull Recall (98.5%)")
    ax_sub.set_xticks(x_s)
    ax_sub.set_xticklabels(sub_names, fontweight="bold")
    ax_sub.set_ylim(max(0.0, min(lgb_recs + xgb_recs) - 5.0), 101.0)
    ax_sub.set_ylabel("Elephant Recall (%)")
    ax_sub.set_title("Phân rã Recall theo Giao thức & Chiều Lưu lượng", fontsize=11, fontweight="bold")
    ax_sub.legend(fontsize=8.5)
    ax_sub.grid(axis="y", alpha=0.25)
    fig_cs.tight_layout()
    fig_cs.savefig(os.path.join(args.output_dir, "calibration_and_subgroup_audit.png"), dpi=300, bbox_inches="tight")
    plt.close(fig_cs)

    for m_name, fname, m_roc, m_pr, m_ele, m_mice_p, m_acc, m_mf1, m_bal, m_thr, m_fp_r, m_lat, m_sz, m_dur, m_sub in [
        ("LightGBM", "lightgbm_evaluation_result.json", macro_aucs["LightGBM"], pr_aucs["LightGBM"], lgb_ele, lgb_mice_prec, lgb_acc, lgb_macro_f1, lgb_bal_acc, lgb_thresh, lgb_fp_red, lgb_lat, lgb_size_kb, t_lgb, lgb_sub),
        ("XGBoost", "xgboost_evaluation_result.json", macro_aucs["XGBoost"], pr_aucs["XGBoost"], xgb_ele, xgb_mice_prec, xgb_acc, xgb_macro_f1, xgb_bal_acc, xgb_thresh, xgb_fp_red, xgb_lat, xgb_size_kb, t_xgb, xgb_sub),
    ]:
        eval_payload = {
            "model_name": m_name,
            "parameter_set_id": param_id,
            "classification_tier": tier,
            "feature_set": feature_set,
            "num_features": len(feature_cols),
            "optimal_threshold": m_thr,
            "roc_auc": m_roc,
            "pr_auc": m_pr,
            "accuracy_pct": m_acc,
            "elephant_recall_pct": m_ele["recall_pct"],
            "elephant_precision_pct": m_ele["precision_pct"],
            "elephant_f1_pct": m_ele["f1_pct"],
            "pull_recall_pct": m_sub["pull_recall_pct"],
            "push_recall_pct": m_sub["push_recall_pct"],
            "udp_recall_pct": m_sub["udp_recall_pct"],
            "sm_safe_pct": m_sub["sm_safe_pct"],
            "ece": m_sub["ece"],
            "brier_score": m_sub["brier_score"],
            "mice_precision_pct": m_mice_p,
            "macro_f1_pct": m_mf1,
            "balanced_accuracy_pct": m_bal,
            "fp_reduction_pct": m_fp_r,
            "latency_us": m_lat,
            "model_size_kb": m_sz,
            "train_duration_sec": round(m_dur, 4),
        }
        with open(os.path.join(args.output_dir, fname), "w", encoding="utf-8") as f:
            json.dump(eval_payload, f, indent=2, ensure_ascii=False)

    comp_sum_rows = [
        {"metric": "ROC-AUC Score", "XGBoost": macro_aucs["XGBoost"], "LightGBM": macro_aucs["LightGBM"], "winner": "LightGBM" if macro_aucs["LightGBM"] >= macro_aucs["XGBoost"] else "XGBoost"},
        {"metric": "PR-AUC (Average Precision)", "XGBoost": pr_aucs["XGBoost"], "LightGBM": pr_aucs["LightGBM"], "winner": "LightGBM" if pr_aucs["LightGBM"] >= pr_aucs["XGBoost"] else "XGBoost"},
        {"metric": "Elephant Recall (%)", "XGBoost": xgb_ele["recall_pct"], "LightGBM": lgb_ele["recall_pct"], "winner": "LightGBM" if lgb_ele["recall_pct"] >= xgb_ele["recall_pct"] else "XGBoost"},
        {"metric": "TCP-Pull Recall (%)", "XGBoost": xgb_sub["pull_recall_pct"], "LightGBM": lgb_sub["pull_recall_pct"], "winner": "LightGBM" if lgb_sub["pull_recall_pct"] >= xgb_sub["pull_recall_pct"] else "XGBoost"},
        {"metric": "TCP-Push Recall (%)", "XGBoost": xgb_sub["push_recall_pct"], "LightGBM": lgb_sub["push_recall_pct"], "winner": "LightGBM" if lgb_sub["push_recall_pct"] >= xgb_sub["push_recall_pct"] else "XGBoost"},
        {"metric": "UDP Recall (%)", "XGBoost": xgb_sub["udp_recall_pct"], "LightGBM": lgb_sub["udp_recall_pct"], "winner": "LightGBM" if lgb_sub["udp_recall_pct"] >= xgb_sub["udp_recall_pct"] else "XGBoost"},
        {"metric": "Calibration ECE", "XGBoost": xgb_sub["ece"], "LightGBM": lgb_sub["ece"], "winner": "LightGBM" if lgb_sub["ece"] <= xgb_sub["ece"] else "XGBoost"},
        {"metric": "Calibration Brier Score", "XGBoost": xgb_sub["brier_score"], "LightGBM": lgb_sub["brier_score"], "winner": "LightGBM" if lgb_sub["brier_score"] <= xgb_sub["brier_score"] else "XGBoost"},
        {"metric": "Mice Precision (%)", "XGBoost": xgb_mice_prec, "LightGBM": lgb_mice_prec, "winner": "LightGBM" if lgb_mice_prec >= xgb_mice_prec else "XGBoost"},
        {"metric": "Elephant Precision (%)", "XGBoost": xgb_ele["precision_pct"], "LightGBM": lgb_ele["precision_pct"], "winner": "LightGBM" if lgb_ele["precision_pct"] >= xgb_ele["precision_pct"] else "XGBoost"},
        {"metric": "Elephant F1-Score (%)", "XGBoost": xgb_ele["f1_pct"], "LightGBM": lgb_ele["f1_pct"], "winner": "LightGBM" if lgb_ele["f1_pct"] >= xgb_ele["f1_pct"] else "XGBoost"},
        {"metric": "Ngưỡng Quyết định Tối ưu (tau*)", "XGBoost": xgb_thresh, "LightGBM": lgb_thresh, "winner": "Hòa (Tự thích nghi)"},
        {"metric": "Tỷ lệ giảm False Positives (%)", "XGBoost": xgb_fp_red, "LightGBM": lgb_fp_red, "winner": "LightGBM" if lgb_fp_red >= xgb_fp_red else "XGBoost"},
        {"metric": "Overall Accuracy (%)", "XGBoost": xgb_acc, "LightGBM": lgb_acc, "winner": "LightGBM" if lgb_acc >= xgb_acc else "XGBoost"},
        {"metric": "Balanced Accuracy (%)", "XGBoost": xgb_bal_acc, "LightGBM": lgb_bal_acc, "winner": "LightGBM" if lgb_bal_acc >= xgb_bal_acc else "XGBoost"},
        {"metric": "Macro Precision (%)", "XGBoost": xgb_macro_p, "LightGBM": lgb_macro_p, "winner": "LightGBM" if lgb_macro_p >= xgb_macro_p else "XGBoost"},
        {"metric": "Macro Recall (%)", "XGBoost": xgb_macro_r, "LightGBM": lgb_macro_r, "winner": "LightGBM" if lgb_macro_r >= xgb_macro_r else "XGBoost"},
        {"metric": "Macro F1-Score (%)", "XGBoost": xgb_macro_f1, "LightGBM": lgb_macro_f1, "winner": "LightGBM" if lgb_macro_f1 >= xgb_macro_f1 else "XGBoost"},
        {"metric": "Weighted F1-Score (%)", "XGBoost": xgb_weighted_f1, "LightGBM": lgb_weighted_f1, "winner": "LightGBM" if lgb_weighted_f1 >= xgb_weighted_f1 else "XGBoost"},
        {"metric": "Train Duration (sec)", "XGBoost": round(t_xgb, 4), "LightGBM": round(t_lgb, 4), "winner": "LightGBM" if t_lgb <= t_xgb else "XGBoost"},
        {"metric": "Mean Inference Latency (us)", "XGBoost": xgb_lat["mean_us"], "LightGBM": lgb_lat["mean_us"], "winner": "LightGBM" if lgb_lat["mean_us"] <= xgb_lat["mean_us"] else "XGBoost"},
        {"metric": "Std Inference Latency (us)", "XGBoost": xgb_lat["std_us"], "LightGBM": lgb_lat["std_us"], "winner": "LightGBM" if lgb_lat["std_us"] <= xgb_lat["std_us"] else "XGBoost"},
        {"metric": "Min Inference Latency (us)", "XGBoost": xgb_lat["min_us"], "LightGBM": lgb_lat["min_us"], "winner": "LightGBM" if lgb_lat["min_us"] <= xgb_lat["min_us"] else "XGBoost"},
        {"metric": "Max Inference Latency (us)", "XGBoost": xgb_lat["max_us"], "LightGBM": lgb_lat["max_us"], "winner": "LightGBM" if lgb_lat["max_us"] <= xgb_lat["max_us"] else "XGBoost"},
        {"metric": "P50 Inference Latency (us)", "XGBoost": xgb_lat["p50_us"], "LightGBM": lgb_lat["p50_us"], "winner": "LightGBM" if lgb_lat["p50_us"] <= xgb_lat["p50_us"] else "XGBoost"},
        {"metric": "P90 Inference Latency (us)", "XGBoost": xgb_lat["p90_us"], "LightGBM": lgb_lat["p90_us"], "winner": "LightGBM" if lgb_lat["p90_us"] <= xgb_lat["p90_us"] else "XGBoost"},
        {"metric": "P95 Inference Latency (us)", "XGBoost": xgb_lat["p95_us"], "LightGBM": lgb_lat["p95_us"], "winner": "LightGBM" if lgb_lat["p95_us"] <= xgb_lat["p95_us"] else "XGBoost"},
        {"metric": "P99 Inference Latency (us)", "XGBoost": xgb_lat["p99_us"], "LightGBM": lgb_lat["p99_us"], "winner": "LightGBM" if lgb_lat["p99_us"] <= xgb_lat["p99_us"] else "XGBoost"},
        {"metric": "Model File Size (KB)", "XGBoost": xgb_size_kb, "LightGBM": lgb_size_kb, "winner": "XGBoost" if xgb_size_kb <= lgb_size_kb else "LightGBM"},
    ]
    pd.DataFrame(comp_sum_rows).to_csv(os.path.join(args.output_dir, "comparison_summary.csv"), index=False, encoding="utf-8")

    xgb_metrics_bundle = extract_metrics_bundle(
        cm=xgb_cm,
        rep_dict=xgb_rep,
        accuracy_pct=xgb_acc,
        balanced_accuracy_pct=xgb_bal_acc,
        threshold=xgb_thresh,
        class_indices=[0, 1, 2],
        class_labels=CLASS_SHORT_LABELS,
    )
    lgb_metrics_bundle = extract_metrics_bundle(
        cm=lgb_cm,
        rep_dict=lgb_rep,
        accuracy_pct=lgb_acc,
        balanced_accuracy_pct=lgb_bal_acc,
        threshold=lgb_thresh,
        class_indices=[0, 1, 2],
        class_labels=CLASS_SHORT_LABELS,
    )
    cm_and_cls_md = export_confusion_and_classification_summary(
        output_dir=args.output_dir,
        param_id=param_id,
        xgb_bundle=xgb_metrics_bundle,
        lgb_bundle=lgb_metrics_bundle,
        class_labels=CLASS_SHORT_LABELS,
        section_index_start=2,
    )

    eval_md = f"""# BÁO CÁO ĐÁNH GIÁ & ĐỐI CHUẨN MÔ HÌNH 3 PHÂN TẦNG ({param_id})

- **Thời gian đánh giá:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`
- **Tập dữ liệu nguồn:** `{args.dataset}`
- **Thư mục lưu kết quả:** `{args.output_dir}`
- **Bộ đặc trưng:** `{feature_set}` (`{len(feature_cols)}` cột)
- **Mô hình tối ưu trong profile:** **{best_name}** (`Elephant Precision={best_ele['precision_pct']:.2f}%`, `Recall={best_ele['recall_pct']:.2f}%`, `F1={best_ele['f1_pct']:.2f}%`, `Latency={best_lat['mean_us']} µs`)

## 1. Bảng Đối Chuẩn Tổng Quan

| Chỉ số | XGBoost | LightGBM |
| :--- | :---: | :---: |
| Macro ROC-AUC | {macro_aucs['XGBoost']:.4f} | {macro_aucs['LightGBM']:.4f} |
| Elephant PR-AUC | {pr_aucs['XGBoost']:.4f} | {pr_aucs['LightGBM']:.4f} |
| Elephant Precision (%) | {xgb_ele['precision_pct']:.2f}% | {lgb_ele['precision_pct']:.2f}% |
| Elephant Recall (%) | {xgb_ele['recall_pct']:.2f}% | {lgb_ele['recall_pct']:.2f}% |
| TCP-Pull Recall (%) | {xgb_sub['pull_recall_pct']:.2f}% | {lgb_sub['pull_recall_pct']:.2f}% |
| TCP-Push Recall (%) | {xgb_sub['push_recall_pct']:.2f}% | {lgb_sub['push_recall_pct']:.2f}% |
| UDP Recall (%) | {xgb_sub['udp_recall_pct']:.2f}% | {lgb_sub['udp_recall_pct']:.2f}% |
| Elephant F1-Score (%) | {xgb_ele['f1_pct']:.2f}% | {lgb_ele['f1_pct']:.2f}% |
| Calibration ECE / Brier | {xgb_sub['ece']:.4f} / {xgb_sub['brier_score']:.4f} | {lgb_sub['ece']:.4f} / {lgb_sub['brier_score']:.4f} |
| Small Mice (Class 2) Precision (%) | {xgb_mice_prec:.2f}% | {lgb_mice_prec:.2f}% |
| Overall Accuracy (%) | {xgb_acc:.2f}% | {lgb_acc:.2f}% |
| Balanced Accuracy (%) | {xgb_bal_acc:.2f}% | {lgb_bal_acc:.2f}% |
| Macro F1-Score (%) | {xgb_macro_f1:.2f}% | {lgb_macro_f1:.2f}% |
| Weighted F1-Score (%) | {xgb_weighted_f1:.2f}% | {lgb_weighted_f1:.2f}% |
| Ngưỡng Tối ưu (tau*) | {xgb_thresh} | {lgb_thresh} |
| Mean Inference Latency (µs) | {xgb_lat['mean_us']} µs | {lgb_lat['mean_us']} µs |

{cm_and_cls_md}"""
    with open(os.path.join(args.output_dir, "evaluation_summary_report.md"), "w", encoding="utf-8") as f:
        f.write(eval_md)

    # 9. Xuất CSV Đối chuẩn Trực tiếp 3-Class vs 2-Class Binary cũ
    comp_3c_vs_binary = [
        {"metric": "Cơ chế phân loại", "Binary_2Class_Model": "Nhị phân 2 lớp (Mice/Elephant)", "Tiered_3Class_Model": f"3 Phân tầng ({best_name}, thr={best_clf.optimal_threshold_})", "Ghi chú": "Triệt tiêu vùng xám"},
        {"metric": "Số lượng đặc trưng", "Binary_2Class_Model": "8 (Golden Top 8)", "Tiered_3Class_Model": f"{len(feature_cols)} ({feature_set})", "Ghi chú": "Dual-Scale 8ms+23ms" if feature_set == "dual_scale" else feature_set},
        {"metric": "Báo nhầm Chuột nhỏ thành Voi (FP Class 2 -> 0)", "Binary_2Class_Model": "1,794 luồng", "Tiered_3Class_Model": f"{best_ele['fp_mice']:,} luồng", "Ghi chú": "Giảm triệt để"},
        {"metric": "Báo nhầm Microburst/Medium thành Voi (FP Class 1 -> 0)", "Binary_2Class_Model": "Bị gộp chung vào FP 14.6%", "Tiered_3Class_Model": f"{best_ele['fp_med']:,} luồng", "Ghi chú": "Cách ly an toàn"},
        {"metric": "Tổng số ca báo nhầm thành Voi (Total FP)", "Binary_2Class_Model": "1,794 luồng", "Tiered_3Class_Model": f"{best_ele['fp_total']:,} luồng", "Ghi chú": f"Cắt giảm {round((1794 - best_ele['fp_total'])/1794*100, 2)}% FP!"},
        {"metric": "Độ chính xác bắt Voi (Elephant Precision %)", "Binary_2Class_Model": "57.21%", "Tiered_3Class_Model": f"{best_ele['precision_pct']:.2f}%", "Ghi chú": f"Chênh lệch {round(best_ele['precision_pct'] - 57.21, 2):+.2f}%"},
        {"metric": "Độ thu hồi luồng Voi thực thụ (Elephant Recall %)", "Binary_2Class_Model": "99.35%", "Tiered_3Class_Model": f"{best_ele['recall_pct']:.2f}%", "Ghi chú": f"F1 Voi = {best_ele['f1_pct']:.2f}%"},
        {"metric": "Độ trễ suy luận trung bình (Mean Latency µs)", "Binary_2Class_Model": "1,961.47 µs", "Tiered_3Class_Model": f"{best_lat['mean_us']} µs", "Ghi chú": "Real-time < 4ms"},
    ]
    pd.DataFrame(comp_3c_vs_binary).to_csv(os.path.join(args.output_dir, "3class_vs_binary_comparison.csv"), index=False, encoding="utf-8")

    # 10. Vẽ biểu đồ ma trận nhầm lẫn 3x3 song song (XGBoost vs LightGBM)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    sns.heatmap(
        lgb_cm, annot=annot_lgb, fmt="", cmap="Blues", ax=axes[0], cbar=False,
        annot_kws={"fontsize": 10}, xticklabels=CLASS_SHORT_LABELS, yticklabels=CLASS_SHORT_LABELS,
    )
    axes[0].set_title(f"Ma trận Nhầm lẫn 3x3 — LightGBM (thr={lgb_thresh})", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Nhãn Thực tế (Ground-Truth)")
    axes[0].set_xlabel("Nhãn Dự đoán (Predicted)")

    sns.heatmap(
        xgb_cm, annot=annot_xgb, fmt="", cmap="Oranges", ax=axes[1], cbar=False,
        annot_kws={"fontsize": 10}, xticklabels=CLASS_SHORT_LABELS, yticklabels=CLASS_SHORT_LABELS,
    )
    axes[1].set_title(f"Ma trận Nhầm lẫn 3x3 — XGBoost (thr={xgb_thresh})", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Nhãn Thực tế (Ground-Truth)")
    axes[1].set_xlabel("Nhãn Dự đoán (Predicted)")

    plt.tight_layout()
    chart_path = os.path.join(args.output_dir, "confusion_matrix_3x3_chart.png")
    plt.savefig(chart_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("\n--- BẢNG ĐỐI CHUẨN 3-CLASS VS BINARY 2-CLASS ---")
    df_comp_view = pd.DataFrame(comp_3c_vs_binary)
    print(df_comp_view.to_string(index=False))
    print(f"\n[OK] Đã hoàn tất huấn luyện và xuất đầy đủ biểu đồ/CSV 3 phân tầng vào: {args.output_dir}")


if __name__ == "__main__":
    main()
