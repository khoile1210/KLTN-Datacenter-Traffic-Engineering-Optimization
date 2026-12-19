#!/usr/bin/env python3
"""
Tên file: xai_feature_selection.py (P0.4)
Mô tả   : Quy trình Lựa chọn Đặc trưng theo Explainable AI (XAI 6 Bước) & Kiểm định Cross-Load cho Classifier 3-Class:
          1. Phân cụm đa cộng tuyến Spearman (|rho| >= 0.92, d <= 0.08).
          2. 5-Fold OOF TreeSHAP chính xác cho Class 0 (Elephant) + phân nhóm TCP-Push / TCP-Pull / UDP.
          3. Individual & Grouped Permutation Feature Importance (PFI, 5 folds x 8 repeats) bắt Collinearity Masking.
          4. Kiểm định thống kê BorutaSHAP (20 vòng vs Shadow Max, binomial test p < 0.01).
          5. Kiểm định Cross-Load & Temporal-Block Stability cho `tail_dur` (khối 15s chống rò rỉ Eventlet cùng giây).
          6. Đường cong Pareto SHAP-RFE + Quy tắc Breiman 1-SE -> TỰ ĐỘNG xác định số chiều k từ dữ liệu
             và xuất ra 3 Profile JSON + registry `parameters/xai_selected_profiles.json` để train đối chứng qua run_pipeline.py.
"""
import argparse
from datetime import datetime
import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml_engine.classifier.preprocess import (
    DUAL_SCALE_FEATURE_COLS,
    DUAL_SCALE_TELEMETRY_NUMERIC_COLS,
    extract_features_from_dataframe,
)

DEFAULT_DATASET = os.path.join(REPO_ROOT, "results", "2026-12-03_14-48", "early_8ms_labeled_dataset.csv")
PARAMS_DIR = os.path.join(BASE_DIR, "parameters")

ALL_CANDIDATE_FEATURES = [
    "dur", "sbytes", "dbytes", "Spkts", "Dpkts",
    "Sload", "Dload", "smeansz", "dmeansz", "pkt_rate", "byte_rate", "protocol",
    *DUAL_SCALE_TELEMETRY_NUMERIC_COLS,
    "Ratio", "full_pkt_ratio", "ack_efficiency", "pkt_ratio",
    "accel_byte_ratio", "accel_pkt_ratio", "psh_ratio",
    "tot_obs_bytes", "tot_obs_pkts", "tail_vs_early_ratio",
]

LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "boosting_type": "gbdt",
    "n_estimators": 210,
    "learning_rate": 0.04,
    "num_leaves": 24,
    "max_depth": 5,
    "min_child_samples": 35,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def make_3class_labels(df: pd.DataFrame) -> np.ndarray:
    max_b = np.maximum(
        pd.to_numeric(df["final_sbytes"], errors="coerce").fillna(0).values,
        pd.to_numeric(df["final_dbytes"], errors="coerce").fillna(0).values,
    )
    dur = pd.to_numeric(df["final_dur"], errors="coerce").fillna(0).values
    y = np.full(len(df), 2, dtype=np.int32)
    c1 = (max_b >= 16384) & ((max_b < 65536) | (dur <= 0.020))
    c0 = (max_b >= 65536) & (dur > 0.020)
    y[c1] = 1
    y[c0] = 0
    return y


def extract_class0_shap(model: lgb.LGBMClassifier, X_df: pd.DataFrame) -> np.ndarray:
    contrib = model.booster_.predict(X_df.values, pred_contrib=True)
    n_feat = X_df.shape[1]
    if contrib.ndim == 2 and contrib.shape[1] == 3 * (n_feat + 1):
        return contrib[:, :n_feat].astype(np.float64)
    raise ValueError(f"Unexpected pred_contrib shape: {contrib.shape}")


def compute_ece(y_true_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true_bin), 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (probs >= b0) & (probs < b1 if b1 < 1.0 else probs <= b1)
        if mask.any():
            acc = float(y_true_bin[mask].mean())
            conf = float(probs[mask].mean())
            ece += (float(mask.sum()) / float(n)) * abs(acc - conf)
    return float(ece)


def tune_tau_constrained(
    y_true: np.ndarray,
    p0: np.ndarray,
    is_pull: np.ndarray,
    min_pull_rec: float = 0.985,
    min_sm_safe: float = 0.996,
):
    y_bin = (y_true == 0).astype(int)
    pull_ele = is_pull & (y_true == 0)
    sm_m = (y_true == 2)

    best_tau, best_f1 = 0.5, -1.0
    found_feasible = False
    for tau in np.linspace(0.15, 0.70, 111):
        pred = (p0 >= tau).astype(int)
        if pred.sum() == 0:
            continue
        pull_rec = float(pred[pull_ele].mean()) if pull_ele.any() else 1.0
        sm_safe = float((pred[sm_m] == 0).mean()) if sm_m.any() else 1.0
        if pull_rec >= min_pull_rec and sm_safe >= min_sm_safe:
            f1 = float(f1_score(y_bin, pred, zero_division=0))
            if not found_feasible or f1 > best_f1:
                found_feasible = True
                best_f1 = f1
                best_tau = float(tau)
    if found_feasible:
        return round(best_tau, 3), round(best_f1, 5), True

    best_tau, best_f1 = 0.5, -1.0
    for tau in np.linspace(0.15, 0.70, 111):
        pred = (p0 >= tau).astype(int)
        f1 = float(f1_score(y_bin, pred, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
    return round(best_tau, 3), round(best_f1, 5), False


def run_tail_dur_cross_load_audit(
    df_raw: pd.DataFrame,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    idx_tr: np.ndarray,
    base_features: list,
    chart_dir: str,
) -> dict:
    """Kiểm định Cross-Load & Temporal-Block Stability (khối 15s) cho `tail_dur`."""
    epochs = pd.to_numeric(
        df_raw["start_time_epoch"] if "start_time_epoch" in df_raw.columns else np.arange(len(df_raw)),
        errors="coerce",
    ).fillna(0.0).values[idx_tr]
    t_min = float(np.min(epochs))
    block_ids = np.floor((epochs - t_min) / 15.0).astype(int)
    tot_b = (
        pd.to_numeric(df_raw["final_sbytes"], errors="coerce").fillna(0).values[idx_tr]
        + pd.to_numeric(df_raw["final_dbytes"], errors="coerce").fillna(0).values[idx_tr]
    )

    uniq_blocks = sorted(np.unique(block_ids).tolist())
    block_stats = []
    for b in uniq_blocks:
        m = block_ids == b
        if m.sum() >= 5:
            block_stats.append((b, int(m.sum()), float(tot_b[m].sum() / 15.0)))
    block_stats.sort(key=lambda x: x[0])

    # Mật độ tải theo block
    dens_map = {b: cnt / 15.0 for b, cnt, _ in block_stats}
    row_dens = np.array([dens_map.get(int(b), 0.0) for b in block_ids])
    td_vals = X_tr["tail_dur"].values if "tail_dur" in X_tr.columns else np.zeros(len(X_tr))
    sp_corr, sp_pval = spearmanr(td_vals, row_dens)

    # Phân tầng blocks: Temporal 75%->25%, Load Shift Low 40%->High 40%, High 40%->Low 40%
    n_blk = len(block_stats)
    cut_t = int(round(0.75 * n_blk))
    temp_tr_b = {b for b, _, _ in block_stats[:cut_t]}
    temp_ev_b = {b for b, _, _ in block_stats[cut_t:]}

    by_load = sorted(block_stats, key=lambda x: x[1])
    cut_lo = max(1, int(round(0.40 * n_blk)))
    cut_hi = max(1, int(round(0.40 * n_blk)))
    low_b = {b for b, _, _ in by_load[:cut_lo]}
    high_b = {b for b, _, _ in by_load[-cut_hi:]}

    splits = [
        ("Temporal (75%->25%)", np.isin(block_ids, list(temp_tr_b)), np.isin(block_ids, list(temp_ev_b))),
        ("Load Shift (Low->High)", np.isin(block_ids, list(low_b)), np.isin(block_ids, list(high_b))),
        ("Load Shift (High->Low)", np.isin(block_ids, list(high_b)), np.isin(block_ids, list(low_b))),
    ]

    feats_no = [f for f in base_features if f != "tail_dur"]
    feats_with = feats_no + (["tail_dur"] if "tail_dur" in X_tr.columns else [])

    rows = []
    for name, m_tr, m_ev in splits:
        if not m_tr.any() or not m_ev.any():
            continue
        rec = {"split": name, "n_train": int(m_tr.sum()), "n_eval": int(m_ev.sum())}
        y_ev_bin = (y_tr[m_ev] == 0).astype(int)
        for tag, f_list in [("no_tail_dur", feats_no), ("with_tail_dur", feats_with)]:
            clf = lgb.LGBMClassifier(**LGB_PARAMS)
            clf.fit(X_tr.iloc[m_tr][f_list], y_tr[m_tr])
            p0 = clf.predict_proba(X_tr.iloc[m_ev][f_list])[:, 0]
            prauc = float(average_precision_score(y_ev_bin, p0))
            best_f1 = max(float(f1_score(y_ev_bin, (p0 >= t).astype(int), zero_division=0)) for t in np.linspace(0.20, 0.55, 36))
            ece = compute_ece(y_ev_bin, p0)
            brier = float(brier_score_loss(y_ev_bin, p0))
            rec[f"{tag}_prauc"] = round(prauc, 5)
            rec[f"{tag}_f1"] = round(best_f1, 5)
            rec[f"{tag}_ece"] = round(ece, 5)
            rec[f"{tag}_brier"] = round(brier, 5)
        rec["delta_prauc"] = round(rec["with_tail_dur_prauc"] - rec["no_tail_dur_prauc"], 5)
        rec["delta_f1"] = round(rec["with_tail_dur_f1"] - rec["no_tail_dur_f1"], 5)
        rec["delta_ece"] = round(rec["with_tail_dur_ece"] - rec["no_tail_dur_ece"], 5)
        rows.append(rec)

    # Pre-registered gate: giữ tail_dur nếu Temporal PR-AUC tăng >= +0.002 VÀ F1/ECE không xấu quá 0.002 cả 2 chiều Low<->High
    keep_td = False
    if len(rows) == 3:
        t_row, lh_row, hl_row = rows[0], rows[1], rows[2]
        if (
            t_row["delta_prauc"] >= 0.002
            and lh_row["delta_f1"] >= -0.002 and lh_row["delta_ece"] <= 0.002
            and hl_row["delta_f1"] >= -0.002 and hl_row["delta_ece"] <= 0.002
        ):
            keep_td = True

    # Vẽ biểu đồ xai_05_tail_dur_cross_load_audit.png
    if rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
        lbls = [r["split"] for r in rows]
        x = np.arange(len(lbls))
        d_pr = [r["delta_prauc"] * 100.0 for r in rows]
        d_f1 = [r["delta_f1"] * 100.0 for r in rows]
        d_ece = [r["delta_ece"] * 100.0 for r in rows]
        w = 0.25
        ax1.bar(x - w, d_pr, width=w, color="#2980b9", label="ΔPR-AUC (%)")
        ax1.bar(x, d_f1, width=w, color="#27ae60", label="ΔF1 (%)")
        ax1.bar(x + w, d_ece, width=w, color="#e74c3c", label="ΔECE (%, <0 tốt)")
        ax1.axhline(0.0, color="#222222", lw=0.9)
        ax1.axhline(0.2, color="#2980b9", ls="--", lw=1.0, alpha=0.7, label="Ngưỡng Temporal +0.20%")
        ax1.set_xticks(x)
        ax1.set_xticklabels(lbls, fontsize=9)
        ax1.set_ylabel("Chênh lệch (With tail_dur − Without tail_dur, %)")
        ax1.set_title("Cross-Load & Temporal-Block Audit cho `tail_dur` (Khối 15s)", fontsize=11, fontweight="bold")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25)

        b_dens = [cnt / 15.0 for _, cnt, _ in block_stats]
        b_td_med = [float(np.median(td_vals[block_ids == b])) * 1000.0 for b, _, _ in block_stats]
        ax2.scatter(b_dens, b_td_med, alpha=0.65, color="#8e44ad", s=32)
        ax2.set_xlabel("Mật độ tải Block (flows/sec)")
        ax2.set_ylabel("Trung vị `tail_dur` mỗi block (ms)")
        ax2.set_title(f"Spearman(`tail_dur`, Load) = {float(sp_corr):+.4f} → {'GIỮ' if keep_td else 'LOẠI'}", fontsize=11, fontweight="bold")
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(chart_dir, "xai_05_tail_dur_cross_load_audit.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    return {
        "block_sec": 15,
        "num_blocks": n_blk,
        "spearman_tail_dur_vs_load_density": round(float(sp_corr), 5),
        "spearman_pval": round(float(sp_pval), 6),
        "pre_registered_keep_tail_dur": bool(keep_td),
        "rows": rows,
    }


def plot_composite_score_ranking(
    records_df: pd.DataFrame,
    k_cut: int,
    chart_dir: str,
    guards_added=None,
    keep_tail_dur: bool = False,
) -> str:
    """Vẽ biểu đồ xai_06_composite_score_ranking.png thể hiện công thức composite_score,
    phân rã các thành phần phạt (Boruta / Đa cộng tuyến cụm / Confounder) và mốc cắt 1-SE (k*)."""
    os.makedirs(chart_dir, exist_ok=True)
    df = records_df.copy()
    df["composite_score"] = pd.to_numeric(df["composite_score"], errors="coerce")
    df["is_cluster_rep"] = df["is_cluster_rep"].astype(str).str.lower().isin(["true", "1", "yes"])
    df = df.sort_values("composite_score", ascending=True).reset_index(drop=True)
    guards_set = set(guards_added or [])

    # Tách chính xác các thành phần cộng dồn của composite_score
    pen_boruta = df["boruta_status"].map({"Confirmed": 0.0, "Tentative": 40.0, "Rejected": 200.0}).fillna(0.0).values
    pen_cluster = np.where(df["is_cluster_rep"].values, 0.0, 12.0)
    is_confounder = (df["feature"].values == "tail_dur") & (not keep_tail_dur)
    pen_confounder = np.where(is_confounder, 300.0, 0.0)
    base_rank = np.clip(df["composite_score"].values - pen_boruta - pen_cluster - pen_confounder, 0.0, None)

    df["base_rank"] = base_rank
    df["pen_boruta"] = pen_boruta
    df["pen_cluster"] = pen_cluster
    df["pen_confounder"] = pen_confounder
    df["is_confounder"] = is_confounder

    # Tập ứng viên sạch (Confirmed + Tentative trừ confounder), hoặc ít nhất Top-(k_cut+2)
    clean_mask = df["boruta_status"].isin(["Confirmed", "Tentative"]) & (~df["is_confounder"])
    n_zoom = max(int(clean_mask.sum()), min(len(df), k_cut + 2))
    df_zoom = df.iloc[:n_zoom].copy()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.2, 8.8), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # --- Panel Trái: Zoom-in phân rã composite_score cho nhóm Ứng viên Sạch ---
    y_z = np.arange(len(df_zoom))[::-1]
    h_z = 0.66
    base_colors = [
        "#2ca02c" if st == "Confirmed" else "#3498db"
        for st in df_zoom["boruta_status"].values
    ]
    ax1.barh(y_z, df_zoom["base_rank"].values, height=h_z, color=base_colors, alpha=0.88, edgecolor="#222222", lw=0.4)
    ax1.barh(
        y_z,
        df_zoom["pen_boruta"].values,
        left=df_zoom["base_rank"].values,
        height=h_z,
        color="#f39c12",
        alpha=0.82,
        edgecolor="#222222",
        lw=0.4,
        label="Phạt Boruta Tentative (+40)",
    )
    ax1.barh(
        y_z,
        df_zoom["pen_cluster"].values,
        left=df_zoom["base_rank"].values + df_zoom["pen_boruta"].values,
        height=h_z,
        color="#e74c3c",
        alpha=0.88,
        hatch="///",
        edgecolor="#7b241c",
        lw=0.6,
        label="Phạt Đa cộng tuyến Cụm (+12, phụ)",
    )

    # Legend proxy cho 2 màu Base Rank
    from matplotlib.patches import Patch
    handles_l = [
        Patch(facecolor="#2ca02c", edgecolor="#222222", alpha=0.88, label="Hạng gốc — Confirmed (+0)"),
        Patch(facecolor="#3498db", edgecolor="#222222", alpha=0.88, label="Hạng gốc — Tentative"),
        Patch(facecolor="#f39c12", edgecolor="#222222", alpha=0.82, label="Phạt Boruta Tentative (+40)"),
        Patch(facecolor="#e74c3c", edgecolor="#7b241c", alpha=0.88, hatch="///", label="Phạt Cụm trùng lặp (+12, d ≤ 0.08)"),
    ]

    z_labels = [f"#{i + 1:02d}  {row['feature']}" for i, (_, row) in enumerate(df_zoom.iterrows())]
    ax1.set_yticks(y_z)
    ax1.set_yticklabels(z_labels, fontsize=9.2)
    for tick_idx, tick_lbl in enumerate(ax1.get_yticklabels()):
        if tick_idx >= k_cut:
            tick_lbl.set_color("#b03a2e")
            tick_lbl.set_fontweight("bold")
        elif df_zoom.iloc[tick_idx]["boruta_status"] == "Confirmed":
            tick_lbl.set_fontweight("bold")

    max_z = float(df_zoom["composite_score"].max()) if len(df_zoom) else 80.0
    for i, (_, row) in enumerate(df_zoom.iterrows()):
        y_pos = y_z[i]
        cid = int(row["cluster_id"])
        tag = f"{row['composite_score']:.1f}  [C{cid}" + (", phụ +12]" if not row["is_cluster_rep"] else "]")
        ax1.text(
            row["composite_score"] + max_z * 0.015,
            y_pos,
            tag,
            va="center",
            ha="left",
            fontsize=8.3,
            color="#b03a2e" if i >= k_cut else "#1b2631",
            fontweight="bold" if i >= k_cut or i == k_cut - 1 else "normal",
        )

    if 0 < k_cut < len(df_zoom):
        cut_y = (y_z[k_cut - 1] + y_z[k_cut]) / 2.0
        ax1.axhline(cut_y, color="#8e44ad", ls="--", lw=2.0, zorder=5)
        ax1.axhspan(-0.55, cut_y, color="#fadbd8", alpha=0.25, zorder=0)
        dropped_cids = sorted({int(c) for c in df_zoom.iloc[k_cut:]["cluster_id"].values})
        cid_str = ", ".join(f"C{c}" for c in dropped_cids)
        ax1.text(
            max_z * 1.60,
            cut_y + 0.14,
            f"▲ GIỮ ({k_cut}f — Profile 1-SE)",
            ha="right",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1e8449",
        )
        ax1.text(
            max_z * 1.60,
            cut_y - 0.14,
            f"▼ CẮT BỎ (phụ {cid_str})" if cid_str else "▼ CẮT BỎ",
            ha="right",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color="#922b21",
        )

    ax1.set_xlim(0, max_z * 1.63)
    ax1.set_ylim(-0.6, len(df_zoom) - 0.35)
    ax1.set_xlabel("Điểm tổng hợp composite_score (Thấp = Hạng cao / Tốt hơn)", fontsize=9.8, fontweight="bold")
    ax1.set_title(
        f"Phân rã Composite Score — Nhóm Ứng viên Sạch (Top-{len(df_zoom)})\n"
        f"Tách rõ lý do cắt tại k* = {k_cut}",
        fontsize=11.0,
        fontweight="bold",
    )
    ax1.grid(axis="x", alpha=0.28)
    ax1.legend(handles=handles_l, loc="upper right", fontsize=8.1, framealpha=0.96)

    # --- Panel Phải: Toàn cảnh phân tầng toàn bộ 43 đặc trưng ---
    y_all = np.arange(len(df))[::-1]
    all_colors = []
    for i, (_, row) in enumerate(df.iterrows()):
        if row["is_confounder"]:
            all_colors.append("#6c3483")
        elif row["boruta_status"] == "Confirmed":
            all_colors.append("#2ca02c")
        elif row["boruta_status"] == "Tentative":
            all_colors.append("#f39c12" if i < k_cut else "#e67e22")
        else:
            all_colors.append("#2e86c1" if row["feature"] in guards_set else "#d62728")

    bars_all = ax2.barh(y_all, df["composite_score"].values, height=0.72, color=all_colors, alpha=0.85, edgecolor="#222222", lw=0.3)
    for i, (_, row) in enumerate(df.iterrows()):
        if row["boruta_status"] == "Tentative" and i >= k_cut and not row["is_confounder"]:
            bars_all[i].set_hatch("///")
            bars_all[i].set_edgecolor("#7b241c")

    all_labels = []
    for i, (_, row) in enumerate(df.iterrows()):
        suffix = " ★" if row["feature"] in guards_set else (" [Confounder]" if row["is_confounder"] else "")
        all_labels.append(f"#{i + 1:02d} {row['feature']}{suffix}")
    ax2.set_yticks(y_all)
    ax2.set_yticklabels(all_labels, fontsize=7.2)
    for i, tick_lbl in enumerate(ax2.get_yticklabels()):
        feat = df.iloc[i]["feature"]
        if feat in guards_set:
            tick_lbl.set_color("#1b4f72")
            tick_lbl.set_fontweight("bold")
        elif df.iloc[i]["is_confounder"]:
            tick_lbl.set_color("#6c3483")
            tick_lbl.set_fontweight("bold")

    max_all = float(df["composite_score"].max()) if len(df) else 350.0
    for i, (_, row) in enumerate(df.iterrows()):
        if i < n_zoom or row["feature"] in guards_set or row["is_confounder"] or i in (n_zoom, len(df) - 2):
            ax2.text(
                row["composite_score"] + max_all * 0.012,
                y_all[i],
                f"{row['composite_score']:.1f}",
                va="center",
                ha="left",
                fontsize=7.0,
                color="#222222",
            )

    if 0 < k_cut < len(df):
        cut_y2 = (y_all[k_cut - 1] + y_all[k_cut]) / 2.0
        ax2.axhline(cut_y2, color="#8e44ad", ls="--", lw=1.6, zorder=5)

    handles_r = [
        Patch(facecolor="#2ca02c", alpha=0.85, label=f"Confirmed (Phạt +0)"),
        Patch(facecolor="#f39c12", alpha=0.85, label=f"Tentative giữ trong {k_cut}f (+40)"),
        Patch(facecolor="#e67e22", edgecolor="#7b241c", hatch="///", alpha=0.85, label="Tentative bị cắt (+40, cụm +12)"),
        Patch(facecolor="#2e86c1", alpha=0.85, label="★ Directional Guard (14f / 15f)"),
        Patch(facecolor="#d62728", alpha=0.85, label="Rejected Boruta (+200)"),
        Patch(facecolor="#6c3483", alpha=0.85, label="Confounder tail_dur (+300)"),
    ]
    ax2.set_xlim(0, max_all * 1.14)
    ax2.set_ylim(-0.7, len(df) - 0.3)
    ax2.set_xlabel("Điểm tổng hợp composite_score (Thấp = Hạng cao / Tốt hơn)", fontsize=9.8, fontweight="bold")
    ax2.set_title(
        f"Toàn cảnh Phân tầng {len(df)} Đặc trưng theo Composite Score\n"
        f"(4 tầng: Confirmed | Tentative | Rejected | Confounder)",
        fontsize=11.0,
        fontweight="bold",
    )
    ax2.grid(axis="x", alpha=0.28)
    ax2.legend(handles=handles_r, loc="upper right", fontsize=7.6, framealpha=0.95)

    fig.suptitle(
        "Xếp hạng Đặc trưng XAI theo Điểm Tổng hợp (Composite Score)\n"
        "Score = 0.50·rank(SHAP_global) + 0.30·rank(PFI_PR-AUC) + 0.20·rank(SHAP_Pull) "
        "+ Phạt_Boruta (0/+40/+200) + Phạt_Cụm (0/+12) + Phạt_Confounder (+300)",
        fontsize=11.8,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_path = os.path.join(chart_dir, "xai_06_composite_score_ranking.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _write_profile_json(filename: str, param_id: str, desc: str, feature_set_key: str):
    payload = {
        "parameter_set_id": param_id,
        "description": desc,
        "data_preprocessing": {
            "test_size": 0.2,
            "random_state": 42,
            "balance_strategy": "cost_sensitive",
            "feature_set": feature_set_key,
            "classification_tier": "3class",
            "min_pull_recall": 0.985,
            "min_sm_safe": 0.996,
        },
        "shared_macro_params": {
            "learning_rate": 0.04,
            "n_estimators": 210,
            "subsample": 0.8,
            "colsample_bytree": 1.0,
            "random_state": 42,
            "n_jobs": -1,
        },
        "xgboost_specific_params": {
            "objective": "multi:softprob",
            "num_class": 3,
            "tree_method": "hist",
            "max_depth": 5,
            "min_child_weight": 5.0,
            "gamma": 0.3,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        },
        "lightgbm_specific_params": {
            "objective": "multiclass",
            "num_class": 3,
            "boosting_type": "gbdt",
            "max_depth": 5,
            "num_leaves": 24,
            "min_child_samples": 35,
            "bagging_freq": 1,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbose": -1,
        },
    }
    os.makedirs(PARAMS_DIR, exist_ok=True)
    with open(os.path.join(PARAMS_DIR, filename), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description="XAI 6-Step Feature Selection & Dynamic Profile Generator (P0.4)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Đường dẫn dataset CSV hậu-P0")
    parser.add_argument("--out-dir", default=None, help="Thư mục xuất kết quả XAI")
    parser.add_argument(
        "--render-composite-dir",
        default=None,
        help="Chỉ vẽ lại xai_06_composite_score_ranking.png từ thư mục kết quả XAI có sẵn (không chạy lại 6 bước)",
    )
    args = parser.parse_args()

    if args.render_composite_dir:
        target_dir = os.path.abspath(args.render_composite_dir)
        rank_csv = os.path.join(target_dir, "xai_feature_ranking.csv")
        if not os.path.exists(rank_csv):
            raise FileNotFoundError(f"Không tìm thấy {rank_csv}")
        summary_json = os.path.join(target_dir, "xai_selection_summary.json")
        k_cut = 13
        guards = ["Ratio", "dmeansz"]
        keep_td = False
        if os.path.exists(summary_json):
            with open(summary_json, "r", encoding="utf-8") as sf:
                sm = json.load(sf)
            k_cut = len(sm.get("profiles", {}).get("xai_minimal_1se", [])) or k_cut
            guards = sm.get("directional_guards_added", guards)
            keep_td = bool(sm.get("tail_dur_audit", {}).get("pre_registered_keep_tail_dur", False))
        out_png = plot_composite_score_ranking(
            pd.read_csv(rank_csv),
            k_cut=k_cut,
            chart_dir=os.path.join(target_dir, "charts"),
            guards_added=guards,
            keep_tail_dur=keep_td,
        )
        print(f"[DONE] Đã sinh biểu đồ Composite Score: {out_png}")
        return

    t0 = time.perf_counter()
    ts_tag = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = os.path.abspath(args.out_dir or os.path.join(BASE_DIR, "results", f"xai_selection_{ts_tag}"))
    chart_dir = os.path.join(out_dir, "charts")
    os.makedirs(chart_dir, exist_ok=True)

    print(f"[XAI-P0.4] Đang nạp dataset: {args.dataset}")
    df_raw = pd.read_csv(args.dataset, low_memory=False)
    y_all = make_3class_labels(df_raw)
    X_full = extract_features_from_dataframe(df_raw, ALL_CANDIDATE_FEATURES)
    stds = X_full.std(axis=0)
    active_features = [c for c in ALL_CANDIDATE_FEATURES if float(stds[c]) > 1e-12]
    X_all = X_full[active_features].copy()

    proto_all = pd.to_numeric(df_raw["protocol"] if "protocol" in df_raw.columns else 6, errors="coerce").fillna(6).astype(int).values
    is_pull_all = (X_all["Ratio"].values < 0.0)
    is_push_tcp_all = (proto_all == 6) & (~is_pull_all)
    is_pull_tcp_all = (proto_all == 6) & is_pull_all
    is_udp_all = (proto_all == 17)

    idx_all = np.arange(len(df_raw))
    idx_tr, idx_te = train_test_split(idx_all, test_size=0.20, random_state=42, stratify=y_all)
    X_tr, y_tr = X_all.iloc[idx_tr].reset_index(drop=True), y_all[idx_tr]
    X_te, y_te = X_all.iloc[idx_te].reset_index(drop=True), y_all[idx_te]
    pull_tr, push_tcp_tr, pull_tcp_tr, udp_tr = is_pull_all[idx_tr], is_push_tcp_all[idx_tr], is_pull_tcp_all[idx_tr], is_udp_all[idx_tr]
    pull_te, push_tcp_te, pull_tcp_te, udp_te = is_pull_all[idx_te], is_push_tcp_all[idx_te], is_pull_tcp_all[idx_te], is_udp_all[idx_te]

    # Step 1: Spearman & Hierarchical Clustering (|rho| >= 0.92 -> d <= 0.08)
    print("[Step 1/6] Spearman Clustering (|rho| >= 0.92)...")
    rho_mat, _ = spearmanr(X_tr.values, axis=0)
    abs_rho = np.clip(np.abs(np.nan_to_num(rho_mat, nan=0.0)), 0.0, 1.0)
    np.fill_diagonal(abs_rho, 1.0)
    dist_mat = np.clip(1.0 - abs_rho, 0.0, 1.0)
    np.fill_diagonal(dist_mat, 0.0)
    Z = linkage(squareform(dist_mat, checks=False), method="average")
    cluster_ids = fcluster(Z, t=0.08, criterion="distance")
    clusters = {}
    for fn, cid in zip(active_features, cluster_ids):
        clusters.setdefault(int(cid), []).append(fn)
    multi_clusters = {str(cid): feats for cid, feats in clusters.items() if len(feats) > 1}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [1.15, 1.0]})
    dend = dendrogram(Z, labels=active_features, orientation="right", ax=ax1, color_threshold=0.08, above_threshold_color="#4a607a")
    ax1.axvline(0.08, color="#d62728", linestyle="--", lw=1.6, label=r"Ngưỡng $d=0.08$ ($|\rho|=0.92$)")
    ax1.set_title("Phân cụm Đa cộng tuyến (Spearman $1 - |\\rho|$)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(axis="x", alpha=0.25)
    ax1.tick_params(axis="y", labelsize=8)
    order_idx = dend["leaves"][::-1]
    ordered_feats = [active_features[i] for i in order_idx]
    im = ax2.imshow(abs_rho[np.ix_(order_idx, order_idx)], cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax2.set_xticks(range(len(ordered_feats)))
    ax2.set_yticks(range(len(ordered_feats)))
    ax2.set_xticklabels(ordered_feats, rotation=90, fontsize=7)
    ax2.set_yticklabels(ordered_feats, fontsize=7)
    ax2.set_title("Ma trận Tương quan Hạng Spearman $|\\rho|$", fontsize=11.5, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="$|\\rho|$")
    fig.tight_layout()
    fig.savefig(os.path.join(chart_dir, "xai_01_collinearity_dendrogram.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Step 2: 5-Fold OOF TreeSHAP Class 0 & Subgroups
    print("[Step 2/6] 5-Fold OOF TreeSHAP (Class 0 + TCP-Push / TCP-Pull / UDP)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_splits = list(skf.split(X_tr, y_tr))
    oof_shap_c0 = np.zeros((len(X_tr), len(active_features)), dtype=np.float64)
    fold_models = []
    for tr_i, va_i in fold_splits:
        m = lgb.LGBMClassifier(**LGB_PARAMS)
        m.fit(X_tr.iloc[tr_i], y_tr[tr_i])
        fold_models.append(m)
        oof_shap_c0[va_i] = extract_class0_shap(m, X_tr.iloc[va_i])

    abs_shap = np.abs(oof_shap_c0)
    shap_global = abs_shap.mean(axis=0)
    shap_push_tcp = abs_shap[push_tcp_tr & (y_tr == 0)].mean(axis=0)
    shap_pull_tcp = abs_shap[pull_tcp_tr & (y_tr == 0)].mean(axis=0)
    shap_udp = abs_shap[udp_tr & (y_tr == 0)].mean(axis=0)

    # Step 3: Individual & Grouped PFI
    print("[Step 3/6] Individual & Grouped PFI (5 folds x 8 repeats)...")
    rng_pfi = np.random.default_rng(42)
    n_rep = 8
    pfi_indiv = np.zeros((5, len(active_features)), dtype=np.float64)
    cluster_keys = sorted(clusters.keys())
    pfi_grp = np.zeros((5, len(cluster_keys)), dtype=np.float64)
    for fi, (_, va_i) in enumerate(fold_splits):
        m = fold_models[fi]
        X_va = X_tr.iloc[va_i].values
        y_va_bin = (y_tr[va_i] == 0).astype(int)
        base_pr = average_precision_score(y_va_bin, m.predict_proba(X_va)[:, 0])
        for j in range(len(active_features)):
            Xp = X_va.copy()
            col = X_va[:, j].copy()
            diffs = []
            for _ in range(n_rep):
                Xp[:, j] = col[rng_pfi.permutation(len(col))]
                diffs.append(base_pr - average_precision_score(y_va_bin, m.predict_proba(Xp)[:, 0]))
            pfi_indiv[fi, j] = np.mean(diffs)
        for cp, cid in enumerate(cluster_keys):
            c_idx = [active_features.index(fn) for fn in clusters[cid]]
            if len(c_idx) == 1:
                pfi_grp[fi, cp] = pfi_indiv[fi, c_idx[0]]
            else:
                Xp = X_va.copy()
                diffs = []
                for _ in range(n_rep):
                    perm_i = rng_pfi.permutation(len(X_va))
                    for jj in c_idx:
                        Xp[:, jj] = X_va[perm_i, jj]
                    diffs.append(base_pr - average_precision_score(y_va_bin, m.predict_proba(Xp)[:, 0]))
                pfi_grp[fi, cp] = np.mean(diffs)

    pfi_mean = pfi_indiv.mean(axis=0)
    feat_grp_pfi = np.zeros(len(active_features))
    for cp, cid in enumerate(cluster_keys):
        for fn in clusters[cid]:
            feat_grp_pfi[active_features.index(fn)] = pfi_grp[:, cp].mean()

    # Step 4: BorutaSHAP (20 rounds vs Shadow Max)
    print("[Step 4/6] BorutaSHAP (T=20 rounds vs Shadow Max)...")
    T_boruta = 20
    rng_b = np.random.default_rng(2026)
    n_f = len(active_features)
    b_scores = np.zeros((T_boruta, n_f), dtype=np.float64)
    b_shadow_max = np.zeros(T_boruta, dtype=np.float64)
    b_hits = np.zeros(n_f, dtype=np.int32)
    for ti in range(T_boruta):
        sub_tr, sub_va = train_test_split(np.arange(len(X_tr)), test_size=0.25, random_state=100 + ti, stratify=y_tr)
        Xr, Xv = X_tr.iloc[sub_tr].reset_index(drop=True), X_tr.iloc[sub_va].reset_index(drop=True)
        Xs_tr = pd.DataFrame({f"sh_{c}": Xr[c].values[rng_b.permutation(len(Xr))] for c in active_features})
        Xs_va = pd.DataFrame({f"sh_{c}": Xv[c].values[rng_b.permutation(len(Xv))] for c in active_features})
        pb = dict(LGB_PARAMS)
        pb["n_estimators"] = 140
        pb["random_state"] = 100 + ti
        mb = lgb.LGBMClassifier(**pb)
        mb.fit(pd.concat([Xr, Xs_tr], axis=1), y_tr[sub_tr])
        sh = np.abs(extract_class0_shap(mb, pd.concat([Xv, Xs_va], axis=1))).mean(axis=0)
        s_max = float(np.max(sh[n_f:]))
        b_scores[ti] = sh[:n_f]
        b_shadow_max[ti] = s_max
        b_hits += (sh[:n_f] > s_max).astype(np.int32)

    b_status = []
    for j in range(n_f):
        pv_hi = float(binomtest(int(b_hits[j]), T_boruta, p=0.5, alternative="greater").pvalue)
        pv_lo = float(binomtest(int(b_hits[j]), T_boruta, p=0.5, alternative="less").pvalue)
        if pv_hi < 0.01:
            b_status.append("Confirmed")
        elif pv_lo < 0.05 or b_hits[j] <= 4:
            b_status.append("Rejected")
        else:
            b_status.append("Tentative")

    # Charts xai_02 & xai_03
    top20 = np.argsort(shap_global)[::-1][:20]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.5, 7.2))
    rng_v = np.random.default_rng(7)
    vis_i = rng_v.choice(len(X_tr), size=min(2500, len(X_tr)), replace=False)
    for rp, fi in enumerate(top20[::-1]):
        sv = oof_shap_c0[vis_i, fi]
        fv = X_tr.iloc[vis_i, fi].values
        lo, hi = np.percentile(fv, 2), np.percentile(fv, 98)
        fn = np.clip((fv - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        sc = ax_l.scatter(sv, np.full_like(sv, rp) + rng_v.normal(0.0, 0.14, len(sv)), c=fn, cmap="coolwarm", s=6, alpha=0.55, rasterized=True)
    ax_l.axvline(0.0, color="#333333", lw=1.0, ls="--")
    ax_l.set_yticks(range(len(top20)))
    ax_l.set_yticklabels([active_features[i] for i in top20[::-1]], fontsize=9)
    ax_l.set_title("TreeSHAP Class 0 (Top-20, 5-Fold OOF)", fontsize=11.5, fontweight="bold")
    ax_l.grid(axis="x", alpha=0.25)
    fig.colorbar(sc, ax=ax_l, fraction=0.04, pad=0.02, label="Feature Value (Low -> High)")

    top15 = top20[:15][::-1]
    yp = np.arange(len(top15))
    hb = 0.26
    ax_r.barh(yp + hb, [shap_push_tcp[i] for i in top15], height=hb, color="#1f77b4", label="TCP-Push")
    ax_r.barh(yp, [shap_pull_tcp[i] for i in top15], height=hb, color="#ff7f0e", label="TCP-Pull")
    ax_r.barh(yp - hb, [shap_udp[i] for i in top15], height=hb, color="#2ca02c", label="UDP")
    ax_r.set_yticks(yp)
    ax_r.set_yticklabels([active_features[i] for i in top15], fontsize=9)
    ax_r.set_title("Đóng góp |TreeSHAP| Class 0 theo TCP-Push / TCP-Pull / UDP", fontsize=11.5, fontweight="bold")
    ax_r.legend(loc="lower right", fontsize=8.5)
    ax_r.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(chart_dir, "xai_02_treeshap_class0_and_subgroups.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    b_order = np.argsort(np.median(b_scores, axis=0))[::-1]
    fig, ax = plt.subplots(figsize=(15.5, 6.2))
    box_data = [b_scores[:, i] for i in b_order] + [b_shadow_max]
    box_lbls = [active_features[i] for i in b_order] + ["SHADOW_MAX"]
    bp = ax.boxplot(box_data, patch_artist=True, widths=0.62, showfliers=False)
    for idx_b, patch in enumerate(bp["boxes"]):
        if idx_b == len(box_data) - 1:
            patch.set_facecolor("#444444")
        else:
            st = b_status[b_order[idx_b]]
            patch.set_facecolor("#2ca02c" if st == "Confirmed" else ("#f39c12" if st == "Tentative" else "#d62728"))
        patch.set_alpha(0.78)
    ax.axhline(float(np.median(b_shadow_max)), color="#222222", ls="--", lw=1.4, label=f"Median Shadow Max = {np.median(b_shadow_max):.4f}")
    ax.set_xticks(range(1, len(box_lbls) + 1))
    ax.set_xticklabels(box_lbls, rotation=60, ha="right", fontsize=8)
    ax.set_title("Kiểm định Thống kê BorutaSHAP (20 vòng vs Shadow Max)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(chart_dir, "xai_03_borutashap_selection.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Step 5: Cross-Load & Temporal Audit for tail_dur
    print("[Step 5/6] Cross-Load & Temporal-Block Audit cho `tail_dur` (khối 15s)...")
    prelim_clean = [
        fn for j, fn in enumerate(active_features)
        if b_status[j] in ("Confirmed", "Tentative") and pfi_mean[j] >= 0.0
    ]
    td_audit = run_tail_dur_cross_load_audit(df_raw, X_tr, y_tr, idx_tr, prelim_clean, chart_dir)
    keep_tail_dur = td_audit["pre_registered_keep_tail_dur"]
    print(f"  -> Phán quyết `tail_dur`: {'GIỮ' if keep_tail_dur else 'LOẠI (Confounder / Không đạt Gate)'}")

    # Rank features (respecting tail_dur gate & cluster representatives)
    cluster_rep = {cid: max(feats, key=lambda fn: shap_global[active_features.index(fn)]) for cid, feats in clusters.items()}
    shap_rank = np.argsort(np.argsort(-shap_global)) + 1
    pfi_rank = np.argsort(np.argsort(-pfi_mean)) + 1
    pull_rank = np.argsort(np.argsort(-shap_pull_tcp)) + 1

    records = []
    for j, fn in enumerate(active_features):
        cid = int(cluster_ids[j])
        is_rep = (fn == cluster_rep[cid])
        score = 0.50 * shap_rank[j] + 0.30 * pfi_rank[j] + 0.20 * pull_rank[j]
        if b_status[j] == "Rejected":
            score += 200.0
        elif b_status[j] == "Tentative":
            score += 40.0
        if not is_rep:
            score += 12.0
        if fn == "tail_dur" and not keep_tail_dur:
            score += 300.0
        records.append({
            "feature": fn,
            "cluster_id": cid,
            "is_cluster_rep": is_rep,
            "boruta_status": b_status[j],
            "boruta_hits": int(b_hits[j]),
            "shap_c0_global": round(float(shap_global[j]), 5),
            "shap_c0_push_tcp": round(float(shap_push_tcp[j]), 5),
            "shap_c0_pull_tcp": round(float(shap_pull_tcp[j]), 5),
            "shap_c0_udp": round(float(shap_udp[j]), 5),
            "pfi_prauc_mean": round(float(pfi_mean[j]), 5),
            "group_pfi_prauc": round(float(feat_grp_pfi[j]), 5),
            "in_current_25f": fn in DUAL_SCALE_FEATURE_COLS,
            "composite_score": round(float(score), 2),
        })
    records.sort(key=lambda r: r["composite_score"])
    pd.DataFrame(records).to_csv(os.path.join(out_dir, "xai_feature_ranking.csv"), index=False, encoding="utf-8")

    # Step 6: SHAP-RFE Pareto Curve & Dynamic 3-Profile Generation
    print("[Step 6/6] SHAP-RFE + Quy tắc 1-SE -> Sinh động 3 Profile XAI...")
    eligible_pool = [r["feature"] for r in records if not (r["feature"] == "tail_dur" and not keep_tail_dur)]
    k_ladder = [k for k in [len(eligible_pool), 25, 20, 16, 13, 10, 8, 6] if k <= len(eligible_pool)]
    pareto_rows = []
    for k in k_ladder:
        sub_f = eligible_pool[:k]
        f1s, prs, pulls, sms, dts = [], [], [], [], []
        oof_p = np.zeros(len(X_tr))
        for tr_i, va_i in fold_splits:
            clf = lgb.LGBMClassifier(**LGB_PARAMS)
            clf.fit(X_tr.iloc[tr_i][sub_f], y_tr[tr_i])
            p0 = clf.predict_proba(X_tr.iloc[va_i][sub_f])[:, 0]
            oof_p[va_i] = p0
            y_va_b = (y_tr[va_i] == 0).astype(int)
            prs.append(float(average_precision_score(y_va_b, p0)))
            tau_f, f1_f, _ = tune_tau_constrained(y_tr[va_i], p0, pull_tr[va_i], min_pull_rec=0.985, min_sm_safe=0.995)
            f1s.append(f1_f)
            pred_f = (p0 >= tau_f).astype(int)
            pm = pull_tr[va_i] & (y_tr[va_i] == 0)
            sm = (y_tr[va_i] == 2)
            pulls.append(float(pred_f[pm].mean()) * 100.0 if pm.any() else 100.0)
            sms.append(float((pred_f[sm] == 0).mean()) * 100.0 if sm.any() else 100.0)
            x1 = X_tr.iloc[va_i][sub_f].values[:1]
            t_l = time.perf_counter()
            for _ in range(150):
                clf.booster_.predict(x1)
            dts.append((time.perf_counter() - t_l) / 150.0 * 1000.0)
        pareto_rows.append({
            "k": k,
            "features": sub_f,
            "f1_mean": round(float(np.mean(f1s)), 5),
            "f1_se": round(float(np.std(f1s, ddof=1) / np.sqrt(len(f1s))), 5),
            "prauc_mean": round(float(np.mean(prs)), 5),
            "pull_recall_pct": round(float(np.mean(pulls)), 2),
            "small_mice_safe_pct": round(float(np.mean(sms)), 3),
            "dt_cls_ms": round(float(np.mean(dts)), 4),
        })

    pd.DataFrame([{k2: v2 for k2, v2 in r.items() if k2 != "features"} for r in pareto_rows]).to_csv(
        os.path.join(out_dir, "xai_pareto_rfe_curve.csv"), index=False, encoding="utf-8"
    )
    best_p_row = max(pareto_rows, key=lambda r: r["f1_mean"])
    thresh_1se = best_p_row["f1_mean"] - best_p_row["f1_se"]
    cand_1se = [r for r in pareto_rows if r["f1_mean"] >= thresh_1se and r["small_mice_safe_pct"] >= 99.5]
    p1_row = min(cand_1se, key=lambda r: r["k"]) if cand_1se else best_p_row
    feats_p1 = list(p1_row["features"])

    # Profile 2: tự động thêm biến bảo vệ Pull/UDP nằm ngoài p1 (Dload, Ratio, dmeansz)
    pull_top_cands = [active_features[i] for i in np.argsort(shap_pull_tcp)[::-1] if active_features[i] in ("Dload", "Ratio", "dmeansz")]
    guards_added = [fn for fn in pull_top_cands if fn not in feats_p1]
    feats_p2 = feats_p1 + guards_added

    # Profile 3: Toàn bộ Confirmed + Tentative (PFI >= 0 & is_cluster_rep) + guards, bỏ tail_dur nếu fail audit
    feats_p3 = [
        r["feature"] for r in records
        if r["boruta_status"] in ("Confirmed", "Tentative")
        and r["pfi_prauc_mean"] >= 0.0
        and r["is_cluster_rep"]
        and not (r["feature"] == "tail_dur" and not keep_tail_dur)
    ]
    for g in ["Dload", "Ratio", "dmeansz"]:
        if g not in feats_p3 and g in active_features:
            feats_p3.append(g)

    # Chart xai_04
    l_s = sorted(pareto_rows, key=lambda r: r["k"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2))
    ax1.errorbar([r["k"] for r in l_s], [r["f1_mean"] for r in l_s], yerr=[r["f1_se"] for r in l_s], marker="o", lw=2.2, capsize=4, label="F1-Elephant CV (±1 SE)")
    ax1.plot([r["k"] for r in l_s], [r["prauc_mean"] for r in l_s], marker="s", lw=1.8, ls="-.", color="#2ca02c", label="PR-AUC")
    ax1.axhline(thresh_1se, color="#d62728", ls="--", label=f"Ngưỡng 1-SE ({thresh_1se:.4f})")
    ax1.axvline(p1_row["k"], color="#9b59b6", ls=":", lw=2.0, label=f"Profile 1 Minimal k*={p1_row['k']}")
    ax1.set_title("Đường cong Pareto SHAP-RFE & Quy tắc 1-SE", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Số lượng đặc trưng (k)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)
    ax2.plot([r["k"] for r in l_s], [r["pull_recall_pct"] for r in l_s], marker="^", lw=2.2, color="#ff7f0e", label="Client-Pull Recall (%)")
    ax2.set_title("Độ phủ Client-Pull theo Số lượng Đặc trưng", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Số lượng đặc trưng (k)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(chart_dir, "xai_04_shap_rfe_pareto_curve.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Chart xai_06: Xếp hạng Composite Score & phân rã thành phần phạt
    plot_composite_score_ranking(
        pd.DataFrame(records),
        k_cut=int(p1_row["k"]),
        chart_dir=chart_dir,
        guards_added=guards_added,
        keep_tail_dur=keep_tail_dur,
    )

    # Write dynamic registry & 3 JSON profiles
    reg_payload = {
        "generated_at": ts_tag,
        "dataset": os.path.abspath(args.dataset),
        "tail_dur_audit_keep": keep_tail_dur,
        "directional_guards_added": guards_added,
        "profiles": {
            "xai_minimal_1se": feats_p1,
            "xai_directional_guarded": feats_p2,
            "xai_clean_full": feats_p3,
        },
    }
    os.makedirs(PARAMS_DIR, exist_ok=True)
    with open(os.path.join(PARAMS_DIR, "xai_selected_profiles.json"), "w", encoding="utf-8") as f:
        json.dump(reg_payload, f, indent=2, ensure_ascii=False)

    _write_profile_json("xai_01_minimal_1se.json", f"TIERED_3CLASS_XAI_MINIMAL_1SE_{len(feats_p1)}F", f"XAI Profile 1: Minimal 1-SE ({len(feats_p1)}f) — {ts_tag}", "xai_minimal_1se")
    _write_profile_json("xai_02_directional_guarded.json", f"TIERED_3CLASS_XAI_DIRECTIONAL_GUARDED_{len(feats_p2)}F", f"XAI Profile 2: Directional-Guarded ({len(feats_p2)}f) — {ts_tag}", "xai_directional_guarded")
    _write_profile_json("xai_03_clean_confirmed_tentative.json", f"TIERED_3CLASS_XAI_CLEAN_FULL_{len(feats_p3)}F", f"XAI Profile 3: Clean Confirmed+Tentative ({len(feats_p3)}f) — {ts_tag}", "xai_clean_full")

    # Quick Hold-out comparison across 3 XAI profiles + tiered_3class
    ho_rows = []
    cur25_feats = [c for c in DUAL_SCALE_FEATURE_COLS if c in active_features]
    for pid, key, desc, f_list in [
        ("xai_01_minimal_1se", "xai_minimal_1se", f"Minimal 1-SE ({len(feats_p1)}f)", feats_p1),
        ("xai_02_directional_guarded", "xai_directional_guarded", f"Directional-Guarded ({len(feats_p2)}f)", feats_p2),
        ("xai_03_clean_confirmed_tentative", "xai_clean_full", f"Clean Confirmed+Tentative ({len(feats_p3)}f)", feats_p3),
        ("tiered_3class", "dual_scale", "Current-25f Baseline", cur25_feats),
    ]:
        oof_p = np.zeros(len(X_tr))
        for tr_i, va_i in fold_splits:
            m = lgb.LGBMClassifier(**LGB_PARAMS)
            m.fit(X_tr.iloc[tr_i][f_list], y_tr[tr_i])
            oof_p[va_i] = m.predict_proba(X_tr.iloc[va_i][f_list])[:, 0]
        tau_oof, _, _ = tune_tau_constrained(y_tr, oof_p, pull_tr, 0.985, 0.996)
        m_fin = lgb.LGBMClassifier(**LGB_PARAMS)
        m_fin.fit(X_tr[f_list], y_tr)
        p0_te = m_fin.predict_proba(X_te[f_list])[:, 0]
        pred_te = (p0_te >= tau_oof).astype(int)
        y_te_b = (y_te == 0).astype(int)
        ho_rows.append({
            "profile_id": pid,
            "k": len(f_list),
            "tau_oof": tau_oof,
            "holdout_f1": round(float(f1_score(y_te_b, pred_te, zero_division=0)), 4),
            "holdout_prauc": round(float(average_precision_score(y_te_b, p0_te)), 4),
            "pull_rec_pct": round(float(pred_te[pull_tcp_te & (y_te == 0)].mean() * 100.0), 2),
            "push_rec_pct": round(float(pred_te[push_tcp_te & (y_te == 0)].mean() * 100.0), 2),
            "udp_rec_pct": round(float(pred_te[udp_te & (y_te == 0)].mean() * 100.0), 2),
            "sm_safe_pct": round(float((pred_te[y_te == 2] == 0).mean() * 100.0), 3),
            "ece": round(compute_ece(y_te_b, p0_te), 4),
        })

    pd.DataFrame(td_audit["rows"]).to_csv(os.path.join(out_dir, "tail_dur_cross_load_audit.csv"), index=False, encoding="utf-8")
    summary_payload = {
        "generated_at": ts_tag,
        "dataset": os.path.abspath(args.dataset),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "collinear_clusters_rho92": multi_clusters,
        "tail_dur_audit": td_audit,
        "directional_guards_added": guards_added,
        "holdout_comparison": ho_rows,
        "profiles": reg_payload["profiles"],
    }
    with open(os.path.join(out_dir, "xai_selection_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    # Write Markdown Rationale Report
    md_lines = [
        f"# BÁO CÁO LỰA CHỌN ĐẶC TRƯNG BẰNG EXPLAINABLE AI (XAI) & KIỂM ĐỊNH CROSS-LOAD",
        f"- **Thời gian chạy:** `{ts_tag}` ({summary_payload['elapsed_sec']}s)",
        f"- **Dataset nguồn:** `{os.path.abspath(args.dataset)}` (`N = {len(df_raw):,}`)",
        f"- **Kiểm định `tail_dur` (15s blocks):** `Spearman = {td_audit['spearman_tail_dur_vs_load_density']:+.5f}` -> **{'GIỮ' if keep_tail_dur else 'LOẠI'}**",
        f"- **Biến bảo vệ phân nhóm tự động thêm:** `{guards_added}`",
        "",
        "| Profile | k | τ* (OOF) | Hold-out F1 | PR-AUC | TCP-Pull Rec | TCP-Push Rec | UDP Rec | SM-Safe | ECE |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for r in ho_rows:
        md_lines.append(
            f"| `{r['profile_id']}` | {r['k']} | {r['tau_oof']:.3f} | **{r['holdout_f1']:.4f}** | {r['holdout_prauc']:.4f} | "
            f"{r['pull_rec_pct']:.2f}% | {r['push_rec_pct']:.2f}% | {r['udp_rec_pct']:.2f}% | {r['sm_safe_pct']:.3f}% | {r['ece']:.4f} |"
        )
    with open(os.path.join(out_dir, "xai_selection_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\n[DONE] Hoàn tất XAI P0.4! Kết quả lưu tại: {out_dir}")
    print(f"       Sinh 3 profiles: xai_minimal_1se ({len(feats_p1)}f), xai_directional_guarded ({len(feats_p2)}f), xai_clean_full ({len(feats_p3)}f)")


if __name__ == "__main__":
    main()
