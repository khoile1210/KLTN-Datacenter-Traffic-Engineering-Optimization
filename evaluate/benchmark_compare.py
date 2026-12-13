#!/usr/bin/env python3
"""
So sánh Học thuật Đa Kiến trúc & Đánh giá Hiệu năng (WP08 - Academic Benchmark Suite).

Chức năng chính:
  1. Thu thập & chuẩn hóa KPI từ các thư mục snapshot thực nghiệm Containernet
     cho 4 cấu hình đối chiếu:
       - Pure ECMP (`controller_ecmp_baseline.py`)
       - Classifier + Heuristic (`ai_inference_server.py` fallback, tắt Proxy)
       - GAT+PPO No-Proxy (`best_gat_ppo_policy.pt`, tắt `nfv_proxy`)
       - Full System (Two-Stage 48KB Gate + GAT+PPO + `nfv_proxy` 64KB Flowcell)
  2. Tính toán Mice FCT (P50/P95/P99 & NormFCT), Elephant Goodput, Jain's Index,
     Packet Drop Rate, TCAM Saved %, 11-Stage Time-to-Steer, NFV Proxy Reorder stats,
     cùng kiểm định Two-sample Kolmogorov-Smirnov (KS-Test).
  3. Xuất bảng Markdown/CSV + Biểu đồ 300-DPI (`chart_08_...`, `chart_09_...`).
  4. Hỗ trợ cờ `--offline-sim` chạy đối chứng trên `DCNGymEnv` (khi chưa chạy Mininet trên Linux).
"""

import argparse
import csv
import glob
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DEFAULT_RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
DEFAULT_REPORTS_DIR = os.path.join(REPO_ROOT, "evaluate", "reports")

BASELINE_ARCH_ORDER = [
    ("Pure ECMP", "ecmp"),
    ("Classifier + Heuristic", "heuristic"),
    ("GAT+PPO (No-Proxy)", "gat_no_proxy"),
    ("Full System (Gate48KB+GAT+Proxy)", "full"),
]


def two_sample_ks_stat(sample_a: np.ndarray, sample_b: np.ndarray) -> Tuple[float, float]:
    """
    Tính thống kê Two-Sample Kolmogorov-Smirnov D_{n,m} và p-value xấp xỉ tiệm cận
    bằng thuần NumPy (không bắt buộc scipy).
    """
    a = np.sort(np.asarray(sample_a, dtype=np.float64))
    b = np.sort(np.asarray(sample_b, dtype=np.float64))
    if len(a) == 0 or len(b) == 0:
        return 0.0, 1.0
    combined = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, combined, side="right") / float(len(a))
    cdf_b = np.searchsorted(b, combined, side="right") / float(len(b))
    d_stat = float(np.max(np.abs(cdf_a - cdf_b)))

    n, m = len(a), len(b)
    en = np.sqrt(n * m / float(n + m))
    lam = max((en + 0.12 + 0.11 / en) * d_stat, 0.0)
    # Chuỗi Kolmogorov Smirnov chuẩn
    p_val = 2.0 * sum(((-1) ** (k - 1)) * np.exp(-2.0 * (k * k) * (lam * lam)) for k in range(1, 6))
    return round(d_stat, 4), float(np.clip(p_val, 0.0, 1.0))


def mann_whitney_u_stat(sample_a: np.ndarray, sample_b: np.ndarray) -> Tuple[float, float]:
    """
    Tính kiểm định Mann-Whitney U hai phía (có hiệu chỉnh tie) bằng thuần NumPy + math.erfc.
    Trả về (U_stat, p_value).
    """
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    combined = np.concatenate([a, b])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    n_tot = n1 + n2
    ranks = np.empty(n_tot, dtype=np.float64)
    tie_corr_sum = 0.0
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t_cnt = j - i
        if t_cnt > 1:
            tie_corr_sum += float(t_cnt ** 3 - t_cnt)
        i = j
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - (n1 * (n1 + 1)) / 2.0
    u2 = float(n1 * n2) - u1
    u_stat = min(u1, u2)
    mu_u = (n1 * n2) / 2.0
    denom_tie = float(n_tot * (n_tot - 1))
    var_u = (n1 * n2 / 12.0) * ((n_tot + 1.0) - (tie_corr_sum / denom_tie if denom_tie > 0 else 0.0))
    if var_u <= 0.0:
        return round(u_stat, 2), 1.0
    z = max(abs(u1 - mu_u) - 0.5, 0.0) / math.sqrt(var_u)
    p_val = math.erfc(z / math.sqrt(2.0))
    return round(u_stat, 2), float(np.clip(p_val, 0.0, 1.0))


def _load_csv_safe(directory: str, filename: str) -> pd.DataFrame:
    p = os.path.join(directory, filename)
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        if filename == "link_utilization_telemetry.csv":
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                hdr_line = f.readline().strip()
                first_row = f.readline().strip()
            if hdr_line and first_row and len(hdr_line.split(",")) == 12 and len(first_row.split(",")) == 16:
                cols16 = [
                    "timestamp", "src_node", "dst_node", "src_port", "dst_port",
                    "link_type", "capacity_mbps", "tx_bytes_delta", "tx_packets_delta",
                    "tx_rate_mbps", "utilization_pct", "tx_dropped_delta", "tx_errors_delta",
                    "backlog_bytes", "qdisc_drops_delta", "ce_packets_delta",
                ]
                return pd.read_csv(p, names=cols16, skiprows=1, low_memory=False)
        return pd.read_csv(p, low_memory=False)
    except Exception:
        return pd.DataFrame()


def _load_json_safe(directory: str, filename: str) -> Dict:
    p = os.path.join(directory, filename)
    if not os.path.exists(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def compute_snapshot_kpis(label: str, snapshot_dir: str) -> Dict:
    """Trích xuất toàn bộ KPI chuẩn WP08 từ một thư mục kết quả thực nghiệm."""
    flows_df = _load_csv_safe(snapshot_dir, "completed_flows_dataset.csv")
    kpi_df = _load_csv_safe(snapshot_dir, "network_evaluation_kpis.csv")
    dev_df = _load_csv_safe(snapshot_dir, "device_resource_utilization.csv")
    link_df = _load_csv_safe(snapshot_dir, "link_utilization_telemetry.csv")
    tts_df = _load_csv_safe(snapshot_dir, "time_to_steer_11_stages.csv")
    proxy_stats = _load_json_safe(snapshot_dir, "nfv_proxy_stats.json")

    res: Dict = {
        "architecture": label,
        "snapshot_dir": os.path.basename(os.path.abspath(snapshot_dir)),
        "total_flows": 0,
        "mice_count": 0,
        "elephant_count": 0,
        "mice_fct_p50_ms": np.nan,
        "mice_fct_p95_ms": np.nan,
        "mice_fct_p99_ms": np.nan,
        "mice_norm_fct_mean": np.nan,
        "elephant_goodput_mbps": np.nan,
        "jains_fairness_link": np.nan,
        "jains_fairness_flow": np.nan,
        "p99_link_util_pct": np.nan,
        "peak_link_util_pct": np.nan,
        "drop_rate_pct": np.nan,
        "tcam_peak_rules": np.nan,
        "tts_total_mean_ms": np.nan,
        "tts_total_p95_ms": np.nan,
        "proxy_reordered_pkts": np.nan,
        "proxy_tx_flowcells": np.nan,
        "_mice_fct_series_ms": np.array([], dtype=np.float64),
        "_ele_tp_series_mbps": np.array([], dtype=np.float64),
    }

    if not flows_df.empty:
        sb = pd.to_numeric(flows_df.get("sbytes", 0), errors="coerce").fillna(0)
        db = pd.to_numeric(flows_df.get("dbytes", 0), errors="coerce").fillna(0)
        total_b = sb + db
        max_dir_b = np.maximum(sb, db)
        dur_raw_s = pd.to_numeric(flows_df.get("dur", 0), errors="coerce").fillna(0)
        dur_s = dur_raw_s.clip(lower=1e-4)
        res["total_flows"] = int(len(flows_df))

        # Thống nhất chuẩn Ground-Truth toàn hệ thống (P0.1.3): max(sbytes, dbytes) >= 64KB VÀ dur > 20ms
        ele_mask = (max_dir_b >= 65536) & (dur_raw_s > 0.020)
        mice_mask = ~ele_mask
        res["mice_count"] = int(mice_mask.sum())
        res["elephant_count"] = int(ele_mask.sum())

        if mice_mask.any():
            mice_ms = (dur_s[mice_mask] * 1000.0).to_numpy(dtype=np.float64)
            res["_mice_fct_series_ms"] = mice_ms
            res["mice_fct_p50_ms"] = round(float(np.percentile(mice_ms, 50)), 3)
            res["mice_fct_p95_ms"] = round(float(np.percentile(mice_ms, 95)), 3)
            res["mice_fct_p99_ms"] = round(float(np.percentile(mice_ms, 99)), 3)
            # Ideal FCT tại 15 Mbps + 2ms baseline RTT (xấp xỉ đường truyền Access-Agg-Access)
            ideal_ms = (total_b[mice_mask].to_numpy(dtype=np.float64) * 8.0 / 15e6) * 1000.0 + 2.0
            res["mice_norm_fct_mean"] = round(float(np.mean(mice_ms / np.maximum(ideal_ms, 0.5))), 3)

        if ele_mask.any():
            ele_mbps = (total_b[ele_mask] * 8.0 / dur_s[ele_mask] / 1e6).to_numpy(dtype=np.float64)
            res["_ele_tp_series_mbps"] = ele_mbps
            res["elephant_goodput_mbps"] = round(float(np.mean(ele_mbps)), 3)

    if not kpi_df.empty:
        if "jains_fairness_index" in kpi_df.columns:
            j_vals = pd.to_numeric(kpi_df["jains_fairness_index"], errors="coerce").dropna()
            if len(j_vals) > 0:
                res["jains_fairness_link"] = round(float(j_vals.mean()), 4)
        if "flow_jains_fairness_index" in kpi_df.columns:
            jf_vals = pd.to_numeric(kpi_df["flow_jains_fairness_index"], errors="coerce").dropna()
            if len(jf_vals) > 0:
                res["jains_fairness_flow"] = round(float(jf_vals.mean()), 4)

    if not link_df.empty:
        if "utilization_pct" in link_df.columns:
            u = pd.to_numeric(link_df["utilization_pct"], errors="coerce").dropna()
            if len(u) > 0:
                res["p99_link_util_pct"] = round(float(u.quantile(0.99)), 2)
                res["peak_link_util_pct"] = round(float(u.max()), 2)
        if "tx_dropped_delta" in link_df.columns and "tx_packets_delta" in link_df.columns:
            drops = pd.to_numeric(link_df["tx_dropped_delta"], errors="coerce").fillna(0).sum()
            if "qdisc_drops_delta" in link_df.columns:
                drops += pd.to_numeric(link_df["qdisc_drops_delta"], errors="coerce").fillna(0).sum()
            pkts = pd.to_numeric(link_df["tx_packets_delta"], errors="coerce").fillna(0).sum()
            res["drop_rate_pct"] = round(float(100.0 * drops / max(drops + pkts, 1.0)), 4)

    tcam_col = "tcam_entries" if "tcam_entries" in dev_df.columns else ("tcam_rules" if "tcam_rules" in dev_df.columns else None)
    if not dev_df.empty and tcam_col is not None:
        sw_dev = dev_df[dev_df.get("node_type", "").astype(str).str.contains("Switch", na=False)]
        if not sw_dev.empty:
            tcam = pd.to_numeric(sw_dev[tcam_col], errors="coerce").dropna()
            if len(tcam) > 0:
                res["tcam_peak_rules"] = int(tcam.max())

    if not tts_df.empty and "total_tts_ms" in tts_df.columns:
        tts = pd.to_numeric(tts_df["total_tts_ms"], errors="coerce").dropna()
        if len(tts) > 0:
            res["tts_total_mean_ms"] = round(float(tts.mean()), 3)
            res["tts_total_p95_ms"] = round(float(tts.quantile(0.95)), 3)

    if proxy_stats:
        reasm_blk = proxy_stats.get("reassembler") if isinstance(proxy_stats.get("reassembler"), dict) else {}
        slicer_blk = proxy_stats.get("slicer") if isinstance(proxy_stats.get("slicer"), dict) else {}
        res["proxy_reordered_pkts"] = int(
            reasm_blk.get("packets_reordered", proxy_stats.get("egress_reordered_pkts", 0)) or 0
        )
        res["proxy_tx_flowcells"] = int(
            slicer_blk.get("cells_completed", proxy_stats.get("ingress_tx_flowcells", 0)) or 0
        )

    return res


def render_comparison_outputs(rows: List[Dict], out_dir: str, mode_tag: str = "LIVE_CONTAINERNET"):
    os.makedirs(out_dir, exist_ok=True)
    # Tính TCAM Saved % so với hàng đầu tiên (Baseline)
    base_tcam = rows[0].get("tcam_peak_rules") if rows else np.nan
    for r in rows:
        t = r.get("tcam_peak_rules")
        if pd.notna(base_tcam) and pd.notna(t) and float(base_tcam) > 0:
            r["tcam_saved_vs_base_pct"] = round((1.0 - float(t) / float(base_tcam)) * 100.0, 2)
        else:
            r["tcam_saved_vs_base_pct"] = np.nan

    # Kiểm định KS-Test & Mann-Whitney U giữa Baseline và các kiến trúc còn lại
    ks_notes = []
    if len(rows) >= 2:
        base_fct = rows[0].get("_mice_fct_series_ms", np.array([]))
        base_tp = rows[0].get("_ele_tp_series_mbps", np.array([]))
        for r in rows[1:]:
            cand_fct = r.get("_mice_fct_series_ms", np.array([]))
            if len(base_fct) > 5 and len(cand_fct) > 5:
                d, p = two_sample_ks_stat(base_fct, cand_fct)
                u_stat, p_mwu = mann_whitney_u_stat(base_fct, cand_fct)
                ks_notes.append(
                    f"- `{rows[0]['architecture']}` vs `{r['architecture']}` (Mice FCT): "
                    f"KS D = {d} (p = {p:.3e}) | Mann-Whitney U = {u_stat} (p = {p_mwu:.3e})"
                )
            cand_tp = r.get("_ele_tp_series_mbps", np.array([]))
            if len(base_tp) > 5 and len(cand_tp) > 5:
                u_tp, p_tp = mann_whitney_u_stat(base_tp, cand_tp)
                ks_notes.append(
                    f"- `{rows[0]['architecture']}` vs `{r['architecture']}` (Elephant Goodput): "
                    f"Mann-Whitney U = {u_tp} (p = {p_tp:.3e})"
                )

    # Loại bỏ mảng nội bộ trước khi lưu CSV
    export_keys = [k for k in rows[0].keys() if not k.startswith("_")]
    csv_path = os.path.join(out_dir, "benchmark_comparison_table.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=export_keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in export_keys})

    # Markdown Table Report
    md_path = os.path.join(out_dir, "benchmark_comparison_report.md")
    cols_show = [
        "architecture",
        "mice_fct_p50_ms",
        "mice_fct_p95_ms",
        "mice_fct_p99_ms",
        "elephant_goodput_mbps",
        "jains_fairness_link",
        "p99_link_util_pct",
        "peak_link_util_pct",
        "drop_rate_pct",
        "tcam_peak_rules",
        "tts_total_mean_ms",
    ]
    md_lines = [
        f"# BÁO CÁO ĐỐI CHIẾU HIỆU NĂNG ĐA KIẾN TRÚC ({mode_tag})",
        "",
        "| " + " | ".join(cols_show) + " |",
        "| " + " | ".join(["---"] * len(cols_show)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(r.get(c, "-")) for c in cols_show) + " |")
    if ks_notes:
        md_lines.extend(["", "## Kiểm định Thống kê Two-Sample KS-Test", *ks_notes])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # Vẽ Chart 08: Multi-Architecture Bar Comparison (4 Panels)
    labels = [r["architecture"] for r in rows]
    x = np.arange(len(labels))
    palette = ["#7f8c8d", "#f39c12", "#3498db", "#9b59b6", "#27ae60", "#e74c3c", "#1abc9c"]
    colors = [palette[i % len(palette)] for i in range(len(labels))]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    # Panel 1: Mice FCT P95 & P99
    ax = axes[0, 0]
    p95 = [0.0 if pd.isna(r["mice_fct_p95_ms"]) else float(r["mice_fct_p95_ms"]) for r in rows]
    p99 = [0.0 if pd.isna(r["mice_fct_p99_ms"]) else float(r["mice_fct_p99_ms"]) for r in rows]
    ax.bar(x - 0.18, p95, width=0.35, color="#3498db", label="P95 Mice FCT (ms)")
    ax.bar(x + 0.18, p99, width=0.35, color="#e74c3c", label="P99 Tail FCT (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, fontsize=9)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Mice Tail Flow Completion Time (Lower is Better)")
    ax.legend()
    ax.grid(axis="y", ls=":", alpha=0.5)

    # Panel 2: Jain's Fairness Index
    ax = axes[0, 1]
    j_vals = [0.0 if pd.isna(r["jains_fairness_link"]) else float(r["jains_fairness_link"]) for r in rows]
    ax.bar(x, j_vals, color=colors, width=0.5)
    ax.axhline(0.90, color="#2c3e50", ls="--", lw=1.4, label="WP06 Target (0.90)")
    ax.set_ylim(0.0, 1.03)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, fontsize=9)
    ax.set_ylabel("Jain's Index")
    ax.set_title("Fabric Load Balance - Jain's Fairness Index (Higher is Better)")
    ax.legend()
    ax.grid(axis="y", ls=":", alpha=0.5)

    # Panel 3: P99 Link Utilization & Drop Rate
    ax = axes[1, 0]
    u_vals = [0.0 if pd.isna(r["p99_link_util_pct"]) else float(r["p99_link_util_pct"]) for r in rows]
    ax.bar(x, u_vals, color=colors, width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, fontsize=9)
    ax.set_ylabel("P99 Link Util (%)")
    ax.set_title("Sustained Link Pressure P99 (Lower is Better)")
    ax.grid(axis="y", ls=":", alpha=0.5)

    # Panel 4: Elephant Goodput (Mbps)
    ax = axes[1, 1]
    tp_vals = [0.0 if pd.isna(r["elephant_goodput_mbps"]) else float(r["elephant_goodput_mbps"]) for r in rows]
    ax.bar(x, tp_vals, color=colors, width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, fontsize=9)
    ax.set_ylabel("Mean Elephant Goodput (Mbps)")
    ax.set_title("Elephant Flow Effective Goodput (Higher is Better)")
    ax.grid(axis="y", ls=":", alpha=0.5)

    fig.suptitle(f"WP08: MULTI-ARCHITECTURE PERFORMANCE BENCHMARK ({mode_tag})", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    chart8 = os.path.join(out_dir, "chart_08_multi_architecture_comparison.png")
    fig.savefig(chart8, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Vẽ Chart 09: Norm/Mice FCT ECDF Comparison (nếu có dữ liệu series)
    has_series = any(len(r.get("_mice_fct_series_ms", [])) > 1 for r in rows)
    chart9 = os.path.join(out_dir, "chart_09_norm_fct_cdf_comparison.png")
    if has_series:
        fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 5.2))
        for idx, r in enumerate(rows):
            s_fct = np.sort(r.get("_mice_fct_series_ms", np.array([])))
            if len(s_fct) > 1:
                y_cdf = np.arange(1, len(s_fct) + 1) / float(len(s_fct))
                ax_l.plot(s_fct, y_cdf, lw=2.0, color=colors[idx], label=r["architecture"])
            s_tp = np.sort(r.get("_ele_tp_series_mbps", np.array([])))
            if len(s_tp) > 1:
                y_cdf2 = np.arange(1, len(s_tp) + 1) / float(len(s_tp))
                ax_r.plot(s_tp, y_cdf2, lw=2.0, color=colors[idx], label=r["architecture"])

        ax_l.set_xscale("log")
        ax_l.set_xlabel("Mice FCT (ms) [Log]")
        ax_l.set_ylabel("ECDF F(x)")
        ax_l.set_title("Mice Flow Completion Time ECDF")
        ax_l.legend()
        ax_l.grid(True, which="both", ls=":", alpha=0.5)

        ax_r.set_xlabel("Elephant Goodput (Mbps)")
        ax_r.set_ylabel("ECDF F(x)")
        ax_r.set_title("Elephant Flow Goodput ECDF")
        ax_r.legend()
        ax_r.grid(True, ls=":", alpha=0.5)

        fig2.suptitle(f"WP08: ECDF TAIL LATENCY & GOODPUT COMPARISON ({mode_tag})", fontsize=13, fontweight="bold")
        fig2.tight_layout()
        fig2.savefig(chart9, dpi=300, bbox_inches="tight")
        plt.close(fig2)

    print(f"[+] Đã xuất báo cáo đối chiếu tại: {out_dir}")
    print(f"    - CSV Table  : {csv_path}")
    print(f"    - MD Report  : {md_path}")
    print(f"    - Chart 08   : {chart8}")
    if has_series:
        print(f"    - Chart 09   : {chart9}")


def run_offline_sim_benchmark(out_dir: str, episodes: int = 12, seed: int = 2026):
    """
    Chạy đối chứng Offline trên DCNGymEnv giữa:
      1) Pure ECMP (50/50 split)
      2) Inverse-Utilization Heuristic (1 / u_k)
      3) Trained GAT+PPO Policy (`best_gat_ppo_policy.pt`)
    """
    from ml_engine.routing.dcn_env import DCNGymEnv
    from ml_engine.routing.ppo_agent import PPOAgent

    ckpt_path = os.path.join(REPO_ROOT, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Chưa tìm thấy checkpoint GAT+PPO: {ckpt_path}. Hãy chạy train_sim.py trước.")

    agent = PPOAgent.load_checkpoint(ckpt_path)
    policies = ["Pure ECMP (Offline Sim)", "Inverse-Util Heuristic (Offline Sim)", "GAT+PPO Trained (Offline Sim)"]
    rows = []

    for mode_idx, label in enumerate(policies):
        env = DCNGymEnv(max_steps_per_episode=32, domain_randomization=False, seed=seed)
        hash_rng = np.random.default_rng(seed + 777)
        jains_list, max_u_list, drop_list, fct_proxy_list, tp_list = [], [], [], [], []

        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            while not done:
                k = len(obs["candidate_paths"])
                if mode_idx == 0:
                    w = np.zeros(k, dtype=np.float32)
                    w[int(hash_rng.integers(0, k))] = 1.0
                elif mode_idx == 1:
                    ea = obs["edge_attr"]
                    bottlenecks = [max(float(ea[e][0]) for e in p) for p in obs["candidate_paths"]]
                    inv = np.array([1.0 / max(b, 0.02) for b in bottlenecks], dtype=np.float32)
                    w = inv / np.sum(inv)
                else:
                    w, _, _ = agent.select_action(obs, deterministic=True)

                obs, _, term, trunc, info = env.step(w)
                done = term or trunc
                jains_list.append(info["jains_global"])
                max_u_list.append(info["max_link_util"] * 100.0)
                drop_list.append(info["drop_rate"] * 100.0)
                # Ước lượng độ trễ hàng đợi tương đối theo M/M/1 proxy trên đỉnh tải
                u_eff = min(info["max_link_util"], 0.96)
                fct_proxy_list.append(2.0 + 1.8 / max(1.0 - u_eff, 0.04))
                tp_list.append(info["throughput_norm"] * float(obs.get("demand_mbps", 10.0)))

        fct_arr = np.asarray(fct_proxy_list, dtype=np.float64)
        tp_arr = np.asarray(tp_list, dtype=np.float64)
        rows.append(
            {
                "architecture": label,
                "snapshot_dir": "DCNGymEnv",
                "total_flows": len(fct_arr),
                "mice_count": len(fct_arr),
                "elephant_count": len(tp_arr),
                "mice_fct_p50_ms": round(float(np.percentile(fct_arr, 50)), 3),
                "mice_fct_p95_ms": round(float(np.percentile(fct_arr, 95)), 3),
                "mice_fct_p99_ms": round(float(np.percentile(fct_arr, 99)), 3),
                "mice_norm_fct_mean": round(float(np.mean(fct_arr) / 2.0), 3),
                "elephant_goodput_mbps": round(float(np.mean(tp_arr)), 3),
                "jains_fairness_link": round(float(np.mean(jains_list)), 4),
                "jains_fairness_flow": round(float(np.mean(jains_list)), 4),
                "p99_link_util_pct": round(float(np.percentile(max_u_list, 99)), 2),
                "peak_link_util_pct": round(float(np.max(max_u_list)), 2),
                "drop_rate_pct": round(float(np.mean(drop_list)), 4),
                # Offline DCNGymEnv không có OVS TCAM / OpenFlow Barrier -> ghi trung thực np.nan (P0.3.3)
                "tcam_peak_rules": np.nan,
                "tts_total_mean_ms": np.nan,
                "tts_total_p95_ms": np.nan,
                "proxy_reordered_pkts": np.nan,
                "proxy_tx_flowcells": np.nan,
                "_mice_fct_series_ms": fct_arr,
                "_ele_tp_series_mbps": tp_arr,
            }
        )

    render_comparison_outputs(rows, out_dir, mode_tag="OFFLINE_SIM_DCNGymEnv")


def main():
    parser = argparse.ArgumentParser(description="WP08 Multi-Architecture Benchmark Comparison")
    parser.add_argument(
        "--runs",
        nargs="+",
        help="Danh sách cặp Label=Thư_mục_snapshot, vd: --runs ECMP=results/ab_s1_ecmp Full=results/ab_s1_full",
    )
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT, help="Thư mục chứa các snapshot Containernet")
    parser.add_argument("--out-dir", default=DEFAULT_REPORTS_DIR, help="Thư mục xuất bảng đối chiếu & biểu đồ")
    parser.add_argument("--offline-sim", action="store_true", help="Chạy benchmark đối chiếu trên DCNGymEnv")
    parser.add_argument("--episodes", type=int, default=12, help="Số episode đánh giá cho --offline-sim")
    args = parser.parse_args()

    if args.offline_sim:
        run_offline_sim_benchmark(args.out_dir, episodes=args.episodes)
        return

    parsed_runs: List[Tuple[str, str]] = []
    if args.runs:
        for item in args.runs:
            if "=" not in item:
                raise ValueError(f"Định dạng --runs không hợp lệ: '{item}'. Cần dạng Label=Path")
            lbl, p = item.split("=", 1)
            parsed_runs.append((lbl.strip(), os.path.abspath(p.strip())))
    else:
        # Tự động tìm tối đa 4 snapshot mới nhất trong results/
        candidates = sorted(
            [
                d
                for d in glob.glob(os.path.join(args.results_root, "*"))
                if os.path.isdir(d) and not os.path.basename(d).startswith(".")
                and os.path.basename(d) not in ("Excel", "digitization_verification")
            ],
            key=os.path.getmtime,
        )
        for d in candidates[-4:]:
            parsed_runs.append((os.path.basename(d), d))

    if not parsed_runs:
        print(f"[!] Không tìm thấy thư mục snapshot thực nghiệm Containernet nào trong {args.results_root}.")
        print("    Chạy `python evaluate/benchmark_compare.py --offline-sim` để thử nghiệm trên môi trường mô phỏng,")
        print("    hoặc truyền `--runs ECMP=<dir1> Full=<dir2>` sau khi chạy Containernet trên Linux.")
        return

    rows = [compute_snapshot_kpis(lbl, path) for lbl, path in parsed_runs]
    render_comparison_outputs(rows, args.out_dir, mode_tag="LIVE_CONTAINERNET")


if __name__ == "__main__":
    main()
