#!/usr/bin/env python3
"""
Tên file: visualize_learning_health.py
Mô tả   : Trực quan hóa tiến hóa Sức khỏe Toàn hệ thống Mạng (Learning Health Evolution)
          phục vụ cả 2 pha thực nghiệm:
          1. Pha 1 (chart_14_live_learning_health_evolution.png): Diễn biến theo cửa sổ
             thời gian (mặc định 5 phút) trong 1 phiên chạy live (đặc biệt hữu ích cho
             --online-from-scratch hoặc --online-finetune).
          2. Pha 2 (chart_15_unseen_6stage_health_progression.png + LEARNING_HEALTH_SUMMARY.md):
             So sánh chuỗi mốc kiểm định trên Unseen Seed (vd: ECMP -> Init -> Early -> Mid -> Final -> BC+PPO),
             tự động bỏ 30s warm-up đầu tiên và kiểm toán độ công bằng tải đầu vào (< 2% lệch).
          Mọi biểu đồ đều kiểm tra sự tồn tại và hợp lệ của từng file CSV trước khi vẽ:
          file nào có thì vẽ panel tương ứng, tuyệt đối không lỗi nếu thiếu file CSV.
"""

import argparse
from datetime import datetime
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def _safe_read_csv(search_dirs: Sequence[str], filename: str) -> pd.DataFrame:
    """Đọc an toàn file CSV đầu tiên tồn tại và có dữ liệu trong search_dirs; trả về DataFrame rỗng nếu thiếu."""
    for d in search_dirs:
        if not d:
            continue
        p = os.path.join(d, filename)
        if os.path.isfile(p) and os.path.getsize(p) > 0:
            try:
                df = pd.read_csv(p)
                if df is not None and not df.empty:
                    return df
            except Exception:
                continue
    return pd.DataFrame()


def _parse_time_seconds(series: pd.Series) -> pd.Series:
    """Chuyển cột timestamp (Unix epoch số thực hoặc chuỗi YYYY-MM-DD HH:MM:SS) sang giây chuẩn, bất biến dtype Pandas."""
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() >= max(1, int(0.5 * len(series))):
        return num.astype(float)
    dt = pd.to_datetime(series, errors="coerce")
    valid = dt.notna()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    if valid.any():
        out.loc[valid] = (dt.loc[valid] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    return out


def _apply_warmup_trim(df: pd.DataFrame, warmup_sec: float, t0_global: Optional[float] = None) -> pd.DataFrame:
    """Cắt bỏ warmup_sec giây đầu tiên theo cột timestamp (nếu có) để tránh nhiễu khởi động ARP/TCP."""
    if df.empty or warmup_sec <= 0.0 or "timestamp" not in df.columns:
        return df
    ts = _parse_time_seconds(df["timestamp"])
    if ts.notna().sum() == 0:
        return df
    t0 = float(t0_global) if t0_global is not None else float(ts.min())
    keep = ts >= (t0 + float(warmup_sec))
    trimmed = df.loc[keep].copy()
    return trimmed if not trimmed.empty else df


def _save_fig_safe(fig, out_path: str, save_fn=None):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if save_fn is not None:
        save_fn(out_path, dpi=300, bbox_inches="tight")
    else:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_stage_health_summary(stage_dir: str, warmup_sec: float = 30.0) -> Dict[str, Optional[float]]:
    """
    Trích xuất toàn bộ KPI sức khỏe hệ thống từ 1 thư mục kết quả (an toàn khi thiếu bất kỳ CSV nào).
    """
    dirs = [stage_dir]
    fl = _safe_read_csv(dirs, "completed_flows_dataset.csv")
    kpi = _safe_read_csv(dirs, "network_evaluation_kpis.csv")
    qdf = _safe_read_csv(dirs, "queue_occupancy_ecn.csv")
    ldf = _safe_read_csv(dirs, "link_utilization_telemetry.csv")
    gdf = _safe_read_csv(dirs, "gat_ppo_decisions.csv")

    # Cắt warm-up độc lập theo mốc bắt đầu của từng file CSV (bất biến với độ lệch múi giờ UTC vs local-time string)
    fl = _apply_warmup_trim(fl, warmup_sec, None)
    kpi = _apply_warmup_trim(kpi, warmup_sec, None)
    qdf = _apply_warmup_trim(qdf, warmup_sec, None)
    ldf = _apply_warmup_trim(ldf, warmup_sec, None)
    gdf = _apply_warmup_trim(gdf, warmup_sec, None)

    out: Dict[str, Optional[float]] = {
        "n_flows": None,
        "mice_fct_mean_ms": None,
        "mice_fct_p50_ms": None,
        "mice_fct_p95_ms": None,
        "ele_goodput_mean_mbps": None,
        "ele_goodput_p50_mbps": None,
        "mean_drops": None,
        "ecn_marked_total": None,
        "queue_p95_kb": None,
        "link_util_mean_pct": None,
        "link_util_p95_pct": None,
        "jain_core_agg": None,
        "gat_acc_spread05_pct": None,
        "gat_pressure_red_pct": None,
    }

    if not fl.empty and {"sbytes", "dbytes", "dur"}.issubset(fl.columns):
        tot_b = pd.to_numeric(fl["sbytes"], errors="coerce").fillna(0.0) + pd.to_numeric(fl["dbytes"], errors="coerce").fillna(0.0)
        dur_s = pd.to_numeric(fl["dur"], errors="coerce")
        valid = dur_s.notna() & (dur_s > 0)
        out["n_flows"] = float(valid.sum())
        mice_ms = (dur_s[valid & (tot_b < 65536)] * 1000.0).dropna()
        if len(mice_ms) > 0:
            out["mice_fct_mean_ms"] = float(mice_ms.mean())
            out["mice_fct_p50_ms"] = float(mice_ms.median())
            out["mice_fct_p95_ms"] = float(mice_ms.quantile(0.95))
        ele_mask = valid & (tot_b >= 65536)
        if ele_mask.any():
            gp = (tot_b[ele_mask] * 8.0) / (dur_s[ele_mask].clip(lower=1e-4) * 1e6)
            gp = gp.replace([np.inf, -np.inf], np.nan).dropna()
            if len(gp) > 0:
                out["ele_goodput_mean_mbps"] = float(gp.mean())
                out["ele_goodput_p50_mbps"] = float(gp.median())

    if not kpi.empty:
        if "total_network_drops" in kpi.columns:
            s = pd.to_numeric(kpi["total_network_drops"], errors="coerce").dropna()
            if len(s) > 0:
                out["mean_drops"] = float(s.mean())
        for jc in ("jains_active_core_agg", "jains_fairness_index"):
            if jc in kpi.columns:
                s = pd.to_numeric(kpi[jc], errors="coerce").dropna()
                if len(s) > 0:
                    out["jain_core_agg"] = float(s.mean())
                    break

    if not qdf.empty:
        if "backlog_bytes" in qdf.columns:
            s = pd.to_numeric(qdf["backlog_bytes"], errors="coerce").dropna()
            s_act = s[s > 0]
            if len(s_act) > 0:
                out["queue_p95_kb"] = float(s_act.quantile(0.95) / 1024.0)
            elif len(s) > 0:
                out["queue_p95_kb"] = float(s.quantile(0.95) / 1024.0)
        if "ecn_marked" in qdf.columns:
            s = pd.to_numeric(qdf["ecn_marked"], errors="coerce").dropna()
            if len(s) > 0:
                # Tổng số gói đánh dấu ECN tăng thêm (phân tách đúng theo interface + qdisc_kind tránh trùng htb/netem/red)
                if "interface" in qdf.columns:
                    grp_cols = ["interface", "qdisc_kind"] if "qdisc_kind" in qdf.columns else ["interface"]
                    tot_ecn = 0.0
                    for _, grp in qdf.groupby(grp_cols):
                        ev = pd.to_numeric(grp["ecn_marked"], errors="coerce").dropna()
                        if len(ev) >= 2:
                            tot_ecn += max(0.0, float(ev.iloc[-1] - ev.iloc[0]))
                    out["ecn_marked_total"] = float(tot_ecn)
                else:
                    out["ecn_marked_total"] = float(max(0.0, s.iloc[-1] - s.iloc[0]))

    if not ldf.empty and "utilization_pct" in ldf.columns:
        s = pd.to_numeric(ldf["utilization_pct"], errors="coerce").dropna()
        if len(s) > 0:
            out["link_util_mean_pct"] = float(s.mean())
            out["link_util_p95_pct"] = float(s.quantile(0.95))

    if not gdf.empty and "is_elephant" in gdf.columns:
        ele_g = gdf[pd.to_numeric(gdf["is_elephant"], errors="coerce") == 1].copy()
        if not ele_g.empty:
            if {"picked_best_path", "cand_util_spread"}.issubset(ele_g.columns):
                sp = pd.to_numeric(ele_g["cand_util_spread"], errors="coerce")
                pb = pd.to_numeric(ele_g["picked_best_path"], errors="coerce")
                mask = (sp >= 0.05) & pb.notna()
                if mask.any():
                    out["gat_acc_spread05_pct"] = float(pb[mask].mean() * 100.0)
            if {"weighted_chosen_pressure", "uniform_pressure"}.issubset(ele_g.columns):
                wp = pd.to_numeric(ele_g["weighted_chosen_pressure"], errors="coerce")
                up = pd.to_numeric(ele_g["uniform_pressure"], errors="coerce")
                mask = (up > 1e-6) & wp.notna()
                if mask.any():
                    out["gat_pressure_red_pct"] = float((1.0 - wp[mask].mean() / up[mask].mean()) * 100.0)

    return out


def plot_live_learning_health_evolution(
    search_dirs: Sequence[str],
    out_dir: str,
    window_min: float = 5.0,
    gold_dir: Optional[str] = None,
    save_fn=None,
) -> Optional[str]:
    """
    Vẽ biểu đồ Pha 1 (chart_14_live_learning_health_evolution.png):
    Diễn biến sức khỏe toàn hệ thống mạng theo cửa sổ thời gian (window_min phút).
    Chỉ dựng các panel mà file CSV tương ứng thực sự tồn tại & có dữ liệu (không bao giờ lỗi khi thiếu CSV).
    """
    fl = _safe_read_csv(search_dirs, "completed_flows_dataset.csv")
    kpi = _safe_read_csv(search_dirs, "network_evaluation_kpis.csv")
    qdf = _safe_read_csv(search_dirs, "queue_occupancy_ecn.csv")
    ldf = _safe_read_csv(search_dirs, "link_utilization_telemetry.csv")
    gdf = _safe_read_csv(search_dirs, "gat_ppo_decisions.csv")
    onl = _safe_read_csv(search_dirs, "online_finetune_history.csv")

    gold_stats = compute_stage_health_summary(gold_dir, warmup_sec=30.0) if (gold_dir and os.path.isdir(gold_dir)) else {}

    has_any_ts = any(
        (not d.empty) and ("timestamp" in d.columns) and (_parse_time_seconds(d["timestamp"]).notna().sum() > 0)
        for d in (fl, kpi, qdf, ldf, gdf, onl)
    )
    if not has_any_ts:
        print("  [i] Bỏ qua chart_14_live_learning_health_evolution.png (chưa có file CSV có cột timestamp).")
        return None

    def _add_bin(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "timestamp" not in df.columns:
            return pd.DataFrame()
        ts = _parse_time_seconds(df["timestamp"])
        valid = ts.notna()
        if not valid.any():
            return pd.DataFrame()
        out_df = df.loc[valid].copy()
        t0_local = float(ts.loc[valid].min())
        rel_min = (ts.loc[valid] - t0_local) / 60.0
        out_df["_bin_min"] = (np.floor(rel_min / float(window_min)) + 0.5) * float(window_min)
        # Bỏ bin đuôi thiếu mẫu (< 15% trung vị số mẫu mỗi bin) để tránh tụt giả về 0 ở cuối phiên
        counts = out_df["_bin_min"].value_counts()
        if len(counts) >= 3:
            last_bin = counts.index.max()
            med_cnt = float(counts.iloc[:-1].median()) if len(counts) > 1 else float(counts.median())
            if counts.loc[last_bin] < max(2, 0.15 * med_cnt):
                out_df = out_df[out_df["_bin_min"] < last_bin].copy()
        return out_df

    fl_b = _add_bin(fl)
    kpi_b = _add_bin(kpi)
    qdf_b = _add_bin(qdf)
    ldf_b = _add_bin(ldf)
    gdf_b = _add_bin(gdf)
    onl_b = _add_bin(onl)

    panels = []

    # Panel 1: Online R5 Reward & GAT Push/Pull Accuracy (%)
    has_onl = not onl_b.empty and "mean_reward" in onl_b.columns
    has_gat_acc = not gdf_b.empty and {"is_elephant", "picked_best_path", "cand_util_spread"}.issubset(gdf_b.columns)
    if has_onl or has_gat_acc:
        def _draw_p1(ax):
            if has_onl:
                g = onl_b.groupby("_bin_min")["mean_reward"].mean()
                ax.plot(g.index, g.values, color="#2980B9", marker="o", lw=2.2, label="Online R5 Reward (Left)")
                ax.set_ylabel("Mean R5 Reward", color="#2980B9")
            if has_gat_acc:
                ele = gdf_b[pd.to_numeric(gdf_b["is_elephant"], errors="coerce") == 1].copy()
                sp = pd.to_numeric(ele["cand_util_spread"], errors="coerce")
                pb = pd.to_numeric(ele["picked_best_path"], errors="coerce")
                ele = ele.loc[(sp >= 0.05) & pb.notna()].copy()
                ele["_pb"] = pb.loc[ele.index] * 100.0
                if not ele.empty:
                    ga = ele.groupby("_bin_min")["_pb"].mean()
                    ax_r = ax.twinx() if has_onl else ax
                    ax_r.plot(ga.index, ga.values, color="#27AE60", marker="s", ls="--", lw=2.2, label="GAT Best-Branch Acc % (Spread≥5%)")
                    ax_r.set_ylabel("Routing Accuracy (%)", color="#27AE60")
                    ax_r.set_ylim(0, 108)
                    if has_onl:
                        ax_r.legend(loc="lower right", fontsize=8)
            ax.set_title("Tiến hóa Học lực AI: R5 Reward & Độ chính xác Né nghẽn", fontweight="bold", fontsize=10.5)
            ax.set_xlabel("Thời gian thực nghiệm (Phút)")
            ax.legend(loc="upper left", fontsize=8)
            ax.grid(True, ls=":", alpha=0.45)
        panels.append(_draw_p1)

    # Panel 2 & 3: Mice FCT & Elephant Goodput (từ completed_flows_dataset.csv)
    if not fl_b.empty and {"sbytes", "dbytes", "dur"}.issubset(fl_b.columns):
        tot_b = pd.to_numeric(fl_b["sbytes"], errors="coerce").fillna(0.0) + pd.to_numeric(fl_b["dbytes"], errors="coerce").fillna(0.0)
        dur_s = pd.to_numeric(fl_b["dur"], errors="coerce")
        fl_b["_tot_b"] = tot_b
        fl_b["_dur_ms"] = dur_s * 1000.0
        mice_df = fl_b[(fl_b["_tot_b"] < 65536) & (fl_b["_dur_ms"] > 0)].copy()
        ele_df = fl_b[(fl_b["_tot_b"] >= 65536) & (dur_s > 0)].copy()
        if not ele_df.empty:
            ele_df["_gp"] = (ele_df["_tot_b"] * 8.0) / (dur_s.loc[ele_df.index].clip(lower=1e-4) * 1e6)

        if not mice_df.empty:
            def _draw_mice(ax):
                g50 = mice_df.groupby("_bin_min")["_dur_ms"].median()
                g95 = mice_df.groupby("_bin_min")["_dur_ms"].quantile(0.95)
                ax.plot(g50.index, g50.values, color="#16A085", marker="o", lw=2.2, label="Mice FCT P50 (ms)")
                ax.plot(g95.index, g95.values, color="#E67E22", marker="^", ls="--", lw=2.0, label="Mice FCT P95 (ms)")
                if gold_stats.get("mice_fct_p50_ms") is not None:
                    ax.axhline(gold_stats["mice_fct_p50_ms"], color="#0066CC", ls=":", lw=1.6, label=f"BC+PPO P50 ({gold_stats['mice_fct_p50_ms']:.1f}ms)")
                ax.set_title("Sức khỏe Luồng Chuột: Mice FCT theo Thời gian (Thấp tốt)", fontweight="bold", fontsize=10.5)
                ax.set_xlabel("Thời gian thực nghiệm (Phút)")
                ax.set_ylabel("FCT (ms)")
                ax.legend(loc="best", fontsize=8)
                ax.grid(True, ls=":", alpha=0.45)
            panels.append(_draw_mice)

        if not ele_df.empty:
            def _draw_ele(ax):
                gm = ele_df.groupby("_bin_min")["_gp"].mean()
                g50 = ele_df.groupby("_bin_min")["_gp"].median()
                ax.plot(gm.index, gm.values, color="#2E86C1", marker="o", lw=2.2, label="Elephant Goodput Mean (Mbps)")
                ax.plot(g50.index, g50.values, color="#8E44AD", marker="s", ls="--", lw=1.9, label="Elephant Goodput P50 (Mbps)")
                if gold_stats.get("ele_goodput_mean_mbps") is not None:
                    ax.axhline(gold_stats["ele_goodput_mean_mbps"], color="#27AE60", ls=":", lw=1.6, label=f"BC+PPO Mean ({gold_stats['ele_goodput_mean_mbps']:.2f} Mbps)")
                ax.set_title("Sức khỏe Luồng Voi: Elephant Goodput (Cao tốt)", fontweight="bold", fontsize=10.5)
                ax.set_xlabel("Thời gian thực nghiệm (Phút)")
                ax.set_ylabel("Goodput (Mbps)")
                ax.legend(loc="best", fontsize=8)
                ax.grid(True, ls=":", alpha=0.45)
            panels.append(_draw_ele)

    # Panel 4: Packet Drops & ECN Marking Rate
    has_drops = not kpi_b.empty and "total_network_drops" in kpi_b.columns
    has_ecn = not qdf_b.empty and "ecn_marked" in qdf_b.columns
    if has_drops or has_ecn:
        def _draw_drop_ecn(ax):
            h_all, l_all = [], []
            if has_drops:
                gd = kpi_b.groupby("_bin_min")["total_network_drops"].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())
                ln = ax.plot(gd.index, gd.values, color="#C0392B", marker="o", lw=2.2, label="Mean Network Drops / tick")
                h_all.extend(ln); l_all.append("Mean Network Drops / tick")
                ax.set_ylabel("Drops / tick", color="#C0392B")
            if has_ecn:
                q_tmp = qdf_b.copy()
                q_tmp["_ecn"] = pd.to_numeric(q_tmp["ecn_marked"], errors="coerce").fillna(0.0)
                if "interface" in q_tmp.columns:
                    grp_cols = ["interface", "qdisc_kind"] if "qdisc_kind" in q_tmp.columns else ["interface"]
                    q_tmp["_decn"] = q_tmp.groupby(grp_cols)["_ecn"].diff().clip(lower=0.0).fillna(0.0)
                else:
                    q_tmp["_decn"] = q_tmp["_ecn"].diff().clip(lower=0.0).fillna(0.0)
                ge = q_tmp.groupby("_bin_min")["_decn"].sum()
                ax_r = ax.twinx() if has_drops else ax
                bar = ax_r.bar(ge.index, ge.values, width=max(window_min * 0.45, 0.4), color="#F39C12", alpha=0.35, label="ECN CE Packets / bin")
                h_all.append(bar); l_all.append("ECN CE Packets / bin")
                ax_r.set_ylabel("ECN Marked Packets", color="#B9770E")
            ax.set_title("Mức độ Nghẽn: Packet Drops & ECN Marking", fontweight="bold", fontsize=10.5)
            ax.set_xlabel("Thời gian thực nghiệm (Phút)")
            ax.legend(h_all, l_all, loc="upper right", fontsize=8, frameon=True)
            ax.grid(True, ls=":", alpha=0.45)
        panels.append(_draw_drop_ecn)

    # Panel 5: Link Utilization & Active Queue Depth (lọc backlog > 0 để tránh 95% cổng rỗi kéo P95 về 0)
    has_util = not ldf_b.empty and "utilization_pct" in ldf_b.columns
    has_q = not qdf_b.empty and "backlog_bytes" in qdf_b.columns
    if has_util or has_q:
        def _draw_uq(ax):
            h_all, l_all = [], []
            if has_util:
                gu = ldf_b.groupby("_bin_min")["utilization_pct"].apply(lambda s: pd.to_numeric(s, errors="coerce").quantile(0.95))
                gm = ldf_b.groupby("_bin_min")["utilization_pct"].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())
                ln1 = ax.plot(gu.index, gu.values, color="#D35400", marker="o", lw=2.2, label="Link Util P95 (%)")
                ln2 = ax.plot(gm.index, gm.values, color="#5DADE2", marker="s", ls="--", lw=1.8, label="Link Util Mean (%)")
                h_all.extend(ln1 + ln2); l_all.extend(["Link Util P95 (%)", "Link Util Mean (%)"])
                ax.set_ylabel("Link Utilization (%)")
            if has_q:
                q_vals = pd.to_numeric(qdf_b["backlog_bytes"], errors="coerce").fillna(0.0)
                q_act = qdf_b.loc[q_vals > 0].copy()
                if not q_act.empty:
                    gq = q_act.groupby("_bin_min")["backlog_bytes"].apply(lambda s: pd.to_numeric(s, errors="coerce").quantile(0.95) / 1024.0)
                    q_lbl = "Active Queue P95 (KB)"
                else:
                    gq = qdf_b.groupby("_bin_min")["backlog_bytes"].apply(lambda s: pd.to_numeric(s, errors="coerce").quantile(0.95) / 1024.0)
                    q_lbl = "Queue Backlog P95 (KB)"
                ax_r = ax.twinx() if has_util else ax
                ln3 = ax_r.plot(gq.index, gq.values, color="#8E44AD", marker="^", ls="-.", lw=1.9, label=q_lbl)
                h_all.extend(ln3); l_all.append(q_lbl)
                ax_r.set_ylabel(q_lbl, color="#8E44AD")
            ax.set_title("Áp lực Hạ tầng: Tải Liên kết (%) & Hàng đợi OVS (KB)", fontweight="bold", fontsize=10.5)
            ax.set_xlabel("Thời gian thực nghiệm (Phút)")
            ax.legend(h_all, l_all, loc="center right", fontsize=7.8, frameon=True)
            ax.grid(True, ls=":", alpha=0.45)
        panels.append(_draw_uq)

    # Panel 6: Jain's Fairness & Online Sigma/KL
    has_jain = not kpi_b.empty and any(c in kpi_b.columns for c in ("jains_active_core_agg", "jains_fairness_index"))
    has_sig = not onl_b.empty and "sigma" in onl_b.columns
    if has_jain or has_sig:
        def _draw_js(ax):
            h_all, l_all = [], []
            if has_jain:
                jcol = "jains_active_core_agg" if "jains_active_core_agg" in kpi_b.columns else "jains_fairness_index"
                gj = kpi_b.groupby("_bin_min")[jcol].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())
                ln1 = ax.plot(gj.index, gj.values, color="#1E8449", marker="o", lw=2.2, label="Jain's Fairness Active Core-Agg")
                h_all.extend(ln1); l_all.append("Jain's Fairness Active Core-Agg")
                ax.set_ylabel("Jain's Fairness", color="#1E8449")
                ax.set_ylim(0.0, 1.08)
            if has_sig:
                gs = onl_b.groupby("_bin_min")["sigma"].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())
                ax_r = ax.twinx() if has_jain else ax
                ln2 = ax_r.plot(gs.index, gs.values, color="#7D3C98", marker="d", ls="--", lw=1.8, label="Exploration Sigma (Right)")
                h_all.extend(ln2); l_all.append("Exploration Sigma (Right)")
                ax_r.set_ylabel("Policy Sigma", color="#7D3C98")
            ax.set_title("Cân bằng Tải (Jain) & Độ Thám hiểm Chính sách (Sigma)", fontweight="bold", fontsize=10.5)
            ax.set_xlabel("Thời gian thực nghiệm (Phút)")
            ax.legend(h_all, l_all, loc="lower left", fontsize=8, frameon=True)
            ax.grid(True, ls=":", alpha=0.45)
        panels.append(_draw_js)

    if not panels:
        print("  [i] Bỏ qua chart_14_live_learning_health_evolution.png (không đủ cột dữ liệu hợp lệ).")
        return None

    n_p = len(panels)
    ncols = 2 if n_p <= 4 else 3
    nrows = int(math.ceil(n_p / float(ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for i, draw_fn in enumerate(panels):
        draw_fn(axes_flat[i])
    for j in range(n_p, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.suptitle(
        f"DIỄN BIẾN SỨC KHỎE TOÀN HỆ THỐNG MẠNG THEO THỜI GIAN (CỬA SỔ {window_min:g} PHÚT)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = os.path.join(out_dir, "chart_14_live_learning_health_evolution.png")
    _save_fig_safe(fig, out_path, save_fn=save_fn)
    print(f"  [+] Đã lưu biểu đồ sức khỏe mạng theo thời gian: {out_path}")
    return out_path


def compute_stage_time_series(
    stage_dir: str,
    warmup_sec: float = 30.0,
    bin_sec: float = 15.0,
) -> Dict[str, pd.Series]:
    """
    Trích xuất chuỗi thời gian theo cửa sổ trượt (bin_sec giây) sau khi bỏ warmup_sec đầu tiên
    cho 1 thư mục mốc Pha 2 (mỗi chỉ số trả về pd.Series có index là thời gian tính bằng Phút).
    An toàn tuyệt đối khi thiếu bất kỳ tệp CSV nào.
    """
    bin_sec = max(float(bin_sec), 1.0)
    warmup_sec = max(float(warmup_sec), 0.0)
    series_map: Dict[str, pd.Series] = {}

    def _bin_df(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "timestamp" not in df.columns:
            return pd.DataFrame()
        ts = _parse_time_seconds(df["timestamp"])
        valid = ts.notna()
        if not valid.any():
            return pd.DataFrame()
        t0 = float(ts.loc[valid].min())
        rel_s = ts.loc[valid] - t0
        keep = rel_s >= warmup_sec
        if not keep.any():
            return pd.DataFrame()
        out_df = df.loc[valid].loc[keep].copy()
        rs = rel_s.loc[keep]
        b_idx = np.floor((rs - warmup_sec) / bin_sec)
        out_df["_t_min"] = (warmup_sec + (b_idx + 0.5) * bin_sec) / 60.0
        # Loại bin đuôi thiếu mẫu (< 15% trung vị số mẫu/bin) tránh tụt giả ở giây cuối
        counts = out_df["_t_min"].value_counts()
        if len(counts) >= 3:
            last_b = counts.index.max()
            med_c = float(counts.drop(index=last_b).median())
            if counts.loc[last_b] < max(2, 0.15 * med_c):
                out_df = out_df[out_df["_t_min"] < last_b].copy()
        return out_df

    fl = _bin_df(_safe_read_csv([stage_dir], "completed_flows_dataset.csv"))
    if not fl.empty and {"sbytes", "dbytes", "dur"}.issubset(fl.columns):
        tot_b = pd.to_numeric(fl["sbytes"], errors="coerce").fillna(0.0) + pd.to_numeric(fl["dbytes"], errors="coerce").fillna(0.0)
        dur_s = pd.to_numeric(fl["dur"], errors="coerce")
        fl["_tot_b"] = tot_b
        fl["_dur_ms"] = dur_s * 1000.0
        mice = fl[(fl["_tot_b"] < 65536) & (fl["_dur_ms"] > 0)]
        if not mice.empty:
            series_map["mice_fct_p50_ms"] = mice.groupby("_t_min")["_dur_ms"].median().sort_index()
            series_map["mice_fct_p95_ms"] = mice.groupby("_t_min")["_dur_ms"].quantile(0.95).sort_index()
        ele = fl[(fl["_tot_b"] >= 65536) & (dur_s > 0)].copy()
        if not ele.empty:
            ele["_gp"] = (ele["_tot_b"] * 8.0) / (dur_s.loc[ele.index].clip(lower=1e-4) * 1e6)
            series_map["ele_goodput_mean_mbps"] = ele.groupby("_t_min")["_gp"].mean().sort_index()

    gdf = _bin_df(_safe_read_csv([stage_dir], "gat_ppo_decisions.csv"))
    if not gdf.empty and {"is_elephant", "picked_best_path", "cand_util_spread"}.issubset(gdf.columns):
        ele_g = gdf[pd.to_numeric(gdf["is_elephant"], errors="coerce") == 1].copy()
        if not ele_g.empty:
            sp = pd.to_numeric(ele_g["cand_util_spread"], errors="coerce")
            pb = pd.to_numeric(ele_g["picked_best_path"], errors="coerce")
            m = (sp >= 0.05) & pb.notna()
            if m.any():
                sub_g = ele_g.loc[m].copy()
                sub_g["_acc"] = pb.loc[m] * 100.0
                series_map["gat_acc_spread05_pct"] = sub_g.groupby("_t_min")["_acc"].mean().sort_index()

    kpi = _bin_df(_safe_read_csv([stage_dir], "network_evaluation_kpis.csv"))
    if not kpi.empty:
        if "total_network_drops" in kpi.columns:
            kpi["_dr"] = pd.to_numeric(kpi["total_network_drops"], errors="coerce")
            s_dr = kpi.groupby("_t_min")["_dr"].mean().dropna().sort_index()
            if not s_dr.empty:
                series_map["mean_drops"] = s_dr
        if "total_network_throughput_mbps" in kpi.columns:
            kpi["_th"] = pd.to_numeric(kpi["total_network_throughput_mbps"], errors="coerce")
            s_th = kpi.groupby("_t_min")["_th"].mean().dropna().sort_index()
            if not s_th.empty:
                series_map["throughput_mbps"] = s_th
        jcol = "jains_active_core_agg" if "jains_active_core_agg" in kpi.columns else (
            "jains_fairness_index" if "jains_fairness_index" in kpi.columns else None
        )
        if jcol is not None:
            kpi["_jn"] = pd.to_numeric(kpi[jcol], errors="coerce")
            s_jn = kpi.groupby("_t_min")["_jn"].mean().dropna().sort_index()
            if not s_jn.empty:
                series_map["jain_core_agg"] = s_jn

    qdf = _bin_df(_safe_read_csv([stage_dir], "queue_occupancy_ecn.csv"))
    if not qdf.empty:
        if "backlog_bytes" in qdf.columns:
            qdf["_bq"] = pd.to_numeric(qdf["backlog_bytes"], errors="coerce").fillna(0.0)
            q_act = qdf[qdf["_bq"] > 0]
            q_src = q_act if not q_act.empty else qdf
            s_q = (q_src.groupby("_t_min")["_bq"].quantile(0.95) / 1024.0).dropna().sort_index()
            if not s_q.empty:
                series_map["queue_p95_kb"] = s_q
        if "ecn_marked" in qdf.columns:
            qdf["_ecn"] = pd.to_numeric(qdf["ecn_marked"], errors="coerce").fillna(0.0)
            if "interface" in qdf.columns:
                grp_cols = ["interface", "qdisc_kind"] if "qdisc_kind" in qdf.columns else ["interface"]
                qdf["_decn"] = qdf.groupby(grp_cols)["_ecn"].diff().clip(lower=0.0).fillna(0.0)
            else:
                qdf["_decn"] = qdf["_ecn"].diff().clip(lower=0.0).fillna(0.0)
            s_e = qdf.groupby("_t_min")["_decn"].sum().dropna().sort_index()
            if not s_e.empty:
                series_map["ecn_ce_per_bin"] = s_e

    return series_map


def plot_unseen_progression_comparison(
    stage_specs: Sequence[Tuple[str, str]],
    out_dir: str,
    warmup_sec: float = 30.0,
    bin_sec: float = 15.0,
    save_fn=None,
) -> Optional[str]:
    """
    Vẽ bộ biểu đồ đường theo thời gian cho Pha 2 (mỗi chỉ số 1 tệp ảnh 300 DPI riêng biệt,
    mỗi mốc là 1 đường cong theo thời gian) & xuất LEARNING_HEALTH_SUMMARY.md.
    An toàn tuyệt đối khi bất kỳ mốc nào thiếu 1 hoặc nhiều file CSV.
    """
    if not stage_specs:
        return None

    os.makedirs(out_dir, exist_ok=True)
    labels = [lbl for lbl, _ in stage_specs]
    summaries = [compute_stage_health_summary(d, warmup_sec=warmup_sec) for _, d in stage_specs]
    ts_list = [compute_stage_time_series(d, warmup_sec=warmup_sec, bin_sec=bin_sec) for _, d in stage_specs]

    # Kiểm toán độ công bằng tải đầu vào (Offered Load Parity Audit)
    flow_counts = [s["n_flows"] for s in summaries if s["n_flows"] is not None]
    parity_note = "N/A"
    if len(flow_counts) >= 2 and min(flow_counts) > 0:
        spread_pct = (max(flow_counts) - min(flow_counts)) / float(np.mean(flow_counts)) * 100.0
        parity_note = f"Chênh lệch số luồng giữa các mốc: {spread_pct:.2f}% ({'ĐẠT < 3%' if spread_pct < 3.0 else 'CẢNH BÁO >= 3%'})"
        print(f"  [AUDIT] {parity_note}")

    # Bảng màu + marker + nét vẽ phân biệt rõ ràng cho tối đa 8 mốc
    line_styles = [
        ("#C0392B", "--", "o", 2.1),  # Mốc 1 (Pure ECMP)
        ("#E67E22", "-.", "s", 2.0),  # Mốc 2 (Init)
        ("#D4AC0D", ":",  "^", 2.1),  # Mốc 3 (Early)
        ("#16A085", "-",  "D", 2.1),  # Mốc 4 (Mid)
        ("#2980B9", "-",  "v", 2.2),  # Mốc 5 (Best)
        ("#27AE60", "-",  "*", 2.5),  # Mốc 6 (BC+PPO R5v2)
        ("#8E44AD", "--", "P", 2.0),
        ("#34495E", ":",  "X", 2.0),
    ]

    # Mỗi phần tử: (key, filename, title, ylabel, summary_key, fmt_decimals, ylim_or_none)
    chart_defs = [
        ("mice_fct_p50_ms", "chart_15a_mice_fct_p50_over_time.png", "Mice FCT Trung vị (P50) theo Thời gian — Thấp tốt", "Mice FCT P50 (ms)", "mice_fct_p50_ms", 1, None),
        ("mice_fct_p95_ms", "chart_15b_mice_fct_p95_over_time.png", "Mice FCT Đuôi (P95) theo Thời gian — Thấp tốt", "Mice FCT P95 (ms)", "mice_fct_p95_ms", 1, None),
        ("ele_goodput_mean_mbps", "chart_15c_elephant_goodput_over_time.png", "Thông lượng Luồng Voi (Elephant Goodput Mean) theo Thời gian — Cao tốt", "Elephant Goodput (Mbps)", "ele_goodput_mean_mbps", 2, None),
        ("gat_acc_spread05_pct", "chart_15d_gat_accuracy_over_time.png", "Độ chính xác Né nghẽn GAT+PPO (Spread ≥ 5%) theo Thời gian — Cao tốt", "Routing Accuracy (%)", "gat_acc_spread05_pct", 1, (-2.0, 108.0)),
        ("mean_drops", "chart_15e_packet_drops_over_time.png", "Tỷ lệ Rớt gói (Packet Drops / tick) theo Thời gian — Thấp tốt", "Mean Drops / tick", "mean_drops", 2, None),
        ("queue_p95_kb", "chart_15f_active_queue_depth_over_time.png", "Độ sâu Hàng đợi OVS Đang hoạt động (Active Queue P95) theo Thời gian — Thấp tốt", "Active Queue P95 (KB)", "queue_p95_kb", 1, None),
        ("jain_core_agg", "chart_15g_jains_fairness_over_time.png", "Chỉ số Công bằng Jain's Fairness (Active Core-Agg) theo Thời gian — Cao tốt", "Jain's Fairness Index", "jain_core_agg", 3, (0.0, 1.05)),
        ("throughput_mbps", "chart_15h_network_throughput_over_time.png", "Tổng Thông lượng Toàn mạng (Throughput) theo Thời gian — Cao tốt", "Throughput (Mbps)", "mean_throughput_mbps", 2, None),
        ("ecn_ce_per_bin", "chart_15i_ecn_marking_over_time.png", "Số gói Cảnh báo Nghẽn ECN (CE Packets / cửa sổ) theo Thời gian", "ECN Marked Packets / bin", "ecn_marked_total", 0, None),
    ]

    saved_paths: List[str] = []
    for key, fname, title, ylabel, sum_key, dec, ylim in chart_defs:
        has_any = any((key in ts_m) and (not ts_m[key].empty) for ts_m in ts_list)
        if not has_any:
            continue

        fig, ax = plt.subplots(figsize=(11.2, 5.6))
        for i, (lbl, ts_m, s_m) in enumerate(zip(labels, ts_list, summaries)):
            ser = ts_m.get(key)
            if ser is None or ser.empty:
                continue
            col, ls, mk, lw = line_styles[i % len(line_styles)]
            ov = s_m.get(sum_key)
            if ov is not None:
                ov_str = f"{ov:,.0f}" if dec == 0 else f"{ov:.{dec}f}"
                leg_lbl = f"{lbl} ({ov_str})"
            else:
                leg_lbl = lbl
            ax.plot(
                ser.index.values,
                ser.values,
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=5.2 if mk != "*" else 7.2,
                linewidth=lw,
                alpha=0.92,
                label=leg_lbl,
            )

        ax.set_title(
            f"{title}\n(Unseen Seed | Bỏ {warmup_sec:.0f}s warm-up | Cửa sổ {bin_sec:g}s | {parity_note})",
            fontsize=11.5,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Thời gian thực nghiệm (Phút)", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.grid(True, ls=":", alpha=0.55)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=min(3, max(1, len(labels))),
            fontsize=9.2,
            frameon=True,
        )
        plt.tight_layout()
        out_png = os.path.join(out_dir, fname)
        _save_fig_safe(fig, out_png, save_fn=save_fn)
        saved_paths.append(out_png)
        print(f"  [+] Đã lưu biểu đồ đường: {out_png}")

    if not saved_paths:
        print("  [i] Bỏ qua bộ biểu đồ chart_15a..i (không tìm thấy dữ liệu CSV hợp lệ ở các thư mục mốc).")
        return None

    # Xuất bảng tóm tắt Markdown
    md_path = os.path.join(out_dir, "LEARNING_HEALTH_SUMMARY.md")
    with open(md_path, "w", encoding="utf-8") as mf:
        mf.write("# Tóm tắt Tiến hóa Sức khỏe Hệ thống Mạng (Unseen Seed Evaluation)\n\n")
        mf.write(f"- **Thời điểm tạo:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        mf.write(f"- **Warm-up bỏ qua:** `{warmup_sec:.0f}s` đầu mỗi mốc | **Cửa sổ vẽ đường:** `{bin_sec:g}s`\n")
        mf.write(f"- **Kiểm toán công bằng tải đầu vào:** {parity_note}\n\n")
        mf.write("| Mốc đánh giá | Số luồng | Mice FCT Mean / P50 / P95 (ms) | Ele Goodput Mean / P50 (Mbps) | GAT Acc ≥5% (%) | Drops/tick | Active Queue P95 (KB) | Jain Core-Agg |\n")
        mf.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        def _f(v, d=2):
            return "N/A" if v is None else f"{v:.{d}f}"
        for lbl, s in zip(labels, summaries):
            n_fl_str = "N/A" if s["n_flows"] is None else f"{int(s['n_flows']):,}"
            mf.write(
                f"| **{lbl}** | {n_fl_str} | "
                f"{_f(s['mice_fct_mean_ms'],1)} / {_f(s['mice_fct_p50_ms'],1)} / {_f(s['mice_fct_p95_ms'],1)} | "
                f"{_f(s['ele_goodput_mean_mbps'],2)} / {_f(s['ele_goodput_p50_mbps'],2)} | "
                f"{_f(s['gat_acc_spread05_pct'],1)} | {_f(s['mean_drops'],3)} | "
                f"{_f(s['queue_p95_kb'],1)} | {_f(s['jain_core_agg'],4)} |\n"
            )
    print(f"  [+] Đã xuất bảng tổng hợp: {md_path}")
    return saved_paths[0]


def parse_progression_args(items: Sequence[str]) -> List[Tuple[str, str]]:
    specs = []
    for raw in items:
        if "=" in raw:
            lbl, path = raw.split("=", 1)
            specs.append((lbl.strip(), os.path.abspath(path.strip())))
        else:
            p = os.path.abspath(raw.strip())
            specs.append((os.path.basename(p), p))
    return specs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Trực quan hóa Tiến hóa Sức khỏe Mạng (Pha 1 Live & Pha 2 Unseen Progression)")
    parser.add_argument("--scratch", default=None, help="Thư mục kết quả phiên chạy Pha 1 (vẽ chart_14 theo cửa sổ trượt)")
    parser.add_argument("--gold-dir", default=None, help="Thư mục chuẩn BC+PPO để vẽ đường ngang đối chiếu trên chart_14")
    parser.add_argument("--window-min", type=float, default=5.0, help="Kích thước cửa sổ thời gian (phút) cho chart_14 (mặc định: 5.0)")
    parser.add_argument("--progression", nargs="*", default=None, help="Danh sách mốc Pha 2 dạng Label=Path (vd ECMP=results/... Init=results/... BC_PPO=results/...)")
    parser.add_argument("--warmup-sec", type=float, default=30.0, help="Số giây warm-up bỏ qua ở đầu mỗi mốc Pha 2 (mặc định: 30s)")
    parser.add_argument("--bin-sec", type=float, default=15.0, help="Độ rộng cửa sổ trượt (giây) cho các biểu đồ đường Pha 2 (mặc định: 15s)")
    parser.add_argument("-o", "--output-dir", default=None, help="Thư mục đầu ra")
    args = parser.parse_args(argv)

    out_dir = os.path.abspath(args.output_dir) if args.output_dir else (
        os.path.abspath(args.scratch) if args.scratch else os.path.abspath("results")
    )
    os.makedirs(out_dir, exist_ok=True)

    if args.scratch:
        plot_live_learning_health_evolution(
            [os.path.abspath(args.scratch)],
            out_dir=out_dir,
            window_min=args.window_min,
            gold_dir=args.gold_dir,
        )
    if args.progression:
        specs = parse_progression_args(args.progression)
        plot_unseen_progression_comparison(
            specs,
            out_dir=out_dir,
            warmup_sec=args.warmup_sec,
            bin_sec=args.bin_sec,
        )


if __name__ == "__main__":
    main()
