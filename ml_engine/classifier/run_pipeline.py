#!/usr/bin/env python3
"""
Tên file: run_pipeline.py
Mô tả   : Script Điều phối Chạy Tự động Toàn bộ Pipeline AI Flow Classifier (Hỗ trợ Đa Thực nghiệm / Batch Runner):
          - Hỗ trợ chạy đơn lẻ 1 file param (--param-file).
          - Hỗ trợ chạy danh sách nhiều file (--param-files file1 file2 ...).
          - Hỗ trợ chạy tự động TOÀN BỘ các file tham số trong parameters/ (--all-params).
          - Cơ chế cách ly lỗi Fail-soft: Một profile lỗi không làm sập chuỗi batch.
          - Tối ưu hóa: Chạy feature_importance.py duy nhất 1 lần ở đầu batch.
          - Cấu trúc thư mục phân tầng MLOps: results/batch_{Date-time}/{idx}_{profile_name}/.
          - Tự động biên dịch Bảng Tổng kết Đa Thực nghiệm Học thuật:
            + summary_master_report.csv
            + summary_master_report.md (Sẵn sàng đưa vào Luận văn)
            + pareto_tradeoff_recall_latency.png (Biểu đồ phân tích đánh đổi Pareto: Recall vs Latency)
          - Tự động cập nhật mô hình tối ưu Pareto vào models/best_classifier.pkl.
Chạy    : 
  1. Chạy 1 file:    python ml_engine/classifier/run_pipeline.py --param-file parameters/default.json
  2. Chạy tất cả:    python ml_engine/classifier/run_pipeline.py --all-params
  3. Chạy nhóm file: python ml_engine/classifier/run_pipeline.py --param-files default.json ultra_fast_inference.json
"""

import argparse
import copy
import gc
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Thiết lập backend không hiển thị GUI cho Matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARAMS_DIR = os.path.join(BASE_DIR, "parameters")
MODELS_CACHE_DIR = os.path.join(BASE_DIR, "models")
DEFAULT_DATASET_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "..", "results", "2026-11-06_12-34", "early_8ms_labeled_dataset.csv")
)

try:
    from parameters.loader import (
        DEFAULT_PARAMS_PATH,
        load_classifier_parameters,
        resolve_parameter_file,
    )
except ImportError:
    from ml_engine.classifier.parameters.loader import (
        DEFAULT_PARAMS_PATH,
        load_classifier_parameters,
        resolve_parameter_file,
    )


# ==============================================================================
# 1. TIỆN ÍCH THỰC THI TIẾN TRÌNH CON CÁCH LY LỖI (FAIL-SOFT SUBPROCESS EXECUTION)
# ==============================================================================
def run_step_isolated(script_name: str, extra_args: list) -> Tuple[bool, str]:
    """
    Thực thi an toàn một script con. Nếu thất bại, ghi nhận mã lỗi thay vì làm sập chương trình chính.
    """
    script_path = os.path.join(BASE_DIR, script_name)
    cmd = [sys.executable, script_path] + extra_args
    try:
        result = subprocess.run(cmd, check=False)
        if result.returncode != 0:
            err_msg = f"Script '{script_name}' trả về mã lỗi non-zero: {result.returncode}"
            print(f"\n[!] CẢNH BÁO FAIL-SOFT: {err_msg}")
            return False, err_msg
        return True, "OK"
    except Exception as e:
        err_msg = f"Ngoại lệ khi thực thi '{script_name}': {e}"
        print(f"\n[!] CẢNH BÁO FAIL-SOFT: {err_msg}")
        return False, err_msg


# ==============================================================================
# 2. TÍNH TOÁN ĐIỂM TỐI ƯU PARETO (PARETO FRONTIER COMPUTATION)
# ==============================================================================
def compute_pareto_optimality(df_metrics: pd.DataFrame) -> List[bool]:
    """
    Xác định các mô hình nằm trên Biên Pareto (Pareto Frontier) giữa:
    - Trục X: Latency_Mean_us (Càng thấp càng tốt)
    - Trục Y: Elephant_Recall_Pct (Càng cao càng tốt)
    """
    is_pareto = []
    points = []
    for _, row in df_metrics.iterrows():
        points.append((float(row["Latency_Mean_us"]), float(row["Elephant_Recall_Pct"])))

    for i, (lat_i, rec_i) in enumerate(points):
        dominated = False
        for j, (lat_j, rec_j) in enumerate(points):
            if i == j:
                continue
            # Điểm j thống trị điểm i nếu j có độ trễ <= i VÀ recall >= i (với ít nhất 1 cái vượt trội)
            if (lat_j <= lat_i and rec_j >= rec_i) and (lat_j < lat_i or rec_j > rec_i):
                dominated = True
                break
        is_pareto.append(not dominated)
    return is_pareto


# ==============================================================================
# 3. VẼ BIỂU ĐỒ ĐÁNH ĐỔI PARETO (PARETO SCATTER PLOT)
# ==============================================================================
def plot_pareto_tradeoff(df_metrics: pd.DataFrame, save_path: str):
    """
    Vẽ biểu đồ phân tán học thuật 2 chiều thể hiện sự đánh đổi giữa Elephant Recall và Độ trễ suy luận.
    """
    plt.figure(figsize=(10, 6), dpi=300)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    xgb_rows = df_metrics[df_metrics["Model_Type"] == "XGBoost"]
    lgb_rows = df_metrics[df_metrics["Model_Type"] == "LightGBM"]

    # Điểm XGBoost (Hình vuông xanh)
    if not xgb_rows.empty:
        plt.scatter(
            xgb_rows["Latency_Mean_us"],
            xgb_rows["Elephant_Recall_Pct"],
            color="#1f77b4",
            marker="s",
            s=120,
            alpha=0.85,
            edgecolors="black",
            label="XGBoost",
            zorder=4,
        )

    # Điểm LightGBM (Hình tròn cam)
    if not lgb_rows.empty:
        plt.scatter(
            lgb_rows["Latency_Mean_us"],
            lgb_rows["Elephant_Recall_Pct"],
            color="#ff7f0e",
            marker="o",
            s=130,
            alpha=0.85,
            edgecolors="black",
            label="LightGBM",
            zorder=4,
        )

    # Đánh dấu các điểm tối ưu Pareto bằng viền đỏ vàng
    pareto_rows = df_metrics[df_metrics["Pareto_Optimal"] == "★ Pareto"]
    if not pareto_rows.empty:
        plt.scatter(
            pareto_rows["Latency_Mean_us"],
            pareto_rows["Elephant_Recall_Pct"],
            facecolors="none",
            edgecolors="#d62728",
            s=260,
            linewidths=2.5,
            label="Pareto Frontier (Tối ưu)",
            zorder=5,
        )
        # Nối đường biên Pareto
        sorted_pareto = pareto_rows.sort_values(by="Latency_Mean_us")
        plt.plot(
            sorted_pareto["Latency_Mean_us"],
            sorted_pareto["Elephant_Recall_Pct"],
            color="#d62728",
            linestyle="--",
            linewidth=1.8,
            alpha=0.7,
            zorder=3,
        )

    # Gắn nhãn từng điểm trên biểu đồ
    for _, row in df_metrics.iterrows():
        label_txt = f"{row['Profile_ID']}\n({row['Model_Type']})"
        plt.annotate(
            label_txt,
            (row["Latency_Mean_us"], row["Elephant_Recall_Pct"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            fontweight="semibold" if row["Pareto_Optimal"] == "★ Pareto" else "normal",
            alpha=0.9,
        )

    # Đường tham chiếu giới hạn SDN thời gian thực
    plt.axvline(x=100.0, color="#7f7f7f", linestyle=":", linewidth=1.5, label="Ngưỡng trễ SDN (100 µs)")
    plt.axhline(y=95.0, color="#2ca02c", linestyle=":", linewidth=1.5, label="Mục tiêu Recall Voi (95%)")

    plt.title("Khảo sát Đánh đổi Pareto: Elephant Recall vs. Độ trễ Suy luận CPU (µs)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Độ trễ suy luận trung bình đơn luồng (µs) - Càng thấp càng tốt", fontsize=11, labelpad=8)
    plt.ylabel("Độ thu hồi Luồng Voi Elephant Recall (%) - Càng cao càng tốt", fontsize=11, labelpad=8)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# 4. TỔNG HỢP BÁO CÁO ĐA THỰC NGHIỆM (CROSS-EXPERIMENT MASTER REPORT)
# ==============================================================================
def generate_cross_experiment_master_report(
    batch_dir: str,
    completed_runs: List[Dict[str, Any]],
    dataset_path: str,
) -> Optional[pd.DataFrame]:
    """
    Thu thập kết quả từ toàn bộ các profile trong batch và xuất báo cáo CSV, Markdown và Pareto Chart.
    """
    records = []
    best_candidate = None
    highest_score = -1.0

    for item in completed_runs:
        if not item["success"]:
            continue
        p_dir = item["output_dir"]
        p_name = item["profile_name"]
        p_id = item["param_id"]

        # 1. Đọc kết quả train và eval của XGBoost
        xgb_train_json = os.path.join(p_dir, "xgboost_train_result.json")
        xgb_train = {}
        if os.path.isfile(xgb_train_json):
            try:
                with open(xgb_train_json, "r", encoding="utf-8") as f:
                    xgb_train = json.load(f)
            except Exception:
                pass
        xgb_eval_json = os.path.join(p_dir, "xgboost_evaluation_result.json")
        xgb_eval = {}
        if os.path.isfile(xgb_eval_json):
            try:
                with open(xgb_eval_json, "r", encoding="utf-8") as f:
                    xgb_eval = json.load(f)
            except Exception:
                pass

        # 2. Đọc kết quả train và eval của LightGBM
        lgb_train_json = os.path.join(p_dir, "lightgbm_train_result.json")
        lgb_train = {}
        if os.path.isfile(lgb_train_json):
            try:
                with open(lgb_train_json, "r", encoding="utf-8") as f:
                    lgb_train = json.load(f)
            except Exception:
                pass
        lgb_eval_json = os.path.join(p_dir, "lightgbm_evaluation_result.json")
        lgb_eval = {}
        if os.path.isfile(lgb_eval_json):
            try:
                with open(lgb_eval_json, "r", encoding="utf-8") as f:
                    lgb_eval = json.load(f)
            except Exception:
                pass

        # 3. Đọc kết quả đối chuẩn so sánh
        comp_csv = os.path.join(p_dir, "comparison_summary.csv")
        if not os.path.isfile(comp_csv):
            continue

        try:
            df_comp = pd.read_csv(comp_csv)
            metric_map = {row["metric"]: (row["XGBoost"], row["LightGBM"]) for _, row in df_comp.iterrows()}
        except Exception:
            continue

        def parse_val(val_str: Any) -> float:
            if pd.isna(val_str):
                return 0.0
            s = str(val_str).replace("%", "").strip()
            try:
                return float(s)
            except ValueError:
                return 0.0

        for m_type in ["XGBoost", "LightGBM"]:
            tr_info = xgb_train if m_type == "XGBoost" else lgb_train
            tr_eval = xgb_eval if m_type == "XGBoost" else lgb_eval
            idx_model = 0 if m_type == "XGBoost" else 1
            
            def get_m(k_primary, k_alt=None):
                pair = metric_map.get(k_primary)
                if pair is None and k_alt:
                    pair = metric_map.get(k_alt)
                return parse_val(pair[idx_model]) if pair else 0.0

            rec_pct = get_m("Elephant Recall (%)")
            pull_rec_pct = float(tr_eval.get("pull_recall_pct", rec_pct))
            push_rec_pct = float(tr_eval.get("push_recall_pct", rec_pct))
            udp_rec_pct = float(tr_eval.get("udp_recall_pct", 0.0))
            ele_f1_pct = float(tr_eval.get("elephant_f1_pct", get_m("Elephant F1-Score (%)")))
            ece_val = float(tr_eval.get("ece", get_m("Calibration ECE")))
            prec_pct = get_m("Mice Precision (%)")
            ele_prec_pct = get_m("Elephant Precision (%)")
            opt_tau = get_m("Ngưỡng Quyết định Tối ưu (tau*)")
            fp_reduc = get_m("Tỷ lệ giảm False Positives (%)")
            f1_pct = get_m("Macro F1-Score (%)")
            roc_auc = get_m("ROC-AUC Score", "ROC-AUC")
            pr_auc = get_m("PR-AUC (Average Precision)", "PR-AUC")
            lat_mean = get_m("Mean Inference Latency (us)", "Inference Latency Mean (µs)")
            c_api_mean = float((tr_eval.get("latency_us") or {}).get("c_api_mean_us", lat_mean))
            n_feats = int(tr_eval.get("num_features", tr_info.get("num_features", 25)))
            lat_std = get_m("Std Inference Latency (us)")
            lat_min = get_m("Min Inference Latency (us)")
            lat_max = get_m("Max Inference Latency (us)")
            lat_p50 = get_m("P50 Inference Latency (us)")
            lat_p90 = get_m("P90 Inference Latency (us)")
            lat_p95 = get_m("P95 Inference Latency (us)")
            lat_p99 = get_m("P99 Inference Latency (us)", "Inference Latency P99 (µs)")
            size_kb = float(tr_info.get("model_size_kb", get_m("Model File Size (KB)", "Dung lượng Model (KB)")))
            dur_sec = float(tr_info.get("train_duration_sec", get_m("Train Duration (sec)")))

            # Công thức chấm điểm tổng hợp (cân bằng PR-AUC, Elephant F1, Pull/UDP Recall, độ trễ C-API & Occam parsimony)
            lat_bonus = min((1000.0 / max(c_api_mean, 1.0)) * 0.05, 5.0)
            pull_pen = 5.0 * max(0.0, 98.5 - pull_rec_pct)
            parsimony_pen = 0.08 * float(n_feats)
            score = (
                (pr_auc * 35.0)
                + (ele_f1_pct * 0.45)
                + (pull_rec_pct * 0.25)
                + (udp_rec_pct * 0.15)
                + lat_bonus
                - pull_pen
                - parsimony_pen
            )
            model_pkl_path = os.path.join(p_dir, f"{'xgboost' if m_type == 'XGBoost' else 'lightgbm'}_model.pkl")

            if score > highest_score and os.path.isfile(model_pkl_path):
                highest_score = score
                best_candidate = {
                    "model_name": m_type,
                    "profile_name": p_name,
                    "param_id": p_id,
                    "model_path": model_pkl_path,
                    "num_features": n_feats,
                    "recall": rec_pct,
                    "pull_recall": pull_rec_pct,
                    "udp_recall": udp_rec_pct,
                    "ele_f1": ele_f1_pct,
                    "latency": lat_mean,
                    "c_api_latency": c_api_mean,
                    "score": score,
                }

            records.append({
                "Profile_ID": p_name,
                "Param_Set_ID": p_id,
                "Num_Features": n_feats,
                "Model_Type": m_type,
                "Elephant_Recall_Pct": rec_pct,
                "Elephant_F1_Pct": ele_f1_pct,
                "Pull_Recall_Pct": pull_rec_pct,
                "Push_Recall_Pct": push_rec_pct,
                "UDP_Recall_Pct": udp_rec_pct,
                "Calibration_ECE": ece_val,
                "Elephant_Precision_Pct": ele_prec_pct,
                "Mice_Precision_Pct": prec_pct,
                "Optimal_Tau": opt_tau,
                "FP_Reduction_Pct": fp_reduc,
                "Macro_F1_Pct": f1_pct,
                "ROC_AUC": roc_auc,
                "PR_AUC": pr_auc,
                "C_API_Mean_us": c_api_mean,
                "Latency_Mean_us": lat_mean,
                "Latency_Std_us": lat_std,
                "Latency_Min_us": lat_min,
                "Latency_Max_us": lat_max,
                "Latency_P50_us": lat_p50,
                "Latency_P90_us": lat_p90,
                "Latency_P95_us": lat_p95,
                "Latency_P99_us": lat_p99,
                "Model_Size_KB": size_kb,
                "Train_Duration_s": dur_sec,
            })

    if not records:
        print("[!] Không có dữ liệu hợp lệ để xuất Master Summary Report.")
        return None

    df_master = pd.DataFrame(records)

    # 4. Tính toán Biên Pareto
    pareto_mask = compute_pareto_optimality(df_master)
    df_master["Pareto_Optimal"] = ["★ Pareto" if is_p else "-" for is_p in pareto_mask]

    # Sắp xếp bảng: Ưu tiên Pareto trước, sau đó giảm dần theo Elephant Recall
    df_master.sort_values(by=["Pareto_Optimal", "Elephant_Recall_Pct"], ascending=[False, False], inplace=True)

    # 5. Xuất file CSV Master
    master_csv_path = os.path.join(batch_dir, "summary_master_report.csv")
    df_master.to_csv(master_csv_path, index=False, encoding="utf-8")

    # 6. Vẽ biểu đồ Pareto và xuất file CSV tương ứng 1:1
    pareto_chart_path = os.path.join(batch_dir, "pareto_tradeoff_recall_latency.png")
    pareto_csv_path = os.path.join(batch_dir, "pareto_curve_data.csv")
    df_master.to_csv(pareto_csv_path, index=False, encoding="utf-8")
    try:
        plot_pareto_tradeoff(df_master, pareto_chart_path)
    except Exception as e:
        print(f"[!] Cảnh báo vẽ biểu đồ Pareto: {e}")

    # 7. Xuất Báo cáo Markdown Học thuật (Chuẩn bị cho Luận văn Tốt nghiệp)
    master_md_path = os.path.join(batch_dir, "summary_master_report.md")
    with open(master_md_path, "w", encoding="utf-8") as f:
        f.write("# BÁO CÁO TỔNG KẾT ĐA THỰC NGHIỆM AI EARLY FLOW CLASSIFIER (MASTER BATCH REPORT)\n\n")
        f.write(f"- **Thời gian thực hiện batch:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`\n")
        f.write(f"- **Tập dữ liệu nguồn:** `{dataset_path}`\n")
        f.write(f"- **Tổng số cấu hình thử nghiệm:** `{len(completed_runs)} profiles`\n")
        f.write(f"- **Thư mục lưu trữ Batch:** `{batch_dir}`\n")
        if best_candidate:
            f.write(
                f"- **MÔ HÌNH VÔ ĐỊCH TOÀN BATCH:** **{best_candidate['model_name']}** "
                f"(Cấu hình: `{best_candidate['profile_name']}`, `{best_candidate.get('num_features', '?')}f`)\n"
                f"  - **Elephant Recall:** `{best_candidate['recall']:.2f}%`\n"
                f"  - **C-API Latency Mean:** `{best_candidate.get('c_api_latency', best_candidate['latency']):.2f} µs` "
                f"(Sklearn DataFrame: `{best_candidate['latency']:.2f} µs`)\n\n"
            )

        f.write("## 1. Bảng Tổng Hợp Đối Chuẩn Đa Chiều Giữa Các Cấu Hình\n\n")
        f.write("| Profile | Features | Thuật toán | Voi F1 (%) | Voi Recall (%) | Pull Rec (%) | UDP Rec (%) | PR-AUC | ECE | C-API (µs) | Sklearn (µs) | Tối ưu Pareto |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in df_master.iterrows():
            pareto_badge = f"**{r['Pareto_Optimal']}**" if r["Pareto_Optimal"] == "★ Pareto" else r["Pareto_Optimal"]
            f.write(
                f"| `{r['Profile_ID']}` | {int(r.get('Num_Features', 0))}f | **{r['Model_Type']}** | {r.get('Elephant_F1_Pct', 0.0):.2f}% | {r['Elephant_Recall_Pct']:.2f}% | "
                f"{r.get('Pull_Recall_Pct', 0.0):.2f}% | {r.get('UDP_Recall_Pct', 0.0):.2f}% | "
                f"{r['PR_AUC']:.4f} | {r.get('Calibration_ECE', 0.0):.4f} | {r.get('C_API_Mean_us', 0.0):.2f} | "
                f"{r['Latency_Mean_us']:.2f} | {pareto_badge} |\n"
            )

        f.write("\n## 2. Phân Tích Đánh Đổi Pareto (Pareto Trade-off Analysis)\n\n")
        f.write(
            "- **Định nghĩa Tối ưu Pareto:** Một cấu hình được gọi là tối ưu Pareto khi không tồn tại cấu hình nào khác "
            "vừa đạt độ trễ suy luận thấp hơn lại vừa đạt độ thu hồi luồng Voi (Recall) cao hơn.\n"
            "- Các mô hình gắn nhãn **★ Pareto** là những ứng viên xuất sắc nhất để triển khai thực tế trên SDN Data Plane.\n"
            "- Biểu đồ phân tán trực quan hóa đường biên Pareto đã được xuất tại: `pareto_tradeoff_recall_latency.png`.\n"
        )

    # 8. Đồng bộ mô hình tốt nhất vào models/best_classifier.pkl
    if best_candidate and os.path.isfile(best_candidate["model_path"]):
        os.makedirs(MODELS_CACHE_DIR, exist_ok=True)
        cached_best = os.path.join(MODELS_CACHE_DIR, "best_classifier.pkl")
        shutil.copyfile(best_candidate["model_path"], cached_best)
        print(f"\n[🏆] ĐÃ ĐỒNG BỘ MÔ HÌNH VÔ ĐỊCH BATCH VÀO CACHE: >>> {cached_best} <<<")
        print(f"    - Thuật toán : {best_candidate['model_name']}")
        print(f"    - Cấu hình   : {best_candidate['profile_name']}")
        print(f"    - Recall Voi : {best_candidate['recall']:.2f}% | Latency: {best_candidate['latency']:.2f} µs\n")

    return df_master


# ==============================================================================
# 5. ĐIỀU PHỐI CHÍNH (MAIN ORCHESTRATOR)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Chạy tự động Pipeline huấn luyện & đối chuẩn Classifier (Hỗ trợ Batch Runner)")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH, help="Đường dẫn tới file CSV dataset")
    parser.add_argument("--param-file", "-p", type=str, default=None, help="Chạy đơn lẻ 1 file tham số JSON trong parameters/")
    parser.add_argument("--param-files", nargs="+", default=None, help="Chạy danh sách nhiều file tham số cụ thể (cách nhau bởi dấu cách)")
    parser.add_argument("--all-params", action="store_true", help="Tự động quét và chạy tuần tự TOÀN BỘ file tham số trong parameters/")
    parser.add_argument("--balance-strategy", type=str, default=None, choices=["cost_sensitive", "undersample_train", "none"], help="Override chiến lược cân bằng dữ liệu")
    parser.add_argument("--skip-feature-importance", action="store_true", help="Bỏ qua bước Feature Importance")
    args = parser.parse_args()

    dataset_path = os.path.abspath(args.dataset)
    if not os.path.isfile(dataset_path):
        print(f"[!] LỖI: Không tìm thấy tập dữ liệu tại '{dataset_path}'!")
        sys.exit(1)

    # 1. Xác định danh sách các file tham số cần thực thi
    target_param_files: List[str] = []

    if args.all_params:
        if not os.path.isdir(PARAMS_DIR):
            print(f"[!] LỖI: Không tìm thấy thư mục tham số tại '{PARAMS_DIR}'!")
            sys.exit(1)
        found_files = sorted([
            os.path.join(PARAMS_DIR, f)
            for f in os.listdir(PARAMS_DIR)
            if f.endswith(".json") and f != "xai_selected_profiles.json" and os.path.isfile(os.path.join(PARAMS_DIR, f))
        ])
        if not found_files:
            print(f"[!] Không tìm thấy file .json nào trong '{PARAMS_DIR}'!")
            sys.exit(1)
        target_param_files = found_files
        print(f"[*] Chế độ --all-params: Đã tìm thấy {len(target_param_files)} file cấu hình tham số.")

    elif args.param_files:
        for p in args.param_files:
            resolved = resolve_parameter_file(p)
            target_param_files.append(resolved)
        print(f"[*] Chế độ --param-files: Đã nạp {len(target_param_files)} file tham số chỉ định.")

    else:
        single_p = args.param_file or DEFAULT_PARAMS_PATH
        resolved = resolve_parameter_file(single_p)
        target_param_files = [resolved]

    is_batch_mode = len(target_param_files) > 1 or args.all_params
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # 2. Khởi tạo thư mục kết quả
    if is_batch_mode:
        root_results_dir = os.path.join(BASE_DIR, "results", f"batch_{run_timestamp}")
    else:
        root_results_dir = os.path.join(BASE_DIR, "results", run_timestamp)
    os.makedirs(root_results_dir, exist_ok=True)

    print("\n" + "#" * 90)
    print(" KHỞI CHẠY PIPELINE AI EARLY FLOW CLASSIFIER")
    print(f" - Chế độ thực thi   : {'BATCH RUNNER (Đa thực nghiệm)' if is_batch_mode else 'SINGLE RUN (Thực nghiệm đơn lẻ)'}")
    print(f" - Thời gian bắt đầu : {run_timestamp}")
    print(f" - Tập dữ liệu nguồn : {dataset_path}")
    print(f" - Số bộ tham số     : {len(target_param_files)}")
    print(f" - Thư mục kết quả   : {root_results_dir}")
    print("#" * 90)

    # 3. Bước tối ưu hóa: Chạy Feature Importance duy nhất 1 lần ở đầu batch (nếu không bị skip)
    if not args.skip_feature_importance:
        feat_imp_output_dir = os.path.join(root_results_dir, "feature_importance") if is_batch_mode else root_results_dir
        os.makedirs(feat_imp_output_dir, exist_ok=True)
        print("\n" + "=" * 85)
        print(" [BƯỚC CHUNG] PHÂN TÍCH ĐỘ QUAN TRỌNG ĐẶC TRƯNG (FEATURE IMPORTANCE)")
        print(f" - Thư mục lưu kết quả: {feat_imp_output_dir}")
        print("=" * 85)
        fi_ok, fi_msg = run_step_isolated(
            "feature_importance.py",
            ["--dataset", dataset_path, "--output-dir", feat_imp_output_dir],
        )
        if not fi_ok:
            print(f"[!] Cảnh báo Feature Importance gặp sự cố ({fi_msg}). Tiếp tục các bước tiếp theo...")

    # 4. Vòng lặp thực thi tuần tự từng file tham số (với cơ chế cách ly lỗi Fail-soft)
    completed_runs: List[Dict[str, Any]] = []

    for idx, p_file in enumerate(target_param_files, 1):
        p_basename = os.path.splitext(os.path.basename(p_file))[0]
        if is_batch_mode:
            profile_dir = os.path.join(root_results_dir, f"{idx:02d}_{p_basename}")
        else:
            profile_dir = root_results_dir
        os.makedirs(profile_dir, exist_ok=True)

        # Lưu vết cấu hình vào applied_parameters.json
        applied_dest = os.path.join(profile_dir, "applied_parameters.json")
        try:
            shutil.copyfile(p_file, applied_dest)
        except Exception:
            pass

        # Nạp kiểm tra bundle tham số
        param_bundle = load_classifier_parameters(p_file)
        param_id = param_bundle.get("parameter_set_id", p_basename)
        prep_cfg = param_bundle.get("data_preprocessing", {})
        eff_balance = args.balance_strategy or prep_cfg.get("balance_strategy", "cost_sensitive")
        tier_mode = str(prep_cfg.get("classification_tier", "binary")).lower()

        print("\n" + "=" * 90)
        print(f" >>> [PROFILE {idx}/{len(target_param_files)}] TIẾN HÀNH TRAIN VỚI: {os.path.basename(p_file)} <<<")
        print(f"     - Định danh (ID) : {param_id}")
        print(f"     - Phân tầng      : {tier_mode}")
        print(f"     - Thư mục lưu    : {profile_dir}")
        print("=" * 90)

        model_args = [
            "--dataset", dataset_path,
            "--output-dir", profile_dir,
            "--param-file", p_file,
            "--balance-strategy", eff_balance,
        ]

        profile_success = True
        err_details = []

        if tier_mode in ("3class", "multiclass", "three_tier"):
            # Profile 3 phân tầng dùng train_multiclass.py (tự train LightGBM + XGBoost + xuất đủ 7 biểu đồ & CSV)
            mc_args = list(model_args) + (["--no-save-best"] if is_batch_mode else [])
            mc_ok, mc_msg = run_step_isolated("train_multiclass.py", mc_args)
            if not mc_ok:
                profile_success = False
                err_details.append(mc_msg)
        else:
            # Bước A: Train XGBoost
            xgb_ok, xgb_msg = run_step_isolated("train_xgboost.py", model_args)
            if not xgb_ok:
                profile_success = False
                err_details.append(xgb_msg)

            # Bước B: Train LightGBM
            lgb_ok, lgb_msg = run_step_isolated("train_lightgbm.py", model_args)
            if not lgb_ok:
                profile_success = False
                err_details.append(lgb_msg)

            # Bước C: Đánh giá và đối chuẩn
            eval_ok, eval_msg = run_step_isolated("evaluate_models.py", model_args)
            if not eval_ok:
                profile_success = False
                err_details.append(eval_msg)

        completed_runs.append({
            "profile_name": p_basename,
            "param_file": p_file,
            "param_id": param_id,
            "output_dir": profile_dir,
            "success": profile_success,
            "errors": err_details,
        })

        if profile_success:
            print(f"[V] HOÀN TẤT THÀNH CÔNG PROFILE [{idx}/{len(target_param_files)}]: {p_basename}")
        else:
            print(f"[X] PROFILE [{idx}/{len(target_param_files)}] GẶP LỖI: {'; '.join(err_details)}")

        # Giải phóng bộ nhớ đệm
        gc.collect()

    # 5. Xử lý sau khi kết thúc toàn bộ chuỗi chạy
    print("\n" + "#" * 90)
    print(" TỔNG KẾT TIẾN TRÌNH THỰC THI PIPELINE")
    success_count = sum(1 for r in completed_runs if r["success"])
    print(f" - Trạng thái tổng quát : Thành công {success_count}/{len(completed_runs)} profiles")

    # Nếu chạy ở chế độ Batch, tự động xuất Master Summary Report và Biểu đồ Pareto
    if is_batch_mode:
        print("\n[*] Đang biên dịch Báo cáo Tổng kết Đa Thực nghiệm (Cross-Experiment Master Report)...")
        df_master = generate_cross_experiment_master_report(
            batch_dir=root_results_dir,
            completed_runs=completed_runs,
            dataset_path=dataset_path,
        )
        if df_master is not None:
            print("\n" + "=" * 95)
            print(" BẢNG TỔNG KẾT ĐA THỰC NGHIỆM TẤT CẢ CÁC BỘ THAM SỐ (MASTER REPORT)")
            print("=" * 95)
            cols_to_print = ["Profile_ID", "Model_Type", "Elephant_Recall_Pct", "Mice_Precision_Pct", "Macro_F1_Pct", "ROC_AUC", "Latency_Mean_us", "Pareto_Optimal"]
            print(df_master[cols_to_print].to_string(index=False))
            print("=" * 95)
            print(f"\n[+] Báo cáo Master CSV đã lưu tại      : {os.path.join(root_results_dir, 'summary_master_report.csv')}")
            print(f"[+] Báo cáo Master Markdown đã lưu tại : {os.path.join(root_results_dir, 'summary_master_report.md')}")
            print(f"[+] Biểu đồ Pareto đã lưu tại          : {os.path.join(root_results_dir, 'pareto_tradeoff_recall_latency.png')}")

    print(f"\n >>> Toàn bộ kết quả đã được đóng gói tại: {root_results_dir}")
    print("#" * 90 + "\n")


if __name__ == "__main__":
    main()
