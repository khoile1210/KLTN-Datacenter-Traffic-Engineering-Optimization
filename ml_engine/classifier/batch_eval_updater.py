#!/usr/bin/env python3
"""
Tên file: batch_eval_updater.py
Mô tả   : Cập nhật đánh giá toàn bộ 6 profiles trong batch_2026-11-12_12-55-52:
          - Xuất đầy đủ 8 chỉ số Latency (Mean, Std, Min, Max, P50, P90, P95, P99).
          - Xuất 100% các tệp CSV 1:1 tương ứng cho mọi hình vẽ.
          - Cập nhật summary_master_report.csv, summary_master_report.md và pareto_curve_data.csv.
"""
import os
import sys
import pandas as pd
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from evaluate_models import run_evaluation
from run_pipeline import generate_cross_experiment_master_report

DATASET_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "results", "2026-11-12_12-10", "early_8ms_labeled_dataset.csv"))
BATCH_DIR = os.path.abspath(os.path.join(BASE_DIR, "results", "batch_2026-11-12_12-55-52"))

profiles = [
    ("01_default", "default.json"),
    ("02_golden_top8_tcam", "golden_top8_tcam.json"),
    ("03_high_recall_elephant", "high_recall_elephant.json"),
    ("04_optimized_balanced", "optimized_balanced.json"),
    ("05_tcam_preserving_acc", "tcam_preserving_acc.json"),
    ("06_ultra_fast_inference", "ultra_fast_inference.json"),
]

completed_runs = []

for p_name, param_fname in profiles:
    p_dir = os.path.join(BATCH_DIR, p_name)
    param_file = os.path.join(BASE_DIR, "parameters", param_fname)
    if not os.path.isdir(p_dir):
        continue
    print(f"\n>>> Đang cập nhật đánh giá Profile: {p_name} ...")
    try:
        run_evaluation(
            dataset_path=DATASET_PATH,
            output_dir=p_dir,
            param_file=param_file,
        )
        completed_runs.append({
            "profile_name": p_name,
            "param_id": p_name,
            "param_file": param_file,
            "output_dir": p_dir,
            "success": True,
        })
    except Exception as e:
        print(f"[!] Lỗi khi đánh giá {p_name}: {e}")
        completed_runs.append({
            "profile_name": p_name,
            "param_id": p_name,
            "param_file": param_file,
            "output_dir": p_dir,
            "success": False,
        })

print("\n>>> Đang tổng hợp Master Summary Report và Pareto Curve Data...")
generate_cross_experiment_master_report(
    batch_dir=BATCH_DIR,
    completed_runs=completed_runs,
    dataset_path=DATASET_PATH,
)
print("\n[OK] Hoàn tất cập nhật toàn bộ Batch!")
