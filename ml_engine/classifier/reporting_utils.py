#!/usr/bin/env python3
"""
Tên file: reporting_utils.py
Mô tả   : Tiện ích dùng chung để xuất bảng thông số Confusion Matrix và bảng tổng hợp
          Accuracy, Precision, Recall, F1-Score (từng lớp + trung bình cuối cùng) dưới dạng:
          1. DataFrame & file CSV (`classification_metrics_summary.csv`)
          2. Đoạn Markdown chuẩn để chèn vào `evaluation_summary_report.md`
          3. Hình ảnh bảng 300-DPI (`classification_metrics_table.png`)
"""

import os
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def extract_metrics_bundle(
    cm: np.ndarray,
    rep_dict: Dict[str, Any],
    accuracy_pct: float,
    balanced_accuracy_pct: float,
    threshold: float,
    class_indices: Sequence[int],
    class_labels: Sequence[str],
) -> Dict[str, Any]:
    """Chuẩn hóa bộ chỉ số CM + classification_report thành dict thống nhất cho 2-class và 3-class."""
    per_class = []
    for idx, label in zip(class_indices, class_labels):
        c_rep = rep_dict.get(str(idx), {})
        per_class.append({
            "class_id": int(idx),
            "class_label": label,
            "precision_pct": round(float(c_rep.get("precision", 0.0)) * 100.0, 2),
            "recall_pct": round(float(c_rep.get("recall", 0.0)) * 100.0, 2),
            "f1_pct": round(float(c_rep.get("f1-score", 0.0)) * 100.0, 2),
            "support": int(c_rep.get("support", int(np.sum(cm[idx])))),
        })

    macro = rep_dict.get("macro avg", {})
    weighted = rep_dict.get("weighted avg", {})
    total_support = int(np.sum(cm))

    return {
        "cm": np.asarray(cm, dtype=int),
        "threshold": round(float(threshold), 4),
        "total_support": total_support,
        "per_class": per_class,
        "accuracy_pct": round(float(accuracy_pct), 2),
        "balanced_accuracy_pct": round(float(balanced_accuracy_pct), 2),
        "macro_precision_pct": round(float(macro.get("precision", 0.0)) * 100.0, 2),
        "macro_recall_pct": round(float(macro.get("recall", 0.0)) * 100.0, 2),
        "macro_f1_pct": round(float(macro.get("f1-score", 0.0)) * 100.0, 2),
        "weighted_precision_pct": round(float(weighted.get("precision", 0.0)) * 100.0, 2),
        "weighted_recall_pct": round(float(weighted.get("recall", 0.0)) * 100.0, 2),
        "weighted_f1_pct": round(float(weighted.get("f1-score", 0.0)) * 100.0, 2),
    }


def _format_cm_cell(count: int, row_sum: int) -> str:
    pct = (count / max(row_sum, 1)) * 100.0
    pct_str = f"{pct:.2f}%"
    return f"{count:,} ({pct_str})"


def build_classification_metrics_summary_df(
    xgb_bundle: Dict[str, Any],
    lgb_bundle: Dict[str, Any],
) -> pd.DataFrame:
    """Tạo DataFrame tổng hợp từng lớp và các dòng trung bình cuối cùng cho XGBoost vs LightGBM."""
    rows: List[Dict[str, Any]] = []

    for x_cls, l_cls in zip(xgb_bundle["per_class"], lgb_bundle["per_class"]):
        rows.append({
            "section": "per_class",
            "metric_or_class": x_cls["class_label"],
            "support": x_cls["support"],
            "XGBoost_precision_pct": x_cls["precision_pct"],
            "XGBoost_recall_pct": x_cls["recall_pct"],
            "XGBoost_f1_pct": x_cls["f1_pct"],
            "LightGBM_precision_pct": l_cls["precision_pct"],
            "LightGBM_recall_pct": l_cls["recall_pct"],
            "LightGBM_f1_pct": l_cls["f1_pct"],
            "XGBoost_accuracy_pct": None,
            "LightGBM_accuracy_pct": None,
        })

    n_total = xgb_bundle["total_support"]
    rows.append({
        "section": "summary_avg",
        "metric_or_class": "Macro Avg (Trung bình các lớp)",
        "support": n_total,
        "XGBoost_precision_pct": xgb_bundle["macro_precision_pct"],
        "XGBoost_recall_pct": xgb_bundle["macro_recall_pct"],
        "XGBoost_f1_pct": xgb_bundle["macro_f1_pct"],
        "LightGBM_precision_pct": lgb_bundle["macro_precision_pct"],
        "LightGBM_recall_pct": lgb_bundle["macro_recall_pct"],
        "LightGBM_f1_pct": lgb_bundle["macro_f1_pct"],
        "XGBoost_accuracy_pct": xgb_bundle["balanced_accuracy_pct"],
        "LightGBM_accuracy_pct": lgb_bundle["balanced_accuracy_pct"],
    })
    rows.append({
        "section": "summary_avg",
        "metric_or_class": "Weighted Avg (Theo tỷ lệ mẫu)",
        "support": n_total,
        "XGBoost_precision_pct": xgb_bundle["weighted_precision_pct"],
        "XGBoost_recall_pct": xgb_bundle["weighted_recall_pct"],
        "XGBoost_f1_pct": xgb_bundle["weighted_f1_pct"],
        "LightGBM_precision_pct": lgb_bundle["weighted_precision_pct"],
        "LightGBM_recall_pct": lgb_bundle["weighted_recall_pct"],
        "LightGBM_f1_pct": lgb_bundle["weighted_f1_pct"],
        "XGBoost_accuracy_pct": xgb_bundle["accuracy_pct"],
        "LightGBM_accuracy_pct": lgb_bundle["accuracy_pct"],
    })
    rows.append({
        "section": "summary_overall",
        "metric_or_class": "Overall Accuracy (%)",
        "support": n_total,
        "XGBoost_precision_pct": None,
        "XGBoost_recall_pct": None,
        "XGBoost_f1_pct": None,
        "LightGBM_precision_pct": None,
        "LightGBM_recall_pct": None,
        "LightGBM_f1_pct": None,
        "XGBoost_accuracy_pct": xgb_bundle["accuracy_pct"],
        "LightGBM_accuracy_pct": lgb_bundle["accuracy_pct"],
    })
    rows.append({
        "section": "summary_overall",
        "metric_or_class": "Balanced Accuracy (%)",
        "support": n_total,
        "XGBoost_precision_pct": None,
        "XGBoost_recall_pct": None,
        "XGBoost_f1_pct": None,
        "LightGBM_precision_pct": None,
        "LightGBM_recall_pct": None,
        "LightGBM_f1_pct": None,
        "XGBoost_accuracy_pct": xgb_bundle["balanced_accuracy_pct"],
        "LightGBM_accuracy_pct": lgb_bundle["balanced_accuracy_pct"],
    })
    return pd.DataFrame(rows)


def _format_single_cm_markdown(
    model_name: str,
    bundle: Dict[str, Any],
    class_labels: Sequence[str],
) -> List[str]:
    cm = bundle["cm"]
    thr = bundle["threshold"]
    lines = [
        f"### Ma trận Nhầm lẫn — {model_name} (Ngưỡng `tau* = {thr:.4f}`, `N = {bundle['total_support']:,}`)",
        "",
    ]
    header = "| Thực tế \\ Dự đoán | " + " | ".join(f"Pred: {lbl}" for lbl in class_labels) + " | Tổng Thực tế |"
    sep = "| :--- | " + " | ".join(":---:" for _ in class_labels) + " | :---: |"
    lines.extend([header, sep])

    for r_idx, r_label in enumerate(class_labels):
        r_sum = int(np.sum(cm[r_idx]))
        cells = [_format_cm_cell(int(cm[r_idx, c_idx]), r_sum) for c_idx in range(len(class_labels))]
        lines.append(f"| **Actual: {r_label}** | " + " | ".join(cells) + f" | **{r_sum:,}** |")

    pred_totals = [f"**{int(np.sum(cm[:, c_idx])):,}**" for c_idx in range(len(class_labels))]
    lines.append("| **Tổng Dự đoán** | " + " | ".join(pred_totals) + f" | **{bundle['total_support']:,}** |")
    lines.append("")
    return lines


def build_confusion_and_metrics_markdown(
    xgb_bundle: Dict[str, Any],
    lgb_bundle: Dict[str, Any],
    class_labels: Sequence[str],
    section_index_start: int = 4,
) -> str:
    """Sinh đoạn Markdown đầy đủ: Bảng thông số Confusion Matrix + Bảng Accuracy/Precision/Recall/F1-Score."""
    s_cm = section_index_start
    s_cls = section_index_start + 1
    lines: List[str] = [
        f"## {s_cm}. Bảng Thông Số Ma Trận Nhầm Lẫn (Confusion Matrix)",
        "",
    ]
    lines.extend(_format_single_cm_markdown("XGBoost", xgb_bundle, class_labels))
    lines.extend(_format_single_cm_markdown("LightGBM", lgb_bundle, class_labels))

    if len(class_labels) == 2:
        x_cm = xgb_bundle["cm"]
        l_cm = lgb_bundle["cm"]
        ele_i = 0 if "elephant" in str(class_labels[0]).lower() else 1
        mice_i = 1 - ele_i
        flat_rows = [
            ("True Negative (TN - Mice đúng)", int(x_cm[mice_i, mice_i]), int(l_cm[mice_i, mice_i])),
            ("False Positive (FP - Báo nhầm Mice thành Elephant)", int(x_cm[mice_i, ele_i]), int(l_cm[mice_i, ele_i])),
            ("False Negative (FN - Bỏ sót Elephant)", int(x_cm[ele_i, mice_i]), int(l_cm[ele_i, mice_i])),
            ("True Positive (TP - Bắt trúng Elephant)", int(x_cm[ele_i, ele_i]), int(l_cm[ele_i, ele_i])),
        ]
        n_total = max(xgb_bundle["total_support"], 1)
        lines.extend([
            "### Tóm tắt 4 Thành phần Ma trận Nhầm lẫn (TN / FP / FN / TP)",
            "",
            "| Thành phần | XGBoost (Số luồng / % tập Test) | LightGBM (Số luồng / % tập Test) | Chênh lệch (LGB - XGB) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for label, xv, lv in flat_rows:
            lines.append(
                f"| **{label}** | {xv:,} ({xv / n_total * 100:.2f}%) | {lv:,} ({lv / n_total * 100:.2f}%) | {lv - xv:+,} |"
            )
        lines.append("")

    lines.extend([
        f"## {s_cls}. Bảng Chỉ Số Phân Loại Chi Tiết & Trung Bình Cuối Cùng",
        "",
        "### A. Chi tiết theo từng lớp (Per-Class Metrics)",
        "",
        "| Lớp Phân Loại | Support | XGB Precision (%) | XGB Recall (%) | XGB F1-Score (%) | LGB Precision (%) | LGB Recall (%) | LGB F1-Score (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for x_cls, l_cls in zip(xgb_bundle["per_class"], lgb_bundle["per_class"]):
        lines.append(
            f"| **{x_cls['class_label']}** | {x_cls['support']:,} | "
            f"{x_cls['precision_pct']:.2f}% | {x_cls['recall_pct']:.2f}% | {x_cls['f1_pct']:.2f}% | "
            f"{l_cls['precision_pct']:.2f}% | {l_cls['recall_pct']:.2f}% | {l_cls['f1_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "### B. Bảng Tổng Hợp Trung Bình Cuối Cùng (Accuracy, Precision, Recall, F1-Score)",
        "",
        "| Chỉ số Tổng hợp Cuối cùng | XGBoost (%) | LightGBM (%) | Chênh lệch (LGB - XGB) | Tốt hơn |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    summary_pairs = [
        ("Overall Accuracy (Độ chính xác chung)", xgb_bundle["accuracy_pct"], lgb_bundle["accuracy_pct"]),
        ("Balanced Accuracy (Độ chính xác cân bằng)", xgb_bundle["balanced_accuracy_pct"], lgb_bundle["balanced_accuracy_pct"]),
        ("Precision Trung bình (Macro Avg)", xgb_bundle["macro_precision_pct"], lgb_bundle["macro_precision_pct"]),
        ("Recall Trung bình (Macro Avg)", xgb_bundle["macro_recall_pct"], lgb_bundle["macro_recall_pct"]),
        ("F1-Score Trung bình (Macro Avg)", xgb_bundle["macro_f1_pct"], lgb_bundle["macro_f1_pct"]),
        ("Precision Có trọng số (Weighted Avg)", xgb_bundle["weighted_precision_pct"], lgb_bundle["weighted_precision_pct"]),
        ("Recall Có trọng số (Weighted Avg)", xgb_bundle["weighted_recall_pct"], lgb_bundle["weighted_recall_pct"]),
        ("F1-Score Có trọng số (Weighted Avg)", xgb_bundle["weighted_f1_pct"], lgb_bundle["weighted_f1_pct"]),
    ]
    for title, xv, lv in summary_pairs:
        diff = lv - xv
        winner = "Hòa" if abs(diff) < 1e-6 else ("LightGBM" if lv > xv else "XGBoost")
        lines.append(f"| **{title}** | {xv:.2f}% | {lv:.2f}% | {diff:+.2f}% | **{winner}** |")

    lines.extend([
        "",
        "- **Tệp bảng số liệu đi kèm:** `classification_metrics_summary.csv`, `classification_metrics_table.png`",
        "",
    ])
    return "\n".join(lines)


def _render_cm_table(ax, title: str, bundle: Dict[str, Any], class_labels: Sequence[str], header_color: str):
    ax.axis("off")
    cm = bundle["cm"]
    is_wide = len(class_labels) > 2
    col_labels = ["Thực tế \\ Dự đoán"] + [f"Pred: {lbl}" if is_wide else f"Pred:\n{lbl}" for lbl in class_labels] + ["Tổng"]
    cell_text: List[List[str]] = []

    for r_idx, lbl in enumerate(class_labels):
        r_sum = int(np.sum(cm[r_idx]))
        row_cells = [f"Actual: {lbl}"]
        for c_idx in range(len(class_labels)):
            row_cells.append(_format_cm_cell(int(cm[r_idx, c_idx]), r_sum))
        row_cells.append(f"{r_sum:,}")
        cell_text.append(row_cells)

    pred_row = ["Tổng Dự đoán"] + [f"{int(np.sum(cm[:, c_idx])):,}" for c_idx in range(len(class_labels))] + [f"{bundle['total_support']:,}"]
    cell_text.append(pred_row)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    col_widths = None
    if is_wide:
        n_cls = len(class_labels)
        first_w = 0.24
        tot_w = 0.14
        cls_w = (1.0 - first_w - tot_w) / max(n_cls, 1)
        col_widths = [first_w] + [cls_w] * n_cls + [tot_w]

    tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center", colWidths=col_widths)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0 if is_wide else 8.8)
    tbl.scale(1.0, 1.85)

    n_rows = len(cell_text)
    n_cols = len(col_labels)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#f1f5f9")
            cell.set_text_props(fontweight="bold", color="#0f172a")
        elif r == n_rows:
            cell.set_facecolor("#f8fafc")
            cell.set_text_props(fontweight="bold", color="#334155")
        elif c == n_cols - 1:
            cell.set_facecolor("#f8fafc")
            cell.set_text_props(fontweight="bold")
        elif r - 1 == c - 1:
            cell.set_facecolor("#dcfce7")
            cell.set_text_props(fontweight="bold", color="#14532d")
        else:
            cell.set_facecolor("#ffffff")


def render_classification_metrics_table_png(
    xgb_bundle: Dict[str, Any],
    lgb_bundle: Dict[str, Any],
    class_labels: Sequence[str],
    param_id: str,
    save_path: str,
):
    """Vẽ ảnh PNG sắc nét chứa Bảng thông số Confusion Matrix và Bảng Accuracy/Precision/Recall/F1-Score."""
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    stack_cm = len(class_labels) > 2
    if stack_cm:
        fig = plt.figure(figsize=(15.5, 13.5), dpi=300)
        gs = fig.add_gridspec(4, 1, height_ratios=[1.22, 1.22, 1.05, 1.95], hspace=0.48)
        ax_xgb_cm = fig.add_subplot(gs[0, 0])
        ax_lgb_cm = fig.add_subplot(gs[1, 0])
        ax_cls = fig.add_subplot(gs[2, 0])
        ax_sum = fig.add_subplot(gs[3, 0])
        title_y = 0.975
    else:
        fig = plt.figure(figsize=(15.5, 11.4), dpi=300)
        gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 0.95, 1.90], hspace=0.46, wspace=0.14)
        ax_xgb_cm = fig.add_subplot(gs[0, 0])
        ax_lgb_cm = fig.add_subplot(gs[0, 1])
        ax_cls = fig.add_subplot(gs[1, :])
        ax_sum = fig.add_subplot(gs[2, :])
        title_y = 0.975

    fig.suptitle(
        f"BẢNG THÔNG SỐ CONFUSION MATRIX & CHỈ SỐ TRUNG BÌNH CUỐI CÙNG — {param_id}",
        fontsize=13.5,
        fontweight="bold",
        y=title_y,
    )

    # 1. Confusion Matrix Table: XGBoost & LightGBM
    _render_cm_table(
        ax_xgb_cm,
        f"Ma trận Nhầm lẫn — XGBoost (tau*={xgb_bundle['threshold']:.2f})",
        xgb_bundle,
        class_labels,
        "#d97706",
    )

    _render_cm_table(
        ax_lgb_cm,
        f"Ma trận Nhầm lẫn — LightGBM (tau*={lgb_bundle['threshold']:.2f})",
        lgb_bundle,
        class_labels,
        "#1d4ed8",
    )

    # 2. Per-class Precision / Recall / F1 Table
    ax_cls.axis("off")
    ax_cls.set_title("Bảng Chỉ Số Chi Tiết Theo Từng Lớp (Per-Class Metrics)", fontsize=11.5, fontweight="bold", pad=8)
    cls_cols = [
        "Lớp Phân Loại",
        "Support",
        "XGB\nPrecision (%)",
        "XGB\nRecall (%)",
        "XGB\nF1-Score (%)",
        "LGB\nPrecision (%)",
        "LGB\nRecall (%)",
        "LGB\nF1-Score (%)",
    ]
    cls_rows = [
        [
            x_cls["class_label"],
            f"{x_cls['support']:,}",
            f"{x_cls['precision_pct']:.2f}%",
            f"{x_cls['recall_pct']:.2f}%",
            f"{x_cls['f1_pct']:.2f}%",
            f"{l_cls['precision_pct']:.2f}%",
            f"{l_cls['recall_pct']:.2f}%",
            f"{l_cls['f1_pct']:.2f}%",
        ]
        for x_cls, l_cls in zip(xgb_bundle["per_class"], lgb_bundle["per_class"])
    ]
    tbl_cls = ax_cls.table(cellText=cls_rows, colLabels=cls_cols, loc="center", cellLoc="center")
    tbl_cls.auto_set_font_size(False)
    tbl_cls.set_fontsize(9.2)
    tbl_cls.scale(1.0, 1.95)
    for (r, c), cell in tbl_cls.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#f1f5f9")
            cell.set_text_props(fontweight="bold", color="#0f172a")
        else:
            cell.set_facecolor("#ffffff" if r % 2 == 1 else "#f8fafc")

    # 3. Final Summary Averages Table (Accuracy, Macro & Weighted Precision, Recall, F1)
    ax_sum.axis("off")
    ax_sum.set_title(
        f"Bảng Tổng Hợp Trung Bình Cuối Cùng: Accuracy, Precision, Recall, F1-Score (N = {xgb_bundle['total_support']:,})",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    sum_cols = ["Chỉ số Tổng kết Cuối cùng", "XGBoost (%)", "LightGBM (%)", "Chênh lệch (LGB - XGB)", "Tốt hơn"]
    summary_pairs = [
        ("Overall Accuracy (Độ chính xác chung)", xgb_bundle["accuracy_pct"], lgb_bundle["accuracy_pct"]),
        ("Balanced Accuracy (Độ chính xác cân bằng)", xgb_bundle["balanced_accuracy_pct"], lgb_bundle["balanced_accuracy_pct"]),
        ("Macro Avg Precision (Precision TB cộng các lớp)", xgb_bundle["macro_precision_pct"], lgb_bundle["macro_precision_pct"]),
        ("Macro Avg Recall (Recall TB cộng các lớp)", xgb_bundle["macro_recall_pct"], lgb_bundle["macro_recall_pct"]),
        ("Macro Avg F1-Score (F1-Score TB cộng các lớp)", xgb_bundle["macro_f1_pct"], lgb_bundle["macro_f1_pct"]),
        ("Weighted Avg Precision (Precision theo tỷ lệ mẫu)", xgb_bundle["weighted_precision_pct"], lgb_bundle["weighted_precision_pct"]),
        ("Weighted Avg Recall (Recall theo tỷ lệ mẫu)", xgb_bundle["weighted_recall_pct"], lgb_bundle["weighted_recall_pct"]),
        ("Weighted Avg F1-Score (F1-Score theo tỷ lệ mẫu)", xgb_bundle["weighted_f1_pct"], lgb_bundle["weighted_f1_pct"]),
    ]
    sum_rows = []
    for label, xv, lv in summary_pairs:
        diff = lv - xv
        winner = "Hòa" if abs(diff) < 1e-6 else ("LightGBM" if lv > xv else "XGBoost")
        sum_rows.append([label, f"{xv:.2f}%", f"{lv:.2f}%", f"{diff:+.2f}%", winner])

    tbl_sum = ax_sum.table(
        cellText=sum_rows,
        colLabels=sum_cols,
        loc="center",
        cellLoc="center",
        colWidths=[0.44, 0.13, 0.13, 0.16, 0.14],
    )
    tbl_sum.auto_set_font_size(False)
    tbl_sum.set_fontsize(9.3)
    tbl_sum.scale(1.0, 1.55)
    for (r, c), cell in tbl_sum.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            is_highlight = r in (1, 5, 8)
            base_bg = "#eff6ff" if is_highlight else ("#ffffff" if r % 2 == 1 else "#f8fafc")
            cell.set_facecolor(base_bg)
            if c == 0:
                cell._loc = "left"
                cell.set_text_props(fontweight="bold" if is_highlight else "semibold", color="#0f172a")
            elif c == 4:
                cell.set_text_props(fontweight="bold", color="#1d4ed8" if "LightGBM" in cell.get_text().get_text() else ("#b45309" if "XGBoost" in cell.get_text().get_text() else "#334155"))
            elif is_highlight:
                cell.set_text_props(fontweight="bold", color="#0f172a")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_confusion_and_classification_summary(
    output_dir: str,
    param_id: str,
    xgb_bundle: Dict[str, Any],
    lgb_bundle: Dict[str, Any],
    class_labels: Sequence[str],
    section_index_start: int = 4,
) -> str:
    """
    Xuất CSV (`classification_metrics_summary.csv`), PNG (`classification_metrics_table.png`),
    và trả về chuỗi Markdown để gắn vào `evaluation_summary_report.md`.
    """
    df_sum = build_classification_metrics_summary_df(xgb_bundle, lgb_bundle)
    df_sum.to_csv(os.path.join(output_dir, "classification_metrics_summary.csv"), index=False, encoding="utf-8")

    png_path = os.path.join(output_dir, "classification_metrics_table.png")
    render_classification_metrics_table_png(xgb_bundle, lgb_bundle, class_labels, param_id, png_path)

    return build_confusion_and_metrics_markdown(
        xgb_bundle, lgb_bundle, class_labels, section_index_start=section_index_start
    )
