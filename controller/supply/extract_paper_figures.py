#!/usr/bin/env python3
"""
Tên file: extract_paper_figures.py
Mô tả   : Trích xuất các biểu đồ ECDF thực nghiệm từ file PDF bài báo Facebook
          (ACM SIGCOMM 2015: Inside the Social Network's Datacenter Network)
          ở độ phân giải siêu nét (400 DPI) phục vụ số hóa dữ liệu.
Chạy    : python controller/supply/extract_paper_figures.py
"""

# 1. Standard library
import os
import sys

# 2. Third-party
import pymupdf

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Khai báo tập trung đường dẫn tệp PDF và danh mục tọa độ trích xuất biểu đồ
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

PDF_PATH = os.path.join(PROJECT_ROOT, "Documents", "Inside the Social Network’s (Datacenter) Network.pdf")
OUTPUT_DIRS = [
    os.path.join(PROJECT_ROOT, "Documents", "extracted_figures"),
    os.path.join(SCRIPT_DIR, "extracted_figures")
]

# Danh sách cấu hình trích xuất (Page 1-indexed, Tên file, BBox toạ độ: x0, y0, x1, y1)
CROPS = [
    # Page 8: Figure 6 (Flow Size Distribution)
    (8, "figure_6_flow_size_all.png", pymupdf.Rect(48, 48, 560, 188)),
    (8, "figure_6a_size_web.png", pymupdf.Rect(48, 48, 222, 172)),
    (8, "figure_6b_size_cache.png", pymupdf.Rect(218, 48, 392, 172)),
    (8, "figure_6c_size_hadoop.png", pymupdf.Rect(388, 48, 560, 172)),

    # Page 8: Figure 7 (Flow Duration Distribution)
    (8, "figure_7_flow_duration_all.png", pymupdf.Rect(48, 190, 560, 330)),
    (8, "figure_7a_dur_web.png", pymupdf.Rect(48, 190, 222, 314)),
    (8, "figure_7b_dur_cache.png", pymupdf.Rect(218, 190, 392, 314)),
    (8, "figure_7c_dur_hadoop.png", pymupdf.Rect(388, 190, 560, 314)),

    # Page 10: Figure 10 (Heavy-hitter stability)
    (10, "figure_10_heavy_hitter_stability.png", pymupdf.Rect(48, 48, 560, 196)),

    # Page 11: Figure 11 (Heavy-hitter intersection)
    (11, "figure_11_heavy_hitter_intersection.png", pymupdf.Rect(48, 230, 300, 418)),

    # Page 12: Figure 12 (Packet Size) & Figure 14 (Flow Inter-arrival)
    (12, "figure_12_packet_size.png", pymupdf.Rect(48, 48, 300, 220)),
    (12, "figure_14_inter_arrival.png", pymupdf.Rect(310, 48, 560, 220))
]


def extract_figures():
    """
    Tác dụng  : Trích xuất danh sách các biểu đồ mục tiêu từ tệp PDF gốc thành ảnh PNG.
    Mô tả     : Mở tệp PDF bằng PyMuPDF, khởi tạo ma trận scale đạt độ phân giải 400 DPI,
                cắt từng vùng BBox cấu hình trong CROPS và lưu đồng bộ vào OUTPUT_DIRS.
    Gọi bởi   : main() khi thực thi script từ dòng lệnh.
    Đầu vào   : None.
    Đầu ra    : None. Lưu các tệp ảnh cắt ra các thư mục cấu hình.
    """
    if not os.path.exists(PDF_PATH):
        print(f"[!] Không tìm thấy tệp PDF tại: {PDF_PATH}")
        sys.exit(1)

    for d in OUTPUT_DIRS:
        os.makedirs(d, exist_ok=True)

    doc = pymupdf.open(PDF_PATH)
    dpi = 400
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)

    print(f"[*] Đang trích xuất {len(CROPS)} biểu đồ ở độ phân giải {dpi} DPI từ PDF...")

    for page_no, filename, rect in CROPS:
        page = doc[page_no - 1]
        pix = page.get_pixmap(matrix=mat, clip=rect)
        for d in OUTPUT_DIRS:
            save_path = os.path.join(d, filename)
            pix.save(save_path)
        print(f" [+] Đã xuất: {filename:<38} ({pix.width}x{pix.height}px)")

    print(f"\n[V] Hoàn tất! Ảnh đã được lưu đồng bộ vào: {OUTPUT_DIRS[0]} và {OUTPUT_DIRS[1]}")


def main():
    """
    Tác dụng  : Khởi chạy quy trình trích xuất ảnh biểu đồ từ tài liệu PDF.
    Mô tả     : Điều phối gọi extract_figures() khi chạy file từ giao diện dòng lệnh.
    Gọi bởi   : Khối __main__.
    Đầu vào   : None.
    Đầu ra    : None.
    """
    extract_figures()


if __name__ == "__main__":
    main()
