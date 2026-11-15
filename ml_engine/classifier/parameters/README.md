# QUẢN TRỊ SIÊU THAM SỐ (HYPERPARAMETERS) CHO AI FLOW CLASSIFIER

Thư mục này chứa các file cấu hình siêu tham số (JSON) hoàn chỉnh cho mỗi lần huấn luyện, được **dùng chung đồng thời bởi cả hai mô hình XGBoost và LightGBM**, phục vụ mục tiêu đối chuẩn khoa học (Fair Benchmarking) trong Khóa luận tốt nghiệp.

---

## 1. Cấu Trúc Schema Tập Tin JSON ("Shared Base + Engine Override")

Để đảm bảo tính công bằng học thuật (cùng tốc độ học, cùng số cây, cùng tỷ lệ lấy mẫu và cùng tập dữ liệu) nhưng vẫn tôn trọng đặc thù cấu trúc giải thuật (Level-wise của XGBoost vs. Leaf-wise của LightGBM), mỗi file parameter gồm 4 phần:

```json
{
  "parameter_set_id": "DEFAULT_BALANCED_V1",
  "description": "Mô tả mục tiêu của bộ tham số",

  "data_preprocessing": {
    "test_size": 0.2,
    "random_state": 42,
    "balance_strategy": "cost_sensitive"
  },

  "shared_macro_params": {
    "learning_rate": 0.05,
    "n_estimators": 200,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1
  },

  "xgboost_specific_params": {
    "tree_method": "hist",
    "max_depth": 6,
    "min_child_weight": 3.0,
    "gamma": 0.2,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0
  },

  "lightgbm_specific_params": {
    "boosting_type": "gbdt",
    "max_depth": 6,
    "num_leaves": 31,
    "min_child_samples": 20,
    "bagging_freq": 1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "verbose": -1
  }
}
```

---

## 2. Các Bộ Siêu Tham Số Có Sẵn (Built-in Profiles)

| Tên File | Mục Tiêu Kỹ Thuật | Đặc Điểm Cấu Hình | Độ Trễ Suy Luận Dự Kiến |
| :--- | :--- | :--- | :---: |
| [`default.json`](default.json) | **Cân bằng Chuẩn (Baseline)** | `n_estimators=200`, `max_depth=6`, `num_leaves=31`, `lr=0.05` | $50 - 75\ \mu\text{s}$ |
| [`optimized_balanced.json`](optimized_balanced.json) | **Triệt Tiêu False Positives (V2)** | 18 đặc trưng, `undersample_train` (2:1), Youden's $\tau^*$ | $50 - 70\ \mu\text{s}$ |
| [`ultra_fast_inference.json`](ultra_fast_inference.json) | **Độ trễ Siêu Thấp (Sub-30µs)** | `n_estimators=80`, `max_depth=4`, `num_leaves=15`, `lr=0.08` | $< 30\ \mu\text{s}$ |
| [`high_recall_elephant.json`](high_recall_elephant.json) | **Bắt Trọn Luồng Voi (Recall > 98%)** | `n_estimators=250`, `max_depth=7`, `num_leaves=63`, `weight_mult=1.25` | $80 - 110\ \mu\text{s}$ |

---

## 3. Các Quy Tắc Toán Học & Phòng Vệ (Defensive Rules) trong `loader.py`

Bộ nạp [`loader.py`](loader.py) tự động thực thi các cơ chế bảo vệ:
1. **Ép `bagging_freq = 1` trên LightGBM:** Khi `subsample < 1.0`, LightGBM yêu cầu `bagging_freq > 0` để kích hoạt bagging. Nếu thiếu, LightGBM sẽ im lặng bỏ qua subsample gây mất công bằng đối chuẩn.
2. **Khống chế $num\_leaves < 2^{max\_depth}$:** Ngăn chặn hiện tượng Overfitting trên một nhánh sâu cá biệt của cơ chế Best-first/Leaf-wise.
3. **Deep Fallback:** Nếu file JSON thiếu trường, loader tự động merge an toàn với `HARDCODED_DEFAULT_CONFIG` để không bao giờ làm crash pipeline.

---

## 4. Hướng Dẫn Sử Dụng & Chế Độ Batch Runner Đa Thực Nghiệm

### 4.1. Chế độ Chạy Tự Động Toàn Bộ Profile (`--all-params`)
Tự động quét và huấn luyện tuần tự tất cả các file cấu hình `.json` có trong thư mục `parameters/`:
```bash
python ml_engine/classifier/run_pipeline.py --all-params
```
*Đặc điểm:*
- `feature_importance.py` chỉ chạy **1 lần duy nhất** ở đầu batch để tiết kiệm thời gian.
- Cơ chế cách ly lỗi **Fail-soft**: Nếu 1 file cấu hình gặp lỗi, hệ thống ghi nhận mã lỗi và tự động tiếp tục các profile còn lại.
- Tự động đóng gói kết quả vào `results/batch_{Date-time}/`.
- Tự động biên dịch:
  + `summary_master_report.csv`: Bảng tổng hợp số liệu đối chuẩn tất cả các mô hình.
  + `summary_master_report.md`: Báo cáo đối sánh đa chiều sẵn sàng trích dẫn vào Luận văn.
  + `pareto_tradeoff_recall_latency.png`: Đồ thị phân tán đánh đổi Pareto (Elephant Recall vs. Latency µs).
  + Tự động cập nhật mô hình tối ưu Pareto toàn batch vào `models/best_classifier.pkl`.

### 4.2. Chế độ Chạy Nhóm Profile Chỉ Định (`--param-files`)
```bash
python ml_engine/classifier/run_pipeline.py --param-files default.json ultra_fast_inference.json
```

### 4.3. Chế độ Chạy Đơn Lẻ 1 Profile (`--param-file`)
```bash
# Chạy với cấu hình mặc định (default.json)
python ml_engine/classifier/run_pipeline.py

# Hoặc chỉ định rõ file
python ml_engine/classifier/run_pipeline.py --param-file parameters/ultra_fast_inference.json
```

### 4.4. Huấn luyện Độc Lập Từng Mô Hình
```bash
python ml_engine/classifier/train_xgboost.py --param-file parameters/ultra_fast_inference.json
python ml_engine/classifier/train_lightgbm.py --param-file parameters/ultra_fast_inference.json
```
