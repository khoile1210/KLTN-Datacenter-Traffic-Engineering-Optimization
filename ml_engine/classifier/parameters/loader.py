#!/usr/bin/env python3
"""
Tên file: loader.py
Mô tả   : Bộ nạp siêu tham số phòng vệ (Defensive Parameter Loader) cho AI Flow Classifier:
          - Đọc file JSON cấu hình siêu tham số dùng chung cho cả XGBoost và LightGBM.
          - Tự động fallback về cấu hình mặc định an toàn (HARDCODED_DEFAULT_CONFIG) nếu file lỗi/thiếu.
          - Sanitize & ép kiểu dữ liệu chặt chẽ (int, float, bool, str).
          - Áp dụng các quy tắc toán học bảo vệ:
            + Enforce bagging_freq = 1 trên LightGBM khi subsample < 1.0 (tránh silent ignore subsample).
            + Ràng buộc num_leaves < 2^max_depth trên LightGBM để chống overfit.
            + Tách bạch tham số vĩ mô dùng chung (shared_macro_params) và tham số đặc thù giải thuật.
"""

import copy
import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("ClassifierParameterLoader")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PARAMS_PATH = os.path.join(CURRENT_DIR, "optimized_balanced.json")

HARDCODED_DEFAULT_CONFIG: Dict[str, Any] = {
    "parameter_set_id": "DEFAULT_BALANCED_SSOT",
    "description": "Bo tham so mac dinh an toan in-code cho XGBoost va LightGBM",
    "data_preprocessing": {
        "test_size": 0.2,
        "random_state": 42,
        "balance_strategy": "cost_sensitive",
    },
    "shared_macro_params": {
        "learning_rate": 0.05,
        "n_estimators": 200,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
    },
    "xgboost_specific_params": {
        "tree_method": "hist",
        "max_depth": 6,
        "min_child_weight": 3.0,
        "gamma": 0.2,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
    },
    "lightgbm_specific_params": {
        "boosting_type": "gbdt",
        "max_depth": 6,
        "num_leaves": 31,
        "min_child_samples": 20,
        "bagging_freq": 1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
    },
}


def resolve_parameter_file(path_or_name: Optional[str]) -> str:
    """
    Tác dụng : Phân giải đường dẫn file cấu hình linh hoạt.
    Đầu vào  : path_or_name (str hoặc None) — đường dẫn tuyệt đối, tương đối hoặc tên profile (ví dụ 'default', 'ultra_fast_inference').
    Đầu ra   : Đường dẫn tuyệt đối tới file JSON tồn tại trên đĩa.
    """
    if not path_or_name:
        return DEFAULT_PARAMS_PATH

    # 1. Kiểm tra đường dẫn trực tiếp (tương đối hoặc tuyệt đối)
    abs_direct = os.path.abspath(path_or_name)
    if os.path.isfile(abs_direct):
        return abs_direct

    # 2. Kiểm tra trong thư mục parameters/
    in_params_dir = os.path.join(CURRENT_DIR, path_or_name)
    if os.path.isfile(in_params_dir):
        return in_params_dir

    # 3. Thử thêm đuôi .json nếu người dùng chỉ truyền tên profile
    if not path_or_name.endswith(".json"):
        in_params_json = os.path.join(CURRENT_DIR, f"{path_or_name}.json")
        if os.path.isfile(in_params_json):
            return in_params_json

    # 4. Fallback về default.json nếu không tìm thấy
    print(f"[!] CẢNH BÁO: Không tìm thấy file tham số '{path_or_name}'. Fallback về: {DEFAULT_PARAMS_PATH}")
    return DEFAULT_PARAMS_PATH


def load_classifier_parameters(param_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Tác dụng : Nạp, chuẩn hóa và kiểm tra hợp lệ toàn bộ siêu tham số cho Pipeline.
    Đầu ra   : Dict chứa:
               - 'parameter_set_id': Định danh bộ tham số
               - 'description': Mô tả thực nghiệm
               - 'data_preprocessing': Dict tham số tiền xử lý
               - 'xgboost_params': Dict kwargs chuẩn cho XGBClassifier
               - 'lightgbm_params': Dict kwargs chuẩn cho LGBMClassifier
               - 'param_file_path': Đường dẫn thực tế của file đã nạp
               - 'raw_config': Dict cấu hình gốc sau khi merge
    """
    resolved_path = resolve_parameter_file(param_path)
    merged_cfg = copy.deepcopy(HARDCODED_DEFAULT_CONFIG)

    if os.path.isfile(resolved_path):
        try:
            with open(resolved_path, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            if isinstance(user_cfg, dict):
                # Ghi đè thông tin định danh
                for k in ["parameter_set_id", "description"]:
                    if k in user_cfg:
                        merged_cfg[k] = user_cfg[k]

                # Merge an toàn từng section con
                for section in [
                    "data_preprocessing",
                    "shared_macro_params",
                    "xgboost_specific_params",
                    "lightgbm_specific_params",
                ]:
                    if section in user_cfg and isinstance(user_cfg[section], dict):
                        merged_cfg[section].update(user_cfg[section])
        except Exception as e:
            print(f"[!] CẢNH BÁO: Lỗi đọc file tham số '{resolved_path}' ({e}). Sử dụng giá trị mặc định.")

    # 1. Chuẩn hóa & Ép kiểu khối tiền xử lý
    prep = merged_cfg["data_preprocessing"]
    prep["test_size"] = float(prep.get("test_size", 0.2))
    prep["random_state"] = int(prep.get("random_state", 42))
    prep["balance_strategy"] = str(prep.get("balance_strategy", "cost_sensitive"))
    prep["undersample_ratio"] = float(prep.get("undersample_ratio", 2.0))
    if "feature_set" in prep:
        prep["feature_set"] = str(prep["feature_set"])
    if "feature_cols" in prep and isinstance(prep["feature_cols"], list):
        prep["feature_cols"] = [str(c) for c in prep["feature_cols"]]

    # 2. Chuẩn hóa & Ép kiểu khối tham số chung vĩ mô
    shared = merged_cfg["shared_macro_params"]
    shared["learning_rate"] = float(shared.get("learning_rate", 0.05))
    shared["n_estimators"] = int(shared.get("n_estimators", 200))
    shared["subsample"] = float(shared.get("subsample", 0.8))
    shared["colsample_bytree"] = float(shared.get("colsample_bytree", 0.8))
    shared["random_state"] = int(shared.get("random_state", 42))
    shared["n_jobs"] = int(shared.get("n_jobs", -1))
    if "scale_pos_weight" in shared:
        shared["scale_pos_weight"] = float(shared["scale_pos_weight"])
    if "scale_pos_weight_multiplier" in shared:
        shared["scale_pos_weight_multiplier"] = float(shared["scale_pos_weight_multiplier"])

    # 3. Chuẩn hóa & Ép kiểu tham số XGBoost
    xgb_spec = merged_cfg["xgboost_specific_params"]
    xgb_kwargs = {**shared, **xgb_spec}
    xgb_kwargs["max_depth"] = int(xgb_kwargs.get("max_depth", 6))
    xgb_kwargs["min_child_weight"] = float(xgb_kwargs.get("min_child_weight", 3.0))
    xgb_kwargs["gamma"] = float(xgb_kwargs.get("gamma", 0.2))
    xgb_kwargs["reg_alpha"] = float(xgb_kwargs.get("reg_alpha", 0.1))
    xgb_kwargs["reg_lambda"] = float(xgb_kwargs.get("reg_lambda", 1.0))
    xgb_kwargs["tree_method"] = str(xgb_kwargs.get("tree_method", "hist"))

    # 4. Chuẩn hóa & Ép kiểu tham số LightGBM
    lgb_spec = merged_cfg["lightgbm_specific_params"]
    lgb_kwargs = {**shared, **lgb_spec}
    lgb_kwargs["max_depth"] = int(lgb_kwargs.get("max_depth", 6))
    lgb_kwargs["num_leaves"] = int(lgb_kwargs.get("num_leaves", 31))
    lgb_kwargs["min_child_samples"] = int(lgb_kwargs.get("min_child_samples", 20))
    lgb_kwargs["reg_alpha"] = float(lgb_kwargs.get("reg_alpha", 0.1))
    lgb_kwargs["reg_lambda"] = float(lgb_kwargs.get("reg_lambda", 1.0))
    lgb_kwargs["boosting_type"] = str(lgb_kwargs.get("boosting_type", "gbdt"))
    lgb_kwargs["verbose"] = int(lgb_kwargs.get("verbose", -1))

    # [BẢO VỆ 1]: Bắt buộc bagging_freq = 1 khi subsample < 1.0 trên LightGBM
    # Nếu không có bagging_freq > 0, LightGBM sẽ im lặng bỏ qua subsample!
    if lgb_kwargs.get("subsample", 1.0) < 1.0 and lgb_kwargs.get("bagging_freq", 0) <= 0:
        lgb_kwargs["bagging_freq"] = 1

    # [BẢO VỆ 2]: Ràng buộc toán học chống Overfit trên LightGBM
    # Cây nhị phân độ sâu d có tối đa 2^d lá. Nếu num_leaves >= 2^max_depth,
    # LightGBM có nguy cơ tạo nhánh mất cân bằng nghiêm trọng.
    max_d = lgb_kwargs["max_depth"]
    if max_d > 0:
        theoretical_max_leaves = 2 ** max_d
        if lgb_kwargs["num_leaves"] >= theoretical_max_leaves:
            safe_leaves = max(2, theoretical_max_leaves - 1)
            print(
                f"[!] CẢNH BÁO TOÁN HỌC: num_leaves ({lgb_kwargs['num_leaves']}) >= 2^max_depth ({theoretical_max_leaves}). "
                f"Tự động điều chỉnh về {safe_leaves} để ngăn overfit trên LightGBM."
            )
            lgb_kwargs["num_leaves"] = safe_leaves

    return {
        "parameter_set_id": merged_cfg.get("parameter_set_id", "DEFAULT"),
        "description": merged_cfg.get("description", ""),
        "data_preprocessing": prep,
        "xgboost_params": xgb_kwargs,
        "lightgbm_params": lgb_kwargs,
        "param_file_path": resolved_path,
        "raw_config": merged_cfg,
    }
