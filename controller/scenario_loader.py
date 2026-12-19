#!/usr/bin/env python3
"""
Tên file: scenario_loader.py
Mô tả   : Bộ nạp cấu hình kịch bản lưu lượng theo kiến trúc B1 (Base + Overlay):
          - Giữ nguyên controller/traffic_config.json làm cấu hình nền chuẩn (Base).
          - Đọc file overlay siêu gọn trong controller/scenarios/<name>.json (hoặc đường dẫn chỉ định),
            thực hiện deep-merge đè các biến trùng tên lên bản sao Base trong RAM.
          - LUÔN bảo toàn base_dir = thư mục chứa Base traffic_config.json (controller/) để các
            biểu thức ref:topology_config.json#/... và expr:... giải mã chính xác 100%.
"""

import copy
import json
import os
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_BASE_TRAFFIC_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "traffic_config.json"
)
DEFAULT_SCENARIOS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "scenarios"
)


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Trộn đệ quy (deep-merge) từ điển override đè lên bản sao của base mà không làm biến đổi base."""
    merged = copy.deepcopy(base)
    if not isinstance(override, dict):
        return merged
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge_dicts(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def list_available_scenarios(scenarios_dir: Optional[str] = None) -> List[str]:
    """Liệt kê các tên kịch bản hợp lệ có sẵn trong controller/scenarios/."""
    sdir = scenarios_dir or DEFAULT_SCENARIOS_DIR
    if not os.path.isdir(sdir):
        return []
    names = []
    for fname in sorted(os.listdir(sdir)):
        if fname.endswith(".json"):
            names.append(os.path.splitext(fname)[0])
    return names


def resolve_scenario_path(
    scenario: Optional[str],
    scenarios_dir: Optional[str] = None,
) -> Optional[str]:
    """
    Giải mã tên kịch bản (vd 'congestion_peak' hoặc 'congestion_peak.json' hoặc đường dẫn tuyệt đối)
    thành đường dẫn file JSON đầy đủ. Trả về None nếu scenario là None/rỗng/'default'/'normal'.
    """
    if not scenario:
        return None
    sc = str(scenario).strip()
    if not sc or sc.lower() in ("default", "normal", "base", "none"):
        return None
    if os.path.isfile(sc):
        return os.path.abspath(sc)
    sdir = scenarios_dir or DEFAULT_SCENARIOS_DIR
    cand1 = os.path.join(sdir, sc)
    if os.path.isfile(cand1):
        return os.path.abspath(cand1)
    cand2 = os.path.join(sdir, f"{sc}.json")
    if os.path.isfile(cand2):
        return os.path.abspath(cand2)
    avail = list_available_scenarios(sdir)
    raise FileNotFoundError(
        f"[!] Không tìm thấy kịch bản '{scenario}' trong {sdir}. "
        f"Các kịch bản hiện có: {avail}"
    )


def load_merged_traffic_config(
    base_config_path: Optional[str] = None,
    scenario: Optional[str] = None,
    scenarios_dir: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], str, str]:
    """
    Nạp cấu hình lưu lượng hợp nhất Base + Overlay.

    Trả về:
        (merged_cfg, overlay_cfg, scenario_name, base_dir)
        - merged_cfg   : Từ điển JSON đã deep-merge đầy đủ (chưa giải ref:/expr:).
        - overlay_cfg  : Chỉ riêng phần biến ghi đè của file kịch bản (dict rỗng nếu chạy Base).
        - scenario_name: Tên định danh kịch bản ('normal_base' hoặc tên trong overlay).
        - base_dir     : Thư mục gốc chứa traffic_config.json (dùng làm gốc giải ref:topology_config.json).
    """
    base_path = os.path.abspath(base_config_path or DEFAULT_BASE_TRAFFIC_CONFIG)
    if not os.path.isfile(base_path):
        raise FileNotFoundError(f"[!] Không tìm thấy file Base traffic_config.json tại: {base_path}")
    base_dir = os.path.dirname(base_path)

    with open(base_path, "r", encoding="utf-8") as bf:
        base_cfg = json.load(bf) or {}

    sc_path = resolve_scenario_path(scenario, scenarios_dir=scenarios_dir)
    if sc_path is None:
        return base_cfg, {}, "normal_base", base_dir

    with open(sc_path, "r", encoding="utf-8") as sf:
        overlay_cfg = json.load(sf) or {}

    # Hỗ trợ kế thừa 1 cấp 'extends' (vd congestion_hotspot kế thừa congestion_peak)
    extends_name = overlay_cfg.get("extends")
    if extends_name:
        parent_cfg, parent_ov, _, _ = load_merged_traffic_config(
            base_config_path=base_path,
            scenario=str(extends_name),
            scenarios_dir=scenarios_dir,
        )
        merged_cfg = deep_merge_dicts(parent_cfg, overlay_cfg)
        effective_overlay = deep_merge_dicts(parent_ov, overlay_cfg)
    else:
        merged_cfg = deep_merge_dicts(base_cfg, overlay_cfg)
        effective_overlay = copy.deepcopy(overlay_cfg)

    scenario_name = str(
        overlay_cfg.get("scenario_name")
        or os.path.splitext(os.path.basename(sc_path))[0]
    )
    return merged_cfg, effective_overlay, scenario_name, base_dir
