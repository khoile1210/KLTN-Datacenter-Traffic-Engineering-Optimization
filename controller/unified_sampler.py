#!/usr/bin/env python3
"""
Tên file: unified_sampler.py
Mô tả   : Module toán học lấy mẫu ngẫu nhiên từ Hồ sơ phân phối thống nhất (ECDF):
          - Đọc tham số cấu hình từ controller/traffic_config.json.
          - Nghịch đảo phân phối tích lũy F^{-1}(u) trên thang Logarit.
          - Co giãn kích thước luồng liên tục (Piecewise Continuous Scaling).
          - Giãn nhịp phát (Time Dilation) dựa trên tỷ số năng lực CPU.
          - Điều hướng máy đích theo phân phối 3/4 vùng Locality (Facebook Bảng 3).
Chạy    : python controller/unified_sampler.py
"""

# ==============================================================================
# 1. Standard library
# ==============================================================================
import ast
import json
import operator
import os
import random
import re
import sys

# Đảm bảo UTF-8 cho luồng xuất chuẩn
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ==============================================================================
# 2. Third-party
# ==============================================================================
import numpy as np
import pandas as pd

# ==============================================================================
# 3. Project-local
# ==============================================================================
try:
    from scenario_loader import load_merged_traffic_config
except ImportError:
    from controller.scenario_loader import load_merged_traffic_config

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Chuẩn hóa biến cấu hình và hằng số mặc định ở đầu file
DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "traffic_config.json"
)
DEFAULT_TOPO_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "topology_config.json"
)
DEFAULT_PROFILES_DIR = os.path.join(
    os.path.dirname(__file__), "cdf_profiles"
)

# Hằng số mặc định cho mô hình co giãn và lấy mẫu
DEFAULT_C_PAPER_MBPS = 10000.0
DEFAULT_C_HOST_MBPS = 20.0
DEFAULT_CPU_HOST_CORES = 1.0
DEFAULT_CPU_PAPER_CORES = 16.0
DEFAULT_UDP_RATIO = 0.184
DEFAULT_MIN_SLEEP_SEC = 0.0001
DEFAULT_MAX_WORKERS = 32
DEFAULT_MIN_BURST_RATIO = 0.25
DEFAULT_MAX_BURST_RATIO = 1.0
DEFAULT_IPERF_PORTS = [5201, 5202, 5203, 5204]
MIN_FLOW_SIZE_BYTES = 64


class UnifiedCdfSampler:
    """
    Bộ lấy mẫu phân phối thống nhất ECDF phục vụ mô phỏng lưu lượng Datacenter.
    """

    def __init__(self, config_path=None, profiles_dir=None, topo_config_path=None, scenario=None, seed=None):
        """
        Tác dụng  : Khởi tạo đối tượng lấy mẫu UnifiedCdfSampler.
        Mô tả     : Gán đường dẫn cấu hình, nạp tham số mô phỏng từ JSON (hỗ trợ Base + Overlay B1),
                    cố định bộ sinh ngẫu nhiên cô lập nếu truyền seed, và nạp 3 file hồ sơ ECDF.
        Gọi bởi   : Khởi tạo từ traffic_generator.py hoặc hàm main() kiểm thử.
        Đầu vào   : config_path (str/None) — Đường dẫn file traffic_config.json (Base).
                    profiles_dir (str/None) — Thư mục chứa các file ECDF CSV.
                    topo_config_path (str/None) — Đường dẫn topology_config.json.
                    scenario (str/None) — Tên hoặc đường dẫn file kịch bản overlay (controller/scenarios/*.json).
                    seed (int/None) — Random seed cô lập cho lấy mẫu tái lập 100%.
        Đầu ra    : None (Phương thức khởi tạo đối tượng).
        """
        self.config_path = config_path or DEFAULT_CONFIG_PATH
        self.topo_config_path = topo_config_path or DEFAULT_TOPO_CONFIG_PATH
        self.profiles_dir = profiles_dir or DEFAULT_PROFILES_DIR
        self.scenario = scenario
        self.seed = int(seed) if seed is not None else None
        self.rng = random.Random(self.seed) if self.seed is not None else random
        self.base_dir = os.path.dirname(os.path.abspath(self.config_path))
        self.scenario_name = "normal_base"
        self.scenario_overlay = {}
        self.merged_cfg = {}

        self._load_config()
        self._load_cdf_profiles()

    def _resolve_val(self, val, default_val=None, context=None):
        """
        Tác dụng  : Giải mã giá trị số, tham chiếu chéo 'ref:...' hoặc biểu thức toán học 'expr:...'.
        Mô tả     : - Nếu là 'ref:<file>#/<json_path>', đọc tự động giá trị từ file JSON đích.
                    - Nếu là 'expr:<math_formula>', tính toán biểu thức toán học an toàn qua cây
                      cú pháp trừu tượng (AST) dựa trên từ điển biến context của khối cấu hình.
        Gọi bởi   : _load_config() khi nạp và tính toán các tham số cấu hình động.
        Đầu vào   : val (Any) — Giá trị, chuỗi tham chiếu 'ref:' hoặc biểu thức 'expr:'.
                    default_val (float/None) — Giá trị dự phòng mặc định khi lỗi.
                    context (dict/None) — Từ điển chứa các biến thành phần phục vụ tính 'expr:'.
        Đầu ra    : float/None — Giá trị số thực đã giải mã hoặc tính toán.
        """
        if val is None:
            return default_val
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            val_str = val.strip()
            if val_str.startswith("ref:"):
                try:
                    ref_part = val_str[4:]
                    file_part, path_part = ref_part.split("#", 1)
                    target_file = os.path.join(self.base_dir, file_part)
                    if os.path.exists(target_file):
                        with open(target_file, "r", encoding="utf-8") as tf:
                            tdata = json.load(tf)
                        keys = [k for k in path_part.split("/") if k]
                        cur = tdata
                        for k in keys:
                            cur = cur[k]
                        return float(cur)
                except Exception as e:
                    print(f"[!] Lỗi giải mã tham chiếu '{val}': {e}. Dùng default: {default_val}")
                    return default_val
            elif val_str.startswith("expr:"):
                expr_str = val_str[5:].strip()
                return self._eval_math_expr(expr_str, context or {}, default_val)
        try:
            return float(val)
        except (ValueError, TypeError):
            return default_val

    def _eval_math_expr(self, expr_str, variables, default_val=None):
        """
        Tác dụng  : Tính toán biểu thức toán học động một cách an toàn qua AST (không dùng eval).
        Mô tả     : Phân tích chuỗi công thức (hỗ trợ +, -, *, /, **, dấu ngoặc và tên biến
                    trong khối JSON) để tính tự động các hệ số như alpha_elephant và D_arrival
                    thay vì phải gán số cứng.
        Gọi bởi   : _resolve_val() khi gặp chuỗi cấu hình bắt đầu bằng tiền tố 'expr:'.
        Đầu vào   : expr_str (str) — Biểu thức toán học (vd: '(C_host_mbps + C_core_mbps) * ...').
                    variables (dict) — Từ điển ánh xạ tên biến sang giá trị float đã giải mã.
                    default_val (float/None) — Giá trị mặc định nếu công thức lỗi.
        Đầu ra    : float/None — Kết quả tính toán biểu thức.
        """
        allowed_ops = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }

        def _eval_node(node):
            if isinstance(node, ast.Expression):
                return _eval_node(node.body)
            elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            elif isinstance(node, ast.Num):
                return float(node.n)
            elif isinstance(node, ast.Name):
                if node.id in variables:
                    return float(variables[node.id])
                raise KeyError(f"Biến '{node.id}' chưa được định nghĩa trong khối cấu hình")
            elif isinstance(node, ast.BinOp) and type(node.op) in allowed_ops:
                return allowed_ops[type(node.op)](_eval_node(node.left), _eval_node(node.right))
            elif isinstance(node, ast.UnaryOp) and type(node.op) in allowed_ops:
                return allowed_ops[type(node.op)](_eval_node(node.operand))
            raise ValueError(f"Toán tử hoặc cú pháp không được hỗ trợ trong biểu thức: {ast.dump(node)}")

        try:
            tree = ast.parse(expr_str, mode="eval")
            return float(_eval_node(tree))
        except Exception as e:
            print(f"[!] Lỗi tính biểu thức 'expr:{expr_str}': {e}. Dùng default: {default_val}")
            return default_val

    def _resolve_section(self, section_dict):
        """
        Tác dụng  : Giải mã tuần tự toàn bộ biến tham chiếu ('ref:') trước, sau đó tính các
                    biểu thức ('expr:') trong cùng một khối cấu hình JSON.
        Mô tả     : Bước 1 giải mã tất cả các khóa số hoặc 'ref:' vào từ điển context;
                    Bước 2 dùng chính context đó để tính giá trị cho các khóa 'expr:'.
        Gọi bởi   : _load_config().
        Đầu vào   : section_dict (dict) — Khối cấu hình con từ traffic_config.json.
        Đầu ra    : dict[str, float] — Từ điển các tham số đã được giải mã thành số thực.
        """
        resolved = {}
        # Pha 1: Giải mã toàn bộ hằng số và tham chiếu 'ref:'
        for k, v in section_dict.items():
            if k == "note":
                continue
            if not (isinstance(v, str) and v.strip().startswith("expr:")):
                val = self._resolve_val(v, default_val=None)
                if val is not None:
                    resolved[k] = val
        # Pha 2: Tính toán các biểu thức toán học 'expr:' dựa trên các biến ở Pha 1
        for k, v in section_dict.items():
            if k == "note":
                continue
            if isinstance(v, str) and v.strip().startswith("expr:"):
                val = self._resolve_val(v, default_val=None, context=resolved)
                if val is not None:
                    resolved[k] = val
        return resolved

    def _load_config(self):
        """
        Tác dụng  : Nạp tham số cấu hình từ traffic_config.json.
        Mô tả     : Tính toán tỷ số co giãn alpha, hệ số dãn nhịp D_arrival,
                    tỷ lệ phân bổ Locality, ngưỡng luồng voi và cấu hình cụm.
        Gọi bởi   : __init__().
        Đầu vào   : Không có (sử dụng self.config_path).
        Đầu ra    : None.
        """
        cfg, overlay_cfg, sc_name, base_dir = load_merged_traffic_config(
            base_config_path=self.config_path,
            scenario=self.scenario,
        )
        self.merged_cfg = cfg
        self.scenario_overlay = overlay_cfg
        self.scenario_name = sc_name
        self.base_dir = base_dir

        # 1. Băng thông & Tỷ số co giãn kích thước luồng (Piecewise Flow Size Scaling):
        #    - Giải mã băng thông 1 đường host-access thực nghiệm (C_host_mbps = 15 Mbps),
        #      băng thông 1 đường host-access bài báo (C_paper_mbps = 10,000 Mbps), và biến
        #      điều chỉnh biên độ luồng Voi (elephant_scale_factor = 16.0).
        #    - Tính tự động hệ số alpha_elephant từ tỷ số 1-1 trên đường host-access nhân với
        #      biến điều chỉnh: 'expr:(C_host_mbps / C_paper_mbps) * elephant_scale_factor' = 0.024.
        bw_cfg = cfg.get("bandwidth_scaling", {})
        bw_resolved = self._resolve_section(bw_cfg)
        self.c_paper = bw_resolved.get("C_paper_mbps", DEFAULT_C_PAPER_MBPS)
        self.c_host = bw_resolved.get("C_host_mbps", DEFAULT_C_HOST_MBPS)
        self.alpha_mice = bw_resolved.get("alpha_mice", 1.0)
        self.alpha = bw_resolved.get("alpha_elephant", self.c_host / self.c_paper)
        self.alpha_elephant = self.alpha

        # 2. CPU & Hệ số giãn nhịp thời gian đến D_arrival (CPU Time Dilation):
        #    - Giải mã số core CPU tham chiếu của 1 máy chủ bài báo (CPU_paper_cores = 16),
        #      giới hạn CPU 1 container máy chủ (CPU_host_cores = 0.5) và biến điều chỉnh giãn nhịp
        #      phát luồng (arrival_scale_factor = 0.25).
        #    - Tính tự động hệ số giãn nhịp D_arrival từ tỷ số CPU 1-1 nhân với biến điều chỉnh:
        #      'expr:(CPU_paper_cores / CPU_host_cores) * arrival_scale_factor' = (16.0 / 0.5) * 0.25 = 8.0.
        cpu_cfg = cfg.get("cpu_time_dilation", {})
        cpu_resolved = self._resolve_section(cpu_cfg)
        self.cpu_host = cpu_resolved.get("CPU_host_cores", DEFAULT_CPU_HOST_CORES)
        self.cpu_paper = cpu_resolved.get("CPU_paper_cores", DEFAULT_CPU_PAPER_CORES)
        # Nếu trong traffic_config.json có khai báo biểu thức hoặc giá trị D_arrival thì lấy kết quả
        # đã tính từ biểu thức đó; nếu không khai báo thì fallback về tỷ số CPU_paper / CPU_host.
        self.d_arrival = cpu_resolved.get("D_arrival", self.cpu_paper / self.cpu_host)

        # 3. Ngưỡng phân tách luồng
        th_cfg = cfg.get("flow_threshold", {})
        self.s_threshold = th_cfg.get("S_threshold_bytes", None)
        if self.s_threshold is not None:
            self.s_threshold = float(self.s_threshold)

        # 4. Tự động nhận diện cấu hình Cụm (Cluster-Aware) từ topology_config.json
        topo_path = os.path.join(self.base_dir, "topology_config.json")
        self.clusters_cfg = {}
        self.is_clustered = False
        if os.path.exists(topo_path):
            try:
                with open(topo_path, "r", encoding="utf-8") as tf:
                    tdata = json.load(tf)
                    self.clusters_cfg = tdata.get("clusters", {})
                    self.is_clustered = self.clusters_cfg.get("enabled", False)
            except Exception:
                # [CHANGED] Bỏ qua lỗi đọc cấu hình cụm nếu topology_config thiếu trường
                pass

        # 5. Tỷ lệ phân bổ vùng Locality (Facebook SIGCOMM 2015 Bảng 3)
        loc_cfg = cfg.get("destination_locality", {})
        if self.is_clustered and "clustered" in loc_cfg:
            c_loc = loc_cfg.get("clustered", {})
            self.r_intra_rack = float(c_loc.get("r_intra_rack", 0.129))
            self.r_intra_cluster = float(c_loc.get("r_intra_cluster", 0.575))
            self.r_intra_dc = float(c_loc.get("r_intra_dc", 0.119))
            self.r_extra_dc = float(c_loc.get("r_extra_dc", 0.177))
            tot_r = self.r_intra_rack + self.r_intra_cluster + self.r_intra_dc + self.r_extra_dc
            self.r_intra_rack /= tot_r
            self.r_intra_cluster /= tot_r
            self.r_intra_dc /= tot_r
            self.r_extra_dc /= tot_r
        else:
            f_loc = loc_cfg.get("flat", loc_cfg)
            self.r_intra_rack = float(f_loc.get("r_intra_rack", 0.072))
            self.r_extra_rack = float(f_loc.get("r_extra_rack", 0.850))
            self.r_extra_dc = float(f_loc.get("r_extra_dc", 0.078))
            tot_r = self.r_intra_rack + self.r_extra_rack + self.r_extra_dc
            self.r_intra_rack /= tot_r
            self.r_extra_rack /= tot_r
            self.r_extra_dc /= tot_r

        # 6. Quản trị đa luồng đồng thời & Giao thức Cache UDP
        conc_cfg = cfg.get("concurrency", {})
        self.max_workers = int(self._resolve_val(conc_cfg.get("max_workers"), default_val=DEFAULT_MAX_WORKERS))
        self.min_burst_ratio = float(conc_cfg.get("min_burst_ratio", DEFAULT_MIN_BURST_RATIO))
        self.max_burst_ratio = float(conc_cfg.get("max_burst_ratio", DEFAULT_MAX_BURST_RATIO))
        self.udp_ratio = float(cfg.get("cache_protocol", {}).get("udp_ratio", DEFAULT_UDP_RATIO))

        # 7. Cấu hình mạng & tham số runtime mở rộng từ kịch bản overlay
        net_cfg = cfg.get("network_runtime", {})
        self.iperf_ports = net_cfg.get("iperf_ports", DEFAULT_IPERF_PORTS)
        self.min_sleep_sec = float(net_cfg.get("min_sleep_sec", DEFAULT_MIN_SLEEP_SEC))
        self.max_active_flows = int(net_cfg.get("max_active_flows", 48))
        self.client_timeout_sec = float(net_cfg.get("client_timeout_sec", 20.0))
        self.tcp_fastopen_enabled = bool(net_cfg.get("tcp_fastopen_enabled", False))

        # 7b. Microburst tích hợp & Hotspot background (chỉ kích hoạt khi kịch bản overlay khai báo)
        mb_cfg = cfg.get("microburst_settings", {})
        self.p_burst = float(mb_cfg.get("p_burst", 0.0))
        self.burst_cluster_flows = int(mb_cfg.get("burst_cluster_flows", 0))
        self.burst_size_min_bytes = int(mb_cfg.get("burst_size_min_bytes", 20480))
        self.burst_size_max_bytes = int(mb_cfg.get("burst_size_max_bytes", 81920))
        self.hotspot_background = cfg.get("hotspot_background", {}) or {}

        # 8. Cấu hình mô hình lưu lượng Push/Pull (Traffic Patterns)
        tp_cfg = cfg.get("traffic_patterns", {})
        self.pull_ratio = float(tp_cfg.get("pull_ratio", 0.5))

    def _load_cdf_profiles(self):
        """
        Tác dụng  : Nạp 3 file CSV hồ sơ phân phối ECDF vào bộ nhớ.
        Mô tả     : Đọc 3 file ECDF (flow size, inter-arrival, flow duration)
                    và chuẩn bị mảng nội suy nhanh trên miền log10.
        Gọi bởi   : __init__().
        Đầu vào   : Không có (sử dụng self.profiles_dir).
        Đầu ra    : None.
        """
        fs_path = os.path.join(self.profiles_dir, "cdf_flow_size_unified.csv")
        ia_path = os.path.join(self.profiles_dir, "cdf_inter_arrival_unified.csv")
        fd_path = os.path.join(self.profiles_dir, "cdf_flow_duration_unified.csv")

        for p in [fs_path, ia_path, fd_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"[!] Thiếu file hồ sơ phân phối ECDF: {p}. Hãy chạy controller/supply/blend_cdfs.py trước!"
                )

        self.df_flow_size = pd.read_csv(fs_path)
        self.df_inter_arrival = pd.read_csv(ia_path)
        self.df_duration = pd.read_csv(fd_path)

        # Mảng cho nội suy nhanh (u_grid, log_values)
        self.u_fs = self.df_flow_size["cdf"].values
        self.log_v_fs = np.log10(np.maximum(self.df_flow_size["value"].values, 1.0))

        self.u_ia = self.df_inter_arrival["cdf"].values
        self.log_v_ia = np.log10(np.maximum(self.df_inter_arrival["value"].values, 1e-9))

        self.u_fd = self.df_duration["cdf"].values
        self.log_v_fd = np.log10(np.maximum(self.df_duration["value"].values, 1e-6))

    def scale_flow_size(self, s_paper):
        """
        Tác dụng  : Co giãn kích thước luồng theo mô hình Piecewise Continuous.
        Mô tả     : Giữ nguyên luồng chuột dưới ngưỡng S_threshold, co giãn luồng
                    voi lớn hơn ngưỡng theo tỷ số alpha = C_host / C_paper.
        Gọi bởi   : sample_flow_size().
        Đầu vào   : s_paper (float/int) — Dung lượng luồng gốc trong bài báo (Bytes).
        Đầu ra    : int — Dung lượng luồng đã co giãn phù hợp topo thí nghiệm.
        """
        if self.s_threshold is not None and self.s_threshold > 0:
            if s_paper <= self.s_threshold:
                s_scaled = s_paper * self.alpha_mice
            else:
                s_scaled = (self.s_threshold * self.alpha_mice) + (s_paper - self.s_threshold) * self.alpha_elephant
        else:
            s_scaled = s_paper * self.alpha_elephant
        return max(int(round(s_scaled)), MIN_FLOW_SIZE_BYTES)

    def sample_flow_size(self):
        """
        Tác dụng  : Lấy mẫu kích thước luồng dữ liệu (Bytes).
        Mô tả     : Nghịch đảo ECDF trên thang log10 và áp dụng scale_flow_size.
        Gọi bởi   : traffic_generator.py trong vòng lặp sinh tải.
        Đầu vào   : Không có.
        Đầu ra    : tuple[int, int] — (s_paper, s_scaled) dung lượng gốc và co giãn.
        """
        u = self.rng.uniform(0.001, 0.999)
        log_s = np.interp(u, self.u_fs, self.log_v_fs)
        s_paper = 10.0 ** log_s
        s_scaled = self.scale_flow_size(s_paper)
        return int(round(s_paper)), s_scaled

    def sample_inter_arrival(self):
        """
        Tác dụng  : Lấy mẫu khoảng thời gian chờ giữa 2 luồng liên tiếp (giây).
        Mô tả     : Nghịch đảo ECDF thời gian liên đến và nhân hệ số dãn nhịp
                    D_arrival theo năng lực CPU máy ảo.
        Gọi bởi   : traffic_generator.py để tính thời điểm dispatch luồng kế tiếp.
        Đầu vào   : Không có.
        Đầu ra    : tuple[float, float] — (dt_paper, dt_scaled) tính bằng giây.
        """
        u = self.rng.uniform(0.001, 0.999)
        log_dt = np.interp(u, self.u_ia, self.log_v_ia)
        dt_paper = 10.0 ** log_dt

        dt_scaled = dt_paper * self.d_arrival
        dt_scaled = max(dt_scaled, self.min_sleep_sec)
        return dt_paper, dt_scaled

    def sample_flow_duration(self):
        """
        Tác dụng  : Lấy mẫu thời lượng lý thuyết của luồng (giây).
        Mô tả     : Nghịch đảo ECDF thời lượng luồng phục vụ đối soát và kiểm chứng.
        Gọi bởi   : Các module phân tích hoặc đối soát độc lập.
        Đầu vào   : Không có.
        Đầu ra    : float — Thời lượng luồng lý thuyết (giây).
        """
        u = self.rng.uniform(0.001, 0.999)
        log_dur = np.interp(u, self.u_fd, self.log_v_fd)
        dur_paper = 10.0 ** log_dur
        return dur_paper

    def sample_protocol(self):
        """
        Tác dụng  : Lấy mẫu giao thức truyền dẫn (TCP hoặc UDP).
        Mô tả     : Phân bổ theo tỷ lệ cấu hình (mặc định 18.4% UDP Memcached).
        Gọi bởi   : traffic_generator.py khi khởi tạo thuộc tính luồng.
        Đầu vào   : Không có.
        Đầu ra    : str — "tcp" hoặc "udp".
        """
        return "udp" if self.rng.random() < self.udp_ratio else "tcp"

    def sample_flow_pattern(self, proto="tcp"):
        """
        Tác dụng  : Lấy mẫu mô hình lưu lượng Client-Push (Upload) hoặc Client-Pull (Download).
        Mô tả     : Phân bổ ngẫu nhiên theo tỷ lệ pull_ratio (mặc định 0.5) cho các luồng TCP.
                    Luồng UDP luôn hoạt động ở chế độ Push (do UDP là giao thức không kết nối).
        Gọi bởi   : traffic_generator.py trước khi phát luồng.
        Đầu vào   : proto (str) — Giao thức truyền ("tcp" hoặc "udp").
        Đầu ra    : str — "pull" hoặc "push".
        """
        if str(proto).lower() == "udp":
            return "push"
        return "pull" if self.rng.random() < getattr(self, "pull_ratio", 0.5) else "push"

    def sample_destination(self, src_host_name, all_hosts_dict):
        """
        Tác dụng  : Lấy mẫu máy đích và phân vùng mạng theo mô hình Locality.
        Mô tả     : Phân bổ theo 4 cấp (Intra-Rack, Intra-Cluster, Intra-DC,
                    Extra-DC) hoặc 3 cấp phẳng tùy thuộc cấu hình cụm topology.
        Gọi bởi   : traffic_generator.py khi chọn cặp host gửi nhận.
        Đầu vào   : src_host_name (str) — Tên host nguồn.
                    all_hosts_dict (dict) — Danh sách toàn bộ host trong mạng.
        Đầu ra    : tuple[str, str] — (dst_host_name, zone_label).
        """
        internal_hosts = sorted(h for h in all_hosts_dict.keys() if h != "inet")
        inet_host = "inet" if "inet" in all_hosts_dict else None

        def get_rack_num(h_name):
            """
            Tác dụng  : Trích xuất chỉ số Rack từ tên của host.
            Mô tả     : Tách chuỗi h{rack}_{host} hoặc tính toán theo số thứ tự.
            Gọi bởi   : sample_destination().
            Đầu vào   : h_name (str) — Tên host (ví dụ: 'h1_1', 'h5_3').
            Đầu ra    : int — Số hiệu rack (1..8).
            """
            if "_" in h_name:
                try:
                    return int(h_name.split("_")[0].replace("h", ""))
                except Exception:
                    # [CHANGED] Fallback về rack 1 nếu tên host dạng có gạch dưới bị lỗi parse
                    return 1
            try:
                n = int(re.sub(r"\D", "", h_name))
                return (n - 1) // 4 + 1
            except Exception:
                # [CHANGED] Fallback về rack 1 nếu không parse được số thứ tự host
                return 1

        def get_cluster_name(r_num):
            """
            Tác dụng  : Xác định tên Cụm (Cluster) tương ứng với chỉ số Rack.
            Mô tả     : Tra cứu cấu hình topology_config.json hoặc chia đều 2 nửa.
            Gọi bởi   : sample_destination().
            Đầu vào   : r_num (int) — Số hiệu rack.
            Đầu ra    : str — Tên cụm ('cluster_1', 'cluster_2' hoặc 'default').
            """
            if not self.is_clustered:
                return "default"
            for cl_key in ["cluster_1", "cluster_2"]:
                cl_info = self.clusters_cfg.get(cl_key, {})
                racks = cl_info.get("racks", [])
                access_switches = cl_info.get("access_switches", [])
                if r_num in racks or f"a{r_num}" in access_switches:
                    return cl_key
            return "cluster_1" if r_num <= 4 else "cluster_2"

        src_rack = get_rack_num(src_host_name)
        src_cluster = get_cluster_name(src_rack)

        intra_rack_cand = []
        intra_cluster_cand = []
        intra_dc_cand = []

        for h in internal_hosts:
            if h == src_host_name:
                continue
            h_rack = get_rack_num(h)
            h_cluster = get_cluster_name(h_rack)
            if h_rack == src_rack:
                intra_rack_cand.append(h)
            elif h_cluster == src_cluster:
                intra_cluster_cand.append(h)
            else:
                intra_dc_cand.append(h)

        other_internal = [h for h in internal_hosts if h != src_host_name]
        u = self.rng.random()

        if self.is_clustered:
            # === PHÂN BỔ 4 CẤP ĐỘ CLUSTER-AWARE ===
            th_intra_rack = self.r_intra_rack
            th_intra_cluster = th_intra_rack + self.r_intra_cluster
            th_intra_dc = th_intra_cluster + self.r_intra_dc

            if u <= th_intra_rack:
                dst = self.rng.choice(intra_rack_cand) if intra_rack_cand else (self.rng.choice(other_internal) if other_internal else src_host_name)
                zone = "Intra-Rack"
            elif u <= th_intra_cluster:
                dst = self.rng.choice(intra_cluster_cand) if intra_cluster_cand else (self.rng.choice(intra_dc_cand) if intra_dc_cand else (self.rng.choice(other_internal) if other_internal else src_host_name))
                zone = "Intra-Cluster"
            elif u <= th_intra_dc or not inet_host:
                dst = self.rng.choice(intra_dc_cand) if intra_dc_cand else (self.rng.choice(other_internal) if other_internal else src_host_name)
                zone = "Intra-DC"
            else:
                dst = inet_host
                zone = "Extra-DC"
        else:
            # === PHÂN BỔ 3 CẤP ĐỘ FALLBACK FLAT MESH ===
            extra_rack_cand = [h for h in internal_hosts if h != src_host_name and get_rack_num(h) != src_rack]
            th_intra = self.r_intra_rack
            th_extra = th_intra + self.r_extra_rack

            if u <= th_intra:
                dst = self.rng.choice(intra_rack_cand) if intra_rack_cand else (self.rng.choice(other_internal) if other_internal else src_host_name)
                zone = "Intra-Rack"
            elif u <= th_extra or not inet_host:
                dst = self.rng.choice(extra_rack_cand) if extra_rack_cand else (self.rng.choice(other_internal) if other_internal else src_host_name)
                zone = "Extra-Rack"
            else:
                dst = inet_host
                zone = "Extra-DC"

        return dst, zone


def main():
    """
    Tác dụng  : Kiểm thử độc lập module UnifiedCdfSampler từ dòng lệnh.
    Mô tả     : Khởi tạo sampler, in cấu hình co giãn và lấy mẫu ngẫu nhiên
                10 luồng trên mô hình giả lập 32 hosts DCN Spine-Leaf.
    Gọi bởi   : Entrypoint `if __name__ == "__main__":`.
    Đầu vào   : Không có.
    Đầu ra    : None.
    """
    print("[*] Kiểm thử độc lập module UnifiedCdfSampler (Kiến trúc 4 Hosts/Rack)...")
    sampler = UnifiedCdfSampler()

    print(f" [+] Cấu hình: C_host={sampler.c_host} Mbps | C_paper={sampler.c_paper} Mbps | alpha={sampler.alpha:.5f}")
    print(f" [+] Dãn nhịp phát: CPU_host={sampler.cpu_host} | CPU_paper={sampler.cpu_paper} | D_arrival={sampler.d_arrival:.2f}x")
    if sampler.is_clustered:
        print(f" [+] Phân bổ Locality (4 cấp Cụm): Intra-Rack={sampler.r_intra_rack*100:.1f}%, Intra-Cluster={sampler.r_intra_cluster*100:.1f}%, Intra-DC={sampler.r_intra_dc*100:.1f}%, Internet={sampler.r_extra_dc*100:.1f}%\n")
    else:
        print(f" [+] Phân bổ Locality (3 cấp Phẳng): Intra-Rack={sampler.r_intra_rack*100:.1f}%, Extra-Rack={sampler.r_extra_rack*100:.1f}%, Internet={sampler.r_extra_dc*100:.1f}%\n")

    # Mô phỏng 8 Racks x 4 Hosts = 32 Hosts nội bộ + 1 node Internet
    dummy_hosts = {}
    for r in range(1, 9):
        for h in range(1, 5):
            idx = (r - 1) * 4 + h
            dummy_hosts[f"h{r}_{h}"] = {"ip": f"10.0.0.{idx}"}
    dummy_hosts["inet"] = {"ip": "10.0.0.100"}

    print(f"[*] Khởi tạo mock 32 Hosts ({len(dummy_hosts)} nodes tổng cộng). Lấy mẫu ngẫu nhiên 10 luồng:")
    sample_srcs = ["h1_1", "h1_2", "h2_1", "h3_4", "h8_2"]
    for i in range(1, 11):
        src = random.choice(sample_srcs)
        s_raw, s_scaled = sampler.sample_flow_size()
        dt_raw, dt_scaled = sampler.sample_inter_arrival()
        dst, zone = sampler.sample_destination(src, dummy_hosts)
        port = random.choice(sampler.iperf_ports)

        print(f"  #{i:02d}: [{zone:<10}] {src} -> {dst} | Size: {s_raw:,.0f} B (scaled: {s_scaled:,.0f} B) | Wait: {dt_scaled*1000:.2f} ms | Port: {port}")

    print("\n[V] Kiểm thử thành công! Module đã sẵn sàng tích hợp vào traffic_generator.py.")


if __name__ == "__main__":
    main()
