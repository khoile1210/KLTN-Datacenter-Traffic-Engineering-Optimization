#!/usr/bin/env python3
"""
Tên file: traffic_generator.py
Mô tả   : Bộ sinh lưu lượng nền thống nhất cho mạng Datacenter SDN Spine-Leaf:
          - Tích hợp module toán học UnifiedCdfSampler (ACM SIGCOMM 2015).
          - Đồng nhất công cụ phát lưu lượng qua DCN Flow Engine client.
          - Điều hướng máy đích theo phân phối 3/4 vùng Locality.
          - Điều phối nhịp phát mở rộng (Time Dilation) theo CPU.
          - Hỗ trợ đa cổng Flow Engine để chống nghẽn server.
          - Chế độ mặc định: Chạy liên tục vô hạn cho tới khi ngắt Ctrl+C.
          - Hỗ trợ ngắt tức thì và dọn dẹp sạch tiến trình trên container.
Chạy    : python controller/traffic_generator.py [--duration 1h] [--flows 1000]
"""

# ==============================================================================
# 1. Standard library
# ==============================================================================
import argparse
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    wait as wait_futures,
)
import os
import random
import re
import signal
import subprocess
import sys
import time

# Đảm bảo UTF-8 cho luồng xuất chuẩn
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ==============================================================================
# 2. Third-party
# ==============================================================================
# (Không sử dụng thư viện bên ngoài)

# ==============================================================================
# 3. Project-local
# ==============================================================================
# [CHANGED] Nạp module UnifiedCdfSampler theo cấu trúc phân nhóm import
try:
    from unified_sampler import UnifiedCdfSampler
except ImportError:
    # [CHANGED] Fallback import từ package controller nếu chạy từ root thư mục
    from controller.unified_sampler import UnifiedCdfSampler

# ==============================================================================
# CẤU HÌNH
# ==============================================================================
# [CHANGED] Chuẩn hóa khối biến cấu hình và hằng số tập trung ở đầu file
DEFAULT_MAX_ACTIVE_FLOWS = 48  # Giới hạn an toàn chống cạn socket và PID
DEFAULT_CLIENT_TIMEOUT_SEC = 20  # Timeout tối đa cho 1 luồng client đơn lẻ
DEFAULT_SERVER_CLEAN_TIMEOUT_SEC = 2  # Timeout dọn dẹp tiến trình server cũ
DEFAULT_CLEANUP_TIMEOUT_SEC = 3  # Timeout dọn dẹp tiến trình khi thoát
DEFAULT_FALLBACK_ELEPHANT_THRESHOLD = 65536  # Ngưỡng luồng voi mặc định (B)
DEFAULT_ENGINE_SCRIPT = "dcn_flow_engine.py"
ENGINE_PATH = os.path.join(os.path.dirname(__file__), DEFAULT_ENGINE_SCRIPT)

RUNNING = True


def handle_stop_signal(sig, frame):
    """
    Tác dụng  : Xử lý tín hiệu dừng chương trình (SIGINT, SIGTERM).
    Mô tả     : Đặt cờ RUNNING về False và kích hoạt ngoại lệ
                KeyboardInterrupt để ngắt tức thì chu kỳ ngủ mà không trễ.
    Gọi bởi   : Hệ điều hành khi nhận tín hiệu SIGINT hoặc SIGTERM.
    Đầu vào   : sig (int) — Mã tín hiệu nhận được.
                frame (frame object) — Khung thực thi hiện thời.
    Đầu ra    : None. Ngoại lệ KeyboardInterrupt được kích hoạt.
    """
    global RUNNING
    RUNNING = False
    raise KeyboardInterrupt


# Đăng ký bắt tín hiệu dừng chủ động
signal.signal(signal.SIGINT, handle_stop_signal)
if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, handle_stop_signal)


def precise_sleep(duration_sec):
    """
    Tác dụng  : Bộ đếm thời gian ngủ chính xác cao lai ghép 2 pha.
    Mô tả     : Pha 1 dùng time.sleep nhường CPU cho Docker/OVS/Ryu;
                pha 2 spin-wait với perf_counter để sai số < 1 microsecond.
    Gọi bởi   : Vòng lặp phát luồng trong main() để đồng bộ nhịp phát.
    Đầu vào   : duration_sec (float) — Thời gian cần ngủ tính theo giây.
    Đầu ra    : None.
    """
    if duration_sec <= 0:
        return
    t_target = time.perf_counter() + duration_sec
    if duration_sec > 0.002:
        time.sleep(duration_sec - 0.0015)
    while time.perf_counter() < t_target:
        pass


def discover_docker_hosts():
    """
    Tác dụng  : Quét và lấy địa chỉ IP của các container Containernet.
    Mô tả     : Gọi docker ps, lọc bỏ switch OVS, trích xuất IP dải 10.0.0.x
                của từng host nội bộ (h1_1..h8_4) và node Internet (inet).
    Gọi bởi   : main() khi bắt đầu tiến trình sinh tải.
    Đầu vào   : Không có.
    Đầu ra    : dict — Từ điển ánh xạ short_name sang container_name và IP.
    """
    print("[*] Đang quét các Docker container của mạng DCN Spine-Leaf...")
    try:
        docker_ps = subprocess.check_output(
            "docker ps --format '{{.Names}}'",
            shell=True
        ).decode().strip().split("\n")
    except Exception as e:
        print(f"[!] Lỗi truy vấn Docker daemon: {e}")
        return {}

    discovered_hosts = {}
    for c_name in docker_ps:
        if c_name.startswith("mn."):
            short_name = c_name.replace("mn.", "")
            # Lọc bỏ triệt để switch containers (a1..a8, ag1..ag4, c1..c2)
            if not (re.match(r"^h\d+_\d+$", short_name) or short_name == "inet"):
                continue

            try:
                ip_out = subprocess.check_output(
                    f"docker exec {c_name} ip -4 -o addr show",
                    shell=True,
                    stderr=subprocess.DEVNULL
                ).decode()
                # Chỉ lấy IP dải host DCN 10.0.0.x (loại trừ 10.255.0.x của proxy-int)
                match = re.search(r"inet\s+(10\.0\.0\.\d+)/\d+", ip_out)
                if match:
                    ip_addr = match.group(1)
                    discovered_hosts[short_name] = {
                        "container_name": c_name,
                        "ip": ip_addr
                    }
            except Exception:
                # [CHANGED] Bỏ qua lỗi truy vấn container không phản hồi để tiếp tục
                pass

    print(f"[+] Nhận diện thành công {len(discovered_hosts)} Docker Hosts trong mạng DCN:")
    for name, info in discovered_hosts.items():
        print(f"    - Node: {name:<6} | Container: {info['container_name']:<12} | IP DCN: {info['ip']}")

    return discovered_hosts


def exec_in_container(container_name, command, is_background=True, wait_timeout=None):
    """
    Tác dụng  : Thực thi câu lệnh bên trong container qua docker exec.
    Mô tả     : Hỗ trợ thực thi ngầm (-d) không chặn luồng chính hoặc
                chờ hoàn thành tuần tự với thời gian timeout chỉ định.
    Gọi bởi   : start_flow_servers, send_single_flow.
    Đầu vào   : container_name (str) — Tên Docker container.
                command (str) — Chuỗi câu lệnh cần thực thi.
                is_background (bool) — Cờ chạy ngầm (-d) trong container.
                wait_timeout (float/None) — Giới hạn thời gian chờ lệnh.
    Đầu ra    : subprocess.Popen, subprocess.CompletedProcess hoặc None.
    """
    bg_flag = "-d" if is_background else ""
    full_cmd = f"docker exec {bg_flag} {container_name} {command}"
    if is_background:
        return subprocess.Popen(
            full_cmd,
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    else:
        try:
            return subprocess.run(
                full_cmd,
                shell=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=wait_timeout
            )
        except Exception:
            # [CHANGED] Trả về None khi docker exec bị timeout hoặc lỗi tiến trình
            return None


def start_flow_servers(host_dict, iperf_ports):
    """
    Tác dụng  : Khởi động DCN Flow Engine Server đa luồng trên các container.
    Mô tả     : Dọn sạch tiến trình cũ, sao chép dcn_flow_engine.py vào /tmp,
                bật Flow Server daemon đa cổng (5201-5204) trên toàn bộ host.
    Gọi bởi   : main() trước khi bắt đầu bơm luồng tải.
    Đầu vào   : host_dict (dict) — Danh sách host đã quét được trong mạng.
                iperf_ports (list[int]) — Danh sách cổng lắng nghe dịch vụ.
    Đầu ra    : None.
    """
    ports_str = ",".join(map(str, iperf_ports))
    print(f"[*] Phổ biến DCN Flow Engine và khởi động server đa cổng [{ports_str}] trên {len(host_dict)} containers...")
    procs = []
    for h_name, h_info in host_dict.items():
        c_name = h_info['container_name']
        # Dọn dẹp sạch tiến trình cũ (đặc biệt diệt iperf3 -s để không chiếm cổng của dcn_flow_engine)
        cmd_clean = f"docker exec {c_name} killall -9 iperf3 2>/dev/null; docker exec {c_name} pkill -f dcn_flow_engine.py 2>/dev/null"
        procs.append(subprocess.Popen(cmd_clean, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

        # Sao chép dcn_flow_engine.py vào container nếu có
        if os.path.exists(ENGINE_PATH):
            subprocess.run(f"docker cp \"{ENGINE_PATH}\" {c_name}:/tmp/dcn_flow_engine.py", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for p in procs:
        try:
            p.wait(timeout=DEFAULT_SERVER_CLEAN_TIMEOUT_SEC)
        except Exception:
            # [CHANGED] Bỏ qua timeout khi chờ dọn tiến trình cũ để tiếp tục khởi tạo
            pass

    for h_name, h_info in host_dict.items():
        c_name = h_info["container_name"]
        # Khởi chạy độc quyền Flow Server chính (TCP + UDP) trên các cổng 5201-5204
        exec_in_container(c_name, f"python3 /tmp/dcn_flow_engine.py --server -p {ports_str}", is_background=True)

    time.sleep(1.5)
    print(f"[+] Toàn bộ Flow Servers ({len(host_dict)} hosts x {len(iperf_ports)} ports) đã sẵn sàng.")


def cleanup_traffic_processes(host_dict):
    """
    Tác dụng  : Dọn dẹp sạch toàn bộ tiến trình sinh tải trên các container.
    Mô tả     : Gửi lệnh pkill và killall song song tới toàn bộ container
                để giải phóng tài nguyên CPU và tránh bắn trộm traffic rác.
    Gọi bởi   : main() trong khối finally khi kết thúc chương trình.
    Đầu vào   : host_dict (dict) — Từ điển các host trong topo.
    Đầu ra    : None.
    """
    print("\n[*] Đang dọn dẹp triệt để các tiến trình sinh tải trên toàn bộ container...")
    procs = []
    for h_name, h_info in host_dict.items():
        c_name = h_info['container_name']
        cmd = f"docker exec {c_name} pkill -f dcn_flow_engine.py 2>/dev/null; docker exec {c_name} killall -9 iperf3 2>/dev/null"
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)

    for p in procs:
        try:
            p.wait(timeout=DEFAULT_CLEANUP_TIMEOUT_SEC)
        except Exception:
            # [CHANGED] Bỏ qua timeout dọn dẹp khi thoát để tránh treo tiến trình
            pass
    print("[+] Hoàn tất dọn dẹp. Mọi tiến trình sinh tải đã được giải phóng an toàn.")


def parse_duration_arg(val):
    """
    Tác dụng  : Phân tích cú pháp chuỗi thời lượng thành số giây float.
    Mô tả     : Hỗ trợ linh hoạt cả số giây (3600, 3600s), số phút (60m)
                lẫn số giờ (1h, 1.5h) hoặc trả về None nếu không truyền.
    Gọi bởi   : parse_arguments() khi phân tích tham số dòng lệnh --duration.
    Đầu vào   : val (str/float/int/None) — Giá trị thời lượng đầu vào.
    Đầu ra    : float hoặc None — Tổng số giây tương ứng.
    """
    if val is None:
        return None
    val_str = str(val).strip().lower()
    try:
        if val_str.endswith("h"):
            return float(val_str[:-1]) * 3600.0
        elif val_str.endswith("m"):
            return float(val_str[:-1]) * 60.0
        elif val_str.endswith("s"):
            return float(val_str[:-1])
        return float(val_str)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Định dạng thời gian không hợp lệ: '{val}'. Ví dụ hợp lệ: 3600, 1h, 60m, 1800s."
        )


def parse_arguments():
    """
    Tác dụng  : Phân tích các đối số dòng lệnh của chương trình.
    Mô tả     : Thiết lập ArgumentParser để cấu hình --duration, --flows
                và đường dẫn file cấu hình traffic_config.json.
    Gọi bởi   : main() tại điểm bắt đầu thực thi.
    Đầu vào   : Không có (đọc trực tiếp từ sys.argv).
    Đầu ra    : argparse.Namespace — Đối tượng chứa các tùy chọn dòng lệnh.
    """
    parser = argparse.ArgumentParser(
        description="Unified DCN Traffic Generator (Facebook SIGCOMM 2015 Workload)"
    )
    parser.add_argument(
        "--duration", type=parse_duration_arg, default=None,
        help="Thời gian sinh tải tối đa (hỗ trợ số giây như 3600, hoặc chuỗi thời gian như 1h, 60m). Mặc định: None (chạy liên tục vô hạn cho tới khi người dùng chủ động ngắt bằng Ctrl + C)"
    )
    parser.add_argument(
        "--flows", type=int, default=None,
        help="Số lượng luồng tối đa cần phát. Mặc định: None (chạy liên tục vô hạn cho tới khi người dùng chủ động ngắt bằng Ctrl + C)"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Đường dẫn file cấu hình traffic_config.json"
    )
    parser.add_argument(
        "--pull-ratio", type=float, default=None,
        help="Tỷ lệ luồng Client-Pull (Download). Mặc định lấy từ traffic_config.json (0.5 = 50%% Pull, 50%% Push)"
    )
    return parser.parse_args()


def main():
    """
    Tác dụng  : Điều phối toàn bộ tiến trình sinh lưu lượng mạng DCN.
    Mô tả     : Quét host topo, khởi chạy flow server, lấy mẫu IAT/size từ
                hồ sơ Facebook ECDF, dispatch luồng đa luồng bất đồng bộ.
    Gọi bởi   : Entrypoint `if __name__ == "__main__":`.
    Đầu vào   : Không có.
    Đầu ra    : None.
    """
    args = parse_arguments()

    hosts = discover_docker_hosts()
    if len(hosts) < 2:
        print("[!] Không tìm thấy đủ container với IP mạng 10.x.x.x. Hãy khởi động spine_leaf_topo.py trước!")
        sys.exit(1)

    sampler = UnifiedCdfSampler(config_path=args.config)
    if args.pull_ratio is not None:
        sampler.pull_ratio = max(0.0, min(1.0, float(args.pull_ratio)))
    start_flow_servers(hosts, sampler.iperf_ports)

    # Danh sách các host nội bộ tham gia phát sinh luồng
    internal_hosts = [h for h in hosts.keys() if h != "inet"]

    mode_desc = "VÔ HẠN (Chỉ dừng khi người dùng chủ động bấm Ctrl + C)"
    if args.duration:
        hours = args.duration / 3600.0
        mins = args.duration / 60.0
        if hours >= 1.0:
            time_str = f"{hours:.2f} giờ ({args.duration:,.0f} giây)"
        else:
            time_str = f"{mins:.2f} phút ({args.duration:,.0f} giây)"
        mode_desc = f"HẸN GIỜ: {time_str} (Tự động dừng hoặc bấm Ctrl + C để ngắt sớm)"
    elif args.flows:
        mode_desc = f"Giới hạn số luồng: {args.flows:,} luồng (hoặc bấm Ctrl + C để dừng sớm)"

    print("\n" + "=" * 80)
    print("[*] BẮT ĐẦU SINH TẢI DATACENTER THỐNG NHẤT (UNIFIED DCN WORKLOAD - v4)")
    print(f"    - Băng thông cấu hình : {sampler.c_host} Mbps (Hệ số scale alpha = {sampler.alpha:.5f})")
    print(f"    - Giãn nhịp phát      : {sampler.d_arrival:.1f}x (Bảo toàn độ tải CPU máy chủ ảo)")

    # [CHANGED] Khai báo num_internal để tính toán worker_count an toàn
    num_internal = len(internal_hosts)
    # Hệ số đệm an toàn 2x (Headroom Factor) hấp thụ hoàn toàn các luồng voi gối đầu
    worker_count = max(sampler.max_workers, num_internal) * 2

    if sampler.is_clustered:
        print(f"    - Phân bổ 4 cấp Cụm   : Intra-Rack={sampler.r_intra_rack*100:.1f}%, Intra-Cluster={sampler.r_intra_cluster*100:.1f}%, Intra-DC={sampler.r_intra_dc*100:.1f}%, Internet={sampler.r_extra_dc*100:.1f}%")
    else:
        print(f"    - Phân bổ 3 vùng phẳng: Intra={sampler.r_intra_rack*100:.1f}%, Extra={sampler.r_extra_rack*100:.1f}%, Internet={sampler.r_extra_dc*100:.1f}%")
    print(f"    - Cơ chế điều phối   : Continuous Point-Process Dispatch (ECDF Drift-Compensated Hybrid Timer)")
    print(f"    - Bơm tải đa luồng   : ThreadPoolExecutor (max_workers={worker_count}, max_active_flows={DEFAULT_MAX_ACTIVE_FLOWS})")
    print(f"    - Giao thức phân vùng : {sampler.udp_ratio*100:.1f}% UDP Cache (Memcached), {(1.0-sampler.udp_ratio)*100:.1f}% TCP")
    print(f"    - Cổng đa kênh        : {sampler.iperf_ports} (Chống nghẽn server busy)")
    print(f"    - Chế độ hoạt động    : {mode_desc}")
    print("=" * 80 + "\n")

    start_time = time.time()
    flow_count = 0
    zone_stats = {}
    executor = ThreadPoolExecutor(max_workers=worker_count)
    active_futures = set()
    max_active_flows = DEFAULT_MAX_ACTIVE_FLOWS
    target_dispatch_time = time.perf_counter()
    last_log_time = time.time()
    last_log_flows = 0

    def send_single_flow(src_cname, src_ip, dst_ip, port, s_bytes, protocol, mode="push"):
        """
        Tác dụng  : Gửi 1 luồng lưu lượng đơn lẻ từ container nguồn tới đích (hỗ trợ Push và Pull).
        Mô tả     : Kích hoạt client dcn_flow_engine.py bên trong container
                    nguồn với timeout xác định để tránh treo worker.
        Gọi bởi   : executor.submit() trong vòng lặp phát luồng chính.
        Đầu vào   : src_cname (str) — Tên container nguồn.
                    src_ip (str) — IP nguồn bind.
                    dst_ip (str) — IP đích.
                    port (int) — Cổng dịch vụ đích.
                    s_bytes (int) — Kích thước dữ liệu cần truyền (Bytes).
                    protocol (str) — Giao thức ("tcp" hoặc "udp").
                    mode (str) — Chế độ truyền ("push" hoặc "pull").
        Đầu ra    : None.
        """
        flow_cmd = f"python3 /tmp/dcn_flow_engine.py --client -d {dst_ip} -p {port} -b {s_bytes} -B {src_ip} --proto {protocol} --mode {mode}"
        exec_in_container(
            src_cname,
            flow_cmd,
            is_background=False,
            wait_timeout=DEFAULT_CLIENT_TIMEOUT_SEC
        )

    try:
        while RUNNING:
            if args.duration and (time.time() - start_time) >= args.duration:
                print(f"\n[*] Đã đạt giới hạn thời gian chạy ({args.duration}s). Tự động dừng sinh tải.")
                break
            if args.flows and flow_count >= args.flows:
                print(f"\n[*] Đã phát đủ {args.flows:,} luồng. Tự động dừng sinh tải.")
                break

            # 1. Lấy mẫu IAT cho luồng kế tiếp từ ECDF Facebook sau dãn nhịp D_arrival
            dt_raw, dt_scaled = sampler.sample_inter_arrival()
            target_dispatch_time += dt_scaled

            # 2. Điều hòa nhịp phát chính xác cao (Drift Compensation & Hybrid Sleep)
            now = time.perf_counter()
            if target_dispatch_time > now:
                precise_sleep(target_dispatch_time - now)
            else:
                # Nếu hệ thống bị nghẽn nhẹ, tái đồng bộ mốc để không dồn dập tích tụ
                target_dispatch_time = now

            # 3. Lấy mẫu thuộc tính luồng (Locality, Flow Size, Protocol, Port)
            src_name = random.choice(internal_hosts)
            src_info = hosts[src_name]
            dst_name, zone = sampler.sample_destination(src_name, hosts)
            dst_info = hosts[dst_name]
            zone_stats[zone] = zone_stats.get(zone, 0) + 1

            s_raw, s_scaled = sampler.sample_flow_size()
            proto = sampler.sample_protocol()
            port = random.choice(sampler.iperf_ports)
            mode = sampler.sample_flow_pattern(proto)

            # 4. Kiểm soát Backpressure trượt: Dọn dẹp futures đã hoàn tất
            active_futures = {f for f in active_futures if not f.done()}
            while len(active_futures) >= max_active_flows and RUNNING:
                done, _ = wait_futures(active_futures, timeout=0.05, return_when=FIRST_COMPLETED)
                active_futures.difference_update(done)

            # 5. Đẩy luồng bất đồng bộ vào ThreadPoolExecutor (non-blocking)
            fut = executor.submit(
                send_single_flow,
                src_info["container_name"],
                src_info["ip"],
                dst_info["ip"],
                port,
                s_scaled,
                proto,
                mode
            )
            active_futures.add(fut)
            flow_count += 1

            # 6. Ghi nhật ký tiến độ định kỳ (mỗi 5 giây hoặc mỗi 200 luồng hoặc khi có luồng voi)
            cur_time = time.time()
            eleph_thresh = sampler.s_threshold if (sampler.s_threshold and sampler.s_threshold > 0) else DEFAULT_FALLBACK_ELEPHANT_THRESHOLD
            is_elephant = (s_scaled >= eleph_thresh)
            if (cur_time - last_log_time >= 5.0) or (flow_count - last_log_flows >= 200) or is_elephant:
                elapsed_min = (cur_time - start_time) / 60
                active_cnt = len([f for f in active_futures if not f.done()])
                eleph_str = " [CÓ LUỒNG VOI]" if is_elephant else ""
                print(f"[{time.strftime('%H:%M:%S')}] [{elapsed_min:.1f}m] Phát luồng #{flow_count:,} | IAT: {dt_scaled*1000:.2f}ms | Đang chạy: {active_cnt}/{max_active_flows} | {src_name}->{dst_name} ({s_scaled:,.0f}B, {proto.upper()}){eleph_str}")
                last_log_time = cur_time
                last_log_flows = flow_count

    except KeyboardInterrupt:
        print("\n[!] Đã nhận tín hiệu ngắt chủ động từ người dùng (Ctrl + C). Đang tiến hành dừng...")
    except Exception as e:
        print(f"\n[!] Lỗi phát sinh trong quá trình sinh tải: {e}")
    finally:
        try:
            executor.shutdown(wait=False)
        except Exception:
            # [CHANGED] Bỏ qua ngoại lệ khi tắt executor để đảm bảo in tổng kết
            pass
        total_time_sec = time.time() - start_time
        print("\n" + "=" * 80)
        print("[*] TỔNG KẾT TIẾN TRÌNH SINH TẢI:")
        print(f"    - Thời gian chạy thực tế : {total_time_sec / 60:.2f} phút ({total_time_sec:.1f} giây)")
        print(f"    - Tổng số luồng đã phát  : {flow_count:,} luồng")
        if total_time_sec > 0:
            print(f"    - Tốc độ trung bình      : {flow_count / total_time_sec:.2f} luồng/giây (Trung bình IAT: {total_time_sec*1000 / max(flow_count, 1):.2f} ms)")
        if flow_count > 0:
            print("    - Tỷ lệ các vùng phân bổ :")
            for z, cnt in sorted(zone_stats.items()):
                print(f"      + {z:<14}: {cnt:,} luồng ({cnt/flow_count*100:.1f}%)")
        print("=" * 80)
        cleanup_traffic_processes(hosts)


if __name__ == "__main__":
    main()
