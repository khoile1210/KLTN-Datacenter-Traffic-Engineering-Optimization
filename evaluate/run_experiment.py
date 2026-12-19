#!/usr/bin/env python3
"""
Tên file: run_experiment.py
Mô tả   : Script tự động hóa chạy 1 phiên thực nghiệm đầy đủ trên Linux Containernet
          tương đương mở 6 terminal thủ công:
            [T1] ml_engine/ai_inference_server.py
            [T2] ryu-manager --observe-links controller/controller.py ryu.app.ofctl_rest ryu.app.rest_topology
            [T3] controller/spine_leaf_topo.py + tự động pingall
            [T4] controller/management_plane.py
            [T5] controller/traffic_generator.py (mặc định: nền traffic_config.json; hoặc --scenario congestion_hotspot/congestion_peak)
            [T6] controller/microburst_generator.py (--mode random --duration 20m --mininterval 1ms --maxinterval 1s)
            [POST] controller/visualize_all_results.py (tự động vẽ toàn bộ biểu đồ & đóng gói CSV/JSON/logs sau khi mô phỏng kết thúc)

Chạy    : (Bên trong tmux trên Linux VM tại ~/dcn)
          sudo -E env "PATH=$PATH" python3 evaluate/run_experiment.py

Kiểm tra: python3 evaluate/run_experiment.py --dry-run
Mở rộng : --scenario congestion_hotspot | --scenario congestion_peak | --duration 10m | --seed 2026
          --online-finetune | --no-microburst | --ecmp-only | --out-dir ten_thu_muc | --skip-visualize
"""

import argparse
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
TOPO_CFG_PATH = os.path.join(REPO_ROOT, "controller", "topology_config.json")


def _resolve_ryu_bin(user_ryu_bin=None):
    """Tìm nhị phân ryu-manager kể cả khi chạy qua sudo."""
    if user_ryu_bin and os.path.isfile(user_ryu_bin):
        return user_ryu_bin
    found = shutil.which("ryu-manager")
    if found:
        return found
    sudo_user = os.environ.get("SUDO_USER", "ubuntu")
    for p in (
        f"/home/{sudo_user}/.local/bin/ryu-manager",
        "/usr/local/bin/ryu-manager",
        "/usr/bin/ryu-manager",
    ):
        if os.path.isfile(p):
            return p
    return "ryu-manager"


def _normalize_microburst_interval(val: str) -> str:
    """
    microburst_generator.py::parse_duration_arg chỉ hỗ trợ hậu tố h/m/s (không hỗ trợ 'ms',
    nếu truyền '1ms' sẽ lỗi float('1m')). Hàm này tự động quy đổi '1ms' -> '0.001s'.
    """
    if val is None:
        return None
    s = str(val).strip().lower()
    if s.endswith("ms"):
        ms_val = float(s[:-2])
        return f"{ms_val / 1000.0:g}s"
    return s


def _parse_duration_sec(val) -> float:
    """Quy đổi chuỗi thời lượng (vd: '20m', '330s', '1h') sang số giây để hiển thị đồng hồ."""
    if val is None:
        return 0.0
    s = str(val).strip().lower()
    try:
        if s.endswith("ms"):
            return float(s[:-2]) / 1000.0
        if s.endswith("h"):
            return float(s[:-1]) * 3600.0
        if s.endswith("m"):
            return float(s[:-1]) * 60.0
        if s.endswith("s"):
            return float(s[:-1])
        return float(s)
    except Exception:
        return 0.0


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{ss:02d}" if h > 0 else f"{m:02d}:{ss:02d}"


def _set_topo_flags(ai_enable: bool, proxy_enable: bool):
    with open(TOPO_CFG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.setdefault("ai_plane_bridge", {})["enable"] = bool(ai_enable)
    cfg.setdefault("nfv_proxy", {})["auto_start_daemon"] = bool(proxy_enable)
    with open(TOPO_CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _cleanup_results_staging(clean_all: bool = False):
    """
    Dọn sạch trước khi chạy thực nghiệm:
    - Mặc định (clean_all=False): CHỈ dọn tệp tạm/dở dang ở gốc results/ (*.csv, *.pt,
      run_manifest.json, nfv_proxy_stats.json, logs/, scratch_ckpts/) để tránh trộn dữ liệu
      rác vào phiên mới; TUYỆT ĐỐI KHÔNG xóa các thư mục kết quả khác trong results/.
    - Khi clean_all=True (--clean-all-results): Xóa toàn bộ nội dung trong results/.
    """
    if not os.path.isdir(RESULTS_DIR):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        return
    removed_files = 0
    removed_dirs = 0
    for entry in os.listdir(RESULTS_DIR):
        fp = os.path.join(RESULTS_DIR, entry)
        is_root_file = os.path.isfile(fp) and (
            entry.lower().endswith((".csv", ".pt"))
            or entry.lower() in ("run_manifest.json", "nfv_proxy_stats.json")
        )
        is_root_dir = os.path.isdir(fp) and not os.path.islink(fp) and (
            entry.lower() in ("logs", "scratch_ckpts") or entry.lower().endswith("_ckpts")
        )
        if (not clean_all) and (not is_root_file) and (not is_root_dir):
            continue
        try:
            if os.path.isdir(fp) and not os.path.islink(fp):
                shutil.rmtree(fp)
                removed_dirs += 1
            else:
                os.remove(fp)
                removed_files += 1
        except Exception as e:
            print(f"  [!] Không thể xóa {fp}: {e}", flush=True)
    if removed_files or removed_dirs:
        scope = "toàn bộ results/" if clean_all else "tệp tạm ở gốc results/ (giữ nguyên các thư mục kết quả khác)"
        print(
            f"  [*] Đã dọn {scope}: xóa {removed_files} tệp, {removed_dirs} thư mục.",
            flush=True,
        )


def _cleanup_containernet():
    """Dọn sạch OVS, Mininet và Docker containers mn.* trước khi dựng topo."""
    print("  [*] Dọn sạch OVS / Containernet / Docker mn.* ...", flush=True)
    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        "docker rm -f $(docker ps -a -q --filter 'name=mn.') 2>/dev/null || true",
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(2.0)


def _stop_proc(proc, name: str, timeout: float = 8.0):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=timeout)
        return
    except Exception:
        pass
    try:
        proc.terminate()
        proc.wait(timeout=4.0)
        return
    except Exception:
        pass
    try:
        proc.kill()
        proc.wait(timeout=2.0)
    except Exception:
        pass
    print(f"  [!] Đã buộc dừng {name}", flush=True)


def _fix_ownership(path: str):
    uid_s = os.environ.get("SUDO_UID")
    gid_s = os.environ.get("SUDO_GID")
    if not uid_s or not gid_s:
        return
    try:
        uid, gid = int(uid_s), int(gid_s)
        for root, dirs, files in os.walk(path):
            for target in [root] + [os.path.join(root, d) for d in dirs] + [os.path.join(root, f) for f in files]:
                try:
                    os.chown(target, uid, gid)
                except Exception:
                    pass
    except Exception:
        pass


def _tail_file(path: str, n: int = 12) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return "".join(f.readlines()[-n:])
    except Exception:
        return ""


def _build_commands(args, ryu_bin: str):
    """Dựng đầy đủ danh sách lệnh cho 6 terminal (dùng chung cho --dry-run và chạy thật)."""
    ai_cmd = None
    if not args.ecmp_only:
        ai_cmd = [
            sys.executable,
            os.path.join(REPO_ROOT, "ml_engine", "ai_inference_server.py"),
            "--bind", str(args.bind),
            "--graph-sub", str(args.graph_sub),
            "--online-batch-size", str(args.online_batch_size),
            "--online-min-delay-ms", str(args.online_min_delay_ms),
            "--save-progress-every", str(args.save_progress_every),
        ]
        if args.routing_model:
            ai_cmd.extend(["--routing-model", os.path.abspath(args.routing_model)])
        if args.online_finetune:
            ai_cmd.append("--online-finetune")
        if args.online_from_scratch:
            ai_cmd.append("--online-from-scratch")
        if args.save_progress_dir:
            ai_cmd.extend(["--save-progress-dir", args.save_progress_dir])

    ctrl_script = (
        os.path.join(REPO_ROOT, "controller", "controller_ecmp_baseline.py")
        if args.ecmp_only
        else os.path.join(REPO_ROOT, "controller", "controller.py")
    )
    ryu_cmd = [
        ryu_bin,
        "--observe-links",
        ctrl_script,
        "ryu.app.ofctl_rest",
        "ryu.app.rest_topology",
        "--ofp-tcp-listen-port", "6653",
    ]

    topo_cmd = [sys.executable, "-u", os.path.join(REPO_ROOT, "controller", "spine_leaf_topo.py")]
    mgmt_cmd = [sys.executable, "-u", os.path.join(REPO_ROOT, "controller", "management_plane.py")]

    traf_cmd = [
        sys.executable,
        "-u",
        os.path.join(REPO_ROOT, "controller", "traffic_generator.py"),
        "--duration", str(args.duration),
    ]
    if args.scenario and str(args.scenario).strip().lower() != "none":
        traf_cmd.extend(["--scenario", str(args.scenario)])
    if args.seed is not None:
        traf_cmd.extend(["--seed", str(args.seed)])

    mb_cmd = None
    if not args.no_microburst:
        mb_dur = str(args.mb_duration or args.duration)
        mb_min = _normalize_microburst_interval(args.mb_mininterval)
        mb_max = _normalize_microburst_interval(args.mb_maxinterval)
        mb_cmd = [
            sys.executable,
            "-u",
            os.path.join(REPO_ROOT, "controller", "microburst_generator.py"),
            "--mode", str(args.mb_mode),
            "--duration", mb_dur,
            "--mininterval", mb_min,
            "--maxinterval", mb_max,
        ]
        if args.mb_mode == "incast" and args.mb_target:
            mb_cmd.extend(["--target", str(args.mb_target)])
        eff_mb_seed = args.mb_seed if args.mb_seed is not None else args.seed
        if eff_mb_seed is not None:
            mb_cmd.extend(["--seed", str(eff_mb_seed)])

    viz_cmd = None
    if not args.skip_visualize:
        viz_cmd = [
            sys.executable,
            "-u",
            os.path.join(REPO_ROOT, "controller", "visualize_all_results.py"),
        ]
        if args.out_dir:
            viz_cmd.extend(["--output-dir", os.path.join(RESULTS_DIR, args.out_dir)])

    return ai_cmd, ryu_cmd, topo_cmd, mgmt_cmd, traf_cmd, mb_cmd, viz_cmd


def run_experiment(args):
    ryu_bin = _resolve_ryu_bin(args.ryu_bin)
    ai_cmd, ryu_cmd, topo_cmd, mgmt_cmd, traf_cmd, mb_cmd, viz_cmd = _build_commands(args, ryu_bin)

    out_dir = os.path.join(RESULTS_DIR, args.out_dir) if args.out_dir else RESULTS_DIR
    log_dir = os.path.join(out_dir, "logs")

    print("=" * 84)
    print("  CHƯƠNG TRÌNH TỰ ĐỘNG CHẠY THỰC NGHIỆM SDN-DCN (6 TERMINALS + AUTO VISUALIZE)")
    print("=" * 84)
    print(f"  Repo Root  : {REPO_ROOT}")
    print(
        f"  Output Dir : {out_dir}"
        + (
            " (tự động đóng gói vào results/<YYYY-MM-DD_HH-MM>/ sau visualize)"
            if (not args.out_dir and not args.skip_visualize)
            else (" (mặc định: giữ CSV/JSON ở gốc results/)" if not args.out_dir else "")
        )
    )
    print(f"  Logs Dir   : {log_dir}")
    cleanup_desc = (
        "Xóa toàn bộ results/ (--clean-all-results)"
        if args.clean_all_results
        else (
            f"Chỉ xóa thư mục trùng tên '{args.out_dir}' (nếu có) + tệp tạm gốc results/ (giữ nguyên các thư mục khác)"
            if args.out_dir
            else "Giữ nguyên các thư mục cũ trong results/ (chỉ dọn tệp tạm gốc; tự sinh thư mục mới YYYY-MM-DD_HH-MM)"
        )
    )
    print(f"  Dọn results: {cleanup_desc}")
    print(f"  Chế độ AI  : {'Pure ECMP (--ecmp-only)' if args.ecmp_only else ('Online Fine-Tuning' if args.online_finetune or args.online_from_scratch else 'Frozen Inference (mặc định best_gat_ppo_policy.pt)')}")
    print(f"  Visualize  : {'TẮT (--skip-visualize)' if args.skip_visualize else 'CÓ — Tự động chạy controller/visualize_all_results.py sau mô phỏng'}")
    print("-" * 84)
    if ai_cmd:
        print(f"  [T1] {' '.join(ai_cmd)}")
    else:
        print("  [T1] (Bỏ qua AI Server — Pure ECMP)")
    print(f"  [T2] {' '.join(ryu_cmd)}")
    print(f"  [T3] {' '.join(topo_cmd)}  (+ tự động pingall)")
    print(f"  [T4] {' '.join(mgmt_cmd)}")
    print(f"  [T5] {' '.join(traf_cmd)}")
    if mb_cmd:
        print(f"  [T6] {' '.join(mb_cmd)}")
    else:
        print("  [T6] (Tắt Microburst)")
    if viz_cmd:
        print(f"  [VIZ] {' '.join(viz_cmd)}")
    else:
        print("  [VIZ] (Bỏ qua visualize — --skip-visualize)")
    print("=" * 84)

    if args.routing_model and not os.path.isfile(args.routing_model):
        print(f"\n[FAIL] Không tìm thấy file model: {args.routing_model}")
        sys.exit(1)

    if args.dry_run:
        print("\n[DRY-RUN] Kiểm tra lệnh & tham số hoàn tất (không thực thi thật).")
        return

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        print("\n[FAIL] Cần chạy bằng quyền root (sudo -E env \"PATH=$PATH\" python3 evaluate/run_experiment.py)")
        sys.exit(1)

    _cleanup_results_staging(clean_all=bool(args.clean_all_results))
    if args.out_dir and os.path.exists(out_dir) and os.path.abspath(out_dir) != os.path.abspath(RESULTS_DIR):
        if os.path.isdir(out_dir) and not os.path.islink(out_dir):
            shutil.rmtree(out_dir)
        else:
            os.remove(out_dir)
        print(f"  [*] Đã xóa thư mục trùng tên cũ: {out_dir}", flush=True)
    os.makedirs(log_dir, exist_ok=True)
    _cleanup_containernet()
    _set_topo_flags(ai_enable=not args.ecmp_only, proxy_enable=not args.ecmp_only)

    ai_proc = None
    ryu_proc = None
    topo_proc = None
    mgmt_proc = None
    mb_proc = None
    traf_proc = None
    log_files = []

    t_all0 = time.time()
    try:
        # 1. Terminal 1: AI Inference Server
        if ai_cmd:
            f_ai = open(os.path.join(log_dir, "t1_ai_server.log"), "w", encoding="utf-8")
            log_files.append(f_ai)
            ai_proc = subprocess.Popen(ai_cmd, cwd=REPO_ROOT, stdout=f_ai, stderr=subprocess.STDOUT)
            print("  [T1] Đã khởi chạy AI Inference Server (đợi 4s nạp mô hình)...", flush=True)
            time.sleep(4.0)
            if ai_proc.poll() is not None:
                raise RuntimeError("AI Inference Server thoát sớm!\n" + _tail_file(os.path.join(log_dir, "t1_ai_server.log")))

        # 2. Terminal 2: Ryu SDN Controller
        f_ryu = open(os.path.join(log_dir, "t2_ryu.log"), "w", encoding="utf-8")
        log_files.append(f_ryu)
        ryu_proc = subprocess.Popen(ryu_cmd, cwd=REPO_ROOT, stdout=f_ryu, stderr=subprocess.STDOUT)
        print("  [T2] Đã khởi chạy Ryu SDN Controller (đợi 3s mở cổng :6653)...", flush=True)
        time.sleep(3.0)
        if ryu_proc.poll() is not None:
            raise RuntimeError("Ryu Controller thoát sớm!\n" + _tail_file(os.path.join(log_dir, "t2_ryu.log")))

        # 3. Terminal 3: Containernet Topology + tự động pingall
        topo_log_path = os.path.join(log_dir, "t3_topo.log")
        f_topo = open(topo_log_path, "w", encoding="utf-8")
        log_files.append(f_topo)
        cli_ready_evt = threading.Event()
        ping_done_evt = threading.Event()
        ping_state = {"result_line": "", "dropped_pct": 100.0}

        topo_proc = subprocess.Popen(
            topo_cmd,
            cwd=REPO_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def _topo_reader():
            assert topo_proc.stdout is not None
            for line in topo_proc.stdout:
                f_topo.write(line)
                f_topo.flush()
                if "Starting CLI" in line or "sẵn sàng!" in line:
                    cli_ready_evt.set()
                if "*** Results:" in line and "dropped" in line:
                    ping_state["result_line"] = line.strip()
                    try:
                        pct_str = line.split("*** Results:")[1].split("%")[0].strip()
                        ping_state["dropped_pct"] = float(pct_str)
                    except Exception:
                        pass
                    ping_done_evt.set()

        reader_th = threading.Thread(target=_topo_reader, daemon=True)
        reader_th.start()

        print("  [T3] Đang dựng Topology Containernet (14 switches + 33 Docker hosts)...", flush=True)
        if not cli_ready_evt.wait(timeout=180.0):
            raise RuntimeError("Quá thời gian 180s dựng Topology!\n" + _tail_file(topo_log_path))
        time.sleep(5.0)

        for attempt in (1, 2):
            ping_done_evt.clear()
            print(f"  [T3] Gửi lệnh pingall (lần {attempt})...", flush=True)
            assert topo_proc.stdin is not None
            topo_proc.stdin.write("pingall\n")
            topo_proc.stdin.flush()
            if ping_done_evt.wait(timeout=120.0):
                print(f"  [T3] {ping_state['result_line']}", flush=True)
                if ping_state["dropped_pct"] <= 0.5:
                    break
            time.sleep(2.0)

        # 4. Terminal 4: Management Plane
        f_mgmt = open(os.path.join(log_dir, "t4_mgmt.log"), "w", encoding="utf-8")
        log_files.append(f_mgmt)
        mgmt_proc = subprocess.Popen(mgmt_cmd, cwd=REPO_ROOT, stdout=f_mgmt, stderr=subprocess.STDOUT)
        print("  [T4] Đã khởi chạy Management Plane (đợi 3s đồng bộ đồ thị 6D)...", flush=True)
        time.sleep(3.0)
        if mgmt_proc.poll() is not None:
            raise RuntimeError("Management Plane thoát sớm!\n" + _tail_file(os.path.join(log_dir, "t4_mgmt.log")))

        # 5 & 6. Chạy song song T5 (Traffic Generator) + T6 (Microburst Generator)
        t_gen0 = time.time()
        if mb_cmd:
            f_mb = open(os.path.join(log_dir, "t6_microburst.log"), "w", encoding="utf-8")
            log_files.append(f_mb)
            mb_proc = subprocess.Popen(mb_cmd, cwd=REPO_ROOT, stdout=f_mb, stderr=subprocess.STDOUT)
            print(
                f"  [T6] Đã bật Microburst Generator (--mode {args.mb_mode} --duration {args.mb_duration or args.duration} "
                f"--mininterval {args.mb_mininterval} --maxinterval {args.mb_maxinterval})",
                flush=True,
            )

        f_traf = open(os.path.join(log_dir, "t5_traffic.log"), "w", encoding="utf-8")
        log_files.append(f_traf)
        scen_disp = args.scenario if (args.scenario and str(args.scenario).strip().lower() != "none") else "base (traffic_config.json)"
        print(
            f"  [T5] Bắt đầu Traffic Generator (scenario={scen_disp}, --duration {args.duration})...",
            flush=True,
        )
        traf_proc = subprocess.Popen(
            traf_cmd,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Đồng bộ đồng hồ đúng khoảnh khắc traffic_generator.py bắt đầu sinh tải (sau pha khởi tạo server Docker)
        traf_clock = {"start_ts": None}

        def _traf_reader():
            assert traf_proc.stdout is not None
            for line in traf_proc.stdout:
                f_traf.write(line)
                f_traf.flush()
                if traf_clock["start_ts"] is None and "BẮT ĐẦU SINH TẢI" in line:
                    traf_clock["start_ts"] = time.time()

        traf_reader_th = threading.Thread(target=_traf_reader, daemon=True)
        traf_reader_th.start()

        # Theo dõi song song với đồng hồ thời gian thực khớp đúng đồng hồ của traffic_generator.py
        target_sec = _parse_duration_sec(args.duration)
        is_tty = sys.stdout.isatty()
        last_log_tick = -30.0
        checked_mb_early = False

        while traf_proc.poll() is None:
            now_ts = time.time()
            if (not checked_mb_early) and (now_ts - t_gen0) >= 3.0:
                checked_mb_early = True
                if mb_proc is not None and mb_proc.poll() is not None and mb_proc.returncode != 0:
                    if is_tty:
                        print("", flush=True)
                    raise RuntimeError(
                        f"microburst_generator.py lỗi sớm (exit={mb_proc.returncode})!\n"
                        + _tail_file(os.path.join(log_dir, "t6_microburst.log"))
                    )

            mb_state = "OFF" if mb_proc is None else ("RUN" if mb_proc.poll() is None else f"EXIT({mb_proc.returncode})")
            if traf_clock["start_ts"] is None:
                init_s = now_ts - t_gen0
                status = f"  [TIME] Đang khởi tạo server Traffic Generator ({_fmt_mmss(init_s)}) | T5:INIT T6:{mb_state}"
                tick_ref = init_s
            else:
                elapsed_s = now_ts - traf_clock["start_ts"]
                tick_ref = elapsed_s
                if target_sec > 0:
                    pct = min(100.0, (elapsed_s / target_sec) * 100.0)
                    rem_s = max(0.0, target_sec - elapsed_s)
                    bar_len = 24
                    filled = int(round(bar_len * pct / 100.0))
                    bar = "#" * filled + "-" * (bar_len - filled)
                    status = (
                        f"  [TIME] [{bar}] {pct:5.1f}% | Đã chạy: {_fmt_mmss(elapsed_s)} / {_fmt_mmss(target_sec)} "
                        f"| Còn lại: ~{_fmt_mmss(rem_s)} | T5:RUN T6:{mb_state}"
                    )
                else:
                    status = f"  [TIME] Đã chạy: {_fmt_mmss(elapsed_s)} | T5:RUN T6:{mb_state}"

            if is_tty:
                print(f"\r{status}   ", end="", flush=True)
            elif tick_ref - last_log_tick >= 30.0:
                last_log_tick = tick_ref
                print(status, flush=True)

            time.sleep(1.0)

        traf_reader_th.join(timeout=2.0)
        if is_tty:
            print("", flush=True)
        traf_rc = traf_proc.returncode
        elapsed_m = (time.time() - (traf_clock["start_ts"] or t_gen0)) / 60.0
        print(
            f"  [T5] Hoàn tất Traffic Generator sau {elapsed_m:.2f} phút (exit={traf_rc}).",
            flush=True,
        )

        if mb_proc is not None and mb_proc.poll() is None:
            print("  [T6] Đợi Microburst Generator kết thúc gọn (tối đa 10s)...", flush=True)
            try:
                mb_proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                _stop_proc(mb_proc, "microburst_generator", timeout=5.0)
        if mb_proc is not None:
            print(f"  [T6] Microburst Generator đã dừng (exit={mb_proc.returncode}).", flush=True)

        if traf_rc != 0:
            raise RuntimeError(
                f"traffic_generator.py lỗi (exit={traf_rc})!\n"
                + _tail_file(os.path.join(log_dir, "t5_traffic.log"))
            )

        print("  [*] Đợi 4s xả các sự kiện OFPFlowRemoved cuối cùng...", flush=True)
        time.sleep(4.0)

    finally:
        # Dừng đúng trình tự an toàn: T6 -> T5 -> T4 (đóng CSV sạch khi OVS còn sống) -> T3 (exit flush nfv_proxy_stats.json) -> T2 -> T1
        print("  [*] Đang dừng tuần tự T6 -> T5 -> T4 -> T3 -> T2 -> T1...", flush=True)
        _stop_proc(mb_proc, "microburst_generator", timeout=5.0)
        _stop_proc(traf_proc, "traffic_generator", timeout=8.0)
        _stop_proc(mgmt_proc, "management_plane", timeout=10.0)
        if topo_proc is not None and topo_proc.poll() is None:
            try:
                assert topo_proc.stdin is not None
                topo_proc.stdin.write("exit\n")
                topo_proc.stdin.flush()
                topo_proc.wait(timeout=30.0)
            except Exception:
                _stop_proc(topo_proc, "spine_leaf_topo")
        _stop_proc(ryu_proc, "ryu-manager", timeout=8.0)
        _stop_proc(ai_proc, "ai_inference_server", timeout=10.0)
        for lf in log_files:
            try:
                lf.close()
            except Exception:
                pass

    # Bước hậu xử lý: Tự động chạy visualize_all_results.py (đọc CSV/JSON tại gốc results/, vẽ biểu đồ và đóng gói toàn bộ CSV/JSON/logs vào thư mục đích)
    viz_ok = False
    if viz_cmd is not None:
        print("\n  [VIZ] Đang tự động trực quan hóa dữ liệu (controller/visualize_all_results.py)...", flush=True)
        viz_env = os.environ.copy()
        viz_env["MPLBACKEND"] = "Agg"
        try:
            viz_res = subprocess.run(viz_cmd, cwd=REPO_ROOT, env=viz_env)
            if viz_res.returncode == 0:
                viz_ok = True
                print("  [VIZ] Hoàn tất vẽ toàn bộ biểu đồ & đóng gói dữ liệu!", flush=True)
            else:
                print(
                    f"  [!] CẢNH BÁO: visualize_all_results.py trả về mã lỗi exit={viz_res.returncode}. "
                    "Dữ liệu thô CSV/JSON vẫn được bảo toàn.",
                    flush=True,
                )
        except Exception as e:
            print(f"  [!] CẢNH BÁO: Lỗi khi chạy visualize_all_results.py: {e}", flush=True)

    # Nếu tắt visualize (hoặc visualize lỗi) và có --out-dir: gom thủ công CSV/JSON vào out_dir
    if (not viz_ok) and args.out_dir and os.path.isdir(RESULTS_DIR):
        moved = []
        for fname in os.listdir(RESULTS_DIR):
            src = os.path.join(RESULTS_DIR, fname)
            if os.path.isfile(src) and (
                fname.lower().endswith(".csv")
                or fname.lower() in ("run_manifest.json", "nfv_proxy_stats.json")
            ):
                dst = os.path.join(out_dir, fname)
                if os.path.exists(dst):
                    os.remove(dst)
                shutil.move(src, dst)
                moved.append(fname)
        print(f"  [+] Đã gom {len(moved)} tệp CSV/JSON vào: {out_dir}", flush=True)

    _fix_ownership(RESULTS_DIR)
    if args.out_dir and os.path.isdir(out_dir):
        _fix_ownership(out_dir)

    if not viz_ok and not args.out_dir:
        print(f"  [+] Đã lưu toàn bộ tệp CSV/JSON trực tiếp tại: {RESULTS_DIR}", flush=True)

    total_m = (time.time() - t_all0) / 60.0
    print("\n" + "=" * 84)
    print(f"  HOÀN TẤT THỰC NGHIỆM TRONG {total_m:.2f} PHÚT!")
    print(f"  Thư mục kết quả: {out_dir}" + (" (xem thư mục con YYYY-MM-DD_HH-MM mới nhất)" if (viz_ok and not args.out_dir) else ""))
    print("=" * 84)


def main():
    parser = argparse.ArgumentParser(
        description="Automated 6-Terminal SDN-DCN Experiment Runner (Containernet)"
    )
    # T1: AI Inference Server
    parser.add_argument("--bind", default="tcp://0.0.0.0:5555", help="ZMQ REQ/REP bind của AI Server")
    parser.add_argument("--graph-sub", default="tcp://127.0.0.1:5556", help="ZMQ PUB/SUB đồ thị 6D")
    parser.add_argument("--routing-model", default=None, help="Đường dẫn file .pt GAT+PPO (bỏ trống = dùng mặc định best_gat_ppo_policy.pt)")
    parser.add_argument("--online-finetune", action="store_true", help="Bật học Online Fine-Tuning (nếu không bật sẽ chạy Frozen Inference)")
    parser.add_argument("--online-from-scratch", action="store_true", help="Khởi tạo GAT+PPO trắng và học Online từ đầu")
    parser.add_argument("--online-batch-size", type=int, default=16, help="Mini-batch size cho Online PPO (mặc định: 16)")
    parser.add_argument("--online-min-delay-ms", type=float, default=150.0, help="Độ trễ tối thiểu trước khi chấm Reward (mặc định: 150ms)")
    parser.add_argument("--save-progress-every", type=int, default=15, help="Chu kỳ update lưu checkpoint tiến hóa (mặc định: 15)")
    parser.add_argument("--save-progress-dir", default=None, help="Thư mục lưu checkpoint tiến hóa khi bật --online-finetune / --online-from-scratch")
    parser.add_argument("--ecmp-only", action="store_true", help="Chạy Pure ECMP baseline (tắt AI Server & NFV Proxy)")

    # T2: Ryu
    parser.add_argument("--ryu-bin", default=None, help="Đường dẫn ryu-manager (tự dò nếu bỏ trống)")

    # T5: Traffic Generator
    parser.add_argument("--scenario", default=None, help="Kịch bản overlay trong controller/scenarios/ (vd: congestion_hotspot, congestion_peak). Mặc định: None (chạy nền thuần traffic_config.json)")
    parser.add_argument("--duration", default="20m", help="Thời lượng chạy thực nghiệm (mặc định: 20m)")
    parser.add_argument("--seed", type=int, default=None, help="Seed cố định cho traffic_generator (bỏ trống = mặc định)")

    # T6: Microburst Generator
    parser.add_argument("--no-microburst", action="store_true", help="Tắt microburst_generator.py")
    parser.add_argument("--mb-mode", choices=["random", "incast", "dry-run"], default="random", help="Chế độ microburst (mặc định: random)")
    parser.add_argument("--mb-target", default="h1_1", help="Host đích khi --mb-mode incast")
    parser.add_argument("--mb-duration", default=None, help="Thời lượng microburst (mặc định: khớp --duration)")
    parser.add_argument("--mb-mininterval", default="1ms", help="Khoảng nghỉ tối thiểu giữa các burst (mặc định: 1ms)")
    parser.add_argument("--mb-maxinterval", default="1s", help="Khoảng nghỉ tối đa giữa các burst (mặc định: 1s)")
    parser.add_argument("--mb-seed", type=int, default=None, help="Seed cố định cho microburst_generator (bỏ trống = tự dùng chung --seed nếu có)")

    # Output, Visualize & Dry-run
    parser.add_argument("--out-dir", default=None, help="Tên thư mục con trong results/ để xuất biểu đồ & dữ liệu (nếu trùng tên cũ sẽ chỉ xóa riêng thư mục đó; bỏ trống = tự sinh thư mục mới YYYY-MM-DD_HH-MM)")
    parser.add_argument("--skip-visualize", action="store_true", help="Bỏ qua bước tự động chạy controller/visualize_all_results.py sau khi kết thúc mô phỏng")
    parser.add_argument("--clean-all-results", action="store_true", help="Xóa toàn bộ các thư mục cũ trong results/ trước khi chạy (mặc định KHÔNG đụng tới các thư mục khác)")
    parser.add_argument("--keep-old-results", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch lệnh và kiểm tra tham số, không chạy thật")

    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
