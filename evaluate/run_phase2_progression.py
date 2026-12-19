#!/usr/bin/env python3
"""
Tên file: run_phase2_progression.py
Mô tả   : Script tự động hóa chạy trọn bộ 6 mốc Pha 2 (Unseen Seed 2026, 5m30s/mốc)
          chỉ trong 1 lần chạy duy nhất trên máy ảo Linux Containernet (không cần thao tác tay):
            Mốc 1: Pure ECMP                 -> results/p2_01_ecmp
            Mốc 2: Scratch Init (Upd 0)      -> results/p2_02_init
            Mốc 3: Scratch Early (Upd 30)    -> results/p2_03_upd0030
            Mốc 4: Scratch Mid (Upd 150)     -> results/p2_04_upd0150
            Mốc 5: Scratch Best (Upd 702)    -> results/p2_05_best
            Mốc 6: Offline BC+PPO R5 v2      -> results/p2_06_bcppo_r5v2
          Sau khi hoàn tất cả 6 mốc, tự động chạy visualize_all_results.py --progression
          để xuất chart_15_unseen_6stage_health_progression.png & LEARNING_HEALTH_SUMMARY.md.

Chạy    : (Bên trong tmux trên Linux VM tại ~/dcn)
          sudo -E env "PATH=$PATH" python3 evaluate/run_phase2_progression.py

Kiểm tra: python3 evaluate/run_phase2_progression.py --dry-run
Chạy lẻ : sudo -E env "PATH=$PATH" python3 evaluate/run_phase2_progression.py --stages 3 4 5 6
"""

import argparse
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


def _resolve_ckpt_dir(user_ckpt_dir=None):
    """Tự động tìm thư mục chứa ckpt_00_init.pt trên VM hoặc Windows."""
    candidates = []
    if user_ckpt_dir:
        candidates.append(os.path.abspath(user_ckpt_dir))
    candidates.extend([
        os.path.join(REPO_ROOT, "saved_scratch_ckpts", "p2_eval"),
        os.path.join(REPO_ROOT, "saved_scratch_ckpts", "run_clean"),
        os.path.join(REPO_ROOT, "results", "scratch_ckpts"),
        os.path.join(REPO_ROOT, "results", "2026-12-15_21-48", "scratch_ckpts"),
    ])
    for c in candidates:
        if os.path.isfile(os.path.join(c, "ckpt_00_init.pt")):
            return c
    return candidates[0]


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


def _build_stage_defs(ckpt_dir):
    bcppo_pt = os.path.join(REPO_ROOT, "ml_engine", "routing", "saved_checkpoints", "best_gat_ppo_policy.pt")
    return [
        {
            "id": 1,
            "label": "Pure ECMP",
            "out_dir": "p2_01_ecmp",
            "ecmp_only": True,
            "model_path": None,
        },
        {
            "id": 2,
            "label": "Init (0)",
            "out_dir": "p2_02_init",
            "ecmp_only": False,
            "model_path": os.path.join(ckpt_dir, "ckpt_00_init.pt"),
        },
        {
            "id": 3,
            "label": "Early (30)",
            "out_dir": "p2_03_upd0030",
            "ecmp_only": False,
            "model_path": os.path.join(ckpt_dir, "ckpt_upd_0030.pt"),
        },
        {
            "id": 4,
            "label": "Mid (150)",
            "out_dir": "p2_04_upd0150",
            "ecmp_only": False,
            "model_path": os.path.join(ckpt_dir, "ckpt_upd_0150.pt"),
        },
        {
            "id": 5,
            "label": "Best (702)",
            "out_dir": "p2_05_best",
            "ecmp_only": False,
            "model_path": os.path.join(ckpt_dir, "ckpt_best.pt"),
        },
        {
            "id": 6,
            "label": "BC+PPO R5v2",
            "out_dir": "p2_06_bcppo_r5v2",
            "ecmp_only": False,
            "model_path": bcppo_pt,
        },
    ]


def _set_topo_flags(ai_enable: bool, proxy_enable: bool):
    with open(TOPO_CFG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.setdefault("ai_plane_bridge", {})["enable"] = bool(ai_enable)
    cfg.setdefault("nfv_proxy", {})["auto_start_daemon"] = bool(proxy_enable)
    with open(TOPO_CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _cleanup_containernet():
    """Dọn sạch hoàn toàn OVS, Mininet và Docker containers mn.* giữa 2 mốc."""
    print("  [*] Dọn sạch OVS / Containernet / Docker mn.* ...", flush=True)
    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        "docker rm -f $(docker ps -a -q --filter 'name=mn.') 2>/dev/null || true",
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Xóa các tệp CSV/JSON rời ở gốc results/ (KHÔNG xóa thư mục con như scratch_ckpts hay p2_*)
    if os.path.isdir(RESULTS_DIR):
        for fname in os.listdir(RESULTS_DIR):
            fp = os.path.join(RESULTS_DIR, fname)
            if os.path.isfile(fp) and (
                fname.lower().endswith(".csv")
                or fname.lower() in ("run_manifest.json", "nfv_proxy_stats.json")
            ):
                try:
                    os.remove(fp)
                except Exception:
                    pass
    time.sleep(2.0)


def _stop_proc(proc, name: str, timeout: float = 8.0):
    if proc is None:
        return
    if proc.poll() is not None:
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
            try:
                os.chown(root, uid, gid)
            except Exception:
                pass
            for d in dirs:
                try:
                    os.chown(os.path.join(root, d), uid, gid)
                except Exception:
                    pass
            for f in files:
                try:
                    os.chown(os.path.join(root, f), uid, gid)
                except Exception:
                    pass
    except Exception:
        pass


def _run_single_stage(stage: dict, args, ryu_bin: str):
    out_dir = os.path.join(RESULTS_DIR, stage["out_dir"])
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    print("\n" + "=" * 82, flush=True)
    print(
        f"  BẮT ĐẦU MỐC {stage['id']}/6: {stage['label']}  ->  results/{stage['out_dir']}",
        flush=True,
    )
    if stage["ecmp_only"]:
        print("  Chế độ: Pure ECMP Baseline (không AI, không NFV Proxy)", flush=True)
    else:
        print(f"  Model : {stage['model_path']} (ĐÓNG BĂNG, không học online)", flush=True)
    print("=" * 82, flush=True)

    _cleanup_containernet()
    _set_topo_flags(ai_enable=not stage["ecmp_only"], proxy_enable=not stage["ecmp_only"])

    ai_proc = None
    ryu_proc = None
    topo_proc = None
    mgmt_proc = None
    log_files = []

    try:
        # 1. Terminal 1: AI Inference Server (chỉ bật cho Mốc 2..6)
        if not stage["ecmp_only"]:
            f_ai = open(os.path.join(log_dir, "t1_ai_server.log"), "w", encoding="utf-8")
            log_files.append(f_ai)
            ai_cmd = [
                sys.executable,
                os.path.join(REPO_ROOT, "ml_engine", "ai_inference_server.py"),
                "--bind", "tcp://0.0.0.0:5555",
                "--graph-sub", "tcp://127.0.0.1:5556",
                "--routing-model", stage["model_path"],
            ]
            ai_proc = subprocess.Popen(ai_cmd, cwd=REPO_ROOT, stdout=f_ai, stderr=subprocess.STDOUT)
            print("  [T1] Đã khởi chạy AI Inference Server (đợi 4s nạp mô hình)...", flush=True)
            time.sleep(4.0)
            if ai_proc.poll() is not None:
                raise RuntimeError("AI Inference Server thoát sớm! Xem t1_ai_server.log")

        # 2. Terminal 2: Ryu SDN Controller
        f_ryu = open(os.path.join(log_dir, "t2_ryu.log"), "w", encoding="utf-8")
        log_files.append(f_ryu)
        ctrl_script = (
            os.path.join(REPO_ROOT, "controller", "controller_ecmp_baseline.py")
            if stage["ecmp_only"]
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
        ryu_proc = subprocess.Popen(ryu_cmd, cwd=REPO_ROOT, stdout=f_ryu, stderr=subprocess.STDOUT)
        print(f"  [T2] Đã khởi chạy Ryu ({os.path.basename(ctrl_script)}), đợi 3s mở cổng :6653...", flush=True)
        time.sleep(3.0)
        if ryu_proc.poll() is not None:
            raise RuntimeError("Ryu Controller thoát sớm! Xem t2_ryu.log")

        # 3. Terminal 3: Containernet Topology (giao tiếp tự động qua stdin/stdout PIPE)
        topo_log_path = os.path.join(log_dir, "t3_topo.log")
        f_topo = open(topo_log_path, "w", encoding="utf-8")
        log_files.append(f_topo)
        cli_ready_evt = threading.Event()
        ping_done_evt = threading.Event()
        ping_state = {"result_line": "", "dropped_pct": 100.0}

        topo_proc = subprocess.Popen(
            [sys.executable, "-u", os.path.join(REPO_ROOT, "controller", "spine_leaf_topo.py")],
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
            raise RuntimeError("Quá thời gian 180s dựng Topology! Xem t3_topo.log")
        # Chờ thêm 5s cho Ryu nhận đủ LLDP & lập trình xong Group Table ECMP
        time.sleep(5.0)

        # Chạy pingall tự động (tối đa 2 lần nếu lần 1 còn ARP miss nhẹ)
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

        # 4. Terminal 4: Management Plane (AF_NETLINK 50ms + /proc/net/dev)
        f_mgmt = open(os.path.join(log_dir, "t4_mgmt.log"), "w", encoding="utf-8")
        log_files.append(f_mgmt)
        mgmt_proc = subprocess.Popen(
            [sys.executable, "-u", os.path.join(REPO_ROOT, "controller", "management_plane.py")],
            cwd=REPO_ROOT,
            stdout=f_mgmt,
            stderr=subprocess.STDOUT,
        )
        print("  [T4] Đã khởi chạy Management Plane (đợi 3s đồng bộ đồ thị 6D)...", flush=True)
        time.sleep(3.0)
        if mgmt_proc.poll() is not None:
            raise RuntimeError("Management Plane thoát sớm! Xem t4_mgmt.log")

        # 5. Terminal 5: Traffic Generator (Chạy đồng bộ tới khi hết --duration)
        f_traf = open(os.path.join(log_dir, "t5_traffic.log"), "w", encoding="utf-8")
        log_files.append(f_traf)
        traf_cmd = [
            sys.executable,
            "-u",
            os.path.join(REPO_ROOT, "controller", "traffic_generator.py"),
            "--scenario", str(args.scenario),
            "--seed", str(args.seed),
            "--duration", str(args.duration),
        ]
        print(
            f"  [T5] Bắt đầu sinh tải: --scenario {args.scenario} --seed {args.seed} --duration {args.duration} ...",
            flush=True,
        )
        t_run0 = time.time()
        traf_res = subprocess.run(traf_cmd, cwd=REPO_ROOT, stdout=f_traf, stderr=subprocess.STDOUT)
        elapsed_m = (time.time() - t_run0) / 60.0
        print(
            f"  [T5] Hoàn tất sinh tải sau {elapsed_m:.2f} phút (exit={traf_res.returncode}). Đợi 4s xả FLOW_REMOVED...",
            flush=True,
        )
        if traf_res.returncode != 0:
            try:
                f_traf.flush()
                with open(os.path.join(log_dir, "t5_traffic.log"), "r", encoding="utf-8", errors="ignore") as rf:
                    tail = "".join(rf.readlines()[-12:])
            except Exception:
                tail = ""
            raise RuntimeError(f"traffic_generator.py lỗi (exit={traf_res.returncode})!\n{tail}")
        time.sleep(4.0)

    finally:
        # Dừng đúng trình tự an toàn: T3 (exit -> flush nfv_proxy_stats.json) -> T4 -> T2 -> T1
        print("  [*] Đang dừng tuần tự T3 -> T4 -> T2 -> T1...", flush=True)
        if topo_proc is not None and topo_proc.poll() is None:
            try:
                assert topo_proc.stdin is not None
                topo_proc.stdin.write("exit\n")
                topo_proc.stdin.flush()
                topo_proc.wait(timeout=30.0)
            except Exception:
                _stop_proc(topo_proc, "spine_leaf_topo")
        _stop_proc(mgmt_proc, "management_plane", timeout=10.0)
        _stop_proc(ryu_proc, "ryu-manager", timeout=8.0)
        _stop_proc(ai_proc, "ai_inference_server", timeout=10.0)
        for lf in log_files:
            try:
                lf.close()
            except Exception:
                pass

    # Di chuyển toàn bộ CSV/JSON của mốc vào results/p2_0X_.../
    moved = []
    if os.path.isdir(RESULTS_DIR):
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
    print(f"  [+] Đã lưu {len(moved)} tệp CSV/JSON vào {out_dir}", flush=True)
    _fix_ownership(out_dir)


def main():
    parser = argparse.ArgumentParser(description="Automated 6-Stage Phase 2 Progression Runner (Containernet)")
    parser.add_argument("--ckpt-dir", default=None, help="Thư mục chứa ckpt_00_init.pt, ckpt_upd_0030.pt, ckpt_upd_0150.pt, ckpt_best.pt")
    parser.add_argument("--scenario", default="congestion_hotspot", help="Tên kịch bản overlay (mặc định: congestion_hotspot)")
    parser.add_argument("--seed", type=int, default=2026, help="Unseen seed dùng chung cho cả 6 mốc (mặc định: 2026)")
    parser.add_argument("--duration", default="330s", help="Thời lượng mỗi mốc (mặc định: 330s = 30s warmup + 5m đo; hỗ trợ 330s, 5.5m, 10m)")
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], help="Chọn các mốc cần chạy (1..6)")
    parser.add_argument("--ryu-bin", default=None, help="Đường dẫn ryu-manager (tự dò nếu bỏ trống)")
    parser.add_argument("--skip-plot", action="store_true", help="Không tự vẽ chart_15 sau khi xong 6 mốc")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra đường dẫn model & in kế hoạch, không chạy thật")
    args = parser.parse_args()

    ckpt_dir = _resolve_ckpt_dir(args.ckpt_dir)
    ryu_bin = _resolve_ryu_bin(args.ryu_bin)
    all_stages = _build_stage_defs(ckpt_dir)
    selected = [s for s in all_stages if s["id"] in set(args.stages)]

    print("=" * 82)
    print("  CHƯƠNG TRÌNH TỰ ĐỘNG CHẠY PHA 2 — ĐÁNH GIÁ TIẾN HÓA 6 MỐC (UNSEEN SEED)")
    print("=" * 82)
    print(f"  Repo Root : {REPO_ROOT}")
    print(f"  Ckpt Dir  : {ckpt_dir}")
    print(f"  Ryu Bin   : {ryu_bin}")
    print(f"  Kịch bản  : --scenario {args.scenario} --seed {args.seed} --duration {args.duration}")
    print("-" * 82)

    missing = []
    for s in selected:
        mp = s["model_path"]
        ok = True if mp is None else os.path.isfile(mp)
        status = "OK" if ok else "MISSING!"
        if not ok:
            missing.append((s["id"], mp))
        print(f"  [{s['id']}] {s['label']:14s} -> results/{s['out_dir']:17s} | {mp or 'Pure ECMP':<55s} [{status}]")

    if missing:
        print("\n[FAIL] Thiếu file checkpoint sau:")
        for sid, mp in missing:
            print(f"  - Mốc {sid}: {mp}")
        sys.exit(1)

    if args.dry_run:
        print("\n[DRY-RUN PASS] Toàn bộ cấu hình & đường dẫn model đều sẵn sàng!")
        return

    if not sys.platform.startswith("linux") or os.geteuid() != 0:
        print("\n[!] Cần chạy script này bằng sudo trên máy ảo Linux Containernet:")
        print('    sudo -E env "PATH=$PATH" python3 evaluate/run_phase2_progression.py')
        sys.exit(1)

    # Backup trạng thái topology_config.json ban đầu để luôn khôi phục nguyên trạng trong finally
    with open(TOPO_CFG_PATH, "r", encoding="utf-8") as f:
        orig_topo_cfg_text = f.read()

    t_all0 = time.time()
    try:
        for stage in selected:
            _run_single_stage(stage, args, ryu_bin)
    finally:
        with open(TOPO_CFG_PATH, "w", encoding="utf-8") as f:
            f.write(orig_topo_cfg_text)
        _cleanup_containernet()
        _fix_ownership(RESULTS_DIR)
        print("\n[*] Đã khôi phục nguyên trạng controller/topology_config.json và dọn sạch Containernet.", flush=True)

    # Tự động vẽ chart_15 & LEARNING_HEALTH_SUMMARY.md nếu đã đủ >= 2 mốc
    if not args.skip_plot:
        prog_args = []
        for s in all_stages:
            p_dir = os.path.join(RESULTS_DIR, s["out_dir"])
            if os.path.isdir(p_dir) and any(f.endswith(".csv") for f in os.listdir(p_dir)):
                prog_args.append(f"{s['label']}={p_dir}")
        if len(prog_args) >= 2:
            out_prog = os.path.join(RESULTS_DIR, "p2_progression_report")
            print(f"\n[*] Tự động tổng hợp chart_15 cho {len(prog_args)} mốc tại {out_prog}...", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(REPO_ROOT, "controller", "visualize_all_results.py"),
                    "-o", out_prog,
                    "--warmup-sec", "30",
                    "--progression", *prog_args,
                ],
                cwd=REPO_ROOT,
            )
            _fix_ownership(out_prog)

    print("\n" + "=" * 82)
    print(f"  HOÀN TẤT TOÀN BỘ PHA 2 TRONG {(time.time() - t_all0) / 60.0:.1f} PHÚT!")
    print("=" * 82)


if __name__ == "__main__":
    main()
