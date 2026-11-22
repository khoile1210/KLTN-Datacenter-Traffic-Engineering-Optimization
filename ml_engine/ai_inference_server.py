#!/usr/bin/env python3
"""
Tên file: ai_inference_server.py
Mô tả   : Máy chủ Suy luận AI Phân tán (Distributed AI Inference Server - PLAN-WP11):
          - Lắng nghe gói tin EARLY_FLOW_INFER_REQ qua ZeroMQ (TCP:5555) từ management_plane.py
            (tự động fallback sang TCP Socket NDJSON trên cùng cổng 5555 nếu môi trường chưa cài pyzmq).
          - Bấm giờ độc lập bằng time.perf_counter() cho từng giai đoạn nội bộ trên Máy B:
            1. dt_cls     : Thời gian chạy bộ phân loại Luồng Voi (XGBoost / LightGBM).
            2. dt_gat_ppo : Thời gian chạy mô hình định tuyến đa đường (GAT + PPO Actor).
          - Đóng gói và trả về quyết định điều hướng STEER_DECISION_REP kèm (dt_cls, dt_gat_ppo)
            và nguyên vẹn bì thư timestamps_envelope của Máy A.
Chạy    : python ml_engine/ai_inference_server.py --bind tcp://0.0.0.0:5555
"""

import argparse
import copy
import csv
import json
import os
import pickle
import queue
import socket
import sys
import threading
import time

try:
    import zmq
except ImportError:
    zmq = None

# Đảm bảo hiển thị UTF-8 trên Windows / Linux console
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


class DistributedAiInferenceServer:
    """
    Máy chủ suy luận AI độc lập (chạy trên Máy B có GPU hoặc chạy Local trên Máy A).
    Nhận gói tin EARLY_FLOW_INFER_REQ qua ZeroMQ (TCP:5555), đo thời gian thực thi
    bằng time.perf_counter() cho từng bước (Classifier & GAT+PPO) và trả về STEER_DECISION_REP.
    """

    def __init__(
        self,
        bind_addr="tcp://0.0.0.0:5555",
        classifier_model_path=None,
        gat_ppo_model_path=None,
        use_gat_ppo=True,
        online_finetune=False,
        sbytes_threshold=8192,
        sload_threshold=1000000.0,
        decision_log_path=None,
        online_batch_size=16,
        online_min_delay_sec=0.15,
        online_max_delay_sec=5.0,
        online_history_path=None,
        online_checkpoint_path=None,
    ):
        self.bind_addr = bind_addr
        self.use_gat_ppo = bool(use_gat_ppo)
        self.online_finetune = bool(online_finetune)
        self.sbytes_threshold = int(sbytes_threshold)
        self.sload_threshold = float(sload_threshold)
        self.decision_log_path = decision_log_path
        self._decision_log_buf = []
        self._decision_log_header_written = False
        self._last_decision_flush_ts = time.time()

        # Tham số Pha 2a Online Fine-Tuning (Mini-batch bất đồng bộ + Actuation Delay Guard)
        self.online_batch_size = max(int(online_batch_size), 2)
        self.online_min_delay_sec = max(float(online_min_delay_sec), 0.0)
        self.online_max_delay_sec = max(float(online_max_delay_sec), self.online_min_delay_sec + 0.5)
        self.online_history_path = online_history_path
        self.online_checkpoint_path = online_checkpoint_path
        self._online_history_header_written = False
        self._online_batch_buf = []
        self._online_train_queue = queue.Queue(maxsize=32)
        self._ready_online_state_dict = None
        self._online_ema_score = None
        self._best_online_score = -1e9
        self._online_saved_count = 0
        self._online_trainer_running = False
        self._online_trainer_thread = None
        self._trainer_agent = None

        # Phân tách host/port phục vụ TCP fallback khi chưa cài pyzmq
        ep_clean = bind_addr.replace("tcp://", "").strip()
        if ":" in ep_clean:
            h_part, p_part = ep_clean.rsplit(":", 1)
            self.bind_host = "0.0.0.0" if h_part == "*" else h_part
            self.bind_port = int(p_part)
        else:
            self.bind_host = "0.0.0.0"
            self.bind_port = 5555

        self.decision_threshold = 0.5
        if not classifier_model_path:
            models_dir = os.path.join(os.path.dirname(__file__), "classifier", "models")
            for candidate in ("best_classifier.pkl", "tiered_3class_lightgbm.pkl", "tiered_3class_xgboost.pkl"):
                candidate_path = os.path.join(models_dir, candidate)
                if os.path.exists(candidate_path):
                    classifier_model_path = candidate_path
                    break

        if self.use_gat_ppo and not gat_ppo_model_path:
            default_pt = os.path.join(
                os.path.dirname(__file__), "routing", "saved_checkpoints", "best_gat_ppo_policy.pt"
            )
            if os.path.exists(default_pt):
                gat_ppo_model_path = default_pt

        self.classifier = self._load_optional_model(classifier_model_path, "Classifier")
        self._exp_feature_cols = self._get_expected_feature_cols()
        self.gat_ppo = self._load_gat_ppo_model(gat_ppo_model_path) if self.use_gat_ppo else None
        self._last_online_transition = None
        self._online_ft_steps = 0

        if self.online_finetune and self.gat_ppo is not None:
            self._start_online_trainer()

        # Tạo sẵn thư mục log dưới quyền user hiện tại (ubuntu) trước khi các tiến trình sudo tạo results/
        for _lp in (self.decision_log_path, self.online_history_path):
            if _lp:
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(_lp)), exist_ok=True)
                except Exception:
                    pass

        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass

        self.ctx = zmq.Context() if zmq is not None else None
        self.sock = None
        self.total_requests = 0
        self.total_elephants = 0

    def _load_gat_ppo_model(self, model_path):
        if not model_path or not os.path.exists(model_path):
            print("[AI-SERVER] Chưa có checkpoint GAT+PPO (.pt); dùng fallback Inverse-Util.")
            return None
        try:
            try:
                from ml_engine.routing.ppo_agent import PPOAgent
            except ImportError:
                repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                if repo_root not in sys.path:
                    sys.path.insert(0, repo_root)
                from ml_engine.routing.ppo_agent import PPOAgent
            agent = PPOAgent.load_checkpoint(model_path)
            print(f"[AI-SERVER] Đã nạp mô hình GAT+PPO (Pure PyTorch) từ: {model_path}")
            return agent
        except Exception as e:
            print(f"[!] Không thể nạp GAT+PPO ({model_path}): {e}. Dùng fallback Inverse-Util.")
            return None

    def _load_optional_model(self, model_path, label):
        if not model_path or not os.path.exists(model_path):
            return None
        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            print(f"[AI-SERVER] Đã nạp mô hình {label} từ: {model_path}")
            return model
        except Exception as e:
            print(f"[!] Không thể nạp mô hình {label} ({model_path}): {e}. Dùng chính sách suy luận chuẩn.")
            return None

    def _get_expected_feature_cols(self):
        """Lấy danh sách cột đặc trưng kỳ vọng từ XGBoost/LightGBM dưới dạng Python list."""
        if self.classifier is None:
            return None
        raw_cols = getattr(self.classifier, "feature_names_in_", None)
        if raw_cols is None:
            raw_cols = getattr(self.classifier, "feature_name_", None)
        if raw_cols is None and hasattr(self.classifier, "booster_"):
            try:
                raw_cols = self.classifier.booster_.feature_name()
            except Exception:
                raw_cols = None
        return list(raw_cols) if raw_cols is not None else None

    @staticmethod
    def _extract_feature_df(flow_features: dict, exp_cols):
        try:
            from ml_engine.classifier.preprocess import extract_features_from_dict
        except ImportError:
            from classifier.preprocess import extract_features_from_dict
        return extract_features_from_dict(flow_features, feature_cols=exp_cols)

    @staticmethod
    def _extract_feature_array(flow_features: dict, exp_cols):
        try:
            from ml_engine.classifier.preprocess import extract_features_array_from_dict
        except ImportError:
            from classifier.preprocess import extract_features_array_from_dict
        return extract_features_array_from_dict(flow_features, feature_cols=exp_cols)

    def _run_elephant_classifier(self, flow_features_10: dict):
        """
        Bước 1 (Giai đoạn 8): Phân loại sớm Luồng Voi (hỗ trợ cả Binary 2 lớp và Dual-Scale 3 phân tầng).
        Trả về: (is_elephant: int, elephant_prob: float)
        """
        sbytes = float(flow_features_10.get("sbytes", 0.0))
        sload = float(flow_features_10.get("Sload", 0.0))

        if self.classifier is not None and hasattr(self.classifier, "predict_proba"):
            try:
                exp_cols = self._exp_feature_cols
                if hasattr(self.classifier, "booster_"):
                    feat_arr = self._extract_feature_array(flow_features_10, exp_cols)
                    probs = self.classifier.booster_.predict(feat_arr, num_threads=1)[0]
                else:
                    feat_df = self._extract_feature_df(flow_features_10, exp_cols)
                    probs = self.classifier.predict_proba(feat_df)[0]
                classes = list(getattr(self.classifier, "classes_", []))
                ele_class_id = int(getattr(self.classifier, "elephant_class_id_", 0))
                ele_idx = classes.index(ele_class_id) if ele_class_id in classes else 0
                ele_prob = float(probs[ele_idx])
                thresh = float(getattr(self.classifier, "optimal_threshold_", getattr(self, "decision_threshold", 0.5)))
                return (1 if ele_prob >= thresh else 0), round(ele_prob, 4)
            except Exception as e:
                print(f"[!] Lỗi suy luận Classifier ({e}), chuyển sang Heuristic Fallback.")

        # Fallback đánh giá tốc độ cửa sổ sớm (< 10ms) khi chưa nạp file trọng số XGBoost/LightGBM
        ratio_sb = min(sbytes / max(self.sbytes_threshold, 1), 2.0)
        ratio_sl = min(sload / max(self.sload_threshold, 1.0), 2.0)
        score = max(ratio_sb, ratio_sl)
        ele_prob = min(max(score / 1.2, 0.01), 0.999)
        is_elephant = 1 if (sbytes >= self.sbytes_threshold or sload >= self.sload_threshold) else 0
        return is_elephant, round(ele_prob, 4)

    def _start_online_trainer(self):
        """Khởi chạy luồng nền huấn luyện Mini-Batch PPO bất đồng bộ để không chặn ZMQ REQ/REP (50ms)."""
        if self._online_trainer_running or self.gat_ppo is None:
            return
        try:
            self._trainer_agent = copy.deepcopy(self.gat_ppo)
            self._online_trainer_running = True
            self._online_trainer_thread = threading.Thread(
                target=self._online_trainer_loop,
                daemon=True,
                name="OnlineFinetuneTrainer",
            )
            self._online_trainer_thread.start()
            print(
                f"[AI-SERVER] Đã bật Online Fine-Tuning bất đồng bộ "
                f"(batch={self.online_batch_size}, delay>={self.online_min_delay_sec*1000:.0f}ms, "
                f"ckpt={self.online_checkpoint_path or 'RAM-only'})"
            )
        except Exception as e:
            print(f"[!] Không thể khởi chạy OnlineTrainerThread: {e}")
            self._online_trainer_running = False

    def _run_online_batch_update(self, batch_items):
        """Chạy 1 lượt cập nhật Mini-Batch PPO trên shadow agent, ghi CSV hội tụ và lưu Best-on-Disk."""
        if not batch_items or self._trainer_agent is None:
            return
        transitions = [item["transition"] for item in batch_items]
        stats = self._trainer_agent.online_fine_tune_batch(
            transitions, lr=1e-4, ppo_epochs=2, clip_eps=0.10
        )
        self._online_ft_steps += 1

        n = float(len(batch_items))
        mean_rew = sum(float(x["reward"]) for x in batch_items) / n
        mean_jains = sum(float(x["jains"]) for x in batch_items) / n
        mean_max_u = sum(float(x["max_util"]) for x in batch_items) / n
        mean_drop = sum(float(x["drop_rate"]) for x in batch_items) / n
        mean_q = sum(float(x["max_queue_norm"]) for x in batch_items) / n
        mean_ecn = sum(float(x["max_ecn_norm"]) for x in batch_items) / n

        raw_score = mean_rew + 2.0 * mean_jains - 2.0 * mean_drop
        if self._online_ema_score is None:
            self._online_ema_score = raw_score
        else:
            self._online_ema_score = 0.35 * raw_score + 0.65 * self._online_ema_score

        saved_best = 0
        if self.online_checkpoint_path and (
            (self._online_ema_score > self._best_online_score and mean_drop <= 0.05)
            or (self._online_saved_count == 0 and mean_drop <= 0.15)
        ):
            self._best_online_score = max(self._best_online_score, self._online_ema_score)
            try:
                self._trainer_agent.save_checkpoint(
                    self.online_checkpoint_path,
                    extra_meta={
                        "mode": "online_finetuned",
                        "update_step": self._online_ft_steps,
                        "ema_score": round(float(self._online_ema_score), 4),
                        "mean_reward": round(float(mean_rew), 4),
                        "mean_jains": round(float(mean_jains), 4),
                        "mean_max_util": round(float(mean_max_u), 4),
                    },
                )
                self._online_saved_count += 1
                saved_best = 1
            except Exception:
                pass
        elif self._online_ema_score > self._best_online_score:
            self._best_online_score = self._online_ema_score

        # Chuẩn bị bản sao tensor CPU sạch để luồng suy luận hoán đổi nguyên tử (< 0.05 ms)
        try:
            sd_copy = {k: v.detach().cpu().clone() for k, v in self._trainer_agent.net.state_dict().items()}
            self._ready_online_state_dict = sd_copy
        except Exception:
            pass

        if self.online_history_path:
            headers = [
                "update_step", "timestamp", "batch_size", "mean_reward", "mean_jains",
                "mean_max_util", "mean_drop", "mean_max_queue_norm", "mean_max_ecn_norm",
                "ema_score", "best_score", "policy_loss", "value_loss", "entropy", "saved_best_ckpt",
            ]
            row = [
                self._online_ft_steps,
                round(time.time(), 3),
                len(batch_items),
                round(mean_rew, 4),
                round(mean_jains, 4),
                round(mean_max_u, 4),
                round(mean_drop, 4),
                round(mean_q, 4),
                round(mean_ecn, 4),
                round(float(self._online_ema_score), 4),
                round(float(self._best_online_score), 4),
                round(float(stats.get("policy_loss", 0.0)), 6),
                round(float(stats.get("value_loss", 0.0)), 6),
                round(float(stats.get("entropy", 0.0)), 6),
                saved_best,
            ]
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.online_history_path)), exist_ok=True)
                need_hdr = (not self._online_history_header_written) and (
                    not os.path.exists(self.online_history_path) or os.path.getsize(self.online_history_path) == 0
                )
                with open(self.online_history_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if need_hdr:
                        w.writerow(headers)
                    w.writerow(row)
                self._online_history_header_written = True
            except Exception as hist_err:
                if not getattr(self, "_online_hist_err_warned", False):
                    self._online_hist_err_warned = True
                    print(f"[!] Không thể ghi log {self.online_history_path}: {hist_err}")

    def _online_trainer_loop(self):
        while self._online_trainer_running or not self._online_train_queue.empty():
            try:
                batch_items = self._online_train_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if batch_items is None:
                    break
                self._run_online_batch_update(batch_items)
            except Exception:
                pass
            finally:
                try:
                    self._online_train_queue.task_done()
                except Exception:
                    pass

    def stop_online_trainer(self, flush_partial=True, wait_sec=3.0):
        """Xả nốt mini-batch còn dở (nếu >= 4 mẫu) và dừng an toàn luồng nền Online Fine-Tuning."""
        if not self._online_trainer_running and self._online_trainer_thread is None:
            return
        if flush_partial and len(self._online_batch_buf) >= min(4, self.online_batch_size):
            partial = list(self._online_batch_buf)
            self._online_batch_buf.clear()
            try:
                self._online_train_queue.put_nowait(partial)
            except queue.Full:
                pass
        self._online_trainer_running = False
        try:
            self._online_train_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._online_trainer_thread is not None:
            self._online_trainer_thread.join(timeout=wait_sec)
            self._online_trainer_thread = None

    def _run_gat_ppo_routing(self, five_tuple: dict, graph_state_gt: dict):
        """
        Bước 2 (Giai đoạn 9): Tính toán trọng số phân tải đa đường GAT+PPO và chọn cổng Uplink tối ưu.
        Hỗ trợ Pha 2a Online Fine-Tuning bất đồng bộ (Mini-batch + Actuation Delay Guard >= 150ms + RCU Weight Swap).
        Trả về: (path_weights: dict, selected_uplink_port: int, routing_plan: dict | None)
        """
        if self.gat_ppo is not None and graph_state_gt:
            try:
                # 1. Nạp trọng số mới nhất từ luồng nền OnlineTrainer (Zero-Stall, < 0.05ms)
                if self.online_finetune and self._ready_online_state_dict is not None:
                    sd = self._ready_online_state_dict
                    self._ready_online_state_dict = None
                    try:
                        self.gat_ppo.net.load_state_dict(sd)
                        self.gat_ppo.net.eval()
                    except Exception:
                        pass

                # 2. Chấm điểm transition đang chờ với bộ lọc độ trễ phản hồi (Actuation Delay Guard >= 150ms)
                now_ts = time.time()
                if self.online_finetune and self._last_online_transition is not None:
                    dt_act = now_ts - float(self._last_online_transition.get("ts", 0.0))
                    if dt_act > self.online_max_delay_sec:
                        # Quá cũ (> 5s): hủy bỏ transition để tránh gán reward sai ngữ cảnh
                        self._last_online_transition = None
                    elif dt_act >= self.online_min_delay_sec:
                        try:
                            try:
                                from ml_engine.routing.reward_functions import compute_multi_objective_reward
                            except ImportError:
                                from routing.reward_functions import compute_multi_objective_reward

                            ea_now = graph_state_gt.get("edge_attr") or []
                            utils_now = graph_state_gt.get("edge_attr_utilization") or [float(e[0]) for e in ea_now]
                            if utils_now:
                                max_u = float(max(utils_now))
                                mean_drop = float(sum(float(e[2]) for e in ea_now) / max(len(ea_now), 1)) if ea_now else 0.0
                                max_q = float(max((float(e[4]) for e in ea_now if len(e) >= 6), default=0.0))
                                max_ecn = float(max((float(e[5]) for e in ea_now if len(e) >= 6), default=0.0))
                                tp_proxy = float(max(0.0, 1.0 - max(0.0, max_u - 0.85)))
                                rew, brk = compute_multi_objective_reward(
                                    tp_proxy,
                                    max_u,
                                    mean_drop,
                                    utils_now,
                                    max_queue_norm=max_q,
                                    max_ecn_norm=max_ecn,
                                )
                                tr = self._last_online_transition
                                self._last_online_transition = None
                                self._online_batch_buf.append({
                                    "transition": {
                                        "obs": tr["obs"],
                                        "action": tr["action"],
                                        "log_prob": tr["log_prob"],
                                        "value": tr["value"],
                                        "reward": float(rew),
                                        "done": True,
                                    },
                                    "reward": float(rew),
                                    "jains": float(brk.get("jains_global", 1.0)),
                                    "max_util": float(max_u),
                                    "drop_rate": float(mean_drop),
                                    "max_queue_norm": float(max_q),
                                    "max_ecn_norm": float(max_ecn),
                                })
                                if len(self._online_batch_buf) >= self.online_batch_size:
                                    batch_to_send = list(self._online_batch_buf)
                                    self._online_batch_buf.clear()
                                    try:
                                        self._online_train_queue.put_nowait(batch_to_send)
                                    except queue.Full:
                                        pass
                        except Exception:
                            self._last_online_transition = None

                # 3. Suy luận quyết định hiện tại (nhiễu khám phá có chặn <= 4% khi bật Online Fine-Tuning)
                path_weights, uplink_port, meta = self.gat_ppo.infer_path_weights(
                    graph_state_gt,
                    five_tuple,
                    return_meta=self.online_finetune,
                    explore_noise=0.04 if self.online_finetune else 0.0,
                )
                if path_weights and uplink_port:
                    if self.online_finetune and self._last_online_transition is None and meta and "obs" in meta:
                        meta["ts"] = now_ts
                        self._last_online_transition = meta
                    routing_plan = (meta or {}).get("routing_plan")
                    return path_weights, int(uplink_port), routing_plan
            except Exception as e:
                print(f"[!] Lỗi suy luận GAT+PPO ({e}), chuyển sang Heuristic Fallback.")

        edge_utils = (graph_state_gt or {}).get("edge_attr_utilization") or []
        if len(edge_utils) >= 2:
            # Fallback: Ưu tiên tỷ lệ nghịch với mức độ chiếm dụng trên 2 nhánh Spine c1 / c2
            u1 = max(float(edge_utils[0]), 0.01)
            u2 = max(float(edge_utils[1]), 0.01)
            inv1 = 1.0 / u1
            inv2 = 1.0 / u2
            w1 = round(inv1 / (inv1 + inv2), 3)
            w2 = round(1.0 - w1, 3)
        else:
            w1, w2 = 0.5, 0.5

        path_weights = {"path_c1": w1, "path_c2": w2}
        selected_uplink_port = 1 if w1 >= w2 else 2
        return path_weights, selected_uplink_port, None

    def process_single_request(self, req: dict) -> dict:
        """Xử lý 1 gói EARLY_FLOW_INFER_REQ, bấm giờ dt_cls & dt_gat_ppo và trả về STEER_DECISION_REP."""
        flow_features = req.get("flow_features_10", {})
        five_tuple = req.get("five_tuple", {})
        graph_state = req.get("graph_state_gt", {})
        skip_classifier = bool(req.get("skip_classifier", False))

        # 1. Bấm giờ Giai đoạn 8: Phân loại Luồng Voi (dt_cls)
        # Nếu yêu cầu từ Lớp 2 (Hậu kiểm Switch OVS đã xác nhận >= 48KB/64KB là Voi thực tế) -> Bỏ qua Bước 1
        if skip_classifier:
            is_elephant = 1
            ele_prob = 1.0
            dt_cls = 0.0
        else:
            t_cls_start = time.perf_counter()
            is_elephant, ele_prob = self._run_elephant_classifier(flow_features)
            dt_cls = time.perf_counter() - t_cls_start

        # 2. Bấm giờ Giai đoạn 9: Suy luận đường đi GAT+PPO (dt_gat_ppo)
        t_drl_start = time.perf_counter()
        if is_elephant == 1:
            path_weights, uplink_port, routing_plan = self._run_gat_ppo_routing(five_tuple, graph_state)
        else:
            path_weights, uplink_port, routing_plan = {}, 0, None
        dt_gat_ppo = time.perf_counter() - t_drl_start

        self.total_requests += 1
        if is_elephant == 1:
            self.total_elephants += 1

        ai_decision = {
            "is_elephant": int(is_elephant),
            "elephant_prob": float(ele_prob),
            "action_type": "STEER_PROXY_MULTIPATH" if is_elephant else "KEEP_ECMP",
            "path_weights": path_weights,
            "selected_uplink_port": int(uplink_port),
        }
        if routing_plan:
            ai_decision["uplink_neighbor_weights"] = routing_plan.get("uplink_neighbor_weights", {})
            ai_decision["explicit_paths"] = routing_plan.get("explicit_paths", [])

        if self.decision_log_path:
            self._buffer_decision_log(
                req=req,
                five_tuple=five_tuple,
                graph_state=graph_state,
                is_elephant=is_elephant,
                ele_prob=ele_prob,
                action_type=ai_decision["action_type"],
                path_weights=path_weights,
                uplink_port=uplink_port,
                routing_plan=routing_plan,
                dt_cls=dt_cls,
                dt_gat_ppo=dt_gat_ppo,
            )

        # 3. Đóng gói phản hồi kèm nguyên vẹn bì thư timestamps_envelope của Máy A
        return {
            "msg_type": "STEER_DECISION_REP",
            "flow_instance_id": req.get("flow_instance_id", "unknown"),
            "five_tuple": five_tuple,
            "ai_decision": ai_decision,
            "ai_stopwatch_sec": {
                "dt_cls": round(dt_cls, 9),
                "dt_gat_ppo": round(dt_gat_ppo, 9),
                "dt_ai_total": round(dt_cls + dt_gat_ppo, 9)
            },
            "timestamps_envelope": req.get("timestamps_envelope", {})
        }

    def _buffer_decision_log(
        self,
        req,
        five_tuple,
        graph_state,
        is_elephant,
        ele_prob,
        action_type,
        path_weights,
        uplink_port,
        routing_plan,
        dt_cls,
        dt_gat_ppo,
    ):
        """Ghi đệm siêu nhẹ quyết định LightGBM & GAT+PPO ra CSV (không làm chậm hot-path)."""
        w_vals = sorted([float(v) for v in (path_weights or {}).values()], reverse=True)
        top_w = round(w_vals[0], 4) if w_vals else 0.0
        sec_w = round(w_vals[1], 4) if len(w_vals) > 1 else 0.0

        ea = (graph_state or {}).get("edge_attr") or []
        max_q = round(max((float(e[4]) for e in ea if len(e) >= 6), default=0.0), 4)
        max_ecn = round(max((float(e[5]) for e in ea if len(e) >= 6), default=0.0), 4)

        exp_paths = (routing_plan or {}).get("explicit_paths") or []
        path_sum = " | ".join(
            f"{'->'.join(str(x) for x in p.get('hops', []))}:{round(float(p.get('weight', 0.0)), 3)}"
            for p in exp_paths if isinstance(p, dict)
        )
        if not is_elephant:
            r_mode = "ECMP_Mice"
        elif routing_plan or self.gat_ppo is not None:
            r_mode = "GAT+PPO_6D"
        else:
            r_mode = "Heuristic_1_u"

        self._decision_log_buf.append([
            round(time.time(), 3),
            str(req.get("flow_instance_id", "unknown")),
            str(five_tuple.get("src_ip", "")),
            str(five_tuple.get("dst_ip", "")),
            int(five_tuple.get("src_port", 0) or 0),
            int(five_tuple.get("dst_port", 0) or 0),
            int(five_tuple.get("proto", 6) or 6),
            int(is_elephant),
            round(float(ele_prob), 4),
            action_type,
            r_mode,
            int(uplink_port or 0),
            top_w,
            sec_w,
            max_q,
            max_ecn,
            path_sum,
            round(float(dt_cls) * 1000.0, 4),
            round(float(dt_gat_ppo) * 1000.0, 4),
        ])
        now = time.time()
        if len(self._decision_log_buf) >= 10 or (now - self._last_decision_flush_ts) >= 2.0:
            self.flush_decision_logs()

    def flush_decision_logs(self):
        """Xả bộ đệm quyết định AI ra file CSV an toàn."""
        if not self.decision_log_path or not self._decision_log_buf:
            return
        headers = [
            "timestamp", "flow_instance_id", "src_ip", "dst_ip", "src_port", "dst_port",
            "proto", "is_elephant", "elephant_prob", "action_type", "routing_mode",
            "selected_uplink_port", "top_weight", "secondary_weight",
            "max_queue_norm", "max_ecn_norm", "explicit_paths_summary",
            "dt_cls_ms", "dt_gat_ppo_ms",
        ]
        try:
            log_dir = os.path.dirname(os.path.abspath(self.decision_log_path))
            os.makedirs(log_dir, exist_ok=True)
            need_header = (not self._decision_log_header_written) and (
                not os.path.exists(self.decision_log_path) or os.path.getsize(self.decision_log_path) == 0
            )
            with open(self.decision_log_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if need_header:
                    writer.writerow(headers)
                writer.writerows(self._decision_log_buf)
            self._decision_log_header_written = True
            self._decision_log_buf.clear()
            self._last_decision_flush_ts = time.time()
        except Exception as log_err:
            if not getattr(self, "_decision_log_err_warned", False):
                self._decision_log_err_warned = True
                print(f"[!] Không thể ghi log {self.decision_log_path}: {log_err}")

    def serve_forever(self):
        if self.ctx is not None:
            self.sock = self.ctx.socket(zmq.REP)
            self.sock.bind(self.bind_addr)
            print(f"[AI-SERVER] Đang lắng nghe ZeroMQ (zmq.REP) tại {self.bind_addr} ...")
            while True:
                req = self.sock.recv_json()
                rep = self.process_single_request(req)
                self.sock.send_json(rep)
        else:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.bind_host, self.bind_port))
            srv.listen(8)
            print(
                f"[AI-SERVER] (Chế độ TCP Fallback do chưa cài pyzmq) Đang lắng nghe tại "
                f"{self.bind_host}:{self.bind_port} ..."
            )
            while True:
                conn, _ = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                buf = ""
                try:
                    while True:
                        data = conn.recv(16384)
                        if not data:
                            break
                        buf += data.decode("utf-8", errors="ignore")
                        while "\n" in buf:
                            line, buf = buf.split("\n", 1)
                            line = line.strip()
                            if line:
                                req = json.loads(line)
                                rep = self.process_single_request(req)
                                conn.sendall((json.dumps(rep) + "\n").encode("utf-8"))
                except Exception:
                    pass
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass


def _is_ai_bridge_enabled():
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "controller", "topology_config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
                return bool(cfg_data.get("ai_plane_bridge", {}).get("enable", False))
        except Exception:
            return False
    return False


def main():
    parser = argparse.ArgumentParser(description="Distributed AI Inference Server (ZeroMQ Bridge - WP11)")
    parser.add_argument("--bind", default="tcp://0.0.0.0:5555", help="Địa chỉ bind ZeroMQ (mặc định: tcp://0.0.0.0:5555)")
    parser.add_argument("--classifier-model", default=None, help="Đường dẫn file model phân loại Luồng Voi (.pkl)")
    parser.add_argument("--routing-model", default=None, help="Đường dẫn file model định tuyến GAT+PPO (.pt/.pkl)")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--no-gat-ppo", action="store_true", help="Tắt GAT+PPO, chạy Heuristic 1/u phục vụ benchmark đối chiếu")
    parser.add_argument("--online-finetune", action="store_true", help="Bật Pha 2a Online Fine-Tuning bất đồng bộ trên Telemetry thực tế")
    parser.add_argument("--online-batch-size", type=int, default=16, help="Số luồng Voi gom thành 1 Mini-batch PPO online (mặc định: 16)")
    parser.add_argument("--online-min-delay-ms", type=float, default=150.0, help="Ngưỡng chờ tối thiểu (ms) để Telemetry phản ánh FlowMod trước khi chấm reward")
    parser.add_argument("--online-max-delay-sec", type=float, default=5.0, help="Ngưỡng tối đa (giây) để hủy transition quá cũ")
    parser.add_argument(
        "--online-history-log",
        default=os.path.join(repo_root, "results", "online_finetune_history.csv"),
        help="Đường dẫn xuất CSV lịch sử hội tụ Online Fine-Tuning",
    )
    parser.add_argument(
        "--online-checkpoint-out",
        default=os.path.join(repo_root, "ml_engine", "routing", "saved_checkpoints", "online_finetuned_gat_ppo.pt"),
        help="Đường dẫn lưu Best Checkpoint sau Online Fine-Tuning (không ghi đè best_gat_ppo_policy.pt gốc)",
    )
    parser.add_argument("--force-enable", action="store_true", help="Bắt buộc bật AI Server kể cả khi enable=false trong config")
    parser.add_argument(
        "--decision-log",
        default=os.path.join(repo_root, "results", "gat_ppo_decisions.csv"),
        help="Đường dẫn xuất log CSV quyết định LightGBM & GAT+PPO (truyền chuỗi rỗng để tắt)",
    )
    args = parser.parse_args()

    if not args.force_enable and not _is_ai_bridge_enabled():
        print(
            "[AI-SERVER] Tạm thời đang TẮT (ai_plane_bridge.enable = false trong topology_config.json) "
            "để phục vụ giai đoạn chuẩn bị và thu thập Dataset.\n"
            "            Khi đã huấn luyện xong model, hãy đổi \"enable\": true trong topology_config.json "
            "hoặc chạy kèm cờ --force-enable."
        )
        return

    server = DistributedAiInferenceServer(
        bind_addr=args.bind,
        classifier_model_path=args.classifier_model,
        gat_ppo_model_path=args.routing_model,
        use_gat_ppo=not args.no_gat_ppo,
        online_finetune=args.online_finetune,
        decision_log_path=args.decision_log or None,
        online_batch_size=args.online_batch_size,
        online_min_delay_sec=args.online_min_delay_ms / 1000.0,
        online_max_delay_sec=args.online_max_delay_sec,
        online_history_path=(args.online_history_log or None) if args.online_finetune else None,
        online_checkpoint_path=(args.online_checkpoint_out or None) if args.online_finetune else None,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(
            f"\n[+] Đã dừng AI Inference Server. Tổng số luồng đã suy luận: "
            f"{server.total_requests} (Luồng Voi: {server.total_elephants}, "
            f"Online PPO batches: {server._online_ft_steps}, Best Ckpts saved: {server._online_saved_count})."
        )
    finally:
        server.stop_online_trainer(flush_partial=True)
        server.flush_decision_logs()


if __name__ == "__main__":
    main()
