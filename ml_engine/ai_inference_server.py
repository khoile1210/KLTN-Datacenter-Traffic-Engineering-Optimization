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
import json
import os
import pickle
import socket
import sys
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
        sload_threshold=1000000.0
    ):
        self.bind_addr = bind_addr
        self.use_gat_ppo = bool(use_gat_ppo)
        self.online_finetune = bool(online_finetune)
        self.sbytes_threshold = int(sbytes_threshold)
        self.sload_threshold = float(sload_threshold)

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

    def _run_gat_ppo_routing(self, five_tuple: dict, graph_state_gt: dict):
        """
        Bước 2 (Giai đoạn 9): Tính toán trọng số phân tải đa đường GAT+PPO và chọn cổng Uplink tối ưu.
        Hỗ trợ Pha 2 Online Fine-Tuning nhẹ khi bật `--online-finetune`.
        Trả về: (path_weights: dict, selected_uplink_port: int)
        """
        if self.gat_ppo is not None and graph_state_gt:
            try:
                # Nếu bật Online Fine-Tuning: cập nhật 1 bước dựa trên phản hồi đồ thị thực tế vừa tới
                if self.online_finetune and self._last_online_transition is not None:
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
                            tp_proxy = float(max(0.0, 1.0 - max(0.0, max_u - 0.85)))
                            rew, _ = compute_multi_objective_reward(tp_proxy, max_u, mean_drop, utils_now)
                            tr = self._last_online_transition
                            self.gat_ppo.online_fine_tune_step(
                                tr["obs"], tr["action"], tr["log_prob"], tr["value"], rew
                            )
                            self._online_ft_steps += 1
                    except Exception:
                        pass

                path_weights, uplink_port, meta = self.gat_ppo.infer_path_weights(
                    graph_state_gt, five_tuple, return_meta=self.online_finetune
                )
                if path_weights and uplink_port:
                    if self.online_finetune and meta is not None:
                        self._last_online_transition = meta
                    return path_weights, int(uplink_port)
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
        return path_weights, selected_uplink_port

    def process_single_request(self, req: dict) -> dict:
        """Xử lý 1 gói EARLY_FLOW_INFER_REQ, bấm giờ dt_cls & dt_gat_ppo và trả về STEER_DECISION_REP."""
        flow_features = req.get("flow_features_10", {})
        five_tuple = req.get("five_tuple", {})
        graph_state = req.get("graph_state_gt", {})
        skip_classifier = bool(req.get("skip_classifier", False))

        # 1. Bấm giờ Giai đoạn 8: Phân loại Luồng Voi (dt_cls)
        # Nếu yêu cầu từ Lớp 2 (Hậu kiểm Switch OVS đã xác nhận >= 64KB là Voi thực tế) -> Bỏ qua Bước 1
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
            path_weights, uplink_port = self._run_gat_ppo_routing(five_tuple, graph_state)
        else:
            path_weights, uplink_port = {}, 0
        dt_gat_ppo = time.perf_counter() - t_drl_start

        self.total_requests += 1
        if is_elephant == 1:
            self.total_elephants += 1

        # 3. Đóng gói phản hồi kèm nguyên vẹn bì thư timestamps_envelope của Máy A
        return {
            "msg_type": "STEER_DECISION_REP",
            "flow_instance_id": req.get("flow_instance_id", "unknown"),
            "five_tuple": five_tuple,
            "ai_decision": {
                "is_elephant": int(is_elephant),
                "elephant_prob": float(ele_prob),
                "action_type": "STEER_PROXY_MULTIPATH" if is_elephant else "KEEP_ECMP",
                "path_weights": path_weights,
                "selected_uplink_port": int(uplink_port)
            },
            "ai_stopwatch_sec": {
                "dt_cls": round(dt_cls, 9),
                "dt_gat_ppo": round(dt_gat_ppo, 9),
                "dt_ai_total": round(dt_cls + dt_gat_ppo, 9)
            },
            "timestamps_envelope": req.get("timestamps_envelope", {})
        }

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
    parser.add_argument("--no-gat-ppo", action="store_true", help="Tắt GAT+PPO, chạy Heuristic 1/u phục vụ benchmark đối chiếu")
    parser.add_argument("--online-finetune", action="store_true", help="Bật Online Fine-Tuning nhẹ trên Telemetry thực tế")
    parser.add_argument("--force-enable", action="store_true", help="Bắt buộc bật AI Server kể cả khi enable=false trong config")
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
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(
            f"\n[+] Đã dừng AI Inference Server. Tổng số luồng đã suy luận: "
            f"{server.total_requests} (Luồng Voi: {server.total_elephants})."
        )


if __name__ == "__main__":
    main()
