# BÁO CÁO ĐỐI CHIẾU HIỆU NĂNG ĐA KIẾN TRÚC (OFFLINE_SIM_DCNGymEnv)

| architecture | mice_fct_p50_ms | mice_fct_p95_ms | mice_fct_p99_ms | elephant_goodput_mbps | jains_fairness_link | max_link_util_pct | drop_rate_pct | tcam_peak_rules | tts_total_mean_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pure ECMP (Offline Sim) | 47.0 | 47.0 | 47.0 | 8.072 | 0.7122 | 170.42 | 7.2982 | 240 | 0.0 |
| Inverse-Util Heuristic (Offline Sim) | 13.531 | 47.0 | 47.0 | 8.594 | 0.7958 | 130.99 | 1.0917 | 48 | 19.5 |
| GAT+PPO Trained (Offline Sim) | 14.325 | 47.0 | 47.0 | 8.592 | 0.7957 | 131.53 | 1.1174 | 48 | 19.5 |

## Kiểm định Thống kê Two-Sample KS-Test
- `Pure ECMP (Offline Sim)` vs `Inverse-Util Heuristic (Offline Sim)` (Mice FCT): KS D = 0.4036, p = 4.220e-28
- `Pure ECMP (Offline Sim)` vs `GAT+PPO Trained (Offline Sim)` (Mice FCT): KS D = 0.3906, p = 2.410e-26
