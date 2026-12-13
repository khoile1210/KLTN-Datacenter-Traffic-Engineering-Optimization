# BÁO CÁO ĐỐI CHIẾU HIỆU NĂNG ĐA KIẾN TRÚC (OFFLINE_SIM_DCNGymEnv)

| architecture | mice_fct_p50_ms | mice_fct_p95_ms | mice_fct_p99_ms | elephant_goodput_mbps | jains_fairness_link | p99_link_util_pct | peak_link_util_pct | drop_rate_pct | tcam_peak_rules | tts_total_mean_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pure ECMP (Offline Sim) | 13.046 | 47.0 | 47.0 | 5.193 | 0.6965 | 200.0 | 200.0 | 9.3513 | nan | nan |
| Inverse-Util Heuristic (Offline Sim) | 6.948 | 47.0 | 47.0 | 5.375 | 0.7905 | 118.95 | 157.2 | 2.6161 | nan | nan |
| GAT+PPO Trained (Offline Sim) | 7.16 | 34.009 | 47.0 | 5.562 | 0.7866 | 106.06 | 122.34 | 0.074 | nan | nan |

## Kiểm định Thống kê Two-Sample KS-Test
- `Pure ECMP (Offline Sim)` vs `Inverse-Util Heuristic (Offline Sim)` (Mice FCT): KS D = 0.3203 (p = 2.398e-29) | Mann-Whitney U = 114916.5 (p = 1.847e-42)
- `Pure ECMP (Offline Sim)` vs `Inverse-Util Heuristic (Offline Sim)` (Elephant Goodput): Mann-Whitney U = 201818.5 (p = 6.521e-01)
- `Pure ECMP (Offline Sim)` vs `GAT+PPO Trained (Offline Sim)` (Mice FCT): KS D = 0.3844 (p = 4.514e-42) | Mann-Whitney U = 112397.5 (p = 1.067e-44)
- `Pure ECMP (Offline Sim)` vs `GAT+PPO Trained (Offline Sim)` (Elephant Goodput): Mann-Whitney U = 189352.0 (p = 1.948e-02)
