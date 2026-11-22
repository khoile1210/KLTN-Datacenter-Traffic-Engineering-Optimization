# BÁO CÁO ĐỐI CHIẾU HIỆU NĂNG ĐA KIẾN TRÚC (LIVE_CONTAINERNET)

| architecture | mice_fct_p50_ms | mice_fct_p95_ms | mice_fct_p99_ms | elephant_goodput_mbps | jains_fairness_link | p99_link_util_pct | peak_link_util_pct | drop_rate_pct | tcam_peak_rules | tts_total_mean_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Baseline (11-15) | 53.0 | 335.0 | 476.0 | 9.671 | 0.2552 | 11.97 | 100.0 | nan | nan | nan |
| Pha 2a No-Proxy (12-48) | 55.0 | 354.0 | 484.0 | 12.034 | 0.2626 | 10.57 | 100.0 | 0.0 | nan | 211.18 |
| Full Pre-Opt (13-45) | 57.0 | 369.65 | 493.53 | 13.148 | 0.2535 | 10.08 | 100.0 | 0.0 | nan | 316.257 |
| Full Pre-WCMP (14-51) | 58.0 | 383.0 | 499.0 | 12.066 | 0.2647 | 8.95 | 100.0 | 0.0 | nan | 309.438 |
| Full WCMP+Opt (16-36) | 77.0 | 391.0 | 508.0 | 12.456 | 0.2534 | 10.65 | 100.0 | 0.0 | nan | 224.007 |

## Kiểm định Thống kê Two-Sample KS-Test
- `Old Baseline (11-15)` vs `Pha 2a No-Proxy (12-48)` (Mice FCT): KS D = 0.0297, p = 5.104e-16
- `Old Baseline (11-15)` vs `Full Pre-Opt (13-45)` (Mice FCT): KS D = 0.0449, p = 3.116e-36
- `Old Baseline (11-15)` vs `Full Pre-WCMP (14-51)` (Mice FCT): KS D = 0.0456, p = 2.784e-28
- `Old Baseline (11-15)` vs `Full WCMP+Opt (16-36)` (Mice FCT): KS D = 0.1301, p = 4.968e-219
