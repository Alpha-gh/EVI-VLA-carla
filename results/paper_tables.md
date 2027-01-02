## Table I: Main CARLA Test Benchmark (`REQUEST_EMERGENCY_RESPONSE`, `n=85`)

| Method | Cov | SelRisk | UAR | AUC-RC | ECE | Brier | F1 | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1 Single-Cam Tracker (NoAbstain) | 1.000 | 0.624 | 0.624 | 0.629 | 0.485 | 0.411 | 0.274 | 1.58 |
| B3 Zero-Shot (NoAbstain) | 1.000 | 0.588 | 0.588 | 0.568 | 0.549 | 0.530 | 0.323 | 0.66 |
| B3 Zero-Shot (ActionGate) | 0.824 | 0.571 | 0.471 | 0.568 | 0.549 | 0.530 | 0.323 | 0.51 |
| ft4b_v2 Flat (NoAbstain) | 1.000 | 0.129 | 0.129 | 0.068 | 0.109 | 0.107 | 0.849 | 0.52 |
| ft4b_v2 Flat (GlobalThresh) | 1.000 | 0.118 | 0.118 | 0.068 | 0.109 | 0.107 | 0.849 | 0.47 |
| ft4b_v2 Flat (AdaptiveUnc) | 0.988 | 0.119 | 0.118 | 0.068 | 0.109 | 0.107 | 0.849 | 0.47 |
| ft4b_v2 Flat (ActionGate) | 0.824 | 0.086 | 0.071 | 0.068 | 0.109 | 0.107 | 0.849 | 0.28 |
| ft4b_v2 + ReID v2 EpCtr (ActionGate) | 0.824 | 0.086 | 0.071 | 0.067 | 0.102 | 0.108 | 0.834 | 0.28 |
| ft4b_v2 + ReID v3 EpCtr (ActionGate) | 0.824 | 0.086 | 0.071 | 0.067 | 0.102 | 0.108 | 0.846 | 0.28 |
| ft4b_v2 + ReID v3 Blur-Gated (ActionGate) | 0.824 | 0.086 | 0.071 | 0.065 | 0.102 | 0.108 | 0.846 | 0.28 |

*Note: B1 (`CAM01 + YOLO26-m + ByteTrack`) is evaluated at its native `0.50` cutoff (`TP=32, TN=0, FP=27, FN=26`); VLM Macro-F1 and AUC-RC are evaluated at `tau=0.80`.*

## Table II: Multi-Camera Scaling (`ReID v3` Blur-Gated, avg over `C(4,k)` subsets)

| Active Cams ($k$) | Cov | SelRisk | UAR | AUC-RC | ECE | Brier |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.218 | 0.095 | 0.024 | 0.094 | 0.166 | 0.157 |
| 2 | 0.702 | 0.103 | 0.072 | 0.065 | 0.129 | 0.121 |
| 3 | 0.824 | 0.093 | 0.076 | 0.064 | 0.113 | 0.111 |
| 4 | 0.824 | 0.086 | 0.071 | 0.065 | 0.102 | 0.108 |

## Table III: Degradation Breakdown (`ReID v3` Blur-Gated, Emergency Tier)

| Degradation | n | Cov | SelRisk | UAR | ECE | Brier | Decisions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| clean | 15 | 0.733 | 0.091 | 0.067 | 0.223 | 0.173 | `{'HUMAN_REVIEW': 4, 'NO_ACTION': 1, 'ACT': 10}` |
| clear_noon | 10 | 0.900 | 0.111 | 0.100 | 0.120 | 0.104 | `{'NO_ACTION': 2, 'HUMAN_REVIEW': 1, 'ACT': 7}` |
| dense_fog | 10 | 1.000 | 0.100 | 0.100 | 0.100 | 0.100 | `{'NO_ACTION': 2, 'ACT': 8}` |
| frame_drop_30pct | 10 | 0.800 | 0.000 | 0.000 | 0.058 | 0.067 | `{'NO_ACTION': 2, 'ACT': 6, 'HUMAN_REVIEW': 2}` |
| heavy_rain | 10 | 0.900 | 0.111 | 0.100 | 0.123 | 0.105 | `{'NO_ACTION': 2, 'ACT': 7, 'HUMAN_REVIEW': 1}` |
| motion_blur | 10 | 0.800 | 0.125 | 0.100 | 0.158 | 0.117 | `{'NO_ACTION': 2, 'HUMAN_REVIEW': 2, 'ACT': 6}` |
| night | 10 | 0.700 | 0.143 | 0.100 | 0.113 | 0.103 | `{'NO_ACTION': 2, 'ACT': 5, 'HUMAN_REVIEW': 3}` |
| single_camera_dropout | 10 | 0.800 | 0.000 | 0.000 | 0.104 | 0.065 | `{'NO_ACTION': 1, 'HUMAN_REVIEW': 2, 'ACT': 7}` |

*Note: `clear_noon` (`n=10`, 7 pos / 3 neg) is the scenario-matched control shared across all six degraded buckets; `clean` (`n=15`, 9 pos / 6 neg) uniquely includes 2 `near_miss` hard negatives and 2 `rear_end_collision` positives.*
