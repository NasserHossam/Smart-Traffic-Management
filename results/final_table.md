# Final results - fixed test scenarios (never used for evolution or tuning)

## Control: mean over the 6 test scenarios
| Method | Avg wait (s/veh) | Avg travel time (s) | Avg queue (veh) | Max queue (veh) | Throughput (veh/h) | Completed | Switches | Mean green (s) | Greens < 8 s | Longest red (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Fixed-time baseline | 57.8 | 131.7 | 50.0 | 115 | 2952 | 100.0% | 162 | 20.0 | 0% | 84 |
| GA-optimised plan | 34.2 | 109.3 | 31.1 | 69 | 3004 | 100.0% | 248 | 11.2 | 38% | 53 |
| GP adaptive rule | 28.7 | 99.1 | 26.6 | 62 | 3109 | 100.0% | 248 | 11.1 | 51% | 72 |
| Ensemble-predictive (Webster) | 34.1 | 105.7 | 31.5 | 72 | 3099 | 100.0% | 237 | 11.8 | 38% | 64 |

## Average waiting time (s/veh) per test scenario
| Scenario | Fixed-time baseline | GA-optimised plan | GP adaptive rule | Ensemble-predictive (Webster) |
|---|---|---|---|---|
| low | 42.1 | 22.1 | **18.9** | 20.8 |
| medium | 46.0 | **21.8** | 24.0 | 29.2 |
| high | 53.1 | **27.9** | 31.8 | 38.4 |
| very_high | 98.1 | 72.8 | **40.5** | 48.9 |
| asym | 61.7 | 36.6 | **33.1** | 35.5 |
| surge | 45.5 | 24.2 | **24.0** | 31.8 |

## Average travel time (s) per test scenario
| Scenario | Fixed-time baseline | GA-optimised plan | GP adaptive rule | Ensemble-predictive (Webster) |
|---|---|---|---|---|
| low | 111.7 | 92.7 | 88.2 | 90.4 |
| medium | 116.0 | 91.9 | 93.0 | 99.3 |
| high | 126.0 | 100.8 | 103.2 | 111.1 |
| very_high | 184.7 | 164.2 | 113.0 | 124.2 |
| asym | 136.2 | 111.2 | 103.5 | 107.2 |
| surge | 115.7 | 94.9 | 93.7 | 102.2 |

## Computational cost
| Method | Design simulations | Design time (s) | Wall time per 30-min test run (s) | Notes |
|---|---|---|---|---|
| Fixed-time baseline | 0 | 0 | 2.8 | hand-set plan |
| GA-optimised plan | 826 | 451 | 2.4 | GA evolution + validation |
| GP adaptive rule | 1064 | 572 | 2.7 | GP evolution + validation |
| Ensemble-predictive (Webster) | 13 | 72 | 5.5 | 13 four-hour data runs (~20 s each) + model training; uses the GA plan for the first 5 min |

## Prediction: vehicles entering each approach in the next 5 min (3 unseen 4-hour test runs)
| Predictor | MAE | RMSE | R2 | MAE in peak quartile |
|---|---|---|---|---|
| Persistence (naive) | 7.10 | 9.23 | 0.753 | 9.80 |
| Historical average | 8.90 | 11.53 | 0.614 | 12.53 |
| Ridge | 6.29 | 8.17 | 0.806 | 8.47 |
| KNN | 6.32 | 8.31 | 0.800 | 9.08 |
| RandomForest | 6.18 | 8.24 | 0.803 | 8.82 |
| GradBoost | 6.02 | 8.02 | 0.813 | 8.47 |
| MLP | 6.01 | 7.93 | 0.817 | 8.52 |
| Ensemble: mean | 5.87 | 7.74 | 0.826 | 8.21 |
| Ensemble: weighted | 5.87 | 7.73 | 0.826 | 8.21 |
| Ensemble: stacking | 5.87 | 7.74 | 0.826 | 8.17 |
| Ensemble: mean, no time feature (used by the controller) | 6.24 | 8.16 | 0.806 | - |

GP rule: `((N * C) + (((Q / C) * T) / ((-1.5 * -0.8) / (0.8 if C > C else G))))`

GA plan: cycle 64.9 s, J2 offset 32.3 s, greens J1 [21.05, 5.88, 12.05, 5.88], J2 [19.2, 9.74, 9.89, 6.03]
