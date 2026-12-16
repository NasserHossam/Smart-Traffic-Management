# Intelligent Traffic Management and Traffic Light Optimization

**Individual Project — Project C: Intelligent Traffic Management**
Author: Nasser Hossam · December 2026

## Abstract

On six fixed test scenarios of a two-junction arterial corridor simulated in SUMO, an evolved Genetic Programming (GP) control rule cut the average waiting time per vehicle from 57.8 s (fixed-time baseline) to 28.7 s. A Genetic Algorithm (GA) that tuned the fixed signal plan reached 34.2 s.

The GA optimises the cycle length, the green splits of both junctions and the offset between them. Its plan (65 s cycle, 32 s offset) is the best controller on the medium and high loads it was tuned for. Because it cannot react to demand, it degrades under an unseen over-saturated load (72.8 s waiting).

The GP evolves a priority function evaluated every second from local detector data. The best rule simplifies to "keep the green while vehicles remain on its lanes; the longer the green and the longer the others have waited, the sooner to switch". It wins on four of the six test scenarios. On the unseen very-high load it needs 40.5 s, against 72.8 s for the GA plan.

An ensemble of five regression models predicts the number of vehicles entering each approach in the next 5 minutes. The mean, weighted and stacking ensembles all reach MAE 5.87 vehicles, better than every individual model (6.01–6.32) and than naive persistence (7.10). Fed into Webster's formula every 5 minutes, the predictions give an adaptive controller with 34.1 s average waiting time.

## 1. Introduction and objectives

Signalised junctions are the main source of delay in urban road networks. Many junctions still run fixed-time plans that are set once and rarely revised [11]. This project studies three machine-learning ways to do better, as required by the brief:

1. A traffic simulation, a fixed-time baseline, and fixed scenarios for every comparison.
2. A GA that optimises the signal timing parameters.
3. A GP that evolves adaptive control rules reacting to the current traffic.
4. An ensemble of regression models that predicts traffic volume, and a controller that uses the predictions.
5. A fair comparison of all methods on the same scenarios.

**Evaluation metrics.**

- **Average waiting time (s/vehicle):** total time vehicles are stopped (speed < 0.1 m/s), or unable to enter the network, divided by the number of vehicles. This is close to the control delay used for level of service in the Highway Capacity Manual [13], and it is the main metric.
- **Average travel time (s):** from scheduled departure to arrival. Unfinished trips are counted up to the end of the simulation.
- **Average and maximum queue (vehicles):** halting vehicles on all 24 approach lanes, sampled every second.
- **Throughput (veh/h):** completed trips divided by the time needed to serve them, plus the share of trips completed.
- **Safety and comfort:** number of phase switches, mean green length, share of greens shorter than 8 s, and longest red time of any phase.
- **Prediction:** MAE, RMSE and R², reported overall and for the busiest 25% of periods.
- **Cost:** simulations needed to design each controller, and wall-clock time.

## 2. Simulation environment, baseline and scenarios (Part 1)

The fixed-time baseline gives **57.8 s average waiting time and a 50-vehicle average queue** over the six test scenarios.

**Simulator choice.** SUMO 1.29 (Simulation of Urban MObility) [1], installed with pip (`eclipse-sumo`, `libsumo`, `traci`). It suits this project for four reasons:

- It is the standard open-source microscopic traffic simulator in research. Each vehicle follows the Krauss car-following model [9], with lane changing and realistic queue discharge.
- It installs with pip on Windows with Python 3.12 and needs no GPU.
- `libsumo` runs the simulation inside the Python process. A 30-minute scenario with 800–2,500 vehicles runs in 2–6 s on a laptop CPU, so a GA or GP can afford about a thousand simulations.
- Runs are fully reproducible: the same route file and SUMO seed give the same result. (Repeating the baseline inside the GA reproduced 57.76 s exactly.)

**Road layout.** A 600 m east–west arterial with two signalised junctions, J1 and J2, 300 m apart. Each junction has a north and a south cross street (300 m each). The speed limit is 50 km/h.

![Road layout](figures/step1_layout.png)
*Figure 1. The simulated corridor: 6 entry and exit roads, 2 signalised junctions.*

- **Lanes:** every approach has 3 lanes: lane 0 for right turns and through traffic, lane 1 for through traffic, and lane 2 for left turns only.
- **Phases:** 4 protected phases at each junction: east–west through (with right turns), east–west left, north–south through (with right turns) and north–south left.
- **Safety rules for every controller:** each change of green is followed by 3 s yellow and 2 s all-red, and no green may end before 5 s. A shared state machine applies these rules to all controllers (`src/sim.py`), so no method can produce an unsafe signal sequence.

**Traffic demand.** Vehicles arrive on each of the 6 entry roads as a seeded Poisson process.

- **Arterial entries:** 70% of vehicles drive through the corridor, and 30% are spread equally over the four cross streets.
- **Cross-street entries:** 60% go straight, 20% turn right and 20% turn left.
- **Duration:** demand runs for 30 minutes. The simulation then continues until the network is empty, at most 45 minutes in total.

**Traffic loads (vehicles per hour on each entry).**

| Load | Arterial entry | Cross-street entry |
| --- | --- | --- |
| low | 400 | 200 |
| medium | 700 | 350 |
| high | 1000 | 500 |
| very_high | 1250 | 600 |

The first demand levels I tried were too light: the baseline's waiting time changed only from 39 to 50 s between loads. I raised them so that "high" loads the baseline heavily and "very_high" over-saturates it.

**Fixed scenario sets.** A scenario is a load, a profile and a demand seed. The sets never share a seed:

| Set | Scenarios (seed) | Used for |
| --- | --- | --- |
| Train | medium (11), high (12) | GA and GP fitness only |
| Validation | medium (21), high (22) | Choosing the final GA plan and GP rule |
| Test | low (101), medium (102), high (103), very_high (104), asym (105), surge (106) | All comparisons |

`asym` is the high load with an eastbound-heavy arterial (eastbound ×1.3, westbound ×0.6). `surge` is the medium load ramping from 0.6× to 1.6× and back within the 30 minutes. **very_high, asym and surge are traffic conditions never used in evolution or tuning**: they test generalisation.

**Baseline.** A typical untuned fixed-time plan: 30 s through greens, 10 s left-turn greens, a 100 s cycle, and no offset between the junctions.

| Test scenario | Vehicles | Avg wait (s/veh) | Avg travel time (s) | Avg queue (veh) |
| --- | --- | --- | --- | --- |
| low | 802 | 42.1 | 111.7 | 17.4 |
| medium | 1,426 | 46.0 | 116.0 | 33.7 |
| high | 1,965 | 53.1 | 126.0 | 51.4 |
| very_high | 2,479 | 98.1 | 184.7 | 106.3 |
| asym | 1,915 | 61.7 | 136.2 | 55.3 |
| surge | 1,554 | 45.5 | 115.7 | 36.1 |
| **mean** | | **57.8** | **131.7** | **50.0** |

All trips complete and no vehicle is teleported by SUMO's deadlock removal. Even at low load the long 100 s cycle makes vehicles wait 42 s on average; at very_high the queue keeps growing until demand stops.

![Baseline queue over time](figures/step1_baseline_queue.png)
*Figure 2. Baseline network queue per minute; demand stops at 30 min.*

## 3. Genetic Algorithm for signal timing (Part 2)

The GA plan lowered the mean test waiting time **from 57.8 to 34.2 s (−41%)** and was better than the baseline on all six test scenarios. It cost 816 simulations (408 fitness evaluations) and 7.5 minutes.

GAs have been used to time traffic signals since the early 1990s [14]. The GA here is implemented with DEAP [3].

**Chromosome.** Ten real-valued genes:

| Gene | Range | Meaning |
| --- | --- | --- |
| g0 | [60, 140] s | Cycle length C, shared by both junctions so they can be coordinated |
| g1–g4 | [0.05, 1] | Split weights of the 4 phases at J1 |
| g5–g8 | [0.05, 1] | Split weights of the 4 phases at J2 |
| g9 | [0, 1) | Offset of J2 relative to J1, as a fraction of C |

The genes are decoded so that every chromosome is a valid plan. With lost time L = 4 × (3 + 2) = 20 s and minimum green 5 s:

$$g_p = 5 + (C - L - 4 \cdot 5)\,\frac{w_p}{\sum_q w_q}$$

The cycle is therefore exactly C and no green is shorter than 5 s, so no simulations are wasted on invalid plans.

**Fitness (minimised).** Averaged over the two training scenarios:

$$f = \overline{W} + 0.5\,\overline{Q} + 1000\,(1 - \rho)$$

- W̄ is the average waiting time per vehicle, the delay drivers experience.
- Q̄ is the average queue. It penalises long queues that could spill back into the upstream junction, which W̄ alone does not capture.
- ρ is the share of trips completed. Its very large weight rejects any plan that leaves vehicles in the network, so throughput is protected.

**Operators and settings.**

| Component | Choice | Justification |
| --- | --- | --- |
| Initialisation | 23 random plans + the baseline plan | The GA can only improve on the baseline |
| Selection | Tournament (k = 3) + 2 elites | Moderate pressure keeps diversity; elitism never loses the best plan |
| Crossover | Blend crossover BLX-α (α = 0.3) [12], probability 0.8 | Suited to real genes: children lie between, or slightly beyond, their parents |
| Mutation | Gaussian, σ = 10% of each gene's range, per gene with probability 0.2, then clipped | Small local changes that stay inside the valid ranges |
| Budget | Population 24, 20 generations | About 7.5 min on 6 CPU cores |
| Final choice | Best of the 5 hall-of-fame plans on the 2 validation scenarios | Avoids picking a plan that overfits the 2 training seeds |

**Cost.** 408 fitness evaluations = 816 simulations in 451 s, with 6 parallel worker processes (about 0.55 s of wall time per simulation), plus 10 validation simulations. The best training fitness fell from 67.5 (the baseline) to 33.3. It was still improving slowly at generation 20, so a longer run could gain a little more.

![GA convergence](figures/step2_ga_convergence.png)
*Figure 3. Best and mean fitness per generation (log scale); dotted line = baseline plan.*

**Evolved plan.** Cycle 64.9 s. J1 greens are 21.1 / 5.9 / 12.1 / 5.9 s (EW through, EW left, NS through, NS left); J2 greens are 19.2 / 9.7 / 9.9 / 6.0 s. The offset of J2 is 32.3 s.

The GA found three classic traffic-engineering ideas by itself:

- A shorter cycle: less time is lost waiting for the next green.
- More green for the busier arterial through movement.
- An offset close to half a cycle, which lines up J2's green with platoons leaving J1 (300 m at 50 km/h takes about 22 s, plus queue discharge).

![GA plan](figures/step2_ga_plan.png)
*Figure 4. Baseline plan versus the GA plan at both junctions (red = yellow + all-red).*

| Test scenario | Baseline wait (s) | GA wait (s) | Baseline queue (veh) | GA queue (veh) |
| --- | --- | --- | --- | --- |
| low | 42.1 | 22.1 | 17.4 | 9.3 |
| medium | 46.0 | 21.8 | 33.7 | 16.0 |
| high | 53.1 | 27.9 | 51.4 | 28.1 |
| very_high | 98.1 | 72.8 | 106.3 | 78.9 |
| asym | 61.7 | 36.6 | 55.3 | 34.7 |
| surge | 45.5 | 24.2 | 36.1 | 19.4 |

## 4. Genetic Programming for adaptive control (Part 3)

The best evolved rule reached **28.7 s mean test waiting time**, 16% lower than the GA plan. It was best on four of the six test scenarios, including all three conditions never seen in evolution.

GP [5] evolves programs, here traffic-control rules, as expression trees (implemented with DEAP [3]).

**How a rule controls the lights.** The evolved program is a *priority function*. Every second, once the current green has lasted at least 5 s, it is evaluated for each of the 4 phases of a junction. The light switches to the phase with the highest priority if that phase is not the current one; otherwise the green continues. The same program runs at both junctions, using only that junction's own detector data. Rules are therefore acyclic: a phase can be skipped or repeated, which a fixed plan cannot do. The safety state machine still inserts yellow and all-red and enforces the 5 s minimum green.

**Traffic information (terminals), measured for each phase p on the lanes it serves.**

| Terminal | Meaning |
| --- | --- |
| Q | Queue: halting vehicles |
| N | Vehicles on the lanes (moving or stopped) |
| W | Accumulated waiting time of those vehicles / 10 s |
| T | Time since p was last green / 10 s (0 for the current phase) |
| G | Elapsed green time of the current phase / 10 s (same for every p) |
| C | 1 if p is the current phase, else 0 |
| K | Ephemeral random constant in [−2, 2] |

**Functions (7).** `add`, `sub`, `mul`, protected `div` (returns 1 when the divisor is near 0), `max`, `min`, and the 4-input conditional `if_gt(a, b, c, d)` = c if a > b else d. The conditional lets a rule behave differently, for example, for the current phase or when queues are long. All functions are vectorised over the 4 phases, so a rule costs microseconds per decision.

**Fitness (minimised).** Averaged over the two training scenarios:

$$f = \overline{W} + 0.5\,\overline{Q} + 1000\,(1-\rho) + 60\,s_{short} + 0.2\,\max(0, R_{max} - 120) + 0.02\,|tree|$$

- The first three terms reward efficient flow, exactly as in the GA.
- s_short is the share of greens shorter than 8 s. It penalises rapid switching, which wastes 5 s of yellow and all-red each time, confuses drivers and makes platoons stop and start.
- R_max is the longest time any phase waited for a green. Reds over 2 minutes are penalised, because starved movements lead drivers to run red lights.
- |tree| is the program size, a small parsimony term against bloat.
- During evolution only, a run is stopped as soon as the network holds more than 300 halting vehicles (gridlock). That individual receives the large incompletion penalty, which keeps hopeless rules (for example "never switch") cheap to reject.

**Operators and settings.** Population 40, 20 generations. Ramped half-and-half initialisation (depth 1–4); tournament selection (k = 3) with 2 elites; one-point subtree crossover (probability 0.7); uniform subtree mutation (probability 0.25); maximum tree height 8. Identical programs are simulated only once (a cache). The final rule was chosen from the 5 hall-of-fame programs on the validation scenarios.

**Cost.** 527 unique programs = 1,054 simulations in 572 s, plus 10 validation simulations.

**Design iteration.** The first run used a short-green weight of 20 and 15 generations. Its rule, `W + (T if T > W/max(−0.6, N) else G + N)`, already reached 32.2 s mean test waiting time. However, 77% of its greens were shorter than 8 s, with a mean green of only 7.6 s: it switched almost constantly. Tripling the weight to 60 (and allowing 20 generations) gave the final rule. It is both calmer (mean green 11.1 s) and more efficient (28.7 s waiting). The first run is kept as `results/step3_gp_v1.json`.

![GP convergence](figures/step3_gp_convergence.png)
*Figure 5. GP best and median fitness (log scale) and mean program size per generation.*

**The best program, printed readably:**

```
((N * C) + (((Q / C) * T) / ((-1.5 * -0.8) / (0.8 if C > C else G))))
```

It simplifies exactly. `C > C` is always false, so the last bracket is G. For a red phase, C = 0, so the protected division Q/C returns 1 and the queue drops out. For the current phase, T = 0, so the second term vanishes. The rule is therefore:

```
priority(current phase) = N_current
priority(red phase p)   = T_p * G / 1.2
```

I checked that the simplified program gives identical results (31.752 s and 40.534 s on test_high and test_very_high).

**How it works.**

- The current green keeps going while vehicles are still on its lanes: N is its "reason to stay".
- The bar for staying grows with the age of the current green (G) and with how long the other phases have been red (T). The light switches once T_p·G/1.2 exceeds N_current.
- The next green goes to the phase that has been red longest. The rule is therefore a round-robin with demand-dependent green lengths: long greens for busy through movements, short greens when only a few vehicles are left. It acts much like a vehicle-actuated "gap-out" controller.
- Two weaknesses follow from it. The rule does not look at queues on red phases (GP exploited the protected division to drop them). It can also serve an empty left-turn phase for the 5 s minimum, which explains the remaining short greens (51%).

![GP timeline](figures/step3_gp_timeline.png)
*Figure 6. The GP rule at J1 in test_high: greens adapt to the queues (through greens about 10–40 s, left greens 5–10 s).*

**Test results.** The rule is tested on the six test scenarios. very_high, asym and surge were never used in evolution.

| Test scenario | Baseline | GA plan | GP rule |
| --- | --- | --- | --- |
| low | 42.1 | 22.1 | **18.9** |
| medium | 46.0 | **21.8** | 24.0 |
| high | 53.1 | **27.9** | 31.8 |
| very_high (unseen) | 98.1 | 72.8 | **40.5** |
| asym (unseen) | 61.7 | 36.6 | **33.1** |
| surge (unseen) | 45.5 | 24.2 | **24.0** |

*Average waiting time (s/vehicle).*

## 5. Ensemble learning for traffic prediction (Part 4)

All three ensembles reached **MAE 5.87 vehicles per 5 minutes** on unseen test periods. That is better than the best individual model (6.01) and 17% better than naive persistence (7.10).

**Data.** Fixed 30-minute scenarios are too short to learn from, so I generated 13 four-hour SUMO runs (`src/pred_data.py`). Each run has a morning-like and an afternoon-like peak, with random peak times (±10 min), peak heights, per-entry scaling (0.8–1.2) and slow multiplicative noise. Virtual detectors count the vehicles entering each of the 8 signal approaches every minute and record the average queue. The signals run the GA plan. Each run took 12–22 s.

| Runs (seed) | Use | Samples |
| --- | --- | --- |
| 201–208 | Training | 14,144 |
| 209–210 | Validation (ensemble weights) | 3,536 |
| 211–213 | Fixed test periods | 5,304 |

**Target and features.** For approach i at minute t, the target is the number of vehicles entering i during minutes t+1 … t+5 (a regression target averaging 36.6 vehicles). The features use only data up to minute t:

- the last 10 one-minute counts, and their 5- and 10-minute sums;
- the current queue and the 5-minute mean queue;
- the network-wide count over the last 5 minutes;
- the position in the 4-hour run;
- a one-hot code for the approach.

**Models.** Five diverse regressors from scikit-learn [4]:

| Model | Settings | Why it adds diversity |
| --- | --- | --- |
| Ridge regression | α = 1, standardised inputs | Linear trend extrapolation |
| k-nearest neighbours | k = 15, distance-weighted | Local, instance-based |
| Random forest [7] | 200 trees, min leaf 5 | Bagged trees, low variance |
| Gradient boosting [8] | Histogram GB, 300 iterations, rate 0.05 | Boosted trees, low bias |
| MLP | 64–32 hidden units, early stopping | Smooth non-linear fit |

**Combination strategies.** The task is regression, so "voting" becomes averaging:

- **Mean:** the simple average of the 5 models, the regression counterpart of unweighted voting.
- **Weighted:** an average weighted by 1/MAE on the validation runs.
- **Stacking [6]:** a linear meta-model with non-negative weights, trained on out-of-fold predictions of the training runs. A 4-fold GroupKFold by run means no run is predicted by a model that saw it.

Reference predictors: **persistence** (the next 5 minutes repeat the last 5) and the **historical average** for that approach and minute over the training runs.

**Results on the fixed test periods (3 unseen 4-hour runs, 5,304 predictions).**

| Predictor | MAE | RMSE | R² | MAE, busiest 25% |
| --- | --- | --- | --- | --- |
| Persistence (naive) | 7.10 | 9.23 | 0.753 | 9.80 |
| Historical average | 8.90 | 11.53 | 0.614 | 12.53 |
| Ridge | 6.29 | 8.17 | 0.806 | 8.47 |
| k-nearest neighbours | 6.32 | 8.31 | 0.800 | 9.08 |
| Random forest | 6.18 | 8.24 | 0.803 | 8.82 |
| Gradient boosting | 6.02 | 8.02 | 0.813 | 8.47 |
| MLP | 6.01 | 7.93 | 0.817 | 8.52 |
| **Ensemble: mean** | **5.87** | 7.74 | **0.826** | 8.21 |
| **Ensemble: weighted** | **5.87** | **7.73** | **0.826** | 8.21 |
| **Ensemble: stacking** | **5.87** | 7.74 | **0.826** | **8.17** |

MAE is in vehicles per 5 minutes. MAE is the main metric because it reads directly as "vehicles off per approach". RMSE weights large misses more heavily, which matters at peaks.

![Prediction errors](figures/step4_ensemble_errors.png)
*Figure 7. Test MAE and RMSE: references (grey), individual models (blue), ensembles (red).*

**What the ensemble adds.**

- **Accuracy:** every ensemble beats every individual model on MAE, RMSE and R², and at peak periods.
- **Stability:** the best individual model changes from run to run (MLP on runs 211 and 213, gradient boosting on run 212). The ensemble is always close to the best, so no model has to be chosen in advance.
- **Weights:** stacking puts most weight on the MLP (0.35), gradient boosting (0.23), random forest (0.21) and ridge (0.21), and almost none on k-nearest neighbours (0.02). The validation-weighted average is close to uniform (0.19–0.21), which is why the three ensembles score alike.
- **Remaining error:** most of it is arrival randomness. For Poisson arrivals with a mean of 36.6, even a perfect predictor of the expected value would have an MAE of about 4.8.

![Prediction time series](figures/step4_prediction_timeseries.png)
*Figure 8. True and predicted 5-minute volumes on approach W→J1 in a test run: persistence lags behind every change; the ensemble anticipates the peaks.*

**How the predictions support traffic management.**

1. **Proactive green splits:** predicted 5-minute volumes per approach give the expected flow of each phase, so green time can be set for the traffic that is about to arrive rather than the traffic that has passed.
2. **Plan switching:** a predicted rise across several approaches can trigger a peak plan (for example the GA plan) before queues build.
3. **Congestion warnings:** a predicted flow close to an approach's capacity (about 1,800 veh/h per lane × its green share) warns of spillback early enough for operators or route guidance to react.

**Integration: an ensemble-predictive controller.** I implemented option 1 (`src/predictive.py`). Every 5 minutes the mean ensemble predicts the next-5-minute volume of all 8 approaches. Webster's method [2] then sets the plan of each junction:

$$y_p = \frac{\max_{a \in p} \hat{q}_{a,p}}{s \cdot n_{lanes}}, \quad C = \frac{1.5L + 5}{1 - Y}, \quad g_p = (C - L)\frac{y_p}{Y}$$

- q̂_{a,p} is the predicted flow of approach a on the lanes of phase p. The through/left split is the share of vehicles on the left-turn lane, measured online.
- s = 1,800 veh/h per lane, Y = Σ y_p (capped at 0.9), C is limited to 50–120 s, and every g_p is at least 5 s.
- A new plan starts at the beginning of the next cycle. The GA plan is used until the first prediction at 5 minutes.
- The 30-minute test scenarios have no "time of day", so this controller uses a version of the mean ensemble trained without the time feature. Its MAE is 6.24 instead of 5.87.

Its results are compared with the other controllers in Section 6.

## 6. Performance evaluation (Part 5)

All controllers were evaluated on the **same six test scenarios** (identical vehicles, departure times and routes, SUMO seed 7). All predictors were evaluated on the **same three test runs**.

**Control: mean over the 6 test scenarios.**

| Method | Avg wait (s/veh) | Avg travel time (s) | Avg queue (veh) | Max queue (veh) | Throughput (veh/h) | Mean green (s) | Greens < 8 s | Longest red (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed-time baseline | 57.8 | 131.7 | 50.0 | 115 | 2,952 | 20.0 | 0% | 84 |
| GA-optimised plan | 34.2 | 109.3 | 31.1 | 69 | 3,004 | 11.2 | 38% | 53 |
| **GP adaptive rule** | **28.7** | **99.1** | **26.6** | **62** | **3,109** | 11.1 | 51% | 72 |
| Ensemble-predictive (Webster) | 34.1 | 105.7 | 31.5 | 72 | 3,099 | 11.8 | 38% | 64 |

Every method completed 100% of trips with no teleports. Throughput is completed trips per hour of simulated time until the network was empty: a higher value means the same demand was cleared sooner.

**Average waiting time (s/vehicle) per test scenario.**

| Scenario | Baseline | GA | GP | Predictive |
| --- | --- | --- | --- | --- |
| low | 42.1 | 22.1 | **18.9** | 20.8 |
| medium | 46.0 | **21.8** | 24.0 | 29.2 |
| high | 53.1 | **27.9** | 31.8 | 38.4 |
| very_high (unseen) | 98.1 | 72.8 | **40.5** | 48.9 |
| asym (unseen) | 61.7 | 36.6 | **33.1** | 35.5 |
| surge (unseen) | 45.5 | 24.2 | **24.0** | 31.8 |

**Average travel time (s) per test scenario.**

| Scenario | Baseline | GA | GP | Predictive |
| --- | --- | --- | --- | --- |
| low | 111.7 | 92.7 | **88.2** | 90.4 |
| medium | 116.0 | **91.9** | 93.0 | 99.3 |
| high | 126.0 | **100.8** | 103.2 | 111.1 |
| very_high (unseen) | 184.7 | 164.2 | **113.0** | 124.2 |
| asym (unseen) | 136.2 | 111.2 | **103.5** | 107.2 |
| surge (unseen) | 115.7 | 94.9 | **93.7** | 102.2 |

![Load curves](figures/step5_load_curves.png)
*Figure 9. Waiting time, travel time, queue and throughput as the traffic load increases.*

![Queue at very high load](figures/step5_queue_very_high.png)
*Figure 10. Network queue over time at the unseen very_high load. The fixed plans' queues keep growing; the adaptive controllers hold them at 50–75 vehicles.*

![All scenarios](figures/step5_all_scenarios.png)
*Figure 11. Waiting time, queue and longest red on all six test scenarios.*

**Computational cost.**

| Method | Simulations to design | Design time | Wall time per 30-min test run | Notes |
| --- | --- | --- | --- | --- |
| Fixed-time baseline | 0 | 0 | 2.8 s | Hand-set plan |
| GA-optimised plan | 826 | 7.5 min | 2.4 s | 408 fitness evaluations + 10 validation runs |
| GP adaptive rule | 1,064 | 9.5 min | 2.7 s | 527 programs + 10 validation runs |
| Ensemble-predictive | 13 (4-hour runs) | 72 s training | 5.5 s | Data runs take about 20 s each; prediction adds the overhead |

Wall times are with 6 parallel simulations on a shared 8-thread laptop CPU, so they are approximate. At run time all controllers are cheap: a GP decision is microseconds, and an ensemble prediction for 8 approaches takes milliseconds every 5 minutes.

![Cost vs performance](figures/step5_cost_vs_performance.png)
*Figure 12. Mean test waiting time against the number of simulations needed to design each controller.*

**Prediction.** On the same test runs, the ensembles (MAE 5.87, RMSE 7.73–7.74) beat all five individual models (MAE 6.01–6.32) and both references (Section 5).

## 7. Discussion and limitations

**Optimised fixed plan versus adaptive rule.** The GA plan is hard to beat under the conditions it was tuned for: on medium and high load it is 2–4 s better than the GP. A good fixed plan with coordination (the offset) is very efficient when demand is stable. Its weakness is that it cannot react. At very_high load its queues grow without limit (Figure 10), while the GP rule reallocates green time every second and keeps them bounded. The GP rule generalised well to all three unseen conditions, which is the main argument for adaptive control.

**Safety trade-off.** The adaptive GP rule uses more short greens (51% under 8 s, mostly 5–7 s left-turn greens) and a longer maximum red (72 s) than the GA plan (38%, 53 s). All greens still respect the hard 5 s minimum, and all transitions include yellow and all-red. The design iteration shows that the penalty weight directly shapes this behaviour: with weight 20 the rule switched almost every 7 s. A deployment would raise the minimum green for through phases (typically 10 s or more) and could add a maximum-red constraint.

**Prediction-based control.** The predictive Webster controller adapts too: it is second-best on very_high and asym. On the stable loads it trails the GA plan. Three reasons:

- It has no offset coordination.
- Webster's formula uses textbook saturation flows that differ from SUMO's actual discharge.
- The deployable predictor is somewhat weaker than the full ensemble, because it has no time-of-day feature.

Combining the two (GA-style offsets with predicted splits), or using the predictions as extra GP terminals, are natural next steps.

**Limitations.**

- **Small network:** two junctions with synthetic demand. Results show relative performance under controlled conditions, not values for a real city. Real demand, pedestrians and buses would change the absolute numbers.
- **Few training scenarios:** GA and GP fitness uses only 2 training scenarios to keep runs to minutes, so both may be tuned to those seeds. The separate validation and test seeds limit, but do not remove, this risk.
- **One run each:** each GA and GP configuration was run once (seed 42). Repeated runs with different seeds would give the variance of the evolutionary results.
- **Simulator data:** the prediction data comes from the simulator, not real detectors. A public dataset would test the models on real traffic patterns.
- **Ties:** the GP rule is sensitive to exact ties between priorities. Rewriting the constant −1.5 × −0.8 as 1.2 changes the result slightly (29.1 instead of 31.8 s on test_high), because floating-point rounding changes tie-breaking.
- **Simple baselines:** no comparison with more advanced adaptive controllers, such as max-pressure control [10] or reinforcement learning [11].

## 8. Reproducibility

- **Seeds:** global seed 42 (GA, GP and model training); SUMO seed 7; fixed demand seeds per scenario (Section 2).
- **Determinism:** route files are regenerated identically from the seeds, so every controller sees exactly the same vehicles.
- **Settings:** all shared settings (loads, scenario sets, signal timing limits) live in `src/config.py`. The GA and GP settings are at the top of `src/ga_opt.py` and `src/gp_evolve.py`, and every result JSON also stores the settings used.
- **pyarrow note:** `libsumo` 1.29 is built against an older Apache Arrow than the installed `pyarrow`. If both load in one process, the second fails to import. `src/config.py`, which every script imports first, therefore makes `import pyarrow` behave as if it were not installed. Nothing in the project needs pyarrow.

| Script | Step | Output |
| --- | --- | --- |
| `src/baseline.py` | Build network and scenarios; evaluate the baseline | `net/`, `results/step1_baseline.json`, `figures/step1_*` |
| `src/ga_opt.py`, `src/plot_ga.py` | GA optimisation | `results/step2_ga.json`, `figures/step2_*` |
| `src/gp_evolve.py`, `src/plot_gp.py` | GP evolution, comparison and rule timeline | `results/step3_gp.json`, `results/step3_comparison.json`, `figures/step3_*` |
| `src/pred_data.py` | 13 four-hour detector runs | `results/pred_data.npz` |
| `src/ensemble.py` | Models, ensembles, deployable predictor | `results/step4_ensemble.json`, `models/`, `figures/step4_*` |
| `src/final_report.py` | Final comparison incl. predictive controller | `results/final_table.md`, `results/final_summary.json`, `figures/step5_*` |

Libraries: SUMO/libsumo 1.29.0 [1], DEAP 1.4 [3], scikit-learn 1.8.0 [4], NumPy 2.4.4 [15], Matplotlib 3.10.9 [16], python-docx 1.2.0. All runs used a CPU-only Windows 10 laptop with Python 3.12. See `README.md` for setup and the order to run the scripts.

## 9. Conclusion

Machine learning improved every part of this signal-control problem. A GA tuned the fixed plan of two coordinated junctions and cut average waiting time by 41% at a cost of about 800 simulations. GP went further: it discovered a compact, readable actuated-style rule that cut waiting time by 50% and stayed robust under traffic it had never seen, including an over-saturated load where the optimised fixed plan broke down. An ensemble of five regressors predicted 5-minute approach volumes more accurately than any single model. Used inside Webster's formula, the predictions turned a fixed plan into an adaptive one.

The comparison also shows the trade-offs. Optimised fixed plans remain excellent for stable demand. Adaptive rules need explicit safety terms to avoid rapid switching. Prediction pays off most when combined with good coordination.

## References

1. P. A. Lopez et al. Microscopic traffic simulation using SUMO. IEEE International Conference on Intelligent Transportation Systems (ITSC), 2018. [doi:10.1109/ITSC.2018.8569938](https://doi.org/10.1109/ITSC.2018.8569938) — software: [eclipse.dev/sumo](https://eclipse.dev/sumo/)
2. F. V. Webster. Traffic Signal Settings. Road Research Technical Paper No. 39, HMSO, London, 1958.
3. F.-A. Fortin, F.-M. De Rainville, M.-A. Gardner, M. Parizeau, C. Gagné. DEAP: evolutionary algorithms made easy. Journal of Machine Learning Research 13(70):2171–2175, 2012. [jmlr.org](https://jmlr.org/papers/v13/fortin12a.html)
4. F. Pedregosa et al. Scikit-learn: machine learning in Python. Journal of Machine Learning Research 12:2825–2830, 2011. [jmlr.org](https://jmlr.org/papers/v12/pedregosa11a.html)
5. J. R. Koza. Genetic Programming: On the Programming of Computers by Means of Natural Selection. MIT Press, 1992.
6. D. H. Wolpert. Stacked generalization. Neural Networks 5(2):241–259, 1992.
7. L. Breiman. Random forests. Machine Learning 45:5–32, 2001.
8. J. H. Friedman. Greedy function approximation: a gradient boosting machine. Annals of Statistics 29(5):1189–1232, 2001.
9. S. Krauß. Microscopic Modeling of Traffic Flow: Investigation of Collision Free Vehicle Dynamics. PhD thesis, University of Cologne / DLR, 1998.
10. P. Varaiya. Max pressure control of a network of signalized intersections. Transportation Research Part C 36:177–195, 2013.
11. H. Wei, G. Zheng, V. Gayah, Z. Li. A survey on traffic signal control methods. 2019. [arXiv:1904.08117](https://arxiv.org/abs/1904.08117)
12. L. J. Eshelman, J. D. Schaffer. Real-coded genetic algorithms and interval-schemata. Foundations of Genetic Algorithms 2, Morgan Kaufmann, 1993.
13. Transportation Research Board. Highway Capacity Manual, 6th edition. Washington, DC, 2016.
14. M. B. Foy, R. F. Benekohal, D. E. Goldberg. Signal timing determination using genetic algorithms. Transportation Research Record 1365, 1992.
15. C. R. Harris et al. Array programming with NumPy. Nature 585:357–362, 2020.
16. J. D. Hunter. Matplotlib: a 2D graphics environment. Computing in Science & Engineering 9(3):90–95, 2007.
