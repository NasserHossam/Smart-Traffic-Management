# Intelligent Traffic Management and Traffic Light Optimization (Project C)

Signal control of a two-junction arterial corridor in the SUMO traffic simulator:
- a Genetic Algorithm (GA) optimises the fixed signal plan;
- Genetic Programming (GP) evolves an adaptive control rule;
- an ensemble of regressors predicts traffic volume and drives a predictive controller.

Seed 42, CPU only.

**Report:** [REPORT.md](REPORT.md) (also as Word: [REPORT.docx](REPORT.docx), rebuilt with `python tools/build_report_docx.py`).

| Mean over 6 fixed test scenarios | Avg wait (s/veh) | Avg travel time (s) | Avg queue (veh) |
|---|---|---|---|
| Fixed-time baseline | 57.8 | 131.7 | 50.0 |
| GA-optimised plan | 34.2 | 109.3 | 31.1 |
| **GP adaptive rule** | **28.7** | **99.1** | **26.6** |
| Ensemble-predictive (Webster) | 34.1 | 105.7 | 31.5 |

Traffic-volume prediction (next 5 min per approach, 3 unseen test runs): ensemble MAE 5.87 vs. best single model 6.01 and persistence 7.10.

## Setup
```
pip install -r requirements.txt
```
SUMO itself comes with the `eclipse-sumo` pip package (about 140 MB with `sumo-data`); no separate install or `SUMO_HOME` is needed.

## Run everything with one command
```
python src/run_all.py
```
This runs the 8 steps below in order (about 25 minutes) and stops at the first failure.
`python src/run_all.py --from 4` resumes from a step, `--list` shows the steps, `--report` also rebuilds REPORT.docx.
All seeds are fixed, so a full run reproduces the saved results (only wall-clock times vary with CPU load).

## Run step by step (from the `src` folder, in order)
| Command | Step | Approx. CPU time |
|---|---|---|
| `python baseline.py` | 1. Build network and all scenarios, evaluate the fixed-time baseline | 20 s |
| `python ga_opt.py` | 2. GA optimisation of cycle, splits and offset | 8 min |
| `python plot_ga.py` | 2. GA figures | seconds |
| `python gp_evolve.py` | 3. GP evolution of the adaptive rule | 10 min |
| `python plot_gp.py` | 3. GP figures + baseline/GA/GP comparison | 30 s |
| `python pred_data.py` | 4. Thirteen 4-hour detector runs | 1 min |
| `python ensemble.py` | 4. Train/evaluate the predictors and ensembles, save the deployable model | 2 min |
| `python final_report.py` | 5. Final comparison (incl. predictive controller), tables and figures | 1 min |

`ga_opt.py smoke` and `gp_evolve.py smoke` run a tiny version for testing.

## Layout
- `src/config.py` - shared settings: seeds, traffic loads, train/validation/test scenarios, signal timing limits
- `src/network.py` - corridor network (SUMO netconvert); `src/scenarios.py` - seeded demand -> route files
- `src/sim.py` - simulation loop, signal safety state machine, metrics, fixed-time controller
- `src/ga_opt.py`, `src/gp_rules.py` + `src/gp_evolve.py` - GA and GP
- `src/pred_data.py`, `src/ensemble.py`, `src/predictive.py` - prediction data, ensembles, predictive controller
- `results/` - JSON metrics, logs, `final_table.md`, `pred_data.npz`
- `figures/` - all plots
- `net/` - network files (route files are regenerated from the seeds)
- `models/` - trained predictor (not in git; rebuilt by `ensemble.py`)

Note: `src/config.py` makes `import pyarrow` behave as if pyarrow were not installed, because pyarrow clashes with libsumo's DLLs. See REPORT.md, Section 8.
