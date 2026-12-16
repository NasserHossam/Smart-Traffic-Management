"""Step 5: final comparison of all control methods on the SAME fixed test scenarios, plus the
prediction results of Step 4 on the same fixed test periods. Writes final_summary.json,
final_table.md and the step5_* figures."""
import time
import config  # noqa: F401  (must come first: import settings)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from config import (FIG_DIR, RESULTS_DIR, TEST_SCENARIOS, BASELINE_GREENS, BASELINE_OFFSET)
from common import evaluate, mean_metrics, load_json, save_json
from sim import FixedTime
from gp_rules import GPController, to_infix
from predictive import PredictiveController
import ga_opt

LABELS = ["Fixed-time baseline", "GA-optimised plan", "GP adaptive rule", "Ensemble-predictive (Webster)"]
COLORS = ["#7f7f7f", "#2ca02c", "#9467bd", "#d62728"]
LOADS = ["test_low", "test_medium", "test_high", "test_very_high"]
SHOW = [("avg_wait_s", "Avg waiting time (s/veh)"), ("avg_travel_time_s", "Avg travel time (s)"),
        ("avg_queue_veh", "Avg queue (veh, network)"), ("throughput_vph", "Throughput (veh/h)")]


def main():
    ga, gpj, s4, s1 = (load_json(f) for f in ("step2_ga.json", "step3_gp.json", "step4_ensemble.json",
                                               "step1_baseline.json"))
    plan = ga_opt.decode(ga["best_genes"])
    ctrls = dict(zip(LABELS, [FixedTime(BASELINE_GREENS, BASELINE_OFFSET), ga_opt.controller(ga["best_genes"]),
                              GPController(gpj["best_program"]), PredictiveController(plan["greens"])]))
    res, wall = {}, {}
    for k, c in ctrls.items():
        t0 = time.perf_counter()
        res[k] = {r["scenario"]: r for r in evaluate(c, TEST_SCENARIOS)}
        wall[k] = time.perf_counter() - t0
    names = [s[0] for s in TEST_SCENARIOS]

    cost = {
        LABELS[0]: {"design_simulations": 0, "design_time_s": 0.0, "note": "hand-set plan"},
        LABELS[1]: {"design_simulations": ga["evolution_simulations"] + ga["validation_simulations"],
                    "design_time_s": ga["evolution_time_s"], "note": "GA evolution + validation"},
        LABELS[2]: {"design_simulations": gpj["evolution_simulations"] + gpj["validation_simulations"],
                    "design_time_s": gpj["evolution_time_s"], "note": "GP evolution + validation"},
        LABELS[3]: {"design_simulations": 13, "design_time_s": s4["total_train_time_s"],
                    "note": "13 four-hour data runs (~20 s each) + model training; uses the GA plan for the first 5 min"},
    }
    for k in LABELS:
        cost[k]["mean_wall_per_test_sim_s"] = float(np.mean([r["wall_time_s"] for r in res[k].values()]))
    summary = {"control": {k: {"per_scenario": res[k], "mean": mean_metrics(list(res[k].values())),
                               "cost": cost[k]} for k in LABELS},
               "gp_rule": to_infix(gpj["best_program"]), "ga_plan": plan,
               "prediction_test": s4["test"], "prediction_peak_mae": s4["test_mae_peak_quartile"],
               "prediction_deployable_no_time": s4["deployable_mean_ensemble_no_time_test"]}
    save_json(summary, "final_summary.json")

    # ---------- Markdown tables
    md = ["# Final results - fixed test scenarios (never used for evolution or tuning)\n",
          "## Control: mean over the 6 test scenarios",
          "| Method | Avg wait (s/veh) | Avg travel time (s) | Avg queue (veh) | Max queue (veh) | Throughput (veh/h) | Completed | Switches | Mean green (s) | Greens < 8 s | Longest red (s) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in LABELS:
        m = summary["control"][k]["mean"]
        md.append(f"| {k} | {m['avg_wait_s']:.1f} | {m['avg_travel_time_s']:.1f} | {m['avg_queue_veh']:.1f} | "
                  f"{m['max_queue_veh']:.0f} | {m['throughput_vph']:.0f} | {100 * m['completion_rate']:.1f}% | "
                  f"{m['switches']:.0f} | {m['mean_green_s']:.1f} | {100 * m['short_green_frac']:.0f}% | {m['max_red_s']:.0f} |")
    md += ["\n## Average waiting time (s/veh) per test scenario",
           "| Scenario | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for n in names:
        v = [res[k][n]["avg_wait_s"] for k in LABELS]
        md.append(f"| {n.replace('test_', '')} | " + " | ".join(
            (f"**{x:.1f}**" if x == min(v) else f"{x:.1f}") for x in v) + " |")
    md += ["\n## Average travel time (s) per test scenario",
           "| Scenario | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for n in names:
        md.append(f"| {n.replace('test_', '')} | " + " | ".join(f"{res[k][n]['avg_travel_time_s']:.1f}" for k in LABELS) + " |")
    md += ["\n## Computational cost",
           "| Method | Design simulations | Design time (s) | Wall time per 30-min test run (s) | Notes |",
           "|---|---|---|---|---|"]
    for k in LABELS:
        c = cost[k]
        md.append(f"| {k} | {c['design_simulations']} | {c['design_time_s']:.0f} | {c['mean_wall_per_test_sim_s']:.1f} | {c['note']} |")
    md += ["\n## Prediction: vehicles entering each approach in the next 5 min (3 unseen 4-hour test runs)",
           "| Predictor | MAE | RMSE | R2 | MAE in peak quartile |", "|---|---|---|---|---|"]
    for k, v in s4["test"].items():
        md.append(f"| {k} | {v['MAE']:.2f} | {v['RMSE']:.2f} | {v['R2']:.3f} | {s4['test_mae_peak_quartile'][k]:.2f} |")
    dn = s4["deployable_mean_ensemble_no_time_test"]
    md.append(f"| Ensemble: mean, no time feature (used by the controller) | {dn['MAE']:.2f} | {dn['RMSE']:.2f} | {dn['R2']:.3f} | - |")
    md += [f"\nGP rule: `{to_infix(gpj['best_program'])}`",
           f"\nGA plan: cycle {plan['cycle_s']:.1f} s, J2 offset {plan['offset_s']:.1f} s, greens J1 {plan['greens']['J1']}, J2 {plan['greens']['J2']}"]
    (RESULTS_DIR / "final_table.md").write_text("\n".join(md) + "\n")

    # ---------- Figures
    x = np.arange(len(LOADS))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (m, lab) in zip(axes, SHOW):
        for k, c in zip(LABELS, COLORS):
            ax.plot(x, [res[k][n][m] for n in LOADS], "o-", c=c, label=k)
        ax.set_xticks(x); ax.set_xticklabels([n.replace("test_", "") for n in LOADS]); ax.set_title(lab)
        ax.set_xlabel("traffic load")
    axes[0].legend(fontsize=8)
    fig.suptitle("Control methods under increasing traffic load (fixed test scenarios)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step5_load_curves.png", dpi=150); plt.close(fig)

    xs = np.arange(len(names)); w = 0.2
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (m, lab) in zip(axes, [SHOW[0], SHOW[2], ("max_red_s", "Longest red (s)")]):
        for i, (k, c) in enumerate(zip(LABELS, COLORS)):
            ax.bar(xs + (i - 1.5) * w, [res[k][n][m] for n in names], w, color=c, label=k)
        ax.set_xticks(xs); ax.set_xticklabels([n.replace("test_", "") for n in names], rotation=30); ax.set_title(lab)
    axes[0].legend(fontsize=7)
    fig.suptitle("All 6 test scenarios (very_high, asym and surge were never used in evolution)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step5_all_scenarios.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for k, c in zip(LABELS, COLORS):
        r = res[k]["test_very_high"]["queue_per_min"]
        ax.plot(range(len(r)), r, c=c, label=k)
    ax.axvline(30, ls="--", c="k", lw=0.8); ax.set_xlabel("time (min)"); ax.set_ylabel("halting vehicles")
    ax.set_title("Network queue over time, test_very_high (unseen load)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "step5_queue_very_high.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, k in enumerate(LABELS[1:], 1):
        c = cost[k]
        ax.scatter(c["design_simulations"], summary["control"][k]["mean"]["avg_wait_s"], s=120, c=COLORS[i], label=k)
    ax.axhline(summary["control"][LABELS[0]]["mean"]["avg_wait_s"], c=COLORS[0], ls=":", label=LABELS[0])
    ax.set_xscale("log"); ax.set_xlabel("simulations needed to design the controller (log)")
    ax.set_ylabel("mean test waiting time (s/veh)"); ax.legend(fontsize=8); ax.set_title("Performance vs design cost")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step5_cost_vs_performance.png", dpi=150); plt.close(fig)

    print("\n".join(md))
    print({k: round(v, 1) for k, v in wall.items()})


if __name__ == "__main__":
    main()
