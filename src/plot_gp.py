"""Step 3 figures: GP convergence, behaviour of the evolved rule, comparison on the test scenarios.
Also re-evaluates baseline and GA on the test set so all three share the same (new) safety metrics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import libsumo as traci
from config import FIG_DIR, TEST_SCENARIOS, BASELINE_GREENS, BASELINE_OFFSET, PHASES
from common import load_json, save_json, evaluate, mean_metrics, rou
from gp_rules import GPController, to_infix
from sim import FixedTime, run
import ga_opt


def timeline(ctrl, scen="test_high", t_from=600, t_to=900):
    """Phase shown at J1 and per-phase queues at J1, one sample per second."""
    from sim import Intersection  # noqa
    rows = []

    def rec(t):
        if t_from <= t < t_to:
            st = traci.trafficlight.getRedYellowGreenState("J1")
            links = traci.trafficlight.getControlledLinks("J1")
            green = {}
            for s, lk in zip(st, links):
                if s == "G":
                    lane = lk[0][0]
                    green[lane] = 1
            q = []
            lanes_by_phase = [[], [], [], []]
            for lk in links:
                lane = lk[0][0]
                arm = lane.split("_")[0]
                idx = int(lane.rsplit("_", 1)[1])
                p = (0 if arm in ("W", "J2") else 2) + (1 if idx == 2 else 0)
                if lane not in lanes_by_phase[p]:
                    lanes_by_phase[p].append(lane)
            q = [sum(traci.lane.getLastStepHaltingNumber(l) for l in ls) for ls in lanes_by_phase]
            gp_ = next((p for p in range(4) if any(l in green for l in lanes_by_phase[p])), -1)
            rows.append((t, gp_, *q))

    run(rou(scen), ctrl, record=rec)
    return np.array(rows)


def main():
    gpres, bl = load_json("step3_gp.json"), load_json("step1_baseline.json")
    ga = load_json("step2_ga.json")
    # common re-evaluation with the full metric set (same scenarios, deterministic)
    ctrls = {"Fixed-time baseline": FixedTime(BASELINE_GREENS, BASELINE_OFFSET),
             "GA-optimised plan": ga_opt.controller(ga["best_genes"]),
             "GP adaptive rule": GPController(gpres["best_program"])}
    res = {k: {r["scenario"]: r for r in evaluate(c, TEST_SCENARIOS)} for k, c in ctrls.items()}
    save_json({k: {"per_scenario": v, "mean": mean_metrics(list(v.values()))} for k, v in res.items()},
              "step3_comparison.json")

    log = gpres["log"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["gen"] for r in log], [r["best"] for r in log], "o-", label="best")
    ax.plot([r["gen"] for r in log], [r["median"] for r in log], "s--", alpha=0.7, label="median")
    ax.set_yscale("log"); ax.set_xlabel("generation"); ax.set_ylabel("fitness (lower is better)")
    ax2 = ax.twinx(); ax2.plot([r["gen"] for r in log], [r["mean_size"] for r in log], c="gray", lw=0.8)
    ax2.set_ylabel("mean program size (nodes)", color="gray")
    ax.set_title(f"GP convergence ({gpres['evolution_simulations']} simulations)"); ax.legend(loc="upper center")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step3_gp_convergence.png", dpi=150); plt.close(fig)

    names = [s[0] for s in TEST_SCENARIOS]
    x = np.arange(len(names)); colors = ["#7f7f7f", "#2ca02c", "#9467bd"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (m, lab) in zip(axes, [("avg_wait_s", "Avg waiting time (s/veh)"),
                                   ("avg_queue_veh", "Avg queue (veh)"), ("max_red_s", "Longest red (s)")]):
        for k, (name, r) in enumerate(res.items()):
            ax.bar(x + (k - 1) * 0.27, [r[n][m] for n in names], 0.27, label=name, color=colors[k])
        ax.set_xticks(x); ax.set_xticklabels([n.replace("test_", "") for n in names], rotation=30); ax.set_title(lab)
    axes[0].legend(fontsize=8); fig.suptitle("Test scenarios (very_high, asym and surge never seen in evolution)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step3_gp_vs_others.png", dpi=150); plt.close(fig)

    tl = timeline(GPController(gpres["best_program"]))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    pc = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]
    for p in range(4):
        m = tl[:, 1] == p
        a1.scatter(tl[m, 0], np.zeros(m.sum()) + p, c=pc[p], s=6, marker="s")
        a2.plot(tl[:, 0], tl[:, 2 + p], c=pc[p], label=PHASES[p])
    a1.set_yticks(range(4)); a1.set_yticklabels(PHASES, fontsize=8); a1.set_title("GP rule at J1 (test_high, 10-15 min): green phase")
    a2.set_ylabel("queue (veh)"); a2.set_xlabel("simulation time (s)"); a2.legend(fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(FIG_DIR / "step3_gp_timeline.png", dpi=150); plt.close(fig)

    for k, v in res.items():
        m = mean_metrics(list(v.values()))
        print(f"{k:22s} wait {m['avg_wait_s']:6.2f} travel {m['avg_travel_time_s']:6.1f} queue {m['avg_queue_veh']:5.1f} "
              f"switch {m['switches']:5.0f} meanG {m['mean_green_s']:5.1f} short {m['short_green_frac']:.2f} maxred {m['max_red_s']:5.0f}")
    for n in names:
        print(n, " ".join(f"{res[k][n]['avg_wait_s']:6.1f}" for k in res))
    print("rule:", to_infix(gpres["best_program"]))


if __name__ == "__main__":
    main()
