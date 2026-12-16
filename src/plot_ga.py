"""Step 2 figures: GA convergence, evolved plan, and GA vs baseline on the fixed test scenarios."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from config import FIG_DIR, PHASES
from common import load_json


def main():
    ga, bl = load_json("step2_ga.json"), load_json("step1_baseline.json")
    log = ga["log"]
    fig, ax = plt.subplots(figsize=(7, 4))
    g = [r["gen"] for r in log]
    ax.plot(g, [r["best"] for r in log], "o-", label="best in population")
    ax.plot(g, [r["mean"] for r in log], "s--", label="population mean", alpha=0.7)
    ax.axhline(ga["baseline_train_fitness"], c="gray", ls=":", label="baseline plan")
    ax.set_yscale("log"); ax.set_xlabel("generation"); ax.set_ylabel("fitness (lower is better)")
    ax.set_title(f"GA convergence on training scenarios ({ga['evolution_simulations']} simulations)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "step2_ga_convergence.png", dpi=150); plt.close(fig)

    plan = ga["best_plan"]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    colors = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]
    rows = [("Baseline", {"J1": bl["baseline"]["greens_s"]}, 0.0, "J1"),
            ("GA J1", plan["greens"], 0.0, "J1"), ("GA J2", plan["greens"], plan["offset_s"], "J2")]
    for y, (lab, greens, off, j) in enumerate(rows):
        x = off
        for p, gr in enumerate(greens[j]):
            ax.barh(y, gr, left=x, color=colors[p], edgecolor="k", label=PHASES[p] if y == 0 else None)
            ax.barh(y, 5, left=x + gr, color="#d62728", alpha=0.5)
            x += gr + 5
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("time in cycle (s); red = yellow + all-red")
    ax.set_title(f"Signal plans (GA cycle {plan['cycle_s']:.0f} s, J2 offset {plan['offset_s']:.0f} s)")
    ax.legend(ncol=4, fontsize=8, loc="lower right"); fig.tight_layout()
    fig.savefig(FIG_DIR / "step2_ga_plan.png", dpi=150); plt.close(fig)

    names = list(bl["test"])
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (m, lab) in zip(axes, [("avg_wait_s", "Avg waiting time (s/veh)"),
                                   ("avg_travel_time_s", "Avg travel time (s)"),
                                   ("avg_queue_veh", "Avg queue (veh)")]):
        ax.bar(x - 0.2, [bl["test"][n][m] for n in names], 0.4, label="Fixed-time baseline", color="#7f7f7f")
        ax.bar(x + 0.2, [ga["test"][n][m] for n in names], 0.4, label="GA-optimised plan", color="#2ca02c")
        ax.set_xticks(x); ax.set_xticklabels([n.replace("test_", "") for n in names], rotation=30)
        ax.set_title(lab)
    axes[0].legend(); fig.suptitle("Test scenarios (never used by the GA)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step2_ga_vs_baseline.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
