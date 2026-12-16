"""Step 1: build the network, generate all fixed scenarios, evaluate the fixed-time baseline."""
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from config import (FIG_DIR, TRAIN_SCENARIOS, VAL_SCENARIOS, TEST_SCENARIOS, BASELINE_GREENS,
                    BASELINE_OFFSET, LOADS, DEMAND_TIME, set_seed)
import network
import scenarios
from sim import FixedTime
from common import evaluate, mean_metrics, save_json


def draw_layout():
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, arms in network.ARMS.items():
        for nb in arms.values():
            (x1, y1), (x2, y2) = network.NODES[j], network.NODES[nb]
            ax.plot([x1, x2], [y1, y2], color="#888", lw=10, solid_capstyle="butt", zorder=1)
    for n, (x, y) in network.NODES.items():
        sig = n in network.ARMS
        ax.scatter(x, y, s=260 if sig else 80, c="#d62728" if sig else "#1f77b4", zorder=2)
        ax.annotate(n + (" (signal)" if sig else ""), (x, y), xytext=(8, 8), textcoords="offset points")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("Arterial corridor: 2 signalised junctions, 3 lanes per approach")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step1_layout.png", dpi=150); plt.close(fig)


def main():
    set_seed()
    network.build()
    counts = {}
    for sc in TRAIN_SCENARIOS + VAL_SCENARIOS + TEST_SCENARIOS:
        counts[sc[0]] = scenarios.generate(*sc)[1]
    draw_layout()
    ctrl = FixedTime(BASELINE_GREENS, BASELINE_OFFSET)
    t0 = time.perf_counter()
    test = evaluate(ctrl, TEST_SCENARIOS)
    trainval = evaluate(ctrl, TRAIN_SCENARIOS + VAL_SCENARIOS)
    wall = time.perf_counter() - t0
    out = {
        "baseline": {"greens_s": BASELINE_GREENS, "offset_s": BASELINE_OFFSET, "cycle_s": ctrl.cycle["J1"]},
        "loads_veh_per_h": LOADS, "demand_time_s": DEMAND_TIME,
        "scenario_vehicles": counts,
        "scenarios": {"train": TRAIN_SCENARIOS, "val": VAL_SCENARIOS, "test": TEST_SCENARIOS},
        "test": {r["scenario"]: r for r in test},
        "test_mean": mean_metrics(test),
        "trainval": {r["scenario"]: r for r in trainval},
        "simulations": len(test) + len(trainval), "wall_time_s": wall,
    }
    save_json(out, "step1_baseline.json")

    names = [r["scenario"].replace("test_", "") for r in test]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (m, lab) in zip(axes, [("avg_wait_s", "Avg waiting time (s/veh)"),
                                   ("avg_travel_time_s", "Avg travel time (s)"),
                                   ("avg_queue_veh", "Avg queue (veh, network)")]):
        ax.bar(names, [r[m] for r in test], color="#7f7f7f")
        ax.set_title(lab); ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Fixed-time baseline on the 6 test scenarios")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step1_baseline_metrics.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for r, n in zip(test, names):
        ax.plot(np.arange(len(r["queue_per_min"])), r["queue_per_min"], label=n)
    ax.axvline(DEMAND_TIME / 60, ls="--", c="k", lw=0.8)
    ax.set_xlabel("time (min)"); ax.set_ylabel("halting vehicles (network)")
    ax.set_title("Baseline queue over time (demand stops at the dashed line)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "step1_baseline_queue.png", dpi=150); plt.close(fig)

    print(f"{'scenario':16s} veh  wait  travel queue  thr/h  done  tp")
    for r in test:
        print(f"{r['scenario']:16s} {r['vehicles']:4d} {r['avg_wait_s']:5.1f} {r['avg_travel_time_s']:6.1f} "
              f"{r['avg_queue_veh']:5.1f} {r['throughput_vph']:6.0f} {r['completion_rate']:.3f} {r['teleports']}"
              f"  ({r['wall_time_s']:.1f}s)")
    print("mean", {k: round(v, 2) for k, v in out["test_mean"].items()}, f"wall {wall:.1f}s")


if __name__ == "__main__":
    main()
