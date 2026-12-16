"""Step 4 data: long (4-hour) SUMO runs with a realistic two-peak demand profile, logged by
virtual detectors on the 8 signal approaches (vehicles entering each approach, per minute).

Each run has its own seed: random peak times, peak heights, per-entry scaling and slow noise.
The signals run the GA-optimised fixed plan from Step 2. Runs are split by seed into
train / validation / test, so test periods are never seen in training or model selection.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from config import RESULTS_DIR, NET_DIR
import scenarios

HOURS = 4
DEMAND = HOURS * 3600
BASE = {"main": 800, "side": 400}  # veh/h per entry at multiplier 1
RUNS = {"train": list(range(201, 209)), "val": [209, 210], "test": [211, 212, 213]}
APPROACHES = ["W_J1", "J2_J1", "N1_J1", "S1_J1", "J1_J2", "E_J2", "N2_J2", "S2_J2"]
DATA_FILE = RESULTS_DIR / "pred_data.npz"


def make_profile(seed):
    """Demand multiplier m(src, t): morning-like and afternoon-like peaks + slow noise."""
    r = np.random.default_rng(seed + 10_000)
    h1, h2 = 60 * 60 + r.normal(0, 600), 180 * 60 + r.normal(0, 600)
    s1, s2 = r.uniform(1200, 1800), r.uniform(1200, 1800)
    a1, a2, amp = r.uniform(0.6, 0.85), r.uniform(0.45, 0.7), r.uniform(0.85, 1.1)
    ent = {e: r.uniform(0.8, 1.2) for e in scenarios.ENTRIES}
    knots = np.arange(0, DEMAND + 601, 600)  # smooth multiplicative noise (10-min knots)
    noise = {e: r.normal(0, 0.08, len(knots)) for e in scenarios.ENTRIES}
    tt = np.arange(DEMAND)
    table = {}
    for e in scenarios.ENTRIES:
        shape = 0.4 + a1 * np.exp(-0.5 * ((tt - h1) / s1) ** 2) + a2 * np.exp(-0.5 * ((tt - h2) / s2) ** 2)
        m = shape * amp * ent[e] * (1 + np.interp(tt, knots, noise[e]))
        table[e] = np.clip(m, 0.2, 1.4)
    return lambda src, t: table[src][t]


def simulate(seed):
    import libsumo as traci
    import sim, ga_opt
    from common import load_json
    ctrl = ga_opt.controller(load_json("step2_ga.json")["best_genes"])
    n_min = DEMAND // 60
    counts = np.zeros((n_min, len(APPROACHES)))
    queue = np.zeros((n_min, len(APPROACHES)))
    prev = {a: set() for a in APPROACHES}

    def rec(t):
        k = int(t - 1) // 60
        if k >= n_min:
            return
        for i, a in enumerate(APPROACHES):
            ids = set(traci.edge.getLastStepVehicleIDs(a))
            counts[k, i] += len(ids - prev[a])
            prev[a] = ids
            queue[k, i] += traci.edge.getLastStepHaltingNumber(a) / 60.0

    r = sim.run(NET_DIR / f"pred_{seed}.rou.xml", ctrl, max_time=DEMAND, record=rec)
    return seed, counts, queue, r["wall_time_s"]


def main():
    seeds = [s for v in RUNS.values() for s in v]
    for s in seeds:
        n = scenarios.generate(f"pred_{s}", None, None, s, demand_time=DEMAND,
                               rate_fn=make_profile(s), base_rates=BASE)[1]
        print("seed", s, n, "vehicles", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        out = list(ex.map(simulate, seeds))
    np.savez_compressed(DATA_FILE, seeds=np.array([o[0] for o in out]),
                        counts=np.stack([o[1] for o in out]), queue=np.stack([o[2] for o in out]),
                        approaches=np.array(APPROACHES))
    print("saved", DATA_FILE, "wall per run", [round(o[3]) for o in out])


if __name__ == "__main__":
    main()
