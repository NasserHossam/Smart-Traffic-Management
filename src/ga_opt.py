"""Step 2: Genetic Algorithm that optimises the fixed-time signal plan of both junctions.

Chromosome (10 real genes):
  g[0]      cycle length C in [60, 140] s (shared by both junctions so they can be coordinated)
  g[1:5]    split weights of the 4 phases at J1, each in [0.05, 1]
  g[5:9]    split weights of the 4 phases at J2, each in [0.05, 1]
  g[9]      offset of J2 relative to J1, as a fraction of C, in [0, 1)
Decoding: greens = MIN_GREEN + (C - 4*(YELLOW+ALL_RED) - 4*MIN_GREEN) * w / sum(w), so every
plan is valid (min green respected, cycle exactly C) whatever the genes.

Fitness (minimised, averaged over the TRAIN scenarios only):
  f = avg_wait + 0.5 * avg_queue + 1000 * (1 - completion_rate)
"""
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from deap import base, creator, tools
from config import (TRAIN_SCENARIOS, VAL_SCENARIOS, TEST_SCENARIOS, MIN_GREEN, YELLOW, ALL_RED,
                    BASELINE_GREENS, SEED, RESULTS_DIR, set_seed)
from sim import FixedTime
from common import evaluate, mean_metrics, save_json, _run_one

POP, NGEN = 24, 20
CXPB, MUTPB, INDPB = 0.8, 0.3, 0.2
TOURN, ELITE = 3, 2
LOW = np.array([60] + [0.05] * 8 + [0.0])
HIGH = np.array([140] + [1.0] * 8 + [0.999])
ALPHA_Q, BETA_INCOMPLETE = 0.5, 1000.0
WORKERS = 6
LOST = 4 * (YELLOW + ALL_RED)


def decode(g):
    g = np.clip(np.asarray(g, float), LOW, HIGH)
    C = g[0]
    spare = C - LOST - 4 * MIN_GREEN
    greens = {}
    for j, w in (("J1", g[1:5]), ("J2", g[5:9])):
        greens[j] = [round(float(MIN_GREEN + spare * wi / w.sum()), 2) for wi in w]
    return {"cycle_s": float(C), "greens": greens, "offset_s": float(g[9] * C)}


def controller(g):
    d = decode(g)
    return FixedTime(d["greens"], d["offset_s"])


def fitness(res):
    m = mean_metrics(res)
    return m["avg_wait_s"] + ALPHA_Q * m["avg_queue_veh"] + BETA_INCOMPLETE * (1 - m["completion_rate"])


def baseline_genes():
    spare = 100 - LOST - 4 * MIN_GREEN
    w = [(b - MIN_GREEN) / spare for b in BASELINE_GREENS]
    return [100.0] + w + w + [0.0]


def main(ngen=NGEN, pop_size=POP, tag=""):
    set_seed(SEED)
    creator.create("FitMin", base.Fitness, weights=(-1.0,))
    creator.create("Ind", list, fitness=creator.FitMin)
    tb = base.Toolbox()
    tb.register("ind", lambda: creator.Ind([random.uniform(l, h) for l, h in zip(LOW, HIGH)]))
    tb.register("select", tools.selTournament, tournsize=TOURN)
    tb.register("mate", tools.cxBlend, alpha=0.3)
    sigma = list((HIGH - LOW) * 0.1)
    tb.register("mutate", tools.mutGaussian, mu=0.0, sigma=sigma, indpb=INDPB)
    clip = lambda ind: [ind.__setitem__(i, float(np.clip(v, LOW[i], HIGH[i]))) for i, v in enumerate(ind)]

    n_sims, log = 0, []
    names = [s[0] for s in TRAIN_SCENARIOS]
    ex = ProcessPoolExecutor(max_workers=WORKERS)

    def evaluate_pop(inds):
        nonlocal n_sims
        jobs = [(n, controller(ind)) for ind in inds for n in names]
        out = list(ex.map(_run_one, jobs))
        n_sims += len(jobs)
        for k, ind in enumerate(inds):
            ind.fitness.values = (fitness(out[k * len(names):(k + 1) * len(names)]),)

    t0 = time.perf_counter()
    pop = [tb.ind() for _ in range(pop_size - 1)] + [creator.Ind(baseline_genes())]
    evaluate_pop(pop)
    hof = tools.HallOfFame(5)
    hof.update(pop)
    for gen in range(ngen + 1):
        fits = [i.fitness.values[0] for i in pop]
        log.append({"gen": gen, "best": min(fits), "mean": float(np.mean(fits)), "hof": hof[0].fitness.values[0],
                    "sims": n_sims, "time_s": time.perf_counter() - t0})
        print(f"gen {gen:2d} best {min(fits):7.2f} mean {np.mean(fits):7.2f} hof {hof[0].fitness.values[0]:7.2f} "
              f"sims {n_sims} t {time.perf_counter() - t0:6.0f}s", flush=True)
        if gen == ngen:
            break
        elites = [tb.clone(i) for i in tools.selBest(pop, ELITE)]
        off = [tb.clone(i) for i in tb.select(pop, pop_size - ELITE)]
        for a, b in zip(off[::2], off[1::2]):
            if random.random() < CXPB:
                tb.mate(a, b); del a.fitness.values, b.fitness.values
        for m in off:
            if random.random() < MUTPB:
                tb.mutate(m); del m.fitness.values
        for m in off:
            clip(m)
        evaluate_pop([i for i in off if not i.fitness.valid])
        pop = elites + off
        hof.update(pop)
    evo_time = time.perf_counter() - t0
    ex.shutdown()

    # pick the final plan on the separate VALIDATION scenarios (top-5 of the hall of fame)
    val = [(fitness(evaluate(controller(h), VAL_SCENARIOS)), list(h)) for h in hof]
    n_sims += len(hof) * len(VAL_SCENARIOS)
    best_val, best = min(val, key=lambda v: v[0])
    test = evaluate(controller(best), TEST_SCENARIOS)
    out = {
        "settings": {"pop": pop_size, "generations": ngen, "cxpb": CXPB, "mutpb": MUTPB, "indpb": INDPB,
                     "tournament": TOURN, "elitism": ELITE, "crossover": "blend (alpha=0.3)",
                     "mutation": "gaussian, sigma=10% of gene range", "alpha_queue": ALPHA_Q,
                     "beta_incomplete": BETA_INCOMPLETE, "train": names, "seed": SEED},
        "best_genes": best, "best_plan": decode(best),
        "train_fitness_best": float(min(h.fitness.values[0] for h in hof)),
        "baseline_train_fitness": float(fitness(evaluate(controller(baseline_genes()), TRAIN_SCENARIOS))),
        "val_fitness_hof": [v[0] for v in val], "val_fitness_selected": best_val,
        "log": log,
        "evolution_simulations": n_sims - len(hof) * len(VAL_SCENARIOS),
        "validation_simulations": len(hof) * len(VAL_SCENARIOS),
        "evolution_time_s": evo_time,
        "test": {r["scenario"]: r for r in test}, "test_mean": mean_metrics(test),
    }
    save_json(out, f"step2_ga{tag}.json")
    print(json.dumps(out["best_plan"]), "\ntest mean", {k: round(v, 2) for k, v in out["test_mean"].items()})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        main(ngen=1, pop_size=6, tag="_smoke")
    else:
        main()
