"""Step 3: Genetic Programming evolves an adaptive traffic-light rule (see gp_rules.py).

Fitness (minimised, averaged over the TRAIN scenarios only):
  f = avg_wait + 0.5*avg_queue + 1000*(1 - completion)        (efficiency, as in the GA)
      + 60 * short_green_fraction                              (rapid switching: greens < 8 s)
      + 0.2 * max(0, max_red - 120)                            (starvation: a phase red > 2 min)
      + 0.02 * program_size                                    (parsimony, against bloat)
"""
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from deap import base, creator, tools, gp
from config import TRAIN_SCENARIOS, VAL_SCENARIOS, TEST_SCENARIOS, SEED, set_seed
from gp_rules import PSET, GPController, to_infix, TERMINALS
from common import evaluate, mean_metrics, save_json, _run_one

POP, NGEN = 40, 20
CXPB, MUTPB = 0.7, 0.25
TOURN, ELITE, MAX_HEIGHT = 3, 2, 8
W_SHORT, W_RED, RED_LIMIT, W_SIZE = 60.0, 0.2, 120.0, 0.02
ABORT_QUEUE = 300  # gridlock cut-off during evolution only
WORKERS = 6


def fitness(res, size):
    m = mean_metrics(res)
    return (m["avg_wait_s"] + 0.5 * m["avg_queue_veh"] + 1000 * (1 - m["completion_rate"])
            + W_SHORT * m["short_green_frac"] + W_RED * max(0.0, m["max_red_s"] - RED_LIMIT)
            + W_SIZE * size)


def main(ngen=NGEN, pop_size=POP, tag=""):
    set_seed(SEED)
    creator.create("FitMin", base.Fitness, weights=(-1.0,))
    creator.create("Tree", gp.PrimitiveTree, fitness=creator.FitMin)
    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=PSET, min_=1, max_=4)
    tb.register("ind", tools.initIterate, creator.Tree, tb.expr)
    tb.register("select", tools.selTournament, tournsize=TOURN)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=3)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=PSET)
    lim = gp.staticLimit(key=operator_height, max_value=MAX_HEIGHT)
    tb.decorate("mate", lim); tb.decorate("mutate", lim)

    names = [s[0] for s in TRAIN_SCENARIOS]
    ex = ProcessPoolExecutor(max_workers=WORKERS)
    n_sims, log, cache = 0, [], {}

    def evaluate_pop(inds):
        nonlocal n_sims
        todo = [i for i in inds if str(i) not in cache]
        uniq = list({str(i): i for i in todo}.values())
        jobs = [(n, GPController(str(i)), {"abort_queue": ABORT_QUEUE}) for i in uniq for n in names]
        out = list(ex.map(_run_one, jobs))
        n_sims += len(jobs)
        for k, ind in enumerate(uniq):
            cache[str(ind)] = fitness(out[k * len(names):(k + 1) * len(names)], len(ind))
        for ind in inds:
            ind.fitness.values = (cache[str(ind)],)

    t0 = time.perf_counter()
    pop = [tb.ind() for _ in range(pop_size)]
    evaluate_pop(pop)
    hof = tools.HallOfFame(5)
    hof.update(pop)
    for gen in range(ngen + 1):
        fits = np.array([i.fitness.values[0] for i in pop])
        log.append({"gen": gen, "best": float(fits.min()), "median": float(np.median(fits)),
                    "mean_size": float(np.mean([len(i) for i in pop])), "sims": n_sims,
                    "time_s": time.perf_counter() - t0})
        print(f"gen {gen:2d} best {fits.min():8.2f} median {np.median(fits):9.2f} size {log[-1]['mean_size']:5.1f} "
              f"sims {n_sims} t {time.perf_counter() - t0:5.0f}s | {to_infix(hof[0])}", flush=True)
        if gen == ngen:
            break
        elites = [tb.clone(i) for i in tools.selBest(pop, ELITE)]
        off = [tb.clone(i) for i in tb.select(pop, pop_size - ELITE)]
        for a, b in zip(off[::2], off[1::2]):
            if random.random() < CXPB:
                tb.mate(a, b); del a.fitness.values, b.fitness.values
        for i, m in enumerate(off):
            if random.random() < MUTPB:
                off[i], = tb.mutate(m); del off[i].fitness.values
        evaluate_pop([i for i in off if not i.fitness.valid])
        pop = elites + off
        hof.update(pop)
    evo_time = time.perf_counter() - t0
    ex.shutdown()

    # choose the final rule on the VALIDATION scenarios, then test once on the TEST scenarios
    val = []
    for h in hof:
        r = evaluate(GPController(str(h)), VAL_SCENARIOS)
        val.append((fitness(r, len(h)), str(h)))
    best_val, best = min(val)
    test = evaluate(GPController(best), TEST_SCENARIOS)
    out = {
        "settings": {"pop": pop_size, "generations": ngen, "cxpb": CXPB, "mutpb": MUTPB, "tournament": TOURN,
                     "elitism": ELITE, "max_height": MAX_HEIGHT, "init": "ramped half-and-half, depth 1-4",
                     "crossover": "one-point subtree", "mutation": "uniform subtree (full, depth 0-3)",
                     "functions": ["add", "sub", "mul", "div (protected)", "max", "min", "if_gt (4-ary)"],
                     "terminals": TERMINALS, "ephemeral_constant": "uniform(-2, 2), 1 decimal",
                     "fitness_weights": {"queue": 0.5, "incomplete": 1000, "short_green": W_SHORT,
                                         "max_red_over_120s": W_RED, "size": W_SIZE},
                     "abort_queue_during_evolution": ABORT_QUEUE, "train": names, "seed": SEED},
        "best_program": best, "best_program_infix": to_infix(best), "best_size": len(gp.PrimitiveTree.from_string(best, PSET)),
        "val_fitness_hof": [v[0] for v in val], "val_programs_hof": [to_infix(v[1]) for v in val],
        "val_fitness_selected": best_val, "log": log,
        "evolution_simulations": n_sims, "validation_simulations": len(hof) * len(VAL_SCENARIOS),
        "evolution_time_s": evo_time,
        "test": {r["scenario"]: r for r in test}, "test_mean": mean_metrics(test),
    }
    save_json(out, f"step3_gp{tag}.json")
    print("BEST:", to_infix(best))
    print("test mean", {k: round(v, 2) for k, v in out["test_mean"].items()})


def operator_height(ind):
    return ind.height


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        main(ngen=1, pop_size=8, tag="_smoke")
    else:
        main()
