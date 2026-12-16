"""Helpers shared by all steps: scenario files, parallel evaluation, metric summaries."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from config import NET_DIR, RESULTS_DIR

METRICS = ["avg_wait_s", "avg_travel_time_s", "avg_queue_veh", "throughput_vph",
           "completion_rate", "max_queue_veh", "teleports", "switches",
           "short_green_frac", "mean_green_s", "max_red_s"]


def rou(name):
    return NET_DIR / f"{name}.rou.xml"


def _run_one(args):
    import sim
    name, controller, *kw = args
    r = sim.run(rou(name), controller, **(kw[0] if kw else {}))
    r["scenario"] = name
    return r


def evaluate(controller, scenarios, workers=None):
    """Run `controller` on every scenario (list of scenario tuples or names), in parallel.
    Each worker process owns its own libsumo instance."""
    names = [s[0] if isinstance(s, (tuple, list)) else s for s in scenarios]
    if workers == 1 or len(names) == 1:
        return [_run_one((n, controller)) for n in names]
    with ProcessPoolExecutor(max_workers=workers or min(len(names), 6)) as ex:
        return list(ex.map(_run_one, [(n, controller) for n in names]))


def mean_metrics(results):
    return {m: float(np.mean([r[m] for r in results])) for m in METRICS}


def save_json(obj, fname):
    with open(RESULTS_DIR / fname, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(fname):
    with open(RESULTS_DIR / fname) as f:
        return json.load(f)
