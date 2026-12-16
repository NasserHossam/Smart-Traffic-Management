"""Shared settings for every experiment (fixed for reproducibility)."""
import sys
# libsumo is built against an older Apache Arrow than the installed pyarrow; if both DLL sets load
# in one process, whichever comes second fails. Nothing here needs pyarrow (scikit-learn imports it
# only optionally), so block it for this project's processes.


class _BlockPyarrow:
    """Import hook: `import pyarrow` behaves as if pyarrow were not installed."""
    def find_spec(self, name, path=None, target=None):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ModuleNotFoundError("pyarrow disabled in this project (DLL clash with libsumo)", name=name)
        return None


if not any(isinstance(f, _BlockPyarrow) for f in sys.meta_path):
    sys.meta_path.insert(0, _BlockPyarrow())
from pathlib import Path
import random
import numpy as np

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
NET_DIR = ROOT / "net"            # SUMO network + generated route files
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# ---------------- Simulation ----------------
STEP = 1.0             # s, simulation step = control step
DEMAND_TIME = 1800     # s, vehicles are generated during the first 30 min
MAX_TIME = 2700        # s, hard stop (15 min to let the network drain)
YELLOW = 3             # s
ALL_RED = 2            # s
MIN_GREEN = 5          # s, safety floor enforced for every controller
TLS_IDS = ["J1", "J2"]
# Four protected phases per intersection
PHASES = ["EW_through", "EW_left", "NS_through", "NS_left"]

# ---------------- Baseline (fixed time) ----------------
# Untuned equal-split plan: 30 s through, 10 s protected left, 100 s cycle, no offset
BASELINE_GREENS = [30, 10, 30, 10]
BASELINE_OFFSET = 0

# ---------------- Traffic loads (veh/h per entry arm) ----------------
# main = each arterial entry (W, E); side = each cross-street entry (N1, S1, N2, S2)
LOADS = {
    "low":       {"main": 400, "side": 200},
    "medium":    {"main": 700, "side": 350},
    "high":      {"main": 1000, "side": 500},
    "very_high": {"main": 1250, "side": 600},   # over-saturates the baseline (test only)
}

# Scenario = (name, load, profile, demand seed). Profiles: "flat", "asym" (eastbound-heavy
# arterial), "surge" (demand ramps up to a peak in the middle of the 30 min window).
# Evolution/tuning scenarios (GA + GP fitness) - never used for testing.
TRAIN_SCENARIOS = [
    ("train_medium", "medium", "flat", 11),
    ("train_high", "high", "flat", 12),
]
# Validation scenarios (pick the final GA/GP solution, tune settings) - not used for testing.
VAL_SCENARIOS = [
    ("val_medium", "medium", "flat", 21),
    ("val_high", "high", "flat", 22),
]
# FIXED test scenarios used for ALL comparisons (distinct demand seeds; "very_high", "asym"
# and "surge" are traffic conditions never seen during evolution).
TEST_SCENARIOS = [
    ("test_low", "low", "flat", 101),
    ("test_medium", "medium", "flat", 102),
    ("test_high", "high", "flat", 103),
    ("test_very_high", "very_high", "flat", 104),
    ("test_asym", "high", "asym", 105),
    ("test_surge", "medium", "surge", 106),
]
SUMO_SEED = 7  # driver-behaviour randomness inside SUMO, same for every run


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)


for d in (NET_DIR, RESULTS_DIR, FIG_DIR):
    d.mkdir(exist_ok=True)
