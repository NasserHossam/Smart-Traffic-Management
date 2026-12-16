"""Prediction-informed signal control (optional Part 4 integration).

Every 5 minutes the deployable ensemble (Step 4, mean of 5 models, no time-of-day feature)
predicts how many vehicles will enter each of the 8 approaches in the next 5 minutes, from the
same detector data it was trained on. The predicted flows are turned into a new signal plan for
each junction with Webster's method [Webster 1958]:
  y_p   = max over the phase's approaches of (predicted flow on its lanes) / saturation flow
  C     = (1.5 L + 5) / (1 - Y),   Y = sum of y_p,  L = lost time per cycle (4 x 5 s)
  g_p   = (C - L) * y_p / Y        (at least MIN_GREEN)
The split of each approach between through and left lanes is measured online (share of vehicles
on the left-turn lane). A new plan starts at the beginning of the next cycle. Until the first
prediction (t < 5 min) the GA plan from Step 2 is used.
"""
import numpy as np
import config  # noqa: F401  (first: disables pyarrow, see config.py)
import libsumo as traci
from config import ROOT, MIN_GREEN, YELLOW, ALL_RED
from pred_data import APPROACHES
from ensemble import feature_row, LAGS

MODEL_FILE = ROOT / "models" / "predictor_notime.joblib"
UPDATE_S = 300
SAT_FLOW = 1800.0          # veh/h per lane (standard design value)
LOST = 4 * (YELLOW + ALL_RED)
C_MIN, C_MAX, Y_MAX = 50.0, 120.0, 0.9
# approach index (in APPROACHES) for the w/e/n/s arm of each junction
ARM_IDX = {"J1": {"w": 0, "e": 1, "n": 2, "s": 3}, "J2": {"w": 4, "e": 5, "n": 6, "s": 7}}


class PredictiveController:
    def __init__(self, initial_greens, max_minutes=60):
        self.initial = {j: list(g) for j, g in initial_greens.items()}
        self.max_minutes = max_minutes
        self.log = []

    def __getstate__(self):
        return {"initial": self.initial, "max_minutes": self.max_minutes, "log": []}

    def _setup(self):
        import joblib
        self.models = joblib.load(MODEL_FILE)
        n = self.max_minutes
        self.counts = np.zeros((n, len(APPROACHES)))
        self.queue = np.zeros((n, len(APPROACHES)))
        self.prev = {a: set() for a in APPROACHES}
        self.left_veh = np.full(len(APPROACHES), 1.0)   # prior: 10 % left-turners
        self.all_veh = np.full(len(APPROACHES), 10.0)
        self.plan = {j: list(g) for j, g in self.initial.items()}
        self.pending = None

    # ---- called by sim.run every simulation step
    def on_step(self, t, inters):
        if not hasattr(self, "counts"):
            self._setup()
        k = int(t - 1) // 60
        if k >= self.max_minutes:
            return
        for i, a in enumerate(APPROACHES):
            ids = set(traci.edge.getLastStepVehicleIDs(a))
            self.counts[k, i] += len(ids - self.prev[a])
            self.prev[a] = ids
            self.queue[k, i] += traci.edge.getLastStepHaltingNumber(a) / 60.0
            self.left_veh[i] += traci.lane.getLastStepVehicleNumber(f"{a}_2")
            self.all_veh[i] += len(ids)
        if t % UPDATE_S == 0 and t > 0:
            self.pending = self._new_plan(int(t) // 60 - 1, t)

    def _new_plan(self, k, t):
        c, q = self.counts[:k + 1], self.queue[:k + 1]
        need = LAGS + 4
        if len(c) < need + 1:  # not enough history yet: pad with the mean of what was observed
            pad = need + 1 - len(c)
            c = np.vstack([np.repeat(c.mean(0, keepdims=True), pad, 0), c])
            q = np.vstack([np.repeat(q.mean(0, keepdims=True), pad, 0), q])
        kk = len(c) - 1
        X = np.array([feature_row(c, q, kk, i, use_time=False) for i in range(len(APPROACHES))])
        vol = np.clip(np.mean([m.predict(X) for m in self.models], axis=0), 0, None)  # veh / 5 min
        flow = vol * 12.0                                                          # veh / h
        left = self.left_veh / self.all_veh
        plan = {}
        for j, arms in ARM_IDX.items():
            th = lambda a: flow[arms[a]] * (1 - left[arms[a]]) / (2 * SAT_FLOW)
            lf = lambda a: flow[arms[a]] * left[arms[a]] / SAT_FLOW
            y = np.array([max(th("w"), th("e")), max(lf("w"), lf("e")),
                          max(th("n"), th("s")), max(lf("n"), lf("s"))])
            Y = min(max(y.sum(), 1e-3), Y_MAX)
            C = float(np.clip((1.5 * LOST + 5) / (1 - Y), C_MIN, C_MAX))
            g = np.maximum(MIN_GREEN, (C - LOST) * y / max(y.sum(), 1e-6))
            plan[j] = [round(float(x), 1) for x in g]
        self.log.append({"t": t, "pred_veh_5min": vol.round(1).tolist(), "plan": plan})
        return plan

    # ---- called every second for each junction while it is green
    def __call__(self, inter, obs, t):
        p = obs["phase"]
        if obs["green_time"] < self.plan[inter.id][p]:
            return None
        nxt = (p + 1) % 4
        if nxt == 0 and self.pending is not None:   # new cycle: adopt the latest plan
            self.plan[inter.id] = self.pending[inter.id]
        return nxt
