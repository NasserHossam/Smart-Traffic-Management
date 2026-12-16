"""Step 4: ensemble learning to predict traffic volume.

Task: for each signal approach, predict the number of vehicles that will ENTER it in the next
5 minutes, from what the detectors saw up to now (regression).
Data: Step 4 SUMO runs (pred_data.py), split by run seed: 8 train, 2 validation, 3 test runs.

Individual models: Ridge regression, k-nearest neighbours, random forest, histogram gradient
boosting, MLP. Ensembles (regression versions of voting and stacking):
  - mean      : simple average of the 5 models (= unweighted voting for regression)
  - weighted  : average weighted by 1/MAE on the validation runs
  - stacking  : non-negative linear meta-model trained on out-of-fold predictions
                (GroupKFold by run, so no run leaks into its own meta-features)
Reference predictors: persistence (last 5 min repeats) and historical time-of-day average.
"""
import os
import time
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import SEED, FIG_DIR, ROOT, set_seed
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
from pred_data import DATA_FILE, RUNS, APPROACHES
from common import save_json

LAGS, HORIZON = 10, 5


def feature_row(counts, queue, t, i, n_min=240, use_time=True):
    """Features for approach i at minute t, using only data up to minute t (also used online)."""
    lag = counts[t - LAGS + 1:t + 1, i][::-1]                        # c(t), c(t-1), ...
    total = counts[t - 4:t + 1].sum()
    f = list(lag) + [lag[:5].sum(), lag.sum(),                       # last 5 / 10 min
                     queue[t, i], queue[t - 4:t + 1, i].mean(),
                     total / 10]                                     # network activity
    if use_time:
        f.append(t / n_min)                                          # position in the 4-h day
    return f + list(np.eye(counts.shape[1])[i])


def features(counts, queue, use_time=True):
    """counts/queue: (minutes, approaches) of ONE run -> X, y, meta (t, approach)."""
    n_min, n_app = counts.shape
    X, y, meta = [], [], []
    for t in range(LAGS + 5 - 1, n_min - HORIZON):
        for i in range(n_app):
            X.append(feature_row(counts, queue, t, i, n_min, use_time))
            y.append(counts[t + 1:t + 1 + HORIZON, i].sum()); meta.append((t, i))
    return np.array(X), np.array(y), np.array(meta)


def train_deployable(d, seed_idx):
    """Mean-ensemble WITHOUT the time-of-day feature, for the online controller (the 30-min test
    scenarios have no 'time of day'). Trained on the train runs only; scored on the test runs."""
    import joblib
    def stack(split):
        parts = [features(d["counts"][seed_idx[s]], d["queue"][seed_idx[s]], use_time=False) for s in RUNS[split]]
        return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    (Xtr, ytr), (Xte, yte) = stack("train"), stack("test")
    ms = [m.fit(Xtr, ytr) for m in models().values()]
    p = np.mean([m.predict(Xte) for m in ms], axis=0)
    joblib.dump(ms, MODEL_DIR / "predictor_notime.joblib")
    return scores(yte, np.clip(p, 0, None))


def models():
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15, weights="distance")),
        "RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=4, random_state=SEED),
        "GradBoost": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED),
        "MLP": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True,
                                                           random_state=SEED)),
    }


def scores(y, p):
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def main():
    set_seed()
    d = np.load(DATA_FILE)
    seed_idx = {int(s): k for k, s in enumerate(d["seeds"])}
    sets = {}
    for split, seeds in RUNS.items():
        parts = [features(d["counts"][seed_idx[s]], d["queue"][seed_idx[s]]) + (np.full(1, s),) for s in seeds]
        X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
        meta = np.vstack([p[2] for p in parts])
        g = np.concatenate([np.full(len(p[1]), p[3][0]) for p in parts])
        sets[split] = (X, y, meta, g)
    Xtr, ytr, mtr, gtr = sets["train"]
    print({k: v[0].shape for k, v in sets.items()})

    # reference predictors
    def persistence(X):
        return X[:, LAGS] * HORIZON / 5     # sum of the last 5 minutes
    hist = {}
    for (t, i), yy in zip(mtr, ytr):
        hist.setdefault((t, i), []).append(yy)
    hist = {k: np.mean(v) for k, v in hist.items()}
    histavg = lambda meta: np.array([hist.get((t, i), ytr.mean()) for t, i in meta])

    t0 = time.perf_counter()
    base, timing = models(), {}
    oof = np.zeros((len(ytr), len(base)))
    for k, (name, m) in enumerate(base.items()):       # out-of-fold predictions for stacking
        for tr, va in GroupKFold(n_splits=4).split(Xtr, ytr, gtr):
            mm = models()[name].fit(Xtr[tr], ytr[tr])
            oof[va, k] = mm.predict(Xtr[va])
    for name, m in base.items():
        s = time.perf_counter(); m.fit(Xtr, ytr); timing[name] = time.perf_counter() - s
    meta_model = LinearRegression(positive=True).fit(oof, ytr)
    train_time = time.perf_counter() - t0

    def predict_all(X, meta):
        P = np.column_stack([m.predict(X) for m in base.values()])
        return P

    Pval = predict_all(sets["val"][0], sets["val"][2])
    val_mae = np.array([mean_absolute_error(sets["val"][1], Pval[:, k]) for k in range(len(base))])
    w = (1 / val_mae) / (1 / val_mae).sum()

    res = {}
    for split in ("val", "test"):
        X, y, meta, g = sets[split]
        P = Pval if split == "val" else predict_all(X, meta)
        preds = {"Persistence (naive)": persistence(X), "Historical average": histavg(meta)}
        preds.update({n: P[:, k] for k, n in enumerate(base)})
        preds["Ensemble: mean"] = P.mean(1)
        preds["Ensemble: weighted"] = P @ w
        preds["Ensemble: stacking"] = meta_model.predict(P)
        res[split] = {n: scores(y, np.clip(p, 0, None)) for n, p in preds.items()}
        if split == "test":
            test_preds, ytest, mtest, gtest = preds, y, meta, g
            per_run = {n: {int(s): scores(y[g == s], p[g == s])["MAE"] for s in np.unique(g)} for n, p in preds.items()}
            # peak periods = minutes where the true volume is in the top 25 %
            hi = y >= np.quantile(y, 0.75)
            peak = {n: scores(y[hi], p[hi])["MAE"] for n, p in preds.items()}
            per_app = {n: {APPROACHES[i]: scores(y[meta[:, 1] == i], p[meta[:, 1] == i])["MAE"]
                           for i in range(len(APPROACHES))} for n, p in preds.items()}

    out = {"task": f"vehicles entering each approach in the next {HORIZON} min", "lags_min": LAGS,
           "runs": RUNS, "n_samples": {k: int(len(v[1])) for k, v in sets.items()},
           "target_mean_test": float(ytest.mean()),
           "weights_weighted_avg": dict(zip(base, map(float, w))),
           "stacking_coefficients": dict(zip(base, map(float, meta_model.coef_))),
           "stacking_intercept": float(meta_model.intercept_),
           "fit_time_s": timing, "total_train_time_s": train_time,
           "val": res["val"], "test": res["test"], "test_mae_per_run": per_run,
           "test_mae_peak_quartile": peak, "test_mae_per_approach": per_app}
    out["deployable_mean_ensemble_no_time_test"] = train_deployable(d, seed_idx)
    print("deployable (no time feature) test", out["deployable_mean_ensemble_no_time_test"])
    save_json(out, "step4_ensemble.json")

    # ---- figures
    names = list(res["test"])
    cols = ["#bbbbbb", "#999999"] + ["#1f77b4"] * 5 + ["#d62728"] * 3
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, m in zip(axes, ["MAE", "RMSE"]):
        v = [res["test"][n][m] for n in names]
        ax.bar(range(len(names)), v, color=cols)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel(f"{m} (vehicles / 5 min)"); ax.set_ylim(min(v) * 0.8, max(v) * 1.05)
        ax.set_title(f"Test {m} (3 unseen 4-hour runs)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "step4_ensemble_errors.png", dpi=150); plt.close(fig)

    s0, app = RUNS["test"][0], 0
    sel = (gtest == s0) & (mtest[:, 1] == app)
    tt = (mtest[sel, 0] + 1) / 60
    best_single = min(base, key=lambda n: res["val"][n]["MAE"])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(tt, ytest[sel], c="k", lw=1.2, label="true")
    ax.plot(tt, test_preds["Persistence (naive)"][sel], c="#999", lw=0.8, label="persistence")
    ax.plot(tt, test_preds[best_single][sel], c="#1f77b4", lw=0.9, label=f"best single ({best_single})")
    ax.plot(tt, test_preds["Ensemble: stacking"][sel], c="#d62728", lw=1.0, label="stacking ensemble")
    ax.set_xlabel("time (h)"); ax.set_ylabel("vehicles in next 5 min")
    ax.set_title(f"Approach {APPROACHES[app]}, test run {s0}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "step4_prediction_timeseries.png", dpi=150); plt.close(fig)

    print(f"{'model':22s}  val MAE  test MAE  test RMSE  test R2  peak MAE")
    for n in names:
        print(f"{n:22s} {res['val'][n]['MAE']:8.3f} {res['test'][n]['MAE']:9.3f} {res['test'][n]['RMSE']:10.3f} "
              f"{res['test'][n]['R2']:8.3f} {peak[n]:9.3f}")
    print("weights", {k: round(v, 3) for k, v in out["weights_weighted_avg"].items()})
    print("stack coef", {k: round(v, 3) for k, v in out["stacking_coefficients"].items()}, round(out["stacking_intercept"], 3))
    print("train time", round(train_time, 1), "s; mean target", round(out["target_mean_test"], 2))


if __name__ == "__main__":
    main()
