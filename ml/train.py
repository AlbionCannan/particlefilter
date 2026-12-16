"""train.py: trains the reading-trust model and exports it to the robot code.

Usage:  python3 ml/train.py data/round1.csv [data/round2.csv ...]

What it does:
  1. Loads labelled readings made by gen_dataset.js (features + true label).
  2. Splits them BY DRIVE (80% train / 20% validation). Readings within one
     drive are near-duplicates, so splitting by reading would leak information
     and make the scores look better than they are.
  3. Fits logistic regression with Newton's method (written out in NumPy so
     every step is visible), with a small L2 penalty.
  4. Reports validation metrics against a "predict the average" baseline and,
     if scikit-learn is installed, against two non-linear models for reference.
  5. Folds feature standardization into the weights and writes the model to
     ml/trust_model.json, include/localization/trust_model.hpp and
     sim/trust_model.js, so the robot, the simulator and the tests all use the
     exact same numbers.
Only NumPy is required (pip3 install numpy).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["z", "absRes", "inRange", "wallDist", "streak", "jump", "others", "moved", "shortAbs", "shortStreak"]
DESCRIPTIONS = {
    "z": "signed disagreement with the estimate, in units of expected sensor noise",
    "absRes": "size of the disagreement in inches (capped at 24)",
    "inRange": "1 if the wall should be within sensor range from the estimate",
    "wallDist": "expected distance to the wall",
    "streak": "how many updates in a row this sensor has disagreed",
    "jump": "how much the disagreement changed since this sensor's last reading",
    "others": "fraction of the OTHER sensors disagreeing right now",
    "moved": "distance the robot moved since the last update",
    "shortAbs": "disagreement size, only when the reading is shorter than the wall",
    "shortStreak": "disagreement streak, only when the reading is shorter than the wall",
}


def load(paths):
    arrays = [np.loadtxt(p, delimiter=",", skiprows=1) for p in paths]
    data = np.vstack(arrays)
    return data[:, 0].astype(int), data[:, 1:-1], data[:, -1]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X, y, l2=1.0, iters=30):
    """Newton's method on the L2-penalized log loss. X already has a bias column."""
    w = np.zeros(X.shape[1])
    reg = np.full(X.shape[1], l2)
    reg[-1] = 0.0  # don't penalize the bias
    for _ in range(iters):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) + reg * w
        hess = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


def log_loss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(y, s):
    """Area under the ROC curve via the rank-sum formula (ties get average rank)."""
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def calibration(y, p, bins=5):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.sum():
            rows.append({"bin": f"{a:.1f}-{b:.1f}", "n": int(m.sum()),
                         "predicted": float(p[m].mean()), "actual": float(y[m].mean())})
    return rows


def metrics(y, p):
    return {"log_loss": log_loss(y, p), "auc": auc(y, p), "accuracy": float(np.mean((p >= 0.5) == y)),
            "brier": float(np.mean((p - y) ** 2))}


def main(paths):
    groups, X, y = load(paths)
    rng = np.random.default_rng(0)
    drives = np.unique(groups)
    val_drives = set(rng.choice(drives, size=max(1, len(drives) // 5), replace=False).tolist())
    is_val = np.array([g in val_drives for g in groups])
    Xtr, ytr, Xva, yva = X[~is_val], y[~is_val], X[is_val], y[is_val]
    print(f"data: {len(y):,} readings from {len(drives)} drives; "
          f"train {len(ytr):,} / validation {len(yva):,} (split by drive); {100 * y.mean():.1f}% junk/blocked")

    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std < 1e-12] = 1.0
    add_bias = lambda A: np.hstack([(A - mean) / std, np.ones((len(A), 1))])
    w = fit_logistic(add_bias(Xtr), ytr)
    p_va = sigmoid(add_bias(Xva) @ w)
    p_base = np.full_like(yva, ytr.mean())

    results = {"logistic": metrics(yva, p_va), "baseline_average": metrics(yva, p_base)}
    try:  # optional reference models, never exported
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.neural_network import MLPClassifier
        gb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
        results["gradient_boosting (reference)"] = metrics(yva, gb.predict_proba(Xva)[:, 1])
        sub = rng.choice(len(ytr), size=min(150_000, len(ytr)), replace=False)
        mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=60, random_state=0).fit((Xtr[sub] - mean) / std, ytr[sub])
        results["small_neural_net (reference)"] = metrics(yva, mlp.predict_proba((Xva - mean) / std)[:, 1])
    except ImportError:
        print("(scikit-learn not installed: skipping the reference models)")

    print("\nvalidation results (held-out drives):")
    print(f"  {'model':32s} {'log loss':>9s} {'AUC':>7s} {'accuracy':>9s} {'Brier':>7s}")
    for name, m in results.items():
        print(f"  {name:32s} {m['log_loss']:9.4f} {m['auc']:7.4f} {m['accuracy']:9.4f} {m['brier']:7.4f}")

    print("\ncalibration of the logistic model (does 'predicted 30%' mean 30%?):")
    cal = calibration(yva, p_va)
    for r in cal:
        print(f"  predicted {r['bin']}: n={r['n']:7d}  mean predicted {r['predicted']:.3f}  actual {r['actual']:.3f}")

    # Fold standardization into raw-feature weights: w_raw = w/std, b_raw = b - sum(w*mean/std)
    w_std, b_std = w[:-1], w[-1]
    w_raw = w_std / std
    b_raw = float(b_std - np.sum(w_std * mean / std))
    check = sigmoid(Xva @ w_raw + b_raw)
    assert np.max(np.abs(check - p_va)) < 1e-9, "exported weights don't reproduce the model"

    print("\nwhat the model learned (standardized weights: + means 'more likely junk'):")
    for name, ws in sorted(zip(FEATURES, w_std), key=lambda t: -abs(t[1])):
        print(f"  {ws:+7.3f}  {name:12s} {DESCRIPTIONS[name]}")

    model = {"features": FEATURES, "descriptions": DESCRIPTIONS, "weights": w_raw.tolist(), "bias": b_raw,
             "standardized_weights": w_std.tolist(), "trained_on": [str(p) for p in paths],
             "readings": int(len(y)), "drives": int(len(drives)), "validation": results, "calibration": cal}
    (ROOT / "ml" / "trust_model.json").write_text(json.dumps(model, indent=2))

    wlist = ", ".join(repr(float(v)) for v in w_raw)
    (ROOT / "include" / "localization" / "trust_model.hpp").write_text(f"""// trust_model.hpp: GENERATED by ml/train.py. Do not edit by hand; retrain instead.
// Logistic regression: probability that a distance reading is junk or blocked by
// a game object, from {len(FEATURES)} features computed in MCL::trustFeatures().
// Trained on {len(y):,} simulated readings from {len(drives)} drives.
// Validation (held-out drives): AUC {results['logistic']['auc']:.4f}, log loss {results['logistic']['log_loss']:.4f}.
#pragma once
#include <array>
#include <cmath>

namespace loc {{
namespace trust {{

constexpr int kNumFeatures = {len(FEATURES)};
constexpr std::array<double, kNumFeatures> kWeights = {{{wlist}}};
constexpr double kBias = {repr(b_raw)};

inline double junkProbability(const std::array<double, kNumFeatures>& x) {{
  double z = kBias;
  for (int i = 0; i < kNumFeatures; ++i) z += kWeights[i] * x[i];
  return 1.0 / (1.0 + std::exp(-z));
}}

}}  // namespace trust
}}  // namespace loc
""")
    (ROOT / "sim" / "trust_model.js").write_text(
        "// trust_model.js: GENERATED by ml/train.py. Do not edit by hand; retrain instead.\n"
        f"const TRUST_MODEL = {{ numFeatures: {len(FEATURES)}, weights: [{wlist}], bias: {repr(b_raw)} }};\n"
        'if (typeof module !== "undefined") module.exports = TRUST_MODEL;\n')
    print("\nwrote ml/trust_model.json, include/localization/trust_model.hpp, sim/trust_model.js")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main([Path(p) for p in sys.argv[1:]])
