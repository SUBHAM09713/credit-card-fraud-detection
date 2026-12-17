"""How sure are we that one model beats another? Only 57 frauds in validation and 75 in test,
so PR-AUC moves a lot from sample to sample. Resample the transactions with replacement
and look at the spread of the difference. Run after src.evaluate (needs results/scores.npz)."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]


def paired_bootstrap(y, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        diffs.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean_diff": round(float(diffs.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "share_of_resamples_a_wins": round(float((diffs > 0).mean()), 3)}


def main():
    s = np.load(ROOT / "results" / "scores.npz")
    out = {}
    for split in ["val", "test"]:
        out[f"gbm_minus_logreg_balanced_{split}"] = paired_bootstrap(
            s[f"y_{split}"], s[f"gbm_{split}"], s[f"logreg_balanced_{split}"])
    (ROOT / "results" / "bootstrap.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
