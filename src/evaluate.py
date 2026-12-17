"""Train on the oldest 60% of transactions, choose settings on the next 20%, test on the newest 20%.
Usage:  python -m src.evaluate"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

from src.costs import best_threshold, cost_curve, summary
from src.data import load, time_split, xy
from src.models import all_models

ROOT = Path(__file__).resolve().parent.parent
REVIEW_COST = 5.0


def recall_at_precision(y, s, p_min=0.9):
    p, r, _ = precision_recall_curve(y, s)
    ok = r[p >= p_min]
    return float(ok.max()) if len(ok) else 0.0


def main(df=None):
    df = load() if df is None else df
    tr, va, te = time_split(df)
    (xtr, ytr), (xva, yva), (xte, yte) = xy(tr), xy(va), xy(te)
    amt_va, amt_te = va["Amount"].to_numpy(), te["Amount"].to_numpy()
    info = {"transactions": len(df), "frauds": int(df["Class"].sum()), "fraud_rate": round(float(df["Class"].mean()), 5),
            "split": {k: {"n": len(d), "frauds": int(d["Class"].sum()), "hours": [round(d["Time"].min() / 3600, 1), round(d["Time"].max() / 3600, 1)]}
                      for k, d in [("train", tr), ("val", va), ("test", te)]}}
    print(info, flush=True)
    res, scores = {}, {}
    for name, make in all_models().items():
        m = make().fit(xtr, ytr)
        s_va, s_te = m.predict_proba(xva)[:, 1], m.predict_proba(xte)[:, 1]
        res[name] = {"val_pr_auc": round(average_precision_score(yva, s_va), 4),
                     "test_pr_auc": round(average_precision_score(yte, s_te), 4),
                     "test_roc_auc": round(roc_auc_score(yte, s_te), 4),
                     "test_recall_at_90pct_precision": round(recall_at_precision(yte, s_te), 4)}
        scores[name] = (s_va, s_te)
        print(name, res[name], flush=True)

    best = max(res, key=lambda k: res[k]["val_pr_auc"])
    s_va, s_te = scores[best]
    t_cost = best_threshold(yva, s_va, amt_va, REVIEW_COST)       # chosen on validation only
    decisions = {
        "no_model (no alerts)": summary(yte, np.zeros(len(yte)), amt_te, 1.0, REVIEW_COST),
        "default_threshold_0.5": summary(yte, s_te, amt_te, 0.5, REVIEW_COST),
        "cost_optimal_threshold (chosen on validation)": summary(yte, s_te, amt_te, t_cost, REVIEW_COST),
        "oracle_threshold (chosen on test, for reference only)": summary(yte, s_te, amt_te, best_threshold(yte, s_te, amt_te, REVIEW_COST), REVIEW_COST),
    }
    sensitivity = {}
    for rc in [1.0, 5.0, 20.0, 50.0]:
        t = best_threshold(yva, s_va, amt_va, rc)
        sensitivity[str(rc)] = summary(yte, s_te, amt_te, t, rc)

    # how optimistic would a random (non-time) split have been?
    x_all, y_all = xy(df)
    a_tr, a_te, b_tr, b_te = train_test_split(x_all, y_all, test_size=0.2, stratify=y_all, random_state=0)
    m = all_models()[best]().fit(a_tr, b_tr)
    random_split_ap = round(average_precision_score(b_te, m.predict_proba(a_te)[:, 1]), 4)

    out = {**info, "review_cost_per_alert": REVIEW_COST, "models": res, "best_by_validation": best,
           "decisions_on_test": decisions, "review_cost_sensitivity": sensitivity,
           "random_split_pr_auc_same_model": random_split_ap, "time_split_pr_auc": res[best]["test_pr_auc"]}
    r = ROOT / "results"; r.mkdir(exist_ok=True)
    (r / "metrics.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(r / "scores.npz", y_val=yva, y_test=yte, amount_val=amt_va, amount_test=amt_te,
                        **{f"{k}_val": v[0].astype(np.float64) for k, v in scores.items()},
                        **{f"{k}_test": v[1].astype(np.float64) for k, v in scores.items()})
    from src.plots import make_all
    make_all(ROOT)
    print(json.dumps(out, indent=2), flush=True)
    return out


if __name__ == "__main__":
    main()
