import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from src.costs import cost_curve

LABELS = {"logreg": "Logistic regression", "logreg_balanced": "Logistic regression, balanced",
          "gbm": "Gradient boosting", "gbm_balanced": "Gradient boosting, balanced"}


def make_all(root):
    m = json.loads((root / "results" / "metrics.json").read_text())
    s = np.load(root / "results" / "scores.npz")
    a = root / "assets"; a.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.3), dpi=120)
    for k in LABELS:
        p, r, _ = precision_recall_curve(s["y_test"], s[f"{k}_test"])
        ax.plot(r, p, label=f"{LABELS[k]} (PR-AUC {m['models'][k]['test_pr_auc']:.2f})")
    ax.axhline(s["y_test"].mean(), color="k", ls=":", lw=1, label="random guessing")
    ax.set(xlabel="recall (share of frauds caught)", ylabel="precision (share of alerts that are fraud)",
           title="Precision vs recall on the newest 20% of transactions", xlim=(0, 1), ylim=(0, 1.02))
    ax.title.set_fontsize(10); ax.legend(fontsize=7, frameon=False, loc="lower left"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(a / "precision_recall.png"); plt.close(fig)

    best = m["best_by_validation"]
    t, c = cost_curve(s["y_val"], s[f"{best}_val"], s["amount_val"], m["review_cost_per_alert"])
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=120)
    alerts = [(s[f"{best}_val"] >= x).sum() for x in t]
    ax.plot(alerts, c, color="#b2182b")
    i = int(np.argmin(c)); ax.scatter([alerts[i]], [c[i]], color="k", zorder=3)
    ax.annotate(f"lowest cost: {alerts[i]} alerts", (alerts[i], c[i]), xytext=(10, 20), textcoords="offset points", fontsize=8)
    ax.set(xscale="symlog", xlabel="number of alerts raised (validation period)", ylabel="total cost (€)",
           title=f"Missed-fraud losses + €{m['review_cost_per_alert']:.0f} per review, by alert volume")
    ax.title.set_fontsize(10); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(a / "cost_curve.png"); plt.close(fig)
