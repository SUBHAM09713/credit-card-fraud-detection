"""Money-based evaluation. A missed fraud loses its amount; every alert costs a manual review
(the reviewer's time), whether it turns out to be fraud or not."""

import numpy as np


def cost(y, flagged, amount, review_cost=5.0):
    missed = (y == 1) & ~flagged
    return float(amount[missed].sum() + review_cost * flagged.sum())


def cost_curve(y, scores, amount, review_cost=5.0, thresholds=None):
    if thresholds is None:
        thresholds = np.unique(np.quantile(scores, np.linspace(0.9, 1.0, 2001)))
    return thresholds, np.array([cost(y, scores >= t, amount, review_cost) for t in thresholds])


def best_threshold(y, scores, amount, review_cost=5.0):
    t, c = cost_curve(y, scores, amount, review_cost)
    return float(t[np.argmin(c)])


def summary(y, scores, amount, threshold, review_cost=5.0):
    flagged = scores >= threshold
    tp = int(((y == 1) & flagged).sum())
    return {"threshold": round(float(threshold), 6), "alerts": int(flagged.sum()), "frauds_caught": tp,
            "frauds_missed": int(((y == 1) & ~flagged).sum()), "false_alarms": int(((y == 0) & flagged).sum()),
            "fraud_amount_caught": round(float(amount[(y == 1) & flagged].sum()), 2),
            "fraud_amount_missed": round(float(amount[(y == 1) & ~flagged].sum()), 2),
            "precision": round(tp / max(1, flagged.sum()), 4), "recall": round(tp / max(1, (y == 1).sum()), 4),
            "total_cost": round(cost(y, flagged, amount, review_cost), 2)}
