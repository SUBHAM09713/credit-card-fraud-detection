import numpy as np
import pandas as pd

from src.costs import best_threshold, cost, summary
from src.data import FEATURES, add_features, time_split


def fake_df(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Amount"] = rng.exponential(80, n)
    df["Class"] = (rng.random(n) < 0.01).astype(int)
    df.loc[df.Class == 1, "V14"] -= 4
    return add_features(df)


def test_time_split_is_ordered_and_complete():
    df = fake_df().sample(frac=1, random_state=1)
    tr, va, te = time_split(df)
    assert len(tr) + len(va) + len(te) == len(df)
    assert tr.Time.max() <= va.Time.min() and va.Time.max() <= te.Time.min()


def test_hour_feature():
    df = add_features(pd.DataFrame({"Time": [0, 3599, 3600, 90000]}))
    assert df.hour.tolist() == [0, 0, 1, 1]
    assert "hour" in FEATURES and "Time" not in FEATURES


def test_cost_counts_missed_amounts_and_reviews():
    y = np.array([1, 1, 0, 0]); amt = np.array([100.0, 50.0, 10.0, 10.0])
    flagged = np.array([True, False, True, False])
    assert cost(y, flagged, amt, review_cost=5) == 50 + 2 * 5
    s = summary(y, flagged.astype(float), amt, 0.5, 5)
    assert s["frauds_caught"] == 1 and s["false_alarms"] == 1 and s["precision"] == 0.5 and s["total_cost"] == 60


def test_best_threshold_catches_expensive_fraud_when_reviews_are_cheap():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(20), np.zeros(2000)].astype(int)
    scores = np.r_[rng.uniform(0.6, 1, 20), rng.uniform(0, 0.7, 2000)]
    amt = np.r_[np.full(20, 500.0), np.full(2000, 20.0)]
    t_cheap, t_dear = best_threshold(y, scores, amt, 1.0), best_threshold(y, scores, amt, 400.0)
    assert t_cheap < t_dear                     # cheap reviews -> more alerts


def test_full_pipeline_runs(tmp_path, monkeypatch):
    import src.evaluate as ev
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    out = ev.main(fake_df(8000))
    assert out["models"]["gbm"]["test_pr_auc"] > 0.3
    assert (tmp_path / "assets" / "precision_recall.png").exists()
