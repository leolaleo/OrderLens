"""Weekly queues. Ties use the same key for every policy."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import BUDGET, MIN_WEEK


def rank_week(frame, score="score"):
    # A shared tie-breaker keeps the last review slot independent of input order.
    return frame.sort_values([score, "order_id"], ascending=[False, True])


def budget(n, capacity=BUDGET):
    if not 0 < capacity <= 1:
        raise ValueError("Capacity must be a fraction in (0,1].")
    return min(n, math.ceil(round(n * capacity, 10)))


def weekly(frame, capacity=BUDGET):
    rows = []
    for week, g in frame.groupby("week", sort=True):
        n = len(g)
        k = budget(n, capacity)
        caught = int(rank_week(g).head(k).is_late.sum())
        rule = int(g.sort_values(["promised_lead_days", "order_id"]).head(k).is_late.sum())
        late = int(g.is_late.sum())
        rows.append(
            dict(
                week=week,
                orders=n,
                reviewed=k,
                late=late,
                model=caught,
                rule=rule,
                # Each late order has a k/n chance of appearing in a random sample.
                random=k * late / n,
                missed=late - caught,
                precision=caught / k,
                recall=caught / late if late else np.nan,
                late_rate=late / n,
                promise_days=float(g.promised_lead_days.median()),
                mean_score=float(g.score.mean()),
            )
        )
    return pd.DataFrame(rows)


def summarize(w):
    # Pooling counts gives each late order the same weight within a window.
    late = int(w.late.sum())
    totals = {
        key: int(w[key].sum()) for key in ["orders", "reviewed", "late", "model", "rule", "missed"]
    }
    return {
        **totals,
        "precision": totals["model"] / totals["reviewed"],
        **{
            key + "_recall": float(w[key].sum() / late) if late else None
            for key in ("model", "rule", "random")
        },
    }


def scorecard(frame):
    y = frame.is_late
    return {
        **summarize(weekly(frame)),
        "ap": float(average_precision_score(y, frame.score)) if y.sum() else None,
        "auc": float(roc_auc_score(y, frame.score)) if y.nunique() == 2 else None,
    }


def trend(orders, min_orders=MIN_WEEK):
    series = (
        orders.groupby("week").is_late.agg(orders="size", late="sum").asfreq("W-MON", fill_value=0)
    )
    series["weekly"] = (series.late / series.orders).where(series.orders >= min_orders)
    volume = series.orders.rolling(4, min_periods=1).sum()
    series["four_weeks"] = (series.late.rolling(4, min_periods=1).sum() / volume).where(
        volume >= min_orders
    )
    return series.reset_index()


def drift(weekly_data):
    d = weekly_data.copy()
    d["gap"] = d.model - d.rule
    d["rule_recall"] = d.rule / d.late.replace(0, np.nan)
    return d
