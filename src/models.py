"""Chronological selection and replay."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import SEED
from src.features import CATEGORICAL, NUMERIC
from src.metrics import scorecard

CANDIDATES = [(model, rate) for model in ("Logistic", "XGBoost") for rate in ("Raw", "Smoothed")]


def pipeline(model):
    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    # Group rare categories and allow new ones to appear after training.
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=20)
    prep = ColumnTransformer([("number", numeric, NUMERIC), ("label", encoder, CATEGORICAL)])
    if model == "Logistic":
        estimator = LogisticRegression(max_iter=2000, random_state=SEED)
    elif model == "XGBoost":
        estimator = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=5,
            tree_method="hist",
            n_jobs=1,
            eval_metric="logloss",
            random_state=SEED,
        )
    else:
        raise ValueError(model)
    return Pipeline([("prep", prep), ("model", estimator)])


def split(orders):
    t = orders.order_approved_at
    seen = orders.order_delivered_customer_date
    train_end, test_start = t.quantile([0.60, 0.80])
    # An early approval can still have an outcome that is unknown at the cutoff.
    train = (t <= train_end) & (seen <= train_end)
    val = (t > train_end) & (t <= test_start) & (seen <= test_start)
    # Use the approval calendar, before checking label availability.
    check_start = t[(t > train_end) & (t <= test_start)].quantile(0.70)
    choice = val & (t < check_start) & (seen < check_start)
    check = val & (t >= check_start)
    return dict(
        train=train,
        choice=choice,
        check=check,
        val=val,
        test=t > test_start,
        train_end=train_end,
        check_start=check_start,
        test_start=test_start,
    )


def prediction_frame(orders, features, mask, scores):
    frame = orders.loc[mask, ["order_id", "week", "is_late"]].copy()
    frame["score"] = scores
    frame["promised_lead_days"] = features.loc[mask, "promised_lead_days"]
    return frame


def compare(orders, variants, train, evaluate):
    if (train & evaluate).any() or orders.loc[
        train, "order_delivered_customer_date"
    ].max() >= orders.loc[evaluate, "order_approved_at"].min():
        raise ValueError("A training outcome crosses the scoring boundary.")
    models, metrics = {}, {}
    for key in CANDIDATES:
        family, rate = key
        x = variants[rate]
        fitted = pipeline(family).fit(x.loc[train], orders.loc[train, "is_late"])
        scores = fitted.predict_proba(x.loc[evaluate])[:, 1]
        models[key] = fitted
        metrics[key] = scorecard(prediction_frame(orders, x, evaluate, scores))
    return models, metrics


def select(metrics):
    def rank(key):
        m = metrics[key]
        return (m["model_recall"] or 0, m["ap"] or 0)

    return max(metrics, key=rank)


def calibrate(model, x, y, parts):
    choice, check, val, test = [parts[k] for k in ("choice", "check", "val", "test")]
    raw = pd.Series(model.predict_proba(x)[:, 1], index=x.index)
    # Fit the curve on earlier scores and judge it on later orders.
    trial = IsotonicRegression(out_of_bounds="clip").fit(raw[choice], y[choice])
    sufficient = check.sum() >= 50 and all(
        np.bincount(y[mask], minlength=2).min() >= 5 for mask in (choice, check)
    )
    b0 = float(brier_score_loss(y[check], raw[check]))
    b1 = float(brier_score_loss(y[check], trial.predict(raw[check])))
    apply = bool(sufficient and b1 < b0)
    refit = IsotonicRegression(out_of_bounds="clip").fit(raw[val], y[val])
    adjusted = refit.predict(raw[test])
    stats = {
        "check_raw": b0,
        "check_isotonic": b1,
        "use_isotonic": apply,
        "sufficient": bool(sufficient),
        "test_raw": float(brier_score_loss(y[test], raw[test])),
        "test_isotonic": float(brier_score_loss(y[test], adjusted)),
    }
    return stats, refit if apply else None, raw[test].to_numpy(), adjusted


def rolling_splits(orders):
    """Move each internal boundary to Monday so a week's budget is allocated once."""
    t = orders.order_approved_at
    seen = orders.order_delivered_customer_date
    start = t.quantile([0.50, 0.60, 0.70, 0.80, 0.90]).dt.to_period("W").dt.start_time.tolist()
    ends = start[1:] + [t.max().normalize() + pd.Timedelta(days=1)]
    for left, right in zip(start, ends):
        train = (t < left) & (seen < left)
        test = (t >= left) & (t < right)
        cut = t[t < left].quantile(0.75)
        inner = train & (t < cut) & (seen < cut)
        valid = train & (t >= cut)
        yield left, right, train, test, inner, valid


def backtest(orders, variants):
    folds = []
    for left, right, train, test, inner, valid in rolling_splits(orders):
        _, past = compare(orders, variants, inner, valid)
        # Choose the candidate before computing any score for the new window.
        key = select(past)
        _, scores = compare(orders, variants, train, test)
        m = scores[key]
        folds.append(
            {
                "start": str(left.date()),
                "end": str((right - pd.Timedelta(days=1)).date()),
                "train": int(train.sum()),
                "test": int(test.sum()),
                "selected": " / ".join(key),
                "recall": m["model_recall"],
                "rule": m["rule_recall"],
                "random": m["random_recall"],
                "precision": m["precision"],
                "ap": m["ap"],
                "late": m["late"],
                "caught": m["model"],
                **{" / ".join(k): v["model_recall"] for k, v in scores.items()},
            }
        )
    return pd.DataFrame(folds)
