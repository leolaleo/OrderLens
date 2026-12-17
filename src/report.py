"""Evaluation tables, dashboard inputs and reproducibility metadata."""

import json
import platform

import duckdb
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.config import BUDGET, PRIOR_WEIGHT, REPORTS, SEED
from src.data import fingerprint
from src.metrics import drift, scorecard, weekly
from src.models import calibrate, prediction_frame
from src.scoring import reference


def evaluate(orders, h, variants, split, models, selected):
    mask = split["test"]
    model = models[selected]
    x = variants[selected[1]]
    calibration, calibrator, score, adjusted = calibrate(model, x, orders.is_late, split)
    queue = orders.loc[
        mask,
        [
            "order_id",
            "week",
            "is_late",
            "order_approved_at",
            "order_estimated_delivery_date",
            "order_delivered_customer_date",
            "primary_seller_state",
            "customer_state",
            "primary_payment_type",
            "primary_category_en",
            "gross_item_value",
        ],
    ].copy()
    queue["promised_lead_days"] = x.loc[mask, "promised_lead_days"]
    queue["score"] = score
    queue["score_adjusted"] = adjusted
    queue["prior_n"] = h.loc[mask, "seller_n"]
    queue["prior_late"] = h.loc[mask, "seller_late"]
    queue["market"] = h.loc[mask, "market_rate"]
    stats = {}
    for (name, rate), candidate in models.items():
        inputs = variants[rate]
        scores = candidate.predict_proba(inputs.loc[mask])[:, 1]
        stats[name + " / " + rate] = scorecard(prediction_frame(orders, inputs, mask, scores))
        if name == selected[0]:
            queue[rate] = scores
    # Negating days puts the shortest promise first when sorting high to low.
    stats["Shortest promise"] = scorecard(queue.assign(score=-queue.promised_lead_days))
    return queue, stats, calibration, calibrator


def summary_text(result):
    roll = result["rolling"]
    test = result["test"][result["selected"]]
    lines = [
        "# OrderLens | Evaluation",
        "",
        f"**{result['source']}** · {result['audit']['eligible']:,} eligible orders · {result['capacity']:.0%} weekly capacity",
        "",
        "## Late deliveries identified",
        "",
        "| Evaluation | Model | Shortest promise | Random expectation |",
        "| --- | ---: | ---: | ---: |",
        f"| Mean across five windows | {roll['recall']:.2%} | {roll['rule']:.2%} | {roll['random']:.2%} |",
        f"| Latest 20% | {test['model_recall']:.2%} | {test['rule_recall']:.2%} | {test['random_recall']:.2%} |",
        "",
        f"- The selected policy beat the rule in {roll['wins']} of 5 windows.",
        f"- Latest window selection was **{result['selected']}**.",
        f"- Of {test['late']:,} late orders, the model flagged {test['model']:,} and the rule flagged {test['rule']:,}.",
        "- Within each window, recall pools weekly counts. Each rolling window has equal weight.",
        "",
        "## Seller history",
        "",
        "| Model / feature | Validation recall | Test recall | Mean rolling recall | Test AP |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, m in result["selection"].items():
        t = result["test"][name]
        lines.append(
            f"| {name} | {m['model_recall']:.2%} | {t['model_recall']:.2%} | {roll[name]:.2%} | {t['ap']:.4f} |"
        )
    lines += [
        "",
        "Only delivered orders with valid approval and promised dates enter the replay. "
        "These windows were examined during development. A flag does not establish that a delay was preventable.",
        "",
    ]
    return "\n".join(lines)


def save(
    mode,
    folder,
    orders,
    evidence,
    audit,
    variants,
    parts,
    models,
    validation,
    selected,
    assessment,
    folds,
):
    from src.charts import figures

    queue, stats, calibration, calibrator = assessment
    key = " / ".join(selected)
    rolling = (
        folds[["recall", "rule", "random"] + [c for c in folds if " / " in c]].mean().to_dict()
    )
    rolling["wins"] = int((folds.recall > folds.rule).sum())
    ts = parts["test_start"]
    train = orders.loc[parts["train"]]
    runs = {
        "source": "Olist v2" if mode == "real" else "Synthetic sample",
        "data_source": mode,
        "input_sha256": fingerprint(folder),
        "seed": SEED,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "duckdb": duckdb.__version__,
        },
        "audit": audit,
        "capacity": BUDGET,
        "prior_weight": PRIOR_WEIGHT,
        "split": {
            k: str(v) if isinstance(v, pd.Timestamp) else int(v.sum()) for k, v in parts.items()
        },
        "train_reference": {
            "median_days": float(
                variants["Raw"].loc[parts["train"], "promised_lead_days"].median()
            ),
            "late_rate": float(train.is_late.mean()),
        },
        "selection": {" / ".join(k): v for k, v in validation.items()},
        "selected": key,
        "test": stats,
        "calibration": calibration,
        "rolling": rolling,
        "folds": json.loads(folds.to_json(orient="records", double_precision=12)),
    }
    store = REPORTS / "artifacts"
    store.mkdir(parents=True, exist_ok=True)
    (REPORTS / "results.json").unlink(missing_ok=True)
    x = variants[selected[1]].loc[parts["test"]]
    joblib.dump(
        {
            "model": models[selected],
            "selected": selected,
            "calibrator": calibrator,
            "ref": reference(evidence, ts),
        },
        store / "model.joblib",
        compress=3,
    )
    # Retain the row index so a ranked order can be matched to its model inputs.
    x.to_parquet(store / "test_features.parquet", index=True)
    queue.to_parquet(store / "test_predictions.parquet", index=True)
    orders[["order_id", "week", "is_late", "customer_state", "primary_category_en"]].to_parquet(
        store / "orders.parquet", index=False
    )
    bi = queue[
        [
            "order_id",
            "week",
            "customer_state",
            "primary_category_en",
            "promised_lead_days",
            "is_late",
            "score",
        ]
    ]
    bi.to_csv(store / "orderlens_bi_extract.csv", index=False)
    weeks = drift(weekly(queue))
    weeks.to_csv(REPORTS / "weekly.csv", index=False)
    folds.to_csv(REPORTS / "rolling.csv", index=False)
    figures(folds, weeks, queue, runs)
    (REPORTS / "results.json").write_text(
        json.dumps(runs, indent=2, allow_nan=False), encoding="utf8"
    )
    (REPORTS / "RUN_SUMMARY.md").write_text(summary_text(runs), encoding="utf8")
    return runs
