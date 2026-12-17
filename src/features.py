"""Approval features shared by training, replay and individual scoring."""

import numpy as np
import pandas as pd

from src.config import PRIOR_WEIGHT

CATEGORICAL = [
    "primary_category_en",
    "customer_state",
    "primary_seller_state",
    "primary_payment_type",
]
NUMERIC = [
    "promised_lead_days",
    "approval_delay_hours",
    "shipping_limit_lead_days",
    "n_items",
    "n_sellers",
    "n_products",
    "gross_item_value",
    "total_freight",
    "freight_ratio",
    "primary_weight_g",
    "primary_volume_cm3",
    "max_installments",
    "payment_value",
    "purchase_month",
    "purchase_dow",
    "purchase_hour",
    "cross_state",
    "seller_prior_late_rate",
    "seller_prior_n",
    "state_prior_late_rate",
    "category_prior_late_rate",
]
FEATURES = NUMERIC + CATEGORICAL


def history(orders, evidence, by=None):
    """Count deliveries and late deliveries strictly before each approval."""
    t = orders.order_approved_at.to_numpy(dtype="datetime64[ns]")
    counts = np.zeros(len(t), dtype=int)
    late = np.zeros_like(counts)
    valid = evidence.dropna(subset=["order_delivered_customer_date", "is_late"])
    events = valid.sort_values("order_delivered_customer_date").reset_index(drop=True)
    times = events.order_delivered_customer_date.to_numpy(dtype="datetime64[ns]")
    y = events.is_late.to_numpy(dtype=int)
    targets = orders.groupby(by).indices if by else {0: np.arange(len(t))}
    sources = events.groupby(by).indices if by else {0: np.arange(len(y))}
    for key, idx in targets.items():
        if key not in sources:
            continue
        src = sources[key]
        # The left boundary excludes deliveries recorded at the exact approval time.
        k = np.searchsorted(times[src], t[idx], side="left")
        counts[idx] = k
        # The leading zero covers sellers with no completed deliveries yet.
        late[idx] = np.r_[0, y[src].cumsum()][k]
    return late, counts


def seller_rate(late, n, market, weight=PRIOR_WEIGHT):
    """The prior carries the same weight as a fixed number of earlier orders."""
    if weight < 0:
        raise ValueError("Prior weight must be nonnegative.")
    return (late + weight * market) / (n + weight)


def histories(orders, evidence):
    h = pd.DataFrame(index=orders.index)
    for label, key in [
        ("market", None),
        ("seller", "primary_seller_id"),
        ("state", "customer_state"),
        ("category", "primary_category_en"),
    ]:
        late, n = history(orders, evidence, key)
        h[label + "_n"] = n
        h[label + "_late"] = late
        h[label + "_rate"] = h[label + "_late"] / h[label + "_n"].replace(0, np.nan)
    # Fixed cold start before the first recorded marketplace delivery.
    h["market_rate"] = h.market_rate.fillna(0.05)
    return h


def features(df, h, smoothed):
    purchase, approved = df.order_purchase_timestamp, df.order_approved_at
    x = pd.DataFrame(index=df.index)
    x["promised_lead_days"] = (
        df.order_estimated_delivery_date.dt.normalize() - purchase.dt.normalize()
    ).dt.days
    x["approval_delay_hours"] = (approved - purchase).dt.total_seconds() / 3600
    x["shipping_limit_lead_days"] = (
        df.max_shipping_limit_date - approved
    ).dt.total_seconds() / 86400
    for col in [
        "n_items",
        "n_sellers",
        "n_products",
        "gross_item_value",
        "total_freight",
        "primary_weight_g",
    ]:
        x[col] = df[col].astype(float)
    x["freight_ratio"] = df.total_freight / df.gross_item_value.clip(lower=1)
    x["primary_volume_cm3"] = (
        df.primary_volume_cm3.astype(float)
        if "primary_volume_cm3" in df
        else df.primary_length_cm.astype(float) * df.primary_height_cm * df.primary_width_cm
    )
    x["max_installments"] = df.max_installments.fillna(1)
    x["payment_value"] = df.payment_value.fillna(df.gross_item_value)
    x["purchase_month"] = purchase.dt.month
    x["purchase_dow"] = purchase.dt.dayofweek
    x["purchase_hour"] = purchase.dt.hour
    x["cross_state"] = (df.customer_state != df.primary_seller_state).astype(float)
    x["seller_prior_late_rate"] = (
        seller_rate(h.seller_late, h.seller_n, h.market_rate) if smoothed else h.seller_rate
    )
    # A rate of 100% could mean 1 of 1 or 100 of 100.
    x["seller_prior_n"] = h.seller_n
    x["state_prior_late_rate"] = h.state_rate
    x["category_prior_late_rate"] = h.category_rate
    for col in CATEGORICAL:
        x[col] = df[col].fillna("unknown").astype(str)
    return x[FEATURES]
