"""Score a single approval and account for its raw model score."""

import numpy as np
import pandas as pd
from scipy.special import expit

from src.features import CATEGORICAL, NUMERIC, features

LABELS = {
    "seller_prior_n": "Seller delivery count",
    "seller_prior_late_rate": "Seller late rate",
    "category_prior_late_rate": "Category late rate",
    "state_prior_late_rate": "Destination late rate",
    "promised_lead_days": "Promised days",
    "shipping_limit_lead_days": "Days to ship",
    "primary_weight_g": "Item weight (g)",
    "primary_volume_cm3": "Item volume (cm³)",
    "primary_category_en": "Category",
    "primary_seller_state": "Seller state",
    "customer_state": "Customer state",
    "primary_payment_type": "Payment method",
    "gross_item_value": "Item value (BRL)",
    "approval_delay_hours": "Approval delay (h)",
    "purchase_dow": "Weekday (Mon = 0)",
    "max_installments": "Installments",
    "cross_state": "Interstate",
    "total_freight": "Freight (BRL)",
    "freight_ratio": "Freight / item value",
    "purchase_month": "Month of purchase",
    "purchase_hour": "Hour of purchase",
    "payment_value": "Payment (BRL)",
    "n_items": "Items",
    "n_sellers": "Sellers",
    "n_products": "Products",
}
ALIASES = {
    "home_comfort_2": "Home comfort II",
    "home_confort": "Home comfort",
    "portateis_cozinha_e_preparadores_de_alimentos": "Kitchen appliances",
    "pc_gamer": "Gaming PC",
    "boleto": "Boleto",
    "health_beauty": "Health & beauty",
    "bed_bath_table": "Bed, bath & table",
    "unknown": "Unknown",
    "not_defined": "Unknown",
    "none": "Unknown",
    "<na>": "Unknown",
    "nan": "Unknown",
    "": "Unknown",
}


def pretty(value):
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    return ALIASES.get(text.lower(), text.replace("_", " ").capitalize())


def explain(model, row):
    """Return additive effects on log odds, grouped by the original feature."""
    if len(row) != 1:
        raise ValueError("Select one order.")
    prep, est = model["prep"], model["model"]
    z = prep.transform(row)
    if hasattr(est, "coef_"):
        values = np.asarray(z.toarray() if hasattr(z, "toarray") else z)[0] * est.coef_[0]
        base = est.intercept_[0]
    else:
        from xgboost import DMatrix

        contrib = est.get_booster().predict(DMatrix(z), pred_contribs=True)[0]
        # XGBoost puts the base value in the final column.
        values, base = contrib[:-1], contrib[-1]
    if not np.isclose(
        expit(float(base) + sum(map(float, values))), model.predict_proba(row)[0, 1], atol=1e-5
    ):
        raise ValueError("Attributions do not reproduce the fitted score.")
    # Combine the one-hot columns back into the original feature names.
    totals = dict.fromkeys(NUMERIC + CATEGORICAL, 0.0)
    for name, effect in zip(prep.get_feature_names_out(), values, strict=True):
        field = name.split("__", 1)[1]
        if field not in NUMERIC:
            field = next(c for c in CATEGORICAL if field.startswith(c + "_"))
        totals[field] += float(effect)
    data = []
    for name, effect in totals.items():
        v = row.iloc[0][name]
        if name in CATEGORICAL:
            value = str(v) if name.endswith("state") else pretty(v)
        elif pd.isna(v):
            value = "Training median"
        elif name.endswith("_rate"):
            value = f"{v:.2%}"
        else:
            value = f"{v:,.2f}".rstrip("0").rstrip(".")
        data.append(
            {"Feature": LABELS.get(name, pretty(name)), "Input": value, "Log odds": effect}
        )
    return float(base), pd.DataFrame(data).sort_values("Log odds", key=abs, ascending=False)


def reference(evidence, cut):
    prior = evidence[evidence.order_delivered_customer_date < cut]
    return dict(
        at=str(cut),
        market=float(prior.is_late.mean()),
        states=prior.groupby("customer_state").is_late.mean().to_dict(),
        categories=prior.groupby("primary_category_en").is_late.mean().to_dict(),
        origins=sorted(prior.primary_seller_state.dropna().unique()),
        payments=sorted(prior.primary_payment_type.dropna().unique()),
    )


def new_order(
    ref,
    smoothed,
    *,
    origin,
    destination,
    category,
    price,
    freight,
    days,
    weight,
    volume,
    ship_days,
    payment,
    installments,
    approval_hours,
    seller_n,
    seller_late,
):
    """One item, one seller, one payment, with history frozen at the test boundary."""
    if not 0 <= seller_late <= seller_n:
        raise ValueError("Late deliveries must be between zero and the seller's total.")
    if (
        min(price, days, weight, volume, installments) <= 0
        or min(freight, approval_hours, ship_days) < 0
    ):
        raise ValueError("Check order amounts, dimensions and times.")
    approved = pd.Timestamp(ref["at"])
    purchase = approved - pd.Timedelta(hours=approval_hours)
    promise = purchase.normalize() + pd.Timedelta(days=days)
    if (
        promise < approved.normalize()
        or (approved + pd.Timedelta(days=ship_days)).normalize() > promise
    ):
        raise ValueError("The delivery promise must allow time for approval and dispatch.")
    order = pd.DataFrame(
        [
            dict(
                order_approved_at=approved,
                order_purchase_timestamp=purchase,
                order_estimated_delivery_date=promise,
                max_shipping_limit_date=approved + pd.Timedelta(days=ship_days),
                n_items=1,
                n_products=1,
                n_sellers=1,
                gross_item_value=price,
                total_freight=freight,
                primary_weight_g=weight,
                primary_volume_cm3=volume,
                max_installments=installments,
                payment_value=price + freight,
                customer_state=destination,
                primary_seller_state=origin,
                primary_payment_type=payment,
                primary_category_en=category,
            )
        ]
    )
    h = pd.DataFrame(
        [
            dict(
                seller_n=seller_n,
                seller_late=seller_late,
                seller_rate=seller_late / seller_n if seller_n else np.nan,
                market_rate=ref["market"],
                state_rate=ref["states"].get(destination, np.nan),
                category_rate=ref["categories"].get(category, np.nan),
            )
        ]
    )
    return features(order, h, smoothed)


def queue_rows(frame, capacity):
    from src.metrics import budget, rank_week

    top = rank_week(frame).head(budget(len(frame), capacity)).copy()
    return pd.DataFrame(
        {
            "Rank": np.arange(1, len(top) + 1),
            "Order": top.order_id.str[:12],
            "Score / 100": (100 * top.score).round(2),
            "Route": top.primary_seller_state.fillna("?") + " → " + top.customer_state.fillna("?"),
            "Category": top.primary_category_en.map(pretty),
            "Days": top.promised_lead_days,
            "Value (BRL)": top.gross_item_value.round(2),
            "Payment": top.primary_payment_type.map(pretty),
            "Outcome": top.is_late.map({0: "On time", 1: "Late"}),
        }
    ).reset_index(drop=True)
