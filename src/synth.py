"""Small Olist-shaped fixtures for tests and offline runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import OLIST_FILES, RAW_SYNTH_DIR, SEED

STATES = {
    "SP": 0.0,
    "RJ": 0.3,
    "MG": 0.4,
    "PR": 0.5,
    "SC": 0.6,
    "RS": 0.9,
    "BA": 1.2,
    "GO": 1.0,
    "PE": 1.5,
    "CE": 1.7,
    "PA": 2.0,
    "AM": 2.4,
    "DF": 0.8,
    "ES": 0.5,
    "MT": 1.3,
}
STATE_WEIGHTS = np.array(
    [
        0.42,
        0.13,
        0.11,
        0.06,
        0.05,
        0.05,
        0.04,
        0.03,
        0.025,
        0.02,
        0.015,
        0.01,
        0.02,
        0.015,
        0.01,
    ]
)
STATE_WEIGHTS = STATE_WEIGHTS / STATE_WEIGHTS.sum()
STATE_LIST = list(STATES.keys())

CATEGORIES = {
    "cama_mesa_banho": ("bed_bath_table", 0.5, 1800),
    "beleza_saude": ("health_beauty", 0.2, 400),
    "esporte_lazer": ("sports_leisure", 0.4, 1200),
    "informatica_acessorios": ("computers_accessories", 0.3, 700),
    "moveis_decoracao": ("furniture_decor", 0.9, 6500),
    "utilidades_domesticas": ("housewares", 0.4, 1500),
    "relogios_presentes": ("watches_gifts", 0.2, 350),
    "telefonia": ("telephony", 0.2, 300),
    "automotivo": ("auto", 0.6, 2500),
    "brinquedos": ("toys", 0.3, 900),
    "ferramentas_jardim": ("garden_tools", 0.7, 3500),
    "perfumaria": ("perfumery", 0.2, 300),
    "eletronicos": ("electronics", 0.3, 600),
    "livros_tecnicos": ("books_technical", 0.3, 800),
    "fashion_bolsas_acessorios": ("fashion_bags_accessories", 0.2, 450),
}
CAT_LIST = list(CATEGORIES.keys())
CAT_WEIGHTS = np.linspace(1.5, 0.5, len(CAT_LIST))
CAT_WEIGHTS = CAT_WEIGHTS / CAT_WEIGHTS.sum()

PAYMENT_TYPES = np.array(["credit_card", "boleto", "voucher", "debit_card"])
PAYMENT_WEIGHTS = np.array([0.74, 0.19, 0.05, 0.02])


def _rid(prefix: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Stable-looking hex ids."""
    raw = rng.integers(0, 16**12, size=n)
    return np.array([f"{prefix}{v:012x}" for v in raw])


def generate(n_orders: int = 30000, seed: int = SEED, out_dir=None) -> None:
    out_dir = Path(out_dir) if out_dir is not None else RAW_SYNTH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    start = pd.Timestamp("2016-10-01")
    end = pd.Timestamp("2018-08-31")
    span_s = (end - start).total_seconds()
    purchase = start + pd.to_timedelta(rng.uniform(0, span_s, n_orders), unit="s")
    purchase = pd.DatetimeIndex(purchase).floor("s")

    approve_delay_h = rng.exponential(10.0, n_orders)
    approved = purchase + pd.to_timedelta(approve_delay_h, unit="h")
    missing_appr = rng.random(n_orders) < 0.015
    approved = approved.to_series().reset_index(drop=True)
    approved = approved.mask(missing_appr)

    cust_state = rng.choice(STATE_LIST, size=n_orders, p=STATE_WEIGHTS)
    seller_bias = STATE_WEIGHTS.copy()
    seller_bias[STATE_LIST.index("SP")] *= 2.2
    seller_bias = seller_bias / seller_bias.sum()
    seller_state = rng.choice(STATE_LIST, size=n_orders, p=seller_bias)

    cust_remote = np.array([STATES[s] for s in cust_state])
    sell_remote = np.array([STATES[s] for s in seller_state])
    cross_state = (cust_state != seller_state).astype(float)
    distance = np.abs(cust_remote - sell_remote) + 0.5 * cross_state

    category = rng.choice(CAT_LIST, size=n_orders, p=CAT_WEIGHTS)
    handling = np.array([CATEGORIES[c][1] for c in category])
    base_weight = np.array([CATEGORIES[c][2] for c in category])

    n_items = rng.choice([1, 2, 3], size=n_orders, p=[0.86, 0.11, 0.03])
    unit_price = np.round(rng.lognormal(mean=4.3, sigma=0.7, size=n_orders), 2)
    gross_item_value = np.round(unit_price * n_items, 2)
    weight_g = (base_weight * n_items * rng.uniform(0.8, 1.3, n_orders)).astype(int)

    freight = np.round(
        6 + 0.0025 * weight_g + 4.0 * distance + rng.normal(0, 2, n_orders).clip(-4, 8),
        2,
    ).clip(3, None)
    freight_ratio = freight / np.maximum(gross_item_value, 1.0)

    month = purchase.month.to_numpy()
    season = np.isin(month, [11, 12, 1]).astype(float)

    promised_lead = np.round(rng.normal(23, 8, n_orders)).clip(3, 60).astype(int)

    base_transit = (
        4.0
        + 3.5 * distance
        + 4.0 * handling
        + 2.5 * season
        + 1.2 * (n_items - 1)
        + 6.0 * (freight_ratio > 0.5).astype(float)
    )
    noise = rng.lognormal(mean=0.0, sigma=0.45, size=n_orders)
    actual_lead = np.maximum(1.0, base_transit * noise)

    estimated_delivery = purchase.normalize() + pd.to_timedelta(promised_lead, unit="D")
    delivered = purchase + pd.to_timedelta(actual_lead, unit="D")

    delivered_flag = rng.random(n_orders) > 0.03
    status = np.where(delivered_flag, "delivered", "canceled")
    status[missing_appr & (~delivered_flag)] = "unavailable"

    delivered_customer = pd.Series(delivered).dt.floor("s")
    delivered_customer = delivered_customer.mask(~delivered_flag)
    carrier = (purchase + pd.to_timedelta(actual_lead * 0.4, unit="D")).floor("s")
    carrier = pd.Series(carrier)
    carrier = carrier.mask(~delivered_flag)

    order_id = _rid("o", n_orders, rng)
    customer_id = _rid("c", n_orders, rng)

    orders = pd.DataFrame(
        {
            "order_id": order_id,
            "customer_id": customer_id,
            "order_status": status,
            "order_purchase_timestamp": purchase,
            "order_approved_at": approved.values,
            "order_delivered_carrier_date": carrier.values,
            "order_delivered_customer_date": delivered_customer.values,
            "order_estimated_delivery_date": estimated_delivery,
        }
    )

    customers = pd.DataFrame(
        {
            "customer_id": customer_id,
            "customer_unique_id": _rid("u", n_orders, rng),
            "customer_zip_code_prefix": rng.integers(1000, 99999, n_orders),
            "customer_city": "city_" + cust_state,
            "customer_state": cust_state,
        }
    )

    item_rows = []
    product_rows = {}
    seller_ids_by_state: dict[str, list[str]] = {}
    for st in STATE_LIST:
        seller_ids_by_state[st] = list(_rid("s", 60, np.random.default_rng(hash(st) % (2**32))))

    for i in range(n_orders):
        k = int(n_items[i])
        st = seller_state[i]
        sid = seller_ids_by_state[st][rng.integers(0, len(seller_ids_by_state[st]))]
        for j in range(k):
            pid = _rid("p", 1, rng)[0]
            product_rows[pid] = (category[i], int(base_weight[i] * rng.uniform(0.8, 1.2)))
            item_rows.append(
                (
                    order_id[i],
                    j + 1,
                    pid,
                    sid,
                    (
                        pd.Timestamp(approved.values[i])
                        if not pd.isna(approved.values[i])
                        else purchase[i]
                    )
                    + pd.Timedelta(days=2),
                    round(float(unit_price[i]), 2),
                    round(float(freight[i]) / k, 2),
                )
            )

    items = pd.DataFrame(
        item_rows,
        columns=[
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ],
    )

    products = pd.DataFrame(
        [
            {
                "product_id": pid,
                "product_category_name": cat,
                "product_weight_g": wt,
                "product_length_cm": int(20 + wt / 300),
                "product_height_cm": int(10 + wt / 500),
                "product_width_cm": int(15 + wt / 400),
            }
            for pid, (cat, wt) in product_rows.items()
        ]
    )

    seen_sellers = items[["seller_id"]].drop_duplicates()
    seen_sellers = seen_sellers.assign(
        seller_zip_code_prefix=rng.integers(1000, 99999, len(seen_sellers)),
    )
    seller_to_state = {}
    for st, ids in seller_ids_by_state.items():
        for sid in ids:
            seller_to_state[sid] = st
    seen_sellers["seller_state"] = seen_sellers["seller_id"].map(seller_to_state)
    seen_sellers["seller_city"] = "city_" + seen_sellers["seller_state"].astype(str)
    sellers = seen_sellers[
        [
            "seller_id",
            "seller_zip_code_prefix",
            "seller_city",
            "seller_state",
        ]
    ]

    pay_type = rng.choice(PAYMENT_TYPES, size=n_orders, p=PAYMENT_WEIGHTS)
    installments = np.where(pay_type == "credit_card", rng.integers(1, 11, n_orders), 1)
    payments = pd.DataFrame(
        {
            "order_id": order_id,
            "payment_sequential": 1,
            "payment_type": pay_type,
            "payment_installments": installments,
            "payment_value": np.round(gross_item_value + freight, 2),
        }
    )

    translation = pd.DataFrame(
        [
            {"product_category_name": c, "product_category_name_english": CATEGORIES[c][0]}
            for c in CAT_LIST
        ]
    )

    orders.to_csv(out_dir / OLIST_FILES["orders"], index=False)
    items.to_csv(out_dir / OLIST_FILES["order_items"], index=False)
    products.to_csv(out_dir / OLIST_FILES["products"], index=False)
    customers.to_csv(out_dir / OLIST_FILES["customers"], index=False)
    sellers.to_csv(out_dir / OLIST_FILES["sellers"], index=False)
    payments.to_csv(out_dir / OLIST_FILES["payments"], index=False)
    translation.to_csv(out_dir / OLIST_FILES["category_translation"], index=False)

    (out_dir / "SYNTHETIC_DATA.txt").write_text("Generated sample for offline tests.")
