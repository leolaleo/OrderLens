import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.data import cohort, late_label, order_table
from src.features import FEATURES, features, histories, history, seller_rate
from src.metrics import budget, rank_week, trend, weekly
from src.models import pipeline, rolling_splits, select, split
from src.scoring import explain, new_order, pretty, queue_rows, reference
from src.synth import generate


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    folder = tmp_path_factory.mktemp("olist")
    generate(4000, out_dir=folder)
    return order_table(folder)


def test_grain_and_missing_dates(sample):
    assert sample.order_id.nunique() == len(sample) == 4000
    canceled = sample.order_status.isin(["canceled", "unavailable"])
    assert canceled.any()
    assert sample.loc[canceled, ["order_delivered_customer_date", "is_late"]].isna().all().all()


def test_calendar_label():
    delivered = pd.Series([pd.Timestamp("2018-02-12 23:59"), pd.Timestamp("2018-02-13"), pd.NaT])
    labels = late_label(delivered, pd.Series([pd.Timestamp("2018-02-12")] * 3))
    assert labels[:2].tolist() == [0, 1] and pd.isna(labels[2])


def test_chronology(sample):
    rows = sample.copy()
    rows.loc[0, "order_delivered_customer_date"] = rows.order_purchase_timestamp.iloc[
        0
    ] - pd.Timedelta(days=2)
    orders, past, audit = cohort(rows)
    assert rows.iloc[0].order_id not in set(past.order_id) | set(orders.order_id)
    assert sum(audit["counts"].values()) == len(sample)


def test_strict_delivery_history():
    events = pd.DataFrame(
        {
            "seller": ["a", "a", "a"],
            "is_late": [1, 0, 1],
            "order_delivered_customer_date": pd.to_datetime(
                ["2018-02-02", "2018-02-05", "2018-02-07"]
            ),
        }
    )
    q = pd.DataFrame(
        {
            "seller": ["a", "a", "a", "b"],
            "order_approved_at": pd.to_datetime(
                ["2018-02-01", "2018-02-05", "2018-02-09", "2018-02-10"]
            ),
        }
    )
    late, n = history(q, events, "seller")
    assert late.tolist() == [0, 1, 2, 0] and n.tolist() == [0, 1, 3, 0]


def test_smoothing():
    assert seller_rate(1, 1, 0.05) == pytest.approx(2 / 21)
    assert seller_rate(0, 0, 0.11) == pytest.approx(0.11)
    assert 0.98 < seller_rate(1000, 1000, 0.05) < 1


def test_future_outcomes_cannot_change_prior(sample):
    orders, evidence, _ = cohort(sample)
    q = orders.sort_values("order_approved_at").head(20)
    h = histories(q, evidence)
    changed = evidence.copy()
    future = changed.order_delivered_customer_date >= q.order_approved_at.max()
    # Flipping later outcomes should leave earlier features exactly as they were.
    changed.loc[future, "is_late"] = 1 - changed.loc[future, "is_late"]
    pd.testing.assert_frame_equal(h, histories(q, changed))


def test_approval_features(sample):
    orders, evidence, _ = cohort(sample)
    h = histories(orders, evidence)
    x = features(orders, h, False)
    y = features(orders, h, True)
    assert x.columns.tolist() == FEATURES and len(FEATURES) == 25
    assert not {
        "order_status",
        "is_late",
        "order_delivered_customer_date",
        "order_delivered_carrier_date",
    } & set(x)
    pd.testing.assert_frame_equal(
        x.drop(columns="seller_prior_late_rate"), y.drop(columns="seller_prior_late_rate")
    )


def test_maturity(sample):
    orders, _, _ = cohort(sample)
    p = split(orders)
    assert (orders.loc[p["choice"], "order_delivered_customer_date"] < p["check_start"]).all()
    assert (orders.loc[p["val"], "order_delivered_customer_date"] <= p["test_start"]).all()
    assert (orders.loc[p["train"], "order_delivered_customer_date"] <= p["train_end"]).all()
    assert not (p["choice"] & p["check"]).any()
    assert not (p["test"] & (p["train"] | p["val"])).any()


def test_rolling_budgets_and_cutoffs(sample):
    orders, _, _ = cohort(sample)
    weeks = set()
    for start, end, train, test, inner, valid in rolling_splits(orders):
        assert not (train & test).any()
        assert orders.loc[train, "order_delivered_customer_date"].max() < start
        assert (
            orders.loc[inner, "order_delivered_customer_date"].max()
            < orders.loc[valid, "order_approved_at"].min()
        )
        assert not ((inner | valid) & ~train).any()
        current = set(orders.loc[test, "week"])
        assert current.isdisjoint(weeks)
        weeks.update(current)


def test_validation_selection():
    scores = {"a": {"model_recall": 0.2, "ap": 0.11}, "b": {"model_recall": 0.2, "ap": 0.12}}
    assert select(scores) == "b"


def test_same_capacity_and_ties():
    q = pd.DataFrame(
        {
            "order_id": ["b", "a", "c"],
            "week": pd.Timestamp("2018-07-09"),
            "score": [1, 1, 0],
            "is_late": [0, 1, 1],
            "promised_lead_days": [1, 2, 3],
        }
    )
    r = weekly(q).iloc[0]
    assert budget(931) == 94 and budget(100) == 10
    assert r.model == 1 and r.rule == 0 and r.missed == 1 and r.random == pytest.approx(2 / 3)
    assert r.recall == 0.5 and r.precision == 1
    pd.testing.assert_frame_equal(weekly(q), weekly(q.iloc[::-1]))
    assert pd.isna(weekly(q.assign(is_late=0)).recall.iloc[0])


def test_sparse_weeks():
    a = pd.DataFrame(
        dict(week=pd.to_datetime(["2017-01-02"] + ["2017-01-09"] * 40), is_late=[1] + [0] * 40)
    )
    t = trend(a)
    assert np.isnan(t.weekly.iloc[0]) and t.orders.sum() == 41
    assert t.four_weeks.iloc[-1] == pytest.approx(1 / 41)


@pytest.mark.parametrize("name", ["Logistic", "XGBoost"])
def test_contributions_reconstruct_prediction(sample, name):
    o, e, _ = cohort(sample)
    x = features(o, histories(o, e), True)
    fitted = pipeline(name).fit(x.iloc[:-1], o.is_late.iloc[:-1])
    one = x.tail(1)
    base, factors = explain(fitted, one)
    assert len(factors) == 25
    assert expit(base + factors["Log odds"].sum()) == pytest.approx(
        fitted.predict_proba(one)[0, 1], abs=1e-5
    )


def test_scenario_and_invalid_inputs(sample):
    o, e, _ = cohort(sample)
    ref = reference(e, split(o)["test_start"])
    params = dict(
        origin="SP",
        destination="BA",
        category="auto",
        price=100,
        freight=10,
        days=14,
        weight=200,
        volume=1000,
        ship_days=1,
        payment="credit_card",
        installments=1,
        approval_hours=2,
        seller_n=1,
        seller_late=1,
    )
    x = new_order(ref, True, **params)
    assert list(x) == FEATURES and x.promised_lead_days.iloc[0] == 14
    assert x.seller_prior_late_rate.iloc[0] == pytest.approx((1 + 20 * ref["market"]) / 21)
    with pytest.raises(ValueError):
        new_order(ref, True, **{**params, "seller_late": 2})
    with pytest.raises(ValueError):
        new_order(ref, True, **{**params, "ship_days": 21})


def test_export_matches_ranking(sample):
    o, e, _ = cohort(sample)
    q = o.iloc[:250].copy()
    q["score"] = np.arange(len(q)) / len(q)
    q["promised_lead_days"] = 12
    csv = queue_rows(q, 0.2)
    assert len(csv) == 50
    assert csv.Order.tolist() == rank_week(q).order_id.str[:12].head(50).tolist()
    assert pretty(None) == "Unknown" and pretty("auto") == "Auto"


def test_sql_fanout_keeps_order_grain(tmp_path):
    """Two items and two payments still make one order."""
    d = tmp_path
    pd.DataFrame(
        {
            "order_id": ["x1"],
            "customer_id": ["c1"],
            "order_status": ["delivered"],
            "order_purchase_timestamp": ["2018-01-01 10:00:00"],
            "order_approved_at": ["2018-01-01 12:00:00"],
            "order_delivered_carrier_date": ["2018-01-02 00:00:00"],
            "order_delivered_customer_date": ["2018-01-05 00:00:00"],
            "order_estimated_delivery_date": ["2018-01-10 00:00:00"],
        }
    ).to_csv(d / "olist_orders_dataset.csv", index=False)
    pd.DataFrame(
        {
            "order_id": ["x1", "x1"],
            "order_item_id": [1, 2],
            "product_id": ["p1", "p2"],
            "seller_id": ["s1", "s1"],
            "shipping_limit_date": ["2018-01-03", "2018-01-03"],
            "price": [100.0, 50.0],
            "freight_value": [10.0, 5.0],
        }
    ).to_csv(d / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame(
        {
            "order_id": ["x1", "x1"],
            "payment_sequential": [1, 2],
            "payment_type": ["credit_card", "voucher"],
            "payment_installments": [3, 1],
            "payment_value": [100.0, 65.0],
        }
    ).to_csv(d / "olist_order_payments_dataset.csv", index=False)
    pd.DataFrame(
        {
            "product_id": ["p1", "p2"],
            "product_category_name": ["cama_mesa_banho", "telefonia"],
            "product_weight_g": [1000, 200],
            "product_length_cm": [20, 10],
            "product_height_cm": [10, 5],
            "product_width_cm": [15, 8],
        }
    ).to_csv(d / "olist_products_dataset.csv", index=False)
    pd.DataFrame(
        {
            "customer_id": ["c1"],
            "customer_unique_id": ["u1"],
            "customer_zip_code_prefix": [1000],
            "customer_city": ["sp"],
            "customer_state": ["SP"],
        }
    ).to_csv(d / "olist_customers_dataset.csv", index=False)
    pd.DataFrame(
        {
            "seller_id": ["s1"],
            "seller_zip_code_prefix": [2000],
            "seller_city": ["rj"],
            "seller_state": ["RJ"],
        }
    ).to_csv(d / "olist_sellers_dataset.csv", index=False)
    pd.DataFrame(
        {
            "product_category_name": ["cama_mesa_banho", "telefonia"],
            "product_category_name_english": ["bed_bath_table", "telephony"],
        }
    ).to_csv(d / "product_category_name_translation.csv", index=False)

    ol = order_table(d)
    assert len(ol) == 1, "fan-out from items/payments broke the one-row-per-order grain"
    assert abs(float(ol["gross_item_value"].iloc[0]) - 150.0) < 1e-6, (
        "item total was multiplied by payment rows"
    )
    assert int(ol["n_items"].iloc[0]) == 2 and int(ol["n_payments"].iloc[0]) == 2

    assert ol.payment_value.iloc[0] == 165
