"""OrderLens dashboard."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import MIN_WEEK, REPORTS
from src.features import seller_rate
from src.metrics import drift, rank_week, trend, weekly
from src.scoring import explain, new_order, pretty, queue_rows

st.set_page_config(page_title="OrderLens | Delivery risk", layout="wide")
ORANGE = "#ffa45c"
TEAL = "#7dced4"
GREY = "#959aa7"
st.markdown(
    """<style>
.block-container {max-width:1440px;padding-top:3.1rem;padding-bottom:3rem}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid="stMetric"] {background:#191a1d;border:1px solid #303138;border-radius:12px;padding:13px 16px}
[data-testid="stMetricValue"] {color:#ffad6b;font-weight:600;font-size:1.65rem}
[data-testid="stMetricLabel"] p {color:#c7cad2;font-size:.85rem}
[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:1.5rem}
[data-testid="stTabs"] [data-baseweb="tab"] {height:3.1rem}
</style>""",
    unsafe_allow_html=True,
)

ART = REPORTS / "artifacts"
paths = [
    REPORTS / "results.json",
    ART / "model.joblib",
    ART / "orders.parquet",
    ART / "test_predictions.parquet",
    ART / "test_features.parquet",
]
if not all(p.is_file() for p in paths):
    st.title("OrderLens")
    st.info("Train once from the project folder, then refresh this page.")
    st.code("python -m src.train real")
    st.stop()


# Reload saved predictions after training and reuse them across filter changes.
@st.cache_resource(show_spinner=False)
def load(version):
    report = json.loads(paths[0].read_text(encoding="utf8"))
    return report, joblib.load(paths[1]), *(pd.read_parquet(p) for p in paths[2:])


report, bundle, orders, preds, inputs = load(tuple(p.stat().st_mtime_ns for p in paths))
model = bundle["model"]
audit = report["audit"]
base = report["capacity"]


def kpis(*items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def chart(fig, height=290):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=46, b=12, t=13),
        height=height,
        font=dict(color="#cfced4"),
        legend=dict(orientation="h", y=-0.2, x=0),
        hovermode="closest",
    )
    fig.update_yaxes(gridcolor="#2a2b2e")
    fig.update_xaxes(showgrid=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def pct(v):
    return f"{v:.1%}" if pd.notna(v) else "—"


def describe(row):
    offset, factors = explain(model, row)
    top = factors.head(6).sort_values("Log odds")
    colors = [ORANGE if v > 0 else TEAL for v in top["Log odds"]]
    chart(
        go.Figure(
            go.Bar(
                x=top["Log odds"],
                y=top.Feature,
                orientation="h",
                marker_color=colors,
                customdata=top.Input,
                hovertemplate="%{y} · %{customdata}<br>Effect %{x:+.3f}<extra></extra>",
            )
        ),
        260,
    )
    st.caption(
        "Orange raises the score. Blue lowers it. Effects are in log odds and describe the model's calculation."
    )
    with st.expander("All 25 inputs and contributions"):
        st.caption(
            f"Base log odds {offset:+.3f}. Add the effects and apply the logistic function to reconstruct the raw score."
        )
        st.dataframe(factors.round(4), width="stretch", hide_index=True)


left, right = st.columns([3, 1])
left.title("OrderLens")
left.caption("Delivery risk   /   Weekly review planning")
right.markdown(f"**{report['source']}**  ·  BRL")
right.caption(f"{audit['eligible']:,} eligible orders")
if report["data_source"] != "real":
    st.warning("Synthetic sample for testing.")
st.caption(
    "Historical replay · Approved orders with recorded outcomes · Rankings use the raw model score"
)
overview, explore, queue, scenario, monitor, evaluation = st.tabs(
    ["Overview", "Explore", "Review queue", "Predict & explain", "Drift", "Evaluation"]
)

with overview:
    st.subheader("Delivery performance")
    kpis(
        ("Orders", f"{audit['orders']:,}"),
        ("Observed outcomes", f"{audit['observed']:,}"),
        ("Late among observed", pct(audit["observed_rate"])),
        ("Eligible for replay", f"{len(orders):,}"),
    )
    st.markdown("#### Late orders by approval week")
    t = trend(orders)
    fig = go.Figure()
    for name, label, color in [
        ("weekly", "Weekly", GREY),
        ("four_weeks", "Four weeks, volume weighted", ORANGE),
    ]:
        fig.add_scatter(
            x=t.week,
            y=t[name],
            name=label,
            mode="lines",
            connectgaps=False,
            line=dict(color=color, width=2.4 if name == "four_weeks" else 1.4),
            hovertemplate="%{x|%d %b %Y} · %{y:.1%}<extra>" + label + "</extra>",
        )
    fig.update_yaxes(tickformat=".0%")
    chart(fig, 320)
    st.caption(
        f"Rates require {MIN_WEEK} orders in the displayed interval. Small weeks remain in the totals and backtest."
    )
    with st.expander("Eligibility and low-volume weeks"):
        st.write("An order is late if it arrived after the promised calendar day.")
        if audit.get("status_conflicts"):
            st.caption(
                f"{audit['status_conflicts']} eligible orders have delivery timestamps and a different final status. "
                "The replay uses the recorded delivery date."
            )
        st.dataframe(
            pd.Series(audit["counts"], name="Orders").rename_axis("Status").reset_index(),
            hide_index=True,
        )
        st.dataframe(
            t.loc[(t.orders > 0) & (t.orders < MIN_WEEK), ["week", "orders", "late"]],
            hide_index=True,
        )
    st.markdown("#### At a 10% weekly review budget")
    roll = report["rolling"]
    latest = report["test"][report["selected"]]
    st.write(
        f"Across five windows the model found **{roll['recall']:.1%}** of late orders on average. The shortest-promise rule found **{roll['rule']:.1%}**."
    )
    st.write(
        f"In the latest 20% the model found **{latest['model']}** of {latest['late']} late orders. The rule found **{latest['rule']}**."
    )

with explore:
    st.subheader("Where were deliveries late?")
    a, b, c = st.columns([2, 3, 2])
    states = a.multiselect("Customer state", sorted(orders.customer_state.dropna().unique()))
    cats = b.multiselect(
        "Category", sorted(orders.primary_category_en.dropna().unique()), format_func=pretty
    )
    minimum = c.number_input("Minimum orders per bar", min_value=1, value=50, step=10)
    subset = orders
    if states:
        subset = subset[subset.customer_state.isin(states)]
    if cats:
        subset = subset[subset.primary_category_en.isin(cats)]
    if subset.empty:
        st.info("No matching orders. Clear a filter.")
    else:
        st.caption(
            f"{len(subset):,} orders · {subset.is_late.sum():,} late · {subset.is_late.mean():.1%} late rate"
        )
        for col, (field, title) in zip(
            st.columns(2), [("primary_category_en", "Category"), ("customer_state", "Destination")]
        ):
            with col:
                st.markdown("#### " + title)
                group = (
                    subset.groupby(field, dropna=False)
                    .is_late.agg(Orders="size", Late="sum", Rate="mean")
                    .reset_index()
                )
                group[title] = (
                    group[field].map(pretty)
                    if title == "Category"
                    else group[field].fillna("Unknown")
                )
                show = group[group.Orders >= minimum].nlargest(10, "Rate").sort_values("Rate")
                if show.empty:
                    st.caption("Lower the minimum to include smaller groups.")
                else:
                    bar = go.Figure(
                        go.Bar(
                            x=show.Rate,
                            y=show[title],
                            marker_color=ORANGE,
                            orientation="h",
                            text=[f"{r:.1%} · {n:,}" for r, n in zip(show.Rate, show.Orders)],
                            textposition="outside",
                            cliponaxis=False,
                            hovertemplate="%{y} · %{x:.1%}<extra></extra>",
                        )
                    )
                    bar.update_xaxes(tickformat=".0%", range=[0, max(0.01, show.Rate.max() * 1.5)])
                    bar.update_yaxes(automargin=True)
                    chart(bar, 365)
                with st.expander("All groups by volume"):
                    st.dataframe(
                        group[[title, "Orders", "Late", "Rate"]]
                        .sort_values("Orders", ascending=False)
                        .assign(Rate=lambda d: d.Rate.map(pct)),
                        hide_index=True,
                    )
        st.caption(
            "Bars show late rate and sample size. Filtering by volume affects the bars only."
        )

with queue:
    st.subheader("Weekly review queue")
    a, b = st.columns([2, 3])
    weeks = sorted(preds.week.unique())
    default = pd.Timestamp("2018-07-09")
    selected = a.selectbox(
        "Week beginning",
        weeks,
        index=weeks.index(default) if default in weeks else len(weeks) // 2,
        format_func=lambda w: pd.Timestamp(w).strftime("%d %b %Y"),
    )
    cap = b.slider("Review capacity", 5, 30, 10, 5, format="%d%%") / 100
    week = preds.loc[preds.week == selected]
    # The three policies share the same week and the same number of review slots.
    summary = weekly(week, cap).iloc[0]
    kpis(
        ("Eligible", f"{len(week):,}"),
        ("Review", str(summary.reviewed)),
        ("Late found", f"{summary.model} of {summary.late}"),
        ("Missed", str(summary.missed)),
        ("Precision", pct(summary.precision)),
        ("Recall", pct(summary.recall)),
    )
    comp = pd.DataFrame(
        [
            {
                "Ranking": label,
                "Reviewed": summary.reviewed,
                "Late found": f"{n:.2f}" if key == "random" else str(n),
                "Precision": pct(n / summary.reviewed),
                "Recall": pct(n / summary.late if summary.late else None),
            }
            for label, key, n in [
                ("Selected model", "model", summary.model),
                ("Shortest promise", "rule", summary.rule),
                ("Random · expectation", "random", summary.random),
            ]
        ]
    )
    st.markdown("#### Same week, same review budget")
    st.dataframe(comp, hide_index=True, width="stretch")
    st.caption(
        "Precision measures the share of reviewed orders that were late. Recall measures the share of late orders found."
    )
    view = queue_rows(week, cap)
    ranked = rank_week(week).head(len(view))
    st.markdown("#### Orders ranked by risk")
    st.caption(
        "Scores range from 0 to 100. Use their order for prioritization. Outcomes are shown for the replay only."
    )
    st.dataframe(view, hide_index=True, width="stretch", height=280)
    export = view.copy()
    export["Order"] = ranked.order_id.to_numpy()
    st.download_button(
        "Download review queue",
        export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"review_{selected:%Y-%m-%d}_{int(cap * 100)}pct.csv",
        mime="text/csv",
    )
    st.markdown("#### Why was this order flagged?")
    i = st.selectbox(
        "Choose a rank",
        list(range(len(view))),
        format_func=lambda k: (
            f"#{k + 1}   ·   {view.iloc[k]['Order']}   ·   {view.iloc[k]['Category']}"
        ),
    )
    row = ranked.iloc[i]
    past_n = int(row.prior_n)
    late_n = int(row.prior_late)
    rate = late_n / past_n if past_n else None
    smoothed = seller_rate(late_n, past_n, row.market)
    a, b = st.columns([1, 1.65])
    with a:
        st.markdown(f"**{view.iloc[i]['Route']}**  ·  {view.iloc[i]['Category']}")
        st.metric("Raw score / 100", f"{100 * row.score:.2f}")
        st.write(
            f"Promised {row.order_estimated_delivery_date:%d %b} · Arrived {row.order_delivered_customer_date:%d %b}"
        )
        st.write(f"Seller history · {late_n} late in {past_n} prior deliveries")
        st.write(f"Seller rate · {pct(rate)} raw / {pct(smoothed)} smoothed")
        st.markdown(f"**{bundle['selected'][0]} · Same order after retraining**")
        for version in ("Raw", "Smoothed"):
            position = rank_week(week, version).index.get_loc(row.name) + 1
            decision = "in queue" if position <= len(view) else "outside queue"
            st.write(
                f"{version} history · {100 * row[version]:.2f} · Rank {position} · {decision}"
            )
        if past_n < 5:
            st.caption("Sparse seller history. A single delivery can move the raw rate sharply.")
    with b:
        # Look up the original input row by index, since ranking changes the row order.
        describe(inputs.loc[[row.name]])

with scenario:
    st.subheader("Score a new order")
    ref = bundle["ref"]
    st.caption(
        f"One item · One payment · Approval fixed at {ref['at']} · Marketplace history frozen at that time"
    )

    def choose(col, label, options, preferred):
        return col.selectbox(
            label, options, index=options.index(preferred) if preferred in options else 0
        )

    with st.form("approval"):
        a, b, c = st.columns(3)
        origin = choose(a, "Seller state", ref["origins"], "SP")
        destination = choose(b, "Destination", sorted(ref["states"]), "BA")
        categories = sorted(ref["categories"])
        category = c.selectbox(
            "Product category",
            categories,
            index=categories.index("auto") if "auto" in categories else 0,
            format_func=pretty,
        )
        price = a.number_input("Item price (BRL)", 1.0, 100000.0, 599.0)
        freight = b.number_input("Freight (BRL)", 0.0, 10000.0, 40.0)
        weight = c.number_input("Weight (g)", 1, 100000, 1800)
        volume = a.number_input("Volume (cm³)", 1, 5000000, 20000)
        days = b.number_input("Promised days from purchase", 1, 120, 13)
        other = c.number_input("Alternative promise (days)", 1, 120, 20)
        ship_days = a.number_input("Dispatch deadline after approval (days)", 0, 60, 3)
        approval_hours = b.number_input("Hours to approve", 0.0, 240.0, 1.0)
        payment = c.selectbox(
            "Payment",
            ref["payments"],
            index=ref["payments"].index("credit_card") if "credit_card" in ref["payments"] else 0,
            format_func=pretty,
        )
        seller_n = a.number_input("Seller's prior deliveries", 0, 100000, 1)
        seller_late = b.number_input("Seller's prior late deliveries", 0, 100000, 1)
        installments = c.number_input("Credit card installments", 1, 24, 1)
        submit = st.form_submit_button("Compare scores", type="primary")
    if submit:
        try:

            def case(window):
                return new_order(
                    ref,
                    bundle["selected"][1] == "Smoothed",
                    origin=origin,
                    destination=destination,
                    category=category,
                    price=price,
                    freight=freight,
                    days=window,
                    weight=weight,
                    volume=volume,
                    ship_days=ship_days,
                    payment=payment,
                    installments=installments if payment == "credit_card" else 1,
                    approval_hours=approval_hours,
                    seller_n=seller_n,
                    seller_late=seller_late,
                )

            sample = case(days)
            alt = case(other)
            # Score both promises with the same fitted pipeline.
            vals = model.predict_proba(pd.concat([sample, alt]))[:, 1] * 100
            kpis(
                (f"{days} days · score", f"{vals[0]:.2f}"),
                (f"{other} days · score", f"{vals[1]:.2f}"),
                ("Change in score", f"{vals[1] - vals[0]:+.2f}"),
            )
            st.caption(
                "Changing the promise changes the definition of late. The score cannot tell us whether the package would move faster."
            )
            describe(sample)
        except ValueError as error:
            st.error(str(error))

with monitor:
    st.subheader("Did delivery patterns change?")
    w = drift(weekly(preds, base))
    ref_train = report["train_reference"]
    kpis(
        ("Training median", f"{ref_train['median_days']:.0f} days"),
        ("Test median", f"{preds.promised_lead_days.median():.0f} days"),
        ("Training late rate", pct(ref_train["late_rate"])),
        ("Test late rate", pct(preds.is_late.mean())),
    )
    st.markdown("#### Median delivery promise by approval week")
    med = go.Figure(
        go.Scatter(x=w.week, y=w.promise_days, mode="lines+markers", line_color=ORANGE)
    )
    med.add_hline(y=ref_train["median_days"], line_dash="dot", annotation_text="Training median")
    med.update_yaxes(title="Days")
    chart(med, 235)
    st.markdown("#### Late orders found at the same 10% budget")
    bars = go.Figure()
    for field, name, color in [("model", "Model", ORANGE), ("rule", "Shortest promise", TEAL)]:
        bars.add_bar(x=w.week, y=w[field], name=name, marker_color=color)
    chart(bars)
    st.caption(
        "Boundary weeks can be partial. Differences in volume and late rates affect these counts."
    )
    table = w[
        [
            "week",
            "orders",
            "late_rate",
            "promise_days",
            "mean_score",
            "model",
            "rule",
            "gap",
            "recall",
            "rule_recall",
        ]
    ].copy()
    table["mean_score"] = (100 * table.mean_score).round(2)
    table["week"] = table.week.dt.strftime("%d %b %Y")
    for col in ["late_rate", "recall", "rule_recall"]:
        table[col] = table[col].map(pct)
    table.columns = [
        "Week",
        "Orders",
        "Late rate",
        "Median days",
        "Mean score / 100",
        "Model",
        "Rule",
        "Difference",
        "Model recall",
        "Rule recall",
    ]
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "Shifts in delivery promises and outcomes can co-occur. The historical data alone cannot establish the cause."
    )

with evaluation:
    st.subheader("Rolling backtest")
    kpis(
        ("Wins vs rule", f"{roll['wins']} / 5"),
        ("Model recall", pct(roll["recall"])),
        ("Rule recall", pct(roll["rule"])),
        ("Random expectation", pct(roll["random"])),
    )
    folds = pd.DataFrame(report["folds"])
    fig = go.Figure()
    for col, name, color in [
        ("recall", "Selected model", ORANGE),
        ("rule", "Shortest promise", TEAL),
    ]:
        fig.add_bar(
            x=folds.start,
            y=folds[col],
            name=name,
            marker_color=color,
            text=folds[col].map(pct),
            textposition="outside",
        )
    fig.update_xaxes(type="category", title="Start of evaluation window")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.25 * folds[["recall", "rule"]].max().max()])
    chart(fig, 350)
    st.caption(
        "Every window uses its own earlier validation period. Recall pools weekly counts within each window. The five windows receive equal weight."
    )
    with st.expander("Window dates and model choices"):
        st.dataframe(
            folds[["start", "end", "train", "test", "selected", "late", "caught"]],
            hide_index=True,
            width="stretch",
        )
    st.subheader("Latest 20% of approvals")
    st.write(f"Selected on earlier validation · **{report['selected']}**")
    rows = []
    for name, res in report["test"].items():
        past = report["selection"].get(name, res)
        valid = (
            report["selection"][report["selected"]]["rule_recall"]
            if name == "Shortest promise"
            else past["model_recall"]
        )
        rows.append(
            {
                "Model / seller history": name,
                "Validation recall": pct(valid),
                "Test recall": pct(res["model_recall"]),
                "Test precision": pct(res["precision"]),
                "Late found": res["model"],
                "AP": round(res["ap"], 4),
                "ROC-AUC": round(res["auc"], 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with st.expander("Seller history and calibration"):
        st.image(str(REPORTS / "figures/seller_history.png"), width="stretch")
        st.write(
            f"Smoothed history adds the weight of {report['prior_weight']} prior orders at the marketplace late rate observed before approval."
        )
        cal = report["calibration"]
        st.write(
            f"Validation Brier score · {cal['check_raw']:.5f} raw vs {cal['check_isotonic']:.5f} isotonic. Lower is better."
        )
        st.write(
            f"Test Brier score · {cal['test_raw']:.5f} raw vs {cal['test_isotonic']:.5f} isotonic."
        )
        st.caption("The queue ranks by the original score. Calibration is evaluated separately.")
        st.image(str(REPORTS / "figures/performance.png"), width="stretch")
    with st.expander("Scope and checks"):
        parts = report["split"]
        st.write(
            f"Training {parts['train']:,} · Validation {parts['val']:,} · Test {parts['test']:,}"
        )
        st.markdown(
            "- Training labels must be observed before scoring.\n- Seller history updates after delivery.\n- Dispatch deadlines are assumed available at approval.\n- A weekly ranking requires the complete week of approvals.\n- Canceled and unresolved orders without recorded outcomes are outside the replay.\n- The time windows were reviewed during development. No savings or prevented delays were measured."
        )
