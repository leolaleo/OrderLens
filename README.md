# OrderLens

**If a delivery team can check one order in ten, which orders should make the list?**

In the week beginning July 9, 2018, 931 orders qualified for review and 47 arrived late. I gave the model 94 review slots. It found six of those late orders. Picking the orders with the shortest delivery promises found five. That leaves 41 late deliveries outside the model’s queue. OrderLens lets you open that week, change the budget and inspect the orders behind those numbers.

![OrderLens weekly review queue for July 9, with 94 review slots and six late orders found](docs/screenshots/weekly-queue.webp)

[Open the notebook in Colab](https://colab.research.google.com/github/leolaleo/OrderLens/blob/main/notebooks/OrderLens.ipynb) · [Run it locally](#run-it-locally) · [Read the evaluation](reports/RUN_SUMMARY.md)

## Where the model earns its place

I used the same weekly review budget for every approach. The simplest rule puts the order with the shortest time between purchase and promised delivery first. The learned policy chooses among four candidates on earlier orders, then ranks the next period. Random review gives a third point of comparison.

| Late deliveries found at 10% weekly capacity | Selected model | Shortest promise | Random, expected |
| --- | ---: | ---: | ---: |
| Mean of five chronological windows | **23.23%** | 11.50% | 10.03% |
| Latest 20% of eligible approvals | 16.67% | **26.64%** | 10.03% |

The model beat the rule in four of five windows. The rule won the fifth. The separate comparison on the latest 20% tells a similar story. Across the latest 19,279 approvals, the selected logistic model and the rule each reviewed 1,935 orders. The model found 112 of the 672 late deliveries. The rule found 179, or **67 more with the same staffing**. The dashboard’s Drift tab lets you inspect when that gap opened and how the delivery promises changed.

![Late deliveries identified by the model and the shortest-promise rule in each rolling window](reports/figures/rolling.png)

Each percentage measures **recall**, the share of all late deliveries that made the queue. I pool weekly counts within each window, then give the five windows equal weight. The latest-20% comparison overlaps those windows. I examined both during development, so they describe this historical replay. [Window-level results](reports/rolling.csv) · [Weekly counts](reports/weekly.csv)

## Follow one order

Open **Review queue**, select **09 Jul 2018**, and leave capacity at **10%**. Choose a rank below the queue to see the seller’s delivery history, the actual arrival date, and which inputs pushed the model score up or down. Then raise capacity to **20%** and check how many more late orders the extra reviews buy.

![Order-level explanation in Streamlit, with seller history and the largest positive and negative contributions to the score](docs/screenshots/order-explanation.webp)

A seller with one late delivery out of one has a raw late rate of 100%. I wanted to know how much that single observation should count. I trained each model twice. One version used the raw seller rate. The other blended it with the marketplace rate, giving the marketplace history the weight of 20 deliveries. For logistic regression, smoothing raised recall on the latest period from **16.67% to 17.56%**, while its mean rolling recall fell from **23.42% to 23.06%**. The comparison in the app lets you see whether smoothing actually moves an order across the review cutoff.

<details>
<summary><strong>See the other dashboard views</strong></summary>

| View | What to look for |
| --- | --- |
| [Overview](docs/screenshots/overview.webp) | Compare a single week’s late rate with the volume-weighted four-week trend. |
| [Explore](docs/screenshots/explore.webp) | Compare categories and destinations. Raise the minimum order count to see which patterns survive. |
| [Predict & explain](docs/screenshots/scenario.webp) | Enter a hypothetical order, change its promised days and compare the two scores. |
| [Drift](docs/screenshots/drift.webp) | Track the median delivery promise and compare the model’s weekly catches with the rule’s. |
| [Evaluation](reports/RUN_SUMMARY.md) | Inspect the rolling windows, candidate models and seller-history experiment. |

</details>

## From checkout to the review queue

![OrderLens pipeline from Olist tables through approval-time features, model selection and the weekly queue](docs/flow.svg)

1. **Build one row per order.** DuckDB joins seven Olist tables. Items and payments are aggregated before joining so a split payment cannot multiply an order’s value. The SQL pipeline checks order counts, item value and payment totals against the source tables. Of 99,441 orders, 96,401 had the timestamps and outcomes needed for replay. [Order-building SQL](sql/build_orders.sql) · [Cohort and checks](src/data.py)
2. **Reconstruct what was known at approval.** The 25 inputs cover the promise, route, basket, payment and delivery history. A seller’s history changes when a previous order arrives. A package still in transit contributes no outcome, even if its purchase happened months earlier. Delivery after the promised calendar date counts as late. [Feature definitions](src/features.py)
3. **Choose a model on earlier dates.** Logistic regression and XGBoost each use raw and smoothed seller history. Selection uses recall at the review budget, with average precision as the tiebreaker. Training uses only outcomes recorded by the cutoff. The five-window backtest repeats selection using earlier data for each window. [Model and split code](src/models.py) · [Time-split diagram](docs/time_split.svg)
4. **Spend the weekly budget.** At the close of each week, orders are ranked by raw model score. Ten percent of the week’s orders, rounded up, enter the queue. Order ID breaks ties. Recorded outcomes then show which late deliveries the team would have seen. [Ranking and metrics](src/metrics.py)

## Run it locally

Use Python 3.12. Download the original **Brazilian E-Commerce Public Dataset by Olist** from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Keep the ZIP intact and save it as `archive.zip` in the cloned project directory. The input files and trained model stay local.

```bash
git clone https://github.com/leolaleo/OrderLens.git
cd OrderLens
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. Then install the dependencies, train and launch the app.

```bash
python -m pip install -r requirements.txt
python -m src.train real --archive archive.zip
python -m pytest -q
python -m streamlit run app/app.py
```

Open [localhost:8501](http://localhost:8501) while Streamlit is running. Training writes the model and the order-level files the app loads into `reports/artifacts/`. To fetch Olist v2 automatically, run `python -m src.train real` in place of the archive command. [Data setup](data/README.md)

I reran the pipeline from the original ZIP on Python 3.12. The input fingerprint and all evaluation results matched the saved run, and all 20 tests passed, including the dashboard controls and saved queue metrics.

**Prefer a notebook?** Open the [Colab walkthrough](https://colab.research.google.com/github/leolaleo/OrderLens/blob/main/notebooks/OrderLens.ipynb) in a fresh CPU runtime. Section 6 fits the candidates, section 10 traces a single order, and section 18 launches Streamlit inside the session. If the automatic download fails, upload `archive.zip` to `/content/` and rerun the data-loading cell.

## What I’d check before using the queue

- **Who is missing?** The replay needs a recorded delivery date. Near the end of the dataset, slow packages had less time to arrive. The final weeks can therefore favor faster deliveries.
- **When could someone act?** Features are computed at approval, but the replay fills its queue when the week closes. A daily intervention would need a daily budget and a new evaluation. Payment details, shipping deadlines and the delivery promise are assumed to be available at approval.
- **What does a score mean?** The queue uses scores for ranking. Changing the promise in the scenario tool changes the model input. It cannot establish that a later promise would prevent a delay. Likewise, finding six late orders tells us who received attention. Measuring whether that attention helped would require intervention data.

**Built by Abhirami Kathirvel.** [Portfolio](https://abhirami-kathirvel.netlify.app/) · [Data by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) · [Run metadata and input fingerprint](reports/results.json)
