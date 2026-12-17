"""Experiment settings and file locations."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RAW_REAL_DIR = ROOT / "data/raw_real"
RAW_SYNTH_DIR = ROOT / "data/raw_synthetic"
SEED = 42
BUDGET = 0.10
PRIOR_WEIGHT = 20
MIN_WEEK = 30
DATASET = "olistbr/brazilian-ecommerce/versions/2"

OLIST_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}
