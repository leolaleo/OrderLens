"""Olist input tables, order grain and outcome dates."""

import hashlib
import shutil
from pathlib import Path
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd

from src.config import DATASET, OLIST_FILES, RAW_REAL_DIR, RAW_SYNTH_DIR, ROOT


def get_data(mode="real", archive=None):
    if mode == "synthetic":
        from src.synth import generate

        generate(out_dir=RAW_SYNTH_DIR)
        return RAW_SYNTH_DIR
    if mode != "real":
        raise ValueError("Choose real or synthetic.")
    dest = RAW_REAL_DIR
    dest.mkdir(parents=True, exist_ok=True)
    names = list(OLIST_FILES.values())
    if archive:
        with ZipFile(archive) as z:
            members = {Path(f).name: f for f in z.namelist() if "__MACOSX/" not in f}
            if not set(names).issubset(members) or "SYNTHETIC_DATA.txt" in members:
                raise ValueError("Expected the seven original Olist tables.")
            for name in names:
                with z.open(members[name]) as src, (dest / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    if not all((dest / f).is_file() for f in names):
        import kagglehub

        try:
            folder = Path(kagglehub.dataset_download(DATASET))
            for name in names:
                shutil.copyfile(next(folder.rglob(name)), dest / name)
        except Exception as error:
            raise RuntimeError(
                "Download Olist v2 and place the seven CSV files in data/raw_real/."
            ) from error
    if (dest / "SYNTHETIC_DATA.txt").exists():
        raise ValueError("Synthetic marker in data/raw_real/. Check the source.")
    return dest


def fingerprint(folder):
    digest = hashlib.sha256()
    for name in sorted(OLIST_FILES.values()):
        digest.update(name.encode())
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()


def late_label(delivered, promised):
    known = delivered.notna() & promised.notna()
    # A package delivered at 6 pm on the promised day is still on time.
    return (delivered.dt.normalize() > promised.dt.normalize()).astype(float).where(known)


def order_table(folder):
    with duckdb.connect() as con:
        for name, file in OLIST_FILES.items():
            con.read_csv(str(folder / file), sample_size=-1).create_view(name)
        rows = con.execute((ROOT / "sql/build_orders.sql").read_text()).df()
        total = con.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        if len(rows) != total or rows.order_id.nunique() != total:
            raise ValueError("Join changed the order grain.")
        for table, field, rebuilt in [
            ("order_items", "price", "gross_item_value"),
            ("payments", "payment_value", "payment_value"),
        ]:
            raw = con.execute(f"SELECT sum({field}) FROM {table}").fetchone()[0]
            if not np.isclose(raw, rows[rebuilt].sum(), rtol=0, atol=0.01):
                raise ValueError(f"Unreconciled total in {table}")
    for name in (
        "order_delivered_customer_date",
        "order_approved_at",
        "order_purchase_timestamp",
        "order_estimated_delivery_date",
        "max_shipping_limit_date",
    ):
        rows[name] = pd.to_datetime(rows[name], errors="coerce").astype("datetime64[ns]")
    rows["is_late"] = late_label(
        rows.order_delivered_customer_date, rows.order_estimated_delivery_date
    )
    return rows.sort_values("order_id").reset_index(drop=True)


def cohort(rows):
    purchase, approval, delivery = (
        rows.order_purchase_timestamp,
        rows.order_approved_at,
        rows.order_delivered_customer_date,
    )
    invalid = (delivery < approval) | (delivery < purchase) | (approval < purchase)
    # Assign the first matching reason so excluded orders count only once.
    reasons = np.select(
        [invalid, approval.isna(), rows.is_late.isna(), purchase.isna()],
        ["Invalid chronology", "No approval", "No delivery outcome", "No purchase time"],
        default="Eligible",
    )
    counts = pd.Series(reasons).value_counts().to_dict()
    audit = {
        "orders": len(rows),
        "observed": int(rows.is_late.count()),
        "observed_rate": float(rows.is_late.mean()),
        "counts": counts,
        "eligible": int((reasons == "Eligible").sum()),
    }
    # The history can include a recorded delivery even if its approval time is missing.
    evidence = rows.loc[~invalid & rows.is_late.notna()].copy()
    orders = rows.loc[reasons == "Eligible"].copy().reset_index(drop=True)
    audit["status_conflicts"] = int(orders.order_status.ne("delivered").sum())
    orders["is_late"] = orders.is_late.astype(int)
    orders["week"] = orders.order_approved_at.dt.to_period("W").dt.start_time
    return orders, evidence, audit
