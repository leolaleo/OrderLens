"""Train OrderLens from the project root with python -m src.train real."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import cohort, get_data, order_table
from src.features import features, histories
from src.models import backtest, compare, select, split
from src.report import evaluate, save, summary_text


def run(mode="real", archive=None):
    folder = get_data(mode, archive)
    orders, evidence, audit = cohort(order_table(folder))
    print(f"{mode} | {audit['eligible']:,} eligible orders", flush=True)
    h = histories(orders, evidence)
    variants = {"Raw": features(orders, h, False), "Smoothed": features(orders, h, True)}
    parts = split(orders)
    models, validation = compare(orders, variants, parts["train"], parts["choice"])
    selected = select(validation)
    print("Validation winner", *selected, flush=True)
    assessment = evaluate(orders, h, variants, parts, models, selected)
    print("Evaluating five windows...", flush=True)
    folds = backtest(orders, variants)
    return save(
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
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["real", "synthetic"], default="real")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    print(summary_text(run(args.mode, args.archive)))
