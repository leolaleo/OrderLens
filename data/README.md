# Data

[Olist · Brazilian E-Commerce Public Dataset, version 2](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce/versions/2)

The project reads the original CSVs locally. See the dataset page for attribution and usage terms. The release contains aggregate reports, with the raw data excluded.

## Input options

1. Run `python -m src.train real` to fetch version 2 with KaggleHub.
2. Alternatively, run `python -m src.train real --archive archive.zip` with the original Kaggle archive.
3. For an existing download, copy the seven files listed in [src/config.py](../src/config.py) to `data/raw_real/`.

The join uses orders, customers, order items, products, sellers, payments and category translations. [The SQL](../sql/build_orders.sql) chooses the highest-priced item to identify the primary seller and category. Ties go to the lowest item number.

## Reproduction

- `reports/results.json` records the input hash, split dates, seed and core software versions.
- `reports/artifacts/` holds the local fitted model, order-level extracts and test inputs. Rerun training to rebuild these files.
- `data/raw_synthetic/` is reserved for generated tests.
