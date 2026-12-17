# OrderLens | Evaluation

**Olist v2** · 96,401 eligible orders · 10% weekly capacity

## Late deliveries identified

| Evaluation | Model | Shortest promise | Random expectation |
| --- | ---: | ---: | ---: |
| Mean across five windows | 23.23% | 11.50% | 10.03% |
| Latest 20% | 16.67% | 26.64% | 10.03% |

- The selected policy beat the rule in 4 of 5 windows.
- Latest window selection was **Logistic / Raw**.
- Of 672 late orders, the model flagged 112 and the rule flagged 179.
- Within each window, recall pools weekly counts. Each rolling window has equal weight.

## Seller history

| Model / feature | Validation recall | Test recall | Mean rolling recall | Test AP |
| --- | ---: | ---: | ---: | ---: |
| Logistic / Raw | 24.72% | 16.67% | 23.42% | 0.0715 |
| Logistic / Smoothed | 24.16% | 17.56% | 23.06% | 0.0728 |
| XGBoost / Raw | 19.40% | 21.88% | 19.16% | 0.0918 |
| XGBoost / Smoothed | 18.94% | 25.15% | 18.66% | 0.0962 |

Only delivered orders with valid approval and promised dates enter the replay. These windows were examined during development. A flag does not establish that a delay was preventable.
