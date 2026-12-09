# Monitoring report

Synthetic demo unless external CSV windows supplied.
Demo latency covers feature creation and prediction, excluding SHAP and HTTP.
Demo injects telemetry drift after scoring; performance is on original test scores.

Alerts: amount_ratio, merchant_risk, customer_frequency

| Signal | PSI | KS statistic | Missing delta |
|---|---:|---:|---:|
| log_amount | 0.0037 | 0.012666666666666666 | 0.0000 |
| amount_ratio | 1.4284 | 0.475 | 0.0000 |
| transactions_10m | 0.0008 | 0.0075 | 0.0000 |
| transactions_1h | 0.0007 | 0.009833333333333333 | 0.0000 |
| spending_velocity | 0.0021 | 0.017666666666666667 | 0.0000 |
| log_seconds_since_previous | 0.0032 | 0.0105 | 0.0000 |
| new_device | 0.0007 | 0.008333333333333333 | 0.0000 |
| unusual_location | 0.0003 | 0.006333333333333333 | 0.0000 |
| unusual_hour | 0.0006 | 0.010833333333333334 | 0.0000 |
| merchant_risk | 0.0027 | 0.01603030303030303 | 0.0833 |
| category_risk | 0.0001 | 0.003 | 0.0000 |
| log_account_age | 0.0100 | 0.019833333333333335 | 0.0000 |
| customer_frequency | 0.2590 | 0.16916666666666666 | 0.0000 |
| amount_deviation | 0.0057 | 0.02 | 0.0000 |
| cross_border | 0.0002 | 0.004166666666666667 | 0.0000 |
| online_channel | 0.0001 | 0.004833333333333334 | 0.0000 |
| ip_country_mismatch | 0.0004 | 0.004333333333333333 | 0.0000 |
| score | 0.0038 | 0.028166666666666666 | 0.0000 |

```json
{
  "alerts": [
    "amount_ratio",
    "merchant_risk",
    "customer_frequency"
  ],
  "volume_rate_change": -0.0038818421641299006,
  "latency": {
    "p50_ms": 4.414372500008312,
    "p95_ms": 5.027711049986293
  },
  "score_distribution": {
    "count": 6000.0,
    "mean": 0.02116683143564941,
    "std": 0.05337262248568466,
    "min": 0.0017656442491938448,
    "25%": 0.00572369799835859,
    "50%": 0.008898139182414062,
    "75%": 0.015933779541933174,
    "max": 0.7363755539889735
  },
  "label_coverage": 1.0,
  "eventual_performance": {
    "brier_score": 0.02106701404611081,
    "log_loss": 0.09452290038830498,
    "roc_auc": 0.7795258202375432,
    "average_precision": 0.23021647756040522,
    "precision": 0.296969696969697,
    "recall": 0.3333333333333333,
    "f1": 0.3141025641025641,
    "fraud_detection_rate": 0.3333333333333333,
    "false_positive_rate": 0.019818896292499572,
    "confusion_matrix": [
      [
        5737,
        116
      ],
      [
        98,
        49
      ]
    ]
  }
}
```