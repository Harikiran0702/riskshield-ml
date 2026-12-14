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
| amount_ratio_capped | 0.0012 | 0.0095 | 0.0000 |
| transactions_10m_capped | 0.0008 | 0.0075 | 0.0000 |
| new_account | 0.0002 | 0.002 | 0.0000 |
| score | 0.0038 | 0.020666666666666667 | 0.0000 |

```json
{
  "alerts": [
    "amount_ratio",
    "merchant_risk",
    "customer_frequency"
  ],
  "volume_rate_change": -0.0038818421641299006,
  "latency": {
    "p50_ms": 3.6785304999966684,
    "p95_ms": 3.8996154000059846
  },
  "score_distribution": {
    "count": 6000.0,
    "mean": 0.021413037894529207,
    "std": 0.057652084328530015,
    "min": 0.0011392127396014356,
    "25%": 0.005668307069507281,
    "50%": 0.009057028178202468,
    "75%": 0.016545512873945588,
    "max": 0.9260907527674298
  },
  "label_coverage": 1.0,
  "eventual_performance": {
    "brier_score": 0.02077642846408777,
    "log_loss": 0.09157738739565559,
    "roc_auc": 0.8082220757771756,
    "average_precision": 0.25975968798410065,
    "precision": 0.22304832713754646,
    "recall": 0.40816326530612246,
    "f1": 0.28846153846153844,
    "fraud_detection_rate": 0.40816326530612246,
    "false_positive_rate": 0.03570818383734837,
    "confusion_matrix": [
      [
        5644,
        209
      ],
      [
        87,
        60
      ]
    ]
  }
}
```