# RiskShield ML

A transaction fraud detection service built with Python, scikit-learn, XGBoost, and FastAPI. Each request returns a fraud probability, a risk decision, and the main contributing factors.

The project uses reproducible synthetic data.

## Features

- Logistic Regression and XGBoost with temporal validation and probability calibration
- Transaction amount, spending history, velocity, device, location, and account-age features, including saturating (capped) versions of amount ratio and velocity
- Cost-based APPROVE, REVIEW, and DECLINE decisions with an analyst review-capacity limit
- Authenticated single and batch scoring
- SQLite audit storage, duplicate protection, and delayed fraud labels
- Data drift monitoring and rolling model evaluation

## Installation

Requires Python 3.12. Commands below use PowerShell.

```powershell
git clone https://github.com/Harikiran0702/riskshield-ml.git
cd riskshield-ml
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

On Linux or macOS, use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

## Training

Run these commands before starting the API or building the Docker image. They create the dataset, trained model, and evaluation reports locally.

```bash
python scripts/generate_data.py
python scripts/train.py
python scripts/evaluate.py
```

Models use earlier transactions for training and later transactions for calibration, threshold selection, and testing. Historical features exclude the current transaction and future activity.

## API

Generate a key once with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Use that same key in both terminals below.

In the server terminal:

```powershell
$env:RISKSHIELD_API_KEY = Read-Host "API key"
uvicorn riskshield.api.main:app --host 127.0.0.1 --port 8000
```

Requests require the `X-API-Key` header. Keep keys out of source control. See [configuration](docs/hardening.md) for environment settings and Docker persistence.

In a second terminal, from the project directory:

```powershell
$env:RISKSHIELD_API_KEY = Read-Host "API key"
curl.exe -X POST http://127.0.0.1:8000/score -H "X-API-Key: $env:RISKSHIELD_API_KEY" -H "Content-Type: application/json" --data-binary "@data/sample/transaction.json"
```

Responses include `fraud_probability`, `risk_band`, `decision`, `reason_codes`, `model_version`, and `scoring_latency_ms`.

| Endpoint | Description |
|---|---|
| `GET /health` | Service readiness |
| `GET /model-info` | Model metadata and decision thresholds |
| `POST /score` | Single transaction scoring |
| `POST /score/batch` | Batch scoring, up to 100 transactions |
| `POST /labels` | Record a fraud label for a scored transaction |

## Results

Measured on 6,000 held-out transactions from a dataset of 30,000 synthetic transactions. Precision and recall use each model's selected review threshold.

<!-- RESULTS START -->
| Model | Average Precision | ROC-AUC | Precision | Recall | Reviewed | Declined |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.2598 | 0.8082 | 0.2230 | 0.4082 | 4.4% | 5 |
| XGBoost | 0.2330 | 0.7829 | 0.2180 | 0.3946 | 4.4% | 4 |

**Logistic Regression** was selected because it had the lowest estimated cost on the validation data.

Its review threshold is **0.062**, chosen as the cheapest threshold that keeps the review queue within capacity on validation data. Its decline threshold is **0.633**, the calibrated probability above which declining costs less than reviewing. It declined 5 test transactions, of which 5 were fraud.
<!-- RESULTS END -->

Detailed metrics are available in [reports](reports/).

### Decision policy

- **Decline threshold.** With calibrated probabilities, declining costs `false_decline_cost × (1 − p)` and reviewing costs `review_cost + fraud_cost × review_miss_rate × p`. Declining is cheaper above `p = 0.633` with the configured costs. The threshold is derived from costs rather than fitted to the few validation transactions with very high scores, which previously pushed it to 1.0, so nothing was ever declined.
- **Review threshold.** The cheapest threshold whose review queue stays within `max_review_rate` (5% of traffic by default) on validation data.

Without a capacity limit, the configured costs ($500 per missed fraud vs. $5 per review) make it "optimal" to review about 20% of all transactions at under 10% precision, which no fraud team could staff. The limit trades a higher modeled cost for a workable queue. Validation results for the selected model at different capacities:

| Review capacity | Recall of flagged cases | Precision of flagged cases |
|---:|---:|---:|
| Unlimited (≈20% reviewed) | 0.76 | 0.08 |
| 10% | 0.63 | 0.14 |
| **5% (default)** | **0.53** | **0.22** |
| 3% | 0.41 | 0.30 |
| 1% | 0.25 | 0.50 |

Adjust `max_review_rate` in `src/riskshield/config/settings.json` to match analyst capacity.

## Monitoring and tests

```bash
python scripts/monitor.py
python scripts/backtest.py
pytest -q
ruff check .
ruff format --check .
```

## Docker

After training, with `RISKSHIELD_API_KEY` set:

```bash
docker compose up --build -d
```

The service runs as a non-root user and stores audit records in a persistent volume. Validation results are documented in [verification](docs/verification.md).

## Structure

```text
src/riskshield/   Data, features, models, API, decisioning, and monitoring
scripts/         Training, evaluation, and verification commands
tests/           Automated tests
reports/         Evaluation and verification results
data/sample/     Example transaction request
```

Generated data, model artifacts, databases, and secrets are excluded from Git.

## Limitations

Synthetic results do not establish performance on real payments. The synthetic labels include noise the model cannot observe, which caps achievable average precision. The service expects precomputed customer history, and SQLite storage is intended for local use. The rate limit is a single per-process window shared by all callers, so one busy client can exhaust it for others. Distributed feature storage and deployment infrastructure are outside the current scope.

## License

[MIT](LICENSE)
