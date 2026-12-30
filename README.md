# PhishGuard API

Explainable phishing and scam message detection microservice built with `scikit-learn`, `FastAPI`, `Pydantic`, and `Docker`.

## Key Engineering Highlights
- **Hybrid Feature Pipeline (`src/features.py`):** Combines word n-grams `(1, 2)`, character n-grams `char_wb (3, 5)` (catches obfuscated tokens such as `paypa1-secure`), and custom domain security signals (`DomainSignalExtractor`).
- **Model Comparison & Leak-Free Threshold Tuning (`src/train.py`):** Benchmarks balanced `LogisticRegression` vs. calibrated `LinearSVC` with 5-fold stratified CV (`average_precision` / PR-AUC), then tunes the decision threshold on **out-of-fold CV probabilities** (`cross_val_predict`) to satisfy a target minimum precision (`>= 0.90`) without leaking the test set.
- **Per-Prediction Explainability (`src/explain.py`):** Returns `top_trigger_terms` (from weighted linear feature contributions) and human-readable `triggered_flags` (`contains_url`, `contains_ip_url`, `urgency_language`, `obfuscated_brand_token`, etc.).
- **Production Service (`src/app.py`):** Stateless FastAPI service with `lifespan` artifact loading, `GET /health`, `GET /model-info`, `POST /predict`, and `POST /batch-predict`.

## Verified Results (Sample Dataset: 100 Messages, 75 Train / 25 Test)
- **Selected model:** `logistic_regression` (5-fold CV PR-AUC: `0.9964 ± 0.0071`)
- **Tuned threshold (OOF, target precision ≥ 0.90):** `0.595`
- **Test metrics at tuned threshold:** PR-AUC `0.9627` | ROC-AUC `0.9551` | Precision `1.0000` | Recall `0.8333` | F1 `0.9091` | FPR `0.0000`
- **Comparison at default `0.50` threshold:** Precision `0.9091` | Recall `0.8333` | F1 `0.8696`
- **Confusion matrix (tuned):** `TN=13, FP=0, FN=2, TP=10`
- **Tests:** 7/7 passing (`python -m unittest discover -s tests -v`)

> Note: Swap in a larger public dataset (e.g., UCI SMS Spam or Enron/phishing CSV) anytime with `--data`, `--text-col`, and `--label-col`.

## Screenshots

### Interactive Swagger UI (`/docs`)
![PhishGuard API Swagger UI](docs/swagger-ui.png)

### Live API Demo & Passing Tests
![PhishGuard API Live Demo](docs/live-demo.png)

## Quickstart
```powershell
pip install -r requirements.txt
python -m src.train
uvicorn src.app:app --reload --port 8000
```

Run with a custom CSV dataset:
```powershell
python -m src.train --data path/to/phishing.csv --text-col text --label-col label --min-precision 0.92
```

Run tests:
```powershell
python -m unittest discover -s tests -v
```

Sample request:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "URGENT: Verify password at http://paypa1-secure.com/login immediately."}'
```

Docker:
```bash
docker build -t phishguard-api .
docker run -p 8000:8000 phishguard-api
```
