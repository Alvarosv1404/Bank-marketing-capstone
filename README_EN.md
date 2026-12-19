# Bank Term-Deposit Subscription Prediction

This project provides a web service that estimates whether a bank customer will subscribe to a term deposit after a telephone marketing campaign.

**Live service:** https://bank-marketing-capstone.vercel.app

[![Python](https://img.shields.io/badge/Python-3.13%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-black)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED)](https://www.docker.com/)
[![Vercel](https://img.shields.io/badge/Vercel-live-black)](https://bank-marketing-capstone.vercel.app)

## 1. Problem description

Portuguese bank marketing calls are costly because each call consumes an agent's time. The historical conversion rate is only 11.7%, so contacting every customer is inefficient.

The goal is to predict the binary target `y` (`yes` or `no`) using customer information known before the call. The resulting probabilities allow the sales team to prioritize clients with the greatest estimated likelihood of subscribing.

This is a screening and prioritization tool, not an automatic decision system or a definitive diagnosis.

## 2. Dataset

The project uses the UCI **Bank Marketing** dataset:

- Source: https://archive.ics.uci.edu/dataset/222/bank+marketing
- Included file: `data/bank-full.csv`
- Rows: 45,211
- Predictors: 15
- Target: `y`
- Positive cases: 11.7% (5,289)
- Missing values: 0

The variable `duration` is intentionally excluded. It is only known after the call, so including it would create target leakage and a model that is unrealistic for production use.

## 3. Exploratory data analysis

The notebook includes:

- Target-class balance
- Numeric ranges and distributions
- Missing-value checks
- Categorical frequencies and conversion rates
- Numeric correlation analysis
- Leakage analysis for `duration`
- Permutation feature importance
- Comparison of model behavior on the held-out test set

## 4. Model training

The training script compares:

- Logistic Regression
- Random Forest
- Histogram Gradient Boosting

Models are tuned with `GridSearchCV`, using stratified 5-fold cross-validation and ROC AUC as the selection metric.

| Model | Best parameters | CV ROC AUC | Test ROC AUC | Test PR AUC | Accuracy | Recall (yes) | F1 (yes) |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `C=0.1`, `class_weight="balanced"` | 0.7639 | 0.7725 | 0.4088 | 0.7542 | 0.6352 | 0.3768 |
| Random Forest | `max_depth=15`, `min_samples_leaf=5`, `class_weight="balanced"` | 0.7949 | 0.8033 | 0.4508 | 0.8293 | 0.6144 | 0.4571 |
| **Gradient Boosting** | `learning_rate=0.05`, `max_iter=200`, `max_leaf_nodes=31`, `class_weight="balanced"` | **0.7977** | **0.8052** | **0.4678** | 0.8252 | 0.6437 | 0.4628 |

Gradient Boosting is selected because it achieves the best mean cross-validation ROC AUC.

## 5. Project structure

```text
README.md
README_EN.md
notebook.ipynb
train.py
app.py
download_data.py
requirements.txt
requirements-dev.txt
Dockerfile
vercel.json
data/bank-full.csv
model/bank_pipeline.joblib
model/metrics.json
docs/
```

## 6. Reproducible setup

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The dataset is committed in `data/bank-full.csv`, so no download is normally required.

To download it again:

```bash
python download_data.py
```

## 7. Train the model

```bash
python train.py
```

This recreates:

- `model/bank_pipeline.joblib`
- `model/metrics.json`

## 8. Run the notebook

```bash
pip install -r requirements-dev.txt
python -m jupyter notebook notebook.ipynb
```

To execute it fully and verify reproducibility:

```bash
python -m jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook.executed.ipynb
```

## 9. Run the web service locally

```bash
python app.py
```

Open http://localhost:9696.

Health check:

```bash
curl http://localhost:9696/health
```

Example prediction request:

```bash
curl -X POST http://localhost:9696/predict \
  -H "Content-Type: application/json" \
  -d '{"age":58,"job":"management","marital":"married","education":"tertiary","default":"no","balance":2143,"housing":"yes","loan":"no","contact":"cellular","day":5,"month":"mar","campaign":1,"pdays":-1,"previous":0,"poutcome":"success"}'
```

PowerShell equivalent:

```powershell
$body = @{age=58; job="management"; marital="married"; education="tertiary"; default="no"; balance=2143; housing="yes"; loan="no"; contact="cellular"; day=5; month="mar"; campaign=1; pdays=-1; previous=0; poutcome="success"} | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:9696/predict -Method Post -Body $body -ContentType "application/json"
```

## 10. Docker

Build the image:

```bash
docker build -t bank-marketing-capstone .
```

Run the container:

```bash
docker run --rm -p 9696:9696 bank-marketing-capstone
```

Then open http://localhost:9696 or check:

```bash
curl http://localhost:9696/health
```

The container includes a Docker health check that calls `/health`.

## 11. Cloud deployment

The service is deployed on Vercel:

https://bank-marketing-capstone.vercel.app

To deploy it yourself:

1. Sign in to Vercel with GitHub.
2. Import this repository.
3. Keep the detected Python/Flask configuration.
4. Deploy the project.
5. Use the public URL to test `/health` and `/predict`.

The repository also includes `vercel.json` and a Dockerfile, so the application can be deployed on Vercel or on another container platform.

## 12. Limitations

- The data is from a Portuguese bank and covers 2008-2010.
- Positive-case precision is limited because the target is highly imbalanced.
- The model should prioritize candidates, not make automatic decisions.
- Probabilities are not calibrated.
- The model may require retraining for different countries, time periods, or campaigns.
