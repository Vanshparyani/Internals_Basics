# BallotCast MLOps — CIE Lab (mlops-cie-209)

**USN:** 1BM23AI241 | **Course:** 24AM6AEMLO | **Date:** 04 May 2026

## Setup

```bash
pip install -r requirements.txt
```

## Run All Tasks in Order

### Task 1 — Experiment Tracking & Model Comparison
```bash
python src/train.py
# Output: results/step1_s1.json, models/best_model.pkl
```

### Task 2 — Docker CLI Predictor
```bash
# Build
docker build -t ballotcast-predictor:v1 .

# Test
docker run ballotcast-predictor:v1 \
  --constituency_population 300034 \
  --candidates_count 8 \
  --literacy_rate 77.6 \
  --is_urban 1
# Output: results/step2_s3.json (written inside container; also printed to stdout)
```

### Task 3 — FastAPI Serving
```bash
python src/api.py
# Runs on http://localhost:9000
# GET  /health  → {"status":"operational","service":"BallotCast API"}
# POST /infer   → {"prediction": <float>}
# Output: results/step3_s4.json (saved on startup)
```

### Task 4 — Retraining Pipeline
```bash
python src/retrain.py
# Output: results/step4_s8.json
```

## Repository Structure

```
Internals_Basics/
└── MLOPs_Lab_CIE/
    ├── data/
    │   ├── training_data.csv
    │   └── new_data.csv
    ├── src/
    │   ├── train.py          # Task 1
    │   ├── predict_cli.py    # Task 2
    │   ├── api.py            # Task 3
    │   └── retrain.py        # Task 4
    ├── models/
    │   ├── best_model.pkl
    │   └── best_model_meta.json
    ├── results/
    │   ├── step1_s1.json
    │   ├── step2_s3.json
    │   ├── step3_s4.json
    │   └── step4_s8.json
    ├── requirements.txt
    ├── Dockerfile
    └── .gitignore
```
