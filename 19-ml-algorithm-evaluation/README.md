# Evaluating ML Algorithms: Energy Consumption Prediction

**Level:** Intermediate

Compares Linear Regression, Decision Tree, Random Forest, Gradient Boosting, KNN and SVR with 5-fold cross-validation on power-meter data (load your own `energy.csv` from the Pi energy meter, or it generates a realistic synthetic dataset), then trains the best and saves it.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `main.py`

## Run
```bash
python main.py
```
