from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 24, n)
    temp = 24 + 8 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 2, n)
    occupants = rng.integers(0, 6, n)
    weekend = rng.integers(0, 2, n)
    kw = (0.3 + 0.12 * occupants + 0.05 * np.clip(temp - 26, 0, None) ** 1.5
          + 0.6 * ((hour >= 18) & (hour <= 22)) + 0.2 * weekend + rng.normal(0, 0.08, n))
    return pd.DataFrame(dict(hour=hour, temp=temp, occupants=occupants, weekend=weekend, kw=kw))


df = pd.read_csv("energy.csv") if Path("energy.csv").exists() else synthetic()
X, y = df.drop(columns="kw"), df["kw"]
models = {
    "Linear": LinearRegression(),
    "DecisionTree": DecisionTreeRegressor(max_depth=8),
    "RandomForest": RandomForestRegressor(n_estimators=200, n_jobs=-1),
    "GradientBoost": GradientBoostingRegressor(),
    "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(7)),
    "SVR": make_pipeline(StandardScaler(), SVR(C=3)),
}
cv = KFold(5, shuffle=True, random_state=0)
scores = {n: cross_val_score(m, X, y, cv=cv, scoring="r2") for n, m in models.items()}
for n, s in sorted(scores.items(), key=lambda kv: -kv[1].mean()):
    print(f"{n:14s} R² = {s.mean():.3f} ± {s.std():.3f}")

best = max(scores, key=lambda n: scores[n].mean())
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
m = models[best].fit(Xtr, ytr)
pred = m.predict(Xte)
print(f"\nbest: {best}  test R²={r2_score(yte, pred):.3f}  MAE={mean_absolute_error(yte, pred):.3f} kW")
joblib.dump(m, "energy_model.joblib")
