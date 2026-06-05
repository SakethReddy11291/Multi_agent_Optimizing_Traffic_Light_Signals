"""
train_models.py
Trains prediction models for:
  1. MTT prediction (regression) - given traffic conditions -> MTT in seconds
  2. Algorithm recommendation (classification) - given conditions -> best algorithm
  3. Signal timing optimizer - given conditions -> optimal green time

All models saved to models/ as joblib files + metadata JSON.
"""

import json, random, math
import numpy as np
import pandas as pd
from pathlib import Path

ROOT     = Path(__file__).parent.resolve()
DATA_DIR = ROOT / "data"
MDL_DIR  = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MDL_DIR.mkdir(exist_ok=True)

random.seed(42)
np.random.seed(42)

# ── Hour-of-day traffic intensity profile (Florence-like) ─────────────────────
def hour_intensity(h):
    return max(0.1, 0.3 + 0.7*(
        0.9*math.exp(-0.5*((h-8.5)/1.5)**2) +
        0.85*math.exp(-0.5*((h-18)/1.5)**2) +
        0.25*math.exp(-0.5*((h-13)/1.5)**2)
    ))

# ── Weather multiplier ─────────────────────────────────────────────────────────
WEATHER_MULT = {"clear":1.0, "rain":1.25, "heavy_rain":1.5, "fog":1.3}

# ── Webster delay formula ──────────────────────────────────────────────────────
def webster_delay(density, flow, velocity, green_ratio, cycle=60):
    sat = min(0.98, flow / (density * velocity + 1e-6))
    den = 2 * (1 - green_ratio * sat)
    return max(5, min(600, (cycle*(1-green_ratio)**2 / den) if den > 0.01 else 300))

# ── Algorithm performance multipliers (from paper results) ────────────────────
ALGO_BASE = {
    "SMART A":        0.62,
    "MADRL-FC PPO A": 0.74,
    "MADRL-FC DQN A": 0.80,
    "SADRL-FC DQN":   0.85,
    "SUMO Actuated":  0.98,
    "Webster":        1.30,
}

# Under heavy load PPO outperforms SMART
def algo_multiplier(algo, load, hour, n_trams):
    base = ALGO_BASE[algo]
    # Heavy load: PPO is best
    if load >= 1.8 and algo == "MADRL-FC PPO A": base *= 0.93
    if load >= 1.8 and algo == "SMART A":        base *= 1.05
    # Peak hours: SMART shines
    h_int = hour_intensity(hour)
    if h_int > 0.7 and algo == "SMART A":        base *= 0.95
    if h_int > 0.7 and algo == "Webster":        base *= 1.10
    # Trams: adjusted methods do best
    if n_trams > 0 and "A" in algo:              base *= 0.97
    if n_trams > 1 and algo == "SMART A":        base *= 0.96
    return base

# ── Generate synthetic training dataset ───────────────────────────────────────
N = 8000
rows = []
algos = list(ALGO_BASE.keys())
weathers = list(WEATHER_MULT.keys())

for _ in range(N):
    density     = random.uniform(0.05, 0.95)
    flow        = random.uniform(80, 1000)
    velocity    = random.uniform(8, 75)
    green_ratio = random.uniform(0.15, 0.85)
    hour        = random.randint(0, 23)
    load        = random.choice([1.0, 1.0, 1.0, 1.5, 1.5, 2.0])
    n_trams     = random.randint(0, 3)
    weather     = random.choice(weathers)
    phase       = random.randint(0, 3)  # 0-3 current phase index

    h_int   = hour_intensity(hour)
    w_mult  = WEATHER_MULT[weather]

    # Base delay from Webster
    base_delay = webster_delay(density, flow*load*h_int*w_mult, velocity, green_ratio)

    # Compute MTT per algorithm
    algo_mtts = {}
    for algo in algos:
        mult = algo_multiplier(algo, load, hour, n_trams)
        noise = random.gauss(0, base_delay * 0.06)
        algo_mtts[algo] = max(10, base_delay * mult * w_mult + noise)

    best_algo = min(algo_mtts, key=algo_mtts.get)

    # Optimal green time (longer at peak hours, more with higher demand)
    opt_green = min(45, max(15, int(20 + density*20 + h_int*10 + n_trams*3)))

    rows.append({
        "density":        round(density, 3),
        "flow_vph":       round(flow, 1),
        "velocity_kmh":   round(velocity, 1),
        "green_ratio":    round(green_ratio, 3),
        "hour":           hour,
        "load_factor":    load,
        "n_trams":        n_trams,
        "weather":        weather,
        "phase":          phase,
        "hour_intensity": round(h_int, 3),
        "weather_mult":   w_mult,
        "opt_green_time": opt_green,
        "best_algorithm": best_algo,
        **{f"mtt_{a.lower().replace(' ','_').replace('-','_')}": round(v, 1)
           for a, v in algo_mtts.items()},
        "mtt_best":       round(min(algo_mtts.values()), 1),
        "mtt_worst":      round(max(algo_mtts.values()), 1),
    })

df = pd.DataFrame(rows)
df.to_csv(DATA_DIR / "prediction_dataset.csv", index=False)
print(f"✓ Dataset: {len(df)} rows → data/prediction_dataset.csv")

# ── Train models using sklearn ────────────────────────────────────────────────
try:
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, accuracy_score
    import joblib
    HAS_SK = True
except ImportError:
    HAS_SK = False
    print("sklearn not found - using analytical models only")

FEATURES = ["density","flow_vph","velocity_kmh","green_ratio","hour",
            "load_factor","n_trams","hour_intensity","weather_mult","phase"]

if HAS_SK:
    X = df[FEATURES].values

    # ── 1. MTT regression (predict best achievable MTT) ───────────────────────
    y_mtt = df["mtt_best"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_mtt, test_size=0.2, random_state=42)
    mtt_model = GradientBoostingRegressor(n_estimators=120, max_depth=5, random_state=42)
    mtt_model.fit(X_tr, y_tr)
    mtt_mae = mean_absolute_error(y_te, mtt_model.predict(X_te))
    joblib.dump(mtt_model, MDL_DIR / "mtt_regressor.joblib")
    print(f"✓ MTT Regressor  MAE={mtt_mae:.1f}s → models/mtt_regressor.joblib")

    # ── 2. Per-algo MTT regressors ─────────────────────────────────────────────
    algo_models = {}
    for algo in algos:
        col = f"mtt_{algo.lower().replace(' ','_').replace('-','_')}"
        y_a = df[col].values
        m = RandomForestRegressor(n_estimators=80, max_depth=6, random_state=42, n_jobs=-1)
        m.fit(X, y_a)
        joblib.dump(m, MDL_DIR / f"mtt_{algo.replace(' ','_').replace('-','_')}.joblib")
        algo_models[algo] = m
    print(f"✓ Per-algo models ({len(algos)}) → models/")

    # ── 3. Best algorithm classifier ──────────────────────────────────────────
    le = LabelEncoder()
    y_cls = le.fit_transform(df["best_algorithm"])
    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y_cls, test_size=0.2, random_state=42)
    cls_model = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
    cls_model.fit(X_tr2, y_tr2)
    cls_acc = accuracy_score(y_te2, cls_model.predict(X_te2))
    joblib.dump(cls_model, MDL_DIR / "algo_classifier.joblib")
    joblib.dump(le,        MDL_DIR / "label_encoder.joblib")
    print(f"✓ Algorithm Classifier  Acc={cls_acc*100:.1f}% → models/algo_classifier.joblib")

    # ── 4. Signal timing optimizer ────────────────────────────────────────────
    y_opt = df["opt_green_time"].values
    opt_model = RandomForestRegressor(n_estimators=80, max_depth=5, random_state=42, n_jobs=-1)
    opt_model.fit(X, y_opt)
    joblib.dump(opt_model, MDL_DIR / "timing_optimizer.joblib")
    print(f"✓ Timing Optimizer → models/timing_optimizer.joblib")

    # ── Save metadata ─────────────────────────────────────────────────────────
    fi = dict(zip(FEATURES, mtt_model.feature_importances_))
    meta = {
        "features":       FEATURES,
        "algorithms":     algos,
        "label_classes":  list(le.classes_),
        "mtt_mae":        round(mtt_mae, 2),
        "cls_accuracy":   round(cls_acc * 100, 1),
        "n_train":        len(df),
        "feature_importance": {k: round(float(v), 4) for k, v in fi.items()},
        "has_sklearn":    True,
    }
else:
    meta = {
        "features":   FEATURES,
        "algorithms": algos,
        "has_sklearn": False,
        "note": "Using analytical Webster model (sklearn not available)"
    }

with open(MDL_DIR / "metadata.json", "w") as f:
    json.dump(meta, f, indent=2)
print(f"✓ Metadata → models/metadata.json")
print("\nAll models trained successfully!")
