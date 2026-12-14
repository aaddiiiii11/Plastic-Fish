import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "plasticfish.db"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"
META_PATH = MODELS_DIR / "model_meta.json"
ACCURACY_REPORT_PATH = MODELS_DIR / "accuracy_report.json"

SURGE_TIERS = ["Low / Baseline", "Moderate Surge", "High Surge Alert"]


def classify_surge_tier(kg_values: np.ndarray) -> np.ndarray:
    arr = np.asarray(kg_values, dtype=float)
    return np.where(arr >= 200.0, "High Surge Alert", np.where(arr >= 135.0, "Moderate Surge", "Low / Baseline"))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    rainfall = df["rainfall_mm"].astype(float)
    tide = df["tide_m"].astype(float)
    dow = df["day_of_week"].astype(int)
    is_weekend = dow.isin([5, 6]).astype(int)
    rain_tide = rainfall * tide
    angle = 2.0 * np.pi * (dow % 7) / 7.0

    return pd.DataFrame({
        "rainfall_mm": rainfall,
        "tide_m": tide,
        "day_of_week": dow,
        "rain_tide_index": rain_tide,
        "is_weekend": is_weekend,
        "rain_x_weekend": rainfall * is_weekend,
        "log1p_rainfall": np.log1p(np.clip(rainfall, 0.0, None)),
        "tide_squared": tide ** 2,
        "monsoon_intensity": rain_tide * (1.0 + 0.25 * is_weekend),
        "day_sin": np.sin(angle),
        "day_cos": np.cos(angle),
    })


def load_training_dataframe() -> Tuple[pd.DataFrame, str]:
    frames = []
    sources_used = []

    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "surge_training_data" in tables:
            df_seed = pd.read_sql_query(
                "SELECT rainfall_mm, tide_m, day_of_week, plastic_kg FROM surge_training_data",
                conn,
            )
            if not df_seed.empty:
                frames.append(df_seed)
                sources_used.append("sqlite:surge_training_data")

        if "surge_observations" in tables:
            df_obs = pd.read_sql_query(
                "SELECT rainfall_mm, tide_m, day_of_week, actual_plastic_kg AS plastic_kg FROM surge_observations WHERE actual_plastic_kg IS NOT NULL",
                conn,
            )
            if not df_obs.empty:
                frames.append(df_obs)
                sources_used.append("sqlite:surge_observations")
        conn.close()

    if frames:
        combined = pd.concat(frames, ignore_index=True).dropna()
        if len(combined) >= 20:
            return combined, "+".join(sources_used)

    # Fallback synthetic coastal dataset when combined rows < 20
    rng = np.random.default_rng(42)
    n = 150
    rainfall = rng.uniform(0, 120, n)
    tide = rng.uniform(0.6, 3.8, n)
    dow = rng.integers(0, 7, n)
    weekend = np.isin(dow, [5, 6]).astype(float)
    plastic_kg = (
        45.0
        + 1.85 * rainfall
        + 24.0 * tide
        + 0.42 * rainfall * tide
        + 18.0 * weekend
        + rng.normal(0, 10.5, n)
    ).clip(10, None)

    return (
        pd.DataFrame({
            "rainfall_mm": rainfall,
            "tide_m": tide,
            "day_of_week": dow,
            "plastic_kg": plastic_kg,
        }),
        "synthetic_coastal_fallback_n150",
    )


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-6)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def run_accuracy_test(
    estimator: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_mae_kg: float,
    cv_rmse_kg: float,
    data_source: str,
) -> Dict[str, Any]:
    y_true = y_test.to_numpy(dtype=float)
    y_pred = np.asarray(estimator.predict(X_test), dtype=float)
    errors = y_pred - y_true
    abs_errors = np.abs(errors)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    medae = float(median_absolute_error(y_true, y_pred))
    mape = _safe_mape(y_true, y_pred)
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else 0.0

    # Surge tier classification accuracy test
    true_tiers = classify_surge_tier(y_true)
    pred_tiers = classify_surge_tier(y_pred)
    tier_acc = float(accuracy_score(true_tiers, pred_tiers) * 100.0)
    cm = confusion_matrix(true_tiers, pred_tiers, labels=SURGE_TIERS).tolist()
    report_dict = classification_report(
        true_tiers, pred_tiers, labels=SURGE_TIERS, output_dict=True, zero_division=0
    )

    high_mask_actual = true_tiers == "High Surge Alert"
    high_mask_pred = pred_tiers == "High Surge Alert"
    high_surge_recall = (
        float(np.mean(high_mask_pred[high_mask_actual]) * 100.0)
        if np.any(high_mask_actual)
        else 100.0
    )
    false_high_alarms = int(np.sum(high_mask_pred & (~high_mask_actual)))

    # Error slices on test set
    heavy_rain_mask = X_test["rainfall_mm"].to_numpy(dtype=float) >= 50.0
    high_tide_mask = X_test["tide_m"].to_numpy(dtype=float) >= 2.5
    weekend_mask = X_test["is_weekend"].to_numpy(dtype=int) == 1

    def slice_mae(mask: np.ndarray):
        if not np.any(mask):
            return None
        return {"count": int(np.sum(mask)), "mae_kg": round(float(np.mean(abs_errors[mask])), 2)}

    # Worst-case test residuals
    worst_idx = np.argsort(-abs_errors)[:5]
    worst_cases = [
        {
            "rainfall_mm": round(float(X_test.iloc[i]["rainfall_mm"]), 1),
            "tide_m": round(float(X_test.iloc[i]["tide_m"]), 2),
            "day_of_week": int(X_test.iloc[i]["day_of_week"]),
            "actual_kg": round(float(y_true[i]), 1),
            "predicted_kg": round(float(y_pred[i]), 1),
            "abs_error_kg": round(float(abs_errors[i]), 1),
        }
        for i in worst_idx
    ]

    return {
        "data_source": data_source,
        "test_samples": int(len(y_true)),
        "regression_metrics": {
            "cv_5fold_mae_kg": round(cv_mae_kg, 2),
            "cv_5fold_rmse_kg": round(cv_rmse_kg, 2),
            "test_mae_kg": round(mae, 2),
            "test_rmse_kg": round(rmse, 2),
            "test_medae_kg": round(medae, 2),
            "test_mape_pct": round(mape, 2),
            "test_r2": round(r2, 4),
        },
        "surge_alert_classification_test": {
            "tiers": SURGE_TIERS,
            "tier_accuracy_pct": round(tier_acc, 2),
            "high_surge_recall_pct": round(high_surge_recall, 2),
            "false_high_alarms": false_high_alarms,
            "confusion_matrix": cm,
            "per_tier_f1": {
                tier: round(float(report_dict.get(tier, {}).get("f1-score", 0.0)), 3)
                for tier in SURGE_TIERS
            },
        },
        "slice_diagnostics": {
            "heavy_rain_ge_50mm": slice_mae(heavy_rain_mask),
            "high_tide_ge_2_5m": slice_mae(high_tide_mask),
            "weekend": slice_mae(weekend_mask),
            "weekday": slice_mae(weekend_mask),
        },
        "top_5_worst_test_errors": worst_cases,
    }


def train_and_evaluate() -> Dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df, data_source = load_training_dataframe()

    X = build_features(df)
    y = df["plastic_kg"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.05, max_depth=4, subsample=0.9, random_state=42
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.05, max_depth=5, min_samples_leaf=10, random_state=42
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=220, max_depth=12, min_samples_leaf=2, n_jobs=-1, random_state=42
        ),
        "ExtraTreesRegressor": ExtraTreesRegressor(
            n_estimators=220, max_depth=12, min_samples_leaf=2, n_jobs=-1, random_state=42
        ),
        "RidgeBaseline": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    }

    n_splits = min(5, max(2, len(X_train)))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    best_name = None
    best_model = None
    best_cv_mae = float("inf")
    best_cv_rmse = float("inf")
    comparison: Dict[str, Any] = {}

    for name, est in candidates.items():
        mae_folds = -cross_val_score(est, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
        rmse_folds = np.sqrt(-cross_val_score(est, X_train, y_train, cv=cv, scoring="neg_mean_squared_error"))
        cv_mae = float(np.mean(mae_folds))
        cv_rmse = float(np.mean(rmse_folds))

        est.fit(X_train, y_train)
        preds_test = est.predict(X_test)
        test_mae = float(mean_absolute_error(y_test, preds_test))
        test_rmse = float(root_mean_squared_error(y_test, preds_test))
        test_r2 = float(r2_score(y_test, preds_test))

        comparison[name] = {
            "cv_mae_kg": round(cv_mae, 2),
            "cv_rmse_kg": round(cv_rmse, 2),
            "test_mae_kg": round(test_mae, 2),
            "test_rmse_kg": round(test_rmse, 2),
            "test_r2": round(test_r2, 4),
        }

        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_cv_rmse = cv_rmse
            best_name = name
            best_model = est

    joblib.dump(best_model, MODEL_PATH)

    importances: Dict[str, float] = {}
    final_est = best_model.steps[-1][1] if hasattr(best_model, "steps") else best_model
    if hasattr(final_est, "feature_importances_"):
        importances = {
            col: round(float(val), 4)
            for col, val in zip(X.columns, final_est.feature_importances_)
        }

    accuracy_report = run_accuracy_test(
        estimator=best_model,
        X_test=X_test,
        y_test=y_test,
        cv_mae_kg=best_cv_mae,
        cv_rmse_kg=best_cv_rmse,
        data_source=data_source,
    )
    ACCURACY_REPORT_PATH.write_text(json.dumps(accuracy_report, indent=2), encoding="utf-8")

    meta = {
        "selected_model": best_name,
        "data_source": data_source,
        "training_rows": int(len(df)),
        "feature_count": int(X.shape[1]),
        "cv_mae_kg": round(best_cv_mae, 2),
        "cv_rmse_kg": round(best_cv_rmse, 2),
        "test_mae_kg": comparison[best_name]["test_mae_kg"],
        "test_rmse_kg": comparison[best_name]["test_rmse_kg"],
        "test_r2": comparison[best_name]["test_r2"],
        "tier_accuracy_pct": accuracy_report["surge_alert_classification_test"]["tier_accuracy_pct"],
        "feature_importances": importances,
        "model_comparison": comparison,
        "accuracy_report_path": str(ACCURACY_REPORT_PATH.name),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    output = {"meta": meta, "accuracy_test": accuracy_report}
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    train_and_evaluate()