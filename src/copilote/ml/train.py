"""Entraînement et comparaison des modèles de RUL, suivis dans MLflow.

Usage :
    python -m copilote.ml.train --data-dir data/raw/cmapss --subset FD001

MLFLOW_TRACKING_URI pointe vers le serveur MLflow (par défaut une base SQLite locale).
Le meilleur modèle (RMSE sur le jeu de test) est enregistré dans le registre MLflow et
exporté dans models/rul_model.joblib pour l'API.
"""

import argparse
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from copilote.ml.data import RUL_CAP, add_train_rul, load_split, load_test_truth
from copilote.ml.features import DEFAULT_WINDOW, build_features, feature_columns, last_cycle_rows
from copilote.ml.metrics import mae, nasa_score, rmse

SEED = 42


def candidate_models() -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=SEED
        ),
        "xgboost": XGBRegressor(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
        ),
    }


def git_sha() -> str:
    if os.getenv("GIT_SHA"):
        return os.environ["GIT_SHA"]
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw/cmapss")
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--output", default="models/rul_model.joblib")
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(f"rul-{args.subset.lower()}")

    features = feature_columns(args.window)
    train = build_features(add_train_rul(load_split(args.data_dir, args.subset)), args.window)
    test = build_features(load_split(args.data_dir, args.subset, "test"), args.window)
    test_last = last_cycle_rows(test)
    y_test = load_test_truth(args.data_dir, args.subset).loc[test_last.index]

    results = []
    for name, model in candidate_models().items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(
                {
                    "model": name,
                    "subset": args.subset,
                    "window": args.window,
                    "rul_cap": RUL_CAP,
                    "n_features": len(features),
                    "git_sha": git_sha(),
                }
            )
            model.fit(train[features], train["rul"])
            pred = model.predict(test_last[features]).clip(min=0)
            metrics = {
                "test_rmse": rmse(y_test, pred),
                "test_mae": mae(y_test, pred),
                "test_nasa_score": nasa_score(y_test, pred),
            }
            mlflow.log_metrics(metrics)
            example = test_last[features].head(3)
            if name == "xgboost":
                mlflow.xgboost.log_model(model, name="model", input_example=example)
            else:
                # Modèle produit ici même : on déclare explicitement le seul type à faire confiance
                # (nœuds d'arbres scikit-learn) pour la sérialisation skops de MLflow.
                trusted = ["sklearn.tree._tree.Tree"] if name == "random_forest" else None
                mlflow.sklearn.log_model(
                    model, name="model", input_example=example, skops_trusted_types=trusted
                )
            results.append((metrics["test_rmse"], name, model, metrics, run.info.run_id))
            print(f"{name:14s} RMSE={metrics['test_rmse']:.2f}  MAE={metrics['test_mae']:.2f}  "
                  f"score={metrics['test_nasa_score']:.0f}")  # fmt: skip

    best_rmse, best_name, best_model, best_metrics, best_run = min(results, key=lambda r: r[0])
    mlflow.register_model(f"runs:/{best_run}/model", f"rul-{args.subset.lower()}")

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "features": features,
        "window": args.window,
        "subset": args.subset,
        "metrics": best_metrics,
        "mlflow_run_id": best_run,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    print(f"Meilleur modèle : {best_name} (RMSE {best_rmse:.2f}) -> {args.output}")


if __name__ == "__main__":
    main()
