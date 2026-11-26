"""Entraînement et comparaison des modèles de RUL, suivis dans MLflow.

Usage :
    python -m copilote.ml.train --data-dir data/raw/cmapss --subset FD001

Protocole :
- 20 % des moteurs d'entraînement sont mis de côté (validation, découpage PAR MOTEUR pour
  éviter toute fuite) : arrêt précoce du LSTM et choix du meilleur modèle ;
- le jeu de test officiel NASA ne sert qu'à rapporter les performances finales.

MLFLOW_TRACKING_URI pointe vers le serveur MLflow (par défaut une base SQLite locale).
Le meilleur modèle est enregistré dans le registre MLflow et exporté dans
models/rul_model.joblib pour l'API.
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
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from copilote.ml.data import RUL_CAP, add_train_rul, load_split, load_test_truth
from copilote.ml.features import DEFAULT_WINDOW, build_features, feature_columns, last_cycle_rows
from copilote.ml.metrics import mae, nasa_score, rmse

SEED = 42
VAL_FRACTION = 0.2


def tabular_models() -> dict:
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


def split_units(df, fraction: float = VAL_FRACTION, seed: int = SEED):
    """Découpage entraînement / validation par moteur (aucun moteur des deux côtés)."""
    units = np.sort(df["unit"].unique())
    n_val = max(1, int(round(len(units) * fraction)))
    val_units = np.random.default_rng(seed).choice(units, n_val, replace=False)
    is_val = df["unit"].isin(val_units)
    return df[~is_val], df[is_val]


def test_metrics(y_true, y_pred) -> dict:
    return {
        "test_rmse": rmse(y_true, y_pred),
        "test_mae": mae(y_true, y_pred),
        "test_nasa_score": nasa_score(y_true, y_pred),
    }


def run_tabular(name, model, fit, val, test_last, y_test, window, common) -> dict:
    features = feature_columns(window)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({**common, "model": name, "window": window, "n_features": len(features)})
        model.fit(fit[features], fit["rul"])
        metrics = {
            "val_rmse": rmse(val["rul"], model.predict(val[features]).clip(min=0)),
            **test_metrics(y_test, model.predict(test_last[features]).clip(min=0)),
        }
        mlflow.log_metrics(metrics)
        example = test_last[features].head(3)
        if name == "xgboost":
            mlflow.xgboost.log_model(model, name="model", input_example=example)
        else:
            # Modèle produit ici même : seul type déclaré de confiance (nœuds d'arbres
            # scikit-learn) pour la sérialisation skops de MLflow.
            trusted = ["sklearn.tree._tree.Tree"] if name == "random_forest" else None
            mlflow.sklearn.log_model(
                model, name="model", input_example=example, skops_trusted_types=trusted
            )
        bundle = {"kind": "tabular", "model": model, "features": features, "window": window}
        return {"name": name, "metrics": metrics, "run_id": run.info.run_id, "bundle": bundle}


def run_lstm(fit_raw, val_raw, test_raw, y_test, cfg, common) -> dict:
    import mlflow.onnx
    import onnx

    from copilote.ml.lstm import export_onnx, predict, train_lstm
    from copilote.ml.sequence import fit_scaler, last_windows, make_windows

    scaler = fit_scaler(fit_raw)
    x_fit, y_fit = make_windows(fit_raw, scaler, cfg.seq_len)
    x_val, y_val = make_windows(val_raw, scaler, cfg.seq_len)
    x_test = last_windows(test_raw, scaler, cfg.seq_len)

    with mlflow.start_run(run_name="lstm") as run:
        mlflow.log_params({**common, "model": "lstm", **cfg.as_params()})

        def log_epoch(epoch: int, train_rmse: float, val_rmse: float) -> None:
            mlflow.log_metrics({"epoch_train_rmse": train_rmse, "epoch_val_rmse": val_rmse}, epoch)
            print(f"  époque {epoch:3d}  train={train_rmse:6.2f}  val={val_rmse:6.2f}", flush=True)

        model, best_epoch = train_lstm(x_fit, y_fit, x_val, y_val, cfg, on_epoch=log_epoch)
        metrics = {
            "val_rmse": rmse(y_val, predict(model, x_val)),
            "best_epoch": best_epoch,
            **test_metrics(y_test, predict(model, x_test)),
        }
        mlflow.log_metrics(metrics)
        onnx_bytes = export_onnx(model, cfg.seq_len, x_fit.shape[2])
        mlflow.onnx.log_model(
            onnx.load_from_string(onnx_bytes), name="model", input_example=x_test[:3]
        )
        bundle = {
            "kind": "sequence",
            "onnx_model": onnx_bytes,
            "scaler": scaler,
            "seq_len": cfg.seq_len,
            "window": cfg.seq_len,
        }
        return {"name": "lstm", "metrics": metrics, "run_id": run.info.run_id, "bundle": bundle}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw/cmapss")
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--no-lstm", action="store_true", help="sans PyTorch : modèles tabulaires")
    parser.add_argument("--output", default="models/rul_model.joblib")
    args = parser.parse_args()

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(f"rul-{args.subset.lower()}")
    common = {"subset": args.subset, "rul_cap": RUL_CAP, "git_sha": git_sha()}

    train_raw = add_train_rul(load_split(args.data_dir, args.subset))
    fit_raw, val_raw = split_units(train_raw)
    test_raw = load_split(args.data_dir, args.subset, "test")
    y_test = load_test_truth(args.data_dir, args.subset).sort_index()

    fit = build_features(fit_raw, args.window)
    val = build_features(val_raw, args.window)
    test_last = last_cycle_rows(build_features(test_raw, args.window))
    y_test_tab = y_test.loc[test_last.index]

    results = [
        run_tabular(name, model, fit, val, test_last, y_test_tab, args.window, common)
        for name, model in tabular_models().items()
    ]
    if not args.no_lstm:
        from copilote.ml.lstm import LstmConfig

        cfg = LstmConfig(seq_len=args.seq_len, max_epochs=args.max_epochs)
        results.append(run_lstm(fit_raw, val_raw, test_raw, y_test.to_numpy(), cfg, common))

    print(f"\n{'modèle':14s} {'val RMSE':>9s} {'test RMSE':>10s} {'test MAE':>9s} {'score':>7s}")
    for r in results:
        m = r["metrics"]
        print(f"{r['name']:14s} {m['val_rmse']:9.2f} {m['test_rmse']:10.2f} "
              f"{m['test_mae']:9.2f} {m['test_nasa_score']:7.0f}")  # fmt: skip

    best = min(results, key=lambda r: r["metrics"]["val_rmse"])  # choix sur la validation
    mlflow.register_model(f"runs:/{best['run_id']}/model", f"rul-{args.subset.lower()}")
    bundle = {
        **best["bundle"],
        "model_name": best["name"],
        "subset": args.subset,
        "metrics": best["metrics"],
        "mlflow_run_id": best["run_id"],
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    print(f"\nMeilleur modèle (validation) : {best['name']} -> {args.output}")


if __name__ == "__main__":
    main()
