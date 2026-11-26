"""Modèle LSTM de RUL (PyTorch) : entraînement avec arrêt précoce et export ONNX.

PyTorch n'est nécessaire qu'à l'entraînement. Le modèle est exporté en ONNX et servi
par onnxruntime dans l'API : image de production plus légère, inférence rapide sur CPU.
"""

import io
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from copilote.ml.data import RUL_CAP


@dataclass
class LstmConfig:
    seq_len: int = 30
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 80
    patience: int = 10
    seed: int = 42

    def as_params(self) -> dict:
        return {f"lstm_{k}": v for k, v in asdict(self).items()}


class RulLstm(nn.Module):
    def __init__(self, n_features: int, cfg: LstmConfig):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, cfg.hidden, num_layers=cfg.layers, dropout=cfg.dropout, batch_first=True
        )
        self.head = nn.Sequential(nn.Linear(cfg.hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        # Cible normalisée dans [0, 1] pendant l'apprentissage, remise en cycles en sortie.
        return self.head(out[:, -1]).squeeze(-1) * RUL_CAP


def train_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: LstmConfig,
    on_epoch: Callable[[int, float, float], None] | None = None,
) -> tuple[RulLstm, int]:
    """Entraîne et renvoie le modèle de la meilleure époque (RMSE de validation minimale)."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    model = RulLstm(x_train.shape[2], cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)
    xv, yv = torch.from_numpy(x_val), torch.from_numpy(y_val)

    best_rmse, best_epoch, best_state, stale = float("inf"), 0, None, 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        total = 0.0
        for i in range(0, len(xt), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(xt[idx]) / RUL_CAP, yt[idx] / RUL_CAP)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        train_rmse = float(np.sqrt(total / len(xt))) * RUL_CAP

        model.eval()
        with torch.no_grad():
            val_rmse = float(torch.sqrt(nn.functional.mse_loss(model(xv), yv)))
        sched.step(val_rmse)
        if on_epoch:
            on_epoch(epoch, train_rmse, val_rmse)

        if val_rmse < best_rmse - 1e-3:
            best_rmse, best_epoch, stale = val_rmse, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch


def predict(model: RulLstm, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(x)).numpy().clip(min=0)


def export_onnx(model: RulLstm, seq_len: int, n_features: int) -> bytes:
    """Sérialise le modèle en ONNX (taille de lot variable) et renvoie les octets."""
    buf = io.BytesIO()
    torch.onnx.export(
        model,
        (torch.zeros(1, seq_len, n_features),),
        buf,
        input_names=["window"],
        output_names=["rul"],
        dynamic_axes={"window": {0: "batch"}, "rul": {0: "batch"}},
        dynamo=False,
    )
    return buf.getvalue()
