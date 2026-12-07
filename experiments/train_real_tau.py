"""Реальные ряды, цель — число дней до точки, затем округление до пятидневки.

Учит только окна, где точка в горизонте есть. Сравнение честное с ориентиром
«всегда первая пятидневка»: и доля точных ячеек, и медиана ошибки в днях.
"""
from __future__ import annotations
import _path

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import config
from train_nn import BIN_SIZE, CENSORED_BIN, N_BINS, WindowDataset, CPModel

# train_nn stores horizon as N_BINS * BIN_SIZE via constants
HORIZON = N_BINS * BIN_SIZE


def _known_real(ds: WindowDataset) -> np.ndarray:
    return np.flatnonzero((ds.source == "real") & (ds.mask == 1) & (ds.y_bin < CENSORED_BIN))


def _batch_x(ds: WindowDataset, index: np.ndarray) -> torch.Tensor:
    x = np.array(ds.X[index], dtype=np.float32)
    return torch.from_numpy(np.transpose(x, (0, 2, 1)))


def _metrics(pred_days: np.ndarray, y_bin: np.ndarray, y_tau: np.ndarray) -> dict:
    pred_days = np.clip(pred_days, 1, HORIZON)
    pred_bin = np.minimum((np.rint(pred_days).astype(int) - 1) // BIN_SIZE, N_BINS - 1)
    err = np.abs(pred_days - y_tau.astype(float))
    return {
        "n": int(len(y_bin)),
        "exact_bin_hit": float((pred_bin == y_bin).mean()),
        "within_1_bin": float((np.abs(pred_bin - y_bin) <= 1).mean()),
        "medae_days": float(np.median(err)),
    }


def main():
    root = config.REPORTS_DIR / "nn_dataset_panel"
    out = config.REPORTS_DIR / "nn_training_real_tau"
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = (WindowDataset(root / name) for name in ("train", "val", "test"))
    tr, va, te = _known_real(train), _known_real(val), _known_real(test)
    print(f"Known real windows: train {len(tr)} | val {len(va)} | test {len(te)}")

    model = CPModel(n_features=int(train.X.shape[-1]), n_classes=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.SmoothL1Loss()
    best, best_state = 1e9, None

    def run_epoch(index, y_tau, train_mode: bool):
        model.train(train_mode)
        order = np.random.default_rng(0).permutation(len(index)) if train_mode else np.arange(len(index))
        total, n, preds = 0.0, 0, []
        for start in range(0, len(order), 64):
            sl = order[start:start + 64]
            rows = index[sl]
            x = _batch_x(train if train_mode else val, rows)
            target = torch.from_numpy(y_tau[sl].astype(np.float32))
            if train_mode:
                opt.zero_grad()
                pred = model(x).squeeze(-1)
                loss = loss_fn(pred, target)
                loss.backward()
                opt.step()
                total += float(loss.item())
                n += 1
            else:
                with torch.no_grad():
                    preds.append(model(x).reshape(-1).numpy())
        if train_mode:
            return total / max(n, 1)
        return np.concatenate(preds)

    ytr, yva, yte = train.y_tau[tr], val.y_tau[va], test.y_tau[te]
    for epoch in range(1, 31):
        loss = run_epoch(tr, ytr, True)
        pred = run_epoch(va, yva, False)
        metrics = _metrics(pred, val.y_bin[va], yva)
        print(f"Epoch {epoch:2d} | loss={loss:.3f} | val exact={metrics['exact_bin_hit']:.3f} "
              f"±1={metrics['within_1_bin']:.3f} medAE={metrics['medae_days']:.1f}d")
        if metrics["medae_days"] < best:
            best = metrics["medae_days"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  → new best medAE {best:.1f}d")

    model.load_state_dict(best_state)
    # test predictions in order
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(te), 64):
            preds.append(model(_batch_x(test, te[start:start + 64])).reshape(-1).numpy())
    pred = np.concatenate(preds)
    test_metrics = _metrics(pred, test.y_bin[te], yte)
    maj = int(np.bincount(train.y_bin[tr]).argmax())
    test_metrics["majority_exact"] = float((test.y_bin[te] == maj).mean())
    test_metrics["majority_medae_days"] = float(np.median(np.abs((maj * BIN_SIZE + BIN_SIZE / 2) - yte)))
    print("TEST", json.dumps(test_metrics, indent=2))
    (out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    torch.save({"model_state": model.state_dict()}, out / "best_model.pt")


if __name__ == "__main__":
    main()
