"""Деревья и CatBoost на тех же окнах, что и нейросеть.

Цель та же: номер пятидневки. Считается на будущем куске реальных рядов.
Ориентир — всегда предсказывать самую частую ячейку обучения.
"""
from __future__ import annotations
import _path

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

import config
from build_nn_dataset import BIN_SIZE_DAYS, CENSORED_BIN, FEATURES, N_BINS
from train_nn import WindowDataset

HORIZON = N_BINS * BIN_SIZE_DAYS


def _table(ds: WindowDataset, rows: np.ndarray) -> np.ndarray:
    """Сжать окно 200×16 в таблицу: конец, среднее, разброс, сдвиг за 20 дней."""
    x = np.array(ds.X[rows], dtype=np.float32)
    last = x[:, -1, :]
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    recent = x[:, -20:, :].mean(axis=1) - x[:, -40:-20, :].mean(axis=1)
    return np.concatenate([last, mean, std, recent], axis=1).astype(np.float32)


def _scores(pred_bin: np.ndarray, y_bin: np.ndarray, y_tau: np.ndarray) -> dict:
    pred_bin = pred_bin.astype(int)
    known = y_bin < CENSORED_BIN
    day = np.where(pred_bin >= CENSORED_BIN, HORIZON + 1, pred_bin * BIN_SIZE_DAYS + BIN_SIZE_DAYS / 2)
    err = np.abs(day[known] - y_tau[known].astype(float))
    return {
        "n_known": int(known.sum()),
        "exact_bin_hit": float((pred_bin[known] == y_bin[known]).mean()) if known.any() else 0.0,
        "within_1_bin": float((np.abs(pred_bin[known] - y_bin[known]) <= 1).mean()) if known.any() else 0.0,
        "medae_days": float(np.median(err)) if known.any() else None,
    }


def _majority(y_train: np.ndarray, y_test: np.ndarray, tau_test: np.ndarray) -> dict:
    known_train = y_train < CENSORED_BIN
    maj = int(np.bincount(y_train[known_train]).argmax())
    pred = np.full(len(y_test), maj, dtype=int)
    out = _scores(pred, y_test, tau_test)
    out["name"] = "majority_bin"
    out["bin"] = maj
    return out


def main():
    root = config.REPORTS_DIR / "nn_dataset_panel"
    out = config.REPORTS_DIR / "tree_baselines"
    out.mkdir(parents=True, exist_ok=True)
    splits = {name: WindowDataset(root / name) for name in ("train", "val", "test")}
    rows = {name: np.flatnonzero(ds.source == "real") for name, ds in splits.items()}
    X = {name: _table(splits[name], rows[name]) for name in rows}
    y = {name: splits[name].y_bin[rows[name]].astype(int) for name in rows}
    tau = {name: splits[name].y_tau[rows[name]].astype(np.float32) for name in rows}
    print({name: X[name].shape for name in X})

    results = [_majority(y["train"], y["test"], tau["test"])]
    print("majority", results[0])

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=400, max_depth=12, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=42),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=300, random_state=42),
    }
    try:
        from catboost import CatBoostClassifier
        models["catboost"] = CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.08,
            loss_function="MultiClass", verbose=False, random_seed=42)
    except ImportError:
        print("CatBoost не установлен, остаются лес и бустинг sklearn")

    for name, model in models.items():
        model.fit(X["train"], y["train"])
        pred = model.predict(X["test"]).astype(int).reshape(-1)
        score = _scores(pred, y["test"], tau["test"])
        score["name"] = name
        results.append(score)
        print(name, score)

    # Регрессия дней только там, где точка в горизонте есть. Потом округление до ячейки.
    known = {name: y[name] < CENSORED_BIN for name in y}
    regressors = {
        "rf_days": RandomForestRegressor(
            n_estimators=400, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42),
        "hgb_days": HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.08, max_iter=300, random_state=42),
    }
    for name, model in regressors.items():
        model.fit(X["train"][known["train"]], tau["train"][known["train"]])
        days = model.predict(X["test"])
        pred_bin = np.minimum((np.clip(np.rint(days), 1, HORIZON).astype(int) - 1) // BIN_SIZE_DAYS, N_BINS - 1)
        score = _scores(pred_bin, y["test"], tau["test"])
        score["name"] = name
        results.append(score)
        print(name, score)

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
