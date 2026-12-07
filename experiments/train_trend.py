"""Прогноз типа хода на следующие 20 дней.

Класс считается в долях уже известной волатильности, одинаково для рубля и биткоина:
ход / (σ_60 * sqrt(20)).
  импульс вниз, нисходящий дрейф, боковик, восходящий дрейф, импульс вверх.
Пороги: ±0.5 и ±1.25. Последние 20% ряда — тест, метка train в него не заходит.
"""
from __future__ import annotations
import _path

import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

import config

SERIES = ("USD_RUB", "EUR_USD", "USD_CNY", "SPY", "AAPL", "USO", "TLT", "BTC-USD")
HORIZON = 20
PAST = 60
CLASSES = ("impulse_down", "drift_down", "range", "drift_up", "impulse_up")
RU = {
    "impulse_down": "импульс вниз",
    "drift_down": "нисходящий дрейф",
    "range": "боковик",
    "drift_up": "восходящий дрейф",
    "impulse_up": "импульс вверх",
}
FEATURES = ["ret", "mom5", "mom20", "mom60", "vol20", "vol60", "z60"]


def _class_from_z(z: np.ndarray) -> np.ndarray:
    out = np.full(len(z), 2, dtype=int)
    out[z <= -1.25] = 0
    out[(z > -1.25) & (z <= -0.5)] = 1
    out[(z >= 0.5) & (z < 1.25)] = 3
    out[z >= 1.25] = 4
    return out


def _frame(series_id: str) -> pd.DataFrame | None:
    path = config.PROCESSED_DIR / f"{series_id}.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"])
    value = pd.to_numeric(df["value"], errors="coerce")
    ok = np.isfinite(value.to_numpy(float)) & (value.to_numpy(float) > 0)
    df = df.loc[ok].copy()
    df["value"] = value.loc[ok].to_numpy(float)
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    if len(df) < PAST + HORIZON + 30:
        return None
    logp = np.log(df["value"].to_numpy(float))
    ret = np.diff(logp, prepend=np.nan)
    vol60 = pd.Series(ret).rolling(PAST).std()
    scale = vol60 * np.sqrt(HORIZON)
    fwd = pd.Series(logp).diff(HORIZON).shift(-HORIZON)
    past20 = pd.Series(logp).diff(HORIZON)
    df["ret"] = ret
    df["mom5"] = pd.Series(logp).diff(5)
    df["mom20"] = past20
    df["mom60"] = pd.Series(logp).diff(60)
    df["vol20"] = pd.Series(ret).rolling(20).std()
    df["vol60"] = vol60
    df["z60"] = (df["value"] - df["value"].rolling(60).mean()) / df["value"].rolling(60).std()
    df["y"] = _class_from_z((fwd / scale).to_numpy(float))
    df["persist"] = _class_from_z((past20 / scale).to_numpy(float))
    df["series"] = series_id
    return df.replace([np.inf, -np.inf], np.nan)


def _split(df: pd.DataFrame):
    use = df.dropna(subset=FEATURES + ["y", "persist"]).copy()
    n = len(use)
    test_start = int(n * 0.80)
    train = use.iloc[: max(test_start - HORIZON, 1)]
    test = use.iloc[test_start:]
    val_cut = int(len(train) * 0.85)
    return train.iloc[:val_cut], train.iloc[val_cut:], test


def _scores(pred: np.ndarray, y: np.ndarray, persist: np.ndarray, train_y: np.ndarray) -> dict:
    sign = np.sign(pred - 2)
    true_sign = np.sign(y - 2)
    maj = int(np.bincount(train_y.astype(int)).argmax())
    per = {}
    for code, name in enumerate(CLASSES):
        mask = y == code
        per[RU[name]] = {
            "n": int(mask.sum()),
            "recall": float((pred[mask] == code).mean()) if mask.any() else None,
        }
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()) if len(y) else None,
        "majority_accuracy": float((np.full(len(y), maj) == y).mean()) if len(y) else None,
        "persistence_accuracy": float((persist == y).mean()) if len(y) else None,
        "sign_accuracy": float((sign == true_sign).mean()) if len(y) else None,
        "majority_class": RU[CLASSES[maj]],
        "recall": per,
    }


def _fit(train, val):
    model = CatBoostClassifier(
        iterations=600,
        depth=4,
        learning_rate=0.05,
        l2_leaf_reg=10,
        loss_function="MultiClass",
        random_seed=42,
        early_stopping_rounds=40,
        verbose=False,
    )
    model.fit(
        train[FEATURES], train["y"].astype(int),
        eval_set=(val[FEATURES], val["y"].astype(int)),
        use_best_model=True,
    )
    return model


def _run(name: str, frames: list[pd.DataFrame]) -> dict:
    parts = [_split(df) for df in frames]
    train = pd.concat([p[0] for p in parts])
    val = pd.concat([p[1] for p in parts])
    test = pd.concat([p[2] for p in parts])
    model = _fit(train, val)
    pred = model.predict(test[FEATURES]).astype(int).reshape(-1)
    train_y = pd.concat([train["y"], val["y"]]).to_numpy(int)
    score = _scores(pred, test["y"].to_numpy(int), test["persist"].to_numpy(int), train_y)
    score["name"] = name
    score["best_iteration"] = int(model.get_best_iteration() or 0)
    print(name, {k: score[k] for k in ("n", "accuracy", "majority_accuracy", "persistence_accuracy", "majority_class", "best_iteration")})
    print(" ", score["recall"])
    return score, model


def main():
    frames = []
    for sid in SERIES:
        df = _frame(sid)
        if df is not None:
            frames.append(df)
    by_id = {df["series"].iloc[0]: df for df in frames}
    report = {}
    pooled, _ = _run("pooled", frames)
    report["pooled"] = pooled
    rub, model = _run("USD_RUB", [by_id["USD_RUB"]])
    report["USD_RUB"] = rub
    out = config.REPORTS_DIR / "trend_model"
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "usd_rub.cbm"))
    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
