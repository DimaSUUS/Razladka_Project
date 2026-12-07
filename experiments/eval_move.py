"""Что в этих рядах вообще предсказывается.

Две цели на каждом дне, без будущих цен в признаках:
- знак доходности следующих 5 дней;
- будет ли волатильность следующих 20 дней выше уже прошедших 60.
Последние 20% каждого ряда — тест. Горизонт метки в тест не залезает.
"""
from __future__ import annotations
import _path

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import config

SERIES = ("USD_RUB", "EUR_USD", "USD_CNY", "SPY", "AAPL", "USO", "TLT", "BTC-USD")
HORIZON_DIR = 5
HORIZON_VOL = 20
PAST = 60


def _frame(series_id: str) -> pd.DataFrame | None:
    path = config.PROCESSED_DIR / f"{series_id}.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"])
    value = pd.to_numeric(df["value"], errors="coerce")
    ok = np.isfinite(value.to_numpy(float)) & (value.to_numpy(float) > 0)
    df = df.loc[ok].copy()
    df["value"] = value.loc[ok].to_numpy(float)
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    if len(df) < PAST + HORIZON_VOL + 30:
        return None
    logp = np.log(df["value"].to_numpy(float))
    ret = np.diff(logp, prepend=np.nan)
    df["ret"] = ret
    df["ret5"] = pd.Series(logp).diff(HORIZON_DIR).shift(-HORIZON_DIR).to_numpy()
    fut = pd.Series(ret).iloc[::-1].rolling(HORIZON_VOL).std().iloc[::-1].shift(-1)
    past = pd.Series(ret).rolling(PAST).std()
    df["vol_up"] = (fut.to_numpy() > past.to_numpy()).astype(float)
    df["vol20"] = pd.Series(ret).rolling(20).std().to_numpy()
    df["vol60"] = past.to_numpy()
    df["mom5"] = pd.Series(logp).diff(5).to_numpy()
    df["mom20"] = pd.Series(logp).diff(20).to_numpy()
    df["z60"] = (df["value"] - df["value"].rolling(60).mean()) / df["value"].rolling(60).std()
    df["series"] = series_id
    return df


def _xy(df: pd.DataFrame, label: str):
    cols = ["ret", "mom5", "mom20", "vol20", "vol60", "z60"]
    use = df.dropna(subset=cols + [label]).copy()
    n = len(use)
    test_start = int(n * 0.80)
    # Метка train не должна смотреть в дни теста.
    horizon = HORIZON_DIR if label == "ret5" else HORIZON_VOL
    train = use.iloc[: max(test_start - horizon, 1)]
    test = use.iloc[test_start:]
    return train, test, cols


def _score(train, test, cols, label, binary_positive):
    y_tr = train[label].to_numpy()
    y_te = test[label].to_numpy()
    if label == "ret5":
        y_tr = (y_tr > 0).astype(int)
        y_te = (y_te > 0).astype(int)
    else:
        y_tr = y_tr.astype(int)
        y_te = y_te.astype(int)
    if len(np.unique(y_tr)) < 2 or len(y_te) < 20:
        return None
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.08, max_iter=200, random_state=42)
    model.fit(train[cols], y_tr)
    pred = model.predict(test[cols])
    base = int(np.bincount(y_tr).argmax())
    base_pred = np.full(len(y_te), base)
    # Волатильность: «размах уже растёт» — прогноз без модели.
    persist = (test["vol20"].to_numpy() > test["vol60"].to_numpy()).astype(int)
    out = {
        "n_test": int(len(y_te)),
        "base_rate_up": float(y_te.mean()),
        "model_acc": float((pred == y_te).mean()),
        "majority_acc": float((base_pred == y_te).mean()),
    }
    if binary_positive:
        out["persist_acc"] = float((persist == y_te).mean())
    return out


def main():
    frames = []
    per_series = {}
    for sid in SERIES:
        df = _frame(sid)
        if df is None:
            continue
        frames.append(df)
        per_series[sid] = {}
        for label, positive in (("ret5", False), ("vol_up", True)):
            train, test, cols = _xy(df, label)
            per_series[sid][label] = _score(train, test, cols, label, positive)
            print(sid, label, per_series[sid][label])

    all_df = pd.concat(frames, ignore_index=True)
    pooled = {}
    for label, positive in (("ret5", False), ("vol_up", True)):
        parts_tr, parts_te = [], []
        cols = ["ret", "mom5", "mom20", "vol20", "vol60", "z60"]
        for sid, df in all_df.groupby("series"):
            train, test, cols = _xy(df, label)
            train = train.copy()
            test = test.copy()
            train["sid"] = sid
            test["sid"] = sid
            parts_tr.append(train)
            parts_te.append(test)
        train = pd.concat(parts_tr)
        test = pd.concat(parts_te)
        pooled[label] = _score(train, test, cols, label, positive)
        print("pooled", label, pooled[label])

    out = config.REPORTS_DIR / "move_baseline"
    out.mkdir(parents=True, exist_ok=True)
    report = {"per_series": per_series, "pooled": pooled}
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
