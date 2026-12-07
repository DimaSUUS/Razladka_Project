"""Знак хода USD/RUB на следующие 5 дней.

Модель учится только на прошлом куске. Ответ на последнюю дату ряда
считается этой же моделью и в обучение не входил.
"""
from __future__ import annotations
import _path

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import config

COLS = ["ret", "mom5", "mom20", "vol20", "vol60", "z60"]
HORIZON = 5
PAST = 60


def _load() -> pd.DataFrame:
    df = pd.read_csv(config.PROCESSED_DIR / "USD_RUB.csv", parse_dates=["timestamp"])
    value = pd.to_numeric(df["value"], errors="coerce")
    ok = np.isfinite(value.to_numpy(float)) & (value.to_numpy(float) > 0)
    df = df.loc[ok].drop_duplicates("timestamp").sort_values("timestamp").copy()
    df["value"] = value.loc[ok].to_numpy(float)
    logp = np.log(df["value"].to_numpy(float))
    ret = np.diff(logp, prepend=np.nan)
    df["ret"] = ret
    df["ret5"] = pd.Series(logp).diff(HORIZON).shift(-HORIZON).to_numpy()
    df["vol20"] = pd.Series(ret).rolling(20).std().to_numpy()
    df["vol60"] = pd.Series(ret).rolling(PAST).std().to_numpy()
    df["mom5"] = pd.Series(logp).diff(5).to_numpy()
    df["mom20"] = pd.Series(logp).diff(20).to_numpy()
    df["z60"] = ((df["value"] - df["value"].rolling(60).mean()) / df["value"].rolling(60).std()).to_numpy()
    return df.replace([np.inf, -np.inf], np.nan)


def main():
    df = _load()
    labeled = df.dropna(subset=COLS + ["ret5"]).copy()
    live = df.dropna(subset=COLS).iloc[-1]
    test_start = int(len(labeled) * 0.80)
    train = labeled.iloc[: max(test_start - HORIZON, 1)]
    test = labeled.iloc[test_start:]
    y_tr = (train["ret5"].to_numpy() > 0).astype(int)
    y_te = (test["ret5"].to_numpy() > 0).astype(int)
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.08, max_iter=200, random_state=42)
    model.fit(train[COLS], y_tr)
    pred = model.predict(test[COLS])
    proba = model.predict_proba(test[COLS])[:, 1]
    call_p = float(model.predict_proba(live[COLS].to_frame().T)[0, 1])
    call = "рост" if call_p >= 0.5 else "спад"
    report = {
        "as_of": str(pd.Timestamp(live["timestamp"]).date()),
        "last_value": float(live["value"]),
        "call": call,
        "p_up": call_p,
        "test_n": int(len(test)),
        "test_accuracy": float((pred == y_te).mean()),
        "always_up_accuracy": float(y_te.mean()),
        "mean_p_when_correct": float(proba[pred == y_te].mean()) if (pred == y_te).any() else None,
    }
    out = config.REPORTS_DIR / "usdrub_direction"
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
