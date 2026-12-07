"""Держится ли знак USD/RUB по годам.

На каждый год модель учится только на более ранних днях. Метка этих дней
заканчивается до 1 января проверяемого года. Рядом — правило «всегда рост»
на том же годе.
"""
from __future__ import annotations
import _path

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import config
from predict_usdrub import COLS, HORIZON, _load


def _fit_score(train: pd.DataFrame, test: pd.DataFrame) -> dict | None:
    if len(train) < 200 or len(test) < 40:
        return None
    y_tr = (train["ret5"].to_numpy() > 0).astype(int)
    y_te = (test["ret5"].to_numpy() > 0).astype(int)
    if len(np.unique(y_tr)) < 2:
        return None
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.08, max_iter=200, random_state=42)
    model.fit(train[COLS], y_tr)
    pred = model.predict(test[COLS])
    acc = float((pred == y_te).mean())
    always_up = float(y_te.mean())
    return {
        "n": int(len(test)),
        "model": acc,
        "always_up": always_up,
        "lift_pp": (acc - always_up) * 100,
        "extra_days": int((pred == y_te).sum() - y_te.sum()),
    }


def main():
    labeled = _load().dropna(subset=COLS + ["ret5"]).copy()
    labeled["year"] = pd.to_datetime(labeled["timestamp"]).dt.year
    rows = []
    for year in sorted(labeled["year"].unique()):
        start = pd.Timestamp(year=int(year), month=1, day=1)
        train = labeled[pd.to_datetime(labeled["timestamp"]) + pd.Timedelta(days=HORIZON) < start]
        test = labeled[labeled["year"] == year]
        score = _fit_score(train, test)
        if score is None:
            print(year, "skip", "train", int((pd.to_datetime(labeled["timestamp"]) < start).sum()), "test", len(test))
            continue
        score["year"] = int(year)
        rows.append(score)
        print(
            f"{year} n={score['n']:3d} model={score['model']:.3f} "
            f"always_up={score['always_up']:.3f} lift={score['lift_pp']:+.1f} pp "
            f"extra={score['extra_days']:+d}"
        )
    beats = sum(1 for row in rows if row["lift_pp"] > 0)
    summary = {"years": rows, "years_above_always_up": beats, "years_scored": len(rows)}
    out = config.REPORTS_DIR / "usdrub_direction"
    out.mkdir(parents=True, exist_ok=True)
    (out / "by_year.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved", out / "by_year.json")


if __name__ == "__main__":
    main()
