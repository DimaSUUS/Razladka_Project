"""CatBoost по точкам разладки, а не по копиям одного окна.

В панельном датасете 500 тестовых окон — это пять заходов к точке, и
USD/RUB среди них нет: его последние точки стоят раньше тестовых окон.
Здесь у каждой точки берётся по одному кадру на пятидневку, от 180 дней
до самой точки. Обучение видит только точки внутри обучающего префикса.
"""
from __future__ import annotations
import _path

import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

import config
from build_nn_dataset import (
    BIN_SIZE_DAYS,
    FEATURES,
    HORIZON_DAYS,
    N_BINS,
    WINDOW,
    _detect_on_prefix,
    _driver_matrix,
    _load_driver_prices,
    _prefix_lengths,
    _prepare_series,
    _scan_real_series,
)

# Центр каждой пятидневки: 3, 8, ..., 178. Один кадр на ячейку и на точку.
LEADS = list(range(BIN_SIZE_DAYS // 2, HORIZON_DAYS, BIN_SIZE_DAYS))


def _compress(block: np.ndarray) -> np.ndarray:
    last = block[-1]
    mean = block.mean(axis=0)
    std = block.std(axis=0)
    delta = block[-20:].mean(axis=0) - block[-40:-20].mean(axis=0)
    mean5 = block[-5:].mean(axis=0)
    mean60 = block[-60:].mean(axis=0)
    return np.concatenate([last, mean, std, delta, mean5, mean60]).astype(np.float32)


def _snapshots(feats: np.ndarray, series_id: str, cps: list[int], lo: int, hi: int):
    xs, taus, events = [], [], []
    for cp in cps:
        if cp < lo or cp >= hi:
            continue
        for lead in LEADS:
            t = cp - lead
            if t < WINDOW - 1:
                continue
            block = feats[t - WINDOW + 1: t + 1]
            if block.shape != (WINDOW, len(FEATURES)):
                continue
            xs.append(_compress(block))
            taus.append(lead)
            events.append(f"{series_id}:{cp}")
    if not xs:
        return np.empty((0, len(FEATURES) * 6), np.float32), np.empty(0, np.int32), []
    return np.vstack(xs), np.asarray(taus, np.int32), events


def _collect(driver_prices):
    buckets = {name: [] for name in ("train", "val", "test")}
    metas = _scan_real_series(config.PROCESSED_DIR, config.DETECTIONS_DIR, WINDOW)
    for meta in metas:
        df = pd.read_csv(meta["path"], parse_dates=["timestamp"]).set_index("timestamp")
        outliers = df["is_outlier"] if "is_outlier" in df.columns else None
        drivers = _driver_matrix(df.index, meta["series_id"], driver_prices)
        prefixes = _prefix_lengths(len(df), WINDOW)
        if "train" not in prefixes:
            continue
        train_end = prefixes["train"]
        val_end = prefixes.get("val", train_end)
        detected = {
            "train": _detect_on_prefix(df, train_end, meta["series_id"]),
            "val": _detect_on_prefix(df, val_end, meta["series_id"]) if val_end > train_end else [],
            "test": _detect_on_prefix(df, len(df), meta["series_id"]),
        }
        bounds = {
            "train": (WINDOW, train_end),
            "val": (train_end, val_end),
            "test": (val_end, len(df)),
        }
        for split, (lo, hi) in bounds.items():
            if hi <= lo:
                continue
            prepared = _prepare_series(df["value"], detected[split], outliers, drivers)
            feats = prepared[FEATURES].to_numpy(np.float32)
            xs, taus, events = _snapshots(feats, meta["series_id"], detected[split], lo, hi)
            print(f"  {meta['series_id']:12s} {split:5s} events={len(set(events)):2d} rows={len(taus):4d}")
            if len(taus):
                buckets[split].append((xs, taus, events))
    packed = {}
    for split, parts in buckets.items():
        if not parts:
            packed[split] = None
            continue
        packed[split] = (
            np.vstack([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            [e for p in parts for e in p[2]],
        )
    return packed


def _bin(tau: np.ndarray) -> np.ndarray:
    return np.minimum((tau.astype(int) - 1) // BIN_SIZE_DAYS, N_BINS - 1)


def _scores(pred_days: np.ndarray, tau: np.ndarray, events: list[str]) -> dict:
    pred_bin = np.minimum((np.clip(np.rint(pred_days), 1, HORIZON_DAYS).astype(int) - 1) // BIN_SIZE_DAYS, N_BINS - 1)
    true_bin = _bin(tau)
    exact = pred_bin == true_bin
    within = np.abs(pred_bin - true_bin) <= 1
    err = np.abs(pred_days - tau.astype(float))
    by_event = {}
    for i, event in enumerate(events):
        by_event.setdefault(event, []).append(i)
    event_exact = [float(exact[idx].mean()) for idx in by_event.values()]
    event_within = [float(within[idx].mean()) for idx in by_event.values()]
    event_medae = [float(np.median(err[idx])) for idx in by_event.values()]
    return {
        "n_rows": int(len(tau)),
        "n_events": len(by_event),
        "exact_bin_hit": float(np.mean(event_exact)) if event_exact else 0.0,
        "within_1_bin": float(np.mean(event_within)) if event_within else 0.0,
        "medae_days": float(np.median(event_medae)) if event_medae else None,
        "events": {
            event: {
                "exact_bin_hit": float(exact[idx].mean()),
                "medae_days": float(np.median(err[idx])),
            }
            for event, idx in by_event.items()
        },
    }


def _fit(depth: int, X, tau, events):
    model = CatBoostRegressor(
        iterations=500,
        depth=depth,
        learning_rate=0.05,
        l2_leaf_reg=30,
        min_data_in_leaf=20,
        loss_function="MAE",
        random_seed=42,
        verbose=False,
    )
    model.fit(X["train"], tau["train"])
    pred = {split: model.predict(X[split]) for split in X if split != "train" or True}
    return model, pred


def main():
    out = config.REPORTS_DIR / "catboost_cp"
    out.mkdir(parents=True, exist_ok=True)
    print("=== snapshots ===")
    raw = _collect(_load_driver_prices(config.PROCESSED_DIR))
    X, tau, events = {}, {}, {}
    for split, packed in raw.items():
        if packed is None:
            continue
        X[split], tau[split], events[split] = packed
        print(split, X[split].shape, "events", len(set(events[split])))

    median_tau = float(np.median(tau["train"]))
    base = _scores(np.full(len(tau["test"]), median_tau), tau["test"], events["test"])
    base["name"] = "constant_train_median"
    print("baseline", {k: base[k] for k in ("n_events", "exact_bin_hit", "within_1_bin", "medae_days")})

    board = []
    fitted = {}
    for depth in (2, 3, 4):
        model, pred = _fit(depth, X, tau, events)
        val = _scores(pred["val"], tau["val"], events["val"])
        val["name"] = f"cb_mae_d{depth}"
        val.pop("events")
        board.append(val)
        fitted[val["name"]] = (model, pred)
        print("val", val)

    board.sort(key=lambda row: (row["medae_days"], -row["exact_bin_hit"], -row["within_1_bin"]))
    name = board[0]["name"]
    model, pred = fitted[name]
    test = _scores(pred["test"], tau["test"], events["test"])
    print("test", {k: test[k] for k in ("n_events", "exact_bin_hit", "within_1_bin", "medae_days")})
    rub = {k: v for k, v in test["events"].items() if k.startswith("USD_RUB:")}
    print("USD_RUB", rub)

    model.save_model(str(out / "model.cbm"))
    names = [f"{stat}__{feat}" for stat in ("last", "mean", "std", "delta20", "mean5", "mean60") for feat in FEATURES]
    importance = model.get_feature_importance()
    top = sorted(
        ({"feature": names[i], "importance": float(importance[i])} for i in range(len(names))),
        key=lambda item: item["importance"],
        reverse=True,
    )[:12]
    report = {
        "unit": "mean over change points, one frame per 5-day cell on the approach",
        "val": board,
        "selected": name,
        "baseline_test": {k: base[k] for k in ("n_events", "exact_bin_hit", "within_1_bin", "medae_days")},
        "test": test,
        "top_features": top,
    }
    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
