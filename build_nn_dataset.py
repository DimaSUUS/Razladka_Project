"""Экспорт датасета для обучения NN предсказанию времени до следующей CP.

Вход:  data/processed/*.csv              (реальные ряды)
       data/reports/detections/*.csv     (метки CP для реальных)
       data/raw/synthetic_batch/*.csv    (синтетика, опционально)
       data/raw/synthetic_batch/ground_truth.csv

Выход: data/reports/nn_dataset/{train,val,test}/
         X.npy          # shape (N, window, n_features), float32, UNCOMPRESSED
         y_bin.npy, y_tau.npy, mask.npy
         series.npy, timestamp.npy, source.npy
       metadata.json
       preview.csv
       bin_distribution.txt

Важно: X сохраняется как .npy (не .npz) и пишется через open_memmap —
пик RAM = один ряд (~20 MB), не зависит от числа рядов.
При обучении: X = np.load('X.npy', mmap_mode='r') — lazy loading.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config

WINDOW = 200
HORIZON_DAYS = 180
BIN_SIZE_DAYS = 5
N_BINS = HORIZON_DAYS // BIN_SIZE_DAYS  # 36
CENSORED_BIN = N_BINS                   # 36

OWN_FEATURES = [
    "value_z", "log_return",
    "roll_std_30", "roll_std_60", "roll_mad_120",
    "label_cp", "is_outlier", "days_since_last_cp",
    "day_of_week", "month_sin", "month_cos",
]

# Чужие ряды в том же окне. Канал — дневная лог-доходность, известная на дату t.
# Свой ряд в этот канал не копируется: иначе цель снова видит саму себя.
DRIVERS = (
    ("drv_eurusd", "EUR_USD"),
    ("drv_uso", "USO"),
    ("drv_tlt", "TLT"),
    ("drv_spy", "SPY"),
    ("drv_btc", "BTC-USD"),
)

# EUR_RUB и CNY_RUB повторяют рублёвый шок из USD_RUB.
# EUR_CNY = EUR_USD * USD_CNY, отдельной информации в треугольнике нет.
EXCLUDED_NN_TARGETS = {"EUR_RUB", "CNY_RUB", "EUR_CNY"}

FEATURES = OWN_FEATURES + [name for name, _ in DRIVERS]


# --------------------------------------------------------------------------- #
# Признаки
# --------------------------------------------------------------------------- #
def _compute_features(value: pd.Series) -> pd.DataFrame:
    value = pd.to_numeric(value, errors="coerce").astype(float)
    is_price_like = bool((value > 0).all())

    df = pd.DataFrame(index=value.index)
    roll_mean_120 = value.rolling(120, min_periods=30).mean()
    roll_std_120 = value.rolling(120, min_periods=30).std()
    df["value_z"] = ((value - roll_mean_120) /
                     roll_std_120.replace(0, np.nan)).fillna(0.0)

    if is_price_like:
        df["log_return"] = np.log(value).diff().fillna(0.0)
    else:
        df["log_return"] = value.diff().fillna(0.0)

    df["roll_std_30"] = df["log_return"].rolling(30, min_periods=10).std().fillna(0.0)
    df["roll_std_60"] = df["log_return"].rolling(60, min_periods=20).std().fillna(0.0)
    df["roll_mad_120"] = (df["log_return"]
                          .rolling(120, min_periods=30)
                          .apply(lambda x: np.median(np.abs(x - np.median(x))))
                          .fillna(0.0))

    idx = value.index
    df["day_of_week"] = idx.dayofweek / 6.0
    df["month_sin"] = np.sin(2 * np.pi * idx.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * idx.month / 12)
    return df


def _naive_daily(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize()


def _load_price(path: Path) -> pd.Series | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"])
    if "value" not in df.columns:
        return None
    values = pd.to_numeric(df["value"], errors="coerce")
    values.index = _naive_daily(df["timestamp"])
    values = values[np.isfinite(values.to_numpy(dtype=float)) & (values.to_numpy(dtype=float) > 0)]
    values = values[~values.index.duplicated(keep="last")].sort_index()
    if len(values) < 30:
        return None
    return values


def _load_driver_prices(processed_dir: Path) -> dict[str, pd.Series]:
    prices: dict[str, pd.Series] = {}
    for name, sid in DRIVERS:
        loaded = _load_price(processed_dir / f"{sid}.csv")
        if loaded is not None:
            prices[name] = loaded
    if "drv_eurusd" not in prices:
        num = _load_price(processed_dir / "EUR_RUB.csv")
        den = _load_price(processed_dir / "USD_RUB.csv")
        if num is not None and den is not None:
            both = pd.concat([num.rename("n"), den.rename("d")], axis=1).dropna()
            both = both[(both["n"] > 0) & (both["d"] > 0)]
            if len(both) >= 30:
                prices["drv_eurusd"] = both["n"] / both["d"]
    return prices


def _driver_matrix(index, series_id: str, prices: dict[str, pd.Series]) -> np.ndarray:
    """Лог-доходности драйверов на календаре цели. Будущие цены не используются."""
    idx = _naive_daily(index)
    matrix = np.zeros((len(idx), len(DRIVERS)), dtype=np.float32)
    for j, (name, sid) in enumerate(DRIVERS):
        if series_id == sid or name not in prices:
            continue
        price = prices[name]
        aligned = price.reindex(price.index.union(idx)).sort_index().ffill(limit=5).reindex(idx)
        log_price = np.log(aligned.to_numpy(dtype=float))
        returns = np.diff(log_price, prepend=np.nan)
        returns[~np.isfinite(returns)] = 0.0
        matrix[:, j] = returns.astype(np.float32)
    return matrix


def _prefix_lengths(n_points: int, window: int) -> dict[str, int]:
    """Сколько первых точек ряда можно показать детектору для каждого куска.

    Окно обучения заканчивается раньше валидации, поэтому его точки разладки
    считаются без цен проверки и теста. То же между проверкой и тестом.
    """
    n_windows = n_points - window + 1
    lengths = {}
    for name, sl in _temporal_slices(n_windows, window).items():
        if sl.stop <= sl.start:
            continue
        lengths[name] = sl.stop + window - 1
    return lengths


def _detect_on_prefix(df: pd.DataFrame, prefix_len: int, series_id: str) -> list[int]:
    """Точки разладки по первым prefix_len наблюдениям, без хвоста ряда."""
    from core import detect_for_series

    part = df.iloc[:prefix_len][["value"]].copy()
    part["value"] = pd.to_numeric(part["value"], errors="coerce").ffill().bfill()
    values = part["value"].to_numpy(dtype=float)
    if len(part) < 30 or not np.isfinite(values).all() or np.any(values <= 0):
        return []
    return detect_for_series(part, config.get_series_config(series_id), backend="fallback")


def _temporal_slices(n: int, window: int) -> dict[str, slice]:
    """Прошлое → train, затем val, последний кусок → test.

    Между кусками выбрасывается `window` точек, чтобы окно теста не
    содержало дни, по которым train уже видел метку.
    """
    empty = {"train": slice(0, n), "val": slice(0, 0), "test": slice(0, 0)}
    if n < window * 2 + 50:
        return empty
    test_start = int(n * 0.80)
    val_len = max(int(n * 0.10), 1)
    val_end = test_start - window
    val_start = val_end - val_len
    train_end = val_start - window
    if train_end < window or val_start < 0 or val_end <= val_start:
        return empty
    return {
        "train": slice(0, train_end),
        "val": slice(val_start, val_end),
        "test": slice(test_start, n),
    }


def _prepare_series(value: pd.Series, cp_positions: list[int] | None,
                    is_outlier: pd.Series | None,
                    driver_matrix: np.ndarray | None = None) -> pd.DataFrame:
    value = pd.to_numeric(value, errors="coerce").astype(float)
    df = _compute_features(value)

    df["label_cp"] = 0
    if cp_positions:
        for cp in cp_positions:
            if 0 <= cp < len(df):
                df.iloc[cp, df.columns.get_loc("label_cp")] = 1

    if is_outlier is not None:
        df["is_outlier"] = (pd.to_numeric(is_outlier, errors="coerce")
                            .fillna(0).astype(int).to_numpy())
    else:
        df["is_outlier"] = 0

    cp_flags = df["label_cp"].to_numpy()
    cp_pos = np.where(cp_flags == 1)[0]
    days_since = np.full(len(df), -1, dtype=float)
    for i in range(len(df)):
        past = cp_pos[cp_pos <= i]
        if len(past) > 0:
            days_since[i] = i - past[-1]
    df["days_since_last_cp"] = days_since

    if driver_matrix is None or len(driver_matrix) != len(df):
        driver_matrix = np.zeros((len(df), len(DRIVERS)), dtype=np.float32)
    for j, (name, _sid) in enumerate(DRIVERS):
        df[name] = driver_matrix[:, j]

    for f in FEATURES:
        df[f] = pd.to_numeric(df[f], errors="coerce").fillna(0.0)
    return df


def _build_windows_inplace(df: pd.DataFrame, window: int, horizon: int):
    """Возвращает (X, y_tau, y_bin, mask, timestamps) для одного ряда.

    X shape: (n_windows, window, n_features).
    """
    values = df[FEATURES].to_numpy(dtype=np.float32)
    cp_flags = df["label_cp"].to_numpy(dtype=int)
    timestamps = df.index.to_numpy()
    n = len(df)
    if n < window + 2:
        return None

    cp_pos = np.where(cp_flags == 1)[0]
    n_win = n - window + 1

    X = np.empty((n_win, window, len(FEATURES)), dtype=np.float32)
    y_tau = np.empty(n_win, dtype=np.int32)
    y_bin = np.empty(n_win, dtype=np.int32)
    mask = np.empty(n_win, dtype=np.int8)
    ts = np.empty(n_win, dtype=object)

    pos = 0
    for t in range(window - 1, n):
        future = cp_pos[cp_pos > t]
        if len(future) == 0:
            tau = horizon + 1
            b = CENSORED_BIN
            m = 0
        else:
            tau = int(future[0] - t)
            if tau > horizon:
                b = CENSORED_BIN
                m = 0
            else:
                b = min((tau - 1) // BIN_SIZE_DAYS, CENSORED_BIN - 1)
                m = 1
        X[pos] = values[t - window + 1: t + 1]
        y_tau[pos] = tau
        y_bin[pos] = b
        mask[pos] = m
        ts[pos] = timestamps[t]
        pos += 1

    return X, y_tau, y_bin, mask, ts


# --------------------------------------------------------------------------- #
# Фаза 1: сканирование метаданных (без X!)
# --------------------------------------------------------------------------- #
def _scan_real_series(processed_dir: Path, detections_dir: Path, window: int):
    metas = []
    for path in sorted(processed_dir.glob("*.csv")):
        try:
            n = sum(1 for _ in open(path, encoding="utf-8")) - 1
        except Exception:
            continue
        if n < window + 2:
            continue
        if path.stem in EXCLUDED_NN_TARGETS:
            continue
        if config.get_series_config(path.stem).get("kind") == "synthetic":
            continue
        metas.append({
            "series_id": path.stem, "kind": "real",
            "path": path, "n_windows": n - window + 1,
            "detection_path": detections_dir / f"{path.stem}.csv",
        })
    return metas


def _scan_synthetic_series(synth_dir: Path, window: int, max_series: int | None):
    gt_path = synth_dir / "ground_truth.csv"
    if not gt_path.exists():
        print(f"SKIP synthetic: не найден {gt_path}")
        return []
    gt = pd.read_csv(gt_path)
    metas = []
    for _, row in gt.iterrows():
        sid = str(row["series_id"])
        csv_path = synth_dir / f"{sid}.csv"
        if not csv_path.exists():
            continue
        try:
            n = sum(1 for _ in open(csv_path, encoding="utf-8")) - 1
        except Exception:
            continue
        if n < window + 2:
            continue
        raw_cps = row.get("change_points")
        cps = ([] if pd.isna(raw_cps)
               else [int(p.strip()) for p in str(raw_cps).split(";") if p.strip()])
        metas.append({
            "series_id": sid, "kind": "synthetic",
            "path": csv_path, "n_windows": n - window + 1,
            "cp_positions": cps,
        })
    if max_series and len(metas) > max_series:
        rng = np.random.default_rng(0)
        idx = sorted(rng.choice(len(metas), size=max_series, replace=False))
        metas = [metas[i] for i in idx]
        print(f"  synthetic: подвыборка {max_series} из {len(gt)}")
    return metas


# --------------------------------------------------------------------------- #
# Сплиты. Реальный ряд режется по времени (последние 20% — тест).
# Синтетика целиком уходит в один split, 80/10/10 по рядам.
# --------------------------------------------------------------------------- #
def _assign_synthetic(synth_metas, seed=42):
    rng = np.random.default_rng(seed)
    metas = list(synth_metas)
    rng.shuffle(metas)
    if not metas:
        return {"train": [], "val": [], "test": []}
    n_test = max(1, int(len(metas) * 0.1))
    n_val = max(1, int(len(metas) * 0.1))
    return {
        "test": metas[:n_test],
        "val": metas[n_test:n_test + n_val],
        "train": metas[n_test + n_val:],
    }


# --------------------------------------------------------------------------- #
# Фаза 2: запись split'а через memmap
# --------------------------------------------------------------------------- #
def _build_one(meta: dict, window: int, horizon: int,
               driver_prices: dict[str, pd.Series]):
    """Синтетический ряд: точки известны заранее и не зависят от будущего куска."""
    df = pd.read_csv(meta["path"], parse_dates=["timestamp"]).set_index("timestamp")
    prepared = _prepare_series(df["value"], meta.get("cp_positions"), None, None)
    return _build_windows_inplace(prepared, window, horizon)


def _build_real_splits(meta: dict, window: int, horizon: int,
                       driver_prices: dict[str, pd.Series]) -> dict:
    """Реальный ряд: у каждого куска свой прогон детектора по своему префиксу."""
    df = pd.read_csv(meta["path"], parse_dates=["timestamp"]).set_index("timestamp")
    is_outlier = df["is_outlier"] if "is_outlier" in df.columns else None
    drivers = _driver_matrix(df.index, meta["series_id"], driver_prices)
    built = {}
    for split, prefix_len in _prefix_lengths(len(df), window).items():
        prefix_len = min(prefix_len, len(df))
        cps = _detect_on_prefix(df, prefix_len, meta["series_id"])
        inside = [cp for cp in cps if cp < prefix_len]
        print(f"    {meta['series_id']} {split}: {len(inside)} CPs, prefix {prefix_len}")
        prepared = _prepare_series(df["value"], inside, is_outlier, drivers)
        one = _build_windows_inplace(prepared, window, horizon)
        if one is not None:
            built[split] = one
    return built


def _series_plan(real_metas, synth_by_split, window: int):
    """Список (meta, split, slice) и число окон в каждом split."""
    plan = []
    counts = {"train": 0, "val": 0, "test": 0}
    for meta in real_metas:
        slices = _temporal_slices(meta["n_windows"], window)
        for split, sl in slices.items():
            n = sl.stop - sl.start
            if n <= 0:
                continue
            plan.append((meta, split, sl))
            counts[split] += n
    for split, metas in synth_by_split.items():
        for meta in metas:
            sl = slice(0, meta["n_windows"])
            plan.append((meta, split, sl))
            counts[split] += meta["n_windows"]
    return plan, counts


def _write_splits(output: Path, plan, counts, window: int, horizon: int,
                  driver_prices: dict[str, pd.Series]):
    from numpy.lib.format import open_memmap

    stores = {}
    for split, n_total in counts.items():
        if n_total <= 0:
            continue
        split_dir = output / split
        split_dir.mkdir(parents=True, exist_ok=True)
        stores[split] = {
            "X": open_memmap(split_dir / "X.npy", mode="w+", dtype="float32",
                             shape=(n_total, window, len(FEATURES))),
            "y_bin": np.empty(n_total, dtype=np.int32),
            "y_tau": np.empty(n_total, dtype=np.int32),
            "mask": np.empty(n_total, dtype=np.int8),
            "series": np.empty(n_total, dtype=object),
            "ts": np.empty(n_total, dtype=object),
            "source": np.empty(n_total, dtype=object),
            "offset": 0,
            "n_series": 0,
        }

    built_cache_id = None
    built = None
    for i, (meta, split, sl) in enumerate(plan):
        store = stores.get(split)
        if store is None:
            continue
        if built_cache_id != id(meta):
            try:
                if meta["kind"] == "real":
                    built = _build_real_splits(meta, window, horizon, driver_prices)
                else:
                    built = _build_one(meta, window, horizon, driver_prices)
            except Exception as exc:
                print(f"    SKIP {meta['series_id']}: {exc}")
                built = None
            built_cache_id = id(meta)
        chunk = built.get(split) if isinstance(built, dict) else built
        if chunk is None:
            continue
        X_b, y_tau_b, y_bin_b, mask_b, ts_b = chunk
        part = slice(sl.start, min(sl.stop, len(X_b)))
        n_actual = part.stop - part.start
        if n_actual <= 0:
            continue
        offset = store["offset"]
        store["X"][offset:offset + n_actual] = X_b[part]
        store["y_tau"][offset:offset + n_actual] = y_tau_b[part]
        store["y_bin"][offset:offset + n_actual] = y_bin_b[part]
        store["mask"][offset:offset + n_actual] = mask_b[part]
        store["series"][offset:offset + n_actual] = meta["series_id"]
        store["ts"][offset:offset + n_actual] = ts_b[part]
        store["source"][offset:offset + n_actual] = meta["kind"]
        store["offset"] = offset + n_actual
        store["n_series"] += 1
        if (i + 1) % 50 == 0:
            print(f"    written {i + 1}/{len(plan)} chunks")

    results = {}
    for split, store in stores.items():
        store["X"].flush()
        del store["X"]
        offset = store["offset"]
        split_dir = output / split
        np.save(split_dir / "y_bin.npy", store["y_bin"][:offset])
        np.save(split_dir / "y_tau.npy", store["y_tau"][:offset])
        np.save(split_dir / "mask.npy", store["mask"][:offset])
        np.save(split_dir / "series.npy", store["series"][:offset], allow_pickle=True)
        np.save(split_dir / "timestamp.npy", store["ts"][:offset], allow_pickle=True)
        np.save(split_dir / "source.npy", store["source"][:offset], allow_pickle=True)
        if offset != counts[split]:
            print(f"    WARN {split}: записано {offset} из {counts[split]}")
            _trim_memmap(split_dir / "X.npy", offset, window, len(FEATURES))
        results[split] = {"n_series": store["n_series"], "n_windows_actual": offset}
    return results


def _trim_memmap(path: Path, offset: int, window: int, n_features: int) -> None:
    """Сжать X.npy до реально записанных окон, не читая весь файл в RAM."""
    if offset <= 0:
        return
    from numpy.lib.format import open_memmap
    src = np.load(path, mmap_mode="r")
    if src.shape[0] == offset:
        del src
        return
    tmp = path.with_suffix(".trim.npy")
    dst = open_memmap(tmp, mode="w+", dtype="float32", shape=(offset, window, n_features))
    step = 2048
    for start in range(0, offset, step):
        stop = min(start + step, offset)
        dst[start:stop] = np.array(src[start:stop], copy=True)
    dst.flush()
    del dst
    del src
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=config.REPORTS_DIR / "nn_dataset_panel")
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--horizon", type=int, default=HORIZON_DAYS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-synthetic-batch", action="store_true")
    parser.add_argument("--synthetic-dir", type=Path,
                        default=config.RAW_DIR / "synthetic_batch")
    parser.add_argument("--max-synthetic", type=int, default=None,
                        help="ограничить число синтетических рядов (для быстрой проверки)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # --- Фаза 1: скан ---
    print("=== Scan real series ===")
    real_metas = _scan_real_series(config.PROCESSED_DIR,
                                   config.DETECTIONS_DIR, args.window)
    print(f"  найдено {len(real_metas)} рядов")

    synth_metas = []
    if args.include_synthetic_batch:
        print("\n=== Scan synthetic batch ===")
        synth_metas = _scan_synthetic_series(args.synthetic_dir,
                                             args.window, args.max_synthetic)
        print(f"  найдено {len(synth_metas)} рядов")
    else:
        print("\n(синтетика не подключена — флаг --include-synthetic-batch)")

    if not real_metas and not synth_metas:
        print("Нет данных для экспорта.")
        return

    # --- Сплиты ---
    print("\n=== Driver channels ===")
    driver_prices = _load_driver_prices(config.PROCESSED_DIR)
    print(f"  доступны: {sorted(driver_prices) or 'нет'}")
    print(f"  цели без рядов: {sorted(EXCLUDED_NN_TARGETS)}")

    synth_by_split = _assign_synthetic(synth_metas, seed=args.seed)
    plan, counts = _series_plan(real_metas, synth_by_split, args.window)
    print("\n=== Splits (real: temporal holdout, synth: by series) ===")
    for name, n_windows in counts.items():
        print(f"  {name}: {n_windows} windows")

    # --- Фаза 2: запись ---
    print("\n=== Writing splits (memmap) ===")
    results = _write_splits(args.output, plan, counts, args.window, args.horizon,
                            driver_prices)
    for name, info in results.items():
        print(f"  {name}: {info['n_windows_actual']} windows")

    # --- Metadata ---
    metadata = {
        "version": 5,
        "created_by": "build_nn_dataset.py",
        "window": args.window,
        "horizon_days": args.horizon,
        "bin_size_days": BIN_SIZE_DAYS,
        "n_bins": N_BINS,
        "censored_bin": CENSORED_BIN,
        "target": "5-day bin of the next change point",
        "features": FEATURES,
        "drivers": [{"feature": name, "series": sid} for name, sid in DRIVERS],
        "excluded_targets": sorted(EXCLUDED_NN_TARGETS),
        "real_split": "temporal holdout, last 20% test, embargo = window",
        "real_labels": "detector rerun on each split prefix; train CPs do not see val/test prices",
        "include_synthetic_batch": args.include_synthetic_batch,
        "max_synthetic": args.max_synthetic,
        "driver_series_found": sorted(driver_prices),
        "splits": {name: {
            "n_windows": results.get(name, {}).get("n_windows_actual", 0),
        } for name in counts if counts[name]},
        "storage_note": "X.npy — несжатый, поддерживает np.load(..., mmap_mode='r')",
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Bin distribution (train) ---
    train_dir = args.output / "train"
    if (train_dir / "y_bin.npy").exists():
        y_bin = np.load(train_dir / "y_bin.npy")
        dist = np.bincount(y_bin, minlength=CENSORED_BIN + 1)
        lines = ["Train bin distribution:", ""]
        for b, c in enumerate(dist):
            label = ("CENSORED" if b == CENSORED_BIN
                     else f"[{b*BIN_SIZE_DAYS+1}-{(b+1)*BIN_SIZE_DAYS}]d")
            pct = c / len(y_bin) if len(y_bin) else 0
            lines.append(f"  {b:2d} ({label:>12}): {c:7d} ({pct:6.1%})")
        text = "\n".join(lines)
        (args.output / "bin_distribution.txt").write_text(text, encoding="utf-8")
        print("\n" + text)

    baselines = _score_real_baselines(args.output)
    if baselines:
        metadata["real_test_baselines"] = baselines
        (args.output / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\nReal test baselines (exact 5-day cell):")
        print(f"  known windows: {baselines['n_known_real']}")
        print(f"  most frequent train bin: {baselines['majority_exact']:.1%}")
        print(f"  repeat last gap:         {baselines['last_gap_exact']:.1%}")

    print(f"\nMetadata: {args.output / 'metadata.json'}")
    print(f"Готово: {args.output}")


def _score_real_baselines(output: Path) -> dict:
    """Два ориентира на будущем куске реальных рядов, без нейросети."""
    test_dir = output / "test"
    train_dir = output / "train"
    needed = ("X.npy", "y_bin.npy", "mask.npy", "source.npy")
    if not all((test_dir / name).exists() for name in needed):
        return {}
    if not (train_dir / "y_bin.npy").exists() or not (train_dir / "source.npy").exists():
        return {}
    y_test = np.load(test_dir / "y_bin.npy")
    mask = np.load(test_dir / "mask.npy")
    source = np.load(test_dir / "source.npy", allow_pickle=True)
    known = (source == "real") & (mask == 1)
    if not known.any():
        return {}
    y = y_test[known]
    gap_idx = FEATURES.index("days_since_last_cp")
    X = np.load(test_dir / "X.npy", mmap_mode="r")
    gap = np.rint(np.array(X[known, -1, gap_idx], dtype=float)).astype(int)
    pred_gap = np.full(len(y), CENSORED_BIN, dtype=int)
    in_horizon = (gap >= 1) & (gap <= HORIZON_DAYS)
    pred_gap[in_horizon] = np.minimum((gap[in_horizon] - 1) // BIN_SIZE_DAYS, N_BINS - 1)

    y_train = np.load(train_dir / "y_bin.npy")
    src_train = np.load(train_dir / "source.npy", allow_pickle=True)
    mask_train = np.load(train_dir / "mask.npy")
    train_known = y_train[(src_train == "real") & (mask_train == 1)]
    if len(train_known):
        majority = int(np.bincount(train_known, minlength=CENSORED_BIN + 1).argmax())
    else:
        majority = CENSORED_BIN
    return {
        "n_known_real": int(known.sum()),
        "majority_bin": majority,
        "majority_exact": float((y == majority).mean()),
        "last_gap_exact": float((pred_gap == y).mean()),
    }


if __name__ == "__main__":
    main()