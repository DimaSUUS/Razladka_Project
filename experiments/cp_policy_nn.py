"""Сеть срока до разладки с денежной ставкой в признаках.

Экономисты датируют точку по всей истории (Bai–Perron). В прогноз ставки
кладут как причину смены режима, известную до следующего дня цены.
Здесь один кадр на пятидневку перед каждой точкой, без сотен копий.
Тест — точки после 2021 года. Детектор на обучении не видит цены теста.
"""
from __future__ import annotations
import _path

import json
import re
import ssl
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config
from core import detect_for_series

RAW = config.RAW_DIR / "policy_fx"
OUT = config.REPORTS_DIR / "cp_policy_nn"
BIN = 5
HORIZON = 180
N_BINS = HORIZON // BIN
LEADS = list(range(BIN // 2, HORIZON, BIN))
TRAIN_END = pd.Timestamp("2018-12-31")
VAL_END = pd.Timestamp("2021-12-31")
FX_CFG = {"detection_space": "log_returns", "kind": "fx"}

PAIRS = [
    ("EURUSD", "EURUSD=X", "ecb"),
    ("GBPUSD", "GBPUSD=X", "boe"),
    ("USDJPY", "USDJPY=X", "boj"),
    ("AUDUSD", "AUDUSD=X", None),
    ("USDCHF", "USDCHF=X", None),
    ("USDCAD", "USDCAD=X", None),
    ("USDSEK", "USDSEK=X", None),
    ("USDNOK", "USDNOK=X", None),
    ("USDMXN", "USDMXN=X", None),
    ("USDZAR", "USDZAR=X", None),
    ("USDTRY", "USDTRY=X", None),
    ("USDBRL", "USDBRL=X", None),
    ("USDINR", "USDINR=X", None),
    ("USDCNY", "USDCNY=X", None),
    ("USD_RUB", None, "cbr"),
]

FEATURE_NAMES = [
    "ret1", "ret5", "ret20", "ret60",
    "vol20", "vol60",
    "us_level", "us_d20", "us_d60",
    "home_level", "home_d20", "home_d60",
    "oil20", "dxy20",
    "days_since",
]


def _get(url: str, dest: Path, timeout: int = 25) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 200:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    ctx = ssl._create_unverified_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        dest.write_bytes(resp.read())
    return dest


def _fred(series_id: str) -> pd.Series | None:
    path = RAW / f"fred_{series_id}.csv"
    try:
        _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", path)
        df = pd.read_csv(path)
    except Exception as exc:
        print("fred skip", series_id, exc)
        return None
    if df.shape[1] < 2:
        return None
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    s = df.dropna().set_index("date")["value"].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    print("fred", series_id, len(s), s.index.min().date(), s.index.max().date())
    return s


def _cbr_keyrate() -> pd.Series | None:
    path = RAW / "cbr_keyrate.html"
    url = ("https://www.cbr.ru/hd_base/KeyRate/?UniDbQuery.Posted=True"
           "&UniDbQuery.From=17.09.2013&UniDbQuery.To=07.12.2026")
    try:
        _get(url, path)
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        print("cbr keyrate skip", exc)
        return None
    found = re.findall(r"(\d{2}\.\d{2}\.\d{4})</td>\s*<td[^>]*>([\d]+[,.][\d]+)", text)
    if not found:
        print("cbr keyrate: таблица не разобрана", len(text))
        return None
    dates = pd.to_datetime([d for d, _ in found], dayfirst=True)
    vals = [float(v.replace(",", ".")) for _, v in found]
    s = pd.Series(vals, index=dates).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    print("cbr keyrate", len(s), s.index.min().date(), s.index.max().date())
    return s


def _yf(ticker: str) -> pd.Series | None:
    path = RAW / f"yf_{ticker.replace('=', '').replace('-', '')}.csv"
    if not path.exists() or path.stat().st_size < 200:
        import yfinance as yf
        frame = yf.download(ticker, start="2004-01-01", progress=False, auto_adjust=True)
        if frame is None or len(frame) == 0:
            print("yf empty", ticker)
            return None
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        close = frame["Close"] if "Close" in frame.columns else frame.iloc[:, 0]
        close = close.rename("value").reset_index()
        close.columns = ["date", "value"]
        close.to_csv(path, index=False)
    df = pd.read_csv(path, parse_dates=["date"])
    s = pd.to_numeric(df["value"], errors="coerce")
    s.index = pd.to_datetime(df["date"]).dt.tz_localize(None)
    s = s[np.isfinite(s.to_numpy(float)) & (s.to_numpy(float) > 0)].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    print("yf", ticker, len(s))
    return s


def _local_rub() -> pd.Series:
    df = pd.read_csv(config.PROCESSED_DIR / "USD_RUB.csv", parse_dates=["timestamp"])
    s = pd.to_numeric(df["value"], errors="coerce")
    s.index = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    s = s[np.isfinite(s) & (s > 0)].sort_index()
    return s[~s.index.duplicated(keep="last")]


def _align_rate(rate: pd.Series | None, index: pd.DatetimeIndex) -> pd.Series:
    if rate is None or rate.empty:
        return pd.Series(0.0, index=index)
    return rate.reindex(rate.index.union(index)).sort_index().ffill().reindex(index).fillna(0.0)


def _logret_sum(price: pd.Series, index: pd.DatetimeIndex, window: int) -> pd.Series:
    aligned = price.reindex(price.index.union(index)).sort_index().ffill(limit=5).reindex(index)
    logp = np.log(aligned.to_numpy(float))
    out = pd.Series(logp, index=index).diff(window)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _detect_splits(series_id: str, price: pd.Series):
    cache_path = RAW / "cps_cache.json"
    cache = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    key = f"{series_id}:{len(price)}:{price.index.max().date()}"
    if key in cache:
        found = {split: [pd.Timestamp(t) for t in stamps] for split, stamps in cache[key].items()}
        print("  cps cache", series_id)
    else:
        df = pd.DataFrame({"value": price.to_numpy(float)}, index=price.index)
        dates = price.index
        bounds = {
            "train": dates[dates <= TRAIN_END],
            "val": dates[dates <= VAL_END],
            "test": dates,
        }
        found = {}
        for split, idx in bounds.items():
            if len(idx) < 80:
                found[split] = []
                continue
            part = df.loc[idx]
            try:
                pos = detect_for_series(part.reset_index(drop=True), FX_CFG, backend="fallback")
            except Exception as exc:
                print("  detect fail", split, exc)
                found[split] = []
                continue
            found[split] = [idx[i] for i in pos if 0 <= i < len(idx)]
        cache[key] = {split: [str(pd.Timestamp(t).date()) for t in stamps] for split, stamps in found.items()}
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    lo = {"train": pd.Timestamp("1990-01-01"), "val": TRAIN_END, "test": VAL_END}
    hi = {"train": TRAIN_END, "val": VAL_END, "test": pd.Timestamp("2100-01-01")}
    assigned = {}
    for split, stamps in found.items():
        assigned[split] = [t for t in stamps if lo[split] < t <= hi[split]]
    return assigned, found


def _state(price: pd.Series, us: pd.Series, home: pd.Series, oil: pd.Series, dxy: pd.Series, cps: list[pd.Timestamp]):
    logp = np.log(price.to_numpy(float))
    ret = pd.Series(logp, index=price.index).diff()
    us_a = _align_rate(us, price.index).shift(1)
    home_a = _align_rate(home, price.index).shift(1)
    frame = pd.DataFrame(index=price.index)
    frame["ret1"] = ret
    frame["ret5"] = pd.Series(logp, index=price.index).diff(5)
    frame["ret20"] = pd.Series(logp, index=price.index).diff(20)
    frame["ret60"] = pd.Series(logp, index=price.index).diff(60)
    frame["vol20"] = ret.rolling(20).std()
    frame["vol60"] = ret.rolling(60).std()
    frame["us_level"] = us_a
    frame["us_d20"] = us_a.diff(20)
    frame["us_d60"] = us_a.diff(60)
    frame["home_level"] = home_a
    frame["home_d20"] = home_a.diff(20)
    frame["home_d60"] = home_a.diff(60)
    frame["oil20"] = _logret_sum(oil, price.index, 20)
    frame["dxy20"] = _logret_sum(dxy, price.index, 20)
    since = np.full(len(price), -1.0)
    cp_idx = [price.index.get_indexer([t], method="pad")[0] for t in cps]
    cp_idx = [i for i in cp_idx if i >= 0]
    for i in range(len(price)):
        past = [c for c in cp_idx if c <= i]
        if past:
            since[i] = i - past[-1]
    frame["days_since"] = since
    return frame.replace([np.inf, -np.inf], np.nan)


def _snapshots(series_id: str, price: pd.Series, state: pd.DataFrame, cps: list[pd.Timestamp]):
    xs, ys, events = [], [], []
    for cp in cps:
        loc = price.index.get_indexer([cp], method="nearest")[0]
        if abs((price.index[loc] - cp).days) > 3:
            continue
        for lead in LEADS:
            t = loc - lead
            if t < 60:
                continue
            row = state.iloc[t][FEATURE_NAMES]
            if row.isna().any():
                continue
            xs.append(row.to_numpy(np.float32))
            ys.append((lead - 1) // BIN)
            events.append(f"{series_id}:{pd.Timestamp(cp).date()}")
    return xs, ys, events


class PolicyCPNet(nn.Module):
    """Короткое состояние режима, не длинное окно цены."""

    def __init__(self, d_in: int, n_bins: int = N_BINS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_bins),
        )

    def forward(self, x):
        return self.net(x)


def _macro(pred: np.ndarray, y: np.ndarray, events: list[str]) -> dict:
    exact = pred == y
    within = np.abs(pred - y) <= 1
    day_err = np.abs((pred * BIN + BIN / 2) - (y * BIN + BIN / 2))
    groups: dict[str, list[int]] = {}
    for i, event in enumerate(events):
        groups.setdefault(event, []).append(i)
    return {
        "n_events": len(groups),
        "n_rows": int(len(y)),
        "exact_bin_hit": float(np.mean([exact[idx].mean() for idx in groups.values()])) if groups else 0.0,
        "within_1_bin": float(np.mean([within[idx].mean() for idx in groups.values()])) if groups else 0.0,
        "medae_days": float(np.median([np.median(day_err[idx]) for idx in groups.values()])) if groups else None,
    }


def _fit(train, val, test):
    xtr, ytr, _ = train
    mu = xtr.mean(axis=0)
    sd = xtr.std(axis=0)
    sd[sd < 1e-6] = 1.0

    def norm(x):
        return (x - mu) / sd

    model = PolicyCPNet(xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(norm(xtr)), torch.tensor(ytr)),
        batch_size=128, shuffle=True,
    )
    best_state = None
    best_exact = -1.0
    stale = 0
    for epoch in range(40):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(norm(val[0])))
            pred = logits.argmax(dim=1).numpy()
        score = _macro(pred, val[1], val[2])
        print(f"  epoch {epoch:02d} val exact {score['exact_bin_hit']:.3f} medae {score['medae_days']}")
        if score["exact_bin_hit"] > best_exact:
            best_exact = score["exact_bin_hit"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(norm(test[0]))).argmax(dim=1).numpy()
    return model, _macro(pred, test[1], test[2]), (mu, sd)


class PolicyCPReg(nn.Module):
    """Та же сеть, на выходе число дней до точки."""

    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _fit_reg(train, val, test):
    xtr, ytr, _ = train
    mu = xtr.mean(axis=0)
    sd = xtr.std(axis=0)
    sd[sd < 1e-6] = 1.0
    y_days = ytr.astype(np.float32) * BIN + BIN / 2

    def norm(x):
        return (x - mu) / sd

    model = PolicyCPReg(xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.SmoothL1Loss()
    loader = DataLoader(
        TensorDataset(torch.tensor(norm(xtr)), torch.tensor(y_days)),
        batch_size=128, shuffle=True,
    )
    best_state, best_medae, stale = None, 1e9, 0
    for epoch in range(40):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            days = model(torch.tensor(norm(val[0]))).numpy()
        pred = np.minimum((np.clip(np.rint(days), 1, HORIZON).astype(int) - 1) // BIN, N_BINS - 1)
        score = _macro(pred, val[1], val[2])
        print(f"  reg epoch {epoch:02d} val exact {score['exact_bin_hit']:.3f} medae {score['medae_days']}")
        if score["medae_days"] < best_medae:
            best_medae = score["medae_days"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        days = model(torch.tensor(norm(test[0]))).numpy()
    pred = np.minimum((np.clip(np.rint(days), 1, HORIZON).astype(int) - 1) // BIN, N_BINS - 1)
    return _macro(pred, test[1], test[2]), pred
    xtr, ytr, _ = train
    mu = xtr.mean(axis=0)
    sd = xtr.std(axis=0)
    sd[sd < 1e-6] = 1.0

    def norm(x):
        return (x - mu) / sd

    model = PolicyCPNet(xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(norm(xtr)), torch.tensor(ytr)),
        batch_size=128, shuffle=True,
    )
    best_state = None
    best_exact = -1.0
    stale = 0
    for epoch in range(40):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(norm(val[0])))
            pred = logits.argmax(dim=1).numpy()
        score = _macro(pred, val[1], val[2])
        print(f"  epoch {epoch:02d} val exact {score['exact_bin_hit']:.3f} medae {score['medae_days']}")
        if score["exact_bin_hit"] > best_exact:
            best_exact = score["exact_bin_hit"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(norm(test[0]))).argmax(dim=1).numpy()
    return model, _macro(pred, test[1], test[2]), (mu, sd)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    us = _fred("DFF")
    tnx = _yf("^TNX")
    if us is None:
        us = tnx
        print("US rate source: 10y yield ^TNX")
    else:
        print("US rate source: FRED DFF")
    ecb = _fred("ECBDFR")
    boe = None
    boj = None
    home_map = {"ecb": ecb, "boe": boe, "boj": boj, "cbr": _cbr_keyrate(), None: None}
    oil = _yf("CL=F")
    dxy = _yf("DX-Y.NYB")
    if oil is None:
        oil = pd.Series(dtype=float)
    if dxy is None:
        dxy = pd.Series(dtype=float)

    buckets = {name: [] for name in ("train", "val", "test")}
    for series_id, ticker, home_name in PAIRS:
        price = _local_rub() if ticker is None else _yf(ticker)
        if price is None or len(price) < 400:
            print("skip", series_id)
            continue
        assigned, all_cps = _detect_splits(series_id, price)
        print(series_id, {k: len(v) for k, v in assigned.items()})
        for split, cps in assigned.items():
            prefix_end = {"train": TRAIN_END, "val": VAL_END, "test": price.index.max()}[split]
            prefix = price.loc[:prefix_end]
            state = _state(prefix, us, home_map.get(home_name), oil, dxy, all_cps[split])
            xs, ys, events = _snapshots(series_id, prefix, state, cps)
            if xs:
                buckets[split].append((np.vstack(xs), np.asarray(ys, np.int64), events))

    packed = {}
    for split, parts in buckets.items():
        packed[split] = (
            np.vstack([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            [e for p in parts for e in p[2]],
        )
        print(split, packed[split][0].shape, "events", len(set(packed[split][2])))

    ytr = packed["train"][1]
    maj = int(np.bincount(ytr, minlength=N_BINS).argmax())
    base = _macro(np.full(len(packed["test"][1]), maj), packed["test"][1], packed["test"][2])
    base["name"] = "majority_train_bin"
    print("baseline", base)

    days_tr = ytr.astype(float) * BIN + BIN / 2
    mid = int(np.median(days_tr))
    mid_bin = min((max(mid, 1) - 1) // BIN, N_BINS - 1)
    base_mid = _macro(np.full(len(packed["test"][1]), mid_bin), packed["test"][1], packed["test"][2])
    base_mid["name"] = "median_horizon"
    print("baseline_median", base_mid)

    _, test_score, _ = _fit(packed["train"], packed["val"], packed["test"])
    test_score["name"] = "policy_mlp"
    print("test", test_score)
    reg_score, _ = _fit_reg(packed["train"], packed["val"], packed["test"])
    reg_score["name"] = "policy_mlp_days"
    print("test_reg", reg_score)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "baseline_majority_bin": base,
        "baseline_median_horizon": base_mid,
        "test_classifier": test_score,
        "test_regressor": reg_score,
        "features": FEATURE_NAMES,
        "us_rate": "FRED DFF or 10y yield ^TNX",
        "home_rate": "CBR key rate where the pair is USD_RUB; ECB if the file downloaded",
        "n_events": {name: len(set(packed[name][2])) for name in packed},
    }
    (OUT / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT / "results.json")


if __name__ == "__main__":
    main()
