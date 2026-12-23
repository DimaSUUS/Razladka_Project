"""Экран проекта и мнение сети по графику напряжения.

Без флага собирает страницу из уже посчитанного мнения.
`python exhibit.py --train` заново учит сеть и затем собирает страницу.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

import config

OUT = config.REPORTS_DIR / "view" / "index.html"
OPINION_PATH = config.REPORTS_DIR / "tension_nn" / "opinion.json"
SKIP = {"synth_mu_shift", "synth_sigma_shift", "synth_random_walk"}

MARKET = {
    "USD_RUB": "доллар к рублю",
    "EUR_RUB": "евро к рублю",
    "CNY_RUB": "юань к рублю",
    "EUR_USD": "евро к доллару",
    "EURUSD": "евро к доллару",
    "USD_CNY": "доллар к юаню",
    "EUR_CNY": "евро к юаню",
    "AUDUSD": "австралийский доллар к доллару",
    "GBPUSD": "фунт стерлингов к доллару",
    "USDCAD": "доллар к канадскому доллару",
    "USDCHF": "доллар к швейцарскому франку",
    "USDJPY": "доллар к иене",
    "USDBRL": "доллар к бразильскому реалу",
    "USDINR": "доллар к индийской рупии",
    "USDMXN": "доллар к мексиканскому песо",
    "USDNOK": "доллар к норвежской кроне",
    "USDSEK": "доллар к шведской кроне",
    "USDTRY": "доллар к турецкой лире",
    "USDZAR": "доллар к южноафриканскому рэнду",
    "BTC-USD": "биткоин к доллару",
    "AAPL": "акции Apple",
    "SPY": "фонд акций S&P 500",
    "TLT": "долгосрочные облигации США",
    "USO": "нефть",
}

BIN = 5
HORIZON = 180
N_BINS = HORIZON // BIN
CENSORED = N_BINS
WINDOW = 40
TRAIN_END = np.datetime64("2022-01-01")
TEST_START = np.datetime64("2023-01-01")


def tension(price: pd.Series) -> pd.Series:
    """Доля шоковых дней за последние 20 сессий. Шок — ход больше 2σ."""
    logp = np.log(price.to_numpy(float))
    ret = pd.Series(logp, index=price.index).diff()
    scale = ret.rolling(60, min_periods=20).std()
    shock = (ret.abs() > 2.0 * scale).astype(float)
    shock[scale.isna() | (scale <= 0)] = np.nan
    return shock.rolling(20, min_periods=10).mean()


def _pack(series_id: str, price: pd.Series, cp_dates: list[str]) -> dict:
    price = price.sort_index()
    price = price[~price.index.duplicated(keep="last")]
    line = tension(price)
    dates = [d.strftime("%Y-%m-%d") for d in price.index]
    by_date = dict(zip(dates, price.to_numpy(float)))
    marks = [d for d in dates if d in set(cp_dates)]
    return {
        "id": series_id,
        "label": MARKET.get(series_id, series_id),
        "dates": dates,
        "value": [round(float(v), 4) for v in price.to_numpy(float)],
        "tension": [None if not np.isfinite(v) else round(float(v), 3) for v in line.to_numpy(float)],
        "cp": marks,
        "cp_y": [round(float(by_date[d]), 4) for d in marks],
    }


def load_series() -> list[dict]:
    rows = []
    for path in sorted(config.PROCESSED_DIR.glob("*.csv")):
        if path.stem in SKIP:
            continue
        det = config.DETECTIONS_DIR / f"{path.stem}.csv"
        if not det.exists():
            continue
        df = pd.read_csv(path, parse_dates=["timestamp"])
        value = pd.to_numeric(df["value"], errors="coerce")
        value.index = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        value = value[np.isfinite(value) & (value > 0)]
        cps = pd.read_csv(det)
        dates = pd.to_datetime(cps["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d").dropna().tolist()
        rows.append(_pack(path.stem, value, dates))
    have = {row["id"] for row in rows}
    rows.extend(_extra_fx(have))
    rows.sort(key=lambda row: (row["id"] != "USD_RUB", row["id"]))
    return rows


def _extra_fx(have: set[str]) -> list[dict]:
    raw = config.RAW_DIR / "policy_fx"
    cache_path = raw / "cps_cache.json"
    if not cache_path.exists():
        return []
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    by_id = {}
    for key, splits in cache.items():
        by_id[key.split(":")[0]] = splits.get("test") or []
    rows = []
    for sid, cps in sorted(by_id.items()):
        if sid in have or sid in {"USD_RUB", "USDCNY", "DX-Y.NYB"}:
            continue
        path = raw / f"yf_{sid.replace('=', '').replace('-', '')}X.csv"
        if not path.exists():
            alt = list(raw.glob(f"yf_{sid}*.csv"))
            path = alt[0] if alt else path
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        value = pd.to_numeric(df["value"], errors="coerce")
        value.index = pd.to_datetime(df["date"]).dt.tz_localize(None)
        value = value[np.isfinite(value) & (value > 0)]
        rows.append(_pack(sid, value, cps))
    return rows


def build_page(series: list[dict] | None = None) -> Path:
    series = load_series() if series is None else series
    opinion = json.loads(OPINION_PATH.read_text(encoding="utf-8")) if OPINION_PATH.exists() else {}
    payload = json.dumps(series, ensure_ascii=False).replace("<", "\\u003c")
    opinion_json = json.dumps(opinion, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("view_template.html").read_text(encoding="utf-8")
    html = (template
            .replace("__PLOTLY_JS__", get_plotlyjs())
            .replace("__SERIES__", payload)
            .replace("__OPINION__", opinion_json))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"series {len(series)} opinion {bool(opinion)} -> {OUT}")
    return OUT


def _windows(series: dict):
    dates = np.array(series["dates"], dtype="datetime64[D]")
    line = np.array([np.nan if v is None else v for v in series["tension"]], dtype=float)
    cp_dates = np.array(series["cp"], dtype="datetime64[D]") if series["cp"] else np.array([], dtype="datetime64[D]")
    cp_idx = np.searchsorted(dates, cp_dates) if len(cp_dates) else np.array([], dtype=int)
    cp_idx = cp_idx[(cp_idx >= 0) & (cp_idx < len(dates))]
    xs, ys, when = [], [], []
    for i in range(WINDOW - 1, len(dates)):
        block = line[i - WINDOW + 1: i + 1]
        if not np.isfinite(block).all():
            continue
        nxt = cp_idx[cp_idx > i]
        if len(nxt) == 0:
            y = CENSORED
        else:
            tau = int(nxt[0] - i)
            y = CENSORED if tau > HORIZON else min((tau - 1) // BIN, CENSORED - 1)
        xs.append(block.astype(np.float32))
        ys.append(y)
        when.append(dates[i])
    if not xs:
        return None
    return np.vstack(xs), np.asarray(ys, np.int64), np.asarray(when)


def _score(pred, y) -> dict:
    known = y < CENSORED
    if not known.any():
        return {"n_known": 0, "exact_bin_hit": None, "medae_days": None}
    day = np.where(pred >= CENSORED, HORIZON + 1, pred * BIN + BIN / 2)
    true = y * BIN + BIN / 2
    return {
        "n_known": int(known.sum()),
        "exact_bin_hit": float((pred[known] == y[known]).mean()),
        "medae_days": float(np.median(np.abs(day[known] - true[known]))),
    }


def train_opinion() -> dict:
    """Учит сеть на напряжении до 2022 года и записывает мнение по каждому ряду."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    class TensionNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(WINDOW, 32), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(32, 32), nn.ReLU(),
                nn.Linear(32, CENSORED + 1),
            )

        def forward(self, x):
            return self.net(x)

    bags = []
    for item in load_series():
        packed = _windows(item)
        if packed is not None:
            bags.append((item["id"], packed))
    x = np.vstack([b[1][0] for b in bags])
    y = np.concatenate([b[1][1] for b in bags])
    when = np.concatenate([b[1][2] for b in bags])
    train = when < TRAIN_END
    test = when >= TEST_START
    mu = x[train].mean(axis=0)
    sd = x[train].std(axis=0)
    sd[sd < 1e-6] = 1.0

    def norm(a):
        return (a - mu) / sd

    model = TensionNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(norm(x[train])), torch.tensor(y[train])),
        batch_size=256, shuffle=True,
    )
    for _epoch in range(12):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(norm(x))).numpy()
    pred = logits.argmax(1)
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    known_train = y[train] < CENSORED
    maj = int(np.bincount(y[train][known_train]).argmax()) if known_train.any() else 0
    report = {
        "test": _score(pred[test], y[test]),
        "baseline_majority_known_bin": _score(np.full(int(test.sum()), maj), y[test]),
        "series": {},
    }
    offset = 0
    for sid, packed in bags:
        n = len(packed[1])
        last = n - 1
        chosen = int(pred[offset + last])
        call = {
            "as_of": str(packed[2][last]),
            "named": chosen < CENSORED,
            "confidence": float(prob[offset + last, chosen]),
        }
        if chosen < CENSORED:
            call["day_lo"] = int(chosen * BIN + 1)
            call["day_hi"] = int((chosen + 1) * BIN)
        report["series"][sid] = call
        offset += n
    OPINION_PATH.parent.mkdir(parents=True, exist_ok=True)
    OPINION_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", OPINION_PATH)
    return report


def main():
    parser = argparse.ArgumentParser(description="Собрать экран проекта")
    parser.add_argument("--train", action="store_true", help="заново обучить сеть напряжения")
    args = parser.parse_args()
    if args.train:
        train_opinion()
    build_page()


if __name__ == "__main__":
    main()
