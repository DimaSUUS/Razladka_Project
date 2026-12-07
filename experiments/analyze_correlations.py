import _path
"""EDA корреляций между FX-парами (и опционально всеми сериями)."""
from pathlib import Path
import numpy as np
import pandas as pd
import config


def load_processed(sid: str) -> pd.Series:
    path = config.PROCESSED_DIR / f"{sid}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    return df["value"]


def log_returns(s: pd.Series) -> pd.Series:
    return np.log(s).diff().dropna()


def load_cp_dates(sid: str) -> set:
    path = config.DETECTIONS_DIR / f"{sid}.csv"
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(pd.to_datetime(df["timestamp"]).dt.normalize())


def analyze_pair_correlation(pairs: list[tuple[str, str]]):
    """Корреляция доходностей на разных горизонтах."""
    print("\n=== 1. Correlation of log-returns ===")
    print(f"{'pair':<25} {'full':>8} {'rolling_30d_mean':>18} {'rolling_30d_std':>18}")
    results = {}
    for a, b in pairs:
        sa, sb = load_processed(a), load_processed(b)
        if sa is None or sb is None:
            continue
        ra, rb = log_returns(sa), log_returns(sb)
        # Align
        df = pd.concat([ra, rb], axis=1, keys=["a", "b"]).dropna()
        if len(df) < 60:
            continue
        full_corr = df["a"].corr(df["b"])
        roll = df["a"].rolling(30).corr(df["b"]).dropna()
        print(f"{a} vs {b:<12} {full_corr:+8.3f} {roll.mean():+18.3f} {roll.std():18.3f}")
        results[(a, b)] = {"full": full_corr, "roll_mean": roll.mean(), "roll_std": roll.std()}
    return results


def analyze_cp_synchrony(pairs: list[tuple[str, str]]):
    """Сколько CP-дат пересекается между парами."""
    print("\n=== 2. CP event synchrony ===")
    print(f"{'pair':<25} {'|A|':>5} {'|B|':>5} {'common':>7} {'jaccard':>9} {'within_5d':>10}")
    for a, b in pairs:
        cps_a, cps_b = load_cp_dates(a), load_cp_dates(b)
        if not cps_a or not cps_b:
            continue
        common = len(cps_a & cps_b)
        union = len(cps_a | cps_b)
        jaccard = common / union if union else 0.0
        # Сколько CP в A имеют CP в B в пределах ±5 дней
        within = sum(1 for ca in cps_a
                     if any(abs((ca - cb).days) <= 5 for cb in cps_b))
        within_rate = within / len(cps_a) if cps_a else 0.0
        print(f"{a} vs {b:<12} {len(cps_a):>5} {len(cps_b):>5} "
              f"{common:>7} {jaccard:>9.3f} {within_rate:>10.2%}")


def analyze_lead_lag(pairs: list[tuple[str, str]], max_lag: int = 10):
    """Cross-correlation доходностей с лагом -k..+k."""
    print(f"\n=== 3. Lead-lag (cross-corr, lag = -{max_lag}..+{max_lag}) ===")
    print(f"{'pair':<25} {'best_lag':>9} {'best_corr':>10} {'interpretation':<30}")
    for a, b in pairs:
        sa, sb = load_processed(a), load_processed(b)
        if sa is None or sb is None:
            continue
        ra, rb = log_returns(sa), log_returns(sb)
        df = pd.concat([ra, rb], axis=1, keys=["a", "b"]).dropna()
        if len(df) < 60:
            continue
        best_lag, best_corr = 0, 0.0
        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                c = df["a"].corr(df["b"].shift(-lag))
            else:
                c = df["a"].corr(df["b"].shift(-lag))
            if abs(c) > abs(best_corr):
                best_corr, best_lag = c, lag
        if best_lag > 0:
            interp = f"{a} leads {b} by {best_lag}d"
        elif best_lag < 0:
            interp = f"{b} leads {a} by {-best_lag}d"
        else:
            interp = "synchronous"
        print(f"{a} vs {b:<12} {best_lag:>+9d} {best_corr:+10.3f} {interp:<30}")


def main():
    pairs = [
        ("USD_RUB", "EUR_RUB"),
        ("USD_RUB", "CNY_RUB"),
        ("EUR_RUB", "CNY_RUB"),
    ]
    print("=" * 80)
    print("FX CORRELATION ANALYSIS")
    print("=" * 80)
    analyze_pair_correlation(pairs)
    analyze_cp_synchrony(pairs)
    analyze_lead_lag(pairs)
    print("\nDone. Проверьте, есть ли смысл добавлять cross-features.")


if __name__ == "__main__":
    main()