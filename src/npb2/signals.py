from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (30, 90, 180)


def decision_frame_from_completed_indicators(indicators: pd.DataFrame) -> pd.DataFrame:
    """Align completed-bar indicators to the next session's decision timestamp.

    Row t in the returned frame contains values known at the end of t-1.
    The caller must execute those decisions against the unshifted market bar t.
    """
    if not indicators.index.is_monotonic_increasing:
        raise ValueError("Indicator index must be chronological")
    if indicators.index.has_duplicates:
        raise ValueError("Indicator index must be unique")
    return indicators.shift(1)


def compute_asset_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute frozen SPEC_FREEZE v1.1 indicators strictly on completed daily closes.

    Horizon-scale correction: TS(h) divides h-day simple return by h-day
    horizon-matched volatility (sample_std(h) * sqrt(h)) so 30/90/180d scores
    share the same unitless t-statistic scale.
    """
    required = {"open", "high", "low", "close", "quote_asset_volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {sorted(missing)}")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("Asset DataFrame index must be strictly chronological and unique")

    close = df["close"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    qvol = df["quote_asset_volume"].astype("float64")
    prev_close = close.shift(1)
    daily_ret = close.pct_change()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    ema_100 = close.ewm(span=100, adjust=False, min_periods=100).mean()
    med_qvol_30 = qvol.rolling(30, min_periods=30).median()
    vol_20_ann = daily_ret.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(365.0)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["ema_100"] = ema_100
    out["atr_14"] = atr_14
    out["med_qvol_30"] = med_qvol_30
    out["vol_20_ann"] = vol_20_ann

    for h in HORIZONS:
        ret_h = close / close.shift(h) - 1.0
        vol_h = daily_ret.rolling(h, min_periods=h).std(ddof=1) * np.sqrt(float(h))
        ts_h = pd.Series(
            np.where(vol_h > 0.0, ret_h / vol_h, np.nan),
            index=df.index,
            dtype="float64",
        )
        out[f"ret_{h}"] = ret_h
        out[f"ts_{h}"] = ts_h

    ts_frame = out[[f"ts_{h}" for h in HORIZONS]]
    out["score_npb2a"] = ts_frame.mean(axis=1, skipna=False)
    out["score_m1"] = out["ts_90"]
    return out


def build_decision_frames(
    symbol_ohlcv: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Return strictly shifted (t-1 -> t) decision frames for every symbol."""
    decisions: dict[str, pd.DataFrame] = {}
    for sym, df in symbol_ohlcv.items():
        ind = compute_asset_indicators(df)
        decisions[sym] = decision_frame_from_completed_indicators(ind)
    return decisions