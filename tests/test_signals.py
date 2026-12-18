import numpy as np
import pandas as pd

from npb2.signals import compute_asset_indicators


def test_horizon_matched_ts_has_comparable_variance_across_30_90_180():
    rng = np.random.default_rng(42)
    n = 3000
    rets = rng.normal(0.0, 0.03, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.date_range("2018-01-01", periods=n, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "quote_asset_volume": 100_000_000.0,
        },
        index=idx,
    )
    ind = compute_asset_indicators(df).dropna()
    s30 = float(ind["ts_30"].std())
    s90 = float(ind["ts_90"].std())
    s180 = float(ind["ts_180"].std())
    assert 0.65 < (s180 / s30) < 1.55
    assert 0.70 < (s90 / s30) < 1.45
