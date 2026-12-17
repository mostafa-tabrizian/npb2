import pandas as pd

from npb2.data_validator import COLUMNS, validate_file


def test_validator_detects_missing_daily_candle_and_records_hash(tmp_path):
    # Binance daily kline rows; deliberately omit the middle date.
    day_ms = 86_400_000
    rows = []
    for offset in (0, 2):
        open_time = 1_700_000_000_000 + offset * day_ms
        rows.append([
            open_time, 100, 110, 90, 105, 10,
            open_time + day_ms - 1, 1050, 100, 5, 525, 0,
        ])
    path = tmp_path / "BTCUSDT-1d-2023-11.csv"
    pd.DataFrame(rows).to_csv(path, header=False, index=False)

    report = validate_file(path)
    assert report.symbol == "BTCUSDT"
    assert report.rows == 2
    assert report.missing_daily_candles == 1
    assert len(report.sha256) == 64
    assert report.invalid_ohlc_rows == 0
