import pandas as pd
import pytest

from npb2.data_validator import (
    DAY_MS,
    main as validator_main,
    validate_directory,
    validate_file,
)


def _kline_row(open_time: int, close_time: int, price: float = 100.0) -> list:
    return [
        open_time, price, price * 1.1, price * 0.9, price * 1.05, 10.0,
        close_time, 1050.0, 100, 5.0, 525.0, 0,
    ]


def test_validator_detects_missing_daily_candle_and_records_hash(tmp_path):
    rows = []
    for offset in (0, 2):
        open_time = 1_700_000_000_000 + offset * DAY_MS
        rows.append(_kline_row(open_time, open_time + DAY_MS - 1))
    path = tmp_path / "BTCUSDT-1d-2023-11.csv"
    pd.DataFrame(rows).to_csv(path, header=False, index=False)

    report = validate_file(path)
    assert report.symbol == "BTCUSDT"
    assert report.rows == 2
    assert report.missing_daily_candles == 1
    assert len(report.sha256) == 64
    assert report.invalid_ohlc_rows == 0
    assert report.timestamp_units_seen == ["ms"]


def test_validator_handles_2025_millisecond_to_microsecond_boundary(tmp_path):
    t_dec31_ms = 1_735_603_200_000
    t_jan01_us = 1_735_689_600_000_000

    p1 = tmp_path / "BTCUSDT-1d-2024-12.csv"
    p2 = tmp_path / "BTCUSDT-1d-2025-01.csv"
    pd.DataFrame([_kline_row(t_dec31_ms, t_dec31_ms + DAY_MS - 1)]).to_csv(
        p1, header=False, index=False
    )
    pd.DataFrame([_kline_row(t_jan01_us, t_jan01_us + DAY_MS * 1000 - 1)]).to_csv(
        p2, header=False, index=False
    )

    out_clean = tmp_path / "clean"
    rep = validate_directory(tmp_path, export_clean_dir=out_clean)
    btc = rep["symbols"]["BTCUSDT"]
    assert btc["rows"] == 2
    assert btc["missing_daily_candles"] == 0
    assert btc["duplicate_timestamps"] == 0
    assert btc["non_daily_intervals"] == 0
    assert btc["timestamp_units_seen"] == ["ms", "us"]
    assert btc["first_open_utc"].startswith("2024-12-31T00:00:00")
    assert btc["last_open_utc"].startswith("2025-01-01T00:00:00")
    assert (out_clean / "BTCUSDT.csv").exists()


def test_validator_catches_cross_file_missing_month_and_isolates_symbols(tmp_path):
    t0 = 1_704_067_200_000
    pd.DataFrame([_kline_row(t0, t0 + DAY_MS - 1)]).to_csv(
        tmp_path / "BTCUSDT-1d-2024-01.csv", header=False, index=False
    )
    pd.DataFrame([_kline_row(t0 + 3 * DAY_MS, t0 + 4 * DAY_MS - 1)]).to_csv(
        tmp_path / "BTCUSDT-1d-2024-02.csv", header=False, index=False
    )
    pd.DataFrame([_kline_row(t0, t0 + DAY_MS - 1)]).to_csv(
        tmp_path / "ETHUSDT-1d-2024-01.csv", header=False, index=False
    )

    rep = validate_directory(tmp_path)
    assert rep["summary"]["symbols_validated"] == 2
    assert rep["symbols"]["BTCUSDT"]["missing_daily_candles"] == 2
    assert rep["symbols"]["BTCUSDT"]["duplicate_timestamps"] == 0
    assert rep["symbols"]["ETHUSDT"]["missing_daily_candles"] == 0
    assert rep["symbols"]["ETHUSDT"]["duplicate_timestamps"] == 0


def test_validator_cli_fails_loudly_on_empty_directory(tmp_path):
    out_json = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        validator_main([str(tmp_path), "--output", str(out_json)])
    assert exc.value.code == 1
    assert out_json.exists()