
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "number_of_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume", "ignore",
]
NUMERIC = [
    "open", "high", "low", "close", "volume", "quote_asset_volume",
    "open_time", "close_time", "number_of_trades",
    "taker_buy_base_volume", "taker_buy_quote_volume",
]
DAY_MS = 86_400_000


@dataclass
class FileReport:
    file: str
    symbol: str | None
    rows: int
    first_open_utc: str | None
    last_open_utc: str | None
    duplicate_timestamps: int
    non_daily_intervals: int
    missing_daily_candles: int
    invalid_ohlc_rows: int
    nonpositive_price_rows: int
    negative_volume_rows: int
    null_required_rows: int
    sha256: str
    warnings: list[str]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_symbol(path: Path) -> str | None:
    match = re.match(r"^([A-Z0-9]+)-1D-", path.name.upper())
    return match.group(1) if match else None


def read_klines(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None)
    if len(raw.columns) == 12:
        raw.columns = COLUMNS
    else:
        raw = pd.read_csv(path)
        if not set(COLUMNS).issubset(raw.columns):
            raise ValueError(f"Expected Binance 12-column kline CSV; got {list(raw.columns)}")
        raw = raw[COLUMNS].copy()

    for col in NUMERIC:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw["open_utc"] = pd.to_datetime(raw["open_time"], unit="ms", utc=True, errors="coerce")
    return raw.sort_values("open_time", kind="stable").reset_index(drop=True)


def validate_file(path: Path, symbol: str | None = None) -> FileReport:
    df = read_klines(path)
    warnings: list[str] = []
    symbol = symbol or infer_symbol(path)

    times = df["open_time"].dropna().astype("int64")
    duplicates = int(times.duplicated(keep=False).sum())
    unique_times = pd.Series(times.unique()).sort_values()
    diffs = unique_times.diff().dropna()
    non_daily = int((diffs != DAY_MS).sum())
    missing = int((((diffs // DAY_MS) - 1).clip(lower=0)).sum())

    nulls = int(df[["open_time", *["open", "high", "low", "close", "volume",
                                      "quote_asset_volume"]]].isna().any(axis=1).sum())
    prices_positive = (df[["open", "high", "low", "close"]] > 0).all(axis=1)
    nonpositive = int((~prices_positive).sum())
    negative_volume = int(((df["volume"] < 0) | (df["quote_asset_volume"] < 0)).sum())
    valid_ohlc = (
        (df["high"] >= df[["open", "close", "low"]].max(axis=1))
        & (df["low"] <= df[["open", "close", "high"]].min(axis=1))
    )
    invalid_ohlc = int((~valid_ohlc).sum())

    if duplicates:
        warnings.append("Duplicate candle timestamps detected.")
    if missing:
        warnings.append(f"{missing} missing daily candles between observed timestamps.")
    if non_daily:
        warnings.append(f"{non_daily} timestamp intervals are not exactly one day.")
    if symbol is None:
        warnings.append("Symbol not inferred; provide --symbol.")
    if nulls:
        warnings.append("Required fields contain null or unparsable values.")

    first, last = df["open_utc"].min(), df["open_utc"].max()
    return FileReport(
        file=str(path), symbol=symbol, rows=len(df),
        first_open_utc=first.isoformat() if pd.notna(first) else None,
        last_open_utc=last.isoformat() if pd.notna(last) else None,
        duplicate_timestamps=duplicates, non_daily_intervals=non_daily,
        missing_daily_candles=missing, invalid_ohlc_rows=invalid_ohlc,
        nonpositive_price_rows=nonpositive, negative_volume_rows=negative_volume,
        null_required_rows=nulls, sha256=sha256_file(path), warnings=warnings,
    )


def validate_directory(directory: Path, symbols: Iterable[str] | None = None) -> dict:
    paths = sorted(directory.rglob("*.csv"))
    symbol_list = list(symbols or [])
    if symbol_list and len(symbol_list) not in (1, len(paths)):
        raise ValueError("Supply --symbol once, or once per CSV file.")
    reports, errors = [], []
    for index, path in enumerate(paths):
        override = symbol_list[index] if len(symbol_list) == len(paths) else (
            symbol_list[0] if symbol_list else None
        )
        try:
            reports.append(asdict(validate_file(path, override)))
        except Exception as exc:
            errors.append({"file": str(path), "error": str(exc)})

    summary = {
        key: sum(report[key] for report in reports)
        for key in ["rows", "missing_daily_candles", "duplicate_timestamps",
                    "invalid_ohlc_rows", "nonpositive_price_rows",
                    "negative_volume_rows", "null_required_rows"]
    }
    return {
        "directory": str(directory), "files_found": len(paths),
        "files_validated": len(reports), "file_errors": errors,
        "files": reports, "summary": summary,
        "note": "Structural validation only; not proof of survivorship-free coverage.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Binance Vision daily spot klines.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("validation-report.json"))
    parser.add_argument("--symbol", action="append")
    args = parser.parse_args()
    report = validate_directory(args.directory, args.symbol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to {args.output}")
    if report["file_errors"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
