from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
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
# Threshold separating 13-digit ms (~1.7e12) from 16-digit us (~1.7e15)
US_EPOCH_THRESHOLD = 10**14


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
    timestamp_units_seen: list[str] = field(default_factory=list)


@dataclass
class SymbolContinuityReport:
    symbol: str
    files_merged: int
    rows: int
    first_open_utc: str | None
    last_open_utc: str | None
    duplicate_timestamps: int
    non_daily_intervals: int
    missing_daily_candles: int
    documented_event_notes: list[str]
    timestamp_units_seen: list[str]
    warnings: list[str]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_symbol(path: Path) -> str | None:
    match = re.match(r"^([A-Z0-9]+)-1D-", path.name.upper())
    if match:
        return match.group(1)
    parent = path.parent.name.upper()
    if re.match(r"^[A-Z0-9]{4,}USDT$", parent):
        return parent
    return None


def _has_header_row(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as stream:
        first_line = stream.readline().strip()
    if not first_line:
        return False
    first_cell = first_line.split(",")[0].strip().strip('"').strip("'")
    try:
        float(first_cell)
        return False
    except ValueError:
        return True


def normalize_epoch_to_ms(series: pd.Series) -> tuple[pd.Series, list[str]]:
    """Normalize mixed Binance millisecond (pre-2025) and microsecond (2025+) epochs to ms."""
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    units: list[str] = []
    if not valid.empty:
        if (valid < US_EPOCH_THRESHOLD).any():
            units.append("ms")
        if (valid >= US_EPOCH_THRESHOLD).any():
            units.append("us")

    arr = numeric.to_numpy(dtype="float64", copy=True)
    is_us = np.isfinite(arr) & (arr >= US_EPOCH_THRESHOLD)
    arr[is_us] = np.floor(arr[is_us] / 1_000.0)
    normalized = pd.Series(arr, index=series.index, dtype="float64")
    return normalized, units


def read_klines(path: Path) -> pd.DataFrame:
    if _has_header_row(path):
        raw = pd.read_csv(path)
        if not set(COLUMNS).issubset(raw.columns):
            raise ValueError(f"Expected Binance 12-column kline CSV; got {list(raw.columns)}")
        raw = raw[COLUMNS].copy()
    else:
        raw = pd.read_csv(path, header=None)
        if len(raw.columns) != 12:
            raise ValueError(
                f"Expected 12 columns in headerless Binance kline CSV; got {len(raw.columns)}"
            )
        raw.columns = COLUMNS

    for col in NUMERIC:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    open_ms, units = normalize_epoch_to_ms(raw["open_time"])
    close_ms, _ = normalize_epoch_to_ms(raw["close_time"])
    raw["open_time_ms"] = open_ms
    raw["close_time_ms"] = close_ms
    raw["open_utc"] = pd.to_datetime(raw["open_time_ms"], unit="ms", utc=True, errors="coerce")
    raw.attrs["timestamp_units_seen"] = units
    return raw.sort_values("open_time_ms", kind="stable").reset_index(drop=True)


def _continuity_stats(open_time_ms: pd.Series) -> tuple[int, int, int]:
    times = open_time_ms.dropna().astype("int64")
    duplicates = int(times.duplicated(keep=False).sum())
    unique_times = pd.Series(times.unique()).sort_values()
    diffs = unique_times.diff().dropna()
    non_daily = int((diffs != DAY_MS).sum())
    missing = int((((diffs // DAY_MS) - 1).clip(lower=0)).sum())
    return duplicates, non_daily, missing


def _validate_dataframe(
    path: Path, df: pd.DataFrame, symbol: str | None = None
) -> FileReport:
    warnings: list[str] = []
    symbol = symbol or infer_symbol(path)
    units = list(df.attrs.get("timestamp_units_seen", []))

    duplicates, non_daily, missing = _continuity_stats(df["open_time_ms"])

    required_cols = [
        "open_time_ms", "open", "high", "low", "close", "volume", "quote_asset_volume"
    ]
    nulls = int(df[required_cols].isna().any(axis=1).sum())
    prices_positive = (df[["open", "high", "low", "close"]] > 0).all(axis=1)
    nonpositive = int((~prices_positive).sum())
    negative_volume = int(((df["volume"] < 0) | (df["quote_asset_volume"] < 0)).sum())
    valid_ohlc = (
        (df["high"] >= df[["open", "close", "low"]].max(axis=1))
        & (df["low"] <= df[["open", "close", "high"]].min(axis=1))
    )
    invalid_ohlc = int((~valid_ohlc).sum())

    if len(df) == 0:
        warnings.append("File contains 0 rows.")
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
        file=str(path),
        symbol=symbol,
        rows=len(df),
        first_open_utc=first.isoformat() if pd.notna(first) else None,
        last_open_utc=last.isoformat() if pd.notna(last) else None,
        duplicate_timestamps=duplicates,
        non_daily_intervals=non_daily,
        missing_daily_candles=missing,
        invalid_ohlc_rows=invalid_ohlc,
        nonpositive_price_rows=nonpositive,
        negative_volume_rows=negative_volume,
        null_required_rows=nulls,
        sha256=sha256_file(path),
        warnings=warnings,
        timestamp_units_seen=units,
    )


def validate_file(path: Path, symbol: str | None = None) -> FileReport:
    return _validate_dataframe(path, read_klines(path), symbol=symbol)


def _load_universe_events(events_path: Path | None) -> dict[str, list[str]]:
    if events_path is None or not events_path.exists():
        return {}
    df = pd.read_csv(events_path)
    mapping: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        sym = str(row.get("symbol", "")).strip().upper()
        canon = str(row.get("canonical_symbol", "")).strip().upper()
        note = (
            f"{row.get('event_type', 'event')} effective {row.get('effective_date', '?')} "
            f"({row.get('policy', '')}): {row.get('notes', '')}"
        ).strip()
        for key in {sym, canon}:
            if key and key != "NAN":
                mapping.setdefault(key, []).append(note)
    return mapping


def validate_directory(
    directory: Path,
    symbols: Iterable[str] | None = None,
    events_path: Path | None = None,
    export_clean_dir: Path | None = None,
) -> dict:
    paths = sorted(directory.rglob("*.csv"))
    symbol_list = list(symbols or [])
    if symbol_list and len(symbol_list) not in (1, len(paths)):
        raise ValueError("Supply --symbol once, or once per CSV file.")

    reports: list[dict] = []
    errors: list[dict] = []
    grouped_frames: dict[str, list[pd.DataFrame]] = {}
    grouped_units: dict[str, set[str]] = {}

    for index, path in enumerate(paths):
        override = (
            symbol_list[index]
            if len(symbol_list) == len(paths)
            else (symbol_list[0] if symbol_list else None)
        )
        try:
            df = read_klines(path)
            rep = _validate_dataframe(path, df, override)
            reports.append(asdict(rep))
            sym = rep.symbol or f"UNKNOWN::{path.stem}"
            grouped_frames.setdefault(sym, []).append(df)
            grouped_units.setdefault(sym, set()).update(rep.timestamp_units_seen)
        except Exception as exc:
            errors.append({"file": str(path), "error": str(exc)})

    events_by_symbol = _load_universe_events(events_path)
    symbol_reports: dict[str, dict] = {}
    exported_files: list[str] = []

    if export_clean_dir is not None:
        export_clean_dir.mkdir(parents=True, exist_ok=True)

    for sym, frames in sorted(grouped_frames.items()):
        merged = pd.concat(frames, ignore_index=True)
        merged = merged.sort_values("open_time_ms", kind="stable").reset_index(drop=True)
        dup, non_daily, missing = _continuity_stats(merged["open_time_ms"])
        sym_warnings: list[str] = []
        if dup:
            sym_warnings.append(f"{dup} cross-file duplicate timestamps detected for {sym}.")
        if missing:
            sym_warnings.append(f"{missing} cross-file missing daily candles detected for {sym}.")
        if non_daily:
            sym_warnings.append(
                f"{non_daily} non-daily intervals detected across merged {sym} series."
            )

        first, last = merged["open_utc"].min(), merged["open_utc"].max()
        srep = SymbolContinuityReport(
            symbol=sym,
            files_merged=len(frames),
            rows=len(merged),
            first_open_utc=first.isoformat() if pd.notna(first) else None,
            last_open_utc=last.isoformat() if pd.notna(last) else None,
            duplicate_timestamps=dup,
            non_daily_intervals=non_daily,
            missing_daily_candles=missing,
            documented_event_notes=events_by_symbol.get(sym, []),
            timestamp_units_seen=sorted(grouped_units.get(sym, set())),
            warnings=sym_warnings,
        )
        symbol_reports[sym] = asdict(srep)

        if export_clean_dir is not None and not sym.startswith("UNKNOWN::") and dup == 0:
            out_cols = [
                "open_utc", "open_time_ms", "open", "high", "low", "close",
                "volume", "quote_asset_volume", "number_of_trades",
            ]
            clean = merged[out_cols].copy()
            clean["open_utc"] = clean["open_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            clean["open_time_ms"] = clean["open_time_ms"].astype("int64")
            out_path = export_clean_dir / f"{sym}.csv"
            clean.to_csv(out_path, index=False)
            exported_files.append(str(out_path))

    summary = {
        "files_found": len(paths),
        "symbols_validated": len(symbol_reports),
        "rows": sum(r["rows"] for r in reports),
        "cross_file_missing_daily_candles": sum(
            s["missing_daily_candles"] for s in symbol_reports.values()
        ),
        "cross_file_duplicate_timestamps": sum(
            s["duplicate_timestamps"] for s in symbol_reports.values()
        ),
        "missing_daily_candles": sum(r["missing_daily_candles"] for r in reports),
        "duplicate_timestamps": sum(r["duplicate_timestamps"] for r in reports),
        "invalid_ohlc_rows": sum(r["invalid_ohlc_rows"] for r in reports),
        "nonpositive_price_rows": sum(r["nonpositive_price_rows"] for r in reports),
        "negative_volume_rows": sum(r["negative_volume_rows"] for r in reports),
        "null_required_rows": sum(r["null_required_rows"] for r in reports),
    }

    return {
        "directory": str(directory),
        "files_found": len(paths),
        "files_validated": len(reports),
        "file_errors": errors,
        "symbols": symbol_reports,
        "files": reports,
        "exported_clean_files": exported_files,
        "summary": summary,
        "note": "Structural validation only; not proof of survivorship-free coverage.",
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate Binance Vision daily spot klines (ms and 2025+ us)."
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/validation-report.json"),
    )
    parser.add_argument("--symbol", action="append")
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("data/universe_events.csv"),
        help="Path to universe_events.csv for migration/delisting annotations.",
    )
    parser.add_argument(
        "--export-clean",
        type=Path,
        default=None,
        help="Optional output directory to write normalized per-symbol CSVs.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any symbol has duplicates, invalid OHLC, or missing daily candles.",
    )
    args = parser.parse_args(argv)

    events_path = args.events if args.events and args.events.exists() else None
    report = validate_directory(
        args.directory,
        symbols=args.symbol,
        events_path=events_path,
        export_clean_dir=args.export_clean,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to {args.output}")

    if report["files_found"] == 0 or report["summary"]["rows"] == 0:
        print("ERROR: No kline rows found in target directory.", file=sys.stderr)
        sys.exit(1)
    if report["file_errors"]:
        print(f"ERROR: {len(report['file_errors'])} file(s) failed to parse.", file=sys.stderr)
        sys.exit(2)
    if args.strict:
        s = report["summary"]
        bad = (
            s["cross_file_missing_daily_candles"]
            + s["cross_file_duplicate_timestamps"]
            + s["invalid_ohlc_rows"]
            + s["nonpositive_price_rows"]
            + s["negative_volume_rows"]
            + s["null_required_rows"]
        )
        if bad > 0:
            print("ERROR: Strict validation failed due to data quality issues.", file=sys.stderr)
            sys.exit(3)


if __name__ == "__main__":
    main()