from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

BASE_MONTHLY = "https://data.binance.vision/data/spot/monthly/klines"
MANIFEST_HEADER = ["local_file", "source_url",
                   "retrieved_utc", "sha256", "notes"]


def month_range(start_ym: str, end_ym: str) -> list[str]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    months: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def _fetch_bytes(url: str, retries: int = 3, timeout: int = 20) -> bytes | None:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "npb2-research/0.2"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            last_exc = exc
        except Exception as exc:
            last_exc = exc
        time.sleep(0.75 * (2**attempt))
    raise RuntimeError(f"Failed fetching {url}: {last_exc}")


def download_monthly_archive(
    symbol: str,
    ym: str,
    raw_dir: Path,
    keep_zip: bool = False,
) -> dict:
    sym = symbol.upper()
    sym_dir = raw_dir / sym
    sym_dir.mkdir(parents=True, exist_ok=True)
    csv_name = f"{sym}-1d-{ym}.csv"
    csv_path = sym_dir / csv_name
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return {
            "status": "skipped_exists",
            "symbol": sym,
            "ym": ym,
            "local_file": str(csv_path.as_posix()),
        }

    zip_name = f"{sym}-1d-{ym}.zip"
    zip_url = f"{BASE_MONTHLY}/{sym}/1d/{zip_name}"
    checksum_url = f"{zip_url}.CHECKSUM"

    zip_bytes = _fetch_bytes(zip_url)
    if zip_bytes is None:
        return {"status": "not_listed_404", "symbol": sym, "ym": ym, "source_url": zip_url}

    checksum_bytes = _fetch_bytes(checksum_url)
    if checksum_bytes is None:
        raise RuntimeError(f"Missing CHECKSUM file for {zip_url}")

    expected_sha = checksum_bytes.decode("utf-8").strip().split()[0].lower()
    actual_sha = hashlib.sha256(zip_bytes).hexdigest().lower()
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {zip_name}: expected {expected_sha}, got {actual_sha}"
        )

    zip_path = sym_dir / zip_name
    zip_path.write_bytes(zip_bytes)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(sym_dir)
    if not keep_zip:
        zip_path.unlink(missing_ok=True)

    csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest().lower()
    return {
        "status": "downloaded",
        "symbol": sym,
        "ym": ym,
        "local_file": str(csv_path.as_posix()),
        "source_url": zip_url,
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": csv_sha,
        "notes": f"zip_sha256={actual_sha}",
    }


def append_manifest(manifest_path: Path, records: list[dict]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_files: set[str] = set()
    needs_header = not manifest_path.exists() or manifest_path.stat().st_size == 0
    if not needs_header:
        with manifest_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                if row.get("local_file"):
                    existing_files.add(row["local_file"])

    new_rows = [
        r for r in records
        if r.get("status") == "downloaded" and r["local_file"] not in existing_files
    ]
    if not new_rows and not needs_header:
        return

    with manifest_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_HEADER)
        if needs_header:
            writer.writeheader()
        for r in new_rows:
            writer.writerow({k: r.get(k, "") for k in MANIFEST_HEADER})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Checksum-verified Binance Vision spot 1d monthly kline downloader."
    )
    parser.add_argument("--universe-config", type=Path,
                        default=Path("config/universe.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/downloads_manifest.csv"))
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--start", type=str, default="2018-06",
                        help="Start YYYY-MM (warmup included)")
    parser.add_argument("--end", type=str,
                        default="2025-12", help="End YYYY-MM")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Download only BTCUSDT & ETHUSDT for 2024-12 and 2025-01 (ms->us boundary test).",
    )
    parser.add_argument("--workers", type=int, default=3,
                        help="Polite concurrency (default: 3)")
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args(argv)

    cfg = json.loads(args.universe_config.read_text(encoding="utf-8"))
    if args.smoke:
        symbols = args.symbols or cfg["smoke_test"]["symbols"]
        months = cfg["smoke_test"]["months"]
    else:
        symbols = args.symbols or cfg["starter_universe"]["symbols"]
        months = month_range(args.start, args.end)

    tasks = [(sym, ym) for sym in symbols for ym in months]
    print(
        f"Downloading {len(symbols)} symbol(s) across {len(months)} month(s) ({len(tasks)} checks)...")

    results: list[dict] = []
    counts = {"downloaded": 0, "skipped_exists": 0,
              "not_listed_404": 0, "error": 0}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(download_monthly_archive, sym, ym, args.raw_dir, args.keep_zip): (sym, ym)
            for sym, ym in tasks
        }
        for fut in as_completed(futs):
            sym, ym = futs[fut]
            try:
                res = fut.result()
                results.append(res)
                counts[res["status"]] = counts.get(res["status"], 0) + 1
            except Exception as exc:
                counts["error"] += 1
                print(f"ERROR {sym} {ym}: {exc}")

    append_manifest(args.manifest, results)
    print(f"Done: {counts}")
    if counts["error"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
