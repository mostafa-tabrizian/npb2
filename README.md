
# NPB-2 Research

Research-first implementation of NPB-2a. No exchange execution or live trading adapter.

## Current scope
- Stage 1: validate local Binance Vision spot daily klines and emit a JSON quality report.
- Stage 2: synthetic tests for gap-down stops, stop priority, cash/fee accounting,
  and separation of prior-bar decisions from current-bar market tape.
- Frozen contract: `SPEC_FREEZE.md`.

## Setup
Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
npb2-validate data/raw --output data/processed/validation-report.json
pytest -q
```

Place Binance Vision daily kline CSVs in `data/raw/`. The validator accepts the
standard 12-column headerless format or the documented column header. For USDT
pairs, quote-asset volume is the USD-volume proxy. This is not a claim that the
historical universe is survivorship-free.

Download source: https://data.binance.vision/
Preserve source URL, retrieval timestamp, downloaded archive, checksum, and SHA-256.
Do not silently forward-fill gaps or stitch token migrations. Record them in
`data/universe_events.csv`.

A clean validation report is structural validation only, not proof of tradability,
complete delisted-asset coverage, or strategy profitability.
