
# Data dictionary

Binance Vision spot kline columns:
`open_time, open, high, low, close, volume, close_time, quote_asset_volume,
number_of_trades, taker_buy_base_volume, taker_buy_quote_volume, ignore`.

The validator checks parseable timestamps, duplicates, non-daily intervals, missing
daily candles, positive prices, OHLC consistency, non-negative volumes, required
nulls, and SHA-256. It never repairs source data.
