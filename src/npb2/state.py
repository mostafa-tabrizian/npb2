from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

from npb2.core_strategy import iso_week_key

CASHFLOW_COLUMNS = [
    "timestamp_utc",
    "type",
    "amount_usdt",
    "amount_toman",
    "implied_rate",
    "new_cash_usdt",
    "net_deposited_usdt",
    "notes",
]

FILL_COLUMNS = [
    "timestamp_utc",
    "symbol",
    "side",
    "quantity",
    "fill_price",
    "signal_price",
    "slippage_bps",
    "notional_usdt",
    "fee_usdt",
    "new_qty",
    "new_cash_usdt",
    "iso_week",
    "notes",
]


@dataclass
class PortfolioState:
    cash_usdt: float = 0.0
    btc_qty: float = 0.0
    paxg_qty: float = 0.0
    net_deposited_usdt: float = 0.0
    last_rebalance_week: str | None = None
    updated_utc: str = ""

    def validate(self) -> None:
        for field_name in ("cash_usdt", "btc_qty", "paxg_qty"):
            val = getattr(self, field_name)
            if val < -1e-9 or val != val or val == float("inf"):
                raise ValueError(f"Invalid state value {field_name}={val}")

    def mark_to_market(self, btc_price: float, paxg_price: float) -> dict[str, float]:
        btc_val = self.btc_qty * btc_price
        paxg_val = self.paxg_qty * paxg_price
        total_eq = self.cash_usdt + btc_val + paxg_val
        pnl_usdt = total_eq - self.net_deposited_usdt
        pnl_pct = (pnl_usdt / self.net_deposited_usdt *
                   100.0) if self.net_deposited_usdt > 0 else 0.0
        return {
            "cash_usdt": round(self.cash_usdt, 2),
            "btc_value_usdt": round(btc_val, 2),
            "paxg_value_usdt": round(paxg_val, 2),
            "total_equity_usdt": round(total_eq, 2),
            "net_deposited_usdt": round(self.net_deposited_usdt, 2),
            "strategy_pnl_usdt": round(pnl_usdt, 2),
            "strategy_pnl_pct": round(pnl_pct, 2),
        }


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: dict) -> None:
    """Atomically write JSON via same-directory temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_state(path: Path) -> PortfolioState:
    if not path.exists():
        raise FileNotFoundError(
            f"Portfolio state file not found: {path}. Initialize it with `npb2-state init --cash <USDT>`."
        )
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    state = PortfolioState(
        cash_usdt=float(data.get("cash_usdt", 0.0)),
        btc_qty=float(data.get("btc_qty", 0.0)),
        paxg_qty=float(data.get("paxg_qty", 0.0)),
        net_deposited_usdt=float(data.get("net_deposited_usdt", 0.0)),
        last_rebalance_week=data.get("last_rebalance_week"),
        updated_utc=str(data.get("updated_utc", "")),
    )
    state.validate()
    return state


def save_state(path: Path, state: PortfolioState) -> None:
    state.validate()
    state.updated_utc = _now_utc_iso()
    atomic_write_json(path, asdict(state))


def append_csv_checked(
    csv_path: Path,
    columns: list[str],
    row: dict,
    dedup_col: str | None = None,
    force: bool = False,
) -> bool:
    """Schema-verified CSV append with optional deduplication.

    Refuses to append silently if an existing file has a mismatched header.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not csv_path.exists() or csv_path.stat().st_size == 0

    if not needs_header:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            existing_cols = list(reader.fieldnames or [])
            if existing_cols != columns:
                raise ValueError(
                    f"CSV schema mismatch in {csv_path}: expected {columns}, found {existing_cols}. "
                    "Archive or migrate the old CSV before appending."
                )
            if dedup_col and not force:
                target_val = str(row.get(dedup_col, ""))
                for existing in reader:
                    if existing.get(dedup_col) == target_val:
                        return False

    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())
    return True


@contextmanager
def process_lock(lock_path: Path, stale_after_sec: int = 900) -> Iterator[None]:
    """Cross-platform exclusive lock file preventing overlapping Task Scheduler runs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        age = time.time() - lock_path.stat().st_mtime
        if age > stale_after_sec:
            lock_path.unlink(missing_ok=True)

    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Another npb2 run is already active (lock file exists: {lock_path})."
        ) from exc

    try:
        os.write(
            fd, f"pid={os.getpid()} utc={_now_utc_iso()}\n".encode("utf-8"))
        os.close(fd)
        yield
    finally:
        lock_path.unlink(missing_ok=True)


def record_cashflow(
    state_path: Path,
    cashflows_path: Path,
    flow_type: str,
    amount_usdt: float,
    amount_toman: float | None = None,
    notes: str = "",
) -> PortfolioState:
    if amount_usdt <= 0.0:
        raise ValueError("amount_usdt must be > 0")
    state = load_state(state_path)
    if flow_type == "DEPOSIT":
        state.cash_usdt = round(state.cash_usdt + amount_usdt, 6)
        state.net_deposited_usdt = round(
            state.net_deposited_usdt + amount_usdt, 6)
    elif flow_type == "WITHDRAW":
        if amount_usdt > state.cash_usdt + 1e-6:
            raise ValueError(
                f"Cannot withdraw ${amount_usdt:.2f}; only ${state.cash_usdt:.2f} cash available."
            )
        state.cash_usdt = round(max(0.0, state.cash_usdt - amount_usdt), 6)
        state.net_deposited_usdt = round(
            state.net_deposited_usdt - amount_usdt, 6)
    else:
        raise ValueError(f"Unknown flow_type: {flow_type}")

    save_state(state_path, state)
    implied_rate = round(amount_toman / amount_usdt, 0) if amount_toman else ""
    append_csv_checked(
        cashflows_path,
        CASHFLOW_COLUMNS,
        {
            "timestamp_utc": state.updated_utc,
            "type": flow_type,
            "amount_usdt": round(amount_usdt, 4),
            "amount_toman": round(amount_toman, 0) if amount_toman is not None else "",
            "implied_rate": implied_rate,
            "new_cash_usdt": round(state.cash_usdt, 4),
            "net_deposited_usdt": round(state.net_deposited_usdt, 4),
            "notes": notes.strip(),
        },
    )
    return state


def record_fill(
    state_path: Path,
    fills_path: Path,
    symbol: str,
    side: str,
    quantity: float,
    fill_price: float,
    fee_usdt: float = 0.0,
    signal_price: float | None = None,
    mark_week_done: bool = True,
    notes: str = "",
) -> PortfolioState:
    sym = symbol.upper()
    side_u = side.upper()
    if sym not in ("BTCUSDT", "PAXGUSDT"):
        raise ValueError("symbol must be BTCUSDT or PAXGUSDT")
    if side_u not in ("BUY", "SELL"):
        raise ValueError("side must be BUY or SELL")
    if quantity <= 0.0 or fill_price <= 0.0 or fee_usdt < 0.0:
        raise ValueError("quantity and fill_price must be > 0, fee_usdt >= 0")

    state = load_state(state_path)
    notional = quantity * fill_price
    qty_attr = "btc_qty" if sym == "BTCUSDT" else "paxg_qty"
    cur_qty = getattr(state, qty_attr)

    if side_u == "BUY":
        debit = notional + fee_usdt
        if debit > state.cash_usdt + 1e-6:
            raise ValueError(
                f"Insufficient cash for BUY: need ${debit:.2f}, have ${state.cash_usdt:.2f}"
            )
        state.cash_usdt = round(max(0.0, state.cash_usdt - debit), 6)
        new_qty = round(cur_qty + quantity, 8)
    else:
        if quantity > cur_qty + 1e-8:
            raise ValueError(
                f"Insufficient {sym} qty for SELL: want {quantity}, have {cur_qty}")
        proceeds = notional - fee_usdt
        state.cash_usdt = round(state.cash_usdt + proceeds, 6)
        new_qty = round(max(0.0, cur_qty - quantity), 8)

    setattr(state, qty_attr, new_qty)
    cur_week = iso_week_key(pd.Timestamp.now(tz="UTC"))
    if mark_week_done:
        state.last_rebalance_week = cur_week
    save_state(state_path, state)

    slip_bps: float | str = ""
    if signal_price and signal_price > 0.0:
        signed_diff = (
            fill_price - signal_price) if side_u == "BUY" else (signal_price - fill_price)
        slip_bps = round((signed_diff / signal_price) * 10_000.0, 2)

    append_csv_checked(
        fills_path,
        FILL_COLUMNS,
        {
            "timestamp_utc": state.updated_utc,
            "symbol": sym,
            "side": side_u,
            "quantity": quantity,
            "fill_price": round(fill_price, 4),
            "signal_price": round(signal_price, 4) if signal_price is not None else "",
            "slippage_bps": slip_bps,
            "notional_usdt": round(notional, 4),
            "fee_usdt": round(fee_usdt, 4),
            "new_qty": new_qty,
            "new_cash_usdt": round(state.cash_usdt, 4),
            "iso_week": cur_week,
            "notes": notes.strip(),
        },
    )
    return state


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Manage atomic portfolio_state.json, deposits/withdrawals, and executed fills."
    )
    parser.add_argument("--state", type=Path,
                        default=Path("data/portfolio_state.json"))
    parser.add_argument("--cashflows", type=Path,
                        default=Path("data/cashflows.csv"))
    parser.add_argument("--fills", type=Path, default=Path("data/fills.csv"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser(
        "init", help="Initialize a fresh portfolio_state.json.")
    p_init.add_argument("--cash", type=float, required=True,
                        help="Starting USDT balance.")
    p_init.add_argument("--btc-qty", type=float, default=0.0)
    p_init.add_argument("--paxg-qty", type=float, default=0.0)
    p_init.add_argument("--force", action="store_true",
                        help="Overwrite existing state file.")

    p_dep = sub.add_parser(
        "deposit", help="Log a payday/incremental USDT deposit.")
    p_dep.add_argument("--amount", type=float, required=True,
                       help="Deposited USDT amount.")
    p_dep.add_argument("--toman", type=float, default=None,
                       help="Optional Toman paid.")
    p_dep.add_argument("--notes", type=str, default="")

    p_wd = sub.add_parser(
        "withdraw", help="Log a USDT withdrawal (e.g., profit moved off-exchange).")
    p_wd.add_argument("--amount", type=float, required=True)
    p_wd.add_argument("--toman", type=float, default=None)
    p_wd.add_argument("--notes", type=str, default="")

    p_fill = sub.add_parser(
        "fill", help="Record an executed spot BUY/SELL fill.")
    p_fill.add_argument(
        "--symbol", choices=["BTCUSDT", "PAXGUSDT"], required=True)
    p_fill.add_argument("--side", choices=["BUY", "SELL"], required=True)
    p_fill.add_argument("--qty", type=float, required=True,
                        help="Executed coin qty (net of coin-fee).")
    p_fill.add_argument("--price", type=float, required=True,
                        help="Actual executed fill price (USDT).")
    p_fill.add_argument("--fee", type=float, default=0.0,
                        help="Fee paid in USDT (0 if taken from coin).")
    p_fill.add_argument("--signal-price", type=float,
                        default=None, help="Signal close for slippage log.")
    p_fill.add_argument("--notes", type=str, default="")

    sub.add_parser("show", help="Print current portfolio_state.json.")
    args = parser.parse_args(argv)

    if args.cmd == "init":
        if args.state.exists() and not args.force:
            raise SystemExit(
                f"State file already exists: {args.state} (pass --force to overwrite).")
        st = PortfolioState(
            cash_usdt=round(args.cash, 6),
            btc_qty=round(args.btc_qty, 8),
            paxg_qty=round(args.paxg_qty, 8),
            net_deposited_usdt=round(args.cash, 6),
            last_rebalance_week=None,
        )
        save_state(args.state, st)
        print(f"Initialized {args.state}: {asdict(st)}")
    elif args.cmd == "deposit":
        st = record_cashflow(args.state, args.cashflows,
                             "DEPOSIT", args.amount, args.toman, args.notes)
        print(
            f"Deposit logged -> cash=${st.cash_usdt:,.2f}, net_deposited=${st.net_deposited_usdt:,.2f}")
    elif args.cmd == "withdraw":
        st = record_cashflow(args.state, args.cashflows,
                             "WITHDRAW", args.amount, args.toman, args.notes)
        print(
            f"Withdrawal logged -> cash=${st.cash_usdt:,.2f}, net_deposited=${st.net_deposited_usdt:,.2f}")
    elif args.cmd == "fill":
        st = record_fill(
            args.state, args.fills, args.symbol, args.side, args.qty, args.price,
            fee_usdt=args.fee, signal_price=args.signal_price, notes=args.notes,
        )
        print(
            f"Fill logged -> cash=${st.cash_usdt:,.2f}, BTC={st.btc_qty}, PAXG={st.paxg_qty}, "
            f"last_rebalance_week={st.last_rebalance_week}"
        )
    elif args.cmd == "show":
        st = load_state(args.state)
        print(json.dumps(asdict(st), indent=2))


if __name__ == "__main__":
    main()
