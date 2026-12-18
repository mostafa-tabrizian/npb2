from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CostRates:
    tier_name: str
    fee_rate: float
    half_spread_rate: float
    slippage_rate: float

    @property
    def adverse_price_rate(self) -> float:
        return self.half_spread_rate + self.slippage_rate

    @property
    def total_one_way_rate(self) -> float:
        return self.fee_rate + self.half_spread_rate + self.slippage_rate


class CostModel:
    """Tiered one-way transaction cost model loaded from config/costs.json.

    Tier selection uses strictly prior-bar 30-day median quote volume so no
    same-bar volume information leaks into execution assumptions.
    """

    def __init__(
        self,
        tier1_symbols: set[str],
        tier1: tuple[float, float, float],
        tier2_min_qvol: float,
        tier2: tuple[float, float, float],
        tier3_min_qvol: float,
        tier3: tuple[float, float, float],
        fallback: tuple[float, float, float],
        stress_multiplier: float = 1.0,
    ) -> None:
        if stress_multiplier <= 0:
            raise ValueError("stress_multiplier must be positive")
        self.tier1_symbols = {s.upper() for s in tier1_symbols}
        self._tier1 = tier1
        self._tier2_min_qvol = tier2_min_qvol
        self._tier2 = tier2
        self._tier3_min_qvol = tier3_min_qvol
        self._tier3 = tier3
        self._fallback = fallback
        self.stress_multiplier = float(stress_multiplier)

    @classmethod
    def from_json(cls, path: Path, stress_multiplier: float = 1.0) -> "CostModel":
        data = json.loads(path.read_text(encoding="utf-8"))
        tiers = data["tiers"]

        def _bps(cfg: dict) -> tuple[float, float, float]:
            return (
                float(cfg["fee_bps"]) / 10_000.0,
                float(cfg["half_spread_bps"]) / 10_000.0,
                float(cfg["slippage_bps"]) / 10_000.0,
            )

        return cls(
            tier1_symbols=set(tiers["tier1"]["symbols"]),
            tier1=_bps(tiers["tier1"]),
            tier2_min_qvol=float(tiers["tier2"]["min_median_qvol_usd"]),
            tier2=_bps(tiers["tier2"]),
            tier3_min_qvol=float(tiers["tier3"]["min_median_qvol_usd"]),
            tier3=_bps(tiers["tier3"]),
            fallback=_bps(tiers["fallback"]),
            stress_multiplier=stress_multiplier,
        )

    @classmethod
    def default(cls, stress_multiplier: float = 1.0) -> "CostModel":
        return cls(
            tier1_symbols={"BTCUSDT", "ETHUSDT"},
            tier1=(0.0010, 0.0002, 0.0003),
            tier2_min_qvol=100_000_000.0,
            tier2=(0.0010, 0.0005, 0.0010),
            tier3_min_qvol=20_000_000.0,
            tier3=(0.0010, 0.0010, 0.0025),
            fallback=(0.0010, 0.0020, 0.0050),
            stress_multiplier=stress_multiplier,
        )

    def with_stress(self, stress_multiplier: float) -> "CostModel":
        return CostModel(
            tier1_symbols=self.tier1_symbols,
            tier1=self._tier1,
            tier2_min_qvol=self._tier2_min_qvol,
            tier2=self._tier2,
            tier3_min_qvol=self._tier3_min_qvol,
            tier3=self._tier3,
            fallback=self._fallback,
            stress_multiplier=stress_multiplier,
        )

    def rates_for(self, symbol: str, median_qvol_30d: float | None) -> CostRates:
        sym = symbol.upper()
        if sym in self.tier1_symbols:
            name, (fee, half_spread, slip) = "tier1", self._tier1
        elif median_qvol_30d is not None and median_qvol_30d >= self._tier2_min_qvol:
            name, (fee, half_spread, slip) = "tier2", self._tier2
        elif median_qvol_30d is not None and median_qvol_30d >= self._tier3_min_qvol:
            name, (fee, half_spread, slip) = "tier3", self._tier3
        else:
            name, (fee, half_spread, slip) = "fallback", self._fallback

        return CostRates(
            tier_name=name,
            fee_rate=fee,
            half_spread_rate=half_spread * self.stress_multiplier,
            slippage_rate=slip * self.stress_multiplier,
        )