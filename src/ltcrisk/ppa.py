"""Ten-year power purchase agreements: fair strikes, value distribution, where the risk comes from, credit risk.

The buyer pays the strike and receives the market value of the energy:
  pay-as-produced    volume = the plant's generation;  cash flow (price - strike) x generation
  baseload           volume = a flat band;             cash flow (price - strike) x band
  collar             pay-as-produced settlement price clipped to [floor, cap] instead of one strike
Present values at a discount rate; fair strikes make the expected present value zero (no risk premium).

Risk decomposition: the value is recomputed with one driver held at its expectation and the rest simulated;
the share of variance removed is attributed to that driver (shares need not add up to one: drivers interact).

Credit: unilateral credit value adjustment of the buyer's exposure to the seller, with the exposure of each
year taken as the positive part of the expected remaining value given the information of that year,
estimated by regression on the year's average price, and an assumed annual default probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bess import cvar


@dataclass
class Yearly:
    """Per path and year: generation (MWh per MW), market value of the generation (EUR per MW), baseload price and
    its capture price, and the fuel cost level."""
    generation: np.ndarray
    value: np.ndarray
    base: np.ndarray
    cost: np.ndarray


def yearly_figures(price: np.ndarray, cf: np.ndarray, cost: np.ndarray) -> dict:
    g, p = cf.astype(float), price.astype(float)
    on = p >= 0                      # a negative-price clause: the plant stops and nothing is delivered
    return {"generation": g.sum(axis=1), "value": (p * g).sum(axis=1),
            "base": price.mean(axis=1, dtype=float), "cost": cost.mean(axis=1, dtype=float),
            "generation_positive": (g * on).sum(axis=1), "value_positive": (p * g * on).sum(axis=1)}


def discount(years: int, rate: float = 0.07) -> np.ndarray:
    return (1 + rate) ** -(np.arange(years) + 0.5)


def clause_strike(figs: list[dict], df: np.ndarray) -> tuple[float, float]:
    """(fair strike of pay-as-produced without delivery at negative prices, share of generation lost to it)."""
    value = np.stack([f["value_positive"] for f in figs], axis=1)
    gen = np.stack([f["generation_positive"] for f in figs], axis=1)
    total = np.stack([f["generation"] for f in figs], axis=1)
    return float((value * df).sum(axis=1).mean() / (gen * df).sum(axis=1).mean()), float(1 - gen.sum() / total.sum())


def fair_strike(y: Yearly, df: np.ndarray, kind: str) -> float:
    """EUR/MWh strike with zero expected present value."""
    if kind == "pay-as-produced":
        return float((y.value * df).sum(axis=1).mean() / (y.generation * df).sum(axis=1).mean())
    if kind == "baseload":
        return float((y.base * df).sum(axis=1).mean() / df.sum())
    raise ValueError(kind)


def buyer_value(y: Yearly, df: np.ndarray, strike: float, kind: str, band_mw: float) -> np.ndarray:
    """(paths, years) cash flow to the buyer, EUR per MW of plant capacity."""
    if kind == "pay-as-produced":
        return y.value - strike * y.generation
    return band_mw * 8760 * (y.base - strike)


def collar(price: np.ndarray, cf: np.ndarray, floor: float, cap: float) -> np.ndarray:
    """Per path: cash flow to the buyer of one year when it pays the hourly price clipped to [floor, cap]."""
    p = price.astype(float)
    return ((p - np.clip(p, floor, cap)) * cf).sum(axis=1)


def risk_summary(flows: np.ndarray, df: np.ndarray) -> dict:
    pv = (flows * df).sum(axis=1)
    return {"mean": float(pv.mean()), "std": float(pv.std()), "p05": float(np.quantile(pv, 0.05)),
            "cvar95": cvar(pv), "p95": float(np.quantile(pv, 0.95))}


def decomposition(y: Yearly, df: np.ndarray, strike: float) -> dict:
    """Share of the variance of the buyer's pay-as-produced value removed by fixing one driver."""
    total = ((y.value - strike * y.generation) * df).sum(axis=1)
    expected_volume = y.generation.mean(axis=0)
    expected_base = y.base.mean(axis=0)
    expected_ratio = (y.value.mean(axis=0) / y.generation.mean(axis=0)) / expected_base
    capture_price = y.value / y.generation
    fixed = {
        "volume (weather)": (capture_price - strike) * expected_volume,
        "price level": ((expected_base + (capture_price - y.base)) - strike) * y.generation,
        "capture (profile)": (y.base * expected_ratio - strike) * y.generation,
    }
    var = total.var()
    return {name: float(1 - (flows * df).sum(axis=1).var() / var) for name, flows in fixed.items()}


def cva(y: Yearly, df: np.ndarray, strike: float, default_probability: float, loss_given_default: float = 0.6) -> dict:
    """Credit value adjustment of the buyer against the seller of a pay-as-produced agreement (EUR per MW)."""
    flows = y.value - strike * y.generation
    years = flows.shape[1]
    exposure = []
    for t in range(years):
        remaining = (flows[:, t + 1:] * df[t + 1:]).sum(axis=1)
        if t + 1 == years:
            exposure.append(0.0)
            continue
        x = np.column_stack([np.ones(len(flows)), y.base[:, t], y.base[:, t] ** 2, y.cost[:, t], y.cost[:, t] ** 2])
        coef, *_ = np.linalg.lstsq(x, remaining, rcond=None)
        exposure.append(float(np.maximum(x @ coef, 0).mean()))
    survival = (1 - default_probability) ** np.arange(years)
    value = loss_given_default * default_probability * float(np.sum(survival * np.array(exposure)))
    return {"cva_eur_per_mw": value, "peak_exposure_eur_per_mw": float(max(exposure)),
            "expected_exposure": exposure}
