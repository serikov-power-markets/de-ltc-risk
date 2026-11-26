"""Asian and spark spread options on the simulated scenarios, against closed-form benchmarks.

Asian call on a month: payoff max(monthly average baseload price - K, 0).
Spark spread option: payoff per hour max(price - heat x gas - emissions x allowance - K, 0), summed over a month
(a strip of hourly options), or on the monthly averages (one option).

Benchmarks: Black-76 on the forward of the monthly average with the volatility of that average across scenarios;
Kirk's approximation for the spread of monthly averages with the volatilities and correlation of the scenarios.
Values are undiscounted expectations under the scenario measure (no market price of risk), so the comparison is
about model structure: what a lognormal or spread formula misses when prices jump, go negative and switch regimes.

Greeks by bumping the simulated scenarios with common random numbers: delta to the price level (additive shift)
and to the gas price (proportional shift of the gas path in the payoff).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .data import CO2_PER_MWH, GAS_PER_MWH


def black76_call(forward: float, strike: float, sigma_t: float) -> float:
    """sigma_t: volatility times the square root of time (total standard deviation of the log)."""
    if strike <= 0 or forward <= 0:
        return float(max(forward - strike, 0.0))
    if sigma_t <= 0:
        return float(max(forward - strike, 0.0))
    d1 = (np.log(forward / strike) + 0.5 * sigma_t ** 2) / sigma_t
    return float(forward * norm.cdf(d1) - strike * norm.cdf(d1 - sigma_t))


def kirk(f1: float, f2: float, strike: float, s1: float, s2: float, rho: float) -> float:
    """Call on f1 - f2 - strike; s1, s2 total standard deviations of the logs."""
    base = f2 + strike
    if f1 <= 0 or base <= 0:
        return float(max(f1 - base, 0.0))
    w = f2 / base
    sigma = np.sqrt(max(s1 ** 2 - 2 * rho * s1 * s2 * w + (s2 * w) ** 2, 0.0))
    return black76_call(f1, base, sigma)


def log_sd(x: np.ndarray) -> float:
    """Total standard deviation of the log of a positive variable matched to its mean and variance."""
    m, v = float(x.mean()), float(x.var())
    return float(np.sqrt(np.log1p(v / m ** 2))) if m > 0 else 0.0


def month_values(price: np.ndarray, gas: np.ndarray, eua: np.ndarray, hours: np.ndarray, strikes=(0.8, 1.0, 1.2),
                 spread_strike: float = 0.0, bump: float = 1.0) -> list[dict]:
    """price, gas, eua: (paths, 8760); hours: boolean mask of one month."""
    p = price[:, hours].astype(float)
    fuel = GAS_PER_MWH * gas[:, hours].astype(float) + CO2_PER_MWH * eua[:, hours].astype(float)
    average, fuel_average = p.mean(axis=1), fuel.mean(axis=1)
    forward = float(average.mean())
    rows = []
    for m in strikes:
        k = m * forward
        mc = float(np.maximum(average - k, 0).mean())
        up = float(np.maximum(average + bump - k, 0).mean())
        down = float(np.maximum(average - bump - k, 0).mean())
        se = float(np.maximum(average - k, 0).std() / np.sqrt(len(average)))
        rows.append({"option": f"Asian call, strike {m:.0%} of forward", "forward": forward, "strike": k,
                     "scenario_value": mc, "standard_error": se,
                     "closed_form": black76_call(forward, k, log_sd(average)),
                     "delta_price": (up - down) / (2 * bump), "benchmark": "Black-76"})
    spread = average - fuel_average
    mc = float(np.maximum(spread - spread_strike, 0).mean())
    s1, s2 = log_sd(average), log_sd(fuel_average)
    ok = average > 0
    rho = float(np.corrcoef(np.log(average[ok]), np.log(fuel_average[ok]))[0, 1])
    se = float(np.maximum(spread - spread_strike, 0).std() / np.sqrt(len(spread)))
    rows.append({"option": "spark spread on monthly averages", "forward": float(spread.mean()), "strike": spread_strike,
                 "scenario_value": mc, "standard_error": se,
                 "closed_form": kirk(forward, float(fuel_average.mean()), spread_strike, s1, s2, rho),
                 "delta_price": float((np.maximum(spread + bump - spread_strike, 0)
                                       - np.maximum(spread - bump - spread_strike, 0)).mean() / (2 * bump)),
                 "benchmark": "Kirk"})
    gas_up = GAS_PER_MWH * 1.01 * gas[:, hours] + CO2_PER_MWH * eua[:, hours]
    hourly = np.maximum(p - fuel - spread_strike, 0).mean(axis=1)
    hourly_gas = np.maximum(p - gas_up - spread_strike, 0).mean(axis=1)
    gas_level = float(gas[:, hours].mean())
    rows.append({"option": "strip of hourly spark spread options (per MWh)", "forward": float(spread.mean()),
                 "strike": spread_strike, "scenario_value": float(hourly.mean()),
                 "standard_error": float(hourly.std() / np.sqrt(len(hourly))),
                 "closed_form": rows[-1]["closed_form"],
                 "delta_price": float((np.maximum(p + bump - fuel - spread_strike, 0)
                                       - np.maximum(p - bump - fuel - spread_strike, 0)).mean() / (2 * bump)),
                 "delta_gas": float((hourly_gas.mean() - hourly.mean()) / (0.01 * gas_level)),
                 "benchmark": "Kirk on monthly averages"})
    return rows
