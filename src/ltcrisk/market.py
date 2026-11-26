"""Joint hourly scenarios of price, wind and solar for 2027 to 2036.

For every path and delivery year a weather year (1991-2025) is drawn, so load, wind, solar and temperature stay
consistent within a year. Capacity and demand follow an assumed path, fuel and carbon prices follow stochastic
processes, and the price is the fundamental curve plus the regime-switching residual:

    residual load = load x demand growth - wind - solar
    below SURPLUS_GW: a share of the gap is absorbed by new storage, flexible demand and exports;
                  never below the lowest residual load of 2019-2025 (further surplus is curtailed)
    price         = merit order(residual load, gas cost, hour) + scale(gas cost) x z (regimes)

All path assumptions are in ``Assumptions``; none of them is a forecast.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data, fundamental, regimes

TECHS = ("onshore", "offshore", "solar")
ANCHORS = (2026, 2030, 2036)
SURPLUS_GW = 20.0              # residual load below which new flexibility starts to act
FLOOR_GW = -8.0                # lowest residual load observed 2019-2025


def effective_residual(residual_gw: np.ndarray, absorption: float | np.ndarray) -> np.ndarray:
    """Residual load seen by the price curve after flexibility and curtailment."""
    gap = np.maximum(SURPLUS_GW - residual_gw, 0.0)
    return np.maximum(residual_gw + absorption * gap, FLOOR_GW)


@dataclass(frozen=True)
class Assumptions:
    onshore_gw: tuple = (72.0, 100.0, 130.0)       # at the anchor years (2026 close to the 2026 fleet)
    offshore_gw: tuple = (12.0, 20.0, 35.0)
    solar_gw: tuple = (120.0, 185.0, 250.0)
    absorption: tuple = (0.20, 0.60, 0.75)         # share of the gap below SURPLUS_GW taken up by new flexibility
    demand_growth: float = 0.012                   # per year from 2025
    gas_long: float = 35.0                         # long-run gas level, EUR/MWh (2024-2025 mean of TTF: 35.4)
    gas_long_vol: float = 0.15                     # annual volatility of the long-term gas level
    gas_reversion: float = 3.0                     # per year, of the short-term gas deviation
    gas_short_vol: float = 0.55
    eua_vol: float = 0.30
    fuel_correlation: float = 0.35
    cost_trend: float = 0.0                        # drift of both long-term levels (0: flat in nominal terms)
    # structural uncertainty, one draw per path (used when the simulator is built with uncertain=True)
    absorption_range: tuple = (-0.20, 0.15)        # added to the absorption share
    build_range: tuple = (0.80, 1.10)              # factor on the capacity added after 2026
    growth_range: tuple = (0.003, 0.022)           # demand growth per year

    def at(self, name: str, year: int) -> float:
        return float(np.interp(year, ANCHORS, getattr(self, name)))


@dataclass
class PriceModel:
    """The fitted fundamental curve and residual process."""
    curve: fundamental.MeritOrder
    process: object
    reference_cost: float
    gaussian: bool = False

    @classmethod
    def fit(cls, d: pd.DataFrame, gaussian: bool = False, iterations: int = 40) -> "PriceModel":
        curve = fundamental.MeritOrder().fit(d.residual_gw, d.gas_cost, d.hour, d.price)
        ref = float(np.median(d.gas_cost))
        z = (d.price - curve.predict(d.residual_gw, d.gas_cost, d.hour)) / regimes.scale(d.gas_cost, ref)
        process = (regimes.GaussianAR() if gaussian else regimes.SwitchingAR(iterations=iterations))
        process.fit(z.to_numpy(), regimes.system_state(d.residual_gw))
        return cls(curve, process, ref, gaussian)

    def expected(self, residual_gw, gas_cost, hour) -> np.ndarray:
        """Fundamental price (vectorised over any shape)."""
        x, c = np.asarray(residual_gw, float), np.asarray(gas_cost, float)
        b = self.curve.coef
        nh, nl = len(fundamental.HIGH_KNOTS), len(fundamental.LOW_KNOTS)
        slope = b[0] + sum(b[1 + i] * np.maximum(x - k, 0) / 10.0 for i, k in enumerate(fundamental.HIGH_KNOTS))
        low = sum(b[1 + nh + j] * np.maximum(k - x, 0) for j, k in enumerate(fundamental.LOW_KNOTS))
        hours = b[1 + nh + nl:][np.asarray(hour, int)]
        return np.clip(c * slope - low + hours, fundamental.FLOOR, fundamental.CAP)

    def simulate(self, residual_gw: np.ndarray, gas_cost: np.ndarray, hour: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
        """Prices for (paths, hours) residual load and gas cost along a common hour-of-day sequence."""
        paths = residual_gw.shape[0]
        z = self.process.simulate(regimes.system_state(residual_gw), paths, rng)
        price = self.expected(residual_gw, gas_cost, hour) + regimes.scale(gas_cost, self.reference_cost) * z
        return np.clip(price, fundamental.FLOOR, fundamental.CAP)


def fuel_paths(paths: int, days: int, a: Assumptions, gas0: float, eua0: float,
               rng: np.random.Generator, lead: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Daily gas and allowance prices (paths, days), starting `lead` years after the valuation date.

    Gas: a long-term level that starts at ``gas_long`` and moves as a random walk, plus a short-term deviation that
    starts at today's price and reverts to zero; the expected price moves from today's towards the long-run level.
    Allowances: a random walk in logs, expected value at today's level (plus the trend)."""
    dt = 1.0 / 365.0
    skip = int(round(lead * 365))
    days = days + skip
    rho = a.fuel_correlation
    e1 = rng.standard_normal((paths, days))
    e2 = rho * e1 + np.sqrt(1 - rho ** 2) * rng.standard_normal((paths, days))
    e3 = rng.standard_normal((paths, days))
    t = np.arange(1, days + 1) * dt
    level = np.cumsum(a.gas_long_vol * np.sqrt(dt) * e1, axis=1)
    decay = np.exp(-a.gas_reversion * dt)
    step = a.gas_short_vol * np.sqrt((1 - decay ** 2) / (2 * a.gas_reversion))
    short = np.empty((paths, days))
    prev = np.zeros(paths)
    for k in range(days):
        prev = decay * prev + step * e3[:, k]
        short[:, k] = prev
    var_short = a.gas_short_vol ** 2 / (2 * a.gas_reversion) * (1 - np.exp(-2 * a.gas_reversion * t))
    start = np.log(gas0 / a.gas_long) * np.exp(-a.gas_reversion * t)
    gas = a.gas_long * np.exp(level - 0.5 * a.gas_long_vol ** 2 * t + start + short - 0.5 * var_short
                              + a.cost_trend * t)
    eua = eua0 * np.exp(np.cumsum(a.eua_vol * np.sqrt(dt) * e2, axis=1) - 0.5 * a.eua_vol ** 2 * t + a.cost_trend * t)
    return gas[:, skip:], eua[:, skip:]


@dataclass
class Scenarios:
    """(paths, hours) arrays for one delivery year."""
    year: int
    price: np.ndarray
    expected: np.ndarray            # fundamental price given the forecast residual load
    residual_gw: np.ndarray
    wind_cf: np.ndarray             # of onshore
    solar_cf: np.ndarray
    gas_cost: np.ndarray
    gas: np.ndarray
    eua: np.ndarray
    hour: np.ndarray
    month: np.ndarray
    weather_year: np.ndarray        # per path
    meta: dict = field(default_factory=dict)


class Simulator:
    def __init__(self, model: PriceModel, assumptions: Assumptions = Assumptions(), paths: int = 200, seed: int = 0,
                 gas0: float | None = None, eua0: float | None = None, uncertain: bool = False,
                 as_of: str | None = None):
        self.model, self.a, self.paths, self.seed, self.uncertain = model, assumptions, paths, seed, uncertain
        w = data.weather_years()
        w = w[~((w.index.month == 2) & (w.index.day == 29))]
        years = sorted(set(w.index.year))
        self.years = np.array([y for y in years if (w.index.year == y).sum() == 8760])
        self.weather = {c: np.stack([w.loc[w.index.year == y, c].to_numpy() for y in self.years])
                        for c in ("load", "cf_onshore", "cf_offshore", "cf_solar")}
        calendar = pd.date_range("2027-01-01", periods=8760, freq="h")
        self.hour, self.month = calendar.hour.to_numpy(), calendar.month.to_numpy()
        ttf = data.ttf_daily() if as_of is None else data.ttf_daily().loc[:as_of]
        self.as_of = pd.Timestamp(ttf.index[-1])
        self.gas0 = float(ttf.iloc[-1]) if gas0 is None else gas0
        self.eua0 = float(data.eua_daily().loc[:self.as_of].iloc[-1]) if eua0 is None else eua0

    def run(self, first: int = 2027, last: int = 2036, noise_gw: float = 2.0):
        """Yield the scenarios year by year (to keep the memory small). noise_gw: standard deviation of the error
        of the day-ahead forecast of residual load, used for the expected price."""
        rng = np.random.default_rng(self.seed)
        days = (last - first + 1) * 365
        lead = max((pd.Timestamp(year=first, month=1, day=1) - self.as_of).days / 365.0, 0.0)
        gas, eua = fuel_paths(self.paths, days, self.a, self.gas0, self.eua0, rng, lead)
        shift, build, growth = np.zeros((self.paths, 1)), np.ones((self.paths, 1)), None
        if self.uncertain:                          # a separate stream: the other draws stay the same
            own = np.random.default_rng(self.seed + 10_000)
            shift = own.uniform(*self.a.absorption_range, (self.paths, 1))
            build = own.uniform(*self.a.build_range, (self.paths, 1))
            growth = own.uniform(*self.a.growth_range, (self.paths, 1))
        for k, year in enumerate(range(first, last + 1)):
            pick = rng.integers(0, len(self.years), self.paths)
            on = self.weather["cf_onshore"][pick]
            off = self.weather["cf_offshore"][pick]
            sol = self.weather["cf_solar"][pick]
            rate = self.a.demand_growth if growth is None else growth
            load = self.weather["load"][pick] / 1000.0 * (1 + rate) ** (year - 2025)
            capacity = {t: self.a.at(f"{t}_gw", ANCHORS[0]) + build * (self.a.at(f"{t}_gw", year)
                                                                     - self.a.at(f"{t}_gw", ANCHORS[0]))
                        for t in TECHS}
            residual = load - on * capacity["onshore"] - off * capacity["offshore"] - sol * capacity["solar"]
            residual = effective_residual(residual, np.clip(self.a.at("absorption", year) + shift, 0.0, 0.95))
            g = np.repeat(gas[:, k * 365:(k + 1) * 365], 24, axis=1)
            e = np.repeat(eua[:, k * 365:(k + 1) * 365], 24, axis=1)
            cost = data.GAS_PER_MWH * g + data.CO2_PER_MWH * e
            price = self.model.simulate(residual, cost, self.hour, rng)
            noise = rng.standard_normal((self.paths, 365)).repeat(24, axis=1) * noise_gw
            expected = self.model.expected(residual + noise, cost, self.hour)
            yield Scenarios(year, price.astype("float32"), expected.astype("float32"), residual.astype("float32"),
                            on.astype("float32"), sol.astype("float32"), cost.astype("float32"),
                            g.astype("float32"), e.astype("float32"), self.hour, self.month, self.years[pick])
