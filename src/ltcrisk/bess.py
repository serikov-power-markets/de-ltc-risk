"""A grid-scale battery and the contracts written on its revenue: tolling, floor and revenue share.

Dispatch on the day-ahead market with a daily dynamic programme on hourly full-power blocks (states 0, 1 and 2
hours of stored energy for a two-hour battery). The schedule is chosen on the expected price (fundamental price
for a noisy residual-load forecast) and settled at the simulated price, so it is made without perfect foresight;
the same programme on the simulated price gives the perfect-foresight bound.

Revenue distribution per delivery year (thousand EUR per MW) gives the contract values:
  tolling         the offtaker pays a fixed fee and keeps the market revenue
  floor           the owner keeps max(revenue, floor), pays a premium
  revenue share   the owner receives a floor plus a share of the revenue above it
Fees that make each party indifferent in expectation, and the risk left with each party.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOURS = 24


@dataclass(frozen=True)
class Battery:
    power_mw: float = 50.0
    hours: int = 2
    efficiency: float = 0.88            # round trip, applied at discharge
    wear_eur_mwh: float = 5.0           # per MWh discharged
    availability: float = 0.97

    @property
    def energy_mwh(self) -> float:
        return self.power_mw * self.hours


def schedule(signal: np.ndarray, battery: Battery) -> np.ndarray:
    """(days, 24) actions in {-1 charge, 0 idle, +1 discharge} that maximise the daily value on the signal,
    starting and ending empty. Exact for hourly full-power blocks."""
    p = np.asarray(signal, float)
    days, n = p.shape
    levels = battery.hours + 1
    value = np.full((days, levels), -np.inf)
    value[:, 0] = 0.0
    choice = np.zeros((n, days, levels), np.int8)
    for t in range(n - 1, -1, -1):                  # backward recursion: value-to-go
        if t == n - 1:
            future = np.full((days, levels), -np.inf)
            future[:, 0] = 0.0
        else:
            future = value
        new = future.copy()                          # idle
        act = np.zeros((days, levels), np.int8)
        # charge: level -> level + 1, buy one MWh per MW
        gain = future[:, 1:] - p[:, t:t + 1]
        better = gain > new[:, :-1]
        new[:, :-1] = np.where(better, gain, new[:, :-1])
        act[:, :-1] = np.where(better, -1, act[:, :-1])
        # discharge: level -> level - 1, sell efficiency MWh, pay wear
        gain = future[:, :-1] + battery.efficiency * (p[:, t:t + 1] - battery.wear_eur_mwh)
        better = gain > new[:, 1:]
        new[:, 1:] = np.where(better, gain, new[:, 1:])
        act[:, 1:] = np.where(better, 1, act[:, 1:])
        value, choice[t] = new, act
    level = np.zeros(days, int)
    actions = np.zeros((days, n), np.int8)
    rows = np.arange(days)
    for t in range(n):
        a = choice[t, rows, level]
        actions[:, t] = a
        level = level - a
    return actions


def revenue(actions: np.ndarray, price: np.ndarray, battery: Battery) -> np.ndarray:
    """Net market revenue per day and MW (EUR): sales minus purchases minus wear."""
    sell = (actions == 1) * battery.efficiency * (price - battery.wear_eur_mwh)
    buy = (actions == -1) * price
    return battery.availability * (sell - buy).sum(axis=1)


def annual_revenue(price: np.ndarray, expected: np.ndarray, battery: Battery) -> dict:
    """price, expected: (paths, 8760). Thousand EUR per MW and year, with a forecast and with foresight, and the
    equivalent full cycles per year."""
    paths = price.shape[0]
    p = price.reshape(paths * 365, HOURS).astype(float)
    e = expected.reshape(paths * 365, HOURS).astype(float)
    planned = schedule(e, battery)
    perfect = schedule(p, battery)
    r = revenue(planned, p, battery).reshape(paths, 365).sum(axis=1) / 1000
    best = revenue(perfect, p, battery).reshape(paths, 365).sum(axis=1) / 1000
    cycles = (planned == 1).reshape(paths, -1).sum(axis=1) / battery.hours
    return {"forecast": r, "perfect": best, "cycles": cycles}


# ------------------------------------------------------------------ contracts
def cvar(x: np.ndarray, level: float = 0.95) -> float:
    """Mean of the worst (1 - level) share of outcomes (low values are bad)."""
    k = max(1, int(round((1 - level) * len(x))))
    return float(np.sort(x)[:k].mean())


def contract_table(revenues: np.ndarray, floor_share: float = 0.8, owner_share: float = 0.5) -> list[dict]:
    """Contract terms that are fair in expectation (no risk premium) and the risk of owner and offtaker.

    revenues: (paths, years) thousand EUR per MW and year; each year is settled separately; the owner's figures
    are the average annual cash flow over the contract and its worst 5% of paths.
    """
    r = np.asarray(revenues, float)
    mean_year = r.mean(axis=0)
    rows = []

    def add(name, owner, term, label):
        offtaker = r - owner
        o, k = owner.mean(axis=1), offtaker.mean(axis=1)
        rows.append({"contract": name, "fair_term": label, "value": term, "owner_mean": float(o.mean()),
                     "owner_std": float(o.std()), "owner_cvar95": cvar(o), "owner_worst_year_cvar95": cvar(owner.min(axis=1)),
                     "offtaker_mean": float(k.mean()), "offtaker_cvar95": cvar(k)})

    add("merchant", r, 0.0, "none")
    fee = np.broadcast_to(mean_year, r.shape)
    add("tolling", fee, float(mean_year.mean()), "fixed fee, thousand EUR per MW and year (mean of the years)")
    floor = floor_share * mean_year
    premium = np.maximum(floor - r, 0).mean(axis=0)
    add("floor", np.maximum(r, floor) - premium, float(premium.mean()),
        f"premium for a floor at {floor_share:.0%} of expected revenue")
    base = 0.6 * mean_year
    excess = np.maximum(r - base, 0)
    # floor plus a share of the upside, with the guaranteed part set so that the owner receives the expected revenue
    fixed = mean_year - owner_share * excess.mean(axis=0)
    add("revenue share", fixed + owner_share * excess, float(fixed.mean()),
        f"guaranteed payment with {owner_share:.0%} of the revenue above 60% of expectation")
    return rows
