"""All experiments: calibration and validation, scenarios, battery contracts, power purchase agreements, options and
model risk. Writes results/*.csv, results/summary.json and figures/.

    python -m ltcrisk.run [paths]
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from . import bess, data, market, options, ppa

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES, FIG = ROOT / "results", ROOT / "figures"
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
# the main case draws capacity build-out, demand growth and flexibility per path; the others fix them
CASES = {"central": ({}, True), "fixed assumptions": ({}, False),
         "low flexibility": ({"absorption": (0.0, 0.30, 0.50)}, False),
         "high flexibility": ({"absorption": (0.35, 0.80, 0.90)}, False),
         "low long-run gas": ({"gas_long": 25.0}, False), "high long-run gas": ({"gas_long": 55.0}, False)}


def save(name: str, rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{name}.csv", index=False, float_format="%.5g")
    print(f"== {name}\n{df.to_string(index=False)}\n", flush=True)
    return df


# (first and last calibration year, test year)
SPLITS = ((2019, 2023, 2024), (2022, 2023, 2024), (2019, 2023, 2025), (2021, 2024, 2025), (2023, 2024, 2025))
RECENT = ((2022, 2023, 2024), (2023, 2024, 2025))      # two years before the test year: the chosen rule
FORWARD_FROM = 2024                                     # forward simulation: calibrated on 2024-2025


def spread(prices: np.ndarray) -> float:
    """Mean daily difference of the two dearest and the two cheapest hours."""
    q = np.sort(np.asarray(prices).reshape(-1, 24), axis=1)
    return float((q[:, -2:].mean(axis=1) - q[:, :2].mean(axis=1)).mean())


def validate(d: pd.DataFrame, sims: int = 100) -> None:
    """Fit on past years, simulate the test year given its actual residual load and fuel prices."""
    battery = bess.Battery()
    scores, quantiles, windows = [], [], []
    for first, last, year in SPLITS:
        train = d[(d.year >= first) & (d.year <= last)]
        x = d[d.year == year].iloc[:8760]
        price = x.price.to_numpy()
        rl = np.tile(x.residual_gw.to_numpy(), (sims, 1))
        cost = np.tile(x.gas_cost.to_numpy(), (sims, 1))
        kinds = ("regime switching", "Gaussian AR") if (first, last, year) in RECENT else ("regime switching",)
        for name in kinds:
            m = market.PriceModel.fit(train, gaussian=name == "Gaussian AR")
            s = m.simulate(rl, cost, x.hour.to_numpy(), np.random.default_rng(year))
            expected = m.expected(x.residual_gw.to_numpy(), x.gas_cost.to_numpy(), x.hour.to_numpy())
            q_hour = np.quantile(s, QUANTILES, axis=0)
            pinball = np.mean([np.maximum(q * (price - qh), (q - 1) * (price - qh)).mean()
                               for q, qh in zip(QUANTILES, q_hour)])
            fit = f"{first}-{last}"
            real = bess.annual_revenue(price[None, :], expected[None, :], battery)
            model = bess.annual_revenue(s, np.tile(expected, (sims, 1)), battery)
            windows.append({"fit": fit, "test": year, "model": name,
                            "mean_actual": price.mean(), "mean_simulated": s.mean(),
                            "spread_actual": spread(price), "spread_simulated": spread(s),
                            "q99_actual": np.quantile(price, 0.99), "q99_simulated": np.quantile(s, 0.99),
                            "negative_actual": (price < 0).mean(), "negative_simulated": (s < 0).mean(),
                            "battery_perfect_actual": real["perfect"][0],
                            "battery_perfect_simulated": model["perfect"].mean(),
                            "battery_forecast_actual": real["forecast"][0],
                            "battery_forecast_simulated": model["forecast"].mean()})
            scores.append({"fit": fit, "test": year, "model": name,
                           "mae_of_median": np.abs(price - q_hour[3]).mean(), "pinball_mean": pinball,
                           "coverage_90": np.mean((price >= q_hour[1]) & (price <= q_hour[5])),
                           "coverage_98": np.mean((price >= q_hour[0]) & (price <= q_hour[6]))})
            quantiles.append({"fit": fit, "test": year, "model": name,
                              **{f"q{int(q * 100):02d}": np.quantile(s, q) for q in QUANTILES},
                              "solar_capture_actual": (price * x.solar).sum() / x.solar.sum() / price.mean(),
                              "solar_capture_simulated": float((s.mean(axis=0) * x.solar.to_numpy()).sum()
                                                               / x.solar.sum() / s.mean())})
    save("validation_windows", windows)
    save("validation_scores", scores)
    save("validation_distribution", quantiles)
    m = market.PriceModel.fit(d[d.year >= FORWARD_FROM]).process
    save("regimes", [{"regime": n, "mu": m.mu[i], "phi": m.phi[i], "sigma": m.sigma[i],
                      "stay_surplus": m.trans[0, i, i], "stay_normal": m.trans[1, i, i], "stay_tight": m.trans[2, i, i]}
                     for i, n in enumerate(("downward", "calm", "upward"))])


def forward_check(d: pd.DataFrame, paths: int = 140) -> None:
    """Out-of-sample year 2026 (January to October) for the whole forward chain: model fitted on 2024-2025, fuel
    prices at the observed 2026 means; (a) given the observed residual load, (b) from weather years, assumed
    capacity and absorption of the central case."""
    x = data.history("2026-01-01", "2026-10-31")
    x = x.iloc[: len(x) // 24 * 24]
    n = len(x)
    model = market.PriceModel.fit(d[d.year >= FORWARD_FROM])

    def measure(case, p, solar, wind):
        p = np.atleast_2d(p).astype(float)
        solar, wind = np.broadcast_to(solar, p.shape), np.broadcast_to(wind, p.shape)
        return {"case": case, "baseload": p.mean(), "negative_share": (p < 0).mean(),
                "solar_capture": float(np.mean((p * solar).sum(1) / solar.sum(1) / p.mean(1))),
                "wind_capture": float(np.mean((p * wind).sum(1) / wind.sum(1) / p.mean(1))),
                "daily_spread_top_bottom_2h": spread(p)}

    rows = [measure("observed", x.price.to_numpy(), x.solar.to_numpy(), x.wind_onshore.to_numpy())]
    s = model.simulate(np.tile(x.residual_gw.to_numpy(), (paths, 1)), np.tile(x.gas_cost.to_numpy(), (paths, 1)),
                       x.hour.to_numpy(), np.random.default_rng(2026))
    rows.append(measure("model, observed residual load and fuels", s, x.solar.to_numpy(), x.wind_onshore.to_numpy()))
    a = replace(market.Assumptions(), gas_long=float(x.ttf.mean()))
    sim = market.Simulator(model, a, paths=paths, seed=11, gas0=float(x.ttf.mean()), eua0=float(x.eua.mean()))
    sc = next(sim.run(2026, 2026))
    rows.append(measure("forward chain (weather years, central assumptions)", sc.price[:, :n], sc.solar_cf[:, :n],
                        sc.wind_cf[:, :n]))
    save("forward_check_2026", rows)


def ppa_by_case(runs: dict) -> None:
    df_rows = []
    for label, run in runs.items():
        df = ppa.discount(len(run["years"]))
        for tech in ("solar", "onshore"):
            y = yearly(run["figures"][tech])
            k_clause, lost = ppa.clause_strike(run["figures"][tech], df)
            df_rows.append({"scenario": label, "technology": tech,
                            "pay_as_produced": ppa.fair_strike(y, df, "pay-as-produced"),
                            "baseload": ppa.fair_strike(y, df, "baseload"),
                            "nothing_at_negative_prices": k_clause, "generation_lost_share": lost})
    save("ppa_by_case", df_rows)


def contracts(model: market.PriceModel, paths: int, assumptions: market.Assumptions, label: str,
              detail: bool = True, uncertain: bool = False) -> dict:
    """Walk the delivery years once and collect everything the contracts need."""
    sim = market.Simulator(model, assumptions, paths=paths, seed=11, uncertain=uncertain)
    battery = bess.Battery()
    years, revenue, perfect, cycles = [], [], [], []
    figures = {"solar": [], "onshore": []}
    scen_rows, option_rows = [], []
    hourly = {}
    for s in sim.run():
        years.append(s.year)
        r = bess.annual_revenue(s.price, s.expected, battery)
        revenue.append(r["forecast"]), perfect.append(r["perfect"]), cycles.append(r["cycles"])
        for tech, cf in (("solar", s.solar_cf), ("onshore", s.wind_cf)):
            figures[tech].append(ppa.yearly_figures(s.price, cf, s.gas_cost))
            hourly.setdefault(tech, []).append((s.price, cf))
        base = s.price.mean()
        scen_rows.append({"scenario": label, "year": s.year, "baseload": base, "negative_share": (s.price < 0).mean(),
                          "solar_capture": (s.price * s.solar_cf).sum() / s.solar_cf.sum() / base,
                          "wind_capture": (s.price * s.wind_cf).sum() / s.wind_cf.sum() / base,
                          "daily_spread_top_bottom_2h": float(np.mean(
                              np.diff(np.sort(s.price.reshape(paths, 365, 24), axis=2)[:, :, [0, 1, 22, 23]]
                                      .reshape(paths, 365, 2, 2).mean(axis=3), axis=2)))})
        if detail and s.year == 2027:
            for month, name in ((1, "January 2027"), (7, "July 2027")):
                for row in options.month_values(s.price, s.gas, s.eua, s.month == month):
                    option_rows.append({"model": "gaussian" if model.gaussian else "regime switching",
                                        "month": name, **row})
        if not detail:
            hourly = {}
    revenue, perfect, cycles = (np.stack(a, axis=1) for a in (revenue, perfect, cycles))
    out = {"years": years, "revenue": revenue, "perfect": perfect, "cycles": cycles, "figures": figures,
           "scenarios": scen_rows, "options": option_rows, "hourly": hourly}
    return out


def yearly(figs: list[dict]) -> ppa.Yearly:
    stack = {k: np.stack([f[k] for f in figs], axis=1) for k in ("generation", "value", "base", "cost")}
    return ppa.Yearly(stack["generation"], stack["value"], stack["base"], stack["cost"])


def ppa_study(run: dict) -> None:
    rows, dec, credit = [], [], []
    df = ppa.discount(len(run["years"]))
    for tech in ("solar", "onshore"):
        y = yearly(run["figures"][tech])
        annual = float(y.generation.mean())
        strikes = {k: ppa.fair_strike(y, df, k) for k in ("pay-as-produced", "baseload")}
        band = annual / 8760
        for kind, strike in strikes.items():
            flows = ppa.buyer_value(y, df, strike, kind, band)
            s = ppa.risk_summary(flows, df)
            rows.append({"technology": tech, "contract": kind, "fair_strike_eur_mwh": strike,
                         "expected_baseload": float((y.base.mean(axis=0) * df).sum() / df.sum()),
                         "capture_rate": strikes["pay-as-produced"] / strikes["baseload"],
                         **{f"pv_{k}_eur_per_mw": v for k, v in s.items()}})
        pap_capture = strikes["pay-as-produced"] / strikes["baseload"]
        k_clause, lost = ppa.clause_strike(run["figures"][tech], df)
        rows.append({"technology": tech, "contract": "pay-as-produced, nothing at negative prices",
                     "fair_strike_eur_mwh": k_clause, "expected_baseload": rows[-1]["expected_baseload"],
                     "capture_rate": pap_capture, "generation_lost_share": lost})
        # collar on the pay-as-produced settlement price: floor 20% below the fair strike, cap with zero value
        floor = 0.8 * strikes["pay-as-produced"]

        def value(cap):
            flows = np.stack([ppa.collar(p, cf, floor, cap) for p, cf in run["hourly"][tech]], axis=1)
            return float((flows * df).sum(axis=1).mean()), flows

        lo, hi = floor, 1000.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if value(mid)[0] > 0:        # the buyer receives (price - clipped price): positive when the cap is low
                lo = mid
            else:
                hi = mid
        cap = 0.5 * (lo + hi)
        v, flows = value(cap)
        rows.append({"technology": tech, "contract": f"collar, floor {floor:.1f}", "fair_strike_eur_mwh": cap,
                     "expected_baseload": rows[-1]["expected_baseload"], "capture_rate": pap_capture,
                     **{f"pv_{k}_eur_per_mw": v for k, v in ppa.risk_summary(flows, df).items()}})
        strike = strikes["pay-as-produced"]
        for name, share in ppa.decomposition(y, df, strike).items():
            dec.append({"technology": tech, "driver_held_at_expectation": name, "variance_removed_share": share})
        for rating, pd_ in (("BBB", 0.0025), ("BB", 0.01), ("B", 0.035)):
            c = ppa.cva(y, df, strike, pd_)
            mwh = float((y.generation * df).sum(axis=1).mean())
            credit.append({"technology": tech, "seller_rating": rating, "annual_default_probability": pd_,
                           "cva_eur_per_mw": c["cva_eur_per_mw"], "cva_eur_per_mwh": c["cva_eur_per_mw"] / mwh,
                           "peak_expected_exposure_eur_per_mw": c["peak_exposure_eur_per_mw"]})
    save("ppa", rows)
    save("ppa_decomposition", dec)
    save("ppa_credit", credit)


def bess_study(runs: dict) -> None:
    rows, yearly_rows = [], []
    for label, run in runs.items():
        for row in bess.contract_table(run["revenue"]):
            rows.append({"scenario": label, **row})
        for i, year in enumerate(run["years"]):
            r = run["revenue"][:, i]
            yearly_rows.append({"scenario": label, "year": year, "mean": r.mean(), "p05": np.quantile(r, 0.05),
                                "p95": np.quantile(r, 0.95), "perfect_mean": run["perfect"][:, i].mean(),
                                "captured_share": r.mean() / run["perfect"][:, i].mean(),
                                "cycles": run["cycles"][:, i].mean()})
    save("bess_contracts", rows)
    save("bess_revenue", yearly_rows)


def figures(scen: pd.DataFrame, rev: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for label, g in scen.groupby("scenario"):
        ax[0].plot(g.year, g.baseload, label=label)
        ax[1].plot(g.year, g.solar_capture, label=label)
    c = rev[rev.scenario == "central"]
    ax[2].plot(c.year, c["mean"], label="with forecast")
    ax[2].fill_between(c.year, c.p05, c.p95, alpha=0.2, label="5th to 95th percentile")
    ax[2].plot(c.year, c.perfect_mean, "k--", label="perfect foresight")
    ax[0].set(title="Baseload price (EUR/MWh)")
    ax[1].set(title="Solar capture rate")
    ax[2].set(title="Battery revenue (thousand EUR/MW)")
    for a in ax:
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "scenarios.png", dpi=150)


def main(paths: int = 200) -> None:
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    t0 = time.time()
    d = data.history()
    validate(d)
    forward_check(d)
    recent = d[d.year >= FORWARD_FROM]
    model = market.PriceModel.fit(recent)
    gauss = market.PriceModel.fit(recent, gaussian=True)
    runs, scen, opts = {}, [], []
    for label, (changes, uncertain) in CASES.items():
        a = replace(market.Assumptions(), **changes)
        runs[label] = contracts(model, paths, a, label, detail=label == "central", uncertain=uncertain)
        scen += runs[label]["scenarios"]
        opts += runs[label]["options"]
        print(label, round(time.time() - t0), "s", flush=True)
    ppa_study(runs["central"])
    ppa_by_case(runs)
    runs["central"]["hourly"] = {}
    g = contracts(gauss, paths, market.Assumptions(), "central, Gaussian residual", detail=True, uncertain=True)
    runs["central, Gaussian residual"] = g
    scen += g["scenarios"]
    opts += g["options"]
    s = save("scenarios", scen)
    save("options", opts)
    bess_study(runs)
    rev = pd.read_csv(RES / "bess_revenue.csv")
    figures(s, rev)
    first = market.Simulator(model, paths=1)
    summary = {"paths": paths, "history_hours": len(d), "as_of": f"{first.as_of:%Y-%m-%d}", "gas0": first.gas0,
               "eua0": first.eua0, "gas_long": first.a.gas_long,
               "seconds": round(time.time() - t0)}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
