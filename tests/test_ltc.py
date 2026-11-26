"""Offline tests on synthetic inputs and on the committed weather years."""

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from ltcrisk import bess, fundamental, market, options, ppa, regimes, tool


def toy_history(n=24 * 400, seed=0):
    rng = np.random.default_rng(seed)
    hour = np.arange(n) % 24
    rl = 35 + 12 * np.sin(2 * np.pi * (hour - 8) / 24) + 10 * rng.standard_normal(n)
    cost = np.full(n, 80.0)
    z = regimes.GaussianAR()
    z.mu, z.phi, z.sigma = 0.0, 0.8, 5.0
    price = 2.0 * np.maximum(rl, 0) + 20 + z.simulate(rl, 1, rng)[0]
    return pd.DataFrame({"residual_gw": rl, "gas_cost": cost, "hour": hour, "price": price})


def model(iterations=8):
    return market.PriceModel.fit(toy_history(), iterations=iterations)


def test_price_curve_never_falls_with_residual_load_or_fuel():
    m = model(2)
    x = np.linspace(-8, 80, 200)
    for hour in (3, 13, 19):
        low = m.expected(x, 60.0, np.full(200, hour))
        high = m.expected(x, 120.0, np.full(200, hour))
        assert (np.diff(low) >= -1e-9).all()
        assert (high[x > 0] >= low[x > 0] - 1e-9).all()
    assert np.allclose(m.expected(x, 60.0, np.full(200, 5)), m.curve.predict(x, np.full(200, 60.0), np.full(200, 5)))


def test_em_recovers_two_clearly_separated_regimes():
    rng = np.random.default_rng(1)
    n = 20_000
    regime = np.zeros(n, int)
    for t in range(1, n):
        regime[t] = regime[t - 1] if rng.random() < 0.97 else 1 - regime[t - 1]
    mu, sd = np.array([0.0, 20.0]), np.array([1.0, 8.0])
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = mu[regime[t]] + 0.5 * z[t - 1] + sd[regime[t]] * rng.standard_normal()
    fit = regimes.SwitchingAR(regimes=3, iterations=40).fit(z, np.ones(n, int))
    assert (np.diff(fit.log_likelihood) > -1e-6).all()                     # EM never lowers the likelihood
    assert np.isclose(fit.mu, 0, atol=0.3).any() and fit.mu.max() > 12


def test_battery_schedule_is_optimal_against_brute_force():
    rng = np.random.default_rng(2)
    b = bess.Battery(hours=2, efficiency=0.9, wear_eur_mwh=4.0, availability=1.0)
    for _ in range(20):
        price = rng.uniform(-50, 150, (1, 7))
        got = bess.revenue(bess.schedule(price, b), price, b)[0]
        best = 0.0
        for acts in product((-1, 0, 1), repeat=7):
            level = np.cumsum([-a for a in acts])
            if level.min() < 0 or level.max() > 2 or level[-1] != 0:
                continue
            best = max(best, bess.revenue(np.array([acts]), price, b)[0])
        assert got == pytest.approx(best)


def test_forecast_dispatch_never_beats_perfect_foresight():
    rng = np.random.default_rng(3)
    price = rng.normal(60, 40, (3, 8760))
    r = bess.annual_revenue(price, price + rng.normal(0, 30, price.shape), bess.Battery())
    assert (r["forecast"] <= r["perfect"] + 1e-9).all()
    assert np.allclose(bess.annual_revenue(price, price, bess.Battery())["forecast"], r["perfect"])


def test_contracts_are_fair_and_move_risk():
    rng = np.random.default_rng(4)
    r = rng.normal(60, 15, (500, 5))
    rows = {row["contract"]: row for row in bess.contract_table(r)}
    for row in rows.values():
        assert row["owner_mean"] == pytest.approx(r.mean(), rel=1e-9)
    assert rows["tolling"]["owner_std"] == pytest.approx(0.0, abs=1e-9)
    assert rows["floor"]["owner_cvar95"] > rows["merchant"]["owner_cvar95"]
    assert rows["revenue share"]["owner_std"] < rows["merchant"]["owner_std"]


def toy_yearly(paths=2000, years=5, seed=5):
    rng = np.random.default_rng(seed)
    base = rng.normal(60, 15, (paths, years))
    gen = rng.normal(1000, 80, (paths, years))
    capture = base - rng.normal(10, 5, (paths, years))
    return ppa.Yearly(gen, gen * capture, base, base * 1.2)


def test_fair_strikes_have_zero_value_and_credit_charge_grows_with_default_risk():
    y = toy_yearly()
    df = ppa.discount(5)
    for kind in ("pay-as-produced", "baseload"):
        k = ppa.fair_strike(y, df, kind)
        assert (ppa.buyer_value(y, df, k, kind, 0.1) * df).sum(axis=1).mean() == pytest.approx(0.0, abs=1e-6)
    k = ppa.fair_strike(y, df, "pay-as-produced")
    low, high = ppa.cva(y, df, k, 0.002), ppa.cva(y, df, k, 0.03)
    assert 0 < low["cva_eur_per_mw"] < high["cva_eur_per_mw"]
    dec = ppa.decomposition(y, df, k)
    assert dec["price level"] > dec["volume (weather)"]


def test_black_and_kirk_reduce_to_known_cases():
    assert options.black76_call(100, 100, 0.2) == pytest.approx(7.9656, abs=1e-3)
    assert options.black76_call(100, 90, 0.0) == 10.0
    assert options.kirk(100, 50, 0.0, 0.2, 0.0, 0.0) == pytest.approx(options.black76_call(100, 50, 0.2), rel=1e-9)


def test_scenarios_are_reproducible_and_structural_uncertainty_widens_them():
    m = model(2)
    kwargs = dict(paths=30, seed=3, gas0=30.0, eua0=80.0)
    a = next(market.Simulator(m, **kwargs).run(2033, 2033))
    b = next(market.Simulator(m, **kwargs).run(2033, 2033))
    c = next(market.Simulator(m, uncertain=True, **kwargs).run(2033, 2033))
    assert np.array_equal(a.price, b.price) and a.price.shape == (30, 8760)
    assert c.residual_gw.mean(axis=1).std() > a.residual_gw.mean(axis=1).std()
    assert a.residual_gw.min() >= market.FLOOR_GW - 1e-6


def test_effective_residual_absorbs_surplus_and_keeps_scarcity():
    x = np.array([-40.0, 0.0, 20.0, 60.0])
    out = market.effective_residual(x, 0.5)
    assert out.tolist() == [-8.0, 10.0, 20.0, 60.0]


def test_book_report_limit_and_change_explanation(tmp_path):
    m = model(2)
    tool.save_model(m, tmp_path / "m.json")
    again = tool.load_model(tmp_path / "m.json")
    assert np.allclose(again.curve.coef, m.curve.coef) and np.allclose(again.process.trans, m.process.trans)
    book = [tool.Position("a", "ppa", 10, 40.0, first_year=2027, years=2),
            tool.Position("b", "ppa", 10, 40.0, side="sell", first_year=2027, years=2)]
    table, pv = tool.value_book(again, book, paths=20, gas=30.0, eua=80.0)
    assert np.allclose(pv.sum(axis=0), 0.0, atol=1e-9)                      # a bought and sold contract cancel
    first = tool.daily_report(again, book[:1], tmp_path / "r", 100.0, 20, 30.0, 80.0, as_of="2026-11-25")
    second = tool.daily_report(again, book[:1], tmp_path / "r", 1e-6, 20, 40.0, 90.0, as_of="2026-11-26")
    assert first["status"] == "green" and second["status"] == "red"
    parts = second["explain"]
    assert parts["gas_price"] + parts["allowance_price"] + parts["model_and_other"] == pytest.approx(
        second["book_mean"] - first["book_mean"])
    assert parts["model_and_other"] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        tool.Position("x", "swap", 1, 1.0)


def test_api_values_a_position_and_rejects_bad_input(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ltcrisk.api import create_app

    tool.save_model(model(2), tmp_path / "m.json")
    client = TestClient(create_app(tmp_path / "m.json"))
    assert client.get("/health").json() == {"status": "ok"}
    body = {"positions": [{"name": "p", "kind": "ppa", "mw": 10, "price": 40, "years": 1}], "paths": 10}
    out = client.post("/value", json=body)
    assert out.status_code == 200 and out.json()["positions"][-1]["position"] == "BOOK"
    body["positions"][0]["kind"] = "swap"
    assert client.post("/value", json=body).status_code == 422
    json.dumps(out.json())
