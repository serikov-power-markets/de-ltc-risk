"""The daily risk tool: a book of long-term contracts valued on the same scenarios, with limits and a day-on-day
explanation.

A book is a JSON file (see data/inputs/book.json): power purchase agreements (technology, MW, strike, side) and
battery tolls (MW, fee, side). The report states expected present value, 5th percentile and the mean of the worst
5% of every position and of the book (so that diversification shows), the use of a limit on the book's tail loss,
and how much of the change since the previous report comes from the gas price, the allowance price and the rest.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import bess, data, fundamental, market, ppa, regimes


# ------------------------------------------------------------------ the fitted model as plain JSON
def save_model(model: market.PriceModel, path: Path) -> None:
    p = model.process
    doc = {"coef": model.curve.coef.tolist(), "reference_cost": model.reference_cost,
           "mu": p.mu.tolist(), "phi": p.phi.tolist(), "sigma": p.sigma.tolist(), "trans": p.trans.tolist(),
           "start": p.start.tolist(), "clip": list(p.clip)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def load_model(path: Path) -> market.PriceModel:
    doc = json.loads(path.read_text(encoding="utf-8"))
    curve = fundamental.MeritOrder()
    curve.coef = np.array(doc["coef"])
    process = regimes.SwitchingAR()
    for name in ("mu", "phi", "sigma", "trans", "start"):
        setattr(process, name, np.array(doc[name]))
    process.clip = tuple(doc["clip"])
    return market.PriceModel(curve, process, doc["reference_cost"])


@dataclass(frozen=True)
class Position:
    name: str
    kind: str                      # "ppa" or "battery_toll"
    mw: float
    price: float                   # strike in EUR/MWh, or toll in thousand EUR per MW and year
    side: str = "buy"              # buy: pays the strike or fee and receives the market value
    technology: str = "solar"      # for ppa: solar or onshore
    first_year: int = 2027
    years: int = 5

    def __post_init__(self):
        if self.kind not in ("ppa", "battery_toll"):
            raise ValueError(f"unknown contract kind {self.kind}")
        if self.side not in ("buy", "sell"):
            raise ValueError("side is buy or sell")
        if self.kind == "ppa" and self.technology not in ("solar", "onshore"):
            raise ValueError("technology is solar or onshore")
        if self.mw <= 0 or self.years < 1 or self.first_year < 2027 or self.first_year + self.years > 2037:
            raise ValueError("capacity must be positive and the delivery years within 2027 to 2036")


def load_book(path: Path) -> list[Position]:
    return [Position(**row) for row in json.loads(Path(path).read_text(encoding="utf-8"))]


def value_book(model: market.PriceModel, book: list[Position], paths: int = 100, gas: float | None = None,
               eua: float | None = None, seed: int = 11) -> tuple[pd.DataFrame, np.ndarray]:
    """(table per position and for the book, present values (positions x paths) in million EUR)."""
    first = min(p.first_year for p in book)
    last = max(p.first_year + p.years for p in book) - 1
    sim = market.Simulator(model, paths=paths, seed=seed, uncertain=True, gas0=gas, eua0=eua)
    flows = {p.name: np.zeros((paths, last - first + 1)) for p in book}
    battery = bess.Battery()
    for s in sim.run(first, last):
        k = s.year - first
        toll_revenue = None
        for p in book:
            if not p.first_year <= s.year < p.first_year + p.years:
                continue
            if p.kind == "ppa":
                cf = s.solar_cf if p.technology == "solar" else s.wind_cf
                y = ppa.yearly_figures(s.price, cf, s.gas_cost)
                flow = (y["value"] - p.price * y["generation"]) * p.mw
            else:
                if toll_revenue is None:
                    toll_revenue = bess.annual_revenue(s.price, s.expected, battery)["forecast"]
                flow = (toll_revenue - p.price) * 1000.0 * p.mw
            flows[p.name][:, k] = flow if p.side == "buy" else -flow
    df = ppa.discount(last - first + 1)
    pv = np.stack([(flows[p.name] * df).sum(axis=1) / 1e6 for p in book])
    rows = []
    for p, v in zip(book, pv):
        rows.append({"position": p.name, "mean_m_eur": v.mean(), "p05_m_eur": np.quantile(v, 0.05),
                     "tail_mean_5pct_m_eur": bess.cvar(v)})
    total = pv.sum(axis=0)
    rows.append({"position": "BOOK", "mean_m_eur": total.mean(), "p05_m_eur": np.quantile(total, 0.05),
                 "tail_mean_5pct_m_eur": bess.cvar(total)})
    table = pd.DataFrame(rows)
    standalone = table["tail_mean_5pct_m_eur"][:-1].sum()
    table.attrs["diversification_m_eur"] = float(table["tail_mean_5pct_m_eur"].iloc[-1] - standalone)
    return table, pv


def daily_report(model: market.PriceModel, book: list[Position], out: Path, limit_m_eur: float, paths: int = 100,
                 gas: float | None = None, eua: float | None = None, as_of: str | None = None) -> dict:
    """Write report_<date>.md and report_<date>.json; explain the change against the latest earlier report."""
    ttf, auctions = data.ttf_daily(), data.eua_daily()
    gas = float(ttf.iloc[-1]) if gas is None else gas
    eua = float(auctions.iloc[-1]) if eua is None else eua
    as_of = as_of or f"{pd.Timestamp.today():%Y-%m-%d}"
    table, _ = value_book(model, book, paths, gas, eua)
    mean = float(table["mean_m_eur"].iloc[-1])
    tail = float(table["tail_mean_5pct_m_eur"].iloc[-1])
    loss = max(mean - tail, 0.0)                       # shortfall of the worst 5% against the expected value
    use = loss / limit_m_eur
    state = {"as_of": as_of, "gas": gas, "eua": eua, "book_mean": mean, "book_tail": tail, "limit_use": use,
             "book": [asdict(p) for p in book]}
    earlier = sorted(p for p in out.glob("report_*.json") if p.stem.split("_")[1] < as_of)
    explain = None
    if earlier:
        prev = json.loads(earlier[-1].read_text(encoding="utf-8"))
        if prev["book"] == state["book"]:
            gas_only = float(value_book(model, book, paths, gas, prev["eua"])[0]["mean_m_eur"].iloc[-1])
            before = float(value_book(model, book, paths, prev["gas"], prev["eua"])[0]["mean_m_eur"].iloc[-1])
            explain = {"since": prev["as_of"], "gas_price": gas_only - before, "allowance_price": mean - gas_only,
                       "model_and_other": before - prev["book_mean"]}
    status = "red" if use > 1 else "amber" if use >= 0.8 else "green"
    lines = [f"# Long-term contract book, {as_of}", "",
             f"Gas {gas:.1f} EUR/MWh, allowances {eua:.1f} EUR/t, {paths} scenarios. Scenario values, not market "
             "prices.", "", table.round(2).to_markdown(index=False), "",
             f"Diversification of the tail: {table.attrs['diversification_m_eur']:.2f} million EUR.",
             f"Limit on the shortfall of the worst 5% against the mean: {loss:.2f} of {limit_m_eur:.2f} million EUR "
             f"({use:.0%}, **{status}**).", ""]
    if explain:
        lines += [f"## Change of the expected value since {explain['since']}", "",
                  f"- gas price: {explain['gas_price']:+.2f} million EUR",
                  f"- allowance price: {explain['allowance_price']:+.2f}",
                  f"- model and other: {explain['model_and_other']:+.2f}", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"report_{as_of}.md").write_text("\n".join(lines), encoding="utf-8")
    (out / f"report_{as_of}.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {**state, "status": status, "explain": explain, "report": str(out / f"report_{as_of}.md")}
