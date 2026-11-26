"""Input data: hourly German market series, fuel and carbon prices, installed capacity and 35 weather years.

- Day-ahead price, wind, solar and grid load: SMARD (Bundesnetzagentur), CC BY 4.0, cached weekly chunks.
- TTF front month (Yahoo Finance, TTF=F) and EEX primary auction prices of EU allowances.
- Weather years 1991-2025: hourly load of today's demand pattern, temperature and capacity factors of wind and
  solar from the weather-to-power models of github.com/serikov-energy-systems/de-power-adequacy (ERA5).
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INPUTS = ROOT / "data" / "inputs"
SMARD = "https://www.smard.de/app/chart_data"
SERIES = {"price": 4169, "wind_onshore": 4067, "wind_offshore": 1225, "solar": 4068, "load": 410}
TTF_URL = "https://query1.finance.yahoo.com/v8/finance/chart/TTF=F?period1=1508716800&period2={end}&interval=1d"
EUA_URL = ("https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/"
           "EUA_Emission_Spot_Primary_Market_Auction_Report/Archive_Reports/"
           "emission-spot-primary-market-auction-report-2012-2025-data.zip")
EUA_YEAR_URL = ("https://public.eex-group.com/eex/eua-auction-report/"
                "emission-spot-primary-market-auction-report-{year}-data.xlsx")
GAS_PER_MWH = 1.82            # MWh gas per MWh power of a 55% combined cycle plant
CO2_PER_MWH = 0.365           # t CO2 per MWh power of the same plant

_session = requests.Session()
_session.headers["User-Agent"] = "de-ltc-risk (research on public data)"


def _get(url: str, retries: int = 6) -> requests.Response:
    for attempt in range(retries):
        try:
            r = _session.get(url, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
        except requests.ConnectionError:
            pass
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"download failed: {url}")


def smard_series(name: str, start: str = "2019-01-01", end: str = "2025-12-31") -> pd.Series:
    """Hourly SMARD series between two dates (Europe/Berlin), UTC index; cached chunks are not downloaded again."""
    fid = SERIES[name]
    folder = RAW / "smard" / f"{fid}_DE-LU"
    t0 = pd.Timestamp(start, tz="Europe/Berlin").tz_convert("UTC")
    t1 = (pd.Timestamp(end, tz="Europe/Berlin") + pd.Timedelta(days=1)).tz_convert("UTC")
    week = 7 * 24 * 3600 * 1000
    stamps = sorted(int(p.stem) for p in folder.glob("*.json")) if folder.exists() else []
    if not stamps or stamps[-1] + week < t1.value // 10 ** 6:      # the cache ends before the period: ask again
        stamps = _get(f"{SMARD}/{fid}/DE-LU/index_hour.json").json()["timestamps"]
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for ts in stamps:
        if ts + week < t0.value // 10 ** 6 or ts > t1.value // 10 ** 6:
            continue
        path = folder / f"{ts}.json"
        if not path.exists():
            path.write_text(json.dumps(_get(f"{SMARD}/{fid}/DE-LU/{fid}_DE-LU_hour_{ts}.json").json()))
        rows += [(t, v) for t, v in json.loads(path.read_text()).get("series", []) if v is not None]
    s = pd.Series(dict(rows), dtype=float)
    s.index = pd.to_datetime(s.index, unit="ms", utc=True)
    s = s.sort_index()
    return s[(s.index >= t0) & (s.index < t1)].rename(name)


def ttf_daily() -> pd.Series:
    path = RAW / "fuels" / "ttf_front_month.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(TTF_URL.format(end=int(time.time()))).content)
    res = json.loads(path.read_text())["chart"]["result"][0]
    s = pd.Series(res["indicators"]["quote"][0]["close"], dtype=float,
                  index=pd.to_datetime(res["timestamp"], unit="s").normalize())
    return s[~s.index.duplicated(keep="last")].dropna().rename("ttf")


def eua_daily(years: range = range(2018, 2027)) -> pd.Series:
    path = RAW / "fuels" / "eex_eua_auctions_2012_2025.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(EUA_URL).content)
    z = zipfile.ZipFile(path)
    frames = []
    for year in years:
        if year <= 2025:
            name = next(n for n in z.namelist() if n.endswith((f"-{year}-data.xlsx", f"-{year}-data.xls")))
            raw = pd.read_excel(io.BytesIO(z.read(name)), header=None)
        else:                                   # the running year is published as a single workbook
            current = RAW / "fuels" / f"eua_auctions_{year}.xlsx"
            if not current.exists():
                current.write_bytes(_get(EUA_YEAR_URL.format(year=year)).content)
            raw = pd.read_excel(current, header=None)
        header = next(i for i, v in enumerate(raw.iloc[:, 1]) if str(v).strip() == "Date")
        cols = [str(c).strip() for c in raw.iloc[header]]
        price = next(i for i, c in enumerate(cols) if c.startswith("Auction Price"))
        df = raw.iloc[header + 1:]
        if "Status" in cols:
            df = df[[str(v).strip().lower() == "successful" for v in df.iloc[:, cols.index("Status")]]]
        df = df.iloc[:, [1, price]]
        df.columns = ["date", "price"]
        frames.append(df[pd.to_numeric(df["price"], errors="coerce").notna()])
    out = pd.concat(frames)
    s = pd.Series(out["price"].astype(float).to_numpy(), index=pd.to_datetime(out["date"]).dt.normalize())
    return s.groupby(level=0).mean().sort_index().rename("eua")


def history(start: str = "2019-01-01", end: str = "2025-12-31") -> pd.DataFrame:
    """Hourly price, residual load (GW) and marginal gas cost (EUR/MWh); fuel prices of the previous trading day."""
    d = pd.concat([smard_series(n, start, end) for n in SERIES], axis=1)
    d["wind"] = d["wind_onshore"] + d["wind_offshore"]
    d["residual_gw"] = (d["load"] - d["wind"] - d["solar"]) / 1000.0
    local = d.index.tz_convert("Europe/Berlin")
    day = local.normalize().tz_localize(None)
    allowances = eua_daily(range(2018, max(2026, int(end[:4]) + 1)))
    for name, series in (("ttf", ttf_daily()), ("eua", allowances)):
        known = series.reindex(pd.date_range(series.index[0], day.max(), freq="D")).ffill().shift(1)
        d[name] = known.reindex(day).to_numpy()
    d["gas_cost"] = GAS_PER_MWH * d["ttf"] + CO2_PER_MWH * d["eua"]
    d["hour"] = local.hour
    d["month"] = local.month
    d["year"] = local.year
    d["workday"] = (local.dayofweek < 5).astype(int)
    return d.dropna(subset=["price", "residual_gw", "gas_cost"])


def weather_years() -> pd.DataFrame:
    """Hourly 1991-2025: load (MW, today's demand pattern), t2m, capacity factors."""
    return pd.read_parquet(INPUTS / "weather_years.parquet")
