# What are ten-year power contracts in Germany worth, and where is their risk? Hybrid price scenarios, battery contracts, power purchase agreements and options (v0.1)

[![tests](https://github.com/serikov-power-markets/de-ltc-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/serikov-power-markets/de-ltc-risk/actions/workflows/tests.yml)

A tolling, floor or revenue-share agreement on a battery and a ten-year power purchase agreement with a wind or solar plant are decided on distributions of hourly prices that no market quotes. This project builds such distributions for the German bidding zone for 2027 to 2036 from a fundamental price curve, a regime-switching residual, 35 weather years and stochastic fuel prices, checks them against years the model has not seen, values the contracts on one common set of scenarios and wraps the result in a daily risk tool.

These are scenario values from a research study on public data. They are not price forecasts, not market prices and not an offer for any contract, and no market price of risk is included.

## Main findings

- **Calibration on recent years is what makes the model usable.** Fitted on 2023 and 2024 and given the residual load and fuel prices of 2025, it reproduces the daily price spread (114 against 116 EUR/MWh observed), the 99% price quantile (243 against 243), the share of negative hours (6.9% against 6.5%) and the revenue of a battery with perfect foresight (73 against 75 thousand EUR per MW). Fitted on 2019 to 2023 it gives a spread of 87 and a battery revenue of 52.
- **The forward chain holds in a later year.** For January to October 2026, with weather years, the assumed fleet and the fuel prices of 2026, it gives 6.8% negative hours (observed 6.3%), a solar capture rate of 0.54 (0.54), a wind capture rate of 0.82 (0.87) and a daily spread of 139 (152); the average price is 17% too low (95 against 114).
- **A solar agreement is a bet on flexibility.** The fair ten-year pay-as-produced price of solar is 25 EUR/MWh in the central case against 70 for baseload, and moves from 5 to 47 across the cases for flexibility and gas. With no delivery in negative-price hours it is 56, but 36% of the generation is then not delivered. Onshore wind: 52 (36 to 75), or 70 with the clause and 19% less volume.
- **The risk of a pay-as-produced agreement is price level and profile, hardly volume.** Holding the price level at its expectation removes 91% of the variance of the value of the solar agreement and holding the capture rate 88%; for wind the figures are 98% and 39%. Holding annual generation fixed removes almost nothing (the shares overlap and need not add up to one).
- **A two-hour battery gains what solar loses.** Expected day-ahead revenue is 63 thousand EUR per MW and year in the central case (about 75% of the perfect-foresight value), 46 with fast and 76 with slow flexibility growth. A fair tolling fee equals that mean; a floor at 80% of expected revenue costs 0.6 per MW and year; a revenue share with 50% above 60% of expectation comes with a guaranteed 50.5.
- **Uncertainty about the system matters more than weather and price noise.** With capacity build-out, demand growth and flexibility drawn per path, the standard deviation of the ten-year average battery revenue is 9.4; with fixed assumptions it is 3.0, and the floor is then never used.
- **Formulas on monthly averages miss hourly optionality.** For January 2027 an at-the-money Asian call is worth 12.9 EUR/MWh in the scenarios and 12.8 by Black-76, but a strip of hourly spark spread options is worth 26.5 against 7.2 for Kirk's formula on monthly averages. A Gaussian residual in place of regime switching lowers the two scenario values to 11.2 and 22.4.

![Scenarios](figures/scenarios.png)

## Model

**Price.** `price = merit order(residual load, gas and carbon cost, hour) + scale(cost) x z`. The curve is convex-shaped piecewise linear in residual load with non-negative coefficients, so it never falls when residual load or fuel cost rises, and is fitted with Huber weights. The residual `z` is a three-regime Markov-switching autoregression (calm, upward, downward) estimated by expectation-maximisation, with transition probabilities that differ between surplus, normal and tight hours. Prices are limited to -500 and 4,000 EUR/MWh.

**Scenarios.** For every path and delivery year one of 35 weather years (1991 to 2025) is drawn, so load, onshore wind, offshore wind and solar stay consistent. 200 paths per case.

| Central assumption | 2026 | 2030 | 2036 |
|---|---|---|---|
| Onshore wind (GW) | 72 | 100 | 130 |
| Offshore wind (GW) | 12 | 20 | 35 |
| Solar (GW) | 120 | 185 | 250 |
| Share of the surplus gap below 20 GW residual load absorbed by new storage, flexible demand and exports | 0.20 | 0.60 | 0.75 |

Demand grows 1.2% a year. Residual load does not fall below -8 GW (further surplus is curtailed). Gas starts at the latest price (99.9 EUR/MWh on 28 October 2026) and reverts at a rate of 3 a year to a long-run level of 35 (the 2024-2025 mean was 35.4) that itself follows a random walk with 15% volatility; allowances follow a random walk from 87.8 EUR/t with 30% volatility. In the central case absorption (-0.20 to +0.15), build-out (0.8 to 1.1 times the added capacity) and demand growth (0.3% to 2.2%) are drawn per path. Other cases: fixed assumptions, absorption 0/0.30/0.50 or 0.35/0.80/0.90, long-run gas 25 or 55.

| Central scenario | 2027 | 2028 | 2030 | 2033 | 2036 |
|---|---|---|---|---|---|
| Baseload price (EUR/MWh) | 86 | 73 | 70 | 65 | 63 |
| Solar capture rate | 0.45 | 0.37 | 0.36 | 0.32 | 0.32 |
| Share of negative hours | 9% | 12% | 12% | 14% | 14% |

**Contracts.** Battery of 50 MW and 100 MWh, 88% round trip, 5 EUR/MWh wear, 97% availability, day-ahead arbitrage by an exact daily dynamic programme on the expected price of a noisy residual-load forecast, settled at the simulated price. Power purchase agreements over 2027 to 2036 at a 7% discount rate: pay-as-produced, baseload, no delivery at negative prices and a collar; fair prices set the expected present value to zero. Credit value adjustment of the buyer against the seller by regression of the remaining value, with assumed annual default probabilities and 60% loss given default: 0.12 EUR/MWh (solar) and 0.12 (wind) for a BB seller, 0.40 and 0.38 for B. Asian and spark spread options with bump-and-revalue deltas against Black-76 and Kirk.

## Daily risk tool

```bash
pip install -e ".[api,test]"
ltc fit                                  # calibrate on 2024-2025 and store the model as JSON
ltc report --limit 40 --paths 100        # value data/inputs/book.json, check the limit, explain the change
ltc serve                                # GET /health, POST /value
pytest -q
```

The report states the expected value and the mean of the worst 5% per position and for the book, the diversification between positions, the use of a limit on the shortfall (green below 80%, amber, red above 100%, exit code 2) and the change since the last report split into gas price, allowance price and the rest. `.github/workflows/daily.yml` runs it on weekday mornings once the repository is on GitHub. The example book is invented.

## Reproduce

```bash
python -m ltcrisk.run 200                # validation, 2026 check, scenarios and contracts, about 10 minutes
```

The first run downloads SMARD, gas and allowance data into `data/raw`. Results are in `results/`, the validation note in [docs/validation.md](docs/validation.md).

## Limits

- The path of flexibility is an assumption and drives the solar and battery results; the cases show the range, not a probability.
- The calibration window (the two latest years) was chosen after comparing windows on 2024 and 2025. January to October 2026 was not used for that choice or for the absorption path, but it led to starting the gas path at the current price instead of the end of 2025.
- No forward curve is used: the scenarios are not calibrated to quoted power or gas prices and carry no risk premium.
- One bidding zone, no unit commitment, no grid; hourly resolution although the day-ahead market clears quarter hours since October 2025.
- Battery revenue is day-ahead only, without intraday and balancing markets. In the 2025 test the simulated revenue with forecast was 57 thousand EUR per MW against 69 for the same programme driven by the fitted curve on observed residual load: the assumed forecast error is on the cautious side.
- Agreements ignore balancing costs, guarantees of origin and basis risk between a single plant and the national profile.

## Data

Day-ahead prices, wind, solar and load: SMARD (Bundesnetzagentur), CC BY 4.0. Gas: TTF front month from Yahoo Finance. Allowances: EEX primary auction reports. Weather years: hourly load, temperature and capacity factors from the models of [de-power-adequacy](https://github.com/serikov-energy-systems/de-power-adequacy) on ERA5 (Copernicus Climate Change Service).
