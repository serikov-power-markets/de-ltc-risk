# Validation note: scenario model for long-term power contracts, version 0.1 (26 November 2026)

## Use and scope

Intended use: comparing contract structures and showing where their risk comes from on common hourly scenarios for the German bidding zone. Not suited to quoting prices, to hedging decisions against a forward curve or to regulatory capital.

## Tests

| Test | What it checks | Result |
|---|---|---|
| Monotonicity | The price curve never falls with residual load; for positive residual load it never falls with fuel cost | Passed (unit test) |
| Estimation | Expectation-maximisation recovers two clearly separated regimes on synthetic data | Passed (unit test) |
| Dispatch | The dynamic programme equals exhaustive search on short horizons | Passed (unit test) |
| Contracts | Fair prices give zero expected value; contract values add up between owner and offtaker | Passed (unit tests) |
| Reproducibility | Same seed gives the same scenarios; stored model equals fitted model | Passed (unit tests) |

## Out-of-sample years, given observed residual load and fuel prices (`results/validation_windows.csv`)

| Fitted on | Tested on | Mean price actual / model | Spread actual / model | 99% quantile actual / model | Negative hours actual / model | Battery with foresight actual / model |
|---|---|---|---|---|---|---|
| 2019-2023 | 2025 | 89 / 74 | 116 / 87 | 243 / 186 | 6.5% / 5.9% | 75 / 52 |
| 2021-2024 | 2025 | 89 / 77 | 116 / 101 | 243 / 211 | 6.5% / 7.4% | 75 / 63 |
| 2023-2024 | 2025 | 89 / 84 | 116 / 114 | 243 / 243 | 6.5% / 6.9% | 75 / 73 |
| 2022-2023 | 2024 | 79 / 84 | 104 / 96 | 225 / 190 | 5.2% / 5.9% | 67 / 59 |
| 2019-2023 | 2024 | 79 / 71 | 104 / 74 | 225 / 166 | 5.2% / 4.4% | 67 / 42 |

Interval coverage for 2025 (fit 2023-2024): 90% interval 0.90, 98% interval 0.97 (`results/validation_scores.csv`). A Gaussian autoregression has a slightly lower median error (15.7 against 16.0 EUR/MWh) but misses the upper tail (99% quantile 202 against 243) and covers 94% where 90% is intended.

## Forward chain, January to October 2026 (`results/forward_check_2026.csv`)

| | Baseload | Negative hours | Solar capture | Wind capture | Daily spread |
|---|---|---|---|---|---|
| Observed | 114 | 6.3% | 0.54 | 0.87 | 152 |
| Model with observed residual load and fuels | 98 | 7.5% | 0.49 | 0.89 | 150 |
| Forward chain with weather years and central assumptions | 95 | 6.8% | 0.54 | 0.82 | 139 |

## Findings of the validation

1. **High: dependence on the calibration window.** Windows that include 2019 to 2022 understate spreads by 25% to 29% and battery revenue by 31% to 37%. The window rule (two latest years) was chosen on the test years and has to be re-tested with each new year.
2. **High: level bias.** The average price is under-estimated in 2025 (-6%) and in 2026 (-14% to -17%). Fair prices of baseload agreements inherit this bias.
3. **High: structural assumption.** The path of flexibility cannot be validated on history; between the slow and fast cases the solar pay-as-produced price changes by a factor of nine (5 to 45 EUR/MWh).
4. **Medium: start of the fuel path.** The first version started gas at the end-2025 price, far below the price at the valuation date; corrected. The long-run level of 35 EUR/MWh is a judgement, covered by the cases 25 and 55.
5. **Medium: option values** depend on the residual process (spark spread strip -15% with a Gaussian residual).
6. **Low: credit value adjustment** uses assumed default probabilities and a low-order regression of exposure.

## Conditions of use

Report every value with its case range. Re-run the out-of-sample table when a year closes and after any change to the price curve. Do not use the scenario forwards as market prices.
