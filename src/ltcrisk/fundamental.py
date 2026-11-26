"""The fundamental part of the price model: a monotone merit-order curve in residual load and fuel cost.

    price = a_h + c * (b0 + sum_k b_k max(x - k, 0)) - sum_j d_j max(k_j - x, 0)

x residual load in GW, c the marginal cost of a gas plant, a_h an effect of the hour of day; b_k, d_j >= 0, so
the price never falls when residual load or fuel cost rises, and the curve extrapolates linearly to residual
loads below the observed range, which long-term simulation with more wind and solar needs. Fitted by bounded
least squares with Huber weights, so that price spikes do not bend the curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

HIGH_KNOTS = (30.0, 40.0, 50.0, 55.0, 60.0, 65.0)     # GW: the curve steepens
LOW_KNOTS = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0)        # GW: surplus drives prices down
FLOOR, CAP = -500.0, 4000.0                          # day-ahead price limits


@dataclass
class MeritOrder:
    huber: float = 25.0
    iterations: int = 12

    def design(self, residual_gw: np.ndarray, gas_cost: np.ndarray, hour: np.ndarray) -> np.ndarray:
        x, c = np.asarray(residual_gw, float), np.asarray(gas_cost, float)
        cols = [c]                                                   # b0
        cols += [c * np.maximum(x - k, 0) / 10.0 for k in HIGH_KNOTS]
        cols += [-np.maximum(k - x, 0) for k in LOW_KNOTS]
        hours = np.eye(24)[np.asarray(hour, int)]
        return np.column_stack(cols + [hours])

    def fit(self, residual_gw, gas_cost, hour, price) -> "MeritOrder":
        a = self.design(residual_gw, gas_cost, hour)
        y = np.asarray(price, float)
        bounded = 1 + len(HIGH_KNOTS) + len(LOW_KNOTS)
        lower = np.r_[np.zeros(bounded), np.full(24, -np.inf)]
        weight = np.ones(len(y))
        for _ in range(self.iterations):
            w = np.sqrt(weight)
            res = lsq_linear(a * w[:, None], y * w, bounds=(lower, np.inf), method="trf", lsmr_tol="auto")
            r = y - a @ res.x
            scale = np.maximum(np.asarray(gas_cost, float) / np.median(gas_cost), 0.5)
            weight = np.minimum(1.0, self.huber * scale / np.maximum(np.abs(r), 1e-9)) / scale ** 2
        self.coef = res.x
        return self

    def predict(self, residual_gw, gas_cost, hour) -> np.ndarray:
        return np.clip(self.design(residual_gw, gas_cost, hour) @ self.coef, FLOOR, CAP)
