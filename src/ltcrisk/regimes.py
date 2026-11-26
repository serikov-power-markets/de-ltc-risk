"""The stochastic part: a Markov regime-switching autoregression of the price residual, calibrated by EM.

    r_t = price_t - fundamental_t,     z_t = r_t / s_t          (s_t grows with fuel cost)
    z_t = mu_k + phi_k z_{t-1} + sigma_k e_t     in regime k,   regimes follow a Markov chain

Three regimes (calm, upward spikes, downward spikes) are initialised from the quantiles of the residual and
re-estimated with the Baum-Welch (Hamilton filter and smoother) algorithm. The transition probabilities may
depend on the state of the system: separate matrices for tight (high residual load), normal and surplus hours.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TIGHT_GW, SURPLUS_GW = 50.0, 20.0


def system_state(residual_gw: np.ndarray) -> np.ndarray:
    """0 surplus, 1 normal, 2 tight."""
    x = np.asarray(residual_gw)
    return np.where(x < SURPLUS_GW, 0, np.where(x > TIGHT_GW, 2, 1))


def scale(gas_cost: np.ndarray, reference: float) -> np.ndarray:
    return np.maximum(np.asarray(gas_cost, float) / reference, 0.5)


@dataclass
class SwitchingAR:
    regimes: int = 3
    iterations: int = 60
    states: int = 3
    log_likelihood: list = field(default_factory=list)

    def fit(self, z: np.ndarray, state: np.ndarray) -> "SwitchingAR":
        z = np.asarray(z, float)
        y, x = z[1:], z[:-1]
        s = np.asarray(state)[1:]
        n, k = len(y), self.regimes
        lo, hi = np.quantile(y - 0.8 * x, [0.03, 0.97])
        e = y - 0.8 * x
        label = np.where(e > hi, 1, np.where(e < lo, 2, 0))
        gamma = np.eye(k)[label] * 0.98 + 0.02 / k
        mu, phi, sigma = np.zeros(k), np.full(k, 0.8), np.ones(k)
        trans = np.tile(np.eye(k) * 0.8 + 0.2 / k, (self.states, 1, 1))
        pi = gamma.mean(axis=0)
        self.log_likelihood = []
        for it in range(self.iterations):
            # M step for the emissions: weighted regression per regime
            for j in range(k):
                w = gamma[:, j]
                a = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
                b = np.array([(w * y).sum(), (w * x * y).sum()])
                mu[j], phi[j] = np.linalg.solve(a + 1e-9 * np.eye(2), b)
                phi[j] = np.clip(phi[j], 0.0, 0.995)
                mu[j] = ((w * (y - phi[j] * x)).sum()) / w.sum()
                sigma[j] = max(np.sqrt((w * (y - mu[j] - phi[j] * x) ** 2).sum() / w.sum()), 0.5)
            # E step: scaled forward and backward recursions
            dens = np.exp(-0.5 * ((y[:, None] - mu - phi * x[:, None]) / sigma) ** 2) / sigma / np.sqrt(2 * np.pi)
            dens = np.maximum(dens, 1e-300)
            alpha, c = np.empty((n, k)), np.empty(n)
            a = pi * dens[0]
            c[0] = a.sum()
            alpha[0] = a / c[0]
            for t in range(1, n):
                a = (alpha[t - 1] @ trans[s[t]]) * dens[t]
                c[t] = a.sum()
                alpha[t] = a / c[t]
            beta = np.ones((n, k))
            for t in range(n - 2, -1, -1):
                beta[t] = trans[s[t + 1]] @ (dens[t + 1] * beta[t + 1]) / c[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True)
            xi = (alpha[:-1, :, None] * trans[s[1:]] * (dens[1:] * beta[1:] / c[1:, None])[:, None, :])
            for m in range(self.states):
                total = xi[s[1:] == m].sum(axis=0) + 1e-6
                trans[m] = total / total.sum(axis=1, keepdims=True)
            pi = gamma[0]
            self.log_likelihood.append(float(np.log(c).sum()))
            if it > 5 and self.log_likelihood[-1] - self.log_likelihood[-2] < 1e-6 * abs(self.log_likelihood[-1]):
                break
        order = np.argsort(mu)                                   # 0 downward, 1 calm, 2 upward
        calm = int(np.argmin(sigma))
        low = order[0] if order[0] != calm else order[1]
        up = [j for j in range(k) if j not in (calm, low)]
        order = [low, calm] + up
        self.mu, self.phi, self.sigma = mu[order], phi[order], sigma[order]
        self.trans = trans[:, order][:, :, order]
        self.probabilities = gamma[:, order]
        self.start = self.probabilities.mean(axis=0)
        self.clip = (float(np.quantile(z, 0.0005)), float(np.quantile(z, 0.9995)))
        return self

    def simulate(self, state: np.ndarray, paths: int, rng: np.random.Generator,
                 z0: float = 0.0) -> np.ndarray:
        """(paths, hours) standardised residuals along the given sequence of system states."""
        n = np.shape(state)[-1]                    # one sequence for all paths, or one per path
        z = np.empty((paths, n))
        regime = rng.choice(self.regimes, size=paths, p=self.start)
        prev = np.full(paths, z0)
        cum = np.cumsum(self.trans, axis=2)
        u = rng.random((paths, n))
        eps = rng.standard_normal((paths, n))
        # state may differ by path when residual load is simulated per path
        st = np.broadcast_to(state, (paths, n))
        for t in range(n):
            regime = np.minimum((u[:, t][:, None] > cum[st[:, t], regime]).sum(axis=1), self.regimes - 1)
            prev = self.mu[regime] + self.phi[regime] * prev + self.sigma[regime] * eps[:, t]
            prev = np.clip(prev, self.clip[0] * 1.5, self.clip[1] * 1.5)
            z[:, t] = prev
        return z


@dataclass
class GaussianAR:
    """Baseline without regimes: one AR(1) with Gaussian innovations."""

    def fit(self, z: np.ndarray, state: np.ndarray | None = None) -> "GaussianAR":
        y, x = z[1:], z[:-1]
        self.phi, self.mu = np.polyfit(x, y, 1)
        self.sigma = float(np.std(y - self.mu - self.phi * x))
        return self

    def simulate(self, state: np.ndarray, paths: int, rng: np.random.Generator, z0: float = 0.0) -> np.ndarray:
        n = np.shape(state)[-1]
        z = np.empty((paths, n))
        prev = np.full(paths, z0)
        eps = rng.standard_normal((paths, n))
        for t in range(n):
            prev = self.mu + self.phi * prev + self.sigma * eps[:, t]
            z[:, t] = prev
        return z
