"""Regime-Switching Model - adapts parameters to market conditions."""

import numpy as np
from numba import njit, prange
from typing import List, Tuple


@njit(fastmath=True, cache=True)
def _classify_regime(volatility: float, thresholds: np.ndarray) -> int:
    """Classify current regime based on realized volatility."""
    for i in range(len(thresholds)):
        if volatility < thresholds[i]:
            return i
    return len(thresholds)


class RegimeSwitchingModel:
    """
    Regime-Switching Stochastic Model.

    Models market as switching between distinct regimes (e.g., calm,
    trending, volatile, crisis) with different drift/vol parameters.

    Uses a Markov chain for regime transitions with calibrated
    transition probabilities.
    """

    def __init__(
        self,
        regime_params: List[Tuple[float, float]] = None,
        transition_matrix: np.ndarray = None,
    ):
        # Default: 4 regimes (calm, normal, volatile, crisis)
        if regime_params is None:
            self.regime_params = [
                (0.10, 0.08),   # Calm: low return, very low vol
                (0.07, 0.15),   # Normal: moderate return, moderate vol
                (-0.05, 0.35),  # Volatile: negative drift, high vol
                (-0.20, 0.60),  # Crisis: strongly negative, extreme vol
            ]
        else:
            self.regime_params = regime_params

        self.n_regimes = len(self.regime_params)

        if transition_matrix is None:
            # Calibrated for realistic regime persistence
            self.transition_matrix = np.array([
                [0.95, 0.03, 0.015, 0.005],  # Calm stays calm
                [0.05, 0.90, 0.04, 0.01],    # Normal
                [0.02, 0.08, 0.85, 0.05],    # Volatile
                [0.01, 0.04, 0.15, 0.80],    # Crisis (more transient)
            ])
        else:
            self.transition_matrix = transition_matrix

    def detect_regime(
        self,
        returns: np.ndarray,
        window: int = 20,
        vol_thresholds: np.ndarray = None,
    ) -> int:
        """
        Detect current market regime from recent returns.

        Uses realized volatility classification - fast enough for HFT.
        """
        if len(returns) < window:
            return 1  # Default to normal

        recent_vol = np.std(returns[-window:]) * np.sqrt(252)

        if vol_thresholds is None:
            vol_thresholds = np.array([0.10, 0.20, 0.40])

        for i, threshold in enumerate(vol_thresholds):
            if recent_vol < threshold:
                return i
        return len(vol_thresholds)

    def simulate_terminal(
        self,
        s0: float,
        dt: float,
        n_steps: int,
        n_paths: int,
        rng: np.random.Generator,
        current_regime: int = 1,
    ) -> np.ndarray:
        """
        Simulate terminal prices with regime switching.

        Vectorized over paths with pre-generated regime sequences.
        """
        # Pre-generate regime sequences for all paths
        regimes = np.full((n_paths, n_steps), current_regime, dtype=np.int32)
        uniform_draws = rng.random((n_paths, n_steps))

        # Vectorized regime transitions
        cum_probs = np.cumsum(self.transition_matrix, axis=1)
        for t in range(1, n_steps):
            prev_regimes = regimes[:, t - 1]
            for r in range(self.n_regimes):
                mask = prev_regimes == r
                if not np.any(mask):
                    continue
                draws = uniform_draws[mask, t]
                new_regimes = np.searchsorted(cum_probs[r], draws)
                regimes[mask, t] = np.clip(new_regimes, 0, self.n_regimes - 1)

        # Simulate prices using regime-dependent parameters
        normals = rng.standard_normal((n_paths, n_steps))
        log_returns = np.zeros((n_paths, n_steps))

        for r in range(self.n_regimes):
            mu_r, sigma_r = self.regime_params[r]
            mask = regimes == r
            drift_r = (mu_r - 0.5 * sigma_r**2) * dt
            vol_r = sigma_r * np.sqrt(dt)
            log_returns[mask] = drift_r + vol_r * normals[mask]

        total_log_return = np.sum(log_returns, axis=1)
        return s0 * np.exp(total_log_return)

    def get_regime_adjusted_params(self, regime: int) -> Tuple[float, float]:
        """Get drift and volatility for a specific regime."""
        return self.regime_params[min(regime, self.n_regimes - 1)]
