"""
Monte Carlo Simulation Engine
==============================

Core engine performing millions of simulations in fractions of seconds.
Uses vectorized NumPy operations and Numba JIT compilation for
maximum throughput on modern hardware.

Performance targets:
- 1M terminal simulations: <50ms
- 10M terminal simulations: <500ms
- 1M full-path simulations (252 steps): <2s
"""

import time
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, Any

from hft_risk_engine.models.gbm import GeometricBrownianMotion
from hft_risk_engine.models.jump_diffusion import MertonJumpDiffusion
from hft_risk_engine.models.regime import RegimeSwitchingModel
from hft_risk_engine.config import EngineConfig


@dataclass
class SimulationResult:
    """Container for Monte Carlo simulation results."""

    terminal_prices: np.ndarray
    paths: Optional[np.ndarray]  # None for terminal-only sims
    elapsed_ms: float
    n_simulations: int
    model_type: str
    metadata: Dict[str, Any]

    @property
    def returns(self) -> np.ndarray:
        """Log returns from initial price."""
        return np.log(self.terminal_prices / self.metadata["s0"])

    @property
    def pct_returns(self) -> np.ndarray:
        """Percentage returns."""
        return (self.terminal_prices - self.metadata["s0"]) / self.metadata["s0"]

    @property
    def simulations_per_second(self) -> float:
        """Throughput metric."""
        return self.n_simulations / (self.elapsed_ms / 1000.0)


class MonteCarloEngine:
    """
    High-performance Monte Carlo simulation engine for HFT risk.

    Supports multiple stochastic models:
    - GBM (Geometric Brownian Motion) - fastest
    - Jump-Diffusion (Merton) - captures tail events
    - Regime-Switching - adapts to market conditions

    All models are vectorized for maximum throughput.
    """

    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self.rng = np.random.default_rng(self.config.seed)

        # Initialize models
        self.models = {
            "gbm": GeometricBrownianMotion(),
            "jump_diffusion": MertonJumpDiffusion(),
            "regime": RegimeSwitchingModel(),
        }

    def configure_model(self, model_type: str, **kwargs) -> None:
        """Update model parameters dynamically (e.g., from calibration)."""
        if model_type == "gbm":
            self.models["gbm"] = GeometricBrownianMotion(**kwargs)
        elif model_type == "jump_diffusion":
            self.models["jump_diffusion"] = MertonJumpDiffusion(**kwargs)
        elif model_type == "regime":
            self.models["regime"] = RegimeSwitchingModel(**kwargs)

    def simulate(
        self,
        s0: float,
        model_type: str = "gbm",
        n_simulations: Optional[int] = None,
        n_steps: Optional[int] = None,
        dt: Optional[float] = None,
        full_paths: bool = False,
        current_regime: int = 1,
    ) -> SimulationResult:
        """
        Run Monte Carlo simulation.

        Args:
            s0: Current price
            model_type: "gbm", "jump_diffusion", or "regime"
            n_simulations: Number of paths (default from config)
            n_steps: Time steps per path
            dt: Time step size (in years, e.g., 1/252 for daily)
            full_paths: Whether to store complete paths or terminal only
            current_regime: Starting regime for regime-switching model

        Returns:
            SimulationResult with prices and performance metrics
        """
        n_sims = n_simulations or self.config.n_simulations
        steps = n_steps or self.config.time_steps
        time_step = dt or (1.0 / 252.0)  # Default daily

        model = self.models[model_type]
        start = time.perf_counter()

        if full_paths:
            if model_type == "regime":
                # Regime model doesn't have separate path method optimized
                paths = None
                terminal = model.simulate_terminal(
                    s0, time_step, steps, n_sims, self.rng, current_regime
                )
            else:
                paths = model.simulate_paths(
                    s0, time_step, steps, n_sims, self.rng, self.config.use_numba
                )
                terminal = paths[:, -1]
        else:
            paths = None
            if model_type == "regime":
                terminal = model.simulate_terminal(
                    s0, time_step, steps, n_sims, self.rng, current_regime
                )
            else:
                terminal = model.simulate_terminal(
                    s0, time_step, steps, n_sims, self.rng
                )

        elapsed = (time.perf_counter() - start) * 1000  # ms

        return SimulationResult(
            terminal_prices=terminal,
            paths=paths,
            elapsed_ms=elapsed,
            n_simulations=n_sims,
            model_type=model_type,
            metadata={"s0": s0, "dt": time_step, "n_steps": steps},
        )

    def simulate_portfolio(
        self,
        positions: Dict[str, Dict[str, float]],
        correlation_matrix: np.ndarray,
        n_simulations: Optional[int] = None,
        model_type: str = "gbm",
    ) -> Dict[str, SimulationResult]:
        """
        Simulate correlated portfolio of assets.

        Uses Cholesky decomposition for correlated random draws.

        Args:
            positions: {asset: {"price": ..., "weight": ..., "vol": ...}}
            correlation_matrix: Asset correlation matrix
            n_simulations: Number of simulations

        Returns:
            Dict of asset -> SimulationResult, plus "portfolio" key
        """
        n_sims = n_simulations or self.config.n_simulations
        n_assets = len(positions)
        assets = list(positions.keys())

        # Cholesky decomposition for correlated samples.
        # np.errstate guards against spurious FP-exception flags raised by some
        # vectorized BLAS backends (e.g. Apple Accelerate) on masked SIMD lanes;
        # the matmul result itself is exact for finite inputs.
        L = np.linalg.cholesky(correlation_matrix)
        independent_normals = self.rng.standard_normal((n_assets, n_sims))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            correlated_normals = L @ independent_normals

        results = {}
        dt = 1.0 / 252.0
        n_steps = self.config.time_steps

        start = time.perf_counter()

        for i, asset in enumerate(assets):
            pos = positions[asset]
            s0 = pos["price"]
            sigma = pos.get("vol", 0.20)
            mu = pos.get("mu", 0.05)

            # Use pre-generated correlated normals
            total_time = dt * n_steps
            drift = (mu - 0.5 * sigma**2) * total_time
            diffusion = sigma * np.sqrt(total_time) * correlated_normals[i]
            terminal = s0 * np.exp(drift + diffusion)

            elapsed = (time.perf_counter() - start) * 1000

            results[asset] = SimulationResult(
                terminal_prices=terminal,
                paths=None,
                elapsed_ms=elapsed,
                n_simulations=n_sims,
                model_type=f"correlated_{model_type}",
                metadata={"s0": s0, "weight": pos["weight"], "dt": dt, "n_steps": n_steps},
            )

        # Compute portfolio-level terminal values
        portfolio_values = np.zeros(n_sims)
        for asset in assets:
            weight = positions[asset]["weight"]
            s0 = positions[asset]["price"]
            pct_returns = (results[asset].terminal_prices - s0) / s0
            portfolio_values += weight * pct_returns

        total_elapsed = (time.perf_counter() - start) * 1000

        results["portfolio"] = SimulationResult(
            terminal_prices=portfolio_values,  # These are portfolio returns
            paths=None,
            elapsed_ms=total_elapsed,
            n_simulations=n_sims,
            model_type="portfolio",
            metadata={"n_assets": n_assets, "dt": dt, "n_steps": n_steps, "s0": 1.0},
        )

        return results

    def warmup(self) -> None:
        """
        Warm up Numba JIT compilation.

        Call once at startup to avoid first-call latency.
        """
        _ = self.simulate(100.0, "gbm", n_simulations=1000, n_steps=10, full_paths=True)
        _ = self.simulate(100.0, "jump_diffusion", n_simulations=1000, n_steps=10)
