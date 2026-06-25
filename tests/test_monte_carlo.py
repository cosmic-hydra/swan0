"""
Tests for the Monte Carlo simulation engine.

Validates statistical accuracy against analytical solutions
and verifies performance characteristics.
"""

import numpy as np
import pytest

from hft_risk_engine import MonteCarloEngine, EngineConfig
from hft_risk_engine.models.gbm import GeometricBrownianMotion
from hft_risk_engine.models.jump_diffusion import MertonJumpDiffusion
from hft_risk_engine.models.regime import RegimeSwitchingModel


@pytest.fixture
def engine():
    config = EngineConfig(seed=42)
    eng = MonteCarloEngine(config)
    eng.warmup()
    return eng


def test_gbm_terminal_mean_matches_analytical(engine):
    """E[S_T] = S_0 * exp(mu * T) for GBM."""
    s0 = 100.0
    mu, sigma = 0.05, 0.20
    engine.configure_model("gbm", mu=mu, sigma=sigma)

    result = engine.simulate(
        s0=s0, model_type="gbm", n_simulations=2_000_000,
        n_steps=1, dt=1.0,
    )
    expected_mean = s0 * np.exp(mu * 1.0)
    actual_mean = np.mean(result.terminal_prices)

    # Within 1% with 2M sims
    assert abs(actual_mean - expected_mean) / expected_mean < 0.01


def test_gbm_terminal_variance_matches_analytical(engine):
    """Var[S_T] = S_0^2 * exp(2*mu*T) * (exp(sigma^2*T) - 1)."""
    s0 = 100.0
    mu, sigma = 0.05, 0.20
    engine.configure_model("gbm", mu=mu, sigma=sigma)

    result = engine.simulate(
        s0=s0, model_type="gbm", n_simulations=2_000_000,
        n_steps=1, dt=1.0,
    )
    T = 1.0
    expected_var = s0**2 * np.exp(2 * mu * T) * (np.exp(sigma**2 * T) - 1)
    actual_var = np.var(result.terminal_prices)

    assert abs(actual_var - expected_var) / expected_var < 0.02


def test_gbm_paths_start_at_s0(engine):
    """All paths must start at the initial price."""
    result = engine.simulate(
        s0=100.0, model_type="gbm", n_simulations=1000,
        n_steps=50, full_paths=True,
    )
    assert np.allclose(result.paths[:, 0], 100.0)
    assert result.paths.shape == (1000, 51)


def test_gbm_numba_matches_numpy():
    """Numba and NumPy path generation should agree statistically."""
    model = GeometricBrownianMotion(mu=0.05, sigma=0.2)

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    paths_numba = model.simulate_paths(100, 1/252, 100, 10000, rng1, use_numba=True)
    paths_numpy = model.simulate_paths(100, 1/252, 100, 10000, rng2, use_numba=False)

    # Same RNG seed -> same random draws -> nearly identical terminal means
    assert abs(np.mean(paths_numba[:, -1]) - np.mean(paths_numpy[:, -1])) < 0.5


def test_jump_diffusion_has_fatter_tails(engine):
    """Jump-diffusion should produce more extreme outcomes than GBM."""
    engine.configure_model("gbm", mu=0.05, sigma=0.15)
    engine.configure_model(
        "jump_diffusion", mu=0.05, sigma=0.15,
        jump_intensity=10.0, jump_mu=-0.05, jump_sigma=0.05,
    )

    gbm_result = engine.simulate(s0=100, model_type="gbm", n_simulations=500_000)
    jd_result = engine.simulate(s0=100, model_type="jump_diffusion", n_simulations=500_000)

    gbm_kurtosis = _excess_kurtosis(gbm_result.returns)
    jd_kurtosis = _excess_kurtosis(jd_result.returns)

    # Jump diffusion should have higher excess kurtosis (fatter tails)
    assert jd_kurtosis > gbm_kurtosis


def test_regime_switching_runs(engine):
    """Regime model should produce valid prices."""
    result = engine.simulate(
        s0=100, model_type="regime", n_simulations=100_000,
        current_regime=1,
    )
    assert len(result.terminal_prices) == 100_000
    assert np.all(result.terminal_prices > 0)
    assert np.all(np.isfinite(result.terminal_prices))


def test_regime_detection():
    """High-vol returns should be classified as higher regime."""
    model = RegimeSwitchingModel()
    rng = np.random.default_rng(1)

    calm_returns = rng.normal(0.0, 0.003, 100)
    crisis_returns = rng.normal(0.0, 0.05, 100)

    calm_regime = model.detect_regime(calm_returns)
    crisis_regime = model.detect_regime(crisis_returns)

    assert crisis_regime > calm_regime


def test_simulation_performance(engine):
    """1M simulations should complete in well under 1 second."""
    result = engine.simulate(s0=100, model_type="gbm", n_simulations=1_000_000)
    assert result.elapsed_ms < 1000  # Sub-second for 1M
    assert result.n_simulations == 1_000_000


def test_portfolio_simulation_correlation(engine):
    """Correlated portfolio simulation should preserve correlation structure."""
    positions = {
        "AAPL": {"price": 150.0, "weight": 0.5, "vol": 0.25, "mu": 0.08},
        "MSFT": {"price": 300.0, "weight": 0.5, "vol": 0.22, "mu": 0.07},
    }
    corr = np.array([[1.0, 0.6], [0.6, 1.0]])

    results = engine.simulate_portfolio(positions, corr, n_simulations=200_000)

    assert "portfolio" in results
    assert "AAPL" in results and "MSFT" in results

    # Check realized correlation is close to target
    aapl_ret = results["AAPL"].pct_returns
    msft_ret = results["MSFT"].pct_returns
    realized_corr = np.corrcoef(aapl_ret, msft_ret)[0, 1]
    assert abs(realized_corr - 0.6) < 0.05


def test_reproducibility():
    """Same seed should produce identical results."""
    config = EngineConfig(seed=99)
    eng1 = MonteCarloEngine(config)
    eng2 = MonteCarloEngine(EngineConfig(seed=99))

    r1 = eng1.simulate(s0=100, model_type="gbm", n_simulations=10000)
    r2 = eng2.simulate(s0=100, model_type="gbm", n_simulations=10000)

    assert np.allclose(r1.terminal_prices, r2.terminal_prices)


def _excess_kurtosis(x: np.ndarray) -> float:
    z = (x - np.mean(x)) / np.std(x)
    return np.mean(z**4) - 3.0
