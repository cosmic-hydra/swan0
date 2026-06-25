"""
Tests for the risk reasoning engine and backtester.

Validates that the risk reduction logic behaves correctly:
higher risk conditions should produce more conservative actions.
"""

import numpy as np
import pytest

from hft_risk_engine import RiskReasoningEngine, Backtester, EngineConfig
from hft_risk_engine.risk_reasoning import RiskAction
from hft_risk_engine.backtester import generate_synthetic_prices


@pytest.fixture
def reasoning_engine():
    config = EngineConfig(seed=42)
    return RiskReasoningEngine(config)


def test_high_risk_produces_reduction(reasoning_engine):
    """High volatility + drawdown should trigger a reduce action."""
    rng = np.random.default_rng(1)
    # Crisis conditions: high vol, negative returns
    historical = rng.normal(-0.02, 0.05, 60)

    decision = reasoning_engine.assess_risk(
        current_price=85.0,
        historical_returns=historical,
        model_type="jump_diffusion",
        n_simulations=100_000,
        portfolio_correlation=0.9,
        liquidity_score=0.2,
        current_drawdown=0.045,
    )

    reduce_actions = {
        RiskAction.REDUCE_AGGRESSIVE,
        RiskAction.REDUCE_MODERATE,
        RiskAction.REDUCE_LIGHT,
    }
    assert decision.action in reduce_actions
    assert decision.position_adjustment < 1.0


def test_low_risk_allows_holding_or_increase(reasoning_engine):
    """Calm conditions should allow holding or increasing."""
    rng = np.random.default_rng(2)
    # Calm conditions: low vol, slight positive drift
    historical = rng.normal(0.0008, 0.005, 60)

    decision = reasoning_engine.assess_risk(
        current_price=105.0,
        historical_returns=historical,
        model_type="gbm",
        n_simulations=100_000,
        portfolio_correlation=0.2,
        liquidity_score=0.9,
        current_drawdown=0.0,
    )

    safe_actions = {
        RiskAction.HOLD,
        RiskAction.INCREASE_LIGHT,
        RiskAction.INCREASE_MODERATE,
    }
    assert decision.action in safe_actions
    assert decision.position_adjustment >= 1.0


def test_decision_has_complete_reasoning(reasoning_engine):
    """Every decision should include factors and reasoning chain."""
    rng = np.random.default_rng(3)
    historical = rng.normal(0.0, 0.015, 60)

    decision = reasoning_engine.assess_risk(
        current_price=100.0,
        historical_returns=historical,
        n_simulations=50_000,
    )

    assert len(decision.factors) == 6  # All 6 risk factors
    assert len(decision.reasoning_chain) > 0
    assert 0.0 <= decision.confidence <= 1.0
    assert 0.0 <= decision.composite_score <= 1.0
    # Factor weights should sum to ~1.0
    total_weight = sum(f.weight for f in decision.factors)
    assert abs(total_weight - 1.0) < 1e-6


def test_decision_latency(reasoning_engine):
    """A single decision with 1M sims should be fast."""
    rng = np.random.default_rng(4)
    historical = rng.normal(0.0, 0.015, 60)

    decision = reasoning_engine.assess_risk(
        current_price=100.0,
        historical_returns=historical,
        n_simulations=1_000_000,
    )
    # MC portion should be well under 1 second
    assert decision.mc_elapsed_ms < 1000


def test_backtest_reduces_drawdown():
    """
    Core validation: risk-managed strategy should reduce max drawdown
    versus buy-and-hold on data containing a crash.
    """
    config = EngineConfig(seed=42)
    backtester = Backtester(config)

    prices = generate_synthetic_prices(n_days=504, include_crash=True, seed=42)
    results = backtester.compare_with_buy_and_hold(
        prices,
        lookback_window=60,
        rebalance_frequency=5,
        n_simulations=20_000,
    )

    rm = results["risk_managed"]
    bah = results["buy_and_hold"]

    # The risk-managed strategy should have lower drawdown
    assert rm.max_drawdown <= bah.max_drawdown
    # It should make some trades
    assert rm.n_trades > 0


def test_backtest_produces_valid_equity_curve():
    """Equity curve should be valid and finite."""
    config = EngineConfig(seed=42)
    backtester = Backtester(config)

    prices = generate_synthetic_prices(n_days=252, seed=1)
    result = backtester.run(prices, lookback_window=60, rebalance_frequency=10, n_simulations=10_000)

    assert len(result.equity_curve) == len(prices)
    assert np.all(np.isfinite(result.equity_curve))
    assert np.all(result.equity_curve > 0)
    assert np.all(result.drawdown_curve <= 0)  # Drawdowns are non-positive


def test_synthetic_prices_valid():
    """Synthetic price generator should produce valid prices."""
    prices = generate_synthetic_prices(n_days=300, seed=5)
    assert len(prices) == 301  # n_days + initial
    assert np.all(prices > 0)
    assert np.all(np.isfinite(prices))


def test_transaction_costs_reduce_capital():
    """Trades should incur costs that are tracked."""
    config = EngineConfig(seed=42, transaction_cost_bps=2.0, slippage_bps=2.0)
    backtester = Backtester(config)

    prices = generate_synthetic_prices(n_days=504, include_crash=True, seed=42)
    result = backtester.run(prices, lookback_window=60, rebalance_frequency=5, n_simulations=10_000)

    if result.n_trades > 0:
        assert result.total_costs > 0
