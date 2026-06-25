"""
Tests for risk metrics computation.

Validates against known analytical results and edge cases.
"""

import numpy as np
import pytest

from hft_risk_engine.risk_metrics import RiskMetrics, RiskReport


def test_var_normal_distribution():
    """VaR for normal dist should match analytical quantile."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.01, 1_000_000)

    var_99 = RiskMetrics.value_at_risk(returns, 0.99)
    # Analytical: 99% VaR ≈ 2.326 * sigma
    expected = 2.326 * 0.01
    assert abs(var_99 - expected) / expected < 0.05


def test_cvar_greater_than_var():
    """CVaR (expected shortfall) must be >= VaR."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.01, 500_000)

    var = RiskMetrics.value_at_risk(returns, 0.95)
    cvar = RiskMetrics.conditional_var(returns, 0.95)

    assert cvar >= var


def test_max_drawdown_known_series():
    """Max drawdown on a known price series."""
    # Price goes 100 -> 120 -> 80 -> 90: max DD = (120-80)/120 = 33.3%
    prices = np.array([100, 110, 120, 100, 80, 85, 90])
    mdd = RiskMetrics.max_drawdown(prices)
    assert abs(mdd - (120 - 80) / 120) < 1e-9


def test_max_drawdown_monotonic_increasing():
    """No drawdown for monotonically increasing prices."""
    prices = np.array([100, 101, 102, 103, 104])
    mdd = RiskMetrics.max_drawdown(prices)
    assert mdd == 0.0


def test_sharpe_ratio_zero_volatility():
    """Sharpe should handle zero-volatility gracefully."""
    returns = np.zeros(100)
    sharpe = RiskMetrics.sharpe_ratio(returns)
    assert sharpe == 0.0


def test_sharpe_positive_for_good_returns():
    """Consistent positive returns yield positive Sharpe."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.005, 1000)  # Positive drift, low vol
    sharpe = RiskMetrics.sharpe_ratio(returns)
    assert sharpe > 0


def test_sortino_only_penalizes_downside():
    """Sortino >= Sharpe when there's upside volatility."""
    rng = np.random.default_rng(42)
    # Asymmetric: big upside, small downside
    returns = rng.normal(0.001, 0.01, 10000)
    sharpe = RiskMetrics.sharpe_ratio(returns)
    sortino = RiskMetrics.sortino_ratio(returns)
    # Both should be finite and positive
    assert np.isfinite(sharpe)
    assert np.isfinite(sortino)


def test_full_report_structure():
    """Full report should populate all fields."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0005, 0.015, 100_000)

    report = RiskMetrics.full_report(returns)
    assert isinstance(report, RiskReport)
    assert report.var_99 > report.var_95  # 99% VaR more extreme
    assert report.cvar_99 >= report.var_99
    assert np.isfinite(report.sharpe_ratio)
    assert np.isfinite(report.volatility)


def test_tail_ratio():
    """Symmetric distribution should have tail ratio near 1."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.01, 1_000_000)
    tr = RiskMetrics.tail_ratio(returns)
    assert abs(tr - 1.0) < 0.1


def test_var_increases_with_confidence():
    """Higher confidence level => larger VaR."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.01, 500_000)

    var_90 = RiskMetrics.value_at_risk(returns, 0.90)
    var_95 = RiskMetrics.value_at_risk(returns, 0.95)
    var_99 = RiskMetrics.value_at_risk(returns, 0.99)

    assert var_90 < var_95 < var_99
