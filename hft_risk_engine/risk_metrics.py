"""
Risk Metrics
=============

Fast, vectorized computation of key risk measures.
All computations operate on pre-simulated arrays for O(n) performance.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class RiskReport:
    """Comprehensive risk assessment report."""

    var_95: float  # Value at Risk 95%
    var_99: float  # Value at Risk 99%
    cvar_95: float  # Conditional VaR (Expected Shortfall) 95%
    cvar_99: float  # Conditional VaR (Expected Shortfall) 99%
    max_drawdown: float
    expected_return: float
    volatility: float  # Annualized
    sharpe_ratio: float
    sortino_ratio: float
    skewness: float
    kurtosis: float
    tail_ratio: float  # Upper tail / lower tail
    calmar_ratio: float

    def to_dict(self) -> dict:
        return {k: round(v, 6) for k, v in self.__dict__.items()}


class RiskMetrics:
    """
    High-performance risk metric computation.

    All methods operate on NumPy arrays and avoid Python loops.
    Designed for real-time risk assessment in HFT contexts.
    """

    @staticmethod
    def value_at_risk(
        returns: np.ndarray, confidence: float = 0.99
    ) -> float:
        """
        Parametric and historical VaR.

        Uses percentile-based (historical simulation) approach
        for accuracy with non-normal distributions.
        """
        return -np.percentile(returns, (1.0 - confidence) * 100)

    @staticmethod
    def conditional_var(
        returns: np.ndarray, confidence: float = 0.99
    ) -> float:
        """
        Conditional Value at Risk (Expected Shortfall).

        Average loss beyond VaR - coherent risk measure.
        """
        var = -np.percentile(returns, (1.0 - confidence) * 100)
        tail_losses = returns[returns <= -var]
        if len(tail_losses) == 0:
            return var
        return -np.mean(tail_losses)

    @staticmethod
    def max_drawdown(prices: np.ndarray) -> float:
        """
        Maximum drawdown from peak.

        Vectorized computation using cumulative maximum.
        """
        cummax = np.maximum.accumulate(prices)
        drawdowns = (prices - cummax) / cummax
        return -np.min(drawdowns)

    @staticmethod
    def max_drawdown_from_returns(returns: np.ndarray) -> float:
        """
        Max drawdown computed from a return series.

        Returns are floored at -99.99% so a single catastrophic period
        cannot drive the cumulative wealth non-positive (which would make
        the drawdown ratio overflow or become undefined).
        """
        if len(returns) == 0:
            return 0.0
        safe_returns = np.clip(returns, -0.9999, None)
        cumulative = np.cumprod(1.0 + safe_returns)
        cummax = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - cummax) / cummax
        return float(-np.min(drawdowns))

    @staticmethod
    def sharpe_ratio(
        returns: np.ndarray, risk_free_rate: float = 0.05, annualize: int = 252
    ) -> float:
        """Annualized Sharpe ratio."""
        excess_returns = returns - risk_free_rate / annualize
        if np.std(returns) == 0:
            return 0.0
        return np.mean(excess_returns) / np.std(returns) * np.sqrt(annualize)

    @staticmethod
    def sortino_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.05,
        annualize: int = 252,
        target: float = 0.0,
    ) -> float:
        """
        Sortino ratio - penalizes downside volatility only.

        Downside deviation is the root-mean-square of shortfalls below the
        target return, taken over the *full* sample (the textbook definition):
            DD = sqrt( mean( min(r - target, 0)^2 ) )
        """
        excess_returns = returns - risk_free_rate / annualize
        shortfall = np.minimum(returns - target, 0.0)
        downside_dev = np.sqrt(np.mean(shortfall**2))
        if downside_dev == 0:
            return 0.0
        return np.mean(excess_returns) / downside_dev * np.sqrt(annualize)

    @staticmethod
    def tail_ratio(returns: np.ndarray) -> float:
        """Ratio of upper tail to lower tail (95th / 5th percentile)."""
        upper = np.percentile(returns, 95)
        lower = abs(np.percentile(returns, 5))
        if lower == 0:
            return 0.0
        return upper / lower

    @staticmethod
    def realized_volatility(
        returns: np.ndarray, window: int = 20, annualize: int = 252
    ) -> float:
        """Annualized realized volatility from recent window."""
        if len(returns) < window:
            return np.std(returns) * np.sqrt(annualize)
        return np.std(returns[-window:]) * np.sqrt(annualize)

    @classmethod
    def full_report(
        cls,
        returns: np.ndarray,
        prices: Optional[np.ndarray] = None,
        risk_free_rate: float = 0.05,
        periods_per_year: int = 252,
    ) -> RiskReport:
        """
        Generate comprehensive risk report from a return series.

        ``periods_per_year`` is the annualization factor: use 252 for daily
        returns, or 252 / horizon_days for multi-day horizon returns (e.g.
        Monte Carlo terminal returns over a 5-day holding period).
        """
        std = np.std(returns)
        vol = std * np.sqrt(periods_per_year)
        expected_ret = np.mean(returns) * periods_per_year

        if prices is not None:
            mdd = cls.max_drawdown(prices)
        else:
            mdd = cls.max_drawdown_from_returns(returns)

        calmar = expected_ret / mdd if mdd > 0 else 0.0

        # Guard standardized moments against degenerate (zero-vol) inputs.
        if std > 0:
            standardized = (returns - np.mean(returns)) / std
            skew = float(np.mean(standardized**3))
            kurt = float(np.mean(standardized**4) - 3.0)
        else:
            skew, kurt = 0.0, 0.0

        return RiskReport(
            var_95=cls.value_at_risk(returns, 0.95),
            var_99=cls.value_at_risk(returns, 0.99),
            cvar_95=cls.conditional_var(returns, 0.95),
            cvar_99=cls.conditional_var(returns, 0.99),
            max_drawdown=mdd,
            expected_return=expected_ret,
            volatility=vol,
            sharpe_ratio=cls.sharpe_ratio(returns, risk_free_rate, periods_per_year),
            sortino_ratio=cls.sortino_ratio(returns, risk_free_rate, periods_per_year),
            skewness=skew,
            kurtosis=kurt,
            tail_ratio=cls.tail_ratio(returns),
            calmar_ratio=calmar,
        )
