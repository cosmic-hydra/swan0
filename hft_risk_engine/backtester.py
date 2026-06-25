"""
Backtesting Framework
======================

Event-driven backtester that validates the risk engine against
historical data. Supports:
- Multiple strategies and position sizing
- Transaction costs and slippage modeling
- Walk-forward optimization
- Performance attribution
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from hft_risk_engine.risk_reasoning import RiskReasoningEngine, RiskDecision, RiskAction
from hft_risk_engine.risk_metrics import RiskMetrics, RiskReport
from hft_risk_engine.config import EngineConfig


@dataclass
class Trade:
    """Record of a single trade."""
    timestamp: int  # Index in price series
    action: str  # "buy", "sell", "reduce", "increase"
    price: float
    quantity: float
    cost: float  # Transaction cost + slippage
    position_after: float
    reason: str


@dataclass
class BacktestResult:
    """Complete backtest results."""
    total_return: float
    annualized_return: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    win_rate: float
    profit_factor: float
    n_trades: int
    avg_trade_return: float
    total_costs: float
    equity_curve: np.ndarray
    drawdown_curve: np.ndarray
    trades: List[Trade]
    risk_decisions: List[RiskDecision]
    risk_report: RiskReport

    def summary(self) -> str:
        return (
            f"=== Backtest Results ===\n"
            f"Total Return:      {self.total_return:.2%}\n"
            f"Annualized Return: {self.annualized_return:.2%}\n"
            f"Sharpe Ratio:      {self.sharpe_ratio:.2f}\n"
            f"Sortino Ratio:     {self.sortino_ratio:.2f}\n"
            f"Max Drawdown:      {self.max_drawdown:.2%}\n"
            f"Calmar Ratio:      {self.calmar_ratio:.2f}\n"
            f"Win Rate:          {self.win_rate:.1%}\n"
            f"Profit Factor:     {self.profit_factor:.2f}\n"
            f"Trades:            {self.n_trades}\n"
            f"Avg Trade Return:  {self.avg_trade_return:.4%}\n"
            f"Total Costs:       ${self.total_costs:,.2f}\n"
        )


class Backtester:
    """
    Event-driven backtester for the HFT risk engine.

    Tests risk decisions against historical price data to validate
    that the risk reduction algorithm actually reduces drawdowns
    while maintaining acceptable returns.
    """

    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self.risk_engine = RiskReasoningEngine(self.config)

    def run(
        self,
        prices: np.ndarray,
        lookback_window: int = 60,
        rebalance_frequency: int = 1,
        model_type: str = "jump_diffusion",
        n_simulations: Optional[int] = None,
        initial_position: float = 1.0,
    ) -> BacktestResult:
        """
        Run backtest over historical price series.

        Args:
            prices: Historical price array
            lookback_window: Days of history for calibration
            rebalance_frequency: How often to re-evaluate (in bars)
            model_type: MC model for risk assessment
            n_simulations: MC simulation count per decision
            initial_position: Starting position size (1.0 = full)

        Returns:
            BacktestResult with full performance attribution
        """
        n_sims = n_simulations or min(self.config.n_simulations, 100_000)
        n = len(prices)
        returns = np.diff(np.log(prices))

        # State tracking
        position = initial_position
        capital = self.config.initial_capital
        equity_curve = np.zeros(n)
        equity_curve[0] = capital
        trades: List[Trade] = []
        decisions: List[RiskDecision] = []
        total_costs = 0.0

        # Peak tracking for drawdown
        peak_equity = capital
        current_drawdown = 0.0

        for i in range(1, n):
            # Apply market return to position
            market_return = (prices[i] - prices[i - 1]) / prices[i - 1]
            pnl = capital * position * market_return
            capital += pnl

            # Floor at zero: a leveraged position can't lose more than the
            # account holds. Once wiped out, stay flat for the remainder.
            if capital <= 0.0:
                capital = 0.0
                position = 0.0
            equity_curve[i] = capital

            # Update drawdown
            if capital > peak_equity:
                peak_equity = capital
            current_drawdown = (
                (peak_equity - capital) / peak_equity if peak_equity > 0 else 0.0
            )

            # Risk assessment at rebalance points
            if i >= lookback_window and i % rebalance_frequency == 0:
                hist_returns = returns[max(0, i - lookback_window):i]

                decision = self.risk_engine.assess_risk(
                    current_price=prices[i],
                    historical_returns=hist_returns,
                    model_type=model_type,
                    n_simulations=n_sims,
                    current_drawdown=current_drawdown,
                )
                decisions.append(decision)

                # Apply position adjustment
                new_position = position * decision.position_adjustment
                new_position = np.clip(new_position, 0.0, self.config.max_leverage)

                if abs(new_position - position) > 0.01:
                    # Calculate transaction costs
                    trade_value = abs(new_position - position) * capital
                    cost = trade_value * (
                        self.config.transaction_cost_bps + self.config.slippage_bps
                    ) / 10_000

                    capital -= cost
                    total_costs += cost
                    equity_curve[i] = capital

                    action_str = "reduce" if new_position < position else "increase"
                    trades.append(Trade(
                        timestamp=i,
                        action=action_str,
                        price=prices[i],
                        quantity=abs(new_position - position),
                        cost=cost,
                        position_after=new_position,
                        reason=decision.action.value,
                    ))

                    position = new_position

        # Compute final metrics. Use adjacent-bar returns (diffing the raw
        # curve) rather than filtering the curve first, which could otherwise
        # difference non-adjacent points and fabricate huge spurious returns.
        prev = equity_curve[:-1]
        eq_returns = np.where(prev > 0, np.diff(equity_curve) / prev, 0.0)
        eq_returns = eq_returns[np.isfinite(eq_returns)]

        total_return = (capital - self.config.initial_capital) / self.config.initial_capital
        n_years = n / 252
        ann_return = (1 + total_return) ** (1 / max(n_years, 0.01)) - 1

        # Win rate from trades
        trade_returns = []
        for j, trade in enumerate(trades):
            if j < len(trades) - 1:
                next_idx = trades[j + 1].timestamp
            else:
                next_idx = n - 1
            period_return = (prices[next_idx] - prices[trade.timestamp]) / prices[trade.timestamp]
            if trade.action == "reduce":
                period_return = -period_return  # Reducing before drop = win
            trade_returns.append(period_return)

        wins = [r for r in trade_returns if r > 0]
        losses = [r for r in trade_returns if r <= 0]
        win_rate = len(wins) / max(len(trade_returns), 1)
        profit_factor = (
            sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else float("inf")
        )

        # Drawdown curve
        cummax = np.maximum.accumulate(equity_curve)
        dd_curve = np.where(cummax > 0, (equity_curve - cummax) / cummax, 0.0)
        max_dd = -np.min(dd_curve)

        risk_report = RiskMetrics.full_report(eq_returns) if len(eq_returns) > 10 else RiskReport(
            var_95=0, var_99=0, cvar_95=0, cvar_99=0, max_drawdown=max_dd,
            expected_return=ann_return, volatility=0, sharpe_ratio=0, sortino_ratio=0,
            skewness=0, kurtosis=0, tail_ratio=0, calmar_ratio=0,
        )

        return BacktestResult(
            total_return=total_return,
            annualized_return=ann_return,
            sharpe_ratio=RiskMetrics.sharpe_ratio(eq_returns) if len(eq_returns) > 10 else 0.0,
            sortino_ratio=RiskMetrics.sortino_ratio(eq_returns) if len(eq_returns) > 10 else 0.0,
            max_drawdown=max_dd,
            calmar_ratio=ann_return / max_dd if max_dd > 0 else 0.0,
            win_rate=win_rate,
            profit_factor=profit_factor,
            n_trades=len(trades),
            avg_trade_return=np.mean(trade_returns) if trade_returns else 0.0,
            total_costs=total_costs,
            equity_curve=equity_curve,
            drawdown_curve=dd_curve,
            trades=trades,
            risk_decisions=decisions,
            risk_report=risk_report,
        )

    def compare_with_buy_and_hold(
        self, prices: np.ndarray, **kwargs
    ) -> Dict[str, BacktestResult]:
        """
        Compare risk-managed strategy vs buy-and-hold.

        Returns dict with "risk_managed" and "buy_and_hold" results.
        """
        # Risk-managed backtest
        risk_managed = self.run(prices, **kwargs)

        # Buy and hold baseline
        bah_return = (prices[-1] - prices[0]) / prices[0]
        n_years = len(prices) / 252
        bah_ann = (1 + bah_return) ** (1 / max(n_years, 0.01)) - 1
        bah_equity = self.config.initial_capital * prices / prices[0]
        bah_returns = np.diff(np.log(prices))
        bah_dd_curve = (bah_equity - np.maximum.accumulate(bah_equity)) / np.maximum.accumulate(bah_equity)
        bah_max_dd = -np.min(bah_dd_curve)

        buy_hold = BacktestResult(
            total_return=bah_return,
            annualized_return=bah_ann,
            sharpe_ratio=RiskMetrics.sharpe_ratio(bah_returns),
            sortino_ratio=RiskMetrics.sortino_ratio(bah_returns),
            max_drawdown=bah_max_dd,
            calmar_ratio=bah_ann / bah_max_dd if bah_max_dd > 0 else 0.0,
            win_rate=0.0,
            profit_factor=0.0,
            n_trades=0,
            avg_trade_return=0.0,
            total_costs=0.0,
            equity_curve=bah_equity,
            drawdown_curve=bah_dd_curve,
            trades=[],
            risk_decisions=[],
            risk_report=RiskMetrics.full_report(bah_returns),
        )

        return {"risk_managed": risk_managed, "buy_and_hold": buy_hold}


def generate_synthetic_prices(
    n_days: int = 504,
    initial_price: float = 100.0,
    include_crash: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate realistic synthetic price data for backtesting.

    Includes optional crash scenarios to test risk management.
    """
    rng = np.random.default_rng(seed)
    returns = np.zeros(n_days)

    # Normal periods
    returns[:] = rng.normal(0.0003, 0.012, n_days)

    if include_crash:
        # Simulate a crash period (days 200-220)
        crash_start = min(200, n_days - 30)
        crash_end = crash_start + 20
        returns[crash_start:crash_end] = rng.normal(-0.02, 0.035, crash_end - crash_start)

        # Recovery period
        recovery_end = min(crash_end + 40, n_days)
        returns[crash_end:recovery_end] = rng.normal(0.005, 0.02, recovery_end - crash_end)

        # Second smaller dip (day 350-360)
        if n_days > 370:
            returns[350:360] = rng.normal(-0.01, 0.025, 10)

    prices = initial_price * np.cumprod(1 + returns)
    return np.insert(prices, 0, initial_price)
