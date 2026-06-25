"""Engine configuration with sensible HFT defaults."""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class EngineConfig:
    """Configuration for the HFT Risk Reduction Engine."""

    # Monte Carlo settings
    n_simulations: int = 1_000_000
    time_horizon_days: int = 1
    time_steps: int = 252  # Trading minutes or intraday steps
    confidence_level: float = 0.99
    seed: int = 42

    # Risk assessment horizon (holding period until next rebalance).
    # VaR/CVaR are measured over this horizon so they are comparable to
    # the per-period thresholds below. Short by design for HFT.
    risk_horizon_steps: int = 5  # ~5 trading days
    risk_horizon_dt: float = 1.0 / 252.0  # daily step size

    # Risk thresholds
    max_var_pct: float = 0.02  # 2% max VaR
    max_cvar_pct: float = 0.03  # 3% max CVaR
    max_drawdown_pct: float = 0.05  # 5% max drawdown
    max_position_pct: float = 0.10  # 10% max single position
    max_correlation: float = 0.85  # Correlation threshold
    min_liquidity_ratio: float = 0.5  # Minimum liquidity score

    # Volatility regime thresholds
    vol_low_threshold: float = 0.10  # Annualized
    vol_high_threshold: float = 0.30
    vol_crisis_threshold: float = 0.50

    # Risk reasoning weights
    reasoning_weights: Dict[str, float] = field(default_factory=lambda: {
        "var_score": 0.25,
        "drawdown_score": 0.20,
        "volatility_score": 0.20,
        "correlation_score": 0.15,
        "liquidity_score": 0.10,
        "regime_score": 0.10,
    })

    # Backtesting
    initial_capital: float = 1_000_000.0
    transaction_cost_bps: float = 0.5  # 0.5 basis points
    slippage_bps: float = 1.0  # 1 basis point
    max_leverage: float = 2.0

    # Performance
    use_numba: bool = True
    chunk_size: int = 5_000_000  # For memory-efficient large simulations
