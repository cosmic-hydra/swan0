"""
HFT Risk Reduction Engine
==========================

High-frequency trading risk management system using:
- Vectorized Monte Carlo simulations (millions in <1s)
- Multi-factor risk reasoning engine
- Event-driven backtesting framework

Designed for sub-millisecond decision latency.
"""

from hft_risk_engine.monte_carlo import MonteCarloEngine
from hft_risk_engine.risk_reasoning import RiskReasoningEngine
from hft_risk_engine.backtester import Backtester
from hft_risk_engine.risk_metrics import RiskMetrics
from hft_risk_engine.config import EngineConfig

__version__ = "1.0.0"
__all__ = [
    "MonteCarloEngine",
    "RiskReasoningEngine",
    "Backtester",
    "RiskMetrics",
    "EngineConfig",
]
