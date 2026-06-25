"""
Signal generation for triggering risk reassessment.
Monitors market microstructure for early warning signs.
"""

import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class Signal:
    """Market microstructure signal."""
    name: str
    value: float
    threshold: float
    triggered: bool
    urgency: str  # "low", "medium", "high", "critical"


class SignalGenerator:
    """
    Generates signals from market data that trigger risk reassessment.

    Monitors:
    - Sudden volume spikes
    - Bid-ask spread widening
    - Order book imbalance
    - Volatility breakouts
    - Momentum reversals
    """

    def __init__(self):
        self.thresholds = {
            "vol_breakout": 2.0,  # 2x normal vol
            "spread_widen": 3.0,  # 3x normal spread
            "volume_spike": 3.0,  # 3x average volume
            "momentum_reversal": -2.0,  # Z-score
            "order_imbalance": 0.7,  # >70% one-sided
        }

    def evaluate(
        self,
        returns: np.ndarray,
        volumes: np.ndarray = None,
        spreads: np.ndarray = None,
        window: int = 20,
    ) -> List[Signal]:
        """Evaluate all signals and return triggered ones."""
        signals = []

        # Volatility breakout
        if len(returns) >= window:
            recent_vol = np.std(returns[-5:]) * np.sqrt(252)
            baseline_vol = np.std(returns[-window:]) * np.sqrt(252)
            vol_ratio = recent_vol / max(baseline_vol, 1e-8)
            signals.append(Signal(
                name="volatility_breakout",
                value=vol_ratio,
                threshold=self.thresholds["vol_breakout"],
                triggered=vol_ratio > self.thresholds["vol_breakout"],
                urgency="high" if vol_ratio > 3.0 else "medium",
            ))

        # Momentum reversal (mean reversion signal)
        if len(returns) >= window:
            cum_return = np.sum(returns[-5:])
            mu = np.mean(returns[-window:]) * 5
            sigma = np.std(returns[-window:]) * np.sqrt(5)
            z_score = (cum_return - mu) / max(sigma, 1e-8)
            signals.append(Signal(
                name="momentum_reversal",
                value=z_score,
                threshold=self.thresholds["momentum_reversal"],
                triggered=z_score < self.thresholds["momentum_reversal"],
                urgency="high" if z_score < -3.0 else "medium",
            ))

        # Volume spike
        if volumes is not None and len(volumes) >= window:
            recent_vol_avg = np.mean(volumes[-3:])
            baseline_vol_avg = np.mean(volumes[-window:])
            vol_ratio = recent_vol_avg / max(baseline_vol_avg, 1e-8)
            signals.append(Signal(
                name="volume_spike",
                value=vol_ratio,
                threshold=self.thresholds["volume_spike"],
                triggered=vol_ratio > self.thresholds["volume_spike"],
                urgency="critical" if vol_ratio > 5.0 else "high",
            ))

        # Spread widening
        if spreads is not None and len(spreads) >= window:
            recent_spread = np.mean(spreads[-3:])
            baseline_spread = np.mean(spreads[-window:])
            spread_ratio = recent_spread / max(baseline_spread, 1e-8)
            signals.append(Signal(
                name="spread_widening",
                value=spread_ratio,
                threshold=self.thresholds["spread_widen"],
                triggered=spread_ratio > self.thresholds["spread_widen"],
                urgency="critical" if spread_ratio > 5.0 else "high",
            ))

        return signals

    def should_reassess(self, signals: List[Signal]) -> bool:
        """Determine if any signal warrants immediate risk reassessment."""
        return any(s.triggered for s in signals)

    def max_urgency(self, signals: List[Signal]) -> str:
        """Get the highest urgency level from triggered signals."""
        triggered = [s for s in signals if s.triggered]
        if not triggered:
            return "low"
        urgency_order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        return max(triggered, key=lambda s: urgency_order.get(s.urgency, 0)).urgency
