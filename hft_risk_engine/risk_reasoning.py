"""
Risk Reasoning Engine
======================

Multi-factor reasoning system that evaluates market conditions
and portfolio state to produce actionable risk decisions.

The engine scores risk across multiple dimensions, applies
weighted reasoning, and outputs clear reduce/hold/increase
signals with confidence levels.
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from hft_risk_engine.monte_carlo import MonteCarloEngine, SimulationResult
from hft_risk_engine.risk_metrics import RiskMetrics, RiskReport
from hft_risk_engine.config import EngineConfig


class RiskAction(Enum):
    """Actionable risk decision."""
    REDUCE_AGGRESSIVE = "reduce_aggressive"  # Cut position >50%
    REDUCE_MODERATE = "reduce_moderate"      # Cut position 20-50%
    REDUCE_LIGHT = "reduce_light"            # Cut position 5-20%
    HOLD = "hold"                            # Maintain current position
    INCREASE_LIGHT = "increase_light"        # Add 5-20%
    INCREASE_MODERATE = "increase_moderate"  # Add 20-50%


@dataclass
class RiskFactor:
    """Individual risk factor assessment."""
    name: str
    score: float  # 0.0 (safe) to 1.0 (maximum risk)
    weight: float
    reasoning: str


@dataclass
class RiskDecision:
    """Complete risk decision with reasoning chain."""
    action: RiskAction
    confidence: float  # 0.0 to 1.0
    composite_score: float  # Weighted risk score
    position_adjustment: float  # Suggested multiplier (0.0 to 1.5)
    factors: List[RiskFactor]
    reasoning_chain: List[str]
    risk_report: RiskReport
    mc_elapsed_ms: float

    def summary(self) -> str:
        lines = [
            f"Decision: {self.action.value} (confidence: {self.confidence:.1%})",
            f"Risk Score: {self.composite_score:.3f}",
            f"Position Adjustment: {self.position_adjustment:.2f}x",
            f"MC Simulation Time: {self.mc_elapsed_ms:.1f}ms",
            "--- Factor Breakdown ---",
        ]
        for f in self.factors:
            lines.append(f"  [{f.name}] score={f.score:.3f} weight={f.weight:.2f} | {f.reasoning}")
        lines.append("--- Reasoning Chain ---")
        for step in self.reasoning_chain:
            lines.append(f"  → {step}")
        return "\n".join(lines)


class RiskReasoningEngine:
    """
    Multi-factor risk reasoning engine.

    Combines Monte Carlo simulation results with market microstructure
    signals to produce optimal position sizing decisions.

    Reasoning pipeline:
    1. Run MC simulations (millions of paths)
    2. Compute risk metrics (VaR, CVaR, drawdown)
    3. Assess volatility regime
    4. Evaluate correlation structure
    5. Check liquidity conditions
    6. Apply weighted scoring
    7. Generate action with confidence
    """

    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self.mc_engine = MonteCarloEngine(self.config)
        self.metrics = RiskMetrics()

    def assess_risk(
        self,
        current_price: float,
        historical_returns: np.ndarray,
        model_type: str = "jump_diffusion",
        n_simulations: Optional[int] = None,
        portfolio_correlation: Optional[float] = None,
        liquidity_score: Optional[float] = None,
        current_drawdown: float = 0.0,
    ) -> RiskDecision:
        """
        Full risk assessment pipeline.

        Args:
            current_price: Current asset price
            historical_returns: Recent return history for calibration
            model_type: MC model to use
            n_simulations: Override simulation count
            portfolio_correlation: Current correlation with portfolio
            liquidity_score: 0-1 liquidity assessment
            current_drawdown: Current drawdown from peak

        Returns:
            RiskDecision with action, confidence, and reasoning
        """
        reasoning_chain = []
        factors = []

        # Step 1: Calibrate model from historical data
        mu, sigma = self._calibrate_params(historical_returns)
        reasoning_chain.append(
            f"Calibrated: μ={mu:.4f}, σ={sigma:.4f} from {len(historical_returns)} observations"
        )

        # Configure model with calibrated params
        if model_type == "gbm":
            self.mc_engine.configure_model("gbm", mu=mu, sigma=sigma)
        elif model_type == "jump_diffusion":
            jump_intensity = self._estimate_jump_intensity(historical_returns)
            self.mc_engine.configure_model(
                "jump_diffusion", mu=mu, sigma=sigma * 0.8,
                jump_intensity=jump_intensity
            )

        # Step 2: Run Monte Carlo simulation over the holding-period horizon.
        # Using a short horizon keeps VaR/CVaR comparable to the per-period
        # risk thresholds (a full-year horizon would saturate every score).
        sim_result = self.mc_engine.simulate(
            s0=current_price,
            model_type=model_type,
            n_simulations=n_simulations,
            n_steps=self.config.risk_horizon_steps,
            dt=self.config.risk_horizon_dt,
        )
        reasoning_chain.append(
            f"Ran {sim_result.n_simulations:,} MC simulations in {sim_result.elapsed_ms:.1f}ms "
            f"({sim_result.simulations_per_second:.0f} sims/sec)"
        )

        # Step 3: Compute risk metrics. The returns are over a multi-day
        # horizon, so annualize using the number of such horizons per year.
        returns = sim_result.returns
        periods_per_year = max(1, int(round(252 / self.config.risk_horizon_steps)))
        risk_report = self.metrics.full_report(
            returns, periods_per_year=periods_per_year
        )
        reasoning_chain.append(
            f"VaR99={risk_report.var_99:.4f}, CVaR99={risk_report.cvar_99:.4f}, "
            f"Vol={risk_report.volatility:.4f}"
        )

        # Step 4: Score each risk factor
        # Factor 1: VaR/CVaR score
        var_score = self._score_var(risk_report)
        factors.append(RiskFactor(
            name="VaR/CVaR",
            score=var_score,
            weight=self.config.reasoning_weights["var_score"],
            reasoning=self._explain_var(risk_report, var_score),
        ))

        # Factor 2: Drawdown score
        dd_score = self._score_drawdown(current_drawdown, risk_report)
        factors.append(RiskFactor(
            name="Drawdown",
            score=dd_score,
            weight=self.config.reasoning_weights["drawdown_score"],
            reasoning=self._explain_drawdown(current_drawdown, dd_score),
        ))

        # Factor 3: Volatility regime
        vol_score = self._score_volatility(sigma, historical_returns)
        factors.append(RiskFactor(
            name="Volatility Regime",
            score=vol_score,
            weight=self.config.reasoning_weights["volatility_score"],
            reasoning=self._explain_volatility(sigma, vol_score),
        ))

        # Factor 4: Correlation
        corr_score = self._score_correlation(portfolio_correlation)
        factors.append(RiskFactor(
            name="Correlation",
            score=corr_score,
            weight=self.config.reasoning_weights["correlation_score"],
            reasoning=self._explain_correlation(portfolio_correlation, corr_score),
        ))

        # Factor 5: Liquidity
        liq_score = self._score_liquidity(liquidity_score)
        factors.append(RiskFactor(
            name="Liquidity",
            score=liq_score,
            weight=self.config.reasoning_weights["liquidity_score"],
            reasoning=self._explain_liquidity(liquidity_score, liq_score),
        ))

        # Factor 6: Regime detection
        regime = self.mc_engine.models["regime"].detect_regime(historical_returns)
        regime_score = self._score_regime(regime)
        factors.append(RiskFactor(
            name="Market Regime",
            score=regime_score,
            weight=self.config.reasoning_weights["regime_score"],
            reasoning=self._explain_regime(regime, regime_score),
        ))

        # Step 5: Compute weighted composite score
        composite = sum(f.score * f.weight for f in factors)
        reasoning_chain.append(f"Composite risk score: {composite:.4f}")

        # Step 6: Determine action
        action, adjustment = self._determine_action(composite, risk_report)
        confidence = self._compute_confidence(factors, sim_result)
        reasoning_chain.append(
            f"Action: {action.value}, adjustment={adjustment:.2f}x, "
            f"confidence={confidence:.1%}"
        )

        return RiskDecision(
            action=action,
            confidence=confidence,
            composite_score=composite,
            position_adjustment=adjustment,
            factors=factors,
            reasoning_chain=reasoning_chain,
            risk_report=risk_report,
            mc_elapsed_ms=sim_result.elapsed_ms,
        )

    def _calibrate_params(self, returns: np.ndarray) -> Tuple[float, float]:
        """Calibrate drift and volatility from historical returns."""
        mu = np.mean(returns) * 252
        sigma = np.std(returns) * np.sqrt(252)
        return mu, sigma

    def _estimate_jump_intensity(self, returns: np.ndarray) -> float:
        """Estimate jump frequency from return distribution."""
        threshold = 3.0 * np.std(returns)
        n_jumps = np.sum(np.abs(returns) > threshold)
        annual_jumps = n_jumps * (252 / len(returns))
        return max(1.0, annual_jumps)

    def _score_var(self, report: RiskReport) -> float:
        """Score VaR risk: 0=safe, 1=extreme."""
        # Normalize VaR against threshold
        var_ratio = report.cvar_99 / self.config.max_cvar_pct
        return min(1.0, max(0.0, var_ratio))

    def _score_drawdown(self, current_dd: float, report: RiskReport) -> float:
        """Score drawdown risk."""
        dd_ratio = current_dd / self.config.max_drawdown_pct
        # Also factor in simulated future drawdown potential
        simulated_dd_ratio = report.max_drawdown / self.config.max_drawdown_pct
        return min(1.0, max(0.0, 0.6 * dd_ratio + 0.4 * simulated_dd_ratio))

    def _score_volatility(self, sigma: float, returns: np.ndarray) -> float:
        """Score volatility regime risk."""
        if sigma >= self.config.vol_crisis_threshold:
            return 1.0
        elif sigma >= self.config.vol_high_threshold:
            return 0.7 + 0.3 * (sigma - self.config.vol_high_threshold) / (
                self.config.vol_crisis_threshold - self.config.vol_high_threshold
            )
        elif sigma >= self.config.vol_low_threshold:
            return 0.2 + 0.5 * (sigma - self.config.vol_low_threshold) / (
                self.config.vol_high_threshold - self.config.vol_low_threshold
            )
        return 0.1

    def _score_correlation(self, correlation: Optional[float]) -> float:
        """Score correlation risk (concentration)."""
        if correlation is None:
            return 0.3  # Neutral if unknown
        return min(1.0, max(0.0, abs(correlation) / self.config.max_correlation))

    def _score_liquidity(self, liquidity: Optional[float]) -> float:
        """Score liquidity risk (inverted: low liquidity = high risk)."""
        if liquidity is None:
            return 0.3  # Neutral if unknown
        return min(1.0, max(0.0, 1.0 - liquidity))

    def _score_regime(self, regime: int) -> float:
        """Score market regime risk."""
        regime_scores = [0.1, 0.3, 0.7, 1.0]  # calm, normal, volatile, crisis
        return regime_scores[min(regime, 3)]

    def _determine_action(
        self, composite: float, report: RiskReport
    ) -> Tuple[RiskAction, float]:
        """Map composite score to action and position adjustment."""
        if composite >= 0.85:
            return RiskAction.REDUCE_AGGRESSIVE, 0.3
        elif composite >= 0.70:
            return RiskAction.REDUCE_MODERATE, 0.5
        elif composite >= 0.55:
            return RiskAction.REDUCE_LIGHT, 0.8
        elif composite >= 0.35:
            return RiskAction.HOLD, 1.0
        elif composite >= 0.20:
            return RiskAction.INCREASE_LIGHT, 1.15
        else:
            return RiskAction.INCREASE_MODERATE, 1.30

    def _compute_confidence(
        self, factors: List[RiskFactor], sim_result: SimulationResult
    ) -> float:
        """
        Confidence in the decision based on:
        - Factor agreement (low variance = high confidence)
        - Simulation sample size
        - Model stability
        """
        scores = np.array([f.score for f in factors])
        score_variance = np.var(scores)

        # High agreement between factors = high confidence
        agreement_confidence = 1.0 - min(1.0, score_variance * 4)

        # More simulations = higher statistical confidence
        sim_confidence = min(1.0, sim_result.n_simulations / 500_000)

        return 0.7 * agreement_confidence + 0.3 * sim_confidence

    # --- Explanation generators ---

    def _explain_var(self, report: RiskReport, score: float) -> str:
        level = "acceptable" if score < 0.5 else "elevated" if score < 0.8 else "critical"
        return f"CVaR99={report.cvar_99:.4f} ({level}, threshold={self.config.max_cvar_pct})"

    def _explain_drawdown(self, dd: float, score: float) -> str:
        return f"Current DD={dd:.2%}, max allowed={self.config.max_drawdown_pct:.0%}, score={score:.2f}"

    def _explain_volatility(self, sigma: float, score: float) -> str:
        regime = "low" if sigma < 0.15 else "normal" if sigma < 0.30 else "high" if sigma < 0.50 else "crisis"
        return f"Ann. vol={sigma:.2%} ({regime} regime)"

    def _explain_correlation(self, corr: Optional[float], score: float) -> str:
        if corr is None:
            return "Correlation unknown, using neutral score"
        return f"Portfolio corr={corr:.2f}, concentration risk={'high' if score > 0.7 else 'moderate' if score > 0.4 else 'low'}"

    def _explain_liquidity(self, liq: Optional[float], score: float) -> str:
        if liq is None:
            return "Liquidity unknown, using neutral score"
        return f"Liquidity={liq:.2f}, risk={'high' if score > 0.7 else 'moderate' if score > 0.4 else 'low'}"

    def _explain_regime(self, regime: int, score: float) -> str:
        names = ["calm", "normal", "volatile", "crisis"]
        return f"Detected regime: {names[min(regime, 3)]} (score={score:.2f})"
