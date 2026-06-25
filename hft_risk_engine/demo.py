"""
HFT Risk Reduction Engine - Demonstration
=========================================

Demonstrates the full pipeline:
1. Monte Carlo performance benchmark (millions of sims in fractions of a second)
2. Real-time risk reasoning on a single decision
3. Full backtest with comparison vs buy-and-hold

Run: python -m hft_risk_engine.demo
   or: python demo.py
"""

import time
import numpy as np

from hft_risk_engine import (
    MonteCarloEngine,
    RiskReasoningEngine,
    Backtester,
    EngineConfig,
)
from hft_risk_engine.backtester import generate_synthetic_prices
from hft_risk_engine.signals import SignalGenerator


def section(title: str) -> None:
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


def benchmark_monte_carlo() -> None:
    """Benchmark MC engine throughput across simulation sizes."""
    section("1. MONTE CARLO PERFORMANCE BENCHMARK")

    config = EngineConfig()
    engine = MonteCarloEngine(config)

    print("\nWarming up Numba JIT compilation...")
    engine.warmup()
    print("Warmup complete.\n")

    sim_counts = [100_000, 1_000_000, 10_000_000]

    print(f"{'Simulations':>14} | {'Model':>16} | {'Time':>10} | {'Throughput':>18}")
    print("-" * 68)

    for n_sims in sim_counts:
        for model in ["gbm", "jump_diffusion"]:
            result = engine.simulate(
                s0=100.0,
                model_type=model,
                n_simulations=n_sims,
            )
            throughput = result.simulations_per_second
            print(
                f"{n_sims:>14,} | {model:>16} | {result.elapsed_ms:>8.1f}ms | "
                f"{throughput:>13,.0f}/s"
            )

    # Demonstrate full path simulation
    print("\nFull-path simulation (1M paths x 252 steps):")
    result = engine.simulate(
        s0=100.0, model_type="gbm", n_simulations=1_000_000,
        n_steps=252, full_paths=True,
    )
    print(f"  Generated {result.paths.shape[0]:,} paths in {result.elapsed_ms:.1f}ms")
    print(f"  Memory: {result.paths.nbytes / 1e9:.2f} GB")


def demo_risk_reasoning() -> None:
    """Demonstrate single-decision risk reasoning."""
    section("2. REAL-TIME RISK REASONING")

    config = EngineConfig()
    engine = RiskReasoningEngine(config)

    # Simulate a stressed market scenario
    rng = np.random.default_rng(7)
    calm_returns = rng.normal(0.0005, 0.008, 40)
    stressed_returns = rng.normal(-0.015, 0.030, 20)
    historical = np.concatenate([calm_returns, stressed_returns])

    print("\nScenario: Market showing elevated volatility and negative drift")
    print(f"Recent 20-day vol: {np.std(stressed_returns) * np.sqrt(252):.1%} annualized")

    start = time.perf_counter()
    decision = engine.assess_risk(
        current_price=98.5,
        historical_returns=historical,
        model_type="jump_diffusion",
        n_simulations=1_000_000,
        portfolio_correlation=0.78,
        liquidity_score=0.45,
        current_drawdown=0.032,
    )
    elapsed = (time.perf_counter() - start) * 1000

    print(f"\nTotal decision latency: {elapsed:.1f}ms\n")
    print(decision.summary())


def demo_signals() -> None:
    """Demonstrate microstructure signal generation."""
    section("3. MARKET MICROSTRUCTURE SIGNALS")

    gen = SignalGenerator()
    rng = np.random.default_rng(11)

    # Normal then volatility spike
    returns = np.concatenate([
        rng.normal(0.0002, 0.008, 30),
        rng.normal(-0.01, 0.04, 5),  # Spike
    ])
    volumes = np.concatenate([
        rng.normal(1e6, 1e5, 30),
        rng.normal(5e6, 5e5, 5),  # Volume surge
    ])

    signals = gen.evaluate(returns, volumes=volumes)
    print()
    for s in signals:
        status = "🔴 TRIGGERED" if s.triggered else "🟢 normal"
        print(f"  {s.name:24} value={s.value:6.2f} threshold={s.threshold:5.2f}  {status} [{s.urgency}]")

    print(f"\n  Reassessment needed: {gen.should_reassess(signals)}")
    print(f"  Max urgency: {gen.max_urgency(signals)}")


def demo_backtest() -> None:
    """Run full backtest with crash scenario."""
    section("4. BACKTEST: RISK-MANAGED vs BUY-AND-HOLD")

    config = EngineConfig()
    backtester = Backtester(config)

    print("\nGenerating 504 days of synthetic prices (with crash scenarios)...")
    prices = generate_synthetic_prices(n_days=504, include_crash=True, seed=42)
    print(f"Price range: ${prices.min():.2f} - ${prices.max():.2f}")
    print(f"Start: ${prices[0]:.2f}, End: ${prices[-1]:.2f}")

    print("\nRunning backtest (this evaluates risk at each rebalance point)...")
    start = time.perf_counter()
    results = backtester.compare_with_buy_and_hold(
        prices,
        lookback_window=60,
        rebalance_frequency=5,
        model_type="jump_diffusion",
        n_simulations=50_000,
    )
    elapsed = time.perf_counter() - start

    rm = results["risk_managed"]
    bah = results["buy_and_hold"]

    print(f"\nBacktest completed in {elapsed:.2f}s "
          f"({len(rm.risk_decisions)} risk decisions evaluated)\n")

    print(f"{'Metric':<22} | {'Risk-Managed':>14} | {'Buy & Hold':>14}")
    print("-" * 56)
    print(f"{'Total Return':<22} | {rm.total_return:>13.2%} | {bah.total_return:>13.2%}")
    print(f"{'Annualized Return':<22} | {rm.annualized_return:>13.2%} | {bah.annualized_return:>13.2%}")
    print(f"{'Max Drawdown':<22} | {rm.max_drawdown:>13.2%} | {bah.max_drawdown:>13.2%}")
    print(f"{'Sharpe Ratio':<22} | {rm.sharpe_ratio:>14.2f} | {bah.sharpe_ratio:>14.2f}")
    print(f"{'Sortino Ratio':<22} | {rm.sortino_ratio:>14.2f} | {bah.sortino_ratio:>14.2f}")
    print(f"{'Calmar Ratio':<22} | {rm.calmar_ratio:>14.2f} | {bah.calmar_ratio:>14.2f}")
    print(f"{'Number of Trades':<22} | {rm.n_trades:>14} | {bah.n_trades:>14}")
    print(f"{'Total Costs':<22} | ${rm.total_costs:>12,.0f} | ${bah.total_costs:>12,.0f}")

    dd_reduction = (bah.max_drawdown - rm.max_drawdown) / bah.max_drawdown if bah.max_drawdown > 0 else 0
    print(f"\n  ✓ Drawdown reduced by {dd_reduction:.1%} vs buy-and-hold")
    if rm.sharpe_ratio > bah.sharpe_ratio:
        print(f"  ✓ Risk-adjusted return (Sharpe) improved")


def main() -> None:
    print("\n" + "█" * 64)
    print("█" + " " * 62 + "█")
    print("█" + "  HFT RISK REDUCTION ENGINE".ljust(62) + "█")
    print("█" + "  Monte Carlo + Reasoning + Backtesting".ljust(62) + "█")
    print("█" + " " * 62 + "█")
    print("█" * 64)

    benchmark_monte_carlo()
    demo_risk_reasoning()
    demo_signals()
    demo_backtest()

    print("\n" + "=" * 64)
    print("  Demo complete. The engine reduces risk using reasoning,")
    print("  backtests, and millions of Monte Carlo simulations")
    print("  in fractions of a second.")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
