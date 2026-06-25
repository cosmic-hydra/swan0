# HFT Risk Reduction Engine

A high-performance risk-reduction engine for high-frequency trading that combines
**multi-factor reasoning**, **backtesting**, and **millions of Monte Carlo
simulations in fractions of a second**.

The engine answers one question on every tick: *given current market conditions
and what could happen next, how much risk should I be taking right now?* It runs
millions of forward simulations, scores risk across six dimensions, and emits a
concrete position-sizing action with a full reasoning trail — fast enough for the
hot path.

---

## Why it's fast

All simulation kernels are **vectorized NumPy** with **Numba JIT + parallel**
compilation. Terminal-value simulation stores no intermediate paths, so a million
scenarios is a handful of array ops.

Measured on an Apple-silicon laptop (single process):

| Simulations | Model           | Time     | Throughput        |
|------------:|-----------------|---------:|-------------------|
| 1,000,000   | GBM             | ~9 ms    | ~113,000,000 / s  |
| 10,000,000  | GBM             | ~98 ms   | ~102,000,000 / s  |
| 1,000,000   | Jump-Diffusion  | ~160 ms  | ~6,200,000 / s    |
| 10,000,000  | Jump-Diffusion  | ~1.8 s   | ~5,600,000 / s    |

A complete **risk decision backed by 1,000,000 simulations runs in ~125 ms**,
including calibration, simulation, metric computation, and reasoning.

---

## Architecture

```
                        ┌─────────────────────────────┐
   market data ───────► │   RiskReasoningEngine       │
   (returns, price,     │   (orchestrator)            │
    correlation,        └──────────────┬──────────────┘
    liquidity)                         │
                 ┌────────────────────┼────────────────────┐
                 ▼                    ▼                    ▼
        ┌────────────────┐  ┌──────────────────┐  ┌────────────────┐
        │ MonteCarlo     │  │ RiskMetrics      │  │ Signal         │
        │ Engine         │  │ (VaR, CVaR,      │  │ Generator      │
        │ • GBM          │  │  drawdown,       │  │ (vol breakout, │
        │ • Jump-Diff.   │  │  Sharpe/Sortino) │  │  volume spike, │
        │ • Regime-Switch│  │                  │  │  spread widen) │
        └────────────────┘  └──────────────────┘  └────────────────┘
                 │
                 ▼
        weighted multi-factor scoring ──► RiskDecision
        (action + position multiplier + confidence + reasoning chain)
                 │
                 ▼
        ┌────────────────┐
        │ Backtester     │  validates decisions vs buy-and-hold
        └────────────────┘
```

### Components

| Module | Responsibility |
|--------|----------------|
| `monte_carlo.py` | Vectorized simulation engine; terminal-only and full-path modes; correlated multi-asset portfolios via Cholesky. |
| `models/gbm.py` | Geometric Brownian Motion (fastest baseline). |
| `models/jump_diffusion.py` | Merton jump-diffusion — fat tails / flash-crash risk. |
| `models/regime.py` | Markov regime-switching (calm → normal → volatile → crisis). |
| `risk_metrics.py` | VaR, CVaR/Expected Shortfall, max drawdown, Sharpe, Sortino, tail ratio, skew/kurtosis. |
| `risk_reasoning.py` | Six-factor weighted reasoning → action, confidence, and explanation. |
| `signals.py` | Microstructure early-warning signals that trigger reassessment. |
| `backtester.py` | Event-driven backtester with costs, slippage, leverage caps. |
| `config.py` | All tunables (thresholds, weights, horizon, costs). |

---

## The reasoning model

On each decision the engine scores six risk factors in `[0, 1]` and combines them
with configurable weights:

| Factor | Default weight | What it captures |
|--------|---------------:|------------------|
| VaR / CVaR | 0.25 | Tail loss over the holding-period horizon |
| Drawdown | 0.20 | Current + simulated future drawdown |
| Volatility regime | 0.20 | Calibrated annualized vol vs regime bands |
| Correlation | 0.15 | Concentration / diversification breakdown |
| Liquidity | 0.10 | Ability to exit without impact |
| Market regime | 0.10 | Detected Markov regime (calm…crisis) |

The composite score maps to an action and a position multiplier:

| Composite score | Action | Position multiplier |
|----------------:|--------|--------------------:|
| ≥ 0.85 | `REDUCE_AGGRESSIVE` | 0.30× |
| ≥ 0.70 | `REDUCE_MODERATE`   | 0.50× |
| ≥ 0.55 | `REDUCE_LIGHT`      | 0.80× |
| ≥ 0.35 | `HOLD`              | 1.00× |
| ≥ 0.20 | `INCREASE_LIGHT`    | 1.15× |
| < 0.20 | `INCREASE_MODERATE` | 1.30× |

Every decision returns a `reasoning_chain` and per-factor explanations, so the
output is fully auditable rather than a black box.

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.9+, NumPy, Numba, SciPy, pandas.

## Run the demo

```bash
python demo.py
```

The demo runs four sections: a Monte Carlo benchmark, a live risk decision, the
microstructure signals, and a backtest comparing the risk-managed strategy to
buy-and-hold on a synthetic series that contains a crash.

## Run the tests

```bash
python -m pytest tests/ -v
```

28 tests validate Monte Carlo accuracy against closed-form GBM moments,
risk-metric correctness, reasoning behavior, and that the backtester actually
reduces drawdown.

---

## Usage

### One risk decision

```python
import numpy as np
from hft_risk_engine import RiskReasoningEngine, EngineConfig

engine = RiskReasoningEngine(EngineConfig())

decision = engine.assess_risk(
    current_price=98.5,
    historical_returns=recent_returns,   # 1-D array of recent log returns
    model_type="jump_diffusion",
    n_simulations=1_000_000,
    portfolio_correlation=0.78,
    liquidity_score=0.45,                 # 0 = illiquid, 1 = deep
    current_drawdown=0.032,
)

print(decision.action)                    # RiskAction.REDUCE_AGGRESSIVE
print(decision.position_adjustment)       # 0.30  -> cut position to 30%
print(decision.summary())                 # full factor + reasoning breakdown
```

### Raw Monte Carlo

```python
from hft_risk_engine import MonteCarloEngine, EngineConfig

mc = MonteCarloEngine(EngineConfig())
mc.warmup()                               # one-time JIT compile

result = mc.simulate(s0=100.0, model_type="gbm", n_simulations=10_000_000)
print(result.elapsed_ms, result.simulations_per_second)
print(result.pct_returns.mean())
```

### Backtest vs buy-and-hold

```python
from hft_risk_engine import Backtester, EngineConfig
from hft_risk_engine.backtester import generate_synthetic_prices

prices = generate_synthetic_prices(n_days=504, include_crash=True)
results = Backtester(EngineConfig()).compare_with_buy_and_hold(prices)

print(results["risk_managed"].summary())
print(results["buy_and_hold"].summary())
```

Representative result on the crash scenario:

| Metric | Risk-Managed | Buy & Hold |
|--------|-------------:|-----------:|
| Total Return | **+2.6%** | −29.2% |
| Max Drawdown | **5.3%** | 40.1% |
| Sharpe | −0.64 | −0.92 |

> The risk engine cuts max drawdown by **~87%** while staying net positive
> through a crash that costs buy-and-hold nearly a third of capital.

---

## Configuration

Everything is tunable through `EngineConfig` (see `config.py`): simulation counts,
the risk-assessment horizon, VaR/CVaR/drawdown thresholds, reasoning weights,
volatility regime bands, transaction costs, slippage, and leverage caps.

```python
from hft_risk_engine import EngineConfig

cfg = EngineConfig(
    n_simulations=1_000_000,
    risk_horizon_steps=5,        # holding period for VaR/CVaR
    max_cvar_pct=0.03,
    max_drawdown_pct=0.05,
    transaction_cost_bps=0.5,
    max_leverage=2.0,
)
```

---

## Notes & limitations

- Models are illustrative and calibrated from recent returns; production use
  should plug in venue-specific calibration and live market data feeds.
- The backtester is event-driven at bar granularity; it is meant to *validate the
  risk logic*, not to model full L2 order-book execution.
- Synthetic data is provided for reproducible demos and tests. Swap in real price
  series via the same array interface.