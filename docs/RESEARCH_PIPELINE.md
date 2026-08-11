# Research Pipeline

## Structure

```
COURSE FOREX STRATEGY
        ↓
FOREX MACHINE RULES          ← src/strategy/forex_rules.py
        ↓
FOREX BASELINE               ← backtest without crypto filters
        ↓
CRYPTO MARKET TRANSLATION    ← funding, BTC/ETH regime, volatility
        ↓
BYBIT DATA                   ← auto-fallback to OKX when geo-blocked
        ↓
CRYPTO BASELINE              ← src/strategy/crypto_adapted.py
        ↓
ANALYSIS BY SYMBOL           ← reports/*_per_symbol.csv
        ↓
BTC / ETH CONTEXT RESEARCH   ← daily EMA50 regime filters
        ↓
MARKET REGIME RESEARCH       ← ADX trending vs ranging
        ↓
FILTER / FEATURE RESEARCH    ← asset suitability + session analysis
        ↓
CRYPTO OPTIMIZED             ← scripts/run_optimization.py (IS only)
        ↓
OUT-OF-SAMPLE                ← validation/oos.py
        ↓
WALK-FORWARD                 ← validation/walk_forward.py
        ↓
MONTE CARLO                  ← validation/monte_carlo.py
        ↓
PAPER TRADING                ← scripts/run_paper.py
        ↓
AI AGENT                     ← scripts/run_agent.py
        ↓
LIVE BYBIT BOT               ← (future — requires API keys)
```

## Commands

```bash
python scripts/run_research.py       # 12-stage pipeline
python scripts/run_optimization.py   # IS grid search → OOS gate
python scripts/run_paper.py --once   # paper trading cycle
python scripts/run_agent.py auto     # autonomous research + analysis
```

## AI Agent

Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` for LLM-powered analysis.
Without keys, rule-based analyst uses report JSON.

Agent tools: `run_research`, `run_optimization`, `load_reports`, `run_paper_cycle`, `update_config`.

## Universe Selection Policy

Universe selected on `selection_date` using ONLY liquidity, spread, history.
**Never** filter by backtest profitability.

## Implemented Features

- ✅ Bybit data with OKX fallback (`src/data/bybit.py`)
- ✅ Historical funding rates (`src/data/funding.py`)
- ✅ BTC + ETH regime filters
- ✅ ADX regime classification (`src/analysis/regime.py`)
- ✅ UTC session analysis (`src/analysis/time_of_day.py`)
- ✅ IS-only parameter optimization (`src/validation/optimizer.py`)
- ✅ Paper trading (`src/live/paper_trader.py`)
- ✅ AI research agent (`src/agent/`)

## Latest Results (with all filters)

| Metric | Value |
|--------|-------|
| Trades | 515 |
| Win Rate | 34.0% |
| Profit Factor | 0.97 |
| Return | -10.1% |
| Max DD | -35.9% |

**Regime insight:** trending expectancy +4.23 USD vs ranging -8.63 USD → `trade_trending_only: true` validated.

**Session insight:** US session best (expectancy +7.43), Europe worst (-11.92).
