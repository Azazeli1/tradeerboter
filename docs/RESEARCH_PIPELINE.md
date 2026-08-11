# Research Pipeline

## Structure

```
COURSE FOREX STRATEGY
        ↓
FOREX MACHINE RULES          ← src/strategy/forex_rules.py
        ↓
FOREX BASELINE               ← backtest without crypto filters
        ↓
CRYPTO MARKET TRANSLATION    ← funding, BTC regime, volatility
        ↓
BYBIT DATA                   ← target exchange (OKX proxy in restricted regions)
        ↓
CRYPTO BASELINE              ← src/strategy/crypto_adapted.py
        ↓
ANALYSIS BY SYMBOL           ← reports/*_per_symbol.csv
        ↓
BTC / ETH CONTEXT RESEARCH   ← BTC EMA50 regime filter
        ↓
MARKET REGIME RESEARCH       ← volatility percentile filter
        ↓
FILTER / FEATURE RESEARCH    ← asset suitability score
        ↓
CRYPTO OPTIMIZED             ← (next iteration: parameter search on IS only)
        ↓
OUT-OF-SAMPLE                ← validation/oos.py
        ↓
WALK-FORWARD                 ← validation/walk_forward.py
        ↓
MONTE CARLO                  ← validation/monte_carlo.py
        ↓
PAPER TRADING                ← (not implemented — requires live feed)
        ↓
SHADOW TRADING               ← (not implemented)
        ↓
CHAMPION                     ← (not implemented)
        ↓
LIVE BYBIT BOT               ← (not implemented)
```

## Universe Selection Policy

**Critical:** Universe is selected on `selection_date` using ONLY:

- 24h quote volume (liquidity)
- Bid-ask spread
- History availability (min days of data)
- Composite liquidity score

**Never** filter symbols by backtest profitability. This avoids survivorship / selection overfitting.

## Running

```bash
pip install -r requirements.txt
python scripts/run_research.py
```

Reports are written to `reports/`.

## Configuration

Edit `config/research.yaml` for timeframes, universe criteria, strategy parameters, and validation windows.

## Data Sources

- **Production target:** Bybit USDT Perpetual (`exchange.target: bybit`)
- **Current data proxy:** OKX swap (when Bybit API is geo-blocked)
- Cached OHLCV: `data/cache/*.parquet`

## Key Findings (Initial Run)

| Metric | Forex Baseline IS | Crypto Adapted IS | Crypto OOS |
|--------|-------------------|-------------------|------------|
| Trades | 826 | 669 | 319 |
| Win Rate | 33.78% | 34.08% | 33.86% |
| Profit Factor | 0.957 | 0.971 | 0.962 |
| Net PnL | -24.31% | -13.12% | -8.30% |

Crypto filters (BTC regime, volatility) reduced drawdown (-57.85% → -44.42% IS) but strategy remains unprofitable on this universe/period. Further optimization must happen on IS only, then validate OOS.

## Next Steps

1. Add funding rate data from Bybit API
2. ETH context filter (parallel to BTC)
3. Time-of-day / session analysis for crypto
4. Regime classification (trending vs ranging)
5. Paper trading connector for Bybit
