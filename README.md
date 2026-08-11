# tradeerboter

Исследовательская платформа + **AI-агент** для адаптации системной Forex-стратегии под **Bybit Altcoin Perpetual Futures**.

## Возможности

| Модуль | Описание |
|--------|----------|
| Universe Selection | Объективный отбор монет (ликвидность, спред, история) |
| Forex Baseline | EMA trend-pullback + ATR stops |
| Crypto Filters | BTC/ETH regime, funding rate, ADX regime, volatility |
| Regime Analysis | Trending vs ranging breakdown |
| Session Analysis | Time-of-day (UTC) performance |
| Optimization | Grid search на IS → валидация OOS |
| Paper Trading | Симуляция live execution |
| **AI Agent** | Анализ отчётов, автоматический цикл исследования |

## Быстрый старт

```bash
pip install -r requirements.txt

# Полный пайплайн (12 этапов)
python scripts/run_research.py

# Оптимизация параметров (IS only)
python scripts/run_optimization.py

# Paper trading (один цикл)
python scripts/run_paper.py --once

# AI-агент
python scripts/run_agent.py analyze
python scripts/run_agent.py auto      # полный автономный цикл
python scripts/run_agent.py chat -m "Какие сессии лучше для торговли?"
```

## AI-агент

Агент (`src/agent/`) умеет:

- Запускать research pipeline и optimization
- Читать отчёты и генерировать research brief
- Управлять paper trading
- Предлагать изменения конфига (без cherry-picking монет)

**LLM режим:** установите `OPENAI_API_KEY` или `ANTHROPIC_API_KEY` для полноценного AI-анализа.

Без API-ключа работает rule-based аналитик на основе отчётов.

```bash
export OPENAI_API_KEY=sk-...
python scripts/run_agent.py auto
```

## Структура

```
config/research.yaml
scripts/
  run_research.py      # 12-этапный пайплайн
  run_optimization.py  # IS grid search
  run_paper.py         # paper trading
  run_agent.py         # AI agent CLI
src/
  agent/               # AI research agent
  data/                # Bybit/OKX data, funding rates
  strategy/            # forex + crypto rules
  backtest/            # engine
  analysis/            # metrics, regime, sessions
  validation/          # OOS, walk-forward, MC, optimizer
  live/                # paper trader
  pipeline/            # shared runner
reports/               # CSV + JSON outputs
data/
  cache/               # OHLCV + funding cache
  paper/               # paper account state
  agent/               # agent memory
```

## Данные

- **Target:** Bybit USDT Perpetual (auto-fallback на OKX)
- **Funding rates:** исторические через CCXT
- **BTC + ETH context:** daily EMA50 regime filters

## Документация

- [Research Pipeline](docs/RESEARCH_PIPELINE.md)
- [Анализ блогера Investcoin](docs/BLOGGER_ANALYSIS.md)
