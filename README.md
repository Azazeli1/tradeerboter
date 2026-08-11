# tradeerboter

Исследовательская платформа для адаптации системной Forex-стратегии под **Bybit Altcoin Perpetual Futures**.

## Цель

Не портировать Forex-бота на крипту, а статистически выяснить:
- что из Forex-логики работает на альткоинах;
- что нужно изменить;
- какие монеты подходят (по объективным критериям, не по backtest);
- в каких market regimes есть edge.

## Быстрый старт

```bash
pip install -r requirements.txt
python scripts/run_research.py
```

Отчёты: `reports/`

## Структура

```
config/research.yaml     # параметры исследования
src/
  data/                # загрузка данных, universe selection
  strategy/            # forex baseline → crypto adaptation
  backtest/            # симуляция сделок
  analysis/            # метрики, suitability score
  validation/          # OOS, walk-forward, Monte Carlo
scripts/run_research.py
docs/
  RESEARCH_PIPELINE.md
  BLOGGER_ANALYSIS.md
```

## Метрики по каждой монете

| Metric | Description |
|--------|-------------|
| Symbol | Торговая пара |
| Trades | Количество сделок |
| Wins / Losses | Выигрыши / проигрыши |
| WR | Win Rate % |
| Profit Factor | Gross profit / gross loss |
| Expectancy | Средний PnL на сделку |
| Average R | Средний R-multiple |
| Max DD | Максимальная просадка |
| Average Slippage | Средний slippage (bps) |
| Average Trade Duration | Средняя длительность (часы) |

## Universe Selection

Символы выбираются **до** бэктеста по:
- ликвидности (24h volume);
- спреду;
- доступности истории.

**Не** по исторической прибыльности стратегии.

## Данные

- Target: Bybit USDT Perpetual
- Proxy (если Bybit заблокирован): OKX swap через CCXT
- Кэш: `data/cache/`

## Документация

- [Research Pipeline](docs/RESEARCH_PIPELINE.md)
- [Анализ блогера Investcoin](docs/BLOGGER_ANALYSIS.md)
