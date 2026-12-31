# Forex Trading System with Machine Learning

A progressive Python-based Forex trading research and execution system covering data collection, technical indicators, Dual-Regime strategy development (Trend + Mean-Reversion), multi-pair backtesting, Machine Learning regime filtering, real-time notifications, and MetaTrader 5 (MT5) demo/paper execution.

## Features

- Historical data collection (`yfinance` daily & 1-hour feeds)
- Technical indicator calculation (EMA, RSI, ATR, ADX, Bollinger Bands)
- Shared Dual-Regime 4H strategy module ([strategy.py](strategy.py))
- Backtesting engines with ATR Stop-Loss, Take-Profit, and realistic spreads
- Multi-pair 4H portfolio simulation with position & daily-loss caps
- Grid search parameter optimization & Mean-Reversion filter experiments
- Live paper trading (`--loop`) with persistent state & Telegram/Discord alerts
- MetaTrader 5 (MT5) demo bridge with spread, `trade_stops_level`, and closed-deal sync
- Machine Learning market regime filter (`scikit-learn`)

## Project Structure

| File | Description |
|------|-------------|
| `strategy.py` | Shared Dual-Regime 4H indicators, signal rules, and ATR SL/TP sizing |
| `01_get_data.py` | Fetch historical price data |
| `02_indicators.py` | Calculate technical indicators |
| `03_strategy.py` | Initial EMA crossover strategy script |
| `04_backtest.py` | Basic backtesting engine |
| `05_sl_tp_backtest.py` | Backtest with ATR Stop-Loss & Take-Profit |
| `06_long_short_trend.py` | Two-way Long & Short trend strategy with 200 EMA filter |
| `07_multipair_portfolio.py` | Multi-currency daily portfolio simulation |
| `08_optimize_grid_search.py` | Parameter optimization using grid search |
| `09_live_paper_trader.py` | Live 3-pair 4H Dual-Regime engine (Yahoo paper & MT5 demo modes) |
| `10_intraday_1h_backtest.py` | 1-hour timeframe backtesting |
| `11_notifier.py` | Telegram & Discord trade/error notification dispatcher |
| `12_mt5_bridge.py` | MetaTrader 5 broker connector & order-constraint validator |
| `13_ml_regime_filter.py` | Machine Learning market regime filter |
| `14_adx_and_4h_comparison.py` | ADX filter and 1H vs. 4H timeframe analysis |
| `15_dual_regime_backtest.py` | Single-pair 4H Dual-Regime backtest (uses `strategy.py`) |
| `16_multipair_4h_backtest.py` | Multi-pair 4H Dual-Regime portfolio backtest |
| `17_mr_filter_experiment.py` | Pair-selection and Mean-Reversion filter comparison |

## Getting Started

1. Install required packages:
   ```bash
   pip install pandas numpy yfinance ta matplotlib scikit-learn MetaTrader5
   ```
2. *(Optional)* Copy `.env.example` to `.env` and add your Discord webhook or Telegram bot credentials for alerts.
3. Run paper trading or backtests:
   ```bash
   python 09_live_paper_trader.py            # Single Yahoo 3-pair paper check
   python 09_live_paper_trader.py --loop     # Continuous 5m Yahoo paper loop
   python 09_live_paper_trader.py --mt5 --loop  # Continuous MT5 demo loop (requires MT5 open)
   ```
