# Forex Trading System with Machine Learning

A progressive Python-based Forex trading research system that includes data collection, technical indicators, strategy development, backtesting, portfolio management, and Machine Learning regime filtering.

## Features

- Historical data collection
- Technical indicator calculation
- Multiple trading strategies
- Backtesting engine with Stop Loss & Take Profit
- Multi-pair portfolio simulation
- Grid search parameter optimization
- Live paper trading
- MetaTrader 5 (MT5) bridge
- Machine Learning Regime Filter
- Dual regime backtesting

## Project Structure

| File | Description |
|------|-------------|
| `01_get_data.py` | Fetch historical price data |
| `02_indicators.py` | Calculate technical indicators |
| `03_strategy.py` | Core trading strategy logic |
| `04_backtest.py` | Basic backtesting engine |
| `05_sl_tp_backtest.py` | Backtest with Stop Loss & Take Profit |
| `06_long_short_trend.py` | Long & Short trend strategies |
| `07_multipair_portfolio.py` | Multi-currency portfolio simulation |
| `08_optimize_grid_search.py` | Parameter optimization using grid search |
| `09_live_paper_trader.py` | Paper trading (simulated live) |
| `10_intraday_1h_backtest.py` | 1-hour timeframe backtesting |
| `11_notifier.py` | Trade notification system |
| `12_mt5_bridge.py` | MetaTrader 5 integration |
| `13_ml_regime_filter.py` | Machine Learning market regime filter |
| `14_adx_and_4h_comparison.py` | ADX filter and higher timeframe analysis |
| `15_dual_regime_backtest.py` | Combined regime-based backtesting |

## Getting Started

1. Clone the repository
2. Install required packages:
   ```bash
   pip install pandas numpy ta scikit-learn MetaTrader5 python-dotenv