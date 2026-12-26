# Moving Average Crossover Backtester

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Vectorized-150458?logo=pandas&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)
![CI](https://github.com/adiuok/ma-crossover-backtester/actions/workflows/ci.yml/badge.svg)

A modular, vectorized quantitative backtesting engine in Python that evaluates a **20-day / 50-day Moving Average Crossover** strategy against a passive **Buy-and-Hold** benchmark, complete with strict look-ahead bias prevention, transaction cost modeling, institutional risk metrics, and publication-ready tear sheets.

---

## Key Engineering Highlights

* **Zero Look-Ahead Bias:** Signals computed from day $t$ closing prices are strictly lagged by one trading session (`Position = Signal.shift(1)`) before multiplying against day $t+1$ returns.
* **Split- & Dividend-Adjusted Caching:** Fetches adjusted OHLCV data via `yfinance`, flattens schema inconsistencies, and caches datasets locally for instant repeat runs.
* **Transaction Cost Modeling:** Penalizes every position change by configurable one-way slippage/brokerage costs in basis points (`--cost-bps`).
* **Institutional Risk Analytics:** Reports Total Return, CAGR, Annualized Volatility, Sharpe Ratio, Sortino Ratio, Maximum Drawdown, Calmar Ratio, Time in Market, and Round-Trip Win Rate.
* **Automated Test Suite & CI:** Verified with `pytest` unit tests and GitHub Actions continuous integration.

---

## Project Architecture

```text
ma-crossover-backtester/
├── main.py                    # CLI entry point
├── requirements.txt           # Project dependencies
├── src/
│   ├── data_loader.py         # Market data ingestion, normalization, and CSV caching
│   ├── indicators.py          # Simple/log returns and vectorized SMA/EMA indicators
│   ├── strategy.py            # Bias-free signal engine, backtester, and risk metrics
│   └── visualizer.py          # 3-panel Matplotlib performance tear sheet
├── tests/
│   └── test_strategy.py       # Unit tests for math accuracy and look-ahead prevention
└── outputs/
    └── IDX_NSEI_backtest.png  # Generated performance chart
```

---

## Methodology

1. **Returns:** Computes both simple daily returns $R_t = \frac{P_t - P_{t-1}}{P_{t-1}}$ for compounding equity and log returns $r_t = \ln(P_t / P_{t-1})$ for statistical analysis.
2. **Indicators:** Calculates fast ($\text{SMA}_{20}$) and slow ($\text{SMA}_{50}$) moving averages with strict `min_periods` warm-up enforcement (optional EMA support via `--ma-type ema`).
3. **Signals & Execution:**
   * **Golden Cross ($\text{SMA}_{20} > \text{SMA}_{50}$):** Enter long (`Signal = 1`).
   * **Death Cross ($\text{SMA}_{20} \le \text{SMA}_{50}$):** Exit to cash (`Signal = 0`), or go short (`-1`) if `--allow-short` is enabled.
   * **Net Strategy Return:**
     $$R^{\text{strat}}_t = \text{Position}_t \cdot R_t - |\text{Position}_t - \text{Position}_{t-1}| \cdot c$$
     where $c$ is the one-way transaction cost rate.

---

## Quickstart

### 1. Clone & Set Up Environment
```bash
git clone [https://github.com/adiuok/ma-crossover-backtester.git](https://github.com/adiuok/ma-crossover-backtester.git)
cd ma-crossover-backtester
python -m venv .venv
```

Activate the virtual environment:
* **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
* **macOS / Linux:** `source .venv/bin/activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run a Backtest
Run the default 20/50-day SMA backtest on Nifty 50 (`^NSEI`):
```bash
python main.py
```

Or test any ticker, timeframe, or cost assumption via CLI flags:
```bash
python main.py --ticker RELIANCE.NS --start 2019-01-01 --end 2026-01-01 --ma-type ema --cost-bps 15
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--ticker` | `^NSEI` | Yahoo Finance ticker symbol (`^NSEI`, `RELIANCE.NS`, `AAPL`, `SPY`) |
| `--start` | `2020-01-01` | Inclusive start date (`YYYY-MM-DD`) |
| `--end` | `2026-01-01` | Exclusive end date (`YYYY-MM-DD`) |
| `--short-window` | `20` | Fast moving average window in trading days |
| `--long-window` | `50` | Slow moving average window in trading days |
| `--ma-type` | `sma` | Moving average method (`sma` or `ema`) |
| `--capital` | `100000` | Initial portfolio value |
| `--cost-bps` | `10` | One-way transaction cost in basis points (`10` = `0.10%`) |
| `--allow-short` | `False` | Short-sell during bearish regimes instead of holding cash |
| `--show` | `False` | Open the interactive chart window after saving |

### 3. Run Automated Tests
```bash
python -m pytest -v
```

---

## Sample Output

![Backtest Tear Sheet](outputs/IDX_NSEI_backtest.png)

---

## Disclaimer

This project is built for educational and quantitative research purposes only and does not constitute financial or investment advice.