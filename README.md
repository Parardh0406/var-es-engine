# Value-at-Risk & Expected Shortfall Engine — Nifty 50 Portfolio

Measures and backtests the 1-day tail risk of an equal-weighted portfolio of 10 Nifty 50 stocks using three VaR models, and checks which ones fail during market crashes.

## Key questions
- How different are Historical, Parametric (Normal) and Monte Carlo (Student-t) VaR for Indian equities?
- Does the normal-distribution assumption underestimate tail risk?
- Do the models pass a formal backtest (Kupiec POF test)?
- How did the portfolio behave in the COVID crash, demonetisation and the 2022 sell-off?

## Methods
| Step | What it does |
|---|---|
| VaR & ES | Historical simulation, variance-covariance (normal), Monte Carlo with a fitted Student-t |
| Backtest | Rolling 250-day VaR forecasts, breaches counted and tested with Kupiec's likelihood-ratio test |
| Stress test | Cumulative return, worst day and max drawdown over crisis windows |

## Results (Jan 2015 – Nov 2026, ~2,900 trading days)

**1. Returns are strongly fat-tailed.** Excess kurtosis is 14.9, compared with 0 for a normal distribution.

**2. The normal model understates tail risk, and the gap is largest for Expected Shortfall.**

| 1-day, 99% | VaR | ES |
|---|---|---|
| Historical | 2.48% | 3.99% |
| Parametric (Normal) | 2.30% | 2.64% |
| Monte Carlo (Student-t) | 2.49% | 3.40% |

At 99%, the normal model's ES is about **34% lower** than the historical ES. The Student-t model closes much of that gap.

![VaR levels](results/var_levels.png)

**3. Every model passes at 95% but fails at 99%** (Kupiec POF test, rolling 250-day window, 2,688 forecasts)

| Model | Confidence | Expected breaches | Actual | p-value | Result |
|---|---|---|---|---|---|
| Historical | 95% | 134.4 | 148 | 0.236 | Accept |
| Historical | 99% | 26.9 | 38 | 0.042 | **Reject** |
| Parametric | 95% | 134.4 | 123 | 0.306 | Accept |
| Parametric | 99% | 26.9 | 44 | 0.002 | **Reject** |

![Backtest](results/backtest.png)

Breaches cluster in March 2020. Afterwards the historical VaR stays inflated for a full year (the "ghost effect" of a fixed window), which shows why volatility-scaled models such as EWMA and GARCH are needed.

**4. Stress tests**

| Period | Cumulative return | Worst day | Max drawdown |
|---|---|---|---|
| COVID crash (Feb–Apr 2020) | −21.7% | −12.3% | −34.3% |
| Demonetisation (Nov–Dec 2016) | −2.4% | −2.3% | −5.7% |
| 2022 rate-hike sell-off (H1 2022) | −2.5% | −4.5% | −12.8% |

The worst day of the COVID crash was about **5× the 99% VaR**.

## Project structure
```
var-es-engine/
├── notebooks/var_analysis.ipynb   # full analysis, run top to bottom
├── src/var_models.py              # VaR, ES, backtesting & stress-test functions
├── results/                       # charts saved by the notebook
├── data/                          # downloaded prices (not committed)
└── requirements.txt
```

## How to run
```
pip install -r requirements.txt
python -m notebook
```
Open `notebooks/var_analysis.ipynb` and choose **Run → Run All Cells**.

## Limitations & next steps
- Equal weights and a fixed 250-day window
- Next: EWMA / GARCH volatility-scaled VaR, Christoffersen independence test, multi-day horizons

## Data
Daily adjusted closing prices from Yahoo Finance via `yfinance`.
