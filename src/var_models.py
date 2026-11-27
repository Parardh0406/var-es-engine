"""
Value-at-Risk (VaR) and Expected Shortfall (ES) models + backtesting.

All functions work on a pandas Series of daily portfolio returns
(e.g. 0.012 = +1.2%). VaR and ES are returned as POSITIVE numbers
representing losses (e.g. 0.025 = a 2.5% loss).
"""

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_prices(tickers, start="2019-01-01", end=None):
    """Download daily closing prices from Yahoo Finance."""
    import yfinance as yf

    prices = yf.download(tickers, start=start, end=end,
                         auto_adjust=True, progress=False)["Close"]

    # Retry any ticker that failed (e.g. a network timeout)
    for t in [t for t in tickers if t not in prices or prices[t].isna().all()]:
        print(f"Retrying {t} ...")
        retry = yf.download(t, start=start, end=end,
                            auto_adjust=True, progress=False)["Close"]
        if not retry.empty:
            prices[t] = retry.squeeze()

    missing = [t for t in tickers if t not in prices or prices[t].isna().all()]
    if missing:
        print(f"WARNING: no data for {missing} - they are excluded. Re-run to try again.")
        prices = prices.drop(columns=missing, errors="ignore")

    return prices.dropna(how="all").ffill().dropna()


def portfolio_returns(prices, weights=None):
    """Daily returns of a portfolio (equal-weighted by default)."""
    rets = prices.pct_change().dropna()
    if weights is None:
        weights = np.repeat(1 / rets.shape[1], rets.shape[1])
    weights = np.asarray(weights) / np.sum(weights)
    return rets @ weights


# ----------------------------------------------------------------------
# VaR / ES models
# ----------------------------------------------------------------------
def historical_var_es(returns, alpha=0.95):
    """Historical simulation: read losses straight off past returns."""
    r = np.asarray(returns)
    var = -np.percentile(r, 100 * (1 - alpha))
    es = -r[r <= -var].mean()
    return var, es


def parametric_var_es(returns, alpha=0.95):
    """Variance-covariance (normal) approach."""
    mu, sigma = np.mean(returns), np.std(returns, ddof=1)
    z = stats.norm.ppf(1 - alpha)
    var = -(mu + z * sigma)
    es = -(mu - sigma * stats.norm.pdf(z) / (1 - alpha))
    return var, es


def monte_carlo_var_es(returns, alpha=0.95, n_sims=100_000, dist="t", seed=42):
    """Monte Carlo simulation using a fitted normal or Student-t distribution."""
    rng = np.random.default_rng(seed)
    if dist == "t":
        df, loc, scale = stats.t.fit(returns)
        sims = stats.t.rvs(df, loc, scale, size=n_sims, random_state=rng)
    else:
        sims = rng.normal(np.mean(returns), np.std(returns, ddof=1), n_sims)
    return historical_var_es(sims, alpha)


def compare_models(returns, alphas=(0.95, 0.99)):
    """Table of VaR and ES for every model and confidence level."""
    rows = []
    for a in alphas:
        for name, fn in [("Historical", historical_var_es),
                         ("Parametric (Normal)", parametric_var_es),
                         ("Monte Carlo (Student-t)", monte_carlo_var_es)]:
            var, es = fn(returns, a)
            rows.append({"Confidence": f"{a:.0%}", "Model": name,
                         "VaR": var, "ES": es})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Backtesting
# ----------------------------------------------------------------------
def rolling_var(returns, alpha=0.95, window=250, method="historical"):
    """Forecast each day's VaR using only the previous `window` days."""
    fn = {"historical": historical_var_es,
          "parametric": parametric_var_es}[method]
    out = {}
    for i in range(window, len(returns)):
        out[returns.index[i]] = fn(returns.iloc[i - window:i], alpha)[0]
    return pd.Series(out, name=f"VaR_{method}")


def kupiec_test(returns, var_series, alpha=0.95):
    """
    Kupiec Proportion-of-Failures (POF) test.
    H0: the observed breach rate equals the expected rate (1 - alpha).
    A p-value < 0.05 means the model is rejected.
    """
    r = returns.loc[var_series.index]
    breaches = (r < -var_series).astype(int)
    n, x = len(breaches), breaches.sum()
    p = 1 - alpha
    phat = x / n
    if x in (0, n):
        lr = -2 * n * np.log(1 - p) if x == 0 else -2 * n * np.log(p)
    else:
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p)
                   - (n - x) * np.log(1 - phat) - x * np.log(phat))
    p_value = 1 - stats.chi2.cdf(lr, df=1)
    return {"Observations": n, "Expected breaches": round(n * p, 1),
            "Actual breaches": int(x), "Breach rate": phat,
            "LR stat": lr, "p-value": p_value,
            "Result": "Reject model" if p_value < 0.05 else "Accept model"}


# ----------------------------------------------------------------------
# Stress testing
# ----------------------------------------------------------------------
def stress_period(returns, start, end):
    """Cumulative return, worst day and max drawdown over a crisis window."""
    r = returns.loc[start:end]
    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return {"Period": f"{start} to {end}", "Days": len(r),
            "Cumulative return": wealth.iloc[-1] - 1,
            "Worst day": r.min(), "Max drawdown": drawdown.min()}
