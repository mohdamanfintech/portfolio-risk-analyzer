"""Portfolio risk analyzer.

Computes return, volatility, Sharpe ratio, maximum drawdown, historical
Value at Risk and correlations from daily prices, and finds portfolio weights
by Monte Carlo simulation.

Usage:
    python portfolio_risk.py --demo
    python portfolio_risk.py --csv prices.csv --weights 0.4 0.3 0.3
"""

import argparse
import csv

import numpy as np

TRADING_DAYS = 252


def load_prices(path):
    """Read a CSV with a header row: date,TICKER1,TICKER2,...

    Returns (tickers, prices) where prices has shape (days, assets).
    """
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        tickers = header[1:]
        rows = [[float(x) for x in row[1:]] for row in reader if row]
    prices = np.array(rows, dtype=float)
    if prices.ndim != 2 or prices.shape[0] < 3:
        raise ValueError("need at least 3 rows of prices")
    return tickers, prices


def generate_demo_prices(days=756, seed=42):
    """Make SYNTHETIC prices (correlated geometric Brownian motion) for demos.

    These are random numbers, not real market data.
    """
    rng = np.random.default_rng(seed)
    tickers = ["TECH", "BANK", "PHARMA", "GOLD"]
    mu = np.array([0.14, 0.11, 0.10, 0.06]) / TRADING_DAYS
    vol = np.array([0.28, 0.22, 0.18, 0.12]) / np.sqrt(TRADING_DAYS)
    corr = np.array([
        [1.0, 0.5, 0.3, 0.0],
        [0.5, 1.0, 0.3, 0.1],
        [0.3, 0.3, 1.0, 0.1],
        [0.0, 0.1, 0.1, 1.0],
    ])
    cov = np.outer(vol, vol) * corr
    shocks = rng.multivariate_normal(mu - 0.5 * vol**2, cov, size=days)
    prices = 100 * np.exp(np.cumsum(shocks, axis=0))
    return tickers, prices


def daily_returns(prices):
    """Simple daily returns, shape (days - 1, assets)."""
    return prices[1:] / prices[:-1] - 1


def annualized_return(returns):
    """Geometric annualized return for each column."""
    growth = np.prod(1 + returns, axis=0)
    return growth ** (TRADING_DAYS / len(returns)) - 1


def annualized_volatility(returns):
    return returns.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns, risk_free=0.06):
    """Annualized Sharpe ratio. Default risk-free rate is 6% a year."""
    return (annualized_return(returns) - risk_free) / annualized_volatility(returns)


def max_drawdown(prices):
    """Largest peak-to-trough fall, as a negative fraction, for each column."""
    peaks = np.maximum.accumulate(prices, axis=0)
    return ((prices - peaks) / peaks).min(axis=0)


def historical_var(portfolio_returns, level=0.95):
    """One-day historical VaR as a positive loss fraction."""
    return -np.percentile(portfolio_returns, (1 - level) * 100)


def portfolio_returns(returns, weights):
    weights = np.asarray(weights, dtype=float)
    if len(weights) != returns.shape[1]:
        raise ValueError("number of weights must match number of assets")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must be non-negative and sum to 1")
    return returns @ weights


def monte_carlo_portfolios(returns, n=5000, risk_free=0.06, seed=0):
    """Try random weights. Returns arrays of (weights, ret, vol, sharpe)."""
    rng = np.random.default_rng(seed)
    mean_daily = returns.mean(axis=0)
    cov_daily = np.cov(returns, rowvar=False)
    weights = rng.dirichlet(np.ones(returns.shape[1]), size=n)
    ret = (weights @ mean_daily) * TRADING_DAYS
    vol = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov_daily, weights) * TRADING_DAYS)
    sharpe = (ret - risk_free) / vol
    return weights, ret, vol, sharpe


def report(tickers, prices, weights=None, risk_free=0.06):
    rets = daily_returns(prices)
    ann = annualized_return(rets)
    vol = annualized_volatility(rets)
    sharpe = sharpe_ratio(rets, risk_free)
    mdd = max_drawdown(prices)

    print(f"{'Asset':<8}{'Return':>9}{'Volatility':>12}{'Sharpe':>8}{'MaxDD':>9}")
    for i, t in enumerate(tickers):
        print(f"{t:<8}{ann[i]:>9.1%}{vol[i]:>12.1%}{sharpe[i]:>8.2f}{mdd[i]:>9.1%}")

    print("\nCorrelation matrix")
    corr = np.corrcoef(rets, rowvar=False)
    print(" " * 8 + "".join(f"{t:>8}" for t in tickers))
    for i, t in enumerate(tickers):
        print(f"{t:<8}" + "".join(f"{corr[i, j]:>8.2f}" for j in range(len(tickers))))

    if weights is None:
        weights = np.ones(len(tickers)) / len(tickers)
        label = "Equal-weight portfolio"
    else:
        label = "Your portfolio"
    port = portfolio_returns(rets, weights)
    p_ret = (np.prod(1 + port)) ** (TRADING_DAYS / len(port)) - 1
    p_vol = port.std(ddof=1) * np.sqrt(TRADING_DAYS)
    print(f"\n{label}")
    print(f"  Annual return : {p_ret:.1%}")
    print(f"  Volatility    : {p_vol:.1%}")
    print(f"  Sharpe ratio  : {(p_ret - risk_free) / p_vol:.2f}")
    print(f"  95% 1-day VaR : {historical_var(port):.2%}")

    w, r, v, s = monte_carlo_portfolios(rets, risk_free=risk_free)
    best = s.argmax()
    low = v.argmin()
    print("\nMonte Carlo search (5,000 random portfolios)")
    for name, k in (("Best Sharpe", best), ("Lowest risk", low)):
        mix = ", ".join(f"{t} {x:.0%}" for t, x in zip(tickers, w[k]))
        print(f"  {name:<12}: return {r[k]:.1%}, vol {v[k]:.1%}, Sharpe {s[k]:.2f}  [{mix}]")


def main():
    parser = argparse.ArgumentParser(description="Portfolio risk analyzer")
    parser.add_argument("--csv", help="CSV of daily prices: date,TICKER1,TICKER2,...")
    parser.add_argument("--demo", action="store_true", help="use synthetic demo prices")
    parser.add_argument("--weights", type=float, nargs="+", help="portfolio weights")
    parser.add_argument("--risk-free", type=float, default=0.06, help="annual risk-free rate")
    args = parser.parse_args()

    if args.demo:
        tickers, prices = generate_demo_prices()
        print("Using SYNTHETIC demo data (random numbers, not real prices)\n")
    elif args.csv:
        tickers, prices = load_prices(args.csv)
    else:
        parser.error("give --csv FILE or --demo")

    try:
        report(tickers, prices, args.weights, args.risk_free)
    except ValueError as err:
        print(f"Error: {err}")


if __name__ == "__main__":
    main()
