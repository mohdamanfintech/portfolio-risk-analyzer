# Portfolio Risk Analyzer

![Tests](https://github.com/mohdamanfintech/portfolio-risk-analyzer/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A Python tool that measures the risk and return of a stock portfolio from daily prices, using the same ideas used in finance courses and by portfolio managers.

## What it calculates

| Measure | Meaning |
| --- | --- |
| Annualized return | Yearly growth rate, compounded (geometric) |
| Volatility | Yearly standard deviation of daily returns |
| Sharpe ratio | Return above the risk-free rate, per unit of volatility |
| Maximum drawdown | Largest fall from a peak to a later low |
| Historical VaR (95%) | Loss that was exceeded on only 5% of days |
| Correlation matrix | How the assets move together |
| Monte Carlo search | Tries 5,000 random weight mixes to find the best Sharpe and the lowest risk |

## Requirements

- Python 3.9 or newer
- NumPy

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Try it on built-in SYNTHETIC data
python portfolio_risk.py --demo

# Use your own prices (CSV with a header: date,TICKER1,TICKER2,...)
python portfolio_risk.py --csv prices.csv --weights 0.4 0.3 0.3

# Change the risk-free rate (default 6% a year)
python portfolio_risk.py --csv prices.csv --risk-free 0.07
```

The demo uses **synthetic prices** (random numbers from a correlated geometric Brownian motion). They are not real market data, so the results only show how the tool works.

### Example output (demo data)

```
Asset      Return  Volatility  Sharpe    MaxDD
TECH        26.1%       27.3%    0.74   -28.4%
BANK        17.2%       21.8%    0.51   -24.4%
PHARMA      25.1%       18.5%    1.03   -14.7%
GOLD         3.4%       12.3%   -0.21   -25.4%

Equal-weight portfolio
  Annual return : 19.1%
  Volatility    : 13.3%
  Sharpe ratio  : 0.98
  95% 1-day VaR : 1.29%
```

The equal-weight portfolio has lower volatility (13.3%) than most of its individual assets because the assets are only partly correlated. This is the benefit of diversification.

## How it works

- **Returns:** daily return = today's price / yesterday's price - 1
- **Annualized return:** (product of (1 + daily return)) ^ (252 / days) - 1
- **Volatility:** standard deviation of daily returns x sqrt(252)
- **Sharpe ratio:** (annualized return - risk-free rate) / volatility
- **Max drawdown:** lowest value of (price - running peak) / running peak
- **VaR:** the 5th percentile of daily portfolio returns, as a loss
- **Monte Carlo:** random weights are drawn from a Dirichlet distribution so they are non-negative and sum to 1; each mix gets its return and volatility from the mean and covariance of daily returns

## Run the tests

```bash
python -m unittest -v
```

## Project structure

```
portfolio_risk.py        metrics, simulation and command-line interface
test_portfolio_risk.py   unit tests
requirements.txt         dependencies
```

## Limitations

- Past returns do not predict future returns, and the Monte Carlo search picks the best mix on past data, so it overfits
- Historical VaR assumes the future looks like the sample period
- No transaction costs, taxes or rebalancing
- For learning and analysis only, not financial advice

## Ideas to extend

- Download real prices with `yfinance` and run it on Indian stocks
- Plot the efficient frontier with matplotlib
- Add parametric and Monte Carlo VaR, and Conditional VaR
- Add rebalancing and a backtest

## License

MIT. See the [LICENSE](LICENSE) file.
