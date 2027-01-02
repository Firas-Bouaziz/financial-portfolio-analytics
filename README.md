# Financial Portfolio Analytics

> 🚧 Work in progress

A Python platform to analyze the performance and risk of equity portfolios
and compare portfolio construction strategies.

## Planned features

- Market data collection from Yahoo Finance (cleaning, caching, quality checks)
- Performance analytics: returns, benchmark comparison, CAPM beta and alpha
- Risk analytics: volatility, Sharpe and Sortino ratios, maximum drawdown,
  Value at Risk (historical, parametric, Monte Carlo), Expected Shortfall
- Portfolio optimization: equal weight, minimum variance, maximum Sharpe,
  efficient frontier, out-of-sample backtest
- Interactive Streamlit dashboard

## Tech stack

Python · pandas · NumPy · SciPy · statsmodels · yfinance · Plotly · Streamlit ·
pytest · Ruff · mypy · pre-commit · GitHub Actions

## Status

- [x] Project setup, data loading module, unit tests
- [ ] Performance and risk analytics
- [ ] Portfolio optimization
- [ ] Dashboard and deployment
[![CI](https://github.com/Firas-Bouaziz/financial-portfolio-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Firas-Bouaziz/financial-portfolio-analytics/actions/workflows/ci.yml)
