# Delivery plan: Stock-Portfolio

Updated 2026-11-26. This repo is PUBLIC: no secrets, no personal data, no account details in git.

## What it is for
A project to generate portfolios and study price movements. Software only: no live trades, no personal investment advice. The README's full-stack idea (data science plus web) is not built yet.

## Done on 2026-11-26
| Item | Acceptance check | Status |
| --- | --- | --- |
| Weights: equal, inverse volatility, long-only minimum variance (`stock_portfolio.weights`) | pytest: sum to 1, non-negative, prefers the calm asset | Verified |
| Rebalanced backtest with trading costs (`backtest`) | pytest: compounding, costs reduce equity, input validation | Verified |
| Momentum baseline hit rate (`momentum_signal_hit_rate`) | pytest on a steady trend gives 100% | Verified (a baseline to beat, not a signal) |
| CI: pytest, pip-audit, gitleaks | workflow present | NOT VERIFIED until the Actions result is read |

## Unfinished (each with its acceptance check)
1. Real data input: load return series from price CSVs (reuse `investing` loader once it is a shared component). Check: backtest runs on one real CSV.
2. Out-of-sample evaluation: walk-forward split and comparison against equal weight. Check: report shows in-sample and out-of-sample side by side.
3. Web front end (the README's full-stack part): a read-only page showing weights and equity curve. Needs Claude Design first. Check: renders at 1440 and 390 px.
4. Price-movement prediction model: only after data and walk-forward testing exist, and always compared with the momentum baseline. Check: beats baseline out of sample, or the finding is reported as no edge.
