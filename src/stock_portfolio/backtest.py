"""Rebalanced backtest and a naive momentum baseline. For research only: past results say nothing certain."""


def backtest(returns, weights, rebalance_every=21, cost_per_turnover=0.0):
    """Equity curve (starts at 1.0) of a portfolio rebalanced to `weights` every N periods.

    Between rebalances weights drift with returns. `cost_per_turnover` is a fraction charged
    on traded value at each rebalance (0.001 = 0.1%).
    """
    keys = sorted(returns)
    n = len(returns[keys[0]])
    if any(len(returns[k]) != n for k in keys):
        raise ValueError("series differ in length")
    if abs(sum(weights.get(k, 0) for k in keys) - 1) > 1e-9:
        raise ValueError("weights must sum to 1")
    if rebalance_every < 1:
        raise ValueError("rebalance_every must be at least 1")
    target = [weights.get(k, 0.0) for k in keys]
    held = target[:]
    equity = [1.0]
    for t in range(n):
        if t > 0 and t % rebalance_every == 0:
            turnover = sum(abs(a - b) for a, b in zip(target, held)) / 2
            equity[-1] *= 1 - turnover * cost_per_turnover
            held = target[:]
        grown = [held[i] * (1 + returns[k][t]) for i, k in enumerate(keys)]
        total = sum(grown)
        equity.append(equity[-1] * total)
        held = [g / total for g in grown]
    return equity


def momentum_signal_hit_rate(returns, lookback=20):
    """How often 'last `lookback` returns summed > 0' predicted a positive next return.

    A baseline to beat, not a trading signal. Returns (hits, trials, rate).
    """
    if lookback < 1 or len(returns) <= lookback + 1:
        raise ValueError("series too short for this lookback")
    hits = trials = 0
    for t in range(lookback, len(returns) - 1):
        up = sum(returns[t - lookback:t]) > 0
        nxt = returns[t] > 0
        hits += up == nxt
        trials += 1
    return hits, trials, hits / trials
