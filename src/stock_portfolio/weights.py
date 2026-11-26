"""Long-only weights that sum to 1. Inputs are dicts: ticker -> list of simple returns (same length)."""
import math


def _check(returns):
    if not returns:
        raise ValueError("no assets")
    n = {len(v) for v in returns.values()}
    if len(n) != 1 or n.pop() < 3:
        raise ValueError("all return series need the same length of at least 3")


def _std(x):
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def equal_weight(returns):
    _check(returns)
    w = 1 / len(returns)
    return {k: w for k in returns}


def inverse_volatility(returns):
    _check(returns)
    inv = {}
    for k, v in returns.items():
        s = _std(v)
        if s == 0:
            raise ValueError(f"{k} has zero volatility")
        inv[k] = 1 / s
    t = sum(inv.values())
    return {k: v / t for k, v in inv.items()}


def _cov(returns, keys):
    n = len(returns[keys[0]])
    means = {k: sum(returns[k]) / n for k in keys}
    return [[sum((returns[a][i] - means[a]) * (returns[b][i] - means[b]) for i in range(n)) / (n - 1)
             for b in keys] for a in keys]


def min_variance(returns, iterations=5000, step=0.5):
    """Long-only minimum-variance weights by projected-gradient descent (no external libraries)."""
    _check(returns)
    keys = sorted(returns)
    cov = _cov(returns, keys)
    n = len(keys)
    scale = max(max(abs(x) for x in row) for row in cov) or 1.0
    w = [1 / n] * n
    for _ in range(iterations):
        grad = [2 * sum(cov[i][j] * w[j] for j in range(n)) / scale for i in range(n)]
        w = [max(0.0, w[i] - step * grad[i] / (2 * n)) for i in range(n)]
        t = sum(w)
        w = [x / t for x in w] if t > 0 else [1 / n] * n
    return dict(zip(keys, w))
