import pytest
from stock_portfolio import equal_weight, inverse_volatility, min_variance, backtest, momentum_signal_hit_rate

R = {"A": [0.01, -0.01, 0.02, -0.02, 0.01, 0.0],
     "B": [0.001, 0.002, -0.001, 0.0, 0.001, 0.002],
     "C": [0.03, -0.03, 0.04, -0.04, 0.03, -0.01]}


def test_weights_sum_to_one_and_nonnegative():
    for f in (equal_weight, inverse_volatility, min_variance):
        w = f(R)
        assert sum(w.values()) == pytest.approx(1.0)
        assert all(v >= 0 for v in w.values())


def test_inverse_vol_prefers_calm_asset():
    w = inverse_volatility(R)
    assert w["B"] > w["A"] > w["C"]


def test_min_variance_prefers_calm_asset():
    assert min_variance(R)["B"] > 0.6


def test_bad_inputs():
    with pytest.raises(ValueError):
        equal_weight({})
    with pytest.raises(ValueError):
        equal_weight({"A": [0.1, 0.2], "B": [0.1, 0.2]})
    with pytest.raises(ValueError):
        inverse_volatility({"A": [0, 0, 0], "B": [0.1, 0.2, 0.3]})


def test_backtest_single_asset_compounds():
    eq = backtest({"A": [0.1, 0.1]}, {"A": 1.0})
    assert eq == pytest.approx([1.0, 1.1, 1.21])


def test_backtest_costs_reduce_equity():
    r = {"A": [0.05] * 4 + [0.0] * 4, "B": [0.0] * 8}
    w = {"A": 0.5, "B": 0.5}
    assert backtest(r, w, 2, 0.01)[-1] < backtest(r, w, 2, 0.0)[-1]


def test_backtest_validates():
    with pytest.raises(ValueError):
        backtest({"A": [0.1]}, {"A": 0.5})
    with pytest.raises(ValueError):
        backtest({"A": [0.1]}, {"A": 1.0}, rebalance_every=0)


def test_momentum_hit_rate_on_trend():
    hits, trials, rate = momentum_signal_hit_rate([0.01] * 30, lookback=5)
    assert rate == 1.0 and trials == 24
    with pytest.raises(ValueError):
        momentum_signal_hit_rate([0.01] * 3, lookback=5)
