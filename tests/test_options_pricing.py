"""Tests for the options pricing package.

Reference values are textbook Black-Scholes results (Hull): S=42, K=40,
r=10%, sigma=20%, T=0.5y gives a call of 4.76 and a put of 0.81; and
S=K=100, r=5%, sigma=20%, T=1y gives a call of 10.45 and a put of 5.57.
"""

import math

import pytest

from options_pricing import (
    binomial_convergence,
    binomial_price,
    bs_greeks,
    bs_price,
    implied_volatility,
    put_call_parity_check,
)

# Hull's textbook example.
S, K, R, SIG, T = 42.0, 40.0, 0.10, 0.20, 0.5


def test_bs_call_matches_textbook_value():
    assert bs_price(S, K, T, R, SIG, "call") == pytest.approx(4.76, abs=0.01)


def test_bs_put_matches_textbook_value():
    assert bs_price(S, K, T, R, SIG, "put") == pytest.approx(0.81, abs=0.01)


def test_bs_atm_known_values():
    assert bs_price(100, 100, 1.0, 0.05, 0.20, "call") == pytest.approx(10.4506, abs=1e-3)
    assert bs_price(100, 100, 1.0, 0.05, 0.20, "put") == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity_holds():
    check = put_call_parity_check(S, K, T, R, SIG)
    assert check["difference"] == pytest.approx(0.0, abs=1e-10)
    assert check["call"] - check["put"] == pytest.approx(
        S - K * math.exp(-R * T), abs=1e-10
    )


def test_binomial_european_converges_to_black_scholes():
    bs = bs_price(S, K, T, R, SIG, "call")
    errors = [
        abs(price - bs)
        for _, price in binomial_convergence(
            S, K, T, R, SIG, step_list=[50, 100, 500], option="call"
        )
    ]
    # Error shrinks overall as steps grow, and 500 steps is close to BS.
    assert errors[2] < errors[0]
    assert errors[2] < 0.02
    assert errors[1] < 0.05


def test_binomial_american_put_at_least_european_put():
    euro = binomial_price(S, K, T, R, SIG, 200, "put", american=False)
    amer = binomial_price(S, K, T, R, SIG, 200, "put", american=True)
    assert amer >= euro
    # Early exercise has real value here: deep ITM American put > European.
    assert binomial_price(30, 40, 1.0, 0.05, 0.20, 200, "put", american=True) > bs_price(
        30, 40, 1.0, 0.05, 0.20, "put"
    )


def test_american_call_no_dividend_equals_european_call():
    # Without dividends, early exercise of a call is never optimal.
    euro = bs_price(S, K, T, R, SIG, "call")
    amer = binomial_price(S, K, T, R, SIG, 300, "call", american=True)
    assert amer == pytest.approx(euro, abs=0.02)


def test_implied_vol_round_trip_recovers_input_vol():
    for option in ("call", "put"):
        for vol_in in (0.10, 0.20, 0.35):
            price = bs_price(100, 105, 0.5, 0.05, vol_in, option)
            vol_out = implied_volatility(price, 100, 105, 0.5, 0.05, option)
            assert vol_out == pytest.approx(vol_in, abs=1e-6)


def test_implied_vol_rejects_arbitrage_violating_price():
    # Below intrinsic value: no volatility can produce this price.
    with pytest.raises(ValueError):
        implied_volatility(0.50, 100, 90, 0.5, 0.05, "call")


def test_greek_signs_and_magnitudes():
    call = bs_greeks(S, K, T, R, SIG, "call")
    put = bs_greeks(S, K, T, R, SIG, "put")
    assert 0.0 < call["delta"] < 1.0
    assert -1.0 < put["delta"] < 0.0
    assert call["delta"] - put["delta"] == pytest.approx(1.0, abs=1e-10)
    assert call["gamma"] > 0.0 and put["gamma"] == pytest.approx(call["gamma"])
    assert call["vega"] > 0.0 and put["vega"] == pytest.approx(call["vega"])
    assert call["theta"] < 0.0  # long options lose value with time
    assert call["rho"] > 0.0 and put["rho"] < 0.0


def test_greek_limits_deep_itm_and_otm():
    deep_itm = bs_greeks(200, 100, 0.5, 0.05, 0.20, "call")
    deep_otm = bs_greeks(50, 100, 0.5, 0.05, 0.20, "call")
    atm = bs_greeks(100, 100, 0.5, 0.05, 0.20, "call")
    assert deep_itm["delta"] == pytest.approx(1.0, abs=0.01)
    assert deep_otm["delta"] == pytest.approx(0.0, abs=0.01)
    # Gamma and vega peak near the money and vanish far away from it.
    assert atm["gamma"] > deep_itm["gamma"] and atm["gamma"] > deep_otm["gamma"]
    assert atm["vega"] > deep_itm["vega"] and atm["vega"] > deep_otm["vega"]
    assert deep_itm["gamma"] < 0.01 and deep_otm["gamma"] < 0.01
