"""Put-call parity: C - P = S * exp(-qT) - K * exp(-rT).

For European options on the same underlying, strike and expiry, the
parity relation must hold exactly (up to numerical error). A violation
signals a mispriced option or a bad model input.
"""

from __future__ import annotations

import math

from .black_scholes import bs_price

__all__ = ["put_call_parity_check"]


def put_call_parity_check(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    div_yield: float = 0.0,
) -> dict[str, float]:
    """Price a call and a put and return both sides of the parity.

    Returns a dict with ``call``, ``put``, ``lhs`` (C - P), ``rhs``
    (discounted spot minus discounted strike) and ``difference``.
    """
    call = bs_price(spot, strike, maturity, rate, vol, "call", div_yield)
    put = bs_price(spot, strike, maturity, rate, vol, "put", div_yield)
    lhs = call - put
    rhs = spot * math.exp(-div_yield * maturity) - strike * math.exp(-rate * maturity)
    return {
        "call": call,
        "put": put,
        "lhs": lhs,
        "rhs": rhs,
        "difference": lhs - rhs,
    }
