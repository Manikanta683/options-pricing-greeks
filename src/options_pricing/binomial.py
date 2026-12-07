"""Cox-Ross-Rubinstein binomial tree pricing.

Prices European and American vanilla options on a recombining binomial
tree. American options are valued by backward induction with early
exercise checked at every node, so an American put is always worth at
least its European counterpart. As the number of steps grows the tree
price converges to the Black-Scholes closed-form price.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["binomial_price", "binomial_convergence"]


def binomial_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    steps: int,
    option: str = "call",
    american: bool = False,
    div_yield: float = 0.0,
) -> float:
    """CRR binomial price of a vanilla call or put.

    Parameters
    ----------
    spot, strike, maturity, rate, vol : as in Black-Scholes
    steps : number of tree steps (more steps -> closer to Black-Scholes)
    option : 'call' or 'put'
    american : if True, allow early exercise at every node
    div_yield : continuously compounded dividend yield (annualised)
    """
    option = option.lower()
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if spot <= 0 or strike <= 0 or maturity <= 0 or vol <= 0:
        raise ValueError("spot, strike, maturity and vol must be positive")

    dt = maturity / steps
    u = math.exp(vol * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((rate - div_yield) * dt) - d) / (u - d)
    disc = math.exp(-rate * dt)

    # Stock prices at expiry: S * u^j * d^(steps-j), j = 0..steps.
    j = np.arange(steps + 1)
    stock = spot * (u**j) * (d ** (steps - j))
    if option == "call":
        values = np.maximum(stock - strike, 0.0)
    else:
        values = np.maximum(strike - stock, 0.0)

    # Backward induction.
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if american:
            # Stock prices at step i.
            j = np.arange(i + 1)
            stock = spot * (u**j) * (d ** (i - j))
            if option == "call":
                exercise = np.maximum(stock - strike, 0.0)
            else:
                exercise = np.maximum(strike - stock, 0.0)
            values = np.maximum(values, exercise)

    return float(values[0])


def binomial_convergence(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    step_list: list[int] | None = None,
    option: str = "call",
    american: bool = False,
    div_yield: float = 0.0,
) -> list[tuple[int, float]]:
    """Tree prices for a sequence of step counts, for convergence checks."""
    if step_list is None:
        step_list = [10, 25, 50, 100, 200, 500]
    return [
        (
            n,
            binomial_price(
                spot, strike, maturity, rate, vol, n, option, american, div_yield
            ),
        )
        for n in step_list
    ]
