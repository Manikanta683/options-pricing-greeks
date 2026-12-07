"""Black-Scholes pricing, Greeks and implied volatility.

Closed-form pricing for European options on a non-dividend-paying (or
continuously dividend-yielding) underlying, under the standard
Black-Scholes assumptions: lognormal prices, constant risk-free rate and
volatility, no transaction costs, frictionless continuous trading.

Conventions
-----------
* ``theta`` is returned per year. Divide by 365 for a per-calendar-day figure.
* ``vega`` is returned per unit (1.00) of volatility, i.e. per 100 vol
  points. Divide by 100 for the move in price per 1 vol point.
* ``rho`` is returned per unit (1.00) of the risk-free rate. Divide by 100
  for the move in price per 1 percentage point of rates.
"""

from __future__ import annotations

import math

from scipy.stats import norm

__all__ = [
    "bs_price",
    "bs_greeks",
    "implied_volatility",
    "intrinsic_value",
]


def _d1_d2(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    div_yield: float = 0.0,
) -> tuple[float, float]:
    """Return the Black-Scholes d1 and d2."""
    if spot <= 0 or strike <= 0 or maturity <= 0 or vol <= 0:
        raise ValueError("spot, strike, maturity and vol must be positive")
    d1 = (math.log(spot / strike) + (rate - div_yield + 0.5 * vol**2) * maturity) / (
        vol * math.sqrt(maturity)
    )
    d2 = d1 - vol * math.sqrt(maturity)
    return d1, d2


def intrinsic_value(
    spot: float,
    strike: float,
    option: str = "call",
) -> float:
    """Undiscounted intrinsic value of a vanilla option."""
    option = option.lower()
    if option == "call":
        return max(spot - strike, 0.0)
    if option == "put":
        return max(strike - spot, 0.0)
    raise ValueError("option must be 'call' or 'put'")


def bs_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    option: str = "call",
    div_yield: float = 0.0,
) -> float:
    """Black-Scholes price of a European call or put.

    Parameters
    ----------
    spot : current price of the underlying
    strike : strike price
    maturity : time to expiry in years
    rate : continuously compounded risk-free rate (annualised)
    vol : annualised volatility of the underlying
    option : 'call' or 'put'
    div_yield : continuously compounded dividend yield (annualised)
    """
    option = option.lower()
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    d1, d2 = _d1_d2(spot, strike, maturity, rate, vol, div_yield)
    disc_spot = spot * math.exp(-div_yield * maturity)
    disc_strike = strike * math.exp(-rate * maturity)
    if option == "call":
        return disc_spot * norm.cdf(d1) - disc_strike * norm.cdf(d2)
    return disc_strike * norm.cdf(-d2) - disc_spot * norm.cdf(-d1)


def bs_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    option: str = "call",
    div_yield: float = 0.0,
) -> dict[str, float]:
    """First-order Greeks of a European call or put.

    Returns a dict with ``delta``, ``gamma``, ``theta`` (per year),
    ``vega`` (per 1.00 vol) and ``rho`` (per 1.00 rate).
    """
    option = option.lower()
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    d1, d2 = _d1_d2(spot, strike, maturity, rate, vol, div_yield)
    sqrt_t = math.sqrt(maturity)
    disc_spot = spot * math.exp(-div_yield * maturity)
    disc_strike = strike * math.exp(-rate * maturity)
    pdf_d1 = norm.pdf(d1)

    gamma = math.exp(-div_yield * maturity) * pdf_d1 / (spot * vol * sqrt_t)
    vega = disc_spot * pdf_d1 * sqrt_t

    if option == "call":
        delta = math.exp(-div_yield * maturity) * norm.cdf(d1)
        theta = (
            -disc_spot * pdf_d1 * vol / (2 * sqrt_t)
            - rate * disc_strike * norm.cdf(d2)
            + div_yield * disc_spot * norm.cdf(d1)
        )
        rho = disc_strike * maturity * norm.cdf(d2)
    else:
        delta = -math.exp(-div_yield * maturity) * norm.cdf(-d1)
        theta = (
            -disc_spot * pdf_d1 * vol / (2 * sqrt_t)
            + rate * disc_strike * norm.cdf(-d2)
            - div_yield * disc_spot * norm.cdf(-d1)
        )
        rho = -disc_strike * maturity * norm.cdf(-d2)

    return {
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
        "rho": rho,
    }


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option: str = "call",
    div_yield: float = 0.0,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """Implied volatility from an observed option price.

    Newton-Raphson on the Black-Scholes price, with a bisection fallback
    if a Newton step leaves the bracket or vega vanishes. Raises
    ``ValueError`` if the price is outside the no-arbitrage bounds.
    """
    option = option.lower()
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")

    # No-arbitrage bounds on the option price (discounted intrinsic to
    # discounted underlying).
    disc_spot = spot * math.exp(-div_yield * maturity)
    disc_strike = strike * math.exp(-rate * maturity)
    if option == "call":
        lower = max(disc_spot - disc_strike, 0.0)
        upper = disc_spot
    else:
        lower = max(disc_strike - disc_spot, 0.0)
        upper = disc_strike
    if price < lower - 1e-10 or price > upper + 1e-10:
        raise ValueError(
            f"price {price:.6f} outside no-arbitrage bounds "
            f"[{lower:.6f}, {upper:.6f}] for a {option}"
        )

    def f(vol: float) -> float:
        return bs_price(spot, strike, maturity, rate, vol, option, div_yield) - price

    lo, hi = 1e-6, 5.0
    # Newton-Raphson from a sensible starting guess.
    vol = 0.2
    for _ in range(max_iter):
        p = bs_price(spot, strike, maturity, rate, vol, option, div_yield)
        diff = p - price
        if abs(diff) < tol:
            return vol
        vega = bs_greeks(spot, strike, maturity, rate, vol, option, div_yield)["vega"]
        if vega <= 1e-12:
            break
        step = diff / vega
        new_vol = vol - step
        if new_vol <= lo or new_vol >= hi:
            break
        vol = new_vol
        # Keep the bisection bracket honest.
        if f(vol) > 0:
            hi = vol
        else:
            lo = vol

    # Bisection fallback.
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            return 0.5 * (lo + hi)
    return 0.5 * (lo + hi)
