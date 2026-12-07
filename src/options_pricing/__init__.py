"""Options pricing and Greeks — Black-Scholes, binomial trees, IV."""

from .binomial import binomial_convergence, binomial_price
from .black_scholes import bs_greeks, bs_price, implied_volatility, intrinsic_value
from .parity import put_call_parity_check

__all__ = [
    "bs_price",
    "bs_greeks",
    "implied_volatility",
    "intrinsic_value",
    "binomial_price",
    "binomial_convergence",
    "put_call_parity_check",
]

__version__ = "1.0.0"
