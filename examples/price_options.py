"""Worked examples: price index options the way Indian traders see them.

Two cases, both 30 days to expiry with a 6.5% risk-free rate:
* NIFTY-style index option: spot 26,000, ATM strike 26,000, vol 12%
* Bank Nifty-style index option: spot 63,800, ATM strike 63,800, vol 14%

Also demonstrates put-call parity, binomial convergence against
Black-Scholes, an implied-volatility round trip, a volatility smile
built from market-like prices, and Greeks vs spot. Charts are saved to
``results/``.

Run from the project root::

    python examples/price_options.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from options_pricing import (  # noqa: E402
    binomial_convergence,
    binomial_price,
    bs_greeks,
    bs_price,
    implied_volatility,
    put_call_parity_check,
)
from options_pricing.plots import plot_greeks_vs_spot, plot_vol_smile  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
RATE = 0.065
MATURITY = 30 / 365  # 30 days, in years


def price_table(label: str, spot: float, strike: float, vol: float) -> None:
    """Print BS prices and Greeks for an ATM call and put."""
    print(f"\n{label}")
    print(f"Spot {spot:,.0f} | Strike {strike:,.0f} | T {MATURITY*365:.0f} days"
          f" | r {RATE:.1%} | vol {vol:.0%}")
    print(f"{'':10s} {'Price':>10s} {'Delta':>7s} {'Gamma':>9s}"
          f" {'Theta/day':>10s} {'Vega/pt':>8s} {'Rho/pt':>7s}")
    for option in ("call", "put"):
        price = bs_price(spot, strike, MATURITY, RATE, vol, option)
        g = bs_greeks(spot, strike, MATURITY, RATE, vol, option)
        print(f"{option:10s} {price:10.2f} {g['delta']:7.4f} {g['gamma']:9.6f}"
              f" {g['theta']/365:10.2f} {g['vega']/100:8.2f} {g['rho']/100:7.2f}")

    parity = put_call_parity_check(spot, strike, MATURITY, RATE, vol)
    print(f"Put-call parity: C - P = {parity['lhs']:.4f}, "
          f"S - K*exp(-rT) = {parity['rhs']:.4f}, "
          f"difference = {parity['difference']:.2e}")

    amer_put = binomial_price(spot, strike, MATURITY, RATE, vol, 500, "put", american=True)
    euro_put = binomial_price(spot, strike, MATURITY, RATE, vol, 500, "put", american=False)
    print(f"American put (500 steps): {amer_put:.2f} | "
          f"European put (500 steps): {euro_put:.2f} | "
          f"early-exercise premium: {amer_put - euro_put:.2f}")


def convergence_table(spot: float, strike: float, vol: float) -> None:
    """Binomial tree prices at growing step counts vs Black-Scholes."""
    bs = bs_price(spot, strike, MATURITY, RATE, vol, "call")
    print(f"\nBinomial convergence — ATM call, Black-Scholes price {bs:.2f}")
    print(f"{'Steps':>6s} {'Tree':>10s} {'|Error|':>10s}")
    for n, price in binomial_convergence(
        spot, strike, MATURITY, RATE, vol,
        step_list=[10, 25, 50, 100, 200, 500], option="call",
    ):
        print(f"{n:6d} {price:10.2f} {abs(price - bs):10.4f}")


def iv_round_trip(spot: float, strike: float, vol: float) -> None:
    """Price at a known vol, then recover the vol from the price."""
    price = bs_price(spot, strike, MATURITY, RATE, vol, "call")
    recovered = implied_volatility(price, spot, strike, MATURITY, RATE, "call")
    print(f"\nIV round trip: priced at vol {vol:.2%}, "
          f"price {price:.2f}, recovered vol {recovered:.4%}")


def vol_smile(spot: float) -> None:
    """Build market-like prices from a smile, recover IV, plot it."""
    strikes = np.linspace(0.85 * spot, 1.15 * spot, 13)
    # True smile used to generate the prices: ATM 12%, wings higher.
    true_vol = 0.12 + 1.8 * np.log(strikes / spot) ** 2
    prices = np.array([
        bs_price(spot, k, MATURITY, RATE, v, "call")
        for k, v in zip(strikes, true_vol)
    ])
    recovered = np.array([
        implied_volatility(p, spot, k, MATURITY, RATE, "call")
        for p, k in zip(prices, strikes)
    ])
    print("\nVolatility smile — strike, true vol, recovered IV")
    for k, tv, rv in zip(strikes, true_vol, recovered):
        print(f"  {k:9,.0f}  {tv:7.2%}  {rv:7.2%}")
    print(f"Max IV recovery error: {np.max(np.abs(recovered - true_vol)):.2e}")
    path = os.path.join(RESULTS, "vol_smile.png")
    plot_vol_smile(strikes, recovered, spot, path)
    print(f"Saved {path}")


def greeks_chart(spot: float, strike: float, vol: float) -> None:
    """Greeks of an ATM call across a range of spot prices."""
    spots = np.linspace(0.8 * spot, 1.2 * spot, 81)
    greeks = {name: [] for name in ("delta", "gamma", "theta", "vega")}
    for s in spots:
        g = bs_greeks(s, strike, MATURITY, RATE, vol, "call")
        for name in greeks:
            greeks[name].append(g[name])
    greeks = {name: np.array(vals) for name, vals in greeks.items()}
    path = os.path.join(RESULTS, "greeks_vs_spot.png")
    plot_greeks_vs_spot(spots, greeks, strike, path)
    print(f"Saved {path}")


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    price_table("NIFTY-style index option", 26_000, 26_000, 0.12)
    price_table("Bank Nifty-style index option", 63_800, 63_800, 0.14)
    convergence_table(26_000, 26_000, 0.12)
    iv_round_trip(26_000, 26_000, 0.12)
    vol_smile(26_000)
    greeks_chart(26_000, 26_000, 0.12)
    print("\nDone. Charts are in results/.")


if __name__ == "__main__":
    main()
