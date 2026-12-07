"""Charts: volatility smile and Greeks vs spot.

Both functions save a PNG to the given path and return it. Matplotlib
is run on the non-interactive Agg backend so the module works on
headless machines and in CI.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

__all__ = ["plot_vol_smile", "plot_greeks_vs_spot"]


def plot_vol_smile(
    strikes: np.ndarray,
    implied_vols: np.ndarray,
    spot: float,
    path: str,
) -> str:
    """Implied volatility vs strike, with the ATM strike marked."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(strikes, np.asarray(implied_vols) * 100, marker="o", linewidth=2)
    ax.axvline(spot, color="grey", linestyle="--", linewidth=1, label=f"ATM (spot {spot:,.0f})")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title("Volatility smile — IV vs strike")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_greeks_vs_spot(
    spots: np.ndarray,
    greeks: dict[str, np.ndarray],
    strike: float,
    path: str,
) -> str:
    """Delta, gamma, theta (per day) and vega (per 1 vol point) vs spot.

    ``greeks`` maps Greek name -> array of values sampled at ``spots``.
    Theta is expected per year and is converted to per-day in the plot;
    vega is expected per 1.00 vol and converted to per 1 vol point.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [
        ("delta", "Delta", axes[0, 0], None),
        ("gamma", "Gamma", axes[0, 1], None),
        ("theta", "Theta (per day)", axes[1, 0], 1 / 365),
        ("vega", "Vega (per 1 vol pt)", axes[1, 1], 1 / 100),
    ]
    for name, title, ax, scale in panels:
        values = np.asarray(greeks[name], dtype=float)
        if scale is not None:
            values = values * scale
        ax.plot(spots, values, linewidth=2)
        ax.axvline(strike, color="grey", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Spot")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Greeks vs spot — ATM call, strike {strike:,.0f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
