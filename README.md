# Options Pricing & Greeks

European option pricing with the Black–Scholes closed form, first-order
Greeks, implied-volatility solving, and a Cox–Ross–Rubinstein binomial
tree with American early exercise. Worked examples price NIFTY-style and
Bank Nifty-style index options.

## What it does

- **Black–Scholes pricing** for European calls and puts (with optional
  continuous dividend yield).
- **Greeks** — delta, gamma, theta, vega, rho — from closed-form
  derivatives.
- **Implied volatility** — Newton–Raphson on the Black–Scholes price,
  with a bisection fallback if a Newton step leaves the bracket.
- **Binomial tree (CRR)** — European and American exercise, with a
  convergence check against Black–Scholes as the step count grows.
- **Put–call parity** check, a **volatility smile** plot (IV vs strike
  recovered from market-like prices), and **Greeks vs spot** charts.

## Formulas

With spot $S$, strike $K$, time to expiry $T$, risk-free rate $r$,
volatility $\sigma$ and dividend yield $q$:

$$d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$

Greeks (call): $\Delta = e^{-qT} N(d_1)$,
$\Gamma = e^{-qT} \phi(d_1) / (S\sigma\sqrt{T})$,
$\mathcal{V} = S e^{-qT} \phi(d_1)\sqrt{T}$,
$\Theta = -\frac{S e^{-qT}\phi(d_1)\sigma}{2\sqrt{T}} - rKe^{-rT}N(d_2) + qSe^{-qT}N(d_1)$,
$\rho = KTe^{-rT}N(d_2)$ (put signs flip as usual).

Binomial tree: $u = e^{\sigma\sqrt{\Delta t}}$, $d = 1/u$,
$p = (e^{(r-q)\Delta t} - d)/(u-d)$, backward induction with early
exercise checked at every node for American options.

Put–call parity: $C - P = S e^{-qT} - K e^{-rT}$.

Conventions: theta is per year in the library (divide by 365 for
per-day); vega is per 1.00 vol (divide by 100 for per 1 vol point);
rho is per 1.00 rate (divide by 100 for per 1 percentage point).

## Layout

```
src/options_pricing/
    black_scholes.py   # bs_price, bs_greeks, implied_volatility
    binomial.py        # binomial_price, binomial_convergence
    parity.py          # put_call_parity_check
    plots.py           # vol smile + Greeks vs spot charts
tests/
    test_options_pricing.py
examples/
    price_options.py   # NIFTY + Bank Nifty worked examples
results/
    vol_smile.png
    greeks_vs_spot.png
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python examples/price_options.py   # worked examples + charts
pytest tests/ -q                   # 11 tests
```

## Sample output

`python examples/price_options.py` — 30 days to expiry, r = 6.5%.

NIFTY-style — spot 26,000, strike 26,000, vol 12%:

|        | Price | Delta | Gamma    | Theta/day | Vega/pt | Rho/pt |
|--------|------:|------:|---------:|----------:|--------:|-------:|
| call   | 429.43 | 0.5685 | 0.000439 | -8.42     | 29.30   | 11.80  |
| put    | 290.89 | -0.4315 | 0.000439 | -3.81     | 29.30   | -9.46  |

Put–call parity difference: 1.8e-12. American put (500 steps): 302.72 vs
European put: 290.71 — early-exercise premium 12.01.

Bank Nifty-style — spot 63,800, strike 63,800, vol 14%:

|        | Price  | Delta | Gamma    | Theta/day | Vega/pt | Rho/pt |
|--------|-------:|------:|---------:|----------:|--------:|-------:|
| call   | 1197.77 | 0.5609 | 0.000154 | -22.99    | 72.12   | 28.43  |
| put    | 857.83  | -0.4391 | 0.000154 | -11.69    | 72.12   | -23.73 |

Put–call parity difference: -3.6e-12. American put (500 steps): 885.98 vs
European put: 857.32 — early-exercise premium 28.66.

Binomial convergence (ATM NIFTY call, Black–Scholes 429.43):

| Steps | Tree price | \|Error\| |
|------:|-----------:|---------:|
| 10    | 420.55     | 8.88     |
| 25    | 432.87     | 3.45     |
| 50    | 427.63     | 1.80     |
| 100   | 428.53     | 0.90     |
| 200   | 428.98     | 0.45     |
| 500   | 429.25     | 0.18     |

IV round trip: priced at 12.00% vol, recovered 12.0000%. Volatility
smile: prices generated from a 12% ATM smile recover IV with max error
9.4e-11.

![Volatility smile](results/vol_smile.png)
![Greeks vs spot](results/greeks_vs_spot.png)

## Tests

11 tests, all passing, covering:

- Black–Scholes call/put against Hull's textbook values (S=42, K=40,
  r=10%, σ=20%, T=0.5 → call 4.76, put 0.81) and the ATM case
  (S=K=100 → call 10.45, put 5.57).
- Put–call parity to 1e-10.
- Binomial tree converging to Black–Scholes as steps grow.
- American put ≥ European put (with a real early-exercise premium on a
  deep ITM put), and American call = European call without dividends.
- IV round trip recovers the input vol (calls and puts, 10%/20%/35%),
  and IV rejects prices below intrinsic value.
- Greek signs and magnitudes (call delta in (0,1), put delta in
  (-1,0), gamma/vega positive, call theta negative, call rho positive),
  and delta/gamma/vega limits deep ITM and deep OTM.

## Limitations

- Black–Scholes assumes constant volatility and rates, lognormal
  prices, no jumps, no transaction costs and continuous trading — real
  markets violate all of these, which is exactly why the smile exists.
- The binomial tree is a teaching-grade pricer: 500 steps is fine for
  a single option, but it is too slow for a whole book.
- The volatility smile in the example is synthetic (prices generated
  from a chosen smile function), not live market quotes — it validates
  the IV solver, not a trading signal.
- No live data feed and no order execution: this is analysis tooling,
  not a trading system.
