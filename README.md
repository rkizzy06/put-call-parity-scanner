# Put-Call Parity Arbitrage Scanner

A Python dashboard that tests put-call parity on real option chains and checks whether any mispricing survives the bid-ask spread and fees. It also prices box spreads and compares their implied interest rate with Treasury bills.

![Dashboard showing the SPX option chain and scanner results](images/dashboard.png)

## What I found

I tested an SPX chain expiring Jan 29, 2027, using quotes from Dec 24, 2026.

- **No arbitrage.** In 48 strikes where both options traded that day, the median gap from parity was about 0.50 on an index near 7,431. None were profitable after costs.
- **Stale quotes look like free money.** Without a filter for old quotes, the same chain shows 48 "profitable" strikes. In 46 of them, at least one option hadn't traded in over 30 days.

Each point below is one strike. A trade only makes money if its point falls outside the shaded band.

![Parity deviation by strike, with every point inside the no-arbitrage band](images/deviations.png)

The chain is included in the repo, so you can reproduce this by choosing **Saved sample** in the sidebar.

## Run it

Requires Python 3.12 or newer. From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m pytest`.

## The math

For European options with the same strike and expiration:

$$C - P = S_0e^{-qT} - Ke^{-rT}$$

If the two sides differ, sell the expensive side and buy the cheap one:

| Mispricing | Trade | Positions |
|---|---|---|
| C − P too high | Conversion | Sell call, buy put, buy stock, borrow PV(K) |
| C − P too low | Reversal | Buy call, sell put, short stock, lend PV(K) |

At expiration the positions cancel wherever the stock ends up, so any profit is known on day one. Mid prices show the theoretical gap, but a real trade buys at the ask and sells at the bid. For a conversion, the profit per share is:

$$(C_{bid} - P_{ask}) - (S_{ask}e^{-qT} - Ke^{-rT}) - fees$$

**Box spread.** Combining parity trades at two strikes cancels the stock. With European options, a long box always pays $K_2 - K_1$ at expiration, like a zero-coupon bond, so its price implies an interest rate:

$$r = -\frac{1}{T}\ln\left(\frac{price}{K_2 - K_1}\right)$$

**American options.** Stock and ETF options can be exercised early, so parity only gives bounds:

$$S_0e^{-qT} - K \le C - P \le S_0 - Ke^{-rT}$$

A trade that is only profitable if nobody exercises early is labeled "Early-exercise risk", not arbitrage. SPX and XSP options are European, so parity applies to them directly.

## Code

| File | Purpose |
|---|---|
| [`parity.py`](parity.py) | Parity checks, trading costs and box spreads |
| [`data.py`](data.py) | Yahoo Finance and CSV loading |
| [`charts.py`](charts.py) | Matplotlib charts |
| [`app.py`](app.py) | Streamlit dashboard |
| [`tests/`](tests/test_parity.py) | Checks against hand calculations and Black-Scholes prices |

<details>
<summary>Using your own CSV</summary>

Required columns: `strike`, `call_bid`, `call_ask`, `put_bid`, `put_ask`, `spot`, `quote_time`, `expiration`

Optional columns: `symbol`, `spot_bid`, `spot_ask`, `european`, `dividend_yield`, `rate`, `days_since_trade`

If the optional columns are missing, options are treated as American with a 4% rate and no dividends. The dashboard's **Download CSV** button uses the same format.

</details>

## Limitations

- Yahoo quotes can be delayed and have no timestamps. I use the last trade date to filter out stale ones, so any positive result still needs checking against a live feed.
- If the index price and option quotes were recorded at different times, many strikes can look mispriced by a similar amount. The scanner doesn't detect this.
- The 13-week T-bill rate is used for borrowing and lending at every maturity.
- Dividends are estimated from the past year and treated as a continuous yield.
- An index can't be bought directly. A real SPX trade would use futures or an ETF, which adds costs not modeled here.
- Margin, taxes, order size and the risk of only some legs filling are ignored.

This is an educational project, not investment advice. Market data comes from Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance).
