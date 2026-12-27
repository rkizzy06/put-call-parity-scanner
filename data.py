"""Load option chains from Yahoo Finance or a CSV file."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

NEW_YORK = "America/New_York"

# European-style index options, with the ETF used to estimate each dividend yield
EUROPEAN_INDEXES = {
    "^SPX": "SPY",
    "^XSP": "SPY",
    "^NDX": "QQQ",
    "^RUT": "IWM",
}

# These settle at the opening price; everything else settles at the close
AM_SETTLED_ROOTS = {"SPX", "NDX", "RUT"}

ASSUMED_HALF_SPREAD = 0.0001  # used when the underlying has no live bid/ask

QUOTE_COLUMNS = ["strike", "call_bid", "call_ask", "put_bid", "put_ask"]
CSV_COLUMNS = QUOTE_COLUMNS + ["spot", "quote_time", "expiration"]


@dataclass
class Snapshot:
    symbol: str
    chain: pd.DataFrame
    spot: float
    spot_bid: float
    spot_ask: float
    quote_time: pd.Timestamp
    expiration: pd.Timestamp
    european: bool
    dividend_yield: float
    rate: float

    @property
    def years(self) -> float:
        return (self.expiration - self.quote_time) / pd.Timedelta(days=365)


def get_expirations(symbol: str) -> list[str]:
    expirations = list(yf.Ticker(symbol).options)
    if not expirations:
        raise ValueError(f"No listed options found for {symbol}.")
    return expirations


def get_treasury_rate() -> float:
    """13-week T-bill rate, converted from a bank discount to a continuous rate."""
    quote = yf.Ticker("^IRX").history(period="5d")["Close"].dropna()
    if quote.empty:
        raise ValueError("The Treasury bill rate is unavailable.")
    price = 1 - quote.iloc[-1] / 100 * 91 / 360
    return float(-np.log(price) / (91 / 365))


def get_dividend_yield(symbol: str, quote_time: pd.Timestamp, years: float) -> float:
    """
    Continuous dividend yield between now and expiration.

    Indexes pay almost daily, so the trailing 12-month yield works. A stock only
    pays a few times a year, so take the dividends D paid in the same window last
    year and choose q so that S e^(-qT) = S - D.
    """
    ticker = yf.Ticker(EUROPEAN_INDEXES.get(symbol, symbol))
    history = ticker.history(period="2y", auto_adjust=False)
    if history.empty:
        return 0.0
    price = history["Close"].iloc[-1]
    dividends = history["Dividends"]
    one_year_ago = quote_time - pd.DateOffset(years=1)

    if symbol in EUROPEAN_INDEXES or years >= 1:
        return float(dividends[dividends.index > one_year_ago].sum() / price)

    window_end = one_year_ago + pd.Timedelta(days=365 * years)
    due = dividends[(dividends.index > one_year_ago) & (dividends.index <= window_end)]
    return max(0.0, float(-np.log(1 - due.sum() / price) / years))


def pair_calls_and_puts(calls, puts, quote_time) -> pd.DataFrame:
    """
    Put the call and put for each strike on one row.

    One date can list both SPX (settles at the open) and SPXW (at the close).
    Parity does not hold across the two, so match on contract root as well.
    """

    def tidy(options, side):
        columns = ["bid", "ask", "volume", "openInterest"]
        out = options[["strike"] + columns].fillna(0)
        out.columns = ["strike"] + [
            f"{side}_{name}" for name in ["bid", "ask", "volume", "open_interest"]
        ]
        out["root"] = options["contractSymbol"].str.extract(r"^(.+)\d{6}[CP]\d{8}$")[0]
        traded = options["lastTradeDate"].dt.tz_convert(NEW_YORK).dt.normalize()
        out[f"{side}_trade_age"] = (quote_time.normalize() - traded).dt.days
        return out

    paired = tidy(calls, "call").merge(tidy(puts, "put"), on=["root", "strike"])
    if paired.empty:
        raise ValueError("No strikes list both a call and a put.")
    main_root = paired["root"].value_counts().index[0]
    paired = paired[paired["root"] == main_root].copy()
    ages = paired[["call_trade_age", "put_trade_age"]]
    paired["days_since_trade"] = ages.max(axis=1, skipna=False).clip(lower=0)
    paired = paired.drop(columns=["call_trade_age", "put_trade_age"])
    return paired.sort_values("strike").reset_index(drop=True)


def keep_recent_trades(chain: pd.DataFrame, max_days: int) -> pd.DataFrame:
    """Yahoo has no quote timestamps, so use the last trade date to spot stale quotes."""
    if "days_since_trade" not in chain.columns:
        return chain
    return chain[chain["days_since_trade"] <= max_days]


def load_yahoo(symbol: str, expiration: str) -> Snapshot:
    symbol = symbol.upper().strip()
    raw = yf.Ticker(symbol).option_chain(expiration)
    quote = raw.underlying
    quote_time = pd.Timestamp(quote["regularMarketTime"], unit="s", tz="UTC").tz_convert(NEW_YORK)
    chain = pair_calls_and_puts(raw.calls, raw.puts, quote_time)

    # The stock's bid/ask is unreliable outside market hours
    last = float(quote["regularMarketPrice"])
    bid, ask = quote.get("bid") or 0, quote.get("ask") or 0
    if quote.get("marketState") == "REGULAR" and 0 < bid <= ask:
        spot = (bid + ask) / 2
    else:
        spot = last
        bid = last * (1 - ASSUMED_HALF_SPREAD)
        ask = last * (1 + ASSUMED_HALF_SPREAD)

    settles_at_open = chain["root"].iloc[0] in AM_SETTLED_ROOTS
    settlement = pd.Timestamp(
        f"{expiration} {'09:30' if settles_at_open else '16:00'}", tz=NEW_YORK
    )
    years = (settlement - quote_time) / pd.Timedelta(days=365)
    if years <= 0:
        raise ValueError("This expiration has already settled. Choose a later date.")

    return Snapshot(
        symbol=symbol,
        chain=chain,
        spot=spot,
        spot_bid=bid,
        spot_ask=ask,
        quote_time=quote_time,
        expiration=settlement,
        european=symbol in EUROPEAN_INDEXES,
        dividend_yield=get_dividend_yield(symbol, quote_time, years),
        rate=get_treasury_rate(),
    )


def snapshot_to_csv(snapshot: Snapshot) -> str:
    """Flat table with the market inputs repeated on every row."""
    table = snapshot.chain.copy()
    table["symbol"] = snapshot.symbol
    table["spot"] = snapshot.spot
    table["spot_bid"] = snapshot.spot_bid
    table["spot_ask"] = snapshot.spot_ask
    table["quote_time"] = snapshot.quote_time.isoformat()
    table["expiration"] = snapshot.expiration.isoformat()
    table["european"] = snapshot.european
    table["dividend_yield"] = snapshot.dividend_yield
    table["rate"] = snapshot.rate
    return table.to_csv(index=False)


def load_csv(file) -> Snapshot:
    """Read a chain from CSV. Dates default to New York time and a 4 p.m. close."""
    table = pd.read_csv(file)
    missing = [column for column in CSV_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"The CSV is missing these columns: {', '.join(missing)}")
    if table.empty:
        raise ValueError("The CSV has no rows.")

    numeric = QUOTE_COLUMNS + ["spot"]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce")
    first = table.iloc[0]
    if not first["spot"] > 0:
        raise ValueError("The spot column must contain a positive price.")

    def read_time(text):
        time = pd.Timestamp(text)
        return time.tz_localize(NEW_YORK) if time.tz is None else time.tz_convert(NEW_YORK)

    expiration = read_time(first["expiration"])
    if expiration == expiration.normalize():
        expiration += pd.Timedelta(hours=16)

    spot = float(first["spot"])
    snapshot = Snapshot(
        symbol=str(first.get("symbol", "CSV data")),
        chain=table.dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True),
        spot=spot,
        spot_bid=float(first.get("spot_bid", spot * (1 - ASSUMED_HALF_SPREAD))),
        spot_ask=float(first.get("spot_ask", spot * (1 + ASSUMED_HALF_SPREAD))),
        quote_time=read_time(first["quote_time"]),
        expiration=expiration,
        european=str(first.get("european", False)).strip().lower() == "true",
        dividend_yield=float(first.get("dividend_yield", 0.0)),
        rate=float(first.get("rate", 0.04)),
    )
    if snapshot.years <= 0:
        raise ValueError("The expiration must be after the quote time.")
    return snapshot
