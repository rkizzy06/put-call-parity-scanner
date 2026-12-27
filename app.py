"""Streamlit dashboard. Run with: streamlit run app.py"""

from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import data
import parity

SAMPLE_FILE = Path(__file__).parent / "data" / "sample_spx_2026-12-24.csv"
SYMBOLS = ["^SPX", "^XSP", "SPY", "QQQ", "AAPL", "MSFT", "KO"]
STATUS_HELP = (
    "Inside bid-ask: gone once you buy at the ask and sell at the bid. "
    "Lost to fees: survives the spread but not the fees. "
    "Early-exercise risk: only works if nobody exercises early. "
    "Positive after costs: passes every check."
)

st.set_page_config(page_title="Put-Call Parity Arbitrage Scanner", layout="wide")

get_expirations = st.cache_data(ttl=3600, show_spinner=False)(data.get_expirations)
load_yahoo = st.cache_data(ttl=300, show_spinner="Downloading option chain...")(data.load_yahoo)


def default_expiration(expirations):
    """First monthly expiration (third Friday) at least 30 days out."""
    for i, day in enumerate(pd.to_datetime(expirations)):
        monthly = day.weekday() == 4 and 15 <= day.day <= 21
        if monthly and day >= pd.Timestamp.now() + pd.Timedelta(days=30):
            return i
    return 0


def choose_snapshot():
    source = st.sidebar.radio("Data source", ["Yahoo Finance", "Upload CSV", "Saved sample"])
    try:
        if source == "Saved sample":
            return data.load_csv(SAMPLE_FILE)
        if source == "Upload CSV":
            file = st.sidebar.file_uploader("Option chain CSV", type="csv")
            if file is None:
                st.info("Required columns: " + ", ".join(data.CSV_COLUMNS))
                st.stop()
            return data.load_csv(file)

        symbol = st.sidebar.selectbox("Underlying", SYMBOLS, accept_new_options=True)
        symbol = symbol.upper().strip()
        expirations = get_expirations(symbol)
        expiration = st.sidebar.selectbox(
            "Expiration", expirations, index=default_expiration(expirations)
        )
        return load_yahoo(symbol, expiration)
    except Exception as error:  # network problems, unknown symbols, malformed files
        st.error(f"Could not load the option chain. {error}")
        st.stop()


def percent_input(label, value, **options):
    return st.sidebar.number_input(label, value=round(value * 100, 2), step=0.05, **options) / 100


def dollars(value):
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}"


def number_columns(names, number_format):
    return {name: st.column_config.NumberColumn(format=number_format) for name in names}


st.title("Put-Call Parity Arbitrage Scanner")
snapshot = choose_snapshot()

st.sidebar.subheader("Assumptions")
rate = percent_input("Risk-free rate (%)", snapshot.rate)
dividend_yield = percent_input("Dividend yield (%)", snapshot.dividend_yield)
costs = parity.Costs(
    option_fee=st.sidebar.number_input("Option fee ($ per contract)", 0.0, value=0.65, step=0.05),
    stock_fee=st.sidebar.number_input(
        "Stock fee ($ per share)", 0.0, value=0.005, step=0.001, format="%.3f"
    ),
    borrow_rate=percent_input("Stock borrow cost (% per year)", 0.0025, min_value=0.0),
)

st.sidebar.subheader("Filters")
window = st.sidebar.slider("Strikes within % of spot", 2, 50, 10) / 100
max_trade_age = st.sidebar.slider(
    "Max days since last trade", 0, 30, 0,
    help="Removes stale quotes. 0 means both options traded on the quote date.",
)

market = parity.Market(
    spot=snapshot.spot, spot_bid=snapshot.spot_bid, spot_ask=snapshot.spot_ask,
    rate=rate, dividend_yield=dividend_yield, years=snapshot.years, european=snapshot.european,
)
chain = snapshot.chain[(snapshot.chain["strike"] / market.spot - 1).abs() <= window]


st.header("Market Overview", divider="gray")

is_live = pd.Timestamp.now(tz=data.NEW_YORK) - snapshot.quote_time < pd.Timedelta(minutes=30)
st.caption(
    f"{snapshot.symbol} · {'European' if market.european else 'American'}-style options · "
    f"Quotes from {snapshot.quote_time:%b %d, %Y %H:%M} ET{'' if is_live else ' (not live)'}"
)
columns = st.columns([1, 1.3, 1, 1, 1])
columns[0].metric("Underlying price", dollars(market.spot))
columns[1].metric("Expiration", f"{snapshot.expiration:%b %d, %Y}")
columns[2].metric("Days to expiration", f"{market.years * 365:.0f}")
columns[3].metric("Risk-free rate", f"{rate:.2%}")
columns[4].metric("Dividend yield", f"{dividend_yield:.2%}")

chain_labels = {
    "call_volume": "Call volume", "call_open_interest": "Call OI",
    "call_bid": "Call bid", "call_ask": "Call ask", "strike": "Strike",
    "put_bid": "Put bid", "put_ask": "Put ask",
    "put_volume": "Put volume", "put_open_interest": "Put OI",
}
shown = [name for name in chain_labels if name in chain.columns]
st.dataframe(
    chain[shown].rename(columns=chain_labels), hide_index=True, height=300,
    column_config=number_columns(["Call bid", "Call ask", "Strike", "Put bid", "Put ask"], "%.2f")
    | number_columns(["Call volume", "Call OI", "Put volume", "Put OI"], "%d"),
)
st.download_button(
    "Download CSV", data.snapshot_to_csv(snapshot), mime="text/csv",
    file_name=f"{snapshot.symbol.strip('^')}_{snapshot.expiration:%Y-%m-%d}.csv",
)


st.header("Arbitrage Scanner", divider="gray")

recent = data.keep_recent_trades(chain, max_trade_age)
if recent.empty:
    st.info("No strikes pass the filters. Try allowing older trades or a wider strike range.")
    st.stop()
try:
    scan = parity.scan_parity(recent, market, costs)
except ValueError as error:
    st.info(str(error))
    st.stop()

candidates = (scan["status"] == parity.POSITIVE).sum()
flagged = (scan["status"] == parity.EARLY_EXERCISE).sum()
columns = st.columns(4)
columns[0].metric("Strikes tested", f"{len(scan)} of {len(chain)}")
columns[1].metric("Median deviation", dollars(scan["deviation"].abs().median()))
columns[2].metric("Early-exercise risk", flagged)
columns[3].metric("Positive after costs", candidates)

scan_labels = {
    "strike": "Strike", "observed": "Observed C - P", "theoretical": "Theoretical C - P",
    "deviation": "Deviation", "overpriced": "Overpriced", "strategy": "Strategy",
    "theoretical_profit_usd": "Theoretical profit", "spread_cost_usd": "Bid-ask cost",
    "fees_usd": "Fees", "net_profit_usd": "Net profit", "status": "Status",
}
row_colors = {parity.POSITIVE: "#d5f5e3", parity.EARLY_EXERCISE: "#fdf0e3"}


def shade_row(row):
    color = row_colors.get(row["Status"])
    return [f"background-color: {color}" if color else ""] * len(row)


results = scan[list(scan_labels)].rename(columns=scan_labels)
st.dataframe(
    results.sort_values("Net profit", ascending=False).style.apply(shade_row, axis=1),
    hide_index=True, height=360,
    column_config=number_columns(
        ["Strike", "Observed C - P", "Theoretical C - P", "Deviation"], "%.2f"
    )
    | number_columns(["Theoretical profit", "Bid-ask cost", "Fees", "Net profit"], "dollar")
    | {"Status": st.column_config.TextColumn(help=STATUS_HELP)},
)
note = "Profits are per contract in today's dollars."
if not market.european:
    note += " These options are American, so European parity is only approximate here."
st.caption(note)

st.subheader("Box spread")
strikes = scan["strike"].tolist()
columns = st.columns(2)
low = columns[0].selectbox("Lower strike", strikes, index=None, placeholder="Choose a strike")
high = columns[1].selectbox("Higher strike", strikes, index=None, placeholder="Choose a strike")

if low and high and low >= high:
    st.info("The lower strike must be below the higher strike.")
elif low and high:
    by_strike = scan.set_index("strike", drop=False)
    box = parity.analyze_box(by_strike.loc[low], by_strike.loc[high], market, costs)
    columns = st.columns(4)
    columns[0].metric("Benchmark rate", f"{rate:.2%}")
    columns[1].metric("Box rate at mid", f"{box['mid_rate']:.2%}")
    columns[2].metric(
        "Lending rate", f"{box['lending_rate']:.2%}", help="Buy the box at the ask, after fees."
    )
    columns[3].metric(
        "Borrowing rate", f"{box['borrowing_rate']:.2%}", help="Sell the box at the bid, after fees."
    )
    columns = st.columns(4)
    columns[0].metric("Fair value", dollars(box["fair_value"]), help="Per share.")
    columns[1].metric("Mid price", dollars(box["mid_price"]), help="Per share.")
    columns[2].metric("Profit from buying", dollars(box["buy_profit_usd"]))
    columns[3].metric("Profit from selling", dollars(box["sell_profit_usd"]))
    if box["warning"]:
        st.caption(box["warning"])


st.header("Visual Analysis", divider="gray")

st.pyplot(charts.plot_deviations(scan, market.spot))
st.pyplot(charts.plot_theory_vs_market(scan))
