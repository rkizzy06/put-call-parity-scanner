"""
Put-call parity and box spread calculations.

Prices are per share. Names ending in "_usd" are dollars for one contract.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

CONTRACT_SIZE = 100

CONVERSION = "Conversion"  # sell call, buy put, buy stock, borrow PV(K)
REVERSAL = "Reversal"  # buy call, sell put, short stock, lend PV(K)

# Scan results
INSIDE_SPREAD = "Inside bid-ask"
LOST_TO_FEES = "Lost to fees"
EARLY_EXERCISE = "Early-exercise risk"
POSITIVE = "Positive after costs"


@dataclass
class Market:
    spot: float
    spot_bid: float
    spot_ask: float
    rate: float
    dividend_yield: float
    years: float
    european: bool


@dataclass
class Costs:
    option_fee: float = 0.65  # dollars per option contract
    stock_fee: float = 0.005  # dollars per share
    borrow_rate: float = 0.0025  # annual cost of shorting the stock


def present_value(amount, rate, years):
    return amount * np.exp(-rate * years)


def parity_value(spot, strike, rate, dividend_yield, years):
    """Theoretical C - P = S e^(-qT) - K e^(-rT)."""
    return present_value(spot, dividend_yield, years) - present_value(strike, rate, years)


def conversion_profit(quote, market):
    """Sell the call and buy the put, then hedge by buying the stock."""
    options = quote["call_bid"] - quote["put_ask"]
    hedge = parity_value(
        market.spot_ask, quote["strike"], market.rate, market.dividend_yield, market.years
    )
    return options - hedge


def reversal_profit(quote, market):
    """Buy the call and sell the put, then hedge by shorting the stock."""
    options = quote["call_ask"] - quote["put_bid"]
    hedge = parity_value(
        market.spot_bid, quote["strike"], market.rate, market.dividend_yield, market.years
    )
    return hedge - options


def conversion_fees(costs):
    """Two option legs and one stock leg."""
    return 2 * costs.option_fee / CONTRACT_SIZE + costs.stock_fee


def reversal_fees(market, costs):
    """Same legs, plus the cost of borrowing the stock to short it."""
    return conversion_fees(costs) + market.spot * costs.borrow_rate * market.years


# American options only satisfy S e^(-qT) - K <= C - P <= S - K e^(-rT).
# These are the profits if the option we sold is exercised at the worst time.


def conversion_worst_case(quote, market):
    """The short call is exercised and we miss the dividends we counted on."""
    strike_pv = present_value(quote["strike"], market.rate, market.years)
    return (quote["call_bid"] - quote["put_ask"]) - (market.spot_ask - strike_pv)


def reversal_worst_case(quote, market):
    """The short put is exercised today, so we pay K before earning interest on it."""
    stock_pv = present_value(market.spot_bid, market.dividend_yield, market.years)
    return (stock_pv - quote["strike"]) - (quote["call_ask"] - quote["put_bid"])


def get_status(gross, net, worst_case):
    if gross <= 0:
        return INSIDE_SPREAD
    if net <= 0:
        return LOST_TO_FEES
    if worst_case <= 0:
        return EARLY_EXERCISE
    return POSITIVE


def check_strike(quote, market, costs):
    """Compare one strike with parity and price the trade that would exploit it."""
    # Mid prices show the theoretical gap
    call_mid = (quote["call_bid"] + quote["call_ask"]) / 2
    put_mid = (quote["put_bid"] + quote["put_ask"]) / 2
    observed = call_mid - put_mid
    theoretical = parity_value(
        market.spot, quote["strike"], market.rate, market.dividend_yield, market.years
    )
    deviation = observed - theoretical

    # Bid and ask prices show what each trade would really make
    conversion_net = conversion_profit(quote, market) - conversion_fees(costs)
    reversal_net = reversal_profit(quote, market) - reversal_fees(market, costs)

    if deviation > 0:
        overpriced, strategy = "Call", CONVERSION
        gross, fees = conversion_profit(quote, market), conversion_fees(costs)
        worst_case = conversion_worst_case(quote, market) - fees
    else:
        overpriced, strategy = "Put", REVERSAL
        gross, fees = reversal_profit(quote, market), reversal_fees(market, costs)
        worst_case = reversal_worst_case(quote, market) - fees

    net = gross - fees
    if market.european:
        worst_case = net  # nobody can exercise early

    return {
        **quote,
        "observed": observed,
        "theoretical": theoretical,
        "deviation": deviation,
        # No-arbitrage band: a trade only makes money outside these limits
        "upper_limit": deviation - conversion_net,
        "lower_limit": deviation + reversal_net,
        "overpriced": overpriced,
        "strategy": strategy,
        "theoretical_profit_usd": abs(deviation) * CONTRACT_SIZE,
        "spread_cost_usd": (abs(deviation) - gross) * CONTRACT_SIZE,
        "fees_usd": fees * CONTRACT_SIZE,
        "net_profit_usd": net * CONTRACT_SIZE,
        "worst_case_usd": worst_case * CONTRACT_SIZE,
        "status": get_status(gross, net, worst_case),
    }


def check_years(years):
    if years <= 0:
        raise ValueError("Time to expiration must be positive. These options have expired.")


def keep_two_sided_quotes(chain):
    """A parity trade needs a real bid and ask on both options."""
    call_ok = (chain["call_bid"] > 0) & (chain["call_ask"] >= chain["call_bid"])
    put_ok = (chain["put_bid"] > 0) & (chain["put_ask"] >= chain["put_bid"])
    return chain[call_ok & put_ok]


def scan_parity(chain, market, costs):
    """Check every strike and return one row of results for each."""
    check_years(market.years)
    if chain.empty:
        raise ValueError("The option chain is empty.")
    quotes = keep_two_sided_quotes(chain).sort_values("strike")
    if quotes.empty:
        raise ValueError("No strike has a bid and an ask for both the call and the put.")

    results = [check_strike(quote, market, costs) for quote in quotes.to_dict("records")]
    return pd.DataFrame(results)


def implied_box_rate(price, width, years):
    """Solve price = width * e^(-rT) for r."""
    if price <= 0 or width <= 0:
        return np.nan
    return -np.log(price / width) / years


def analyze_box(low, high, market, costs):
    """
    Long box: buy call K1, sell call K2, buy put K2, sell put K1.

    With European options it always pays K2 - K1 at expiration, like a
    zero-coupon bond. Buying the box lends money and selling it borrows money.
    """
    check_years(market.years)
    width = high["strike"] - low["strike"]
    if width <= 0:
        raise ValueError("The lower strike must be below the higher strike.")

    fees = 4 * costs.option_fee / CONTRACT_SIZE
    fair_value = present_value(width, market.rate, market.years)
    buy_price = (low["call_ask"] - low["put_bid"]) - (high["call_bid"] - high["put_ask"])
    sell_price = (low["call_bid"] - low["put_ask"]) - (high["call_ask"] - high["put_bid"])
    mid_price = (buy_price + sell_price) / 2

    warning = None
    if not market.european:
        warning = (
            "These options are American. If you sell the box, the options you sold can be "
            "exercised early, so the borrowing rate and profit are not locked in."
        )

    return {
        "width": width,
        "fair_value": fair_value,
        "mid_price": mid_price,
        "buy_price": buy_price,
        "sell_price": sell_price,
        "mid_rate": implied_box_rate(mid_price, width, market.years),
        "lending_rate": implied_box_rate(buy_price + fees, width, market.years),
        "borrowing_rate": implied_box_rate(sell_price - fees, width, market.years),
        "buy_profit_usd": (fair_value - buy_price - fees) * CONTRACT_SIZE,
        "sell_profit_usd": (sell_price - fair_value - fees) * CONTRACT_SIZE,
        "warning": warning,
    }
