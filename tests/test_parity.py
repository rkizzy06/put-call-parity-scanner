"""Checks of the maths against values worked out independently."""

import sys
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import data
import parity
from parity import Costs, Market

NO_FEES = Costs(option_fee=0, stock_fee=0, borrow_rate=0)
SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_spx_2026-12-24.csv"


def make_market(**changes):
    values = dict(
        spot=100, spot_bid=100, spot_ask=100, rate=0.05,
        dividend_yield=0.02, years=0.5, european=True,
    )
    return Market(**{**values, **changes})


def black_scholes(spot, strike, rate, dividend_yield, years, volatility):
    """European call and put prices, computed separately from parity.py."""
    def cdf(x):
        return (1 + erf(x / sqrt(2))) / 2

    d1 = (log(spot / strike) + (rate - dividend_yield + volatility**2 / 2) * years) / (
        volatility * sqrt(years)
    )
    d2 = d1 - volatility * sqrt(years)
    stock_pv, strike_pv = spot * exp(-dividend_yield * years), strike * exp(-rate * years)
    call = stock_pv * cdf(d1) - strike_pv * cdf(d2)
    put = strike_pv * cdf(-d2) - stock_pv * cdf(-d1)
    return call, put


def make_chain(market, strikes, half_spread=0.0, call_shift=0.0):
    """Option chain at Black-Scholes prices, optionally with calls mispriced."""
    rows = []
    for strike in strikes:
        call, put = black_scholes(
            market.spot, strike, market.rate, market.dividend_yield, market.years, 0.25
        )
        call += call_shift
        rows.append(
            dict(
                strike=strike,
                call_bid=call - half_spread, call_ask=call + half_spread,
                put_bid=put - half_spread, put_ask=put + half_spread,
            )
        )
    return pd.DataFrame(rows)


def test_parity_value_by_hand():
    # 100 e^(-0.01) - 95 e^(-0.025) = 99.004983 - 92.654442
    assert parity.parity_value(100, 95, 0.05, 0.02, 0.5) == pytest.approx(6.350541, abs=1e-5)


def test_black_scholes_prices_show_no_arbitrage():
    market = make_market()
    scan = parity.scan_parity(make_chain(market, range(80, 125, 5), 0.05), market, Costs())
    assert np.allclose(scan["deviation"], 0, atol=1e-10)
    assert (scan["net_profit_usd"] < 0).all()


@pytest.mark.parametrize(
    "shift, strategy, overpriced",
    [(1.0, parity.CONVERSION, "Call"), (-1.0, parity.REVERSAL, "Put")],
)
def test_mispricing_direction_and_costs(shift, strategy, overpriced):
    market = make_market()
    costs = Costs(option_fee=0.65, stock_fee=0.01, borrow_rate=0)
    chain = make_chain(market, [100], half_spread=0.10, call_shift=shift)
    row = parity.scan_parity(chain, market, costs).iloc[0]

    assert (row["strategy"], row["overpriced"]) == (strategy, overpriced)
    assert row["theoretical_profit_usd"] == pytest.approx(100)
    assert row["spread_cost_usd"] == pytest.approx(20)  # two legs x $0.10 x 100
    assert row["fees_usd"] == pytest.approx(2.30)  # 2 x $0.65 + 100 x $0.01
    assert row["net_profit_usd"] == pytest.approx(77.70)
    assert row["status"] == parity.POSITIVE


def test_deviation_outside_band_exactly_when_profitable():
    market = make_market(spot_bid=99.98, spot_ask=100.02)
    for shift in np.linspace(-0.5, 0.5, 21):
        chain = make_chain(market, [95, 100, 105], 0.05, shift)
        scan = parity.scan_parity(chain, market, Costs())
        outside = (scan["deviation"] > scan["upper_limit"]) | (
            scan["deviation"] < scan["lower_limit"]
        )
        assert (outside == (scan["net_profit_usd"] > 0)).all()


def test_american_put_premium_is_flagged_as_exercise_risk():
    # Deep in-the-money American put at its exercise value, call nearly worthless.
    market = make_market(dividend_yield=0, european=False)
    chain = pd.DataFrame(
        [dict(strike=150, call_bid=0.01, call_ask=0.02, put_bid=50.0, put_ask=50.1)]
    )
    row = parity.scan_parity(chain, market, NO_FEES).iloc[0]
    assert row["net_profit_usd"] > 0
    assert row["status"] == parity.EARLY_EXERCISE


def test_box_spread():
    market = make_market()
    scan = parity.scan_parity(make_chain(market, [90, 110], 0.05), market, Costs())
    box = parity.analyze_box(scan.iloc[0], scan.iloc[1], market, Costs())
    assert box["mid_price"] == pytest.approx(20 * exp(-0.025))
    assert box["mid_rate"] == pytest.approx(0.05)
    # Four half-spreads each way, so you lend below r and borrow above it.
    assert box["buy_price"] - box["sell_price"] == pytest.approx(0.40)
    assert box["lending_rate"] < 0.05 < box["borrowing_rate"]
    assert box["buy_profit_usd"] < 0 and box["sell_profit_usd"] < 0
    assert box["warning"] is None


def test_american_box_warns_about_early_exercise():
    market = make_market(european=False)
    chain = make_chain(market, [90, 110], 0.05)
    box = parity.analyze_box(chain.iloc[0], chain.iloc[1], market, Costs())
    assert "exercised early" in box["warning"]


def test_empty_chain_and_expired_options_are_rejected():
    chain = make_chain(make_market(), [90, 110], 0.05)
    with pytest.raises(ValueError, match="chain is empty"):
        parity.scan_parity(chain.iloc[:0], make_market(), Costs())
    for years in [0, -0.1]:
        expired = make_market(years=years)
        with pytest.raises(ValueError, match="expired"):
            parity.scan_parity(chain, expired, Costs())
        with pytest.raises(ValueError, match="expired"):
            parity.analyze_box(chain.iloc[0], chain.iloc[1], expired, Costs())


def test_strikes_without_two_sided_quotes_are_dropped():
    market = make_market()
    chain = make_chain(market, [95, 100, 105], 0.05)
    chain.loc[0, "call_bid"] = 0
    assert list(parity.scan_parity(chain, market, Costs())["strike"]) == [100, 105]


def test_calls_and_puts_pair_only_within_a_contract_type():
    def options(symbols, strikes):
        return pd.DataFrame(
            dict(
                contractSymbol=symbols, strike=strikes, bid=1.0, ask=1.1, volume=1,
                openInterest=1, lastTradeDate=pd.Timestamp("2026-12-22 15:00", tz="UTC"),
            )
        )

    calls = options(["SPX270115C00100000", "SPXW270115C00105000", "SPXW270115C00110000"], [100, 105, 110])
    puts = options(["SPXW270115P00100000", "SPXW270115P00105000", "SPXW270115P00110000"], [100, 105, 110])
    chain = data.pair_calls_and_puts(calls, puts, pd.Timestamp("2026-12-24 13:00", tz="America/New_York"))
    assert list(chain["strike"]) == [105, 110]  # SPX call never meets the SPXW put
    assert list(chain["days_since_trade"]) == [2, 2]


def test_sample_csv_round_trip(tmp_path):
    original = data.load_csv(SAMPLE)
    copy_path = tmp_path / "copy.csv"
    copy_path.write_text(data.snapshot_to_csv(original))
    copy = data.load_csv(copy_path)
    assert (copy.spot, copy.years, copy.european) == (original.spot, original.years, True)
    pd.testing.assert_frame_equal(copy.chain, original.chain)


def test_csv_with_missing_columns_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("strike,call_bid\n100,1\n")
    with pytest.raises(ValueError, match="missing these columns"):
        data.load_csv(path)
