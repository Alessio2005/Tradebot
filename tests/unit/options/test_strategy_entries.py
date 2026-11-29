"""Entryregels per strategie (detailontwerp 7.4): welke combo, hoeveel, en wanneer niets."""
from __future__ import annotations

import dataclasses
import math
from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from tests.unit.options.helpers import NOW
from tests.unit.options.market_helpers import (
    CFG,
    HIGH_IV,
    LOW_IV,
    cached_chain,
    make_chain,
    market,
    open_position,
)
from tradebot.options.contracts import Right
from tradebot.options.events import Events
from tradebot.options.iv_metrics import IVRStatus
from tradebot.options.positions import (
    Book,
    Leg,
    MarketState,
    PositionStatus,
    StrategyPosition,
    Trend,
)
from tradebot.options.pricing.implied_vol import IVStatus
from tradebot.options.strategies.common import rules_from_config
from tradebot.options.strategies.credit import CreditSpread, IronCondor
from tradebot.options.strategies.debit import CalendarSpread, DebitVertical, LongVol
from tradebot.options.strategies.income import CashSecuredPut, CoveredCall
from tradebot.options.strategies.registry import build_strategies
from tradebot.options.strategies.short_vol import (
    STRESS_MOVE,
    ShortVol,
    position_stress_loss_usd,
    stress_loss,
)
from tradebot.options.strategies.wheel import Wheel
from tradebot.options.vol_regime import RVForecast, VolRegime, VolState
from tradebot.schemas.options import CalendarSpreadConfig
from tradebot.utils.failfast import ConfigContractError

RULES = rules_from_config(CFG)
S = CFG.strategies
RICH = 1_000_000.0
NARROW = make_chain(strikes=tuple(float(k) for k in range(98, 103)))


def cs(**kw):
    return CreditSpread(S.credit_spread.model_copy(update=kw), RULES)


def legs_of(c):
    return [(leg.contract.expiry, leg.contract.strike, leg.contract.right, leg.ratio)
            for leg in c.legs]


# --- credit spread -------------------------------------------------------------------------

def test_credit_spread_follows_the_trend():
    (bull,) = cs().scan(market(trend=Trend.UP), Book())
    e = date(2026, 12, 31)
    assert legs_of(bull) == [(e, 95.0, Right.PUT, -1), (e, 94.0, Right.PUT, 1)]
    assert bull.max_loss == pytest.approx((1 - bull.net_credit) * 100 * bull.quantity)
    assert bull.rank_score == pytest.approx(bull.net_credit / (1 - bull.net_credit))
    assert bull.quantity == math.floor(500 / ((1 - bull.net_credit) * 100))
    assert "bull_put" in bull.rule_trace and "iv:high:ivr:ok" in bull.rule_trace
    (bear,) = cs().scan(market(trend=Trend.DOWN), Book())
    assert legs_of(bear)[0][2] is Right.CALL and "bear_call" in bear.rule_trace
    assert cs().scan(market(trend=Trend.FLAT), Book()) == []


@pytest.mark.parametrize(("strategy", "m"), [
    (lambda: cs(dte=(300, 400)), market),                       # geen expiratie
    (cs, lambda: market(events=Events("TST", None))),           # events oud
    (cs, lambda: market(iv=LOW_IV)),                            # IV te laag
    (lambda: cs(short_delta=(0.10, 0.12)), lambda: market(NARROW)),       # geen short
    (lambda: cs(min_credit_frac_width=0.99), market),           # geen breedte
    (lambda: cs(min_credit_frac_width=0.99, wing_width_strikes=(1, 100)),
     market),                                                   # strikes op
    (cs, lambda: market(capital=1_000.0)),                      # sizing 0
])
def test_credit_spread_skips(strategy, m):
    assert strategy().scan(m(), Book()) == []


def test_credit_spread_side_put_ignores_the_trend_and_any_skips_the_iv_rule():
    """Blauwdruk 2026-11-29: alleen de bull put, ook zonder trend en zonder IV-voorwaarde
    (red-team: trend en IVR voorspellen de uitkomst niet)."""
    for t in (Trend.FLAT, Trend.DOWN, None):
        m = market(iv=LOW_IV, trend=Trend.FLAT)
        m = dataclasses.replace(m, trend={} if t is None else {"TST": t},
                                iv={} if t is None else m.iv)
        (c,) = cs(side="put", iv_condition="any").scan(m, Book())
        assert legs_of(c)[0][2] is Right.PUT and "iv:any" in c.rule_trace
    (bear,) = cs(side="call").scan(market(trend=Trend.UP), Book())
    assert legs_of(bear)[0][2] is Right.CALL
    assert cs().scan(dataclasses.replace(market(), trend={}), Book()) == []
    assert "trend:none" in cs(side="put").scan(dataclasses.replace(market(), trend={}),
                                                Book())[0].rule_trace


def test_credit_spread_width_as_a_fraction_of_spot():
    (c,) = cs(wing_width_frac_spot=0.03, min_credit_frac_width=0.05).scan(market(trend=Trend.UP), Book())
    (short, long_) = legs_of(c)
    assert short[1] - long_[1] == pytest.approx(3.0) and "width:3" in c.rule_trace
    # Bij gelijke afstand de smalste: 2,5 ligt even ver van 2 als van 3.
    (half,) = cs(wing_width_frac_spot=0.025, min_credit_frac_width=0.05).scan(market(trend=Trend.UP), Book())
    assert legs_of(half)[0][1] - legs_of(half)[1][1] == pytest.approx(2.0)
    assert cs(wing_width_frac_spot=0.03, min_credit_frac_width=0.99).scan(
        market(trend=Trend.UP), Book()) == []
    lowest = make_chain(strikes=(95.0, 100.0, 105.0))
    assert cs(wing_width_frac_spot=0.03, short_delta=(0.01, 0.99), min_credit_frac_width=0.0,
              short_delta_target=0.01).scan(market(lowest, trend=Trend.UP), Book()) == []


def test_credit_spread_laddering_caps_open_positions_and_spaces_entries():
    (c,) = cs().scan(market(trend=Trend.UP), Book())
    week_ago = open_position(c, NOW - timedelta(days=7), "a")
    today = open_position(c, NOW, "b")
    closed = open_position(c, NOW, "c", status=PositionStatus.CLOSED)
    other = dataclasses.replace(open_position(c, NOW, "d"), strategy="iron_condor")
    up = market(trend=Trend.UP)
    assert cs(entry_spacing_days=7).scan(up, Book((week_ago, closed, other))) != []
    assert cs(entry_spacing_days=7).scan(up, Book((today,))) == []
    assert cs(entry_spacing_days=7).scan(up, Book(pending_entries=(today,))) == []
    assert cs(max_open_per_underlying=2).scan(up, Book((week_ago,))) != []
    assert cs(max_open_per_underlying=1).scan(up, Book((week_ago,))) == []


def test_credit_spread_without_the_itm_stop():
    (c,) = cs().scan(market(trend=Trend.UP), Book())
    pos = open_position(c)
    deep = market(cached_chain(spot=94.0), trend=Trend.UP)
    wide = {"stop_loss_multiple_credit": 100.0}           # de stop mag niet eerst beslissen
    assert [a.reason for a in cs(**wide).manage(pos, deep)] == ["short_itm"]
    assert [a.reason for a in cs(itm_stop_frac=None, **wide).manage(pos, deep)] == []


# --- iron condor ---------------------------------------------------------------------------

def ic(**kw):
    return IronCondor(S.iron_condor.model_copy(update=kw), RULES)


def test_iron_condor_has_equal_wings_and_one_sided_max_loss():
    (c,) = ic().scan(market(trend=Trend.FLAT), Book())
    strikes = [leg[1] for leg in legs_of(c)]
    assert [leg[3] for leg in legs_of(c)] == [1, -1, -1, 1]
    assert strikes[1] - strikes[0] == strikes[3] - strikes[2] == 5.0
    assert c.max_loss == pytest.approx((5.0 - c.net_credit) * 100 * c.quantity)
    assert "wing_strikes:5" in c.rule_trace


@pytest.mark.parametrize("kw", [
    dict(dte=(300, 400)), dict(iv_condition="low"), dict(short_delta=0.9),
    dict(wing_width_strikes=(40, 50)), dict(min_credit_frac_width=0.99),
])
def test_iron_condor_skips(kw):
    assert ic(**kw).scan(market(), Book()) == []


def test_iron_condor_skips_without_budget_or_fresh_events():
    assert ic().scan(market(capital=5_000.0), Book()) == []
    assert ic().scan(market(events=Events("TST", None)), Book()) == []


# --- debit vertical ------------------------------------------------------------------------

def dv(**kw):
    return DebitVertical(S.debit_vertical.model_copy(update=kw), RULES)


def _natural_debit(c):
    """Ask bij kopen, bid bij verkopen, uit de testketen."""
    chain = cached_chain()
    total = 0.0
    for leg in c.legs:
        o = chain.find(leg.contract.expiry, leg.contract.strike, leg.contract.right)
        total += leg.ratio * (o.quote.ask if leg.ratio > 0 else o.quote.bid)
    return total


def test_debit_vertical_follows_the_trend_and_caps_the_debit():
    (bull,) = dv().scan(market(iv=LOW_IV, trend=Trend.UP), Book())
    (lng, sht) = legs_of(bull)
    assert lng[2] is Right.CALL and lng[3] == 1 and sht[1] > lng[1]
    width = sht[1] - lng[1]
    debit = -bull.net_credit
    assert 0 < debit <= 0.5 * width
    natural = _natural_debit(bull)
    assert natural > debit                                  # N19: het risico is het natural-debit
    assert bull.max_loss == pytest.approx(natural * 100 * bull.quantity)
    assert bull.rank_score == pytest.approx((width - debit) / debit)
    (bear,) = dv().scan(market(iv=LOW_IV, trend=Trend.DOWN), Book())
    assert legs_of(bear)[0][2] is Right.PUT and legs_of(bear)[1][1] < legs_of(bear)[0][1]
    assert dv().scan(market(iv=LOW_IV, trend=Trend.FLAT), Book()) == []


def test_debit_vertical_skips():
    low = market(iv=LOW_IV)
    assert dv().scan(market(iv=HIGH_IV), Book()) == []
    assert dv(dte=(300, 400)).scan(low, Book()) == []
    assert dv(long_delta=(0.95, 0.99)).scan(low, Book()) == []
    assert dv(max_debit_frac_width=0.01).scan(low, Book()) == []
    assert dv().scan(market(iv=LOW_IV, capital=2_000.0), Book()) == []
    assert dv(max_debit_frac_width=0.01).scan(market(NARROW, iv=LOW_IV), Book()) == []


# --- calendar ------------------------------------------------------------------------------

def cal(**kw):
    return CalendarSpread(S.calendar_spread.model_copy(update=kw), RULES)


def test_calendar_sells_near_and_buys_far_at_the_forward():
    (c,) = cal().scan(market(iv=LOW_IV), Book())
    (near, far) = legs_of(c)
    assert near[3] == -1 and far[3] == 1 and near[1] == far[1] == 100.0
    assert near[0] == date(2026, 12, 18) and far[0] == date(2027, 2, 19)
    assert c.net_credit < 0 and c.rank_score > 0 and "ivp:ivr:ok" in c.rule_trace


def _iv(**kw):
    return dataclasses.replace(LOW_IV, **kw)


@pytest.mark.parametrize(("iv", "ok"), [
    (_iv(ivp=80.0), False),
    (_iv(term_slope=None), False),
    (_iv(term_slope=-0.01), False),
    (_iv(status=IVRStatus.INSUFFICIENT_HISTORY, ivr=None, ivp=None, iv_rv_ratio=0.9), True),
    (_iv(status=IVRStatus.INSUFFICIENT_HISTORY, ivr=None, ivp=None, iv_rv_ratio=1.1), False),
    (_iv(status=IVRStatus.INSUFFICIENT_HISTORY, ivr=None, ivp=None, iv_rv_ratio=None), False),
])
def test_calendar_iv_conditions(iv, ok):
    assert bool(cal().scan(market(iv=iv), Book())) is ok


def test_calendar_fallback_can_be_off_and_iv_can_be_missing():
    fb = _iv(status=IVRStatus.INSUFFICIENT_HISTORY, ivr=None, ivp=None, iv_rv_ratio=0.9)
    off = dataclasses.replace(RULES, iv=dataclasses.replace(RULES.iv, fallback_enabled=False))
    strat = CalendarSpread(S.calendar_spread, off)
    assert strat.scan(market(iv=fb), Book()) == []
    m = market()
    assert cal().scan(dataclasses.replace(m, iv={}), Book()) == []


# --- calendar: forward-vol ---------------------------------------------------------------

def _term_chain(near_iv: float, far_iv: float):
    near = date(2026, 12, 18)
    return make_chain(vol=lambda k, e: near_iv if e == near else far_iv)


def _fv_market(chain, rv: float | None, iv=HIGH_IV):
    f = RVForecast(rv, rv, rv, rv) if rv is not None else None
    state = {"TST": VolState(VolRegime.CHEAP, 0.25, f, 0.01, "test")}
    return dataclasses.replace(market(chain, iv=iv), vol=state)


FWD = _term_chain(0.30, 0.25)      # σ_f ≈ 0,228 (near 24 d, far 87 d)


@pytest.mark.parametrize(("rv", "expected"), [
    (0.26, True),       # σ_f ≤ σ(gap) en IV₁ 0,30 ≥ 1,05 × 0,26
    (0.20, False),      # σ_f 0,228 > 0,20
    (0.30, False),      # IV₁ 0,30 < 1,05 × 0,30
    (None, False),      # geen RV-verwachting
])
def test_calendar_forward_vol_rule(rv, expected):
    # HIGH_IV laat de IVP-regel falen: alleen de forward-vol-route kan toelaten
    cands = cal(entry_rule="forward_vol").scan(_fv_market(FWD, rv), Book())
    assert bool(cands) is expected
    if expected:
        assert "fwd:ok" in cands[0].rule_trace and "ivp:ivr:ok" not in cands[0].rule_trace
    assert cal().scan(_fv_market(FWD, rv), Book()) == []        # standaard: alleen IVP


def test_calendar_forward_vol_needs_vol_state_and_iv():
    assert cal(entry_rule="forward_vol").scan(market(FWD), Book()) == []
    no_put = dataclasses.replace(FWD, options=tuple(
        o for o in FWD.options
        if not (o.contract.expiry == date(2027, 2, 19) and o.contract.right is Right.PUT)))
    assert cal(entry_rule="forward_vol").scan(_fv_market(no_put, 0.26), Book()) == []
    no_iv = dataclasses.replace(FWD, options=tuple(
        dataclasses.replace(o, iv_mid=dataclasses.replace(o.iv_mid, status=IVStatus.NO_QUOTE))
        if o.contract.expiry == date(2026, 12, 18) else o for o in FWD.options))
    strat = cal(entry_rule="forward_vol")
    assert strat._fwd_trace(_fv_market(no_iv, 0.26), no_iv, "TST", date(2026, 12, 18),
                            date(2027, 2, 19)) == "fwd:no_iv"
    assert strat.scan(_fv_market(no_iv, 0.26), Book()) == []


def test_calendar_forward_vol_negative_forward_variance_is_refused():
    inverted = _term_chain(0.50, 0.20)          # σ₂²T₂ < σ₁²T₁
    strat = cal(entry_rule="forward_vol")
    m = _fv_market(inverted, 0.60)
    assert strat._fwd_trace(m, inverted, "TST", date(2026, 12, 18),
                            date(2027, 2, 19)) == "fwd:neg_var"
    assert strat.scan(m, Book()) == []


def test_calendar_forward_vol_without_a_gap_between_the_expiries():
    strat = cal(entry_rule="forward_vol")
    m = _fv_market(FWD, 0.26)
    near = date(2026, 12, 18)
    assert strat._fwd_trace(m, FWD, "TST", near, near) == "fwd:no_gap"        # geen deling door 0
    assert strat._fwd_trace(m, FWD, "TST", date(2027, 2, 19), near) == "fwd:no_gap"
    with pytest.raises(ValidationError, match="helemaal vóór long_dte"):
        CalendarSpreadConfig(long_dte=(30, 90))                 # short_dte (20, 35) overlapt


def test_calendar_either_rule_traces_which_route_holds():
    either = cal(entry_rule="either")
    (fwd_only,) = either.scan(_fv_market(FWD, 0.26), Book())                 # IVP faalt
    assert "fwd:ok" in fwd_only.rule_trace and "ivp:ivr:ok" not in fwd_only.rule_trace
    (ivp_only,) = either.scan(_fv_market(FWD, None, iv=LOW_IV), Book())      # geen RV
    assert "ivp:ivr:ok" in ivp_only.rule_trace and "fwd:ok" not in ivp_only.rule_trace
    (both,) = either.scan(_fv_market(FWD, 0.26, iv=LOW_IV), Book())
    assert {"ivp:ivr:ok", "fwd:ok"} <= set(both.rule_trace)
    assert either.scan(_fv_market(FWD, 0.20), Book()) == []                  # geen van beide


def test_calendar_skips():
    ch = cached_chain()
    no_far = dataclasses.replace(ch, options=tuple(
        o for o in ch.options if not (o.contract.expiry == date(2027, 2, 19)
                                      and o.contract.strike == 100.0)))
    no_greeks = dataclasses.replace(ch, options=tuple(
        dataclasses.replace(o, greeks=None) if o.contract.expiry == date(2026, 12, 18) else o
        for o in ch.options))
    assert cal().scan(market(no_far, iv=LOW_IV), Book()) == []
    assert cal().scan(market(no_greeks, iv=LOW_IV), Book()) == []
    assert cal(short_dte=(300, 400)).scan(market(iv=LOW_IV), Book()) == []
    assert cal().scan(market(iv=LOW_IV, capital=1_000.0), Book()) == []
    only_far = dataclasses.replace(ch, options=tuple(
        o for o in ch.options if o.contract.expiry != date(2026, 12, 18)
        or o.contract.right is Right.PUT))
    assert cal().scan(market(only_far, iv=LOW_IV), Book()) == []


# --- long straddle / strangle --------------------------------------------------------------

def lv(**kw):
    return LongVol(S.long_straddle_strangle.model_copy(update=kw), RULES)


def test_long_straddle_before_earnings():
    earn = date(2026, 12, 4)                                     # over 10 dagen
    m = market(iv=HIGH_IV, events=Events("TST", NOW.date(), (earn,)), capital=RICH)
    (c,) = lv().scan(m, Book())
    (put, call) = legs_of(c)
    assert c.variant == "earnings" and put[1] == call[1] == 100.0
    assert put[0] == date(2026, 12, 18) and put[3] == call[3] == 1   # eerste na earnings, DTE ≥ 14
    assert c.rank_score > 0 and f"earnings:{earn.isoformat()}" in c.rule_trace


def test_long_strangle_on_low_iv():
    (c,) = lv(style="strangle").scan(market(iv=LOW_IV, capital=RICH), Book())
    (put, call) = legs_of(c)
    assert c.variant == "low_iv" and put[1] < 100.0 < call[1] and put[0] == date(2026, 12, 31)


@pytest.mark.parametrize(("strategy", "m"), [
    (lv, lambda: market(iv=HIGH_IV, capital=RICH)),             # niets te doen
    (lambda: lv(low_iv_variant=False), lambda: market(iv=LOW_IV, capital=RICH)),
    (lambda: lv(low_iv_dte=(300, 400)), lambda: market(iv=LOW_IV, capital=RICH)),
    (lv, lambda: market(iv=LOW_IV, events=Events("TST", None), capital=RICH)),
    (lambda: lv(style="strangle", strangle_delta=(0.97, 0.98)),
     lambda: market(iv=LOW_IV, capital=RICH)),
    (lv, lambda: market(iv=LOW_IV)),                            # sizing 0
    (lambda: lv(earnings_min_dte=300, low_iv_variant=False),
     lambda: market(events=Events("TST", NOW.date(), (date(2026, 12, 4),)), capital=RICH)),
    (lambda: lv(low_iv_variant=False),
     lambda: market(events=Events("TST", NOW.date(), (date(2027, 1, 30),)), capital=RICH)),
])
def test_long_vol_skips(strategy, m):
    assert strategy().scan(m(), Book()) == []


def test_long_vol_skips_without_greeks():
    ch = cached_chain()
    bare = dataclasses.replace(ch, options=tuple(dataclasses.replace(o, greeks=None)
                                                 for o in ch.options))
    assert lv().scan(market(bare, iv=LOW_IV, capital=RICH), Book()) == []


# --- cash-secured put, covered call en wheel ------------------------------------------------

def csp(**kw):
    return CashSecuredPut(S.cash_secured_put.model_copy(update=kw), RULES, ("TST",))


def cc(**kw):
    return CoveredCall(S.covered_call.model_copy(update=kw), RULES, ("TST",))


def test_csp_reserves_cash_and_does_not_size_at_25k():
    rich = market(capital=RICH)
    (c,) = csp().scan(rich, Book(cash_usd=20_000.0))
    (leg,) = legs_of(c)
    assert leg[2] is Right.PUT and leg[3] == -1
    assert c.quantity == int(20_000 // (leg[1] * 100))
    assert c.max_loss == pytest.approx(leg[1] * 100 * c.quantity)
    assert csp().scan(market(), Book(cash_usd=1e9)) == []          # 25k: sizing 0
    assert csp().scan(rich, Book()) == []                          # geen cash
    assert CashSecuredPut(S.cash_secured_put, RULES, ()).scan(rich, Book(cash_usd=1e9)) == []
    assert csp().scan(market(iv=LOW_IV, capital=RICH), Book(cash_usd=1e9)) == []
    assert csp(dte=(300, 400)).scan(rich, Book(cash_usd=1e9)) == []
    assert csp(delta=(0.10, 0.12)).scan(market(NARROW, capital=RICH), Book(cash_usd=1e9)) == []


def _short_call(qty: int) -> StrategyPosition:
    k = next(o.contract for o in cached_chain().options if o.contract.right is Right.CALL)
    return StrategyPosition("c", "covered_call", "TST", (Leg(k, "TST", -qty, 1.0),), NOW,
                            qty, 100.0 * qty, 1.0)


def test_covered_call_needs_free_shares_above_the_cost_basis():
    rich = market(capital=100 * RICH)
    book = Book(shares={"TST": 300}, cost_basis={"TST": 104.0})
    (c,) = cc().scan(rich, book)
    (leg,) = legs_of(c)
    assert leg[2] is Right.CALL and leg[1] >= 104.0 and c.quantity == 3
    covered = dataclasses.replace(book, positions=(_short_call(2),))
    assert cc().scan(rich, covered)[0].quantity == 1
    assert cc().scan(rich, dataclasses.replace(book, positions=(_short_call(3),))) == []
    assert cc().scan(rich, Book()) == []
    assert cc().scan(market(), book) == []                          # 25k: sizing 0
    assert cc(dte=(300, 400)).scan(rich, book) == []
    assert cc().scan(rich, dataclasses.replace(book, cost_basis={"TST": 500.0})) == []


def test_wheel_scans_by_phase():
    w = Wheel(csp(), cc())
    rich = market(capital=RICH)
    book = Book(shares={"TST": 100}, cash_usd=1e7, cost_basis={"TST": 90.0})
    (idle,) = w.scan(rich, book)
    assert idle.strategy == "wheel" and idle.variant == "csp"
    (shares,) = w.scan(rich, dataclasses.replace(book, wheel_phase={"TST": "shares"}))
    assert shares.variant == "cc"
    assert w.scan(rich, dataclasses.replace(book, wheel_phase={"TST": "csp"})) == []


# --- short straddle / strangle en de registry ------------------------------------------------

def sv(**kw):
    return ShortVol(S.short_straddle_strangle.model_copy(update={"underlyings": ("TST",), **kw}),
                    RULES)


def test_short_vol_has_undefined_risk_and_a_stress_size():
    (c,) = sv().scan(market(capital=RICH), Book())
    assert math.isinf(c.max_loss) and [leg[3] for leg in legs_of(c)] == [-1, -1]
    assert any(t.startswith("stress_loss_unit:") for t in c.rule_trace)
    (s,) = sv(style="straddle").scan(market(capital=RICH), Book())
    assert legs_of(s)[0][1] == legs_of(s)[1][1]
    assert sv().scan(market(capital=1_000.0), Book()) == []
    assert sv(iv_condition="low").scan(market(), Book()) == []
    assert sv(dte=(300, 400)).scan(market(), Book()) == []


def test_short_vol_stress_loss_is_the_move_minus_the_credit():
    (c,) = sv().scan(market(capital=RICH), Book())
    put_k, call_k = (leg.contract.strike for leg in c.legs)
    want = max(put_k - 100.0 * (1 - STRESS_MOVE), 100.0 * (1 + STRESS_MOVE) - call_k) - c.net_credit
    assert stress_loss(put_k, call_k, 100.0, c.net_credit) == pytest.approx(want)
    assert f"stress_loss_unit:{want * 100:.2f}" in c.rule_trace
    pos = open_position(c)
    assert position_stress_loss_usd(pos, 100.0) == pytest.approx(want * 100 * c.quantity)
    # Bij een andere spot telt de nieuwe spot, met het credit van de entry.
    assert position_stress_loss_usd(pos, 110.0) == pytest.approx(
        (max(put_k - 88.0, 132.0 - call_k) - c.net_credit) * 100 * c.quantity)


def test_position_stress_loss_uses_the_legs_that_are_present():
    (c,) = sv().scan(market(capital=RICH), Book())
    pos = open_position(c)
    put, call = pos.legs
    credit, n = c.net_credit, c.quantity
    # Na een vroege assignment van de put: alleen de call en de aandelen (+100 per contract).
    assigned = dataclasses.replace(pos, legs=(call, Leg(None, "TST", 100 * n, put.contract.strike)))
    want = (max(120.0 - call.contract.strike - credit, 0.0) * 100 * n + 100 * n * 100.0 * 0.20)
    assert position_stress_loss_usd(assigned, 100.0) == pytest.approx(want)
    only_put = dataclasses.replace(pos, legs=(put,))
    assert position_stress_loss_usd(only_put, 100.0) == pytest.approx(
        max(put.contract.strike - 80.0 - credit, 0.0) * 100 * n)
    short_shares = dataclasses.replace(pos, legs=(Leg(None, "TST", -50, 100.0),))
    assert position_stress_loss_usd(short_shares, 100.0) == pytest.approx(50 * 100.0 * 0.20)
    # Geen legs: 0; een credit groter dan de beweging: niet onder 0.
    assert position_stress_loss_usd(dataclasses.replace(pos, legs=()), 100.0) == 0.0
    rich = dataclasses.replace(pos, entry_net=1e9)
    assert position_stress_loss_usd(rich, 100.0) == 0.0


def test_short_vol_only_opens_on_the_allow_list():
    assert S.short_straddle_strangle.underlyings == ("SPY", "QQQ", "IWM")
    assert ShortVol(S.short_straddle_strangle, RULES).scan(market(capital=RICH), Book()) == []
    assert sv(underlyings=("SPY", "TST")).scan(market(capital=RICH), Book()) != []


def test_short_vol_opens_at_most_max_per_underlying():
    (c,) = sv().scan(market(capital=RICH), Book())
    held = Book(positions=(open_position(c),))
    assert sv().scan(market(capital=RICH), held) == []
    # Een tweede mag met max_per_underlying 2 (max_loss 0: los van de sizing op de ruimte).
    held_zero = Book(positions=(dataclasses.replace(open_position(c), max_loss=0.0),))
    assert len(sv(max_per_underlying=2).scan(market(capital=RICH), held_zero)) == 1
    assert sv().scan(market(capital=RICH), held_zero) == []
    pos = open_position(c)
    closed = Book(positions=(dataclasses.replace(pos, status=PositionStatus.CLOSED),))
    other = Book(positions=(dataclasses.replace(pos, underlying="TSTB", max_loss=0.0),
                            dataclasses.replace(pos, strategy="iron_condor", max_loss=0.0)))
    assert len(sv().scan(market(capital=RICH), closed)) == 1
    assert len(sv().scan(market(capital=RICH), other)) == 1


def test_short_vol_skips_without_quotes():
    ch = cached_chain()
    bare = dataclasses.replace(ch, options=tuple(
        dataclasses.replace(o, quote=dataclasses.replace(o.quote, bid=None)) for o in ch.options))
    assert sv().scan(market(bare), Book()) == []
    only_calls = dataclasses.replace(ch, options=tuple(o for o in ch.options
                                                       if o.contract.right is Right.CALL))
    assert sv(style="straddle").scan(market(only_calls), Book()) == []


def test_registry_order_and_the_undefined_risk_refusal():
    assert [s.name for s in build_strategies(CFG)] == [
        "credit_spread", "iron_condor", "debit_vertical", "calendar_spread",
        "long_straddle_strangle"]
    on = {k: {"enabled": True} for k in type(S).model_fields}
    everything = CFG.model_copy(update={"strategies": S.model_copy(update={
        k: getattr(S, k).model_copy(update=v) for k, v in on.items()})})
    with pytest.raises(ConfigContractError, match="undefined risk"):
        build_strategies(everything)
    allowed = everything.model_copy(update={
        "risk": CFG.risk.model_copy(update={"allow_undefined_risk": True})})
    assert [s.name for s in build_strategies(allowed)] == [
        "credit_spread", "iron_condor", "debit_vertical", "calendar_spread",
        "long_straddle_strangle", "cash_secured_put", "covered_call", "wheel",
        "short_straddle_strangle"]


def test_scans_are_pure():
    m = market(iv=LOW_IV, capital=RICH)
    for s in build_strategies(CFG):
        assert repr(s.scan(m, Book())) == repr(s.scan(m, Book()))


def test_market_today():
    m = market()
    assert isinstance(m, MarketState) and m.today == NOW.date()
    assert (m.today - timedelta(days=1)) < m.today


# --- VRP-poort per looptijd voor premie verkopen -----------------------------------------------

def _vrp_market(rv: float | None, **kw):
    f = RVForecast(rv, rv, rv, rv) if rv is not None else None
    state = {"TST": VolState(VolRegime.RICH, 0.25, f, 0.01, "test")}
    return dataclasses.replace(market(**kw), vol=state)


VRP_CASES = [(cs, dict(trend=Trend.UP)), (ic, {}), (sv, dict(capital=RICH))]


@pytest.mark.parametrize(("make", "kw"), VRP_CASES)
def test_vrp_gate_is_off_by_default(make, kw):
    (c,) = make().scan(market(**kw), Book())
    assert not any(t.startswith("vrp_h:") for t in c.rule_trace)


@pytest.mark.parametrize(("make", "kw"), VRP_CASES)
def test_vrp_gate_admits_a_rich_term_and_traces_the_ratio(make, kw):
    # short-IV 0,25 tegenover σ(h) 0,20: ratio 1,25
    (c,) = make(min_vrp_ratio=1.10).scan(_vrp_market(0.20, **kw), Book())
    assert "vrp_h:1.250" in c.rule_trace


@pytest.mark.parametrize(("make", "kw"), VRP_CASES)
def test_vrp_gate_refuses_a_cheap_term(make, kw):
    assert make(min_vrp_ratio=1.10).scan(_vrp_market(0.25, **kw), Book()) == []   # ratio 1,00


@pytest.mark.parametrize(("make", "kw"), VRP_CASES)
def test_vrp_gate_refuses_without_vol_state_or_rv(make, kw):
    strat = make(min_vrp_ratio=1.10)
    assert strat.scan(market(**kw), Book()) == []                  # geen VolState
    assert strat.scan(_vrp_market(None, **kw), Book()) == []       # geen RV-verwachting


def test_vrp_gate_refuses_an_expiry_without_atm_iv():
    m = _vrp_market(0.20, trend=Trend.UP)
    chain = m.chains["TST"]
    blind = dataclasses.replace(chain, options=tuple(
        dataclasses.replace(o, iv_mid=dataclasses.replace(o.iv_mid, status=IVStatus.NO_QUOTE))
        if o.contract.strike == 100.0 and o.contract.expiry == date(2026, 12, 31) else o
        for o in chain.options))
    blind_m = dataclasses.replace(m, chains={"TST": blind})
    assert cs(min_vrp_ratio=1.10).scan(blind_m, Book()) == []
