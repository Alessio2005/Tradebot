"""Het config-contract van de options-setup: de standaard laadt, onzin wordt geweigerd."""
from __future__ import annotations

import copy

import pytest
import yaml

from tradebot.schemas.options import DEFAULT_OPTIONS_CONFIG, load_options_config
from tradebot.utils.failfast import ConfigContractError

RAW = yaml.safe_load(DEFAULT_OPTIONS_CONFIG.read_text(encoding="utf-8"))


def _write(tmp_path, raw):
    p = tmp_path / "options.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def test_the_default_config_loads():
    cfg = load_options_config()
    assert cfg.universe.underlyings == ("SPY", "QQQ", "IWM", "AAPL", "MSFT")
    assert set(cfg.universe.share_eligible) == {"AAPL", "MSFT"}
    assert cfg.pricing.decision_engine == "binomial_lr"
    assert cfg.filters.min_open_interest == 500
    assert cfg.iv_metrics.ivr_lookback_days == 365
    assert cfg.iv_metrics.fallback.enabled
    assert cfg.strategies.credit_spread.enabled and not cfg.strategies.wheel.enabled
    assert not cfg.strategies.short_straddle_strangle.enabled
    assert not cfg.risk.allow_undefined_risk
    assert cfg.risk.max_open_positions == 10 and cfg.risk.pdt_guard
    assert cfg.execution.ticks.combo == 0.01 and cfg.execution.max_order_usd > 0
    assert cfg.account.capital_usd == 25_000 and cfg.schedule.scan_times == ("10:00", "13:30")
    assert cfg.paper.fill_at_concession == 0.40


def _mutate(path, val):
    raw = copy.deepcopy(RAW)
    node = raw
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = val
    return raw


@pytest.mark.parametrize(("path", "val", "msg"), [
    (("pricing", "unknown_key"), 1, "Extra inputs"),
    (("universe", "underlyings"), ["SPY", "SPY"], "dubbelen"),
    (("universe", "share_eligible"), ["TSLA"], "deel van underlyings"),
    (("universe", "beta_to_spy"), {"SPY": 1.0}, "beta_to_spy mist"),
    (("universe", "underlyings"), ["spy"], "pattern"),
    (("pricing", "binomial_steps"), 400, "oneven"),
    (("pricing", "iv_min"), 6.0, "iv_min"),
    (("pricing", "decision_engine"), "european", "decision_engine"),
    (("pricing", "risk_free_rate"), 4.0, "risk_free_rate"),
    (("pricing", "risk_free_rate"), -0.01, "risk_free_rate"),
    (("filters", "max_spread_frac_mid"), 0.0, "max_spread_frac_mid"),
    (("filters", "min_open_interest"), -1, "min_open_interest"),
    (("iv_metrics", "low_ivr"), 50, "very_low_ivr <= low_ivr <= high_ivr"),
    (("iv_metrics", "fallback"), {"high_iv_ratio": 0.8},
     "very_low_iv_ratio <= low_iv_ratio <= high_iv_ratio"),
    (("iv_metrics", "ivr_min_observations"), 400, "ivr_min_observations <= ivr_lookback_days"),
    (("iv_metrics", "ivr_lookback_days"), 5, "ivr_lookback_days"),
    (("strategies", "credit_spread", "dte"), [45, 30], "dte: ondergrens boven bovengrens"),
    (("strategies", "iron_condor", "unknown"), 1, "Extra inputs"),
    (("strategies", "calendar_spread", "long_dte"), [35, 90], "helemaal vóór long_dte"),
    (("strategies", "short_straddle_strangle", "max_per_underlying"), 2,
     "max_per_underlying"),
    (("strategies", "long_straddle_strangle", "style"), "butterfly", "style"),
    (("schedule", "close_before_expiry_time"), "25:00", "close_before_expiry_time"),
    (("sizing", "ranking"), "sharpe", "ranking"),
    (("risk", "daily_loss_stop_entries_frac"), 0.05, "daily_loss_stop_entries_frac"),
    (("risk", "scenario_vol_points"), [], "scenario_vol_points mag niet leeg"),
    (("risk", "scenario_spot"), [-0.95], "scenario_spot"),
    (("execution", "ticks", "combo"), 0.0, "combo"),
    (("execution", "max_order_usd"), 0, "max_order_usd"),
    (("schedule", "scan_times"), [], "scan_times mag niet leeg"),
    (("schedule", "scan_times"), ["13:30", "10:00"], "oplopend"),
    (("schedule", "scan_times"), ["10:00", "10:00"], "oplopend"),
    (("schedule", "end_of_day"), "9:00", "end_of_day"),
    (("account", "capital_usd"), 0, "capital_usd"),
    (("paper", "fill_at_concession"), 1.5, "fill_at_concession"),
])
def test_invalid_configs_are_refused(tmp_path, path, val, msg):
    with pytest.raises(ConfigContractError, match=msg):
        load_options_config(_write(tmp_path, _mutate(path, val)))


def test_a_file_that_is_not_a_mapping_is_refused(tmp_path):
    p = tmp_path / "options.yaml"
    p.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigContractError, match="mapping"):
        load_options_config(p)


def test_the_five_percent_profile_only_scales_the_risk_budget():
    # conf/options/inzet5.yaml: 5 % per positie, de risicolimieten ×2,5 (de HALT ×2), verder gelijk.
    path = DEFAULT_OPTIONS_CONFIG.with_name("inzet5.yaml")
    five = yaml.safe_load(path.read_text(encoding="utf-8"))
    load_options_config(path)
    scaled = {("sizing", "max_loss_frac_capital"), ("sizing", "drawdown_brake"),
              ("risk", "max_vega_frac"), ("risk", "max_gamma_loss_5pct_frac"),
              ("risk", "max_loss_per_underlying_frac"), ("risk", "daily_loss_stop_entries_frac"),
              ("risk", "daily_loss_degross_frac"), ("risk", "drawdown_halt_frac"),
              ("risk", "max_scenario_loss_frac"), ("execution", "max_order_usd")}
    changed = {(s, k) for s in RAW for k in (RAW[s] if isinstance(RAW[s], dict) else {})
               if five[s][k] != RAW[s][k]}
    assert changed == scaled
    assert five["sizing"]["max_loss_frac_capital"] == 0.05
    assert five["risk"]["drawdown_halt_frac"] == 0.20   # ×2, niet ×2,5: de rem loopt tot 20 %
    for s, k in scaled - {("sizing", "drawdown_brake"), ("risk", "drawdown_halt_frac")}:
        assert five[s][k] == pytest.approx(2.5 * RAW[s][k])


def test_the_alpha_core_profile_is_the_tested_spy_put_spread_and_nothing_else():
    # conf/options/alpha_core.yaml (blauwdruk 2026-11-29): alleen deze sleutels wijken af.
    path = DEFAULT_OPTIONS_CONFIG.with_name("alpha_core.yaml")
    alpha = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = load_options_config(path)
    changed = {(s, k) for s in RAW for k in (RAW[s] if isinstance(RAW[s], dict) else {})
               if alpha[s][k] != RAW[s][k]}
    assert changed == {
        ("universe", "underlyings"), ("universe", "share_eligible"), ("universe", "beta_to_spy"),
        ("strategies", "credit_spread"), ("strategies", "iron_condor"),
        ("strategies", "debit_vertical"), ("strategies", "calendar_spread"),
        ("strategies", "long_straddle_strangle"), ("vol_regime", "stress_term_slope"),
        ("vol_regime", "allowed"), ("theta_harvest", "enabled"),
        ("sizing", "max_loss_frac_capital"), ("risk", "max_loss_per_underlying_frac"),
        ("risk", "max_scenario_loss_frac")}
    cs = cfg.strategies.credit_spread
    assert (cs.side, cs.dte, cs.short_delta_target, cs.wing_width_frac_spot) == (
        "put", (35, 65), 0.20, 0.02)
    assert (cs.take_profit_frac, cs.stop_loss_multiple_credit, cs.close_dte) == (0.5, 2.0, 21)
    assert (cs.max_open_per_underlying, cs.entry_spacing_days, cs.iv_condition) == (3, 7, "any")
    assert cfg.universe.underlyings == ("SPY",)
    assert (cfg.core.enabled, cfg.core.symbol, cfg.core.target_frac) == (True, "SPY", 0.8)
    assert not load_options_config().core.enabled
    allowed = alpha["vol_regime"]["allowed"]
    assert allowed["stress"] == [] and cfg.vol_regime.allowed is not None
    assert all(allowed[r] == ["credit_spread"] for r in ("rich", "normal", "cheap", "unknown"))
    # Drie tranches van 5 % passen binnen de grenzen per onderliggende en per scenario.
    assert 3 * cfg.sizing.max_loss_frac_capital <= cfg.risk.max_loss_per_underlying_frac + 1e-9
    assert 3 * cfg.sizing.max_loss_frac_capital <= cfg.risk.max_scenario_loss_frac + 1e-9
