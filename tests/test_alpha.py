# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Alpha estimation: regression statistics, run integration, league table, launcher."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtester import Backtester
from backtester.alpha import (
    alpha_filename,
    benjamini_hochberg,
    estimate_alpha,
    load_alpha_reports,
    newey_west_lags,
    ols_hac,
    render_alpha_table,
    summarize_alpha,
    two_sided_p,
    verdict,
)

ROOT = Path(__file__).resolve().parents[1]
_ENV = (
    "QJ_ALPHA",
    "QJ_ALPHA_DIR",
    "QJ_LOCAL_DATA",
    "QJ_DATA_DIR",
    "QJ_SAMPLE_DATA",
    "QJ_PERIOD_END",
    "QJ_RF_RATE_ANNUAL",
    "QJ_SIGNALS",
)


@pytest.fixture(autouse=True)
def _clean_env() -> Iterator[None]:
    saved = {name: os.environ.pop(name, None) for name in _ENV}
    yield
    for name, value in saved.items():
        os.environ.pop(name, None)
        if value is not None:
            os.environ[name] = value


# ── Statistics ────────────────────────────────────────────────────────


def test_ols_hac_recovers_coefficients_and_matches_iid_errors() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.01, 4000)
    y = 0.0003 + 0.8 * x + rng.normal(0, 0.005, 4000)

    coefficients, errors, r_squared = ols_hac(y, x)

    assert coefficients[0] == pytest.approx(0.0003, abs=2e-4)
    assert coefficients[1] == pytest.approx(0.8, abs=0.03)
    # With independent errors the HAC error is close to the classical one.
    classical = 0.005 / math.sqrt(4000)
    assert errors[0] == pytest.approx(classical, rel=0.15)
    assert 0.6 < r_squared < 0.8


def test_newey_west_lag_rule_and_p_values() -> None:
    assert newey_west_lags(100) == 4
    assert newey_west_lags(3000) == 8
    assert newey_west_lags(5) == 2
    assert newey_west_lags(1) == 1  # never fewer than one lag
    assert two_sided_p(1.959964) == pytest.approx(0.05, abs=1e-4)
    assert two_sided_p(0.0) == pytest.approx(1.0)


def test_benjamini_hochberg_q_values() -> None:
    q = benjamini_hochberg([0.01, 0.04, 0.03, None, 0.5])

    assert q[0] == pytest.approx(0.04)
    assert q[1] == pytest.approx(0.04 * 4 / 3)
    assert q[2] == pytest.approx(0.04 * 4 / 3)  # monotone step-up
    assert q[3] is None
    assert q[4] == pytest.approx(0.5)
    assert benjamini_hochberg([]) == []


def test_estimate_alpha_finds_planted_alpha_and_halves() -> None:
    rng = np.random.default_rng(3)
    index = pd.bdate_range("2010-01-01", periods=2520, tz="UTC")
    bench = pd.Series(rng.normal(0.0004, 0.01, len(index)), index=index)
    rf = pd.Series(0.0001, index=index)
    # 0.03%/day of alpha with beta 0.5 on excess returns.
    strategy = rf + 0.0003 + 0.5 * (bench - rf) + rng.normal(0, 0.002, len(index))

    estimate = estimate_alpha(strategy, bench, rf, periods_per_year=252, label="SPY")

    assert estimate is not None
    assert estimate.alpha == pytest.approx(0.0003 * 252, abs=0.015)
    assert estimate.beta == pytest.approx(0.5, abs=0.02)
    assert estimate.alpha_t is not None and estimate.alpha_t > 3
    assert estimate.alpha_p is not None and estimate.alpha_p < 0.01
    assert estimate.first_half_alpha is not None and estimate.second_half_alpha is not None
    assert estimate.observations == len(index)
    assert verdict(estimate) == "positive, t >= 2"


def test_estimate_alpha_needs_enough_overlap() -> None:
    index = pd.bdate_range("2024-01-01", periods=10, tz="UTC")
    series = pd.Series(0.001, index=index)

    assert estimate_alpha(series, series, series * 0, periods_per_year=252, label="X") is None
    assert verdict(None) == "not estimated"


# ── Run integration ───────────────────────────────────────────────────


def _write_csv(folder: Path, symbol: str, close: pd.Series) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Date": close.index.strftime("%Y-%m-%d"),
            "Open": close.values,
            "High": close.values * 1.001,
            "Low": close.values * 0.999,
            "Close": close.values,
            "Adj Close": close.values,
            "Volume": 1_000_000,
        }
    ).to_csv(folder / f"{symbol}.csv", index=False)


class HoldAll(Backtester):
    """Fully invested in its single instrument (minus the engine's cash buffer)."""

    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        return pd.DataFrame(1.0, index=close.index, columns=close.columns)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals * 1.0


def test_alpha_report_on_csv_data_uses_benchmark_and_t_bills(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2015-01-02", "2022-12-30")
    spy_returns = rng.normal(0.0004, 0.01, len(dates))
    # AAA = SPY plus 0.04%/day (about 10%/yr) of planted alpha.
    aaa_returns = spy_returns + 0.0004 + rng.normal(0, 0.001, len(dates))
    data = tmp_path / "data"
    _write_csv(data, "SPY", pd.Series(100 * np.cumprod(1 + spy_returns), index=dates))
    _write_csv(data, "AAA", pd.Series(50 * np.cumprod(1 + aaa_returns), index=dates))
    _write_csv(data, "^IRX", pd.Series(3.0, index=dates))  # 3% T-bill yield

    bt = HoldAll(
        strategy_name="HoldAll",
        instruments=["AAA"],
        backtest_period={"start": "2015-01-02", "end": "2022-12-30"},
        source="csv",
        data_dir=str(data),
        benchmark_symbol="SPY",
        reports_directory=str(tmp_path / "reports"),
        show_text_reports=False,
        skip_analysis=True,
    )
    asyncio.run(bt.run_strategy())
    report = bt.alpha_report()

    assert report.risk_free == "13-week T-bill yield (^IRX)"
    assert report.market is not None and report.market.benchmark == "SPY"
    # 95% invested (5% cash buffer): beta ~0.95 and most of the planted alpha.
    assert report.market.beta == pytest.approx(0.95, abs=0.03)
    assert report.market.alpha == pytest.approx(0.95 * 0.0004 * 252, abs=0.03)
    assert report.market.alpha_t is not None and report.market.alpha_t > 3
    # The universe is AAA itself: holding it adds no alpha over holding it.
    assert report.universe is not None
    assert report.universe.alpha == pytest.approx(0.0, abs=0.01)
    assert report.universe_instruments == ["AAA"]
    assert any("Idle cash earns" in note for note in report.notes)

    saved = report.write_json(tmp_path / "alpha.json")
    assert json.loads(saved.read_text())["market"]["benchmark"] == "SPY"


def test_sample_data_skips_market_alpha_and_says_why(tmp_path: Path) -> None:
    bt = HoldAll(
        strategy_name="HoldSample",
        instruments=["AAA"],
        backtest_period={"start": "2018-01-01", "end": "2022-12-31"},
        source="sample",
        reports_directory=str(tmp_path / "reports"),
        show_text_reports=False,
        skip_analysis=True,
    )
    asyncio.run(bt.run_strategy())
    report = bt.alpha_report()

    assert report.market is None
    assert report.notes[0].startswith("Synthetic sample data")
    assert report.risk_free == "constant 2.00%/yr"
    assert report.universe is not None and report.universe.beta == pytest.approx(0.95, abs=0.03)


def test_alpha_env_prints_and_saves_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    os.environ["QJ_ALPHA"] = "1"
    os.environ["QJ_ALPHA_DIR"] = str(tmp_path / "alpha")
    bt = HoldAll(
        strategy_name="HoldEnv",
        instruments=["AAA"],
        backtest_period={"start": "2018-01-01", "end": "2022-12-31"},
        source="sample",
        reports_directory=str(tmp_path / "reports"),
        show_text_reports=False,
        skip_analysis=True,
    )
    asyncio.run(bt.run_strategy())

    assert "Alpha · HoldEnv" in capsys.readouterr().out
    saved = tmp_path / "alpha" / alpha_filename("HoldEnv")
    assert json.loads(saved.read_text())["strategy"] == "HoldEnv"


# ── League table ──────────────────────────────────────────────────────


def _report(name: str, alpha: float, t: float, p: float, observations: int = 2520) -> dict:
    market = {
        "benchmark": "SPY",
        "alpha": alpha,
        "alpha_t": t,
        "alpha_p": p,
        "beta": 0.5,
        "r_squared": 0.4,
        "information_ratio": 0.1,
        "first_half_alpha": alpha,
        "second_half_alpha": alpha / 2,
    }
    universe = {"alpha": alpha / 2, "alpha_t": t / 2, "alpha_p": min(p * 2, 1.0), "beta": 0.6}
    return {
        "strategy": name,
        "observations": observations,
        "periods_per_year": 252,
        "excess_return": 0.05,
        "market": market,
        "universe": universe,
    }


def test_summarize_alpha_ranks_and_controls_false_discoveries(tmp_path: Path) -> None:
    reports = [
        _report("ExampleWeights01_Trend", 0.02, 1.0, 0.32),
        _report("ExampleWeights02_Strong", 0.06, 3.5, 0.0005),
        _report("ExampleOrders03_Weak", -0.03, -2.1, 0.036),
        _report("ExampleWeights09_Intraday", 0.5, 4.0, 0.0001, observations=40),
    ]
    for report in reports:
        (tmp_path / alpha_filename(report["strategy"])).write_text(json.dumps(report))
    (tmp_path / "junk.json").write_text("[]")

    table = summarize_alpha(load_alpha_reports(tmp_path))

    assert table["strategy"].tolist() == [
        "W09 Intraday",
        "W02 Strong",
        "W01 Trend",
        "O03 Weak",
    ]
    rows = table.set_index("strategy")
    # Too-short histories are ranked but excluded from the FDR family.
    assert pd.isna(rows.loc["W09 Intraday", "alpha_q"])
    assert rows.loc["W02 Strong", "alpha_q"] == pytest.approx(0.0005 * 3)
    assert rows.loc["O03 Weak", "alpha_q"] == pytest.approx(0.036 * 3 / 2)
    assert rows.loc["W01 Trend", "years"] == pytest.approx(10.0)


def test_render_alpha_table_reports_chance_level() -> None:
    from rich.console import Console

    table = summarize_alpha(
        [
            _report("ExampleWeights01_Trend", 0.02, 1.0, 0.32),
            _report("ExampleWeights02_X", 0.06, 3.5, 0.0005),
        ]
    )
    console = Console(record=True, width=200)

    render_alpha_table(table, failed=["example_weights_08_intraday_1m_ema_scalp"], console=console)

    text = console.export_text()
    assert "Alpha by strategy (2)" in text
    assert "1 of 2 strategies have p < 0.05" in text
    assert "about 0.1 expected by chance" in text
    assert "Not estimated (1)" in text


# ── Launcher ──────────────────────────────────────────────────────────


def _launcher():
    spec = importlib.util.spec_from_file_location("strategy_launcher_alpha", ROOT / "strategy.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_alpha_flag_and_batch_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    launcher = _launcher()
    args = launcher.build_parser().parse_args(["example_weights_01_sma_daily", "--alpha"])
    launcher.apply_run_options(args)
    assert os.environ["QJ_ALPHA"] == "1"

    (tmp_path / "alpha").mkdir()
    report = _report("ExampleWeights01_Trend", 0.02, 1.0, 0.32)
    (tmp_path / "alpha" / alpha_filename(report["strategy"])).write_text(json.dumps(report))

    launcher.report_alpha(tmp_path, [])

    assert pd.read_csv(tmp_path / "alpha.csv")["strategy"].tolist() == ["W01 Trend"]
    assert "Alpha by strategy (1)" in capsys.readouterr().out


def test_launcher_skips_alpha_and_signals_for_walk_forward_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _launcher()
    seen: dict[str, str | None] = {}

    class Completed:
        returncode = 0

    def fake_run(cmd, *, env, **kwargs):
        seen["alpha"] = env.get("QJ_ALPHA")
        seen["signals"] = env.get("QJ_SIGNALS")
        return Completed()

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    args = launcher.build_parser().parse_args(
        ["example_wf_04_grid_search_optimization", "--alpha", "--signals", "--sample-data"]
    )
    log = (tmp_path / "run.log").open("w", encoding="utf-8")
    try:
        path = launcher.STRATEGIES_DIR / "example_wf_04_grid_search_optimization.py"
        assert launcher.run_strategy(path, args, output=log) == 0
    finally:
        log.close()

    assert seen == {"alpha": None, "signals": None}
    assert "skipped for walk-forward examples" in (tmp_path / "run.log").read_text()

    seen.clear()
    path = launcher.STRATEGIES_DIR / "example_weights_01_sma_daily.py"
    with (tmp_path / "run2.log").open("w", encoding="utf-8") as log2:
        launcher.run_strategy(path, args, output=log2)
    assert seen == {"alpha": "1", "signals": "1"}
