# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Latest-bar signal snapshots, the as-of override and the cross-strategy scan."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtester import Backtester
from backtester.execution.order_types import Order, OrderSide, OrderType
from backtester.signals import (
    _classify,
    _classify_against_holdings,
    _notes,
    _status,
    load_snapshots,
    max_wait_bars,
    render_scan_summary,
    snapshot_filename,
    summarize_scan,
)

ROOT = Path(__file__).resolve().parents[1]
_ENV = (
    "QJ_SIGNALS",
    "QJ_SIGNALS_DIR",
    "QJ_SIGNAL_FRESH_BARS",
    "QJ_SIGNAL_MIN_CHANGE",
    "QJ_PERIOD_END",
    "QJ_SAMPLE_DATA",
    "QJ_LOCAL_DATA",
    "QJ_DATA_DIR",
    "QJ_NO_REPORTS",
    "QJ_OUTPUT_DIR",
)


@pytest.fixture(autouse=True)
def _clean_env() -> Iterator[None]:
    saved = {name: os.environ.pop(name, None) for name in _ENV}
    yield
    for name, value in saved.items():
        os.environ.pop(name, None)
        if value is not None:
            os.environ[name] = value


def classify(values: list[float], *, allow_resize: bool = True) -> tuple:
    return _classify(
        np.asarray(values, dtype=float), fresh_bars=5, min_change=0.02, allow_resize=allow_resize
    )


# ── Classification ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("values", "action", "fresh", "bars", "previous"),
    [
        ([0, 0, 0, 0.25], "BUY", True, 0, 0.0),
        ([0.25] * 10 + [0.0], "SELL", True, 0, 0.25),
        ([0, 0, 0, -0.5, -0.5, -0.5], "SHORT", True, 2, 0.0),
        ([-0.5] * 6 + [0.0, 0.0], "COVER", True, 1, -0.5),
        ([0.5, 0.5, 0.5, -0.5, -0.5], "REVERSE TO SHORT", True, 1, 0.5),
        ([-0.4] * 8 + [0.4], "REVERSE TO LONG", True, 0, -0.4),
        ([0.1] * 20 + [0.13] * 3, "ADD", True, 22, 0.1),
        ([0.3] * 20 + [0.2] * 2, "TRIM", True, 21, 0.3),
        ([0.3] * 20 + [0.25] * 2, "HOLD", False, 21, None),  # < 20% of the weight
        ([0.1] * 20 + [0.11] * 2, "HOLD", False, 21, None),
        ([0.0] * 10 + [0.2] * 10, "HOLD", False, 9, None),
        ([0.0] * 12, "FLAT", False, 11, None),
    ],
)
def test_classify_actions(values, action, fresh, bars, previous) -> None:
    got_action, got_fresh, _, got_bars, _, got_previous = classify(values)

    assert (got_action, got_fresh, got_bars) == (action, fresh, bars)
    assert got_previous == (pytest.approx(previous) if previous is not None else None)


def holdings(target: list[float], held: list[float]) -> tuple:
    action, fresh, pending, _, bars, _, previous = _classify_against_holdings(
        np.asarray(target, dtype=float),
        np.asarray(held, dtype=float),
        fresh_bars=5,
        min_change=0.02,
    )
    return action, fresh, pending, bars, previous


def test_target_vs_holdings_separates_pending_done_and_untraded() -> None:
    # Decided on the latest bar, not held yet: the next session trades it.
    assert holdings([0, 0, 0, 0.25], [0, 0, 0, 0]) == ("BUY", True, True, 0, 0.0)
    # Decided one bar ago and executed on the latest bar.
    assert holdings([0, 0, 0.25, 0.25], [0, 0, 0, 0.24]) == ("BUY", True, False, 1, 0.0)
    # Held short while the rule now wants long: a reversal, not a plain buy.
    assert holdings([-0.2] * 10 + [0.0, 0.0, 0.2], [-0.19] * 13)[:3] == (
        "REVERSE TO LONG",
        True,
        True,
    )
    # Monthly rule: decided 11 bars ago, still waiting for its rebalance date.
    assert holdings([0.0] * 5 + [0.25] * 12, [0.0] * 17)[:4] == ("BUY", False, True, 11)
    # Target flipped flat and back between rebalances; holdings never moved.
    assert holdings([0.3] * 10 + [0.0, 0.0, 0.3, 0.3], [0.29] * 14)[:3] == ("HOLD", False, False)
    assert holdings([0.1] * 20 + [0.13] * 3, [0.1] * 23)[:3] == ("ADD", True, False)


def test_dust_weights_count_as_flat() -> None:
    # A 0.3% target is an exit from a 19% holding; 0.2% residuals are flat.
    assert holdings([0.2] * 10 + [0.003], [0.19] * 11)[:3] == ("SELL", True, True)
    assert holdings([0.0] * 11, [0.002] * 11)[:3] == ("FLAT", False, False)


def test_status_separates_pending_deferred_and_done() -> None:
    month_end = max_wait_bars("BME", 252)
    assert (month_end, max_wait_bars("W", 252), max_wait_bars("BQE", 252)) == (25, 6, 73)
    assert max_wait_bars("D", 252) == max_wait_bars("", 252) == 0

    assert _status("BUY", True, True, 0, 0) == "pending"
    assert _status("BUY", False, True, 12, month_end) == "pending"  # waits for month end
    assert _status("BUY", False, True, 126, month_end) == "deferred"  # e.g. circuit breaker
    assert _status("BUY", False, True, 7, 0) == "deferred"  # daily rule held it back
    assert _status("SELL", True, False, 1, 0) == "done"
    assert _status("ADD", True, False, 30, 0) == ""


def test_positions_never_report_resizes() -> None:
    action, fresh, *_ = classify([100.0] * 20 + [300.0] * 2, allow_resize=False)

    assert (action, fresh) == ("HOLD", False)


def test_notes_flag_partial_and_stale_bars() -> None:
    now = pd.Timestamp("2026-11-05 15:00", tz="UTC")

    today = _notes(pd.Timestamp("2026-11-05", tz="UTC"), intraday=False, rebalance=None, now=now)
    stale = _notes(pd.Timestamp("2026-01-01", tz="UTC"), intraday=False, rebalance=None, now=now)
    fine = _notes(pd.Timestamp("2026-11-04", tz="UTC"), intraday=False, rebalance=None, now=now)

    assert "incomplete" in today[0]
    assert "308 days ago" in stale[0]
    assert fine == []


# ── Engine snapshots ──────────────────────────────────────────────────


class ScriptedWeights(Backtester):
    """AAA enters on the second-to-last bar, BBB exits on the last, CCC stays flat."""

    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        signals = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        signals.iloc[-2:, 0] = 1.0
        signals.iloc[:-1, 1] = 1.0
        return signals

    def _compute_weights(self) -> pd.DataFrame:
        active = self.signals == 1.0
        return active.div(active.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def _weights_strategy(tmp_path: Path, **kwargs) -> ScriptedWeights:
    return ScriptedWeights(
        strategy_name="ScriptedWeights",
        instruments=["AAA", "BBB", "CCC"],
        backtest_period={"start": "2024-01-01", "end": "2024-12-31"},
        source="sample",
        reports_directory=str(tmp_path / "reports"),
        show_text_reports=False,
        skip_analysis=True,
        **kwargs,
    )


def test_weights_snapshot_reports_next_session_trades(tmp_path: Path) -> None:
    bt = _weights_strategy(tmp_path)
    asyncio.run(bt.run_strategy())

    snapshot = bt.signal_snapshot()
    rows = {row.instrument: row for row in snapshot.instruments}

    assert snapshot.mode == "weights"
    assert snapshot.as_of == "2024-12-31"
    assert snapshot.data_source == "sample"
    assert snapshot.notes[0].startswith("Synthetic sample data")
    # AAA was decided one bar ago and already traded on the latest bar.
    assert rows["AAA"].action == "BUY" and rows["AAA"].fresh and rows["AAA"].bars_in_stance == 1
    assert (rows["AAA"].status, rows["AAA"].pending) == ("done", False)
    assert rows["AAA"].target_weight == pytest.approx(1.0)
    assert rows["AAA"].previous_weight == pytest.approx(0.0)
    # The exit is decided on the last bar and traded on the next one, so the
    # backtest still holds BBB: Held > 0 with Target 0 is the pending SELL.
    assert rows["BBB"].action == "SELL" and rows["BBB"].bars_in_stance == 0
    assert (rows["BBB"].status, rows["BBB"].pending) == ("pending", True)
    assert rows["BBB"].target_weight == pytest.approx(0.0)
    assert rows["BBB"].held_weight is not None and rows["BBB"].held_weight > 0
    assert rows["CCC"].action == "FLAT" and not rows["CCC"].fresh
    assert [row.instrument for row in snapshot.opportunities] == ["BBB", "AAA"]
    assert rows["AAA"].signal == pytest.approx(1.0)
    assert rows["AAA"].last_price is not None
    assert {"cagr", "sharpe", "max_drawdown", "current_drawdown"} <= set(snapshot.stats)
    assert snapshot.working_orders == [] and snapshot.recent_fills == []

    saved = snapshot.write_json(tmp_path / "snap.json")
    payload = json.loads(saved.read_text())
    assert payload["instruments"][0]["instrument"] == "BBB"
    assert payload["disclaimer"].startswith("Research signals")


class ScriptedOrders(Backtester):
    """Buys AAA four bars from the end, then arms a BBB dip limit and an AAA stop."""

    def _compute_orders(self, date, bars, current_positions, nav) -> None:
        dates = self.instruments_data.get_feature("adj_close").index
        if date == dates[-4]:
            self.fill_engine.submit(
                Order(
                    instrument="AAA", side=OrderSide.BUY, quantity=10, order_type=OrderType.MARKET
                )
            )
        if date == dates[-1]:
            self.fill_engine.submit(
                Order(
                    instrument="BBB",
                    side=OrderSide.BUY,
                    quantity=5,
                    order_type=OrderType.LIMIT,
                    limit_price=round(bars["BBB"].close * 0.98, 2),
                )
            )
            self.fill_engine.submit(
                Order(
                    instrument="AAA",
                    side=OrderSide.SELL,
                    quantity=10,
                    order_type=OrderType.STOP,
                    stop_price=round(bars["AAA"].close * 0.95, 2),
                )
            )


def test_orders_snapshot_lists_positions_working_orders_and_fills(tmp_path: Path) -> None:
    bt = ScriptedOrders(
        strategy_name="ScriptedOrders",
        instruments=["AAA", "BBB"],
        backtest_period={"start": "2024-01-01", "end": "2024-12-31"},
        source="sample",
        execution_mode="orders",
        reports_directory=str(tmp_path / "reports"),
        show_text_reports=False,
        skip_analysis=True,
    )
    asyncio.run(bt.run_strategy())

    snapshot = bt.signal_snapshot()
    rows = {row.instrument: row for row in snapshot.instruments}
    orders = {(order.instrument, order.order_type): order for order in snapshot.working_orders}

    assert snapshot.mode == "orders"
    assert rows["AAA"].action == "BUY" and rows["AAA"].bars_in_stance == 2
    assert rows["AAA"].target_weight is None and rows["AAA"].held_weight > 0
    assert rows["BBB"].action == "FLAT" and rows["BBB"].working_orders == 1
    assert orders[("BBB", "LIMIT")].intent == "entry"
    assert orders[("AAA", "STOP")].intent == "exit"
    assert [(fill.instrument, fill.side) for fill in snapshot.recent_fills] == [("AAA", "BUY")]
    assert [order.instrument for order in snapshot.entry_orders] == ["BBB"]


def test_signals_env_prints_and_saves_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    os.environ["QJ_SIGNALS"] = "1"
    os.environ["QJ_SIGNALS_DIR"] = str(tmp_path / "signals")

    asyncio.run(_weights_strategy(tmp_path).run_strategy())

    out = capsys.readouterr().out
    assert "Signals · ScriptedWeights · as of 2024-12-31" in out
    assert "2 trade signal(s): 1 pending, 1 done in the last 5 bars" in out
    saved = tmp_path / "signals" / snapshot_filename("ScriptedWeights")
    assert json.loads(saved.read_text())["strategy"] == "ScriptedWeights"


def test_fresh_window_comes_from_env(tmp_path: Path) -> None:
    os.environ["QJ_SIGNAL_FRESH_BARS"] = "1"
    bt = _weights_strategy(tmp_path)
    asyncio.run(bt.run_strategy())

    rows = {row.instrument: row for row in bt.signal_snapshot().instruments}

    assert rows["BBB"].action == "SELL" and rows["BBB"].fresh  # changed on the latest bar
    # AAA's entry is one bar too old for a 1-bar window, but BBB's exit doubled
    # its equal weight on the latest bar, which is a fresh re-size.
    assert rows["AAA"].action == "ADD" and rows["AAA"].previous_weight == pytest.approx(0.5)


# ── As-of override ────────────────────────────────────────────────────


def _period(**kwargs) -> tuple[str, str]:
    bt = Backtester(source="sample", show_text_reports=False, instruments=["AAA"], **kwargs)
    return bt.backtest_period.start, bt.backtest_period.end


def test_as_of_extends_daily_and_shifts_intraday_windows() -> None:
    os.environ["QJ_PERIOD_END"] = "2026-03-31"

    assert _period(backtest_period={"start": "2000-01-03", "end": "2026-01-01"}) == (
        "2000-01-03",
        "2026-03-31",
    )
    assert _period(
        backtest_period={"start": "2026-01-01", "end": "2026-01-21"}, granularity="15m"
    ) == ("2026-03-11", "2026-03-31")

    os.environ["QJ_PERIOD_END"] = "today"
    today = pd.Timestamp.now(tz="UTC").date().isoformat()
    assert _period(backtest_period={"start": "2020-01-01", "end": "2021-01-01"})[1] == today


def test_as_of_rejects_bad_values() -> None:
    os.environ["QJ_PERIOD_END"] = "next tuesday"
    with pytest.raises(ValueError, match="YYYY-MM-DD or 'today'"):
        _period(backtest_period={"start": "2020-01-01", "end": "2021-01-01"})

    os.environ["QJ_PERIOD_END"] = "2019-01-01"
    with pytest.raises(ValueError, match="before the backtest start"):
        _period(backtest_period={"start": "2020-01-01", "end": "2021-01-01"})


# ── Cross-strategy scan ───────────────────────────────────────────────


def _snapshot(strategy: str, sharpe: float, instruments: list[dict], orders=()) -> dict:
    return {
        "strategy": strategy,
        "as_of": "2026-11-04",
        "mode": "orders" if orders else "weights",
        "fresh_bars": 5,
        "stats": {"cagr": 0.08, "sharpe": sharpe, "max_drawdown": -0.2},
        "instruments": instruments,
        "working_orders": list(orders),
    }


def _row(
    instrument: str,
    action: str,
    stance: str,
    bars: int,
    fresh: bool,
    pending: bool = False,
    status: str | None = None,
) -> dict:
    return {
        "instrument": instrument,
        "action": action,
        "stance": stance,
        "bars_in_stance": bars,
        "fresh": fresh,
        "pending": pending,
        "status": status if status is not None else ("pending" if pending else ""),
        "target_weight": 0.25 if stance == "long" else 0.0,
        "held_weight": 0.0,
        "last_price": 100.0,
        "since": "2026-11-03",
    }


def test_summarize_scan_ranks_fresh_signals_and_counts_consensus(tmp_path: Path) -> None:
    snapshots = [
        _snapshot(
            "ExampleWeights01_Trend",
            0.4,
            [
                _row("SPY", "BUY", "long", 1, True, status="done"),
                _row("TLT", "FLAT", "flat", 30, False),
                _row("XLE", "ADD", "long", 40, True),  # re-size: not an entry or exit
            ],
        ),
        _snapshot(
            "ExampleWeights02_Momentum",
            1.2,
            [
                _row("SPY", "HOLD", "long", 40, False),
                _row("TLT", "SELL", "flat", 1, True, status="done"),
                _row("GLD", "BUY", "long", 12, False, pending=True),
                _row("DBC", "SELL", "flat", 19, False, pending=True, status="deferred"),
            ],
        ),
        _snapshot(
            "ExampleOrders14_OCO",
            0.9,
            [_row("SPY", "FLAT", "flat", 9, False)],
            orders=[
                {
                    "instrument": "SPY",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "intent": "entry",
                    "limit_price": 98.0,
                    "stop_price": None,
                    "trail": None,
                    "submitted": "2026-11-04",
                },
                {
                    "instrument": "SPY",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "intent": "entry",
                    "limit_price": 98.0,
                    "stop_price": None,
                    "trail": None,
                    "submitted": "2026-11-03",
                },
                {
                    "instrument": "SPY",
                    "side": "SELL",
                    "order_type": "STOP",
                    "intent": "exit",
                    "limit_price": None,
                    "stop_price": 90.0,
                    "trail": None,
                    "submitted": "2026-11-04",
                },
            ],
        ),
    ]
    for snap in snapshots:
        (tmp_path / snapshot_filename(snap["strategy"])).write_text(json.dumps(snap))
    (tmp_path / "broken.json").write_text("{not json")

    opportunities, consensus = summarize_scan(load_snapshots(tmp_path))

    # Best rule first (Sharpe 1.2, 0.9, 0.4), then most recent.
    assert opportunities[["strategy", "instrument", "action", "status"]].values.tolist() == [
        ["W02 Momentum", "TLT", "SELL", "done"],
        ["W02 Momentum", "GLD", "BUY", "pending"],
        ["O14 OCO", "SPY", "BUY", "working"],
        ["W01 Trend", "SPY", "BUY", "done"],
    ]
    assert opportunities.loc[2, "detail"] == "LIMIT limit 98.00 x2"  # identical orders merged
    spy = consensus.set_index("instrument").loc["SPY"]
    assert (spy["strategies"], spy["long"], spy["flat"], spy["fresh_entries"]) == (3, 2, 1, 1)
    assert spy["long_in"] == "W01 Trend; W02 Momentum"
    tlt = consensus.set_index("instrument").loc["TLT"]
    assert (tlt["long"], tlt["fresh_exits"]) == (0, 1)


def test_render_scan_summary_prints_tables() -> None:
    from rich.console import Console

    snapshot = _snapshot(
        "ExampleWeights01_Trend", 0.4, [_row("SPY", "BUY", "long", 1, True, status="done")]
    )
    second = _snapshot("ExampleWeights02_Other", 0.7, [_row("SPY", "HOLD", "long", 9, False)])
    opportunities, consensus = summarize_scan([snapshot, second])
    console = Console(record=True, width=200)

    render_scan_summary(
        opportunities,
        consensus,
        scanned=2,
        failed=["example_weights_09_intraday_1h_sma_trend"],
        as_of=["2026-11-04", "2026-11-04"],
        fresh_bars=5,
        console=console,
    )

    text = console.export_text()
    assert "Signal scan · 2 strategies · data as of 2026-11-04" in text
    assert "W01 Trend" in text and "BUY" in text
    assert "Consensus" in text and "Not scanned (1)" in text
    assert "not investment advice" in text


# ── Launcher ──────────────────────────────────────────────────────────


def _launcher():
    spec = importlib.util.spec_from_file_location("strategy_launcher_sig", ROOT / "strategy.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_signals_flags_set_environment() -> None:
    launcher = _launcher()
    args = launcher.build_parser().parse_args(
        ["example_weights_01_sma_daily", "--signals", "--fresh-bars", "3"]
    )

    launcher.apply_run_options(args)

    assert os.environ["QJ_SIGNALS"] == "1"
    assert os.environ["QJ_PERIOD_END"] == "today"
    assert os.environ["QJ_SIGNAL_FRESH_BARS"] == "3"

    args = launcher.build_parser().parse_args(["x", "--as-of", "2025-12-31"])
    launcher.apply_run_options(args)
    assert os.environ["QJ_PERIOD_END"] == "2025-12-31"


def test_launcher_validates_scan_options(capsys: pytest.CaptureFixture[str]) -> None:
    launcher = _launcher()
    for argv, message in (
        (["--scan", "--as-of", "soon"], "--as-of must be YYYY-MM-DD or 'today'"),
        (["--scan", "--fresh-bars", "0"], "--fresh-bars must be at least 1"),
        (["--scan", "--all"], "choose exactly one"),
    ):
        with pytest.raises(SystemExit):
            launcher.main(argv)
        assert message in capsys.readouterr().err


def test_launcher_match_filters_examples() -> None:
    launcher = _launcher()
    args = launcher.build_parser().parse_args(["--scan", "--match", "FX"])

    names = [path.stem for path in launcher.selected_examples(args)]

    assert names and all("fx" in name for name in names)
