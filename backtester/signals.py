# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Current-signal snapshots: what a strategy says to hold or trade next.

A backtest answers "how did this rule do?". A snapshot answers "what does the
rule say now?", on the latest bar of the data:

* **Weights mode** - each instrument's target weight, how many bars the
  current stance (long / flat / short) has lasted, and the action that started
  it (BUY, SELL, SHORT, COVER, REVERSE) or a recent re-sizing (ADD, TRIM).
  Targets computed on the latest bar are traded on the *next* bar, so a fresh
  BUY with 0% held is a trade the strategy would place in the next session.
* **Orders mode** - the held position and its age, the working orders the
  strategy leaves for the next session (entries, stops, brackets) and the
  latest fills.

Every snapshot carries the strategy's own backtest statistics, so a signal can
be weighed against how the rule has performed. Snapshots are research output
from a mechanical rule, not investment advice.

Use ``Backtester.signal_snapshot()`` after ``run_strategy()``, or set
``QJ_SIGNALS=1`` (the launcher's ``--signals`` / ``--scan``) to print and save
one after every run.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_FRESH_BARS = 5
DEFAULT_MIN_CHANGE = 0.02
_EPS = 1e-9
# Weights below 0.5% of NAV count as flat, so residual "dust" positions do not
# read as live stances. A re-size must also move at least 20% of the weight.
_WEIGHT_EPS = 0.005
_RELATIVE_RESIZE = 0.2
_CALENDAR_FREQUENCIES_EXCLUDED = {"", "D"}
# Rebalances per year by calendar frequency (pandas aliases such as W, BME, BQE).
_REBALANCES_PER_YEAR = (("W", 52.0), ("M", 12.0), ("Q", 4.0), ("A", 1.0), ("Y", 1.0))

ENTRY_ACTIONS = ("BUY", "SHORT", "REVERSE TO LONG", "REVERSE TO SHORT")
EXIT_ACTIONS = ("SELL", "COVER")
RESIZE_ACTIONS = ("ADD", "TRIM")
_TRANSITIONS = {
    (0, 1): "BUY",
    (0, -1): "SHORT",
    (1, 0): "SELL",
    (-1, 0): "COVER",
    (1, -1): "REVERSE TO SHORT",
    (-1, 1): "REVERSE TO LONG",
}
_STANCE_NAMES = {1: "long", 0: "flat", -1: "short"}
DISCLAIMER = (
    "Research signals from a backtested mechanical rule, not investment advice. "
    "Check liquidity, costs, taxes and your own risk limits before acting."
)


@dataclass
class InstrumentSignal:
    """The strategy's stance on one instrument as of the latest bar."""

    instrument: str
    action: str
    fresh: bool
    stance: str
    target_weight: float | None
    previous_weight: float | None
    held_weight: float | None
    signal: float | None
    since: str | None
    bars_in_stance: int
    last_price: float | None
    working_orders: int = 0
    pending: bool = False
    status: str = ""


@dataclass
class WorkingOrder:
    """An order still working at the end of the data (next-session intent)."""

    instrument: str
    side: str
    quantity: float
    order_type: str
    intent: str
    limit_price: float | None
    stop_price: float | None
    trail: str | None
    submitted: str | None
    time_in_force: str
    tag: str


@dataclass
class RecentFill:
    """A fill inside the freshness window."""

    date: str
    instrument: str
    side: str
    quantity: float
    price: float


@dataclass
class SignalSnapshot:
    """Latest-bar signals for one strategy run."""

    strategy: str
    as_of: str
    mode: str
    granularity: str
    data_source: str
    rebalance: str
    fresh_bars: int
    min_change: float
    instruments: list[InstrumentSignal]
    working_orders: list[WorkingOrder] = field(default_factory=list)
    recent_fills: list[RecentFill] = field(default_factory=list)
    stats: dict[str, float | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    generated_at: str = ""
    disclaimer: str = DISCLAIMER

    @property
    def opportunities(self) -> list[InstrumentSignal]:
        """Entries, exits and reversals that are pending or traded in the window."""
        return [row for row in self.instruments if row.status in ("pending", "done")]

    @property
    def entry_orders(self) -> list[WorkingOrder]:
        """Working orders that would open or add to a position."""
        return [order for order in self.working_orders if order.intent == "entry"]

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe(asdict(self))
        if not isinstance(payload, dict):  # pragma: no cover - asdict returns a dict
            raise TypeError("snapshot did not serialise to an object")
        return payload

    def write_json(self, path: str | os.PathLike[str]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return target


# ─────────────────────────────────────────────────────────────────────
# Building
# ─────────────────────────────────────────────────────────────────────


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return max(int(raw), 1) if raw else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return max(float(raw), 0.0) if raw else default
    except ValueError:
        return default


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _strategy_frame(data: Any, strategy: str, field_name: str) -> pd.DataFrame | None:
    """One strategy output (``weights``/``signals``), or None when not produced.

    Checks the store's shape first: orders-mode runs leave it empty, and asking
    ``get_feature`` for a missing field logs an error before raising.
    """
    store = getattr(data, "strategies", None)
    if not isinstance(store, pd.DataFrame) or store.empty:
        return None
    columns = store.columns
    if not isinstance(columns, pd.MultiIndex) or not {"strategy", "field"} <= set(columns.names):
        return None
    present = (columns.get_level_values("strategy") == strategy) & (
        columns.get_level_values("field") == field_name
    )
    if not present.any():
        return None
    frame = data.get_strategy_data(strategy, field_name)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    return frame


def _frame_or_none(value: Any) -> pd.DataFrame | None:
    if isinstance(value, pd.DataFrame) and not value.empty:
        return value
    return None


def _price_frame(bt: Any) -> pd.DataFrame | None:
    getter = getattr(bt, "_instrument_price_frame", None)
    try:
        if callable(getter):
            frame = getter("close", fallback="adj_close")
        else:
            frame = bt.instruments_data.get_feature("close")
    except (AttributeError, KeyError, ValueError):
        return None
    return _frame_or_none(frame)


def _last_value(frame: pd.DataFrame | None, column: str) -> float | None:
    if frame is None or column not in frame.columns:
        return None
    series = frame[column].dropna()
    return _finite(series.iloc[-1]) if len(series) else None


def _format_when(stamp: Any, intraday: bool) -> str:
    ts = pd.Timestamp(stamp)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%d %H:%M UTC") if intraday else ts.strftime("%Y-%m-%d")


def _stance_history(values: np.ndarray, eps: float = _EPS) -> tuple[int, int, int, int]:
    """Return ``(stance, previous_stance, bars_in_stance, start_index)``.

    ``bars_in_stance`` is 0 when the stance began on the latest bar; values
    within ``eps`` of zero are flat.
    """
    states = np.where(values > eps, 1, np.where(values < -eps, -1, 0))
    current = int(states[-1])
    changed = np.flatnonzero(states != current)
    if changed.size == 0:
        return current, current, len(states) - 1, 0
    last_change = int(changed[-1])
    start = last_change + 1
    return current, int(states[last_change]), len(states) - 1 - start, start


def _resize(values: np.ndarray, fresh_bars: int, min_change: float) -> tuple[str, float] | None:
    """ADD/TRIM when the weight moved enough over the window, else None."""
    reference = float(values[-1 - fresh_bars])
    delta = abs(float(values[-1])) - abs(reference)
    threshold = max(min_change, _RELATIVE_RESIZE * abs(reference)) - _EPS
    if delta >= threshold:
        return "ADD", reference
    if delta <= -threshold:
        return "TRIM", reference
    return None


def _classify(
    values: np.ndarray,
    *,
    fresh_bars: int,
    min_change: float,
    allow_resize: bool,
    eps: float = _EPS,
) -> tuple[str, bool, int, int, int, float | None]:
    """Classify one instrument's weight/position history.

    Returns ``(action, fresh, stance, bars_in_stance, start_index, previous)``.
    """
    stance, previous_stance, bars, start = _stance_history(values, eps)
    if stance != previous_stance and bars < fresh_bars:
        before = _finite(values[start - 1]) if start > 0 else None
        return _TRANSITIONS[(previous_stance, stance)], True, stance, bars, start, before
    if stance != 0 and allow_resize and len(values) > fresh_bars:
        resized = _resize(values, fresh_bars, min_change)
        if resized is not None:
            return resized[0], True, stance, bars, start, resized[1]
    return ("HOLD" if stance != 0 else "FLAT"), False, stance, bars, start, None


def _classify_against_holdings(
    target: np.ndarray, held: np.ndarray, *, fresh_bars: int, min_change: float
) -> tuple[str, bool, bool, int, int, int, float | None]:
    """Weights mode: compare what the rule wants with what the portfolio holds.

    Returns ``(action, fresh, pending, stance, bars_in_stance, start, previous)``.
    A *pending* row is a stance the portfolio does not hold yet; the next
    rebalance trades it (held -> target). Otherwise a recent change in the
    target stance counts only if the holdings changed after it: a target that
    flipped and flipped back between two calendar rebalances never traded.
    """
    stance, previous_stance, bars, start = _stance_history(target, _WEIGHT_EPS)
    held_stance, _, _, held_start = _stance_history(held, _WEIGHT_EPS)
    before = _finite(target[start - 1]) if start > 0 else None
    if held_stance != stance:
        action = _TRANSITIONS[(held_stance, stance)]
        return action, bars < fresh_bars, True, stance, bars, start, before
    if stance != previous_stance and bars < fresh_bars and held_start >= start:
        action = _TRANSITIONS[(previous_stance, stance)]
        return action, True, False, stance, bars, start, before
    if stance != 0 and bars >= fresh_bars and len(target) > fresh_bars:
        resized = _resize(target, fresh_bars, min_change)
        if resized is not None:
            return resized[0], True, False, stance, bars, start, resized[1]
    return ("HOLD" if stance != 0 else "FLAT"), False, False, stance, bars, start, None


def max_wait_bars(frequency: str, periods_per_year: float) -> int:
    """Longest wait for a calendar rebalance, in bars (one period plus slack).

    ``0`` for daily or trigger-based rules, which trade on the next bar.
    """
    code = frequency.upper()
    if code in _CALENDAR_FREQUENCIES_EXCLUDED:
        return 0
    for letter, per_year in _REBALANCES_PER_YEAR:
        if letter in code:
            return int(math.ceil(periods_per_year / per_year * 1.15))
    return 0


def _status(action: str, fresh: bool, pending: bool, bars: int, max_wait: int) -> str:
    """``pending``, ``deferred``, ``done`` or empty.

    Calendar rules (weekly, month-end, quarter-end) legitimately wait up to one
    rebalance period. A trade still not executed after that, or after the
    freshness window for daily and trigger-based rules, is being held back by
    the rule's own policy (drift band, cost gate, circuit breaker): ``deferred``.
    """
    if pending:
        return "pending" if fresh or bars <= max_wait else "deferred"
    if fresh and action in ENTRY_ACTIONS + EXIT_ACTIONS:
        return "done"
    return ""


def _strategy_stats(portfolio: Any) -> dict[str, float | None]:
    nav_raw = getattr(portfolio, "net_asset_value", None)
    if not isinstance(nav_raw, pd.Series):
        return {}
    nav = nav_raw.astype(float).dropna()
    if len(nav) < 3 or float(nav.iloc[0]) <= 0:
        return {}
    periods = float(getattr(portfolio, "periods_per_year", 252) or 252)
    returns = nav.pct_change().dropna()
    years = len(returns) / periods
    first, last = float(nav.iloc[0]), float(nav.iloc[-1])
    std = float(returns.std())
    drawdown = nav / nav.cummax() - 1.0
    lookback = int(round(periods))
    # Same Sharpe convention as print_summary (2% risk-free) when the engine has it.
    engine_sharpe = _finite(getattr(portfolio, "sharpe_ratio", None))
    stats: dict[str, float | None] = {
        "years": years,
        "total_return": last / first - 1.0,
        "cagr": (last / first) ** (1.0 / years) - 1.0 if years > 0 and last > 0 else None,
        "volatility": std * math.sqrt(periods) if std > 0 else None,
        "sharpe": engine_sharpe
        if engine_sharpe is not None
        else (float(returns.mean()) / std * math.sqrt(periods) if std > 0 else None),
        "max_drawdown": float(drawdown.min()),
        "current_drawdown": float(drawdown.iloc[-1]),
        "return_1y": last / float(nav.iloc[-1 - lookback]) - 1.0 if len(nav) > lookback else None,
    }
    return {key: _finite(value) for key, value in stats.items()}


def _order_intent(order: Any, positions: dict[str, float]) -> str:
    held = positions.get(str(order.instrument), 0.0)
    side = str(getattr(order.side, "value", order.side)).lower()
    direction = 1.0 if side == "buy" else -1.0
    if abs(held) <= _EPS or held * direction > 0:
        return "entry"
    return "exit"


def _working_orders(bt: Any, positions: dict[str, float], intraday: bool) -> list[WorkingOrder]:
    engine = getattr(bt, "fill_engine", None)
    pending = list(getattr(engine, "pending_orders", []) or []) if engine is not None else []
    orders: list[WorkingOrder] = []
    for order in pending:
        trail = None
        if getattr(order, "trail_percent", None):
            trail = f"{float(order.trail_percent) * 100:.2f}%"
        elif getattr(order, "trail_amount", None):
            trail = f"{float(order.trail_amount):g}"
        created = getattr(order, "created_at", None)
        tif = getattr(order, "time_in_force", "")
        orders.append(
            WorkingOrder(
                instrument=str(order.instrument),
                side=str(getattr(order.side, "value", order.side)).upper(),
                quantity=float(order.quantity) - float(getattr(order, "filled_qty", 0.0) or 0.0),
                order_type=str(getattr(order.order_type, "value", order.order_type)).upper(),
                intent=_order_intent(order, positions),
                limit_price=_finite(getattr(order, "limit_price", None)),
                stop_price=_finite(getattr(order, "stop_price", None)),
                trail=trail,
                submitted=_format_when(created, intraday) if created is not None else None,
                time_in_force=str(getattr(tif, "value", tif)),
                tag=str(getattr(order, "tag", "") or ""),
            )
        )
    return orders


def _recent_fills(bt: Any, since: pd.Timestamp, intraday: bool) -> list[RecentFill]:
    engine = getattr(bt, "fill_engine", None)
    history = list(getattr(engine, "fill_history", []) or []) if engine is not None else []
    fills: list[RecentFill] = []
    for fill in history:
        stamp = getattr(fill, "timestamp", None)
        if stamp is None:
            continue
        ts = pd.Timestamp(stamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        if ts < since:
            continue
        fills.append(
            RecentFill(
                date=_format_when(ts, intraday),
                instrument=str(fill.instrument),
                side=str(getattr(fill.side, "value", fill.side)).upper(),
                quantity=float(fill.quantity),
                price=float(fill.fill_price),
            )
        )
    return fills


def _notes(
    as_of: pd.Timestamp,
    *,
    intraday: bool,
    rebalance: str | None,
    now: pd.Timestamp | None = None,
    synthetic: bool = False,
) -> list[str]:
    current = now if now is not None else pd.Timestamp.now(tz="UTC")
    as_of_utc = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    notes: list[str] = []
    if synthetic:
        notes.append(
            "Synthetic sample data: these signals only demonstrate the format and say "
            "nothing about real markets."
        )
    age_days = (current.normalize() - as_of_utc.normalize()).days
    if age_days <= 0:
        notes.append(
            "The latest bar is from today: if its market is still open the bar is "
            "incomplete, and signals can change by the close."
        )
    elif age_days > 7:
        notes.append(
            f"Data ends {age_days} days ago; these are the signals as of that date, not today."
        )
    if rebalance:
        notes.append(
            "Target is what the rule wants now; pending rows trade at the strategy's next "
            f"rebalance ({rebalance}). Held is the backtest position after the last bar."
        )
    if intraday:
        notes.append("Intraday bars: freshness is counted in bars, not days.")
    return notes


def build_signal_snapshot(
    bt: Any,
    *,
    fresh_bars: int | None = None,
    min_change: float | None = None,
    now: pd.Timestamp | None = None,
) -> SignalSnapshot:
    """Build the latest-bar signal snapshot for a finished backtest.

    ``fresh_bars`` (default 5, env ``QJ_SIGNAL_FRESH_BARS``) is the window in
    which a stance change or re-size counts as a new signal. ``min_change``
    (default 0.02, env ``QJ_SIGNAL_MIN_CHANGE``) is the absolute weight change
    that counts as ADD/TRIM.
    """
    data = getattr(bt, "instruments_data", None)
    portfolio = getattr(bt, "portfolio_data", None)
    if data is None or portfolio is None:
        raise ValueError("Run the strategy (run_strategy) before building a signal snapshot")

    window = fresh_bars if fresh_bars is not None else _env_int("QJ_SIGNAL_FRESH_BARS", 5)
    threshold = (
        min_change
        if min_change is not None
        else _env_float("QJ_SIGNAL_MIN_CHANGE", DEFAULT_MIN_CHANGE)
    )
    name = str(getattr(bt, "strategy_name", "strategy"))
    granularity = str(getattr(bt, "_granularity", "1d"))
    intraday = granularity in {"1m", "2m", "5m", "15m", "30m", "1h"}
    mode = str(getattr(bt, "execution_mode", "weights"))

    targets = _strategy_frame(data, name, "weights")
    signals = _strategy_frame(data, name, "signals")
    held = _frame_or_none(getattr(portfolio, "weights", None))
    positions = _frame_or_none(getattr(portfolio, "positions", None))
    prices = _price_frame(bt)

    reference = next(
        (frame for frame in (targets, positions, held, prices) if frame is not None), None
    )
    if reference is None:
        raise ValueError("The run produced no weights, positions or prices to read signals from")
    index = pd.DatetimeIndex(reference.index)
    as_of = pd.Timestamp(index[-1])
    window_start = pd.Timestamp(index[max(len(index) - window, 0)])
    if window_start.tzinfo is None:
        window_start = window_start.tz_localize("UTC")

    instruments = [str(symbol) for symbol in reference.columns]
    latest_positions = (
        {symbol: _last_value(positions, symbol) or 0.0 for symbol in instruments}
        if positions is not None
        else {}
    )
    working = _working_orders(bt, latest_positions, intraday)
    # Orders-mode strategies trade what their orders say, so their stance is
    # read from held positions even when they also publish weights.
    weights_mode = mode == "weights" and targets is not None
    policy = getattr(bt, "_rebalance_policy", None)
    rebalance = str(policy) if weights_mode and policy is not None else mode
    frequency = str(getattr(policy, "frequency", "") or "").upper()
    daily_rebalance = frequency == "D"
    periods_per_year = float(getattr(portfolio, "periods_per_year", 252) or 252)
    max_wait = max_wait_bars(frequency, periods_per_year) if weights_mode else 0

    rows: list[InstrumentSignal] = []
    for symbol in instruments:
        pending = False
        if weights_mode and targets is not None and symbol in targets.columns:
            history = targets[symbol].astype(float).fillna(0.0).to_numpy()
            target_now: float | None = _finite(history[-1])
            if held is not None and symbol in held.columns:
                holdings = held[symbol].reindex(targets.index).astype(float).fillna(0.0)
                action, fresh, pending, stance, bars, start, previous = _classify_against_holdings(
                    history, holdings.to_numpy(), fresh_bars=window, min_change=threshold
                )
            else:
                action, fresh, stance, bars, start, previous = _classify(
                    history,
                    fresh_bars=window,
                    min_change=threshold,
                    allow_resize=True,
                    eps=_WEIGHT_EPS,
                )
        elif positions is not None and symbol in positions.columns:
            history = positions[symbol].astype(float).fillna(0.0).to_numpy()
            target_now = None
            action, fresh, stance, bars, start, previous = _classify(
                history, fresh_bars=window, min_change=threshold, allow_resize=False
            )
        else:
            continue
        rows.append(
            InstrumentSignal(
                instrument=symbol,
                action=action,
                fresh=fresh,
                stance=_STANCE_NAMES[stance],
                target_weight=target_now,
                previous_weight=previous,
                held_weight=_last_value(held, symbol),
                signal=_last_value(signals, symbol),
                since=_format_when(index[start], intraday),
                bars_in_stance=bars,
                last_price=_last_value(prices, symbol),
                working_orders=sum(1 for order in working if order.instrument == symbol),
                pending=pending,
                status=_status(action, fresh, pending, bars, max_wait),
            )
        )

    def sort_key(row: InstrumentSignal) -> tuple[int, int, float, str]:
        weight = abs(row.target_weight if row.target_weight is not None else row.held_weight or 0)
        if row.status in ("pending", "done"):
            group = 0
        elif row.fresh or row.status == "deferred":
            group = 1
        else:
            group = 2 if row.stance != "flat" else 3
        return group, row.bars_in_stance if group < 2 else 0, -weight, row.instrument

    rows.sort(key=sort_key)
    # The loaded payload records where the bars really came from (QJ_SAMPLE_DATA
    # can swap in synthetic data while the strategy still says source="yfinance").
    response = getattr(bt, "_api_response", None)
    summary = response.get("summary") if isinstance(response, dict) else None
    data_source = str((summary or {}).get("source") or getattr(bt, "_source", "") or "unknown")
    return SignalSnapshot(
        strategy=name,
        as_of=_format_when(as_of, intraday),
        mode=mode,
        granularity=granularity,
        data_source=data_source,
        rebalance=rebalance,
        fresh_bars=window,
        min_change=threshold,
        instruments=rows,
        working_orders=working,
        recent_fills=_recent_fills(bt, window_start, intraday),
        stats=_strategy_stats(portfolio),
        notes=_notes(
            as_of,
            intraday=intraday,
            rebalance=rebalance if weights_mode and not daily_rebalance else None,
            now=now,
            synthetic=data_source == "sample",
        ),
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def snapshot_filename(strategy: str) -> str:
    """Portable JSON file name for a strategy's snapshot."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", strategy).strip("_") + ".json"


# ─────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────

_ACTION_STYLES = {
    "BUY": "bold green",
    "REVERSE TO LONG": "bold green",
    "ADD": "green",
    "SHORT": "bold magenta",
    "REVERSE TO SHORT": "bold magenta",
    "SELL": "bold red",
    "COVER": "bold yellow",
    "TRIM": "yellow",
    "HOLD": "",
    "FLAT": "dim",
}


def format_weight(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def format_price(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.4f}" if abs(value) < 10 else f"{value:,.2f}"


def _format_signal(value: float | None) -> str:
    return "-" if value is None else f"{value:.3g}"


def _stats_line(stats: dict[str, float | None]) -> str:
    def pct(key: str) -> str:
        value = stats.get(key)
        return "n/a" if value is None else f"{value * 100:.1f}%"

    sharpe = stats.get("sharpe")
    years = stats.get("years")
    return (f"Backtest ({years:.1f}y): " if years is not None else "Backtest: ") + (
        f"CAGR {pct('cagr')} · Sharpe {'n/a' if sharpe is None else f'{sharpe:.2f}'} · "
        f"Max DD {pct('max_drawdown')} · Current DD {pct('current_drawdown')} · "
        f"1Y {pct('return_1y')}"
    )


def render_signal_snapshot(
    snapshot: SignalSnapshot, *, console: Any = None, max_rows: int = 40
) -> None:
    """Print a snapshot as a terminal panel (plain text when not a TTY)."""
    from rich import box
    from rich.console import Console, Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    force = os.getenv("QJ_FORCE_COLOR", "").strip().lower() in {"1", "true", "yes", "on"}
    output = console or Console(highlight=False, force_terminal=True if force else None)
    if console is None and not output.is_terminal:
        output.width = 120

    has_targets = any(row.target_weight is not None for row in snapshot.instruments)
    table = Table(box=box.SIMPLE_HEAD, pad_edge=False, show_edge=False)
    table.add_column("Instrument", style="bold")
    table.add_column("Action")
    table.add_column("Status")
    table.add_column("Since")
    table.add_column("Bars", justify="right")
    if has_targets:
        table.add_column("Target", justify="right")
        table.add_column("Prev", justify="right")
    table.add_column("Held", justify="right")
    table.add_column("Signal", justify="right")
    table.add_column("Last", justify="right")
    if snapshot.working_orders:
        table.add_column("Orders", justify="right")

    for row in snapshot.instruments[:max_rows]:
        label = f"● {row.action}" if row.fresh else row.action
        cells: list[str | Text] = [
            row.instrument,
            Text(label, style=_ACTION_STYLES.get(row.action, "")),
            Text(row.status, style="bold" if row.status == "pending" else "dim"),
            row.since or "-",
            str(row.bars_in_stance),
        ]
        if has_targets:
            cells += [format_weight(row.target_weight), format_weight(row.previous_weight)]
        cells += [
            format_weight(row.held_weight),
            _format_signal(row.signal),
            format_price(row.last_price),
        ]
        if snapshot.working_orders:
            cells.append(str(row.working_orders) if row.working_orders else "")
        table.add_row(*cells)

    parts: list[Any] = [table]
    hidden = len(snapshot.instruments) - max_rows
    if hidden > 0:
        parts.append(Text(f"... {hidden} more instruments in the JSON file", style="dim"))
    active = snapshot.opportunities
    pending = sum(1 for row in active if row.status == "pending")
    headline = (
        f"{len(active)} trade signal(s): {pending} pending, {len(active) - pending} done "
        f"in the last {snapshot.fresh_bars} bars"
        if active
        else f"No pending trades or new entries/exits in the last {snapshot.fresh_bars} bars"
    )
    parts.append(Text(headline, style="bold green" if active else "bold"))
    if any(row.fresh or row.status for row in snapshot.instruments):
        parts.append(
            Text(
                "● = changed within the window · pending = not held yet, traded at the next "
                "rebalance · done = already traded in the backtest · deferred = held back by "
                "the rule's own rebalance policy",
                style="dim",
            )
        )
    if snapshot.stats:
        parts.append(Text(_stats_line(snapshot.stats)))

    if snapshot.working_orders:
        orders = Table(
            title="Working orders for the next session",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            pad_edge=False,
            show_edge=False,
        )
        for column in ("Instrument", "Intent", "Side", "Type", "Qty", "Limit", "Stop", "Trail"):
            orders.add_column(column, justify="right" if column == "Qty" else "left")
        for order in snapshot.working_orders[:max_rows]:
            orders.add_row(
                order.instrument,
                order.intent,
                order.side,
                order.order_type,
                f"{order.quantity:g}",
                format_price(order.limit_price),
                format_price(order.stop_price),
                order.trail or "-",
            )
        parts.append(orders)

    if snapshot.recent_fills:
        fills = ", ".join(
            f"{fill.date} {fill.side} {fill.quantity:g} {fill.instrument} @ "
            f"{format_price(fill.price)}"
            for fill in snapshot.recent_fills[-5:]
        )
        parts.append(Text(f"Recent fills: {fills}"))
    for note in snapshot.notes:
        parts.append(Text(f"Note: {note}", style="yellow"))
    parts.append(Text(snapshot.disclaimer, style="dim"))

    title = f" Signals · {snapshot.strategy} · as of {snapshot.as_of} "
    subtitle = f" {snapshot.mode} mode · {snapshot.granularity} · {snapshot.data_source} "
    output.print(
        Panel(
            Group(*parts),
            title=Text(title, style="bold"),
            subtitle=Text(subtitle, style="dim"),
            border_style="cyan",
            expand=False,
        )
    )


# ─────────────────────────────────────────────────────────────────────
# Cross-strategy scan
# ─────────────────────────────────────────────────────────────────────

OPPORTUNITY_COLUMNS = [
    "strategy",
    "instrument",
    "action",
    "status",
    "kind",
    "bars_ago",
    "since",
    "target_weight",
    "held_weight",
    "last_price",
    "detail",
    "as_of",
    "mode",
    "strategy_cagr",
    "strategy_sharpe",
    "strategy_max_drawdown",
]
CONSENSUS_COLUMNS = [
    "instrument",
    "strategies",
    "long",
    "short",
    "flat",
    "net",
    "fresh_entries",
    "fresh_exits",
    "long_in",
    "short_in",
]


_EXAMPLE_NAME = re.compile(r"^Example(Weights|Orders|WF)(\d+)_(.+)$")
_EXAMPLE_CODES = {"Weights": "W", "Orders": "O", "WF": "WF"}


def short_strategy_name(name: str) -> str:
    """``ExampleWeights01_DailySMATrend`` -> ``W01 DailySMATrend`` (catalog code)."""
    match = _EXAMPLE_NAME.match(name)
    if match is None:
        return name
    kind, number, rest = match.groups()
    return f"{_EXAMPLE_CODES[kind]}{number} {rest}"


def load_snapshots(directory: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read every snapshot JSON file in a directory (sorted by file name)."""
    snapshots: list[dict[str, Any]] = []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("instruments"), list):
            snapshots.append(payload)
    return snapshots


def _order_detail(order: dict[str, Any]) -> str:
    parts = [str(order.get("order_type", ""))]
    if order.get("limit_price") is not None:
        parts.append(f"limit {format_price(_finite(order['limit_price']))}")
    if order.get("stop_price") is not None:
        parts.append(f"stop {format_price(_finite(order['stop_price']))}")
    if order.get("trail"):
        parts.append(f"trail {order['trail']}")
    return " ".join(parts)


def summarize_scan(snapshots: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank fresh signals across strategies and count stances per instrument.

    Returns ``(opportunities, consensus)``. Opportunities are entries, exits
    and reversals that are pending or traded within the freshness window, plus
    working *entry* orders (identical working orders are merged with a count);
    re-sizes and deferred trades stay in the per-strategy snapshots. They are
    ranked by the rule's own Sharpe ratio, then by recency. Consensus counts,
    for every instrument, how many strategies want to be long, short or flat
    after the latest bar.
    """
    rows: list[dict[str, Any]] = []
    stances: dict[str, dict[str, Any]] = {}
    for snap in snapshots:
        strategy = short_strategy_name(str(snap.get("strategy", "")))
        stats = snap.get("stats") or {}
        common = {
            "strategy": strategy,
            "as_of": snap.get("as_of"),
            "mode": snap.get("mode"),
            "strategy_cagr": _finite(stats.get("cagr")),
            "strategy_sharpe": _finite(stats.get("sharpe")),
            "strategy_max_drawdown": _finite(stats.get("max_drawdown")),
        }
        for item in snap.get("instruments", []):
            instrument = str(item.get("instrument"))
            entry = stances.setdefault(
                instrument,
                {"long": [], "short": [], "flat": [], "fresh_entries": 0, "fresh_exits": 0},
            )
            stance = str(item.get("stance", "flat"))
            entry.setdefault(stance, []).append(strategy)
            action = str(item.get("action", ""))
            status = str(item.get("status", ""))
            if status in ("pending", "done"):
                if action in ENTRY_ACTIONS:
                    entry["fresh_entries"] += 1
                elif action in EXIT_ACTIONS:
                    entry["fresh_exits"] += 1
                rows.append(
                    {
                        **common,
                        "instrument": instrument,
                        "action": action,
                        "status": status,
                        "kind": "signal",
                        "bars_ago": int(item.get("bars_in_stance", 0)),
                        "since": item.get("since"),
                        "target_weight": _finite(item.get("target_weight")),
                        "held_weight": _finite(item.get("held_weight")),
                        "last_price": _finite(item.get("last_price")),
                        "detail": "",
                    }
                )
        last_prices = {
            str(item.get("instrument")): _finite(item.get("last_price"))
            for item in snap.get("instruments", [])
        }
        merged: dict[tuple[str, str, str], dict[str, Any]] = {}
        for order in snap.get("working_orders", []):
            if order.get("intent") != "entry":
                continue
            instrument = str(order.get("instrument"))
            key = (instrument, str(order.get("side", "")), _order_detail(order))
            if key in merged:
                merged[key]["_count"] += 1
                continue
            merged[key] = {
                **common,
                "instrument": instrument,
                "action": str(order.get("side", "")),
                "status": "working",
                "kind": "order",
                "bars_ago": 0,
                "since": order.get("submitted"),
                "target_weight": None,
                "held_weight": None,
                "last_price": last_prices.get(instrument),
                "detail": key[2],
                "_count": 1,
            }
        for order_row in merged.values():
            count = order_row.pop("_count")
            if count > 1:
                order_row["detail"] = f"{order_row['detail']} x{count}"
            rows.append(order_row)

    opportunities = pd.DataFrame(rows, columns=OPPORTUNITY_COLUMNS)
    if not opportunities.empty:
        opportunities = (
            opportunities.assign(_sharpe=opportunities["strategy_sharpe"].fillna(-np.inf))
            .sort_values(
                ["_sharpe", "bars_ago", "strategy", "instrument"],
                ascending=[False, True, True, True],
            )
            .drop(columns="_sharpe")
            .reset_index(drop=True)
        )

    consensus_rows = [
        {
            "instrument": instrument,
            "strategies": len(entry["long"]) + len(entry["short"]) + len(entry["flat"]),
            "long": len(entry["long"]),
            "short": len(entry["short"]),
            "flat": len(entry["flat"]),
            "net": len(entry["long"]) - len(entry["short"]),
            "fresh_entries": entry["fresh_entries"],
            "fresh_exits": entry["fresh_exits"],
            "long_in": "; ".join(entry["long"]),
            "short_in": "; ".join(entry["short"]),
        }
        for instrument, entry in stances.items()
    ]
    consensus = pd.DataFrame(consensus_rows, columns=CONSENSUS_COLUMNS)
    if not consensus.empty:
        consensus = consensus.sort_values(
            ["strategies", "net", "instrument"], ascending=[False, False, True]
        ).reset_index(drop=True)
    return opportunities, consensus


def render_scan_summary(
    opportunities: pd.DataFrame,
    consensus: pd.DataFrame,
    *,
    scanned: int,
    failed: list[str],
    as_of: list[str],
    fresh_bars: int,
    console: Any = None,
    max_rows: int = 40,
) -> None:
    """Print the cross-strategy scan: fresh signals, working entries, consensus."""
    from rich import box
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    force = os.getenv("QJ_FORCE_COLOR", "").strip().lower() in {"1", "true", "yes", "on"}
    output = console or Console(highlight=False, force_terminal=True if force else None)
    if console is None and not output.is_terminal:
        output.width = 140

    dates = sorted({value[:10] for value in as_of if value})
    when = dates[0] if len(dates) == 1 else (f"{dates[0]} .. {dates[-1]}" if dates else "-")
    output.print(
        Text(
            f"\nSignal scan · {scanned} strategies · data as of {when} · "
            f"fresh = last {fresh_bars} bars",
            style="bold cyan",
        )
    )

    def stat(value: Any, *, percent: bool) -> str:
        number = _finite(value)
        if number is None:
            return "-"
        return f"{number * 100:.1f}%" if percent else f"{number:.2f}"

    if opportunities.empty:
        output.print(Text("No pending trades, fresh signals or working entries.", style="bold"))
    else:
        table = Table(
            title=f"Signals and working entries, best rules first ({len(opportunities)})",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            pad_edge=False,
            show_edge=False,
        )
        table.add_column("Strategy", no_wrap=True, max_width=26, overflow="ellipsis")
        for column in ("Instrument", "Action", "Status"):
            table.add_column(column, no_wrap=True)
        for column in ("Bars", "Target", "Held", "Last"):
            table.add_column(column, justify="right")
        table.add_column("Detail")
        for column in ("Rule CAGR", "Sharpe", "Max DD"):
            table.add_column(column, justify="right")
        for row in opportunities.head(max_rows).itertuples(index=False):
            table.add_row(
                str(row.strategy),
                str(row.instrument),
                Text(str(row.action), style=_ACTION_STYLES.get(str(row.action), "")),
                Text(str(row.status), style="bold" if row.status == "pending" else "dim"),
                str(row.bars_ago),
                format_weight(_finite(row.target_weight)),
                format_weight(_finite(row.held_weight)),
                format_price(_finite(row.last_price)),
                str(row.detail or ""),
                stat(row.strategy_cagr, percent=True),
                stat(row.strategy_sharpe, percent=False),
                stat(row.strategy_max_drawdown, percent=True),
            )
        output.print(table)
        if len(opportunities) > max_rows:
            output.print(Text(f"... {len(opportunities) - max_rows} more in opportunities.csv"))

    covered = consensus[consensus["strategies"] >= 2] if not consensus.empty else consensus
    if not covered.empty:
        table = Table(
            title="Consensus across rules (instruments in 2+ rules)",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            pad_edge=False,
            show_edge=False,
        )
        for column in ("Instrument", "Rules", "Long", "Short", "Flat", "Fresh entries", "Exits"):
            table.add_column(column, justify="left" if column == "Instrument" else "right")
        for row in covered.head(max_rows).itertuples(index=False):
            table.add_row(
                str(row.instrument),
                str(row.strategies),
                Text(str(row.long), style="green" if row.long else "dim"),
                Text(str(row.short), style="magenta" if row.short else "dim"),
                str(row.flat),
                str(row.fresh_entries or ""),
                str(row.fresh_exits or ""),
            )
        output.print(table)

    if failed:
        output.print(Text(f"Not scanned ({len(failed)}): {', '.join(failed)}", style="yellow"))
    output.print(Text(DISCLAIMER, style="dim"))
