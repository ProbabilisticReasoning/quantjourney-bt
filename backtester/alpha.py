# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Alpha: the return a strategy earns beyond what its benchmark exposure explains.

For a finished run, on daily returns, we estimate

    r_strategy - rf = alpha + beta * (r_benchmark - rf) + e

against two benchmarks:

* **market** - the strategy's declared ``benchmark_symbol`` (SPY for most
  examples), loaded through the same public-data provider as the run;
* **universe** - an equal-weight, daily-rebalanced buy-and-hold of the
  strategy's own instruments, built from the bars the run already loaded. Its
  alpha is the value the rule's timing and selection add over simply holding
  what it trades.

Accounting details that matter for alpha:

* The engine pays nothing on idle cash and charges nothing for leverage. Here
  cash held at the start of each day (from the ledger) earns the risk-free
  rate, borrowed cash pays it, and short-sale proceeds beyond NAV are not
  credited (a stand-in for borrow costs). Without this, a rule that often sits
  in cash would show negative alpha from the engine's simplification alone.
* The risk-free rate is the 13-week T-bill yield (``^IRX``) when the data
  provider has it, else ``QJ_RF_RATE_ANNUAL`` (default 2%).
* Standard errors are Newey-West (HAC), robust to the autocorrelation and
  changing volatility of daily strategy returns. Alpha is the daily intercept
  times periods per year; p-values use the normal approximation, which is
  accurate at the 250+ daily observations a meaningful estimate needs.

Testing many strategies at once makes some look significant by luck, so
:func:`summarize_alpha` adds Benjamini-Hochberg q-values (false discovery
rate) across a scan. Alpha is in-sample: the example rules were designed with
hindsight, so treat it as an upper bound on what they would earn live.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RF_ANNUAL = 0.02
RISK_FREE_SYMBOL = "^IRX"
MIN_OBSERVATIONS = 252
_MIN_REGRESSION_OBSERVATIONS = 30
_INTRADAY = {"1m", "2m", "5m", "15m", "30m", "1h"}

DISCLAIMER = (
    "In-sample alpha of example rules designed with hindsight, net of the costs the "
    "strategy models; not a forecast and not investment advice."
)


@dataclass
class AlphaEstimate:
    """Regression of strategy excess returns on one benchmark's excess returns."""

    benchmark: str
    alpha: float | None
    alpha_t: float | None
    alpha_p: float | None
    beta: float | None
    r_squared: float | None
    correlation: float | None
    information_ratio: float | None
    tracking_error: float | None
    observations: int
    first_half_alpha: float | None = None
    first_half_t: float | None = None
    second_half_alpha: float | None = None
    second_half_t: float | None = None


@dataclass
class AlphaReport:
    """Alpha of one strategy run against its market and universe benchmarks."""

    strategy: str
    start: str
    end: str
    observations: int
    periods_per_year: float
    risk_free: str
    data_source: str
    excess_return: float | None
    market: AlphaEstimate | None
    universe: AlphaEstimate | None
    universe_instruments: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    generated_at: str = ""
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        payload = _json_safe(asdict(self))
        if not isinstance(payload, dict):  # pragma: no cover - asdict returns a dict
            raise TypeError("report did not serialise to an object")
        return payload

    def write_json(self, path: str | os.PathLike[str]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return target


# ─────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────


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


def newey_west_lags(observations: int) -> int:
    """Newey-West (1994) rule of thumb: floor(4 * (n / 100) ** (2 / 9))."""
    return max(int(math.floor(4.0 * (observations / 100.0) ** (2.0 / 9.0))), 1)


def ols_hac(
    y: np.ndarray, x: np.ndarray, lags: int | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """OLS of ``y`` on ``[1, x]`` with Newey-West standard errors.

    Returns ``(coefficients, standard_errors, r_squared)`` where coefficient 0
    is the intercept. Uses the Bartlett kernel and the n / (n - k) small-sample
    correction.
    """
    n = len(y)
    design = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(design.T @ design)
    coefficients = xtx_inv @ design.T @ y
    residuals = y - design @ coefficients
    max_lag = newey_west_lags(n) if lags is None else lags
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, min(max_lag, n - 1) + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    covariance = xtx_inv @ meat @ xtx_inv * (n / max(n - design.shape[1], 1))
    standard_errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    total = float(((y - y.mean()) ** 2).sum())
    r_squared = 1.0 - float(residuals @ residuals) / total if total > 0 else math.nan
    return coefficients, standard_errors, r_squared


def two_sided_p(t_stat: float) -> float:
    """Two-sided p-value under the normal approximation."""
    return math.erfc(abs(t_stat) / math.sqrt(2.0))


def benjamini_hochberg(pvalues: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg q-values; ``None`` entries are skipped and kept."""
    valid: list[tuple[int, float]] = []
    for index, raw in enumerate(pvalues):
        number = _finite(raw)
        if number is not None:
            valid.append((index, number))
    qvalues: list[float | None] = [None] * len(pvalues)
    if not valid:
        return qvalues
    ordered = sorted(valid, key=lambda item: item[1])
    total = len(ordered)
    running = 1.0
    for rank in range(total, 0, -1):
        index, p = ordered[rank - 1]
        running = min(running, p * total / rank)
        qvalues[index] = min(running, 1.0)
    return qvalues


def _fit(
    strategy: pd.Series, benchmark: pd.Series, risk_free: pd.Series, periods: float
) -> tuple[float, float, float, float, float, int] | None:
    """Return ``(alpha, t, p, beta, r2, n)`` or None when too short."""
    frame = pd.concat({"s": strategy, "b": benchmark, "rf": risk_free}, axis=1).dropna()
    if len(frame) < _MIN_REGRESSION_OBSERVATIONS or float(frame["b"].std()) == 0.0:
        return None
    y = (frame["s"] - frame["rf"]).to_numpy(dtype=float)
    x = (frame["b"] - frame["rf"]).to_numpy(dtype=float)
    coefficients, errors, r_squared = ols_hac(y, x)
    alpha_daily, beta = float(coefficients[0]), float(coefficients[1])
    t_stat = alpha_daily / float(errors[0]) if errors[0] > 0 else math.nan
    return (
        alpha_daily * periods,
        t_stat,
        two_sided_p(t_stat) if math.isfinite(t_stat) else math.nan,
        beta,
        r_squared,
        len(frame),
    )


def estimate_alpha(
    strategy: pd.Series,
    benchmark: pd.Series,
    risk_free: pd.Series,
    *,
    periods_per_year: float,
    label: str,
) -> AlphaEstimate | None:
    """Alpha, beta and fit statistics of ``strategy`` against ``benchmark``.

    All three inputs are per-period simple returns on a shared index; the
    risk-free series is per period too. Also fits each half of the sample, to
    show whether the alpha held up over time.
    """
    frame = pd.concat({"s": strategy, "b": benchmark, "rf": risk_free}, axis=1).dropna()
    full = _fit(frame["s"], frame["b"], frame["rf"], periods_per_year)
    if full is None:
        return None
    alpha, t_stat, p_value, beta, r_squared, observations = full
    active = frame["s"] - frame["b"]
    active_std = float(active.std())
    tracking_error = active_std * math.sqrt(periods_per_year) if active_std > 0 else None
    middle = len(frame) // 2
    first = _fit(
        frame["s"].iloc[:middle],
        frame["b"].iloc[:middle],
        frame["rf"].iloc[:middle],
        periods_per_year,
    )
    second = _fit(
        frame["s"].iloc[middle:],
        frame["b"].iloc[middle:],
        frame["rf"].iloc[middle:],
        periods_per_year,
    )
    return AlphaEstimate(
        benchmark=label,
        alpha=_finite(alpha),
        alpha_t=_finite(t_stat),
        alpha_p=_finite(p_value),
        beta=_finite(beta),
        r_squared=_finite(r_squared),
        correlation=_finite(frame["s"].corr(frame["b"])),
        information_ratio=_finite(float(active.mean()) * periods_per_year / tracking_error)
        if tracking_error
        else None,
        tracking_error=_finite(tracking_error),
        observations=observations,
        first_half_alpha=_finite(first[0]) if first else None,
        first_half_t=_finite(first[1]) if first else None,
        second_half_alpha=_finite(second[0]) if second else None,
        second_half_t=_finite(second[1]) if second else None,
    )


# ─────────────────────────────────────────────────────────────────────
# Building a report from a run
# ─────────────────────────────────────────────────────────────────────


def _daily(series: pd.Series, intraday: bool) -> pd.Series:
    """Last value per UTC calendar day for intraday series; unchanged otherwise."""
    clean = series.astype(float).dropna()
    if not intraday or clean.empty:
        return clean
    index = pd.DatetimeIndex(clean.index)
    if index.tz is None:
        index = index.tz_localize("UTC")
    clean.index = index.tz_convert("UTC")
    daily = clean.groupby(clean.index.normalize()).last()
    daily.index = pd.DatetimeIndex(daily.index).rename("date")
    return daily


def _price_returns(frame: pd.DataFrame, intraday: bool) -> pd.DataFrame:
    prices = frame.astype(float)
    if intraday:
        prices = prices.apply(lambda column: _daily(column, True))
    return prices.pct_change(fill_method=None)


def _universe_returns(bt: Any, intraday: bool) -> tuple[pd.Series | None, list[str]]:
    data = getattr(bt, "instruments_data", None)
    try:
        prices = data.get_feature("adj_close") if data is not None else None
    except (AttributeError, KeyError, ValueError):
        prices = None
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        return None, []
    returns = _price_returns(prices, intraday)
    # Daily-rebalanced equal weight across the instruments trading that day.
    universe = returns.mean(axis=1, skipna=True).iloc[1:]
    return universe, [str(column) for column in prices.columns]


def _data_config(bt: Any) -> Any:
    from backtester.public_data import resolve_local_data_config

    config = getattr(bt, "_local_data_config", None)
    if config is not None:
        return config
    # Hosted or custom runs: fetch benchmark and T-bill data from Yahoo.
    return resolve_local_data_config("public", getattr(bt, "_data_dir", None))


def _load_close(symbol: str, start: str, end: str, config: Any) -> pd.Series | None:
    from backtester.public_data import load_local_ohlcv

    try:
        frames, _ = load_local_ohlcv([symbol], start, end, "1d", config)
    except Exception:
        return None
    frame = frames.get(symbol.strip().upper())
    if frame is None or frame.empty:
        return None
    return frame["adj_close"].astype(float)


def _risk_free(
    index: pd.DatetimeIndex, start: str, end: str, periods: float, config: Any
) -> tuple[pd.Series, str]:
    yield_pct = _load_close(RISK_FREE_SYMBOL, start, end, config) if config else None
    if yield_pct is not None and yield_pct.notna().any():
        aligned = yield_pct.reindex(yield_pct.index.union(index)).ffill().bfill().reindex(index)
        return aligned / 100.0 / periods, "13-week T-bill yield (^IRX)"
    raw = os.getenv("QJ_RF_RATE_ANNUAL", "").strip()
    try:
        annual = float(raw) if raw else DEFAULT_RF_ANNUAL
    except ValueError:
        annual = DEFAULT_RF_ANNUAL
    return pd.Series(annual / periods, index=index), f"constant {annual * 100:.2f}%/yr"


def _cash_fraction(portfolio: Any, nav: pd.Series, intraday: bool) -> pd.Series | None:
    cash = getattr(portfolio, "cash", None)
    if isinstance(cash, pd.Series) and not cash.empty:
        fraction = _daily(cash, intraday) / nav
    else:
        weights = getattr(portfolio, "weights", None)
        if not isinstance(weights, pd.DataFrame) or weights.empty:
            return None
        net = weights.astype(float).fillna(0.0).sum(axis=1)
        fraction = 1.0 - _daily(net, intraday)
    # Cash at the START of each day earns that day's rate; at most 100% of NAV
    # is credited, so short-sale proceeds never look like free income.
    return fraction.reindex(nav.index).shift(1).clip(upper=1.0).fillna(1.0)


def build_alpha_report(bt: Any) -> AlphaReport:
    """Alpha of a finished run against its market and universe benchmarks."""
    portfolio = getattr(bt, "portfolio_data", None)
    nav_raw = getattr(portfolio, "net_asset_value", None)
    if not isinstance(nav_raw, pd.Series) or nav_raw.dropna().empty:
        raise ValueError("Run the strategy (run_strategy) before building an alpha report")

    granularity = str(getattr(bt, "_granularity", "1d"))
    intraday = granularity in _INTRADAY
    nav = _daily(nav_raw, intraday)
    nav = nav[nav > 0]
    periods = 252.0 if intraday else float(getattr(portfolio, "periods_per_year", 252) or 252)
    period = getattr(bt, "backtest_period", None)
    start = str(getattr(period, "start", nav.index[0].date()))
    end = str(getattr(period, "end", nav.index[-1].date()))
    response = getattr(bt, "_api_response", None)
    summary = response.get("summary") if isinstance(response, dict) else None
    data_source = str((summary or {}).get("source") or getattr(bt, "_source", "") or "unknown")
    synthetic = data_source == "sample"
    notes: list[str] = []

    config = None if synthetic else _data_config(bt)
    returns = nav.pct_change().iloc[1:]
    risk_free, rf_label = _risk_free(pd.DatetimeIndex(returns.index), start, end, periods, config)
    cash_fraction = _cash_fraction(portfolio, nav, intraday)
    if cash_fraction is not None:
        returns = returns + cash_fraction.reindex(returns.index).fillna(1.0) * risk_free
        notes.append(
            "Idle cash earns, and leverage pays, the risk-free rate (the engine itself "
            "pays 0% on cash). Short borrow fees are not modelled."
        )

    market: AlphaEstimate | None = None
    benchmark_symbol = str((getattr(bt, "_benchmark", None) or {}).get("symbol") or "")
    if synthetic:
        notes.insert(0, "Synthetic sample data: alpha against real markets is meaningless.")
    elif benchmark_symbol:
        bench_close = _load_close(benchmark_symbol, start, end, config)
        if bench_close is None:
            notes.append(f"Benchmark {benchmark_symbol} unavailable; market alpha skipped.")
        else:
            bench_returns = bench_close.pct_change(fill_method=None).iloc[1:]
            market = estimate_alpha(
                returns,
                bench_returns,
                risk_free,
                periods_per_year=periods,
                label=benchmark_symbol,
            )

    universe_returns, instruments = _universe_returns(bt, intraday)
    universe: AlphaEstimate | None = None
    if universe_returns is not None:
        universe = estimate_alpha(
            returns,
            universe_returns,
            risk_free,
            periods_per_year=periods,
            label=f"equal-weight universe ({len(instruments)})",
        )

    observations = int(returns.notna().sum())
    if observations < MIN_OBSERVATIONS:
        notes.append(
            f"Only {observations} daily returns: far too short for a reliable alpha estimate."
        )
    excess = (returns - risk_free).dropna()
    return AlphaReport(
        strategy=str(getattr(bt, "strategy_name", "strategy")),
        start=nav.index[0].strftime("%Y-%m-%d"),
        end=nav.index[-1].strftime("%Y-%m-%d"),
        observations=observations,
        periods_per_year=periods,
        risk_free=rf_label,
        data_source=data_source,
        excess_return=_finite(float(excess.mean()) * periods) if len(excess) else None,
        market=market,
        universe=universe,
        universe_instruments=instruments,
        notes=notes,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def alpha_filename(strategy: str) -> str:
    """Portable JSON file name for a strategy's alpha report."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", strategy).strip("_") + ".json"


# ─────────────────────────────────────────────────────────────────────
# Rendering and cross-strategy summary
# ─────────────────────────────────────────────────────────────────────


def _pct(value: Any, *, signed: bool = True) -> str:
    number = _finite(value)
    if number is None:
        return "-"
    return f"{number * 100:+.1f}%" if signed else f"{number * 100:.1f}%"


def _num(value: Any, digits: int = 2) -> str:
    number = _finite(value)
    return "-" if number is None else f"{number:.{digits}f}"


def verdict(estimate: AlphaEstimate | dict[str, Any] | None) -> str:
    """Plain-language reading of one estimate's t-statistic."""
    if estimate is None:
        return "not estimated"
    t_stat = _finite(estimate.get("alpha_t") if isinstance(estimate, dict) else estimate.alpha_t)
    if t_stat is None:
        return "not estimated"
    if t_stat >= 2.0:
        return "positive, t >= 2"
    if t_stat <= -2.0:
        return "negative, t <= -2"
    return "not significant"


def render_alpha_report(report: AlphaReport, *, console: Any = None) -> None:
    """Print one strategy's alpha as a terminal panel."""
    from rich import box
    from rich.console import Console, Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    force = os.getenv("QJ_FORCE_COLOR", "").strip().lower() in {"1", "true", "yes", "on"}
    output = console or Console(highlight=False, force_terminal=True if force else None)
    if console is None and not output.is_terminal:
        output.width = 120

    table = Table(box=box.SIMPLE_HEAD, pad_edge=False, show_edge=False)
    table.add_column("Benchmark", no_wrap=True)
    for column in ("Alpha/yr", "t", "p", "Beta", "R²", "IR", "1st half", "2nd half"):
        table.add_column(column, justify="right")
    table.add_column("Reading", no_wrap=True)
    for estimate in (report.market, report.universe):
        if estimate is None:
            continue
        reading = verdict(estimate)
        style = (
            "green"
            if reading.startswith("positive")
            else ("red" if reading.startswith("negative") else "")
        )
        table.add_row(
            estimate.benchmark,
            _pct(estimate.alpha),
            _num(estimate.alpha_t),
            _num(estimate.alpha_p, 3),
            _num(estimate.beta),
            _num(estimate.r_squared),
            _num(estimate.information_ratio),
            _pct(estimate.first_half_alpha),
            _pct(estimate.second_half_alpha),
            Text(reading, style=style),
        )
    parts: list[Any] = [table]
    if report.market is None and report.universe is None:
        parts = [Text("No benchmark data to estimate alpha against.", style="bold")]
    parts.append(
        Text(
            f"Excess return over cash: {_pct(report.excess_return)}/yr · "
            f"risk-free: {report.risk_free} · {report.observations} daily returns",
            style="dim",
        )
    )
    for note in report.notes:
        parts.append(Text(f"Note: {note}", style="yellow"))
    parts.append(Text(report.disclaimer, style="dim"))
    output.print(
        Panel(
            Group(*parts),
            title=Text(
                f" Alpha · {report.strategy} · {report.start} → {report.end} ", style="bold"
            ),
            border_style="magenta",
            expand=False,
        )
    )


ALPHA_COLUMNS = [
    "strategy",
    "years",
    "benchmark",
    "alpha",
    "alpha_t",
    "alpha_p",
    "alpha_q",
    "beta",
    "r_squared",
    "information_ratio",
    "first_half_alpha",
    "second_half_alpha",
    "universe_alpha",
    "universe_t",
    "universe_q",
    "universe_beta",
    "excess_return",
    "observations",
]


def load_alpha_reports(directory: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read every alpha report JSON file in a directory (sorted by name)."""
    reports: list[dict[str, Any]] = []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and "market" in payload and "universe" in payload:
            reports.append(payload)
    return reports


def summarize_alpha(reports: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per strategy, ranked by market alpha t-stat, with FDR q-values."""
    from backtester.signals import short_strategy_name

    rows: list[dict[str, Any]] = []
    for report in reports:
        market = report.get("market") or {}
        universe = report.get("universe") or {}
        periods = _finite(report.get("periods_per_year")) or 252.0
        rows.append(
            {
                "strategy": short_strategy_name(str(report.get("strategy", ""))),
                "years": (report.get("observations") or 0) / periods,
                "benchmark": market.get("benchmark", "-") if market else "-",
                "alpha": _finite(market.get("alpha")),
                "alpha_t": _finite(market.get("alpha_t")),
                "alpha_p": _finite(market.get("alpha_p")),
                "beta": _finite(market.get("beta")),
                "r_squared": _finite(market.get("r_squared")),
                "information_ratio": _finite(market.get("information_ratio")),
                "first_half_alpha": _finite(market.get("first_half_alpha")),
                "second_half_alpha": _finite(market.get("second_half_alpha")),
                "universe_alpha": _finite(universe.get("alpha")),
                "universe_t": _finite(universe.get("alpha_t")),
                "universe_p": _finite(universe.get("alpha_p")),
                "universe_beta": _finite(universe.get("beta")),
                "excess_return": _finite(report.get("excess_return")),
                "observations": int(report.get("observations") or 0),
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(columns=ALPHA_COLUMNS)
    # FDR only over estimates with enough history to mean anything.
    usable = table["observations"] >= MIN_OBSERVATIONS
    for p_column, q_column in (("alpha_p", "alpha_q"), ("universe_p", "universe_q")):
        pvalues = [p if ok else None for p, ok in zip(table[p_column], usable, strict=True)]
        table[q_column] = benjamini_hochberg(pvalues)
    table = table.assign(_rank=table["alpha_t"].fillna(-np.inf))
    table = table.sort_values(["_rank", "strategy"], ascending=[False, True])
    return table.drop(columns=["_rank", "universe_p"]).reset_index(drop=True)[ALPHA_COLUMNS]


def render_alpha_table(
    table: pd.DataFrame, *, failed: Sequence[str] = (), console: Any = None
) -> None:
    """Print the cross-strategy alpha league table with an FDR summary."""
    from rich import box
    from rich.console import Console
    from rich.table import Table
    from rich.text import Text

    force = os.getenv("QJ_FORCE_COLOR", "").strip().lower() in {"1", "true", "yes", "on"}
    output = console or Console(highlight=False, force_terminal=True if force else None)
    if console is None and not output.is_terminal:
        output.width = 150

    if table.empty:
        output.print(Text("No alpha reports were produced.", style="bold"))
        return
    view = Table(
        title=f"Alpha by strategy ({len(table)}), ranked by market alpha t-stat",
        title_justify="left",
        box=box.SIMPLE_HEAD,
        pad_edge=False,
        show_edge=False,
    )
    view.add_column("Strategy", no_wrap=True, max_width=28, overflow="ellipsis")
    view.add_column("Years", justify="right")
    view.add_column("Bench", no_wrap=True)
    for column in ("Alpha/yr", "t", "q", "Beta", "1st half", "2nd half", "vs universe", "t ", "q "):
        view.add_column(column, justify="right")
    for row in table.itertuples(index=False):
        t_value = _finite(row.alpha_t)
        style = "green" if (t_value or 0) >= 2 else ("red" if (t_value or 0) <= -2 else "")
        view.add_row(
            str(row.strategy),
            f"{row.years:.1f}",
            str(row.benchmark),
            Text(_pct(row.alpha), style=style),
            Text(_num(row.alpha_t), style=style),
            _num(row.alpha_q),
            _num(row.beta),
            _pct(row.first_half_alpha),
            _pct(row.second_half_alpha),
            _pct(row.universe_alpha),
            _num(row.universe_t),
            _num(row.universe_q),
        )
    output.print(view)

    usable = table[table["observations"] >= MIN_OBSERVATIONS]
    raw = int((usable["alpha_p"] < 0.05).sum())
    positive_fdr = int(((usable["alpha_q"] < 0.10) & (usable["alpha"] > 0)).sum())
    universe_fdr = int(((usable["universe_q"] < 0.10) & (usable["universe_alpha"] > 0)).sum())
    expected = 0.05 * len(usable)
    output.print(
        Text(
            f"{raw} of {len(usable)} strategies have p < 0.05 against their market benchmark "
            f"(about {expected:.1f} expected by chance alone). Positive alpha surviving a 10% "
            f"false discovery rate: {positive_fdr} vs market, {universe_fdr} vs own universe.",
            style="bold",
        )
    )
    output.print(
        Text(
            "Alpha/yr: annualized intercept of excess returns on benchmark excess returns, "
            "idle cash at the T-bill rate · t: Newey-West · q: Benjamini-Hochberg across the "
            "table · vs universe: alpha over equal-weight buy-and-hold of the strategy's own "
            "instruments.",
            style="dim",
        )
    )
    if failed:
        output.print(Text(f"Not estimated ({len(failed)}): {', '.join(failed)}", style="yellow"))
    output.print(Text(DISCLAIMER, style="dim"))
