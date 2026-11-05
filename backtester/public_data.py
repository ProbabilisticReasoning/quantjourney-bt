# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Credential-free market data from public sources and local CSV files.

Two local providers build the same ``/bt/prepare``-compatible payload that the
hosted QuantJourney API returns, so every strategy runs unchanged:

``yfinance``
    Downloads OHLCV bars from Yahoo Finance through the optional ``yfinance``
    package (``pip install "quantjourney-bt[data]"``) and caches each symbol as
    a CSV file under the data directory. Later runs reuse the cache, so a
    result is reproducible and works offline once the data is downloaded.

``csv``
    Reads ``<data_dir>/<interval>/<SYMBOL>.csv`` or ``<data_dir>/<SYMBOL>.csv``
    and never touches the network. A cache written by the ``yfinance``
    provider is a valid ``csv`` data directory, and so is any directory of
    CSV files with Date/Open/High/Low/Close[/Adj Close]/Volume columns.

Select a provider with ``Backtester(source="public")`` or
``Backtester(source="csv", data_dir=...)``, or set ``QJ_LOCAL_DATA=yfinance``
or ``QJ_LOCAL_DATA=csv`` (the launcher's ``--public-data`` / ``--data-dir``
flags do this). ``QJ_DATA_DIR`` sets the directory, ``QJ_DATA_REFRESH=1``
forces a fresh download and ``QJ_DATA_ADJUST=0`` keeps raw (unadjusted) OHLC.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtester.sample_data import OHLCV_FIELDS, build_bt_payload_from_ohlcv

try:
    from backtester.utils.logger import logger
except Exception:  # pragma: no cover - logger import is best effort
    logger = logging.getLogger("backtester")

DEFAULT_DATA_DIR = Path("data") / "public"
DEFAULT_MAX_AGE_MINUTES = 60.0
# Bump when the cache layout or timestamp convention changes; older caches are
# re-downloaded instead of being trusted.
CACHE_FORMAT = 2
YFINANCE_PROVIDER = "yfinance"
CSV_PROVIDER = "csv"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_PROVIDER_ALIASES = {
    "public": YFINANCE_PROVIDER,
    "local": YFINANCE_PROVIDER,
    "yahoo": YFINANCE_PROVIDER,
    "yfinance": YFINANCE_PROVIDER,
    "local_yfinance": YFINANCE_PROVIDER,
    "csv": CSV_PROVIDER,
    "local_csv": CSV_PROVIDER,
    "offline": CSV_PROVIDER,
}
# ``source`` values that select a local provider. ``"yfinance"`` is excluded on
# purpose: for the Backtester it names the hosted API's upstream provider.
_LOCAL_SOURCES = {
    "public": YFINANCE_PROVIDER,
    "local": YFINANCE_PROVIDER,
    "local_yfinance": YFINANCE_PROVIDER,
    "csv": CSV_PROVIDER,
    "local_csv": CSV_PROVIDER,
}
_COLUMN_ALIASES = {
    "date": "date",
    "datetime": "date",
    "timestamp": "date",
    "time": "date",
    "index": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj_close": "adj_close",
    "adjclose": "adj_close",
    "adjusted_close": "adj_close",
    "volume": "volume",
    "vol": "volume",
}
_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_INTRADAY = {"1m", "2m", "5m", "15m", "30m", "1h"}

Downloader = Callable[[str, pd.Timestamp, pd.Timestamp, str], pd.DataFrame]


class LocalDataError(ValueError):
    """Local market data could not be loaded; ``hint`` says how to fix it."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message if not hint else f"{message} {hint}")
        self.summary = message
        self.hint = hint


@dataclass(frozen=True)
class LocalDataConfig:
    """Resolved settings for one local market-data load."""

    provider: str
    data_dir: Path
    refresh: bool = False
    adjust: bool = True
    max_age_minutes: float = DEFAULT_MAX_AGE_MINUTES


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning(f"[public-data] Invalid {name}={raw!r}; using {default}")
        return default
    return max(value, 0.0)


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    return default


def resolve_local_data_config(
    source: str | None,
    data_dir: str | os.PathLike[str] | None = None,
) -> LocalDataConfig | None:
    """Return the local-data settings for a run, or ``None`` for the hosted API.

    ``QJ_LOCAL_DATA`` takes precedence over ``source`` so the repository
    launcher can switch any example strategy to public data without editing it.
    """
    env_value = os.getenv("QJ_LOCAL_DATA", "").strip().lower()
    provider: str | None = None
    if env_value and env_value not in _FALSE:
        provider = _PROVIDER_ALIASES.get(env_value)
        if provider is None and env_value in _TRUE:
            provider = YFINANCE_PROVIDER
        if provider is None:
            raise LocalDataError(
                f"Unsupported QJ_LOCAL_DATA={env_value!r}.",
                "Use 'yfinance' (public download with a local cache) or 'csv' (offline files).",
            )
    if provider is None:
        provider = _LOCAL_SOURCES.get(str(source or "").strip().lower())
    if provider is None:
        return None

    directory = data_dir or os.getenv("QJ_DATA_DIR") or DEFAULT_DATA_DIR
    return LocalDataConfig(
        provider=provider,
        data_dir=Path(directory).expanduser(),
        refresh=_env_flag("QJ_DATA_REFRESH", False),
        adjust=_env_flag("QJ_DATA_ADJUST", True),
        max_age_minutes=_env_float("QJ_DATA_MAX_AGE", DEFAULT_MAX_AGE_MINUTES),
    )


# ─────────────────────────────────────────────────────────────────────
# CSV normalisation
# ─────────────────────────────────────────────────────────────────────


def symbol_filename(symbol: str) -> str:
    """File name for a symbol, safe on macOS, Linux and Windows."""
    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", str(symbol).strip().upper())
    return f"{cleaned}.csv"


def _canonical_column(name: object) -> str:
    key = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    return _COLUMN_ALIASES.get(key, key)


def is_intraday(interval: str) -> bool:
    """True for minute/hour bars, False for daily, weekly and monthly bars."""
    return interval in _INTRADAY


def _to_utc_index(values: Iterable[Any]) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(list(values), utc=True))
    return index.rename("date")


def _to_daily_index(values: Iterable[Any]) -> pd.DatetimeIndex:
    """Calendar dates at 00:00 UTC, taken from each timestamp's own wall clock.

    Yahoo stamps a daily bar at midnight *exchange* time (``2024-07-01
    00:00+01:00`` for EURUSD=X in summer). Converting that instant to UTC would
    move the bar to the previous day, so daily bars keep their local date.
    """
    if isinstance(values, pd.DatetimeIndex):
        index = values
    else:
        items = list(values)
        try:
            with warnings.catch_warnings():
                # pandas 2 warns (pandas 3 raises) on mixed UTC offsets, e.g. a
                # file spanning a daylight-saving change; parse those one by one.
                warnings.simplefilter("error", FutureWarning)
                index = pd.DatetimeIndex(pd.to_datetime(items))
        except (FutureWarning, ValueError, TypeError):
            parsed = [pd.Timestamp(item) for item in items]
            index = pd.DatetimeIndex(
                [ts.tz_localize(None) if ts.tzinfo is not None else ts for ts in parsed]
            )
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize().tz_localize("UTC").rename("date")


def normalize_ohlcv(frame: pd.DataFrame, *, intraday: bool = False) -> pd.DataFrame:
    """Normalise a provider/CSV frame to the engine's OHLCV layout.

    Accepts Yahoo-style headers (``Open``, ``Adj Close``) or snake_case, a date
    column or a ``DatetimeIndex``, and naive or tz-aware timestamps. Returns
    float columns :data:`OHLCV_FIELDS` on a sorted, de-duplicated UTC index:
    true UTC instants for ``intraday`` bars, otherwise each bar's local
    calendar date at 00:00 UTC. Missing ``adj_close`` falls back to ``close``;
    a missing volume becomes 0; missing open/high/low fall back to close.
    """
    to_index = _to_utc_index if intraday else _to_daily_index
    if frame is None or frame.empty:
        return pd.DataFrame(columns=list(OHLCV_FIELDS), index=_to_utc_index([]))

    df = frame.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(-1)
    df.columns = [_canonical_column(col) for col in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    if "date" in df.columns:
        df.index = to_index(df.pop("date"))
    else:
        df.index = to_index(df.index)

    if "close" not in df.columns:
        if "adj_close" not in df.columns:
            raise ValueError("OHLCV data needs a Close or Adj Close column")
        df["close"] = df["adj_close"]
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]
    for field in ("open", "high", "low"):
        if field not in df.columns:
            df[field] = df["close"]
    if "volume" not in df.columns:
        df["volume"] = 0.0

    out: pd.DataFrame = df[list(OHLCV_FIELDS)].apply(pd.to_numeric, errors="coerce").astype(float)
    out = out.loc[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(subset=["close"])


def read_ohlcv_csv(path: str | os.PathLike[str], *, intraday: bool = False) -> pd.DataFrame:
    """Read one symbol's OHLCV CSV file and normalise it."""
    raw = pd.read_csv(path)
    if not raw.empty and "date" not in {_canonical_column(col) for col in raw.columns}:
        # Unnamed first column (e.g. a pandas index written without a label).
        raw = raw.rename(columns={raw.columns[0]: "date"})
    return normalize_ohlcv(raw, intraday=intraday)


def write_ohlcv_csv(
    frame: pd.DataFrame, path: str | os.PathLike[str], *, intraday: bool = False
) -> None:
    """Write a normalised OHLCV frame as CSV.

    Daily bars are written as plain dates; intraday bars as ISO-8601 UTC.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    out = frame[list(OHLCV_FIELDS)].copy()
    out.index = pd.DatetimeIndex(out.index).tz_convert("UTC").rename("date")
    out.to_csv(target, date_format="%Y-%m-%dT%H:%M:%SZ" if intraday else "%Y-%m-%d")


def adjust_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust open/high/low/close by ``adj_close / close``.

    The engine reads ``adj_close`` for signals but fills orders at ``open`` /
    ``close``. Yahoo's raw close is split-adjusted only, so without this step
    dividends would be missing from execution prices. This mirrors yfinance's
    ``auto_adjust=True`` convention.
    """
    factor = (frame["adj_close"] / frame["close"]).replace([np.inf, -np.inf], np.nan)
    factor = factor.fillna(1.0)
    adjusted = frame.copy()
    for field in ("open", "high", "low", "close"):
        adjusted[field] = frame[field] * factor
    adjusted["adj_close"] = adjusted["close"]
    return adjusted


# ─────────────────────────────────────────────────────────────────────
# Providers
# ─────────────────────────────────────────────────────────────────────


def _window(start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    first = pd.Timestamp(start)
    last = pd.Timestamp(end)
    first = first.tz_localize("UTC") if first.tzinfo is None else first.tz_convert("UTC")
    last = last.tz_localize("UTC") if last.tzinfo is None else last.tz_convert("UTC")
    if last < first:
        raise ValueError(f"backtest_period end {end!r} is before start {start!r}")
    return first.normalize(), last.normalize()


def _slice(frame: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    # The end date is inclusive: keep every bar stamped on that calendar day.
    return frame[(frame.index >= first) & (frame.index < last + pd.Timedelta(1, unit="D"))]


def yfinance_download(
    symbol: str, first: pd.Timestamp, last: pd.Timestamp, interval: str
) -> pd.DataFrame:
    """Download one symbol from Yahoo Finance (raw OHLC plus Adj Close)."""
    try:
        yf = importlib.import_module("yfinance")
    except ImportError as exc:
        raise LocalDataError(
            "Public data needs the optional yfinance package.",
            'Install it with: python -m pip install "quantjourney-bt[data]" '
            "(or pip install yfinance), or use CSV files with --data-dir.",
        ) from exc

    history = yf.Ticker(symbol).history(
        start=first.strftime("%Y-%m-%d"),
        # Yahoo treats ``end`` as exclusive; ask for the day after.
        end=(last + pd.Timedelta(1, unit="D")).strftime("%Y-%m-%d"),
        interval=interval,
        auto_adjust=False,
        actions=False,
        raise_errors=False,
    )
    return normalize_ohlcv(history, intraday=is_intraday(interval))


def _meta_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(".meta.json")


def _read_meta(csv_path: Path) -> dict[str, Any]:
    try:
        meta = json.loads(_meta_path(csv_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _cache_covers(
    meta: dict[str, Any],
    first: pd.Timestamp,
    last: pd.Timestamp,
    *,
    max_age_minutes: float,
    now: pd.Timestamp | None = None,
) -> bool:
    """Whether a cache entry can serve ``first..last`` without a download.

    The cached range must cover the request. If every requested day had ended
    before the download, the cache is final; otherwise (a window ending today)
    it is fresh only for ``max_age_minutes``, so new bars are picked up.
    """
    if meta.get("format") != CACHE_FORMAT:
        return False
    try:
        cached_first, cached_last = _window(str(meta["start"]), str(meta["end"]))
        downloaded_at = pd.Timestamp(str(meta["downloaded_at"]))
    except (KeyError, ValueError):
        return False
    if cached_first > first or cached_last < last:
        return False
    if downloaded_at.tzinfo is None:
        downloaded_at = downloaded_at.tz_localize("UTC")
    if downloaded_at >= last + pd.Timedelta(1, unit="D"):
        return True
    current = now if now is not None else pd.Timestamp.now(tz="UTC")
    return bool(current - downloaded_at <= pd.Timedelta(max_age_minutes, unit="min"))


def _load_yfinance_symbol(
    symbol: str,
    first: pd.Timestamp,
    last: pd.Timestamp,
    interval: str,
    config: LocalDataConfig,
    downloader: Downloader,
) -> pd.DataFrame | None:
    intraday = is_intraday(interval)
    cache_path = config.data_dir / interval / symbol_filename(symbol)
    meta = _read_meta(cache_path)
    if meta.get("format") != CACHE_FORMAT:
        meta = {}
    if (
        cache_path.is_file()
        and not config.refresh
        and _cache_covers(meta, first, last, max_age_minutes=config.max_age_minutes)
    ):
        logger.debug(f"[public-data] {symbol}: using cache {cache_path}")
        return read_ohlcv_csv(cache_path, intraday=intraday)

    fetch_first, fetch_last = first, last
    if cache_path.is_file() and not config.refresh and meta:
        try:
            cached_first, cached_last = _window(str(meta["start"]), str(meta["end"]))
            fetch_first, fetch_last = min(first, cached_first), max(last, cached_last)
        except (KeyError, ValueError):
            pass

    logger.info(
        f"[public-data] Downloading {symbol} {interval} "
        f"{fetch_first.date()}..{fetch_last.date()} from Yahoo Finance"
    )
    try:
        frame = downloader(symbol, fetch_first, fetch_last, interval)
    except LocalDataError:
        raise
    except Exception as exc:
        logger.warning(f"[public-data] {symbol}: download failed: {exc}")
        frame = pd.DataFrame()

    if frame is None or frame.empty:
        if cache_path.is_file():
            logger.warning(f"[public-data] {symbol}: no new data; using stale cache {cache_path}")
            return read_ohlcv_csv(cache_path, intraday=intraday)
        hint = ""
        if interval in _INTRADAY:
            hint = " (Yahoo serves only recent intraday history: ~7 days for 1m, ~60 for 5m-30m)"
        logger.warning(f"[public-data] {symbol}: Yahoo Finance returned no data{hint}")
        return None

    write_ohlcv_csv(frame, cache_path, intraday=intraday)
    _meta_path(cache_path).write_text(
        json.dumps(
            {
                "format": CACHE_FORMAT,
                "symbol": symbol,
                "provider": YFINANCE_PROVIDER,
                "interval": interval,
                "start": fetch_first.date().isoformat(),
                "end": fetch_last.date().isoformat(),
                "rows": len(frame),
                "adjusted": False,
                "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return frame


def find_symbol_csv(data_dir: Path, symbol: str, interval: str) -> Path | None:
    """Locate a symbol's CSV file in a data directory.

    Looks in ``<data_dir>/<interval>/`` first. Files directly in ``data_dir``
    are treated as daily bars, so they are only used for ``1d`` runs; an
    intraday strategy never silently runs on daily data.
    """
    names = dict.fromkeys(
        [symbol_filename(symbol), symbol_filename(symbol).lower(), f"{symbol}.csv"]
    )
    folders = [data_dir / interval] + ([data_dir] if interval == "1d" else [])
    for folder in folders:
        for name in names:
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None


def load_local_ohlcv(
    instruments: list[str],
    start: str,
    end: str,
    granularity: str,
    config: LocalDataConfig,
    *,
    downloader: Downloader | None = None,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Load OHLCV frames for ``instruments``; returns ``(frames, missing)``."""
    first, last = _window(start, end)
    symbols = list(dict.fromkeys(str(s).strip().upper() for s in instruments if str(s).strip()))
    if not symbols:
        raise ValueError("Local market data needs at least one instrument")

    frames: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for symbol in symbols:
        frame: pd.DataFrame | None
        if config.provider == YFINANCE_PROVIDER:
            frame = _load_yfinance_symbol(
                symbol, first, last, granularity, config, downloader or yfinance_download
            )
        else:
            path = find_symbol_csv(config.data_dir, symbol, granularity)
            if path is None:
                logger.warning(
                    f"[public-data] {symbol}: no CSV file in {config.data_dir} "
                    f"(looked for {granularity}/{symbol_filename(symbol)}"
                    + (f" and {symbol_filename(symbol)})" if granularity == "1d" else ")")
                )
                frame = None
            else:
                frame = read_ohlcv_csv(path, intraday=is_intraday(granularity))

        if frame is not None:
            frame = _slice(frame, first, last)
        if frame is None or frame.empty:
            missing.append(symbol)
            continue
        frames[symbol] = adjust_ohlc(frame) if config.adjust else frame

    return frames, missing


def build_local_bt_payload(
    *,
    instruments: list[str],
    start: str,
    end: str,
    granularity: str,
    config: LocalDataConfig,
    initial_nav: float = 100.0,
    downloader: Downloader | None = None,
) -> dict[str, Any]:
    """Build a /bt/prepare-compatible payload from a local provider."""
    frames, missing = load_local_ohlcv(
        instruments, start, end, granularity, config, downloader=downloader
    )
    if not frames:
        message = f"No market data found for {', '.join(missing)} between {start} and {end} "
        if config.provider == YFINANCE_PROVIDER:
            hint = (
                "Check that Yahoo Finance is reachable from this machine and that the "
                "tickers use Yahoo symbols (e.g. SPY, EURUSD=X, CL=F). Yahoo keeps only "
                "recent intraday history. To run offline, pass --data-dir with CSV files."
            )
            raise LocalDataError(f"{message}({granularity}) on Yahoo Finance.", hint)
        folder = config.data_dir if granularity == "1d" else config.data_dir / granularity
        raise LocalDataError(
            f"{message}({granularity}) in {config.data_dir}.",
            f"Add one CSV per symbol, e.g. {folder / symbol_filename(missing[0])}, with "
            "columns Date,Open,High,Low,Close,Adj Close,Volume.",
        )
    payload = build_bt_payload_from_ohlcv(
        frames,
        source=f"local:{config.provider}",
        session_id=f"local-{config.provider}-session",
        dataset_id=f"local-{config.provider}:{config.data_dir}",
        initial_nav=initial_nav,
        missing_instruments=missing,
    )
    payload["provenance"] = {
        "provider": "Yahoo Finance via yfinance"
        if config.provider == YFINANCE_PROVIDER
        else "CSV files",
        "prices": "adjusted" if config.adjust else "raw",
        "data_dir": str(config.data_dir),
    }
    return payload
