# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Credential-free public/CSV market data: providers, cache, engine and launcher."""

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
from backtester.public_data import (
    LocalDataConfig,
    adjust_ohlc,
    build_local_bt_payload,
    load_local_ohlcv,
    read_ohlcv_csv,
    resolve_local_data_config,
    symbol_filename,
)

ROOT = Path(__file__).resolve().parents[1]
_ENV = (
    "QJ_LOCAL_DATA",
    "QJ_DATA_DIR",
    "QJ_DATA_REFRESH",
    "QJ_DATA_ADJUST",
    "QJ_SAMPLE_DATA",
    "QJ_API_KEY",
    "QJ_EMAIL",
    "QJ_PASSWORD",
)


@pytest.fixture(autouse=True)
def _clean_env() -> Iterator[None]:
    # The launcher writes os.environ directly, so restore by snapshot rather
    # than monkeypatch (which only restores variables it changed itself).
    saved = {name: os.environ.pop(name, None) for name in _ENV}
    yield
    for name, value in saved.items():
        os.environ.pop(name, None)
        if value is not None:
            os.environ[name] = value


def _yahoo_frame(start: str, periods: int, *, base: float = 100.0, seed: int = 0) -> pd.DataFrame:
    """Yahoo-shaped raw daily bars where Adj Close trails Close (dividends)."""
    dates = pd.bdate_range(start, periods=periods)
    rng = np.random.default_rng(seed)
    close = base * np.exp(np.cumsum(rng.normal(0.0004, 0.01, periods)))
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Adj Close": close * np.linspace(0.9, 1.0, periods),
            "Volume": 1_000_000,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


def _write_yahoo_csv(directory: Path, symbol: str, frame: pd.DataFrame) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{symbol}.csv"
    frame.to_csv(path)
    return path


# ── CSV normalisation ─────────────────────────────────────────────────


def test_read_yahoo_csv_normalises_headers_and_index(tmp_path: Path) -> None:
    path = _write_yahoo_csv(tmp_path, "SPY", _yahoo_frame("2024-01-01", 5))

    frame = read_ohlcv_csv(path)

    assert list(frame.columns) == ["open", "high", "low", "close", "adj_close", "volume"]
    assert str(frame.index.tz) == "UTC"
    assert frame.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert frame.dtypes.eq(float).all()


def test_close_only_csv_fills_missing_fields(tmp_path: Path) -> None:
    path = tmp_path / "X.csv"
    path.write_text("timestamp,close\n2024-01-02,10\n2024-01-03,11\n2024-01-03,12\n")

    frame = read_ohlcv_csv(path)

    assert len(frame) == 2  # duplicate timestamp keeps the last row
    assert frame["close"].tolist() == [10.0, 12.0]
    assert frame["adj_close"].tolist() == frame["close"].tolist()
    assert frame["open"].tolist() == frame["close"].tolist()
    assert frame["volume"].tolist() == [0.0, 0.0]


def test_intraday_timestamps_with_offsets_convert_to_utc(tmp_path: Path) -> None:
    path = tmp_path / "SPY.csv"
    path.write_text(
        "Datetime,Open,High,Low,Close,Adj Close,Volume\n"
        "2026-05-01 09:30:00-04:00,1,1,1,1,1,10\n"
        "2026-05-01 10:30:00-04:00,2,2,2,2,2,10\n"
    )

    frame = read_ohlcv_csv(path, intraday=True)

    assert frame.index[0] == pd.Timestamp("2026-05-01 13:30", tz="UTC")


def test_daily_bars_keep_their_exchange_calendar_date() -> None:
    """Yahoo stamps daily bars at local midnight; UTC conversion would shift FX a day."""
    from backtester.public_data import normalize_ohlcv

    london = pd.DatetimeIndex(["2024-03-29", "2024-07-01"]).tz_localize("Europe/London")
    new_york = pd.DatetimeIndex(["2024-03-29", "2024-07-01"]).tz_localize("America/New_York")
    bars = {"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 0}

    fx = normalize_ohlcv(pd.DataFrame(bars, index=london))
    etf = normalize_ohlcv(pd.DataFrame(bars, index=new_york))

    expected = pd.DatetimeIndex(["2024-03-29", "2024-07-01"], tz="UTC", name="date")
    pd.testing.assert_index_equal(fx.index, expected)  # 2024-07-01 BST is 06-30 23:00 UTC
    pd.testing.assert_index_equal(etf.index, expected)


def test_daily_csv_with_mixed_dst_offsets_parses_per_row(tmp_path: Path) -> None:
    path = tmp_path / "SPY.csv"
    path.write_text(
        "Date,Open,High,Low,Close,Adj Close,Volume\n"
        "2024-03-08 00:00:00-05:00,1,1,1,1,1,10\n"
        "2024-03-11 00:00:00-04:00,2,2,2,2,2,10\n"
    )

    frame = read_ohlcv_csv(path)

    assert [ts.date().isoformat() for ts in frame.index] == ["2024-03-08", "2024-03-11"]


def test_adjust_ohlc_applies_adj_close_factor_to_execution_prices() -> None:
    idx = pd.date_range("2024-01-01", periods=2, tz="UTC")
    raw = pd.DataFrame(
        {
            "open": [10.0, 20.0],
            "high": [11.0, 22.0],
            "low": [9.0, 18.0],
            "close": [10.0, 20.0],
            "adj_close": [5.0, 20.0],
            "volume": [1.0, 1.0],
        },
        index=idx,
    )

    adjusted = adjust_ohlc(raw)

    assert adjusted["open"].tolist() == [5.0, 20.0]
    assert adjusted["high"].tolist() == [5.5, 22.0]
    assert adjusted["close"].tolist() == adjusted["adj_close"].tolist() == [5.0, 20.0]
    assert adjusted["volume"].tolist() == [1.0, 1.0]


def test_symbol_filenames_are_portable() -> None:
    assert symbol_filename("eurusd=x") == "EURUSD=X.csv"
    assert symbol_filename("^GSPC") == "^GSPC.csv"
    assert symbol_filename("BRK/B") == "BRK_B.csv"


# ── Provider selection ────────────────────────────────────────────────


def test_hosted_sources_stay_on_the_api(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_local_data_config("yfinance") is None
    assert resolve_local_data_config("sample") is None

    monkeypatch.setenv("QJ_LOCAL_DATA", "0")
    assert resolve_local_data_config("yfinance") is None


def test_source_and_env_select_local_providers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    public = resolve_local_data_config("public")
    assert public is not None and public.provider == "yfinance"
    assert public.data_dir == Path("data") / "public"
    assert public.adjust is True and public.refresh is False

    csv = resolve_local_data_config("csv", tmp_path)
    assert csv is not None and csv.provider == "csv" and csv.data_dir == tmp_path

    monkeypatch.setenv("QJ_LOCAL_DATA", "csv")
    monkeypatch.setenv("QJ_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("QJ_DATA_REFRESH", "1")
    monkeypatch.setenv("QJ_DATA_ADJUST", "0")
    from_env = resolve_local_data_config("yfinance")
    assert from_env == LocalDataConfig("csv", tmp_path, refresh=True, adjust=False)

    monkeypatch.setenv("QJ_LOCAL_DATA", "bloomberg")
    with pytest.raises(ValueError, match="QJ_LOCAL_DATA"):
        resolve_local_data_config("yfinance")


# ── yfinance provider + cache (network mocked) ────────────────────────


class FakeYahoo:
    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self.frames = frames
        self.calls: list[tuple[str, str, str, str]] = []

    def __call__(
        self, symbol: str, first: pd.Timestamp, last: pd.Timestamp, interval: str
    ) -> pd.DataFrame:
        from backtester.public_data import normalize_ohlcv

        self.calls.append((symbol, str(first.date()), str(last.date()), interval))
        frame = self.frames.get(symbol)
        if frame is None:
            raise RuntimeError("HTTP 404")
        out = normalize_ohlcv(frame)
        return out[(out.index >= first) & (out.index <= last)]


def test_yfinance_provider_caches_and_reuses_downloads(tmp_path: Path) -> None:
    fake = FakeYahoo({"SPY": _yahoo_frame("2020-01-01", 800)})
    config = LocalDataConfig("yfinance", tmp_path)

    frames, missing = load_local_ohlcv(
        ["spy"], "2020-01-01", "2021-12-31", "1d", config, downloader=fake
    )
    assert missing == [] and list(frames) == ["SPY"]
    assert len(fake.calls) == 1
    cache = tmp_path / "1d" / "SPY.csv"
    meta = json.loads(cache.with_suffix(".meta.json").read_text())
    assert cache.is_file()
    assert (meta["start"], meta["end"], meta["adjusted"]) == ("2020-01-01", "2021-12-31", False)
    # Cache holds raw prices; the run sees adjusted ones.
    assert read_ohlcv_csv(cache)["close"].iloc[0] != pytest.approx(frames["SPY"]["close"].iloc[0])

    # A narrower window is served from the cache without touching the network.
    again, _ = load_local_ohlcv(["SPY"], "2020-06-01", "2021-06-30", "1d", config, downloader=fake)
    assert len(fake.calls) == 1
    assert again["SPY"].index.min() >= pd.Timestamp("2020-06-01", tz="UTC")
    assert again["SPY"].index.max() <= pd.Timestamp("2021-06-30", tz="UTC")

    # A wider window re-downloads the union of old and new ranges.
    load_local_ohlcv(["SPY"], "2020-01-01", "2022-06-30", "1d", config, downloader=fake)
    assert fake.calls[-1] == ("SPY", "2020-01-01", "2022-06-30", "1d")

    # refresh forces a download even when the cache covers the window.
    refresh = LocalDataConfig("yfinance", tmp_path, refresh=True)
    load_local_ohlcv(["SPY"], "2020-06-01", "2020-12-31", "1d", refresh, downloader=fake)
    assert len(fake.calls) == 3


def test_yfinance_failure_falls_back_to_stale_cache_or_reports_missing(tmp_path: Path) -> None:
    good = FakeYahoo({"SPY": _yahoo_frame("2020-01-01", 300)})
    config = LocalDataConfig("yfinance", tmp_path)
    load_local_ohlcv(["SPY"], "2020-01-01", "2020-12-31", "1d", config, downloader=good)

    offline = FakeYahoo({})
    frames, missing = load_local_ohlcv(
        ["SPY", "NOPE"], "2020-01-01", "2021-06-30", "1d", config, downloader=offline
    )

    assert list(frames) == ["SPY"]  # stale cache used for SPY
    assert missing == ["NOPE"]


def test_yfinance_cache_is_a_valid_offline_csv_directory(tmp_path: Path) -> None:
    fake = FakeYahoo({"SPY": _yahoo_frame("2020-01-01", 300)})
    online, _ = load_local_ohlcv(
        ["SPY"],
        "2020-01-01",
        "2020-12-31",
        "1d",
        LocalDataConfig("yfinance", tmp_path),
        downloader=fake,
    )
    offline, _ = load_local_ohlcv(
        ["SPY"], "2020-01-01", "2020-12-31", "1d", LocalDataConfig("csv", tmp_path)
    )

    pd.testing.assert_frame_equal(online["SPY"], offline["SPY"], check_freq=False)


def test_cache_for_a_window_ending_today_expires(tmp_path: Path) -> None:
    today = pd.Timestamp.now(tz="UTC").normalize()
    start = (today - pd.Timedelta(days=90)).date().isoformat()
    end = today.date().isoformat()
    fake = FakeYahoo({"SPY": _yahoo_frame(start, 70)})

    fresh = LocalDataConfig("yfinance", tmp_path, max_age_minutes=60)
    load_local_ohlcv(["SPY"], start, end, "1d", fresh, downloader=fake)
    load_local_ohlcv(["SPY"], start, end, "1d", fresh, downloader=fake)
    assert len(fake.calls) == 1  # same scan: reuse

    expired = LocalDataConfig("yfinance", tmp_path, max_age_minutes=0)
    load_local_ohlcv(["SPY"], start, end, "1d", expired, downloader=fake)
    assert len(fake.calls) == 2  # today's bar may have moved: download again


def test_cache_without_current_format_marker_is_rebuilt(tmp_path: Path) -> None:
    fake = FakeYahoo({"SPY": _yahoo_frame("2020-01-01", 300)})
    config = LocalDataConfig("yfinance", tmp_path)
    load_local_ohlcv(["SPY"], "2020-01-01", "2020-12-31", "1d", config, downloader=fake)
    meta_path = tmp_path / "1d" / "SPY.meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["format"] == 2
    meta.pop("format")
    meta_path.write_text(json.dumps(meta))

    load_local_ohlcv(["SPY"], "2020-01-01", "2020-12-31", "1d", config, downloader=fake)

    assert len(fake.calls) == 2


# ── CSV provider ──────────────────────────────────────────────────────


def test_csv_provider_never_runs_intraday_on_daily_files(tmp_path: Path) -> None:
    _write_yahoo_csv(tmp_path, "SPY", _yahoo_frame("2024-01-01", 50))
    config = LocalDataConfig("csv", tmp_path)

    daily, _ = load_local_ohlcv(["SPY"], "2024-01-01", "2024-03-01", "1d", config)
    intraday, missing = load_local_ohlcv(["SPY"], "2024-01-01", "2024-03-01", "1h", config)

    assert "SPY" in daily
    assert intraday == {} and missing == ["SPY"]


def test_payload_marks_missing_symbols_and_raises_when_empty(tmp_path: Path) -> None:
    _write_yahoo_csv(tmp_path, "SPY", _yahoo_frame("2024-01-01", 50))
    config = LocalDataConfig("csv", tmp_path)

    payload = build_local_bt_payload(
        instruments=["SPY", "QQQ"],
        start="2024-01-01",
        end="2024-03-01",
        granularity="1d",
        config=config,
    )
    assert payload["instrument_names"] == ["SPY"]
    assert payload["missing_instruments"] == ["QQQ"]
    assert payload["summary"]["source"] == "local:csv"

    with pytest.raises(ValueError, match="No market data found for QQQ"):
        build_local_bt_payload(
            instruments=["QQQ"],
            start="2024-01-01",
            end="2024-03-01",
            granularity="1d",
            config=config,
        )


# ── Engine integration ────────────────────────────────────────────────


class _TrendStrategy(Backtester):
    def _compute_signals(self) -> pd.DataFrame:
        fast = self.instruments_data.get_feature("SMA_10_close")
        slow = self.instruments_data.get_feature("SMA_30_close")
        return (fast > slow).astype(float).where(fast.notna() & slow.notna(), 0.0)

    def _compute_weights(self) -> pd.DataFrame:
        active = self.signals == 1.0
        return active.div(active.sum(axis=1), axis=0).fillna(0.0)


def _strategy(tmp_path: Path, **kwargs) -> _TrendStrategy:
    return _TrendStrategy(
        instruments=["SPY", "TLT"],
        backtest_period={"start": "2022-01-01", "end": "2023-06-30"},
        indicators_config=[
            {"function": "SMA", "price_cols": ["close"], "params": {"periods": [10, 30]}}
        ],
        reports_directory=str(tmp_path / "reports"),
        show_text_reports=False,
        skip_analysis=True,
        **kwargs,
    )


def test_backtester_runs_end_to_end_on_csv_without_credentials(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _write_yahoo_csv(data, "SPY", _yahoo_frame("2021-01-01", 700, seed=1))
    # TLT starts later than the window: union index, NaN before inception.
    _write_yahoo_csv(data, "TLT", _yahoo_frame("2022-03-01", 400, base=90.0, seed=2))

    bt = _strategy(tmp_path, source="csv", data_dir=str(data))
    asyncio.run(bt.run_strategy())

    assert bt._source == "local:csv"
    assert bt.session_id == "local-csv-session"
    nav = bt.portfolio_data.net_asset_value
    assert nav.notna().all() and len(nav) > 300
    assert nav.iloc[-1] != pytest.approx(nav.iloc[0])
    assert bt.instruments_data.prices.index.min() >= pd.Timestamp("2022-01-01", tz="UTC")


def test_backtester_missing_symbol_requires_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    _write_yahoo_csv(data, "SPY", _yahoo_frame("2021-01-01", 700))
    monkeypatch.setenv("QJ_LOCAL_DATA", "csv")
    monkeypatch.setenv("QJ_DATA_DIR", str(data))

    # The env switch overrides the strategy's hosted source="yfinance".
    with pytest.raises(ValueError, match="missing=\\['TLT'\\]"):
        asyncio.run(_strategy(tmp_path, source="yfinance").run_strategy())

    bt = _strategy(tmp_path, source="yfinance", allow_partial_data=True)
    asyncio.run(bt.run_strategy())
    assert list(bt.instruments_data.prices.columns.get_level_values(0).unique()) == ["SPY"]


# ── Launcher ──────────────────────────────────────────────────────────


def _launcher():
    spec = importlib.util.spec_from_file_location("strategy_launcher_pd", ROOT / "strategy.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_public_and_csv_flags_need_no_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _launcher()
    parser = launcher.build_parser()

    args = parser.parse_args(["example_weights_01_sma_daily", "--public-data", "--refresh-data"])
    launcher.apply_run_options(args)
    assert launcher.uses_local_data(args)
    assert launcher.credentials_are_ready(
        sample_data=launcher.uses_local_data(args), check_only=False
    )
    assert launcher.os.environ["QJ_LOCAL_DATA"] == "yfinance"
    assert launcher.os.environ["QJ_DATA_DIR"] == str(ROOT / "data" / "public")
    assert launcher.os.environ["QJ_DATA_REFRESH"] == "1"

    os.environ.pop("QJ_LOCAL_DATA")
    args = parser.parse_args(["x", "--data-dir", str(tmp_path), "--raw-prices"])
    launcher.apply_run_options(args)
    assert launcher.os.environ["QJ_LOCAL_DATA"] == "csv"
    assert launcher.os.environ["QJ_DATA_DIR"] == str(tmp_path)
    assert launcher.os.environ["QJ_DATA_ADJUST"] == "0"


def test_launcher_rejects_sample_plus_public_data(capsys: pytest.CaptureFixture[str]) -> None:
    launcher = _launcher()
    with pytest.raises(SystemExit):
        launcher.main(["example_weights_01_sma_daily", "--sample-data", "--public-data"])
    assert "cannot be combined" in capsys.readouterr().err


def test_runner_reports_missing_local_data_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from backtester.cli import strategy_runner
    from backtester.public_data import LocalDataError

    strategy = tmp_path / "needs_data.py"
    strategy.write_text(
        "from backtester.public_data import LocalDataConfig, build_local_bt_payload\n"
        f"cfg = LocalDataConfig('csv', __import__('pathlib').Path({str(tmp_path)!r}))\n"
        "build_local_bt_payload(instruments=['SPY'], start='2024-01-01', end='2024-02-01',\n"
        "                       granularity='5m', config=cfg)\n"
    )

    assert strategy_runner.main([str(strategy)]) == 2
    err = capsys.readouterr().err
    assert "Market data unavailable" in err
    assert "5m" in err and "SPY.csv" in err
    assert "Traceback" not in err
    assert issubclass(LocalDataError, ValueError)
