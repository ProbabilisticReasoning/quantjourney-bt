# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Cross-platform launcher for repository strategy examples."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TextIO

ROOT = Path(__file__).resolve().parent
STRATEGIES_DIR = ROOT / "strategies"
REQUIRED_MODULES = ("pandas", "httpx", "requests", "quantjourney_ti")


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE entries without executing shell code."""
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "a").isalnum() or key[0].isdigit():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def configure_process_environment() -> None:
    load_env_file(ROOT / ".env")
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())
    os.environ.setdefault("QJ_REPLACE_EXISTING_SESSION", "1")
    current = os.environ.get("PYTHONPATH", "")
    paths = [str(ROOT), *(part for part in current.split(os.pathsep) if part)]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))


def strategy_files(*, examples_only: bool = False) -> list[Path]:
    pattern = "example_*.py" if examples_only else "*.py"
    return sorted(path for path in STRATEGIES_DIR.glob(pattern) if path.name != "__init__.py")


def strategy_description(path: Path) -> str:
    try:
        module = ast.parse(path.read_text(encoding="utf-8"))
        docstring = ast.get_docstring(module, clean=True) or ""
    except (OSError, SyntaxError, UnicodeError):
        return ""
    return next((line.strip() for line in docstring.splitlines() if line.strip()), "")


def list_strategies() -> int:
    print("Available strategies:")
    for path in strategy_files():
        description = strategy_description(path)
        suffix = f"  {description}" if description else ""
        print(f"  {path.stem}{suffix}")
    return 0


def runtime_is_ready() -> bool:
    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if not missing:
        return True

    print("Error: Python runtime is missing required dependencies.", file=sys.stderr)
    print(f"Missing: {', '.join(missing)}", file=sys.stderr)
    if os.name == "nt":
        print("Run:", file=sys.stderr)
        print("  py -3.11 -m venv .venv", file=sys.stderr)
        print(r"  .venv\Scripts\python.exe -m pip install -U pip", file=sys.stderr)
        print(r'  .venv\Scripts\python.exe -m pip install -e ".[dev,data]"', file=sys.stderr)
    else:
        print("Run:", file=sys.stderr)
        print("  python3 -m venv .venv", file=sys.stderr)
        print("  source .venv/bin/activate", file=sys.stderr)
        print('  python -m pip install -e ".[dev,data]"', file=sys.stderr)
    return False


def strategy_path(name: str) -> Path | None:
    candidate = STRATEGIES_DIR / f"{name}.py"
    if candidate.is_file() and candidate.parent == STRATEGIES_DIR:
        return candidate
    return None


def check_strategy(path: Path) -> int:
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load strategy module: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:
        print(f"Import check failed: {path.name}: {exc}", file=sys.stderr)
        return 1
    print(f"Import check passed: {path.name}")
    return 0


def uses_local_data(args: argparse.Namespace) -> bool:
    return bool(args.sample_data or args.public_data or args.data_dir)


def credentials_are_ready(*, sample_data: bool, check_only: bool) -> bool:
    if sample_data or check_only:
        return True
    if os.environ.get("QJ_API_KEY"):
        return True
    if os.environ.get("QJ_EMAIL") and os.environ.get("QJ_PASSWORD"):
        return True
    print("Error: No credentials set. Add QJ_API_KEY to .env or the environment.", file=sys.stderr)
    print("For a credential-free run, add --public-data (Yahoo Finance) or", file=sys.stderr)
    print("--data-dir DIR (your own CSV files), or --sample-data for a demo.", file=sys.stderr)
    return False


def apply_run_options(args: argparse.Namespace) -> None:
    if args.sample_data:
        os.environ["QJ_SAMPLE_DATA"] = "1"
    if args.public_data:
        os.environ["QJ_LOCAL_DATA"] = "yfinance"
    elif args.data_dir:
        os.environ["QJ_LOCAL_DATA"] = "csv"
    if args.data_dir:
        os.environ["QJ_DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())
    elif args.public_data:
        os.environ.setdefault("QJ_DATA_DIR", str(ROOT / "data" / "public"))
    if args.refresh_data:
        os.environ["QJ_DATA_REFRESH"] = "1"
    if args.raw_prices:
        os.environ["QJ_DATA_ADJUST"] = "0"
    if args.as_of:
        os.environ["QJ_PERIOD_END"] = args.as_of
    if args.signals or args.scan:
        os.environ["QJ_SIGNALS"] = "1"
        os.environ.setdefault("QJ_PERIOD_END", "today")
    if args.fresh_bars:
        os.environ["QJ_SIGNAL_FRESH_BARS"] = str(args.fresh_bars)
    if args.alpha:
        os.environ["QJ_ALPHA"] = "1"
    if args.quiet:
        os.environ.setdefault("QJ_QUIET", "1")
        os.environ.setdefault("QJ_LOG_LEVEL", "ERROR")
    if args.no_reports:
        os.environ["QJ_NO_REPORTS"] = "1"
    if args.output:
        os.environ["QJ_OUTPUT_DIR"] = args.output
    if args.debug:
        os.environ["QJ_LOG_LEVEL"] = "DEBUG"
    if args.log_level:
        os.environ["QJ_LOG_LEVEL"] = args.log_level
    if args.theme:
        os.environ["QJ_PLOT_THEME"] = args.theme
    if args.dpi:
        os.environ["QJ_PLOT_DPI"] = str(args.dpi)


def backtester_version() -> str:
    try:
        from backtester.version import __version__

        return __version__
    except Exception:
        return "unknown"


def is_walk_forward(path: Path) -> bool:
    return path.stem.startswith("example_wf_")


def run_strategy(
    path: Path,
    args: argparse.Namespace,
    *,
    output: TextIO | None = None,
) -> int:
    apply_run_options(args)
    if not credentials_are_ready(sample_data=uses_local_data(args), check_only=args.check):
        return 1
    if args.check:
        if output is None:
            return check_strategy(path)
        with redirect_stdout(output), redirect_stderr(output):
            return check_strategy(path)

    destination = output or sys.stdout
    print(f"Running strategy: {path.stem}", file=destination)
    print(f"File: {path}", file=destination)
    print(f"Python: {sys.executable}", file=destination)
    print(f"Backtester: v{backtester_version()}", file=destination)
    print(f"Theme: {os.environ.get('QJ_PLOT_THEME', 'strategy default')}", file=destination)
    if args.sample_data:
        print("Data: deterministic sample data", file=destination)
    elif args.public_data:
        print(
            f"Data: Yahoo Finance via yfinance (cache: {os.environ['QJ_DATA_DIR']})",
            file=destination,
        )
    elif args.data_dir:
        print(f"Data: local CSV files in {os.environ['QJ_DATA_DIR']}", file=destination)
    print(f"Plot DPI: {os.environ.get('QJ_PLOT_DPI', '300')}", file=destination)
    print(f"Log Level: {os.environ.get('QJ_LOG_LEVEL', 'INFO')}", file=destination)
    print(f"Output: {os.environ.get('QJ_OUTPUT_DIR', './reports')}", file=destination)
    if args.no_reports:
        print("Reports: disabled", file=destination)
    if os.environ.get("QJ_PERIOD_END"):
        print(f"As of: {os.environ['QJ_PERIOD_END']}", file=destination)
    if os.environ.get("QJ_SIGNALS") == "1":
        print("Signals: latest-bar snapshot after the run", file=destination)
    if os.environ.get("QJ_ALPHA") == "1":
        print("Alpha: regression on benchmark and own universe after the run", file=destination)
    print("", file=destination)
    destination.flush()

    env = os.environ.copy()
    if is_walk_forward(path) and (env.get("QJ_ALPHA") == "1" or env.get("QJ_SIGNALS") == "1"):
        # Walk-forward examples run one backtest per fold or parameter trial;
        # per-run alpha or signals would report every trial as a strategy.
        env.pop("QJ_ALPHA", None)
        env.pop("QJ_SIGNALS", None)
        print(
            "Note: alpha and signals are skipped for walk-forward examples, which run "
            "parameter-search trials; use the base strategy instead.",
            file=destination,
        )
    completed = subprocess.run(
        [sys.executable, "-m", "backtester.cli.strategy_runner", str(path)],
        cwd=ROOT,
        env=env,
        stdout=output,
        stderr=subprocess.STDOUT if output is not None else None,
        check=False,
    )
    return completed.returncode


def report_alpha(folder: Path, failed: list[str]) -> None:
    """Print the alpha league table for a batch and save it as alpha.csv."""
    from backtester.alpha import load_alpha_reports, render_alpha_table, summarize_alpha

    table = summarize_alpha(load_alpha_reports(folder / "alpha"))
    table.to_csv(folder / "alpha.csv", index=False)
    render_alpha_table(table, failed=failed)
    print(f"Alpha table:   {folder / 'alpha.csv'}")


def selected_examples(args: argparse.Namespace) -> list[Path]:
    files = strategy_files(examples_only=True)
    if args.match:
        needle = args.match.lower()
        files = [path for path in files if needle in path.stem.lower()]
    return files


def run_scan(args: argparse.Namespace) -> int:
    """Run every example (except walk-forward) and rank the latest signals."""
    if not credentials_are_ready(sample_data=uses_local_data(args), check_only=False):
        return 1
    args.no_reports = True
    output_root = Path(args.output or os.environ.get("QJ_OUTPUT_DIR", "./reports"))
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    scan_dir = output_root / "_scan" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    signals_dir = scan_dir / "signals"
    logs_dir = scan_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    signals_dir.mkdir(parents=True, exist_ok=True)
    os.environ["QJ_SIGNALS_DIR"] = str(signals_dir)
    if args.alpha:
        os.environ["QJ_ALPHA_DIR"] = str(scan_dir / "alpha")
    os.environ.setdefault("QJ_QUIET", "1")
    os.environ.setdefault("QJ_LOG_LEVEL", "ERROR")

    # Walk-forward examples re-run the same rules over many folds; their latest
    # signal is the underlying strategy's, so they are not scanned.
    files = [path for path in selected_examples(args) if not is_walk_forward(path)]
    if not files:
        print("Error: no example strategies match the selection.", file=sys.stderr)
        return 1
    print(f"Scanning {len(files)} strategies for their latest signals")
    print(f"Scan folder: {scan_dir}\n")

    failed: list[str] = []
    for index, path in enumerate(files, start=1):
        log_path = logs_dir / f"{path.stem}.log"
        before = set(signals_dir.glob("*.json"))
        print(f"[{index}/{len(files)}] {path.stem} ... ", end="", flush=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            exit_code = run_strategy(path, args, output=log_file)
        produced = set(signals_dir.glob("*.json")) - before
        if exit_code == 0 and produced:
            print("ok")
        else:
            reason = f"exit {exit_code}" if exit_code else "no snapshot"
            print(f"failed ({reason}; {log_path})")
            failed.append(path.stem)

    from backtester.signals import load_snapshots, render_scan_summary, summarize_scan

    snapshots = load_snapshots(signals_dir)
    opportunities, consensus = summarize_scan(snapshots)
    opportunities.to_csv(scan_dir / "opportunities.csv", index=False)
    consensus.to_csv(scan_dir / "consensus.csv", index=False)
    render_scan_summary(
        opportunities,
        consensus,
        scanned=len(snapshots),
        failed=failed,
        as_of=[str(snap.get("as_of", "")) for snap in snapshots],
        fresh_bars=int(snapshots[0]["fresh_bars"]) if snapshots else args.fresh_bars or 5,
    )
    print(f"\nOpportunities: {scan_dir / 'opportunities.csv'}")
    print(f"Consensus:     {scan_dir / 'consensus.csv'}")
    print(f"Snapshots:     {signals_dir}")
    if args.alpha:
        report_alpha(scan_dir, failed)
    return 0 if not failed else 1


def run_all(args: argparse.Namespace) -> int:
    if not credentials_are_ready(sample_data=uses_local_data(args), check_only=args.check):
        return 1

    output_root = Path(args.output or os.environ.get("QJ_OUTPUT_DIR", "./reports"))
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    batch_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    batch_dir = output_root / "_batch" / batch_id
    logs_dir = batch_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    summary = batch_dir / "summary.tsv"
    if args.alpha:
        os.environ["QJ_ALPHA_DIR"] = str(batch_dir / "alpha")

    files = selected_examples(args)
    passed = 0
    failed = 0
    with summary.open("w", encoding="utf-8", newline="") as summary_file:
        summary_file.write("strategy\tstatus\texit_code\tduration_seconds\tlog\n")
        print(f"Running {len(files)} example strategies sequentially")
        print(f"Output root: {output_root}")
        print(f"Batch logs: {batch_dir}\n")

        for index, path in enumerate(files, start=1):
            log_path = logs_dir / f"{path.stem}.log"
            started = time.monotonic()
            print(f"[{index}/{len(files)}] START {path.stem}")
            with log_path.open("w", encoding="utf-8") as log_file:
                exit_code = run_strategy(path, args, output=log_file)
            duration = int(time.monotonic() - started)
            status = "passed" if exit_code == 0 else "failed"
            if exit_code == 0:
                passed += 1
                print(f"[{index}/{len(files)}] PASS  {path.stem}")
            else:
                failed += 1
                print(f"[{index}/{len(files)}] FAIL  {path.stem} (exit {exit_code}; {log_path})")
            summary_file.write(f"{path.stem}\t{status}\t{exit_code}\t{duration}\t{log_path}\n")

    print(f"\nBatch complete: total={len(files)} passed={passed} failed={failed}")
    print(f"Summary: {summary}")
    if args.alpha and not args.check:
        failed_names = [
            line.split("\t")[0]
            for line in summary.read_text(encoding="utf-8").splitlines()[1:]
            if "\tfailed\t" in line
        ]
        skipped = sum(1 for path in files if is_walk_forward(path))
        if skipped:
            print(f"Walk-forward examples ({skipped}) are not part of the alpha table.")
        report_alpha(batch_dir, failed_names)
    return 0 if failed == 0 else 1


def valid_as_of(value: str) -> bool:
    if value.strip().lower() == "today":
        return True
    try:
        date.fromisoformat(value.strip())
    except ValueError:
        return False
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a QuantJourney Backtester strategy from this repository.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  strategy.py example_weights_01_sma_daily --sample-data
  strategy.py example_weights_01_sma_daily --public-data
  strategy.py example_weights_01_sma_daily --data-dir ./data/public
  strategy.py example_weights_01_sma_daily --public-data --signals
  strategy.py --scan --public-data
  strategy.py --scan --public-data --match fx --fresh-bars 10
  strategy.py example_weights_01_sma_daily --public-data --alpha
  strategy.py --all --public-data --alpha --no-reports --quiet
  strategy.py --all --output ./reports
  strategy.py --all --check""",
    )
    parser.add_argument("strategy", nargs="?", help="strategy filename without .py")
    parser.add_argument("--all", action="store_true", help="run every example_*.py strategy")
    parser.add_argument(
        "--scan",
        action="store_true",
        help="run every example (except walk-forward) as of today and rank the latest "
        "signals across strategies",
    )
    parser.add_argument("-l", "--list", action="store_true", help="list available strategies")
    parser.add_argument("--check", action="store_true", help="import without running a backtest")
    parser.add_argument("--sample-data", action="store_true", help="use bundled sample data")
    parser.add_argument(
        "--public-data",
        action="store_true",
        help="download Yahoo Finance data locally (no API key) and cache it as CSV",
    )
    parser.add_argument(
        "--data-dir",
        metavar="DIR",
        help="offline OHLCV CSV directory; with --public-data, the cache directory "
        "(default ./data/public)",
    )
    parser.add_argument(
        "--refresh-data", action="store_true", help="re-download cached public data"
    )
    parser.add_argument(
        "--raw-prices",
        action="store_true",
        help="keep raw OHLC instead of dividend/split-adjusted prices",
    )
    parser.add_argument(
        "--signals",
        action="store_true",
        help="after the run, print and save the latest-bar signals (implies --as-of today)",
    )
    parser.add_argument(
        "--as-of",
        metavar="DATE",
        help="extend the backtest to DATE (YYYY-MM-DD or 'today') to read current signals",
    )
    parser.add_argument(
        "--fresh-bars",
        type=int,
        metavar="N",
        help="count stance changes in the last N bars as fresh signals (default 5)",
    )
    parser.add_argument(
        "--match",
        metavar="TEXT",
        help="with --all/--scan, only strategies whose name contains TEXT",
    )
    parser.add_argument(
        "--alpha",
        action="store_true",
        help="after the run, estimate alpha vs the benchmark and the strategy's own universe "
        "(with --all/--scan: a ranked table with false-discovery-rate q-values)",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="show only the final summary")
    parser.add_argument("--no-reports", action="store_true", help="skip report generation")
    parser.add_argument("-o", "--output", help="output root for reports")
    parser.add_argument("--debug", action="store_true", help="set QJ_LOG_LEVEL=DEBUG")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument("--theme", help="plot theme name")
    parser.add_argument("--dpi", type=int, help="plot DPI")
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_process_environment()
    parser = build_parser()
    args = parser.parse_args(argv)

    selected_modes = int(bool(args.strategy)) + int(args.all) + int(args.list) + int(args.scan)
    if selected_modes != 1:
        parser.error("choose exactly one strategy name, --all, --scan, or --list")
    if args.sample_data and (args.public_data or args.data_dir):
        parser.error("--sample-data cannot be combined with --public-data or --data-dir")
    if args.as_of and not valid_as_of(args.as_of):
        parser.error("--as-of must be YYYY-MM-DD or 'today'")
    if args.fresh_bars is not None and args.fresh_bars < 1:
        parser.error("--fresh-bars must be at least 1")
    if args.list:
        return list_strategies()
    if not runtime_is_ready():
        return 1
    if args.scan:
        return run_scan(args)
    if args.all:
        return run_all(args)

    path = strategy_path(args.strategy)
    if path is None:
        print(
            f"Error: Strategy '{args.strategy}' was not found in {STRATEGIES_DIR}.", file=sys.stderr
        )
        list_strategies()
        return 1
    return run_strategy(path, args)


if __name__ == "__main__":
    raise SystemExit(main())
