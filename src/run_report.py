"""Report which cached data a run reuses or rebuilds, and what it writes.

A script starts with two lines: what it recomputes, and how to refresh data.
Data-preparation code asks ``needs_update(path, stage)`` before computing a
cached file. A file is rebuilt when its stage was requested with
``--refresh``, or when it is missing. Each rebuild leaves one line:

    Computed ModelSystems/DoubleWell/data/spectrum.npz  (forced by --refresh spectrum, 2s)

In a terminal, a single status line that is overwritten in place shows the
current step (reading, computing, or writing a file) and is erased before
anything else is printed, so it leaves nothing behind.

Everything else is listed once, in the summary printed by ``summary()``: each
data file with "cached" or "recomputed", then the figures written. A cached
file older than one of its inputs is kept, because rebuilding it may be
expensive, and its summary line carries a warning.

A driver that runs several scripts uses ``run_scripts()``. The scripts then
pass their records to the driver, which prints one combined summary.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_ENV = "DMCKINETICS_RUN_REPORT"  # Set by run_scripts() for its children.

_refresh = set()
_data = {}  # path -> {"status", "detail", "warnings"}
_pending = {}  # path -> (reason, start time)
_figures = []
_start = time.perf_counter()
_title = Path(sys.argv[0]).resolve().parent.name


class _StatusClearingStream:
    """Erase the status line before any other output reaches the terminal."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        _clear_status()
        return self._stream.write(text)

    def __getattr__(self, name):
        return getattr(self._stream, name)


_terminal = sys.stdout if sys.stdout.isatty() else None
_status_shown = False
if _terminal is not None:
    sys.stdout = _StatusClearingStream(sys.stdout)
    sys.stderr = _StatusClearingStream(sys.stderr)


def status(text):
    """Show the current step on one terminal line, replacing the previous one."""
    global _status_shown
    if _terminal is None:
        return
    width = max(10, shutil.get_terminal_size().columns - 1)
    text = f"{_title} · {text}"
    if len(text) > width:
        text = text[: width - 1] + "…"
    _terminal.write(f"\r\033[K{text}")
    _terminal.flush()
    _status_shown = True


def _clear_status():
    global _status_shown
    if _status_shown:
        _terminal.write("\r\033[K")
        _terminal.flush()
        _status_shown = False


def add_refresh_arguments(parser, stages, *, refresh_data=None):
    """Add --refresh STAGES and its shortcut --refresh-data.

    --refresh-data means --refresh all, or the stages in ``refresh_data``.
    """
    parser.add_argument(
        "--refresh",
        metavar="STAGES",
        default="",
        help=(
            "Comma-separated stages to recompute even if cached: "
            f"{', '.join(stages)}, or all."
        ),
    )
    shortcut = ",".join(refresh_data) if refresh_data else "all"
    parser.add_argument(
        "--refresh-data", action="store_true", help=f"Same as --refresh {shortcut}."
    )
    parser.set_defaults(refresh_data_stages=tuple(refresh_data or ("all",)))


def apply_refresh(parser, args, stages, *, title=None):
    """Validate the requested stages, say what will be refreshed, and return them.

    ``title`` names the script in messages; it defaults to the script's folder.
    """
    global _title
    requested = {stage.strip() for stage in args.refresh.split(",") if stage.strip()}
    if args.refresh_data:
        requested.update(args.refresh_data_stages)
    unknown = requested - set(stages) - {"all"}
    if unknown:
        parser.error(
            f"unknown --refresh stage(s): {', '.join(sorted(unknown))}; "
            f"choose from {', '.join(stages)}, or all"
        )
    _refresh.update(requested)
    if title is not None:
        _title = title
    choices = f"{', '.join(stages)}, or all"
    example = "spectrum" if "spectrum" in stages else stages[0]
    if not os.environ.get(REPORT_ENV):  # Otherwise the driver script said it.
        if requested:
            print(f"{_title}: recomputing {', '.join(sorted(requested))}; "
                  "reusing other cached data.")
        else:
            print(f"{_title}: reusing cached data.")
        print(
            f"To refresh data, choose stages with --refresh: {choices} "
            f"(e.g. --refresh {example}).",
            flush=True,
        )
    status("starting")
    return sorted(requested)


def refresh_requested(stage):
    """Whether --refresh asked for ``stage``; ``None`` is never refreshed."""
    return stage is not None and ("all" in _refresh or stage in _refresh)


def needs_update(path, stage, *, force=False, depends_on=()):
    """Return True if ``path`` must be computed now, announcing the reason.

    ``stage=None`` marks a file that --refresh does not rebuild. ``force`` may
    be a string giving the reason. A file already recomputed in this run is
    read rather than recomputed again.
    """
    path = Path(path)
    if _data.get(str(path.resolve()), {}).get("status") == "recomputed":
        status(f"reading {_relative(path)} (computed in this run)")
        return False
    if refresh_requested(stage):
        reason = f"forced by --refresh {stage}"
    elif force:
        reason = force if isinstance(force, str) else "forced by refresh=True"
    elif not path.exists():
        reason = "no cached file"
    else:
        hint = f"; add --refresh {stage} to rebuild it" if stage else ""
        warnings = [
            f"older than {source.name}{hint}"
            for source in map(Path, depends_on)
            if source.exists() and source.stat().st_mtime > path.stat().st_mtime
        ]
        _record(path, "cached", _stamp(path), warnings)
        status(f"reading {_relative(path)} (cached)")
        return False
    computing(path, reason)
    return True


def computing(path, reason):
    """Announce that ``path`` is being computed; ``data_saved`` reports it."""
    path = Path(path)
    status(f"computing {_relative(path)} ({reason})")
    _pending[path] = (reason, time.perf_counter())


def data_saved(path):
    """Record a file written after ``needs_update`` returned True."""
    path = Path(path)
    reason, start = _pending.pop(path, ("computed", _start))
    detail = f"{reason}, {_duration(time.perf_counter() - start)}"
    _record(path, "recomputed", detail)
    print(f"Computed {_relative(path)}  ({detail})", flush=True)


def figure_saved(path):
    """Record a written figure."""
    _add_figure(path)
    status(f"wrote {_relative(path)}")


def summary(title):
    """Print each data file and figure once; inside run_scripts(), hand them on."""
    _clear_status()
    target = os.environ.get(REPORT_ENV)
    if target:
        with open(target, "a") as handle:
            json.dump({"data": _data, "figures": _figures}, handle)
            handle.write("\n")
        return
    elapsed = _duration(time.perf_counter() - _start)
    header = f"━━ Summary · {title} · {elapsed} "
    print(f"\n{header}{'━' * max(0, 78 - len(header))}")
    # Longer paths get their status on the next line, so they do not widen
    # the column for every other file.
    names = [_relative(path) for path in _data]
    width = max((len(name) for name in names if len(name) <= 60), default=0)
    for i, (name, entry) in enumerate(zip(names, _data.values())):
        label = "Data" if i == 0 else ""
        status = f"{entry['status']:<10}  {entry['detail']}"
        if len(name) > width:
            print(f"{label:<9}{name}")
            label = ""
            name = ""
        print(f"{label:<9}{name:<{width}}  {status}")
        for warning in entry["warnings"]:
            print(f"{'':<9}{'':<{width}}  WARNING: {warning}")
    if not _data:
        print("Data     none")
    for i, path in enumerate(_figures):
        print(f"{'Figures' if i == 0 else '':<9}{_relative(path)}")
    if not _figures:
        print("Figures  none")
    print(flush=True)


def run_scripts(commands, title):
    """Run scripts in turn, then print one summary covering all of them."""
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as handle:
        target = Path(handle.name)
    environment = {**os.environ, REPORT_ENV: str(target)}
    failed = False
    try:
        for command in commands:
            status(f"running {_relative(command[1])}")
            subprocess.run([str(part) for part in command], check=True, env=environment)
    except subprocess.CalledProcessError:
        failed = True
        raise
    finally:
        for line in target.read_text().splitlines():
            records = json.loads(line)
            for path, entry in records["data"].items():
                _record(path, entry["status"], entry["detail"], entry["warnings"])
            for path in records["figures"]:
                _add_figure(path)
        target.unlink()
        summary(f"{title} (stopped early)" if failed else title)


def _add_figure(path):
    path = str(Path(path).resolve())
    if path not in _figures:
        _figures.append(path)


def _record(path, status, detail, warnings=()):
    """Store one data file; a recomputation outranks a cached read."""
    path = str(Path(path).resolve())
    if path in _data and not (
        status == "recomputed" and _data[path]["status"] == "cached"
    ):
        return
    _data[path] = {"status": status, "detail": detail, "warnings": list(warnings)}


def _relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _stamp(path):
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


def _duration(seconds):
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"
