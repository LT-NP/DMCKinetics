"""Download all registered example datasets from the terminal.

This module provides the ``py-molkin-fetch-example-data`` command. The command
reads the download options, fetches the datasets listed in ``example_data.py``,
and prints the local path of each dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from py_molkin.util.example_data import fetch_all_example_datasets


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser to handle downloading of example datasets."""
    parser = argparse.ArgumentParser(
        description=(
            "Download all datasets listed in py_molkin.util.example_data "
            "into the local example-data cache."
        )
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override cache location (default: platform user cache dir).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download files even if matching cached files already exist.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_false",
        dest="show_progress",
        help="Do not print download progress.",
    )
    return parser


def main() -> int:
    """Read the command options, download the datasets, and print their paths."""
    parser = _build_parser()
    args = parser.parse_args()

    resolved_paths = fetch_all_example_datasets(
        cache_dir=args.cache_dir,
        force_download=args.force_download,
        show_progress=args.show_progress,
    )

    for dataset_name, local_path in resolved_paths.items():
        print(f"{dataset_name}: {local_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
