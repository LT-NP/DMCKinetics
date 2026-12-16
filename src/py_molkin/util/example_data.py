from __future__ import annotations

import hashlib
import json
import re
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ZENODO_API_BASE = "https://zenodo.org/api"


# Example datasets use fixed version DOIs for reproducibility.
# Missing checksums are read from Zenodo file metadata.
EXAMPLE_DATA_REGISTRY = {
    "cln_atomic": {
        "doi": "10.5281/zenodo.21624463",
        "filename": "cln_atomic.pkl",
        "checksum": "md5:56dec9757f70c8f6ce5a16ac47074ef3",
        "unpack": False,
    },
    "cln_data": {
        "doi": "10.5281/zenodo.21624463",
        "filename": "cln_data.npz",
        "checksum": "md5:80fa4fbda825a9b1eb669fd1751a0100",
        "unpack": False,
    },
}


def _default_cache_dir() -> Path:
    """Return platform-correct cache location for downloaded example data."""
    # Lazy import keeps base import footprint small and avoids hard dependency
    # unless this helper is used.
    from platformdirs import user_cache_dir

    return Path(user_cache_dir("py_molkin")) / "examples"


def _read_json(url: str, *, timeout: int = 60) -> dict:
    """Read JSON from URL and raise explicit HTTP errors on failure."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _resolve_zenodo_record_id(doi: str) -> int:
    """Resolve a version DOI to a concrete Zenodo record id."""
    query = f'doi:"{doi}"'
    encoded_query = urllib.parse.quote(query)
    url = f"{ZENODO_API_BASE}/records?q={encoded_query}&size=1"
    data = _read_json(url)
    hits = data.get("hits", {}).get("hits", [])
    if not hits:
        raise RuntimeError(
            "Could not resolve Zenodo version DOI " f"{doi!r} to a record."
        )
    return int(hits[0]["id"])


def _expected_md5_from_spec_or_file(spec: dict, file_entry: dict | None = None) -> str | None:
    """Return expected md5 digest from registry spec or Zenodo file metadata."""
    checksum = spec.get("checksum")
    if isinstance(checksum, str) and checksum.startswith("md5:"):
        return checksum.split(":", maxsplit=1)[1]

    if file_entry is not None:
        entry_checksum = file_entry.get("checksum")
        if isinstance(entry_checksum, str) and entry_checksum.startswith("md5:"):
            return entry_checksum.split(":", maxsplit=1)[1]

    return None


def _find_file_entry(record: dict, filename: str) -> dict:
    """Find file metadata entry with the given filename within a Zenodo record."""
    for file_entry in record.get("files", []):
        if file_entry.get("key") == filename:
            return file_entry

    available = [entry.get("key") for entry in record.get("files", [])]
    raise FileNotFoundError(
        f"File {filename!r} not found in Zenodo record {record.get('id')}. "
        f"Available files: {available}"
    )


def _compute_md5(path: Path, *, chunk_size: int = 2**20) -> str:
    """Compute md5 digest in chunks to avoid loading large files into memory."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _format_byte_count(byte_count: int) -> str:
    """Format a byte count compactly for download progress."""
    value = float(byte_count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise RuntimeError("Byte-count formatting ended unexpectedly.")


def _print_download_progress(
    filename: str,
    downloaded: int,
    total: int | None,
    *,
    finished: bool = False,
) -> None:
    """Print one updating download-progress line to standard error."""
    if total is None:
        status = _format_byte_count(downloaded)
    else:
        percentage = min(100.0 * downloaded / total, 100.0) if total else 100.0
        status = f"{_format_byte_count(downloaded)} / {_format_byte_count(total)} ({percentage:5.1f}%)"

    end = "\n" if finished else ""
    print(f"\rDownloading {filename}: {status}", end=end, file=sys.stderr, flush=True)


def _download_file(
    url: str,
    target_path: Path,
    *,
    expected_md5: str | None = None,
    timeout: int = 120,
    show_progress: bool = True,
) -> None:
    """Download and validate a file before replacing an existing copy."""
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        prefix=f".{target_path.name}.",
        suffix=".part",
        dir=target_path.parent,
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    download_finished = False
    try:
        downloaded = 0
        total = None
        with urllib.request.urlopen(url, timeout=timeout) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    total = int(content_length)
                except ValueError:
                    total = None

            with temporary_path.open("wb") as output:
                while chunk := response.read(2**20):
                    output.write(chunk)
                    downloaded += len(chunk)
                    if show_progress:
                        _print_download_progress(target_path.name, downloaded, total)

        if total is not None and downloaded != total:
            raise OSError(
                f"Download ended after {downloaded} bytes; expected {total}."
            )

        if expected_md5 is not None:
            observed_md5 = _compute_md5(temporary_path)
            if observed_md5 != expected_md5:
                raise RuntimeError(
                    "Checksum mismatch for downloaded dataset "
                    f"{target_path.name!r}. Expected {expected_md5}, got {observed_md5}."
                )

        temporary_path.replace(target_path)
        download_finished = True
        if show_progress:
            downloaded_size = target_path.stat().st_size
            _print_download_progress(
                target_path.name,
                downloaded_size,
                downloaded_size,
                finished=True,
            )
    finally:
        if show_progress and not download_finished:
            print(file=sys.stderr)
        temporary_path.unlink(missing_ok=True)


def _guess_archive_type(path: Path) -> str | None:
    """Infer basic archive type from filename suffix."""
    name = path.name.lower()
    if name.endswith(".zip"):
        return "zip"
    if re.search(r"\.(tar|tar\.gz|tgz|tar\.bz2|tar\.xz)$", name):
        return "tar"
    return None


def _unpack_archive(archive_path: Path, destination: Path) -> Path:
    """Unpack zip/tar archives into destination and return destination path."""
    archive_type = _guess_archive_type(archive_path)
    destination.mkdir(parents=True, exist_ok=True)

    if archive_type == "zip":
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(destination)
        return destination

    if archive_type == "tar":
        with tarfile.open(archive_path, "r:*") as archive:
            archive.extractall(destination)
        return destination

    raise ValueError(
        f"Cannot unpack {archive_path.name!r}: unsupported archive format."
    )


def get_example_dataset(
    dataset_name: str,
    *,
    cache_dir: str | Path | None = None,
    force_download: bool = False,
    show_progress: bool = True,
) -> Path:
    """Download an example dataset from Zenodo and return its local path.

    Parameters
    ----------
    dataset_name
        Name from ``EXAMPLE_DATA_REGISTRY``.
    cache_dir
        Local cache directory. Defaults to ``~/.cache/py_molkin/examples``.
    force_download
        If ``True``, always re-download even when a local file already exists.
    show_progress
        If ``True``, print download progress to standard error.

    Returns
    -------
    pathlib.Path
        Local path to the downloaded file, or the unpacked folder if
        ``unpack=True`` for the dataset.

    Notes
    -----
    New files are validated before they replace an existing cache entry. A
    failed transfer or checksum mismatch therefore leaves the previous file
    unchanged.
    """
    if dataset_name not in EXAMPLE_DATA_REGISTRY:
        known_names = sorted(EXAMPLE_DATA_REGISTRY)
        raise KeyError(
            f"Unknown dataset {dataset_name!r}. Known datasets: {known_names}"
        )

    spec = EXAMPLE_DATA_REGISTRY[dataset_name]
    if "doi" not in spec:
        raise KeyError(
            f"Dataset {dataset_name!r} is missing required field 'doi'."
        )

    cache_base = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    dataset_dir = cache_base / dataset_name
    target_file = dataset_dir / spec["filename"]

    # Fast path: reuse cache when checksum matches expected digest.
    if target_file.exists() and not force_download:
        expected_md5 = _expected_md5_from_spec_or_file(spec)
        if expected_md5 is not None:
            if _compute_md5(target_file) == expected_md5:
                return target_file
        else:
            return target_file

    # Slow path: resolve record from fixed DOI and download the named payload.
    record_id = _resolve_zenodo_record_id(spec["doi"])
    record = _read_json(f"{ZENODO_API_BASE}/records/{record_id}")
    file_entry = _find_file_entry(record, spec["filename"])
    file_url = file_entry["links"]["self"]

    expected_md5 = _expected_md5_from_spec_or_file(spec, file_entry)
    _download_file(
        file_url,
        target_file,
        expected_md5=expected_md5,
        show_progress=show_progress,
    )

    if spec.get("unpack", False):
        unpack_dir = dataset_dir / "unpacked"
        return _unpack_archive(target_file, unpack_dir)

    return target_file


def fetch_all_example_datasets(
    *,
    cache_dir: str | Path | None = None,
    force_download: bool = False,
    show_progress: bool = True,
) -> dict[str, Path]:
    """Fetch all datasets from ``EXAMPLE_DATA_REGISTRY`` and return local paths."""
    resolved_paths: dict[str, Path] = {}
    for dataset_name in sorted(EXAMPLE_DATA_REGISTRY):
        resolved_paths[dataset_name] = get_example_dataset(
            dataset_name,
            cache_dir=cache_dir,
            force_download=force_download,
            show_progress=show_progress,
        )
    return resolved_paths
