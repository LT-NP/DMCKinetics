from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator
from numbers import Real
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from py_molkin.util.data_processing import _validate_batch_size

DEFAULT_WEIGHT_BATCH_SIZE = 4096
Potential = Callable[[np.ndarray], np.ndarray]
ResolvedPotential = Potential | np.ndarray


def boltzmann_weights(
    data: np.ndarray | str | Path,
    potential: Potential | object,
    *,
    source_beta: float,
    target_beta: float,
    batch_size: int | None = DEFAULT_WEIGHT_BATCH_SIZE,
    output_path: str | Path | None = None,
    overwrite: bool = False,
) -> np.ndarray | Path:
    r"""Compute normalized Boltzmann weights without loading all data points at once.
    The different betas are used internally as ``\Delta \beta = target_beta - source_beta``
    when constructing the weights.

    Given samples :math:`x_i` with energies :math:`V(x_i)`, the normalized
    Boltzmann reweighting factors are

    .. math::

    w_i
    = \frac{r_i}{\sum_j r_j}
    = \frac{\exp\left(-\Delta\beta V(x_i)\right)}
    {\sum_j \exp\left(-\Delta\beta V(x_j)\right)},

    where :math:`\Delta\beta = \beta_\mathrm{target} - \beta_\mathrm{source}`.


    To avoid numerical overflow or underflow when the energy range or
    :math:`|\Delta\beta|` is large, we use log weights

    .. math::

    \ell_i = -\Delta\beta V(x_i)

    and compute the log-normalization

    .. math::

    \log Z = \operatorname{logsumexp}(\ell_1, \ldots, \ell_n).

    The normalized weights are then evaluated as

    .. math::

    w_i = \exp(\ell_i - \log Z).


    Note: only one coordinate or precomputed-energy batch is held in memory at
    a time. Callable potentials are evaluated once per coordinate batch during
    each of the two passes. When precomputed potential energies are provided,
    coordinate values are not read; ``data`` is used only to determine the number of samples.

    Parameters
    ----------
    data
        In-memory NumPy array (including ``np.memmap``) or a path to a single
        ``.npy`` array. ``.npy`` input is opened with ``mmap_mode="r"`` and
        read by slices; its first axis indexes samples.
    potential
        Potential-energy specification. Accepted forms are a callable that
        evaluates one sample batch, an object exposing a callable
        ``.potential(samples)`` method, an in-memory array (including
        ``np.memmap``), or a path to a ``.npy`` array. Precomputed arrays must
        contain one energy per sample with shape ``(n_samples,)`` or
        ``(n_samples, 1)``.
    source_beta
        Positive inverse temperature at which ``data`` were sampled.
    target_beta
        Positive inverse temperature for the target ensemble.
    batch_size
        Positive number of samples evaluated at once. ``None`` processes all
        samples in one batch.
    output_path
        Optional path ending in ``.npy``. When provided, normalized weights
        are written incrementally to a temporary memory-mapped NumPy file and
        saved to the final path only after a successful calculation. The path is
        returned. When omitted, an in-memory weight array is returned.
    overwrite
        Whether an existing output file may be replaced.

    Returns
    -------
    numpy.ndarray or pathlib.Path
        The normalized weights when ``output_path`` is omitted; otherwise the
        path of the created ``.npy`` file. The on-disk file can later be read
        with ``np.load(path, mmap_mode="r")``.
    """
    source_beta = _validate_beta(source_beta, name="source_beta")
    target_beta = _validate_beta(target_beta, name="target_beta")
    delta_beta = target_beta - source_beta

    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean.")

    batch_size = _validate_batch_size(batch_size)
    output_path = _validate_output_path(output_path)
    _validate_weight_output(output_path, overwrite=overwrite)

    samples = _open_array(data)
    potential = _resolve_potential(potential, n_samples=samples.shape[0])

    # The first pass computes the required normalization by going through every log weight.
    log_normalization = _find_log_normalization(samples, potential, delta_beta, batch_size)

    if output_path is None:
        weights = np.empty(samples.shape[0], dtype=np.float64)
        _write_normalized_weights(
            samples,
            potential,
            delta_beta,
            log_normalization,
            batch_size,
            weights,
        )
        return weights

    return _write_weights_to_file(
        samples,
        potential,
        delta_beta,
        log_normalization,
        batch_size,
        output_path,
        overwrite=overwrite,
    )


def effective_sample_size(
    weights: np.ndarray | str | Path,
    *,
    batch_size: int | None = DEFAULT_WEIGHT_BATCH_SIZE,
) -> float:
    r"""Compute the importance-weight effective sample size.

    For nonnegative weights :math:`w_i`, the effective sample size is

    .. math::

       \mathrm{ESS} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}.

    If the weights are normalized to sum to one, this reduces to
    :math:`1 / \sum_i w_i^2`. Multiplying every weight by the same positive
    constant does not change the result.

    This function also supports weight arrays as ``.npy`` files without loading the full vector into
    memory.

    Parameters
    ----------
    weights
        One-dimensional nonnegative NumPy array (including ``np.memmap``) or
        path to a one-dimensional ``.npy`` array.
    batch_size
        Positive number of weights processed at once. ``None`` processes the
        complete vector in one batch.

    Returns
    -------
    float
        Effective number of samples represented by the weights. The value is
        between one and the number of weights when at least one weight is
        positive.

    Notes
    -----
    This quantity only measures degeneracy of importance weights. It does not
    account for temporal correlation between trajectory samples.
    """
    batch_size = _validate_batch_size(batch_size)
    weight_values = _open_array(weights, name="weights")

    if weight_values.ndim != 1:
        raise ValueError(f"weights must be one-dimensional; got shape {weight_values.shape}.")

    log_weight_sum = -np.inf
    log_squared_weight_sum = -np.inf

    for _, _, weight_batch in _iter_array_batches(weight_values, batch_size):
        if not np.all(np.isfinite(weight_batch)):
            raise ValueError("weights must contain only finite values.")
        if np.any(weight_batch < 0.0):
            raise ValueError("weights must be nonnegative.")

        positive_weights = weight_batch[weight_batch > 0.0]
        if positive_weights.size == 0:
            continue

        log_positive_weights = np.log(positive_weights)
        log_weight_sum = float(np.logaddexp(log_weight_sum, logsumexp(log_positive_weights)))
        log_squared_weight_sum = float(np.logaddexp(log_squared_weight_sum, logsumexp(2.0 * log_positive_weights)))

    if not np.isfinite(log_weight_sum):
        raise ValueError("weights must contain at least one positive value.")

    return float(np.exp(2.0 * log_weight_sum - log_squared_weight_sum))


def _find_log_normalization(
    samples: np.ndarray,
    potential: ResolvedPotential,
    delta_beta: float,
    batch_size: int | None,
) -> float:
    """Determine the log-normalization from batched log weights."""

    log_normalization = -np.inf

    # go over the samples in batches, computing log weights and updating the log-normalization
    for _, _, batch_log_weights in _iter_log_weight_batches(samples, potential, delta_beta, batch_size):
        log_normalization = float(np.logaddexp(log_normalization, logsumexp(batch_log_weights)))

    if not np.isfinite(log_normalization):
        raise ValueError("Boltzmann log weights produced a non-finite normalization.")

    return log_normalization


def _validate_output_path(output_path: str | Path | None) -> Path | None:
    """Validate an optional output path without creating the output file."""

    if output_path is None:
        return None

    path = Path(output_path)
    if path.suffix.lower() != ".npy":
        raise ValueError("output_path must end in .npy.")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {path.parent}")

    return path


def _validate_weight_output(
    output_path: Path | None,
    *,
    overwrite: bool,
) -> None:
    """Reject an existing output unless replacement was requested."""

    if output_path is None:
        return

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {output_path}. Pass overwrite=True to replace it.")


def _create_temporary_weight_output(n_samples: int, output_path: Path) -> tuple[np.memmap, Path]:
    """Create a temporary memory-mapped weight file beside its destination."""

    descriptor, temporary_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp.npy",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)

    try:
        weights = np.lib.format.open_memmap(
            temporary_path,
            mode="w+",
            dtype=np.float64,
            shape=(n_samples,),
        )
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return weights, temporary_path


def _save_temporary_output(temporary_path: Path, output_path: Path, *, overwrite: bool) -> None:
    """Save a completed temporary file to its destination."""

    if overwrite:
        os.replace(temporary_path, output_path)
        return

    try:
        os.link(temporary_path, output_path)
    except FileExistsError as exc:
        raise FileExistsError(f"Output file already exists: {output_path}. Pass overwrite=True to replace it.") from exc
    temporary_path.unlink()


def _write_weights_to_file(
    samples: np.ndarray,
    potential: ResolvedPotential,
    delta_beta: float,
    log_normalization: float,
    batch_size: int | None,
    output_path: Path,
    *,
    overwrite: bool,
) -> Path:
    """Write weights to a temporary file and save it to the chosen path only after success."""

    weights, temporary_path = _create_temporary_weight_output(samples.shape[0], output_path)

    try:
        try:
            # Calculate the weights and write them to the temporary file in batches.
            _write_normalized_weights(
                samples,
                potential,
                delta_beta,
                log_normalization,
                batch_size,
                weights,
            )
            # Make sure all calculated weights have been written to the temporary file.
            weights.flush()
        finally:
            # Close the temporary file before moving it to the requested output path.
            del weights

        # Move the completed file to the requested path only after every weight was written successfully.
        _save_temporary_output(temporary_path, output_path, overwrite=overwrite)
    except Exception:
        # Remove the temporary file if calculation or saving fails.
        temporary_path.unlink(missing_ok=True)
        raise

    # Return the path where the completed weights were saved.
    return output_path


def _write_normalized_weights(
    samples: np.ndarray,
    potential: ResolvedPotential,
    delta_beta: float,
    log_normalization: float,
    batch_size: int | None,
    weights: np.ndarray,
) -> None:
    """Evaluate and write normalized weights one batch at a time."""
    for start, stop, log_weights in _iter_log_weight_batches(samples, potential, delta_beta, batch_size):
        normalized_weights = np.exp(log_weights - log_normalization)
        if not np.all(np.isfinite(normalized_weights)):
            raise ValueError("Normalized Boltzmann weights must be finite.")
        weights[start:stop] = normalized_weights


def _iter_log_weight_batches(
    samples: np.ndarray,
    potential: ResolvedPotential,
    delta_beta: float,
    batch_size: int | None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield log weights from coordinate batches or precomputed-energy batches."""
    batch_source = potential if isinstance(potential, np.ndarray) else samples

    for start, stop, values in _iter_array_batches(batch_source, batch_size):
        yield start, stop, _log_weight_batch(values, potential, delta_beta)


def _open_array(data: np.ndarray | str | Path, *, name: str = "data") -> np.ndarray:
    """Return a nonempty array, memory-mapping ``.npy`` file inputs."""

    if isinstance(data, np.ndarray):
        # if the input is already a NumPy array, return it directly
        samples = data
    elif isinstance(data, (str, Path)):
        # if the input is a string or Path, treat it as a path to a .npy file and load it
        path = Path(data)
        if not path.is_file():
            raise FileNotFoundError(f"{name} file does not exist: {path}")
        if path.suffix.lower() != ".npy":
            raise ValueError(f"{name} file must be a .npy file.")

        samples = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        raise TypeError(f"{name} must be a NumPy array or a path to a .npy file.")

    # validate that the array has a first axis and at least one sample
    if samples.ndim == 0:
        raise ValueError(f"{name} must have a first axis; a scalar is not valid input.")
    if samples.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one value along its first axis.")

    return samples


def _log_weight_batch(
    values: np.ndarray,
    potential: ResolvedPotential,
    delta_beta: float,
) -> np.ndarray:
    """Evaluate finite energies and convert them to one log weight per sample."""
    if isinstance(potential, np.ndarray):
        energies = values
    else:
        if not np.all(np.isfinite(values)):
            raise ValueError("data must contain only finite values.")

        try:
            energies = np.asarray(potential(values), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("potential(points) must return floating-point energies.") from exc

    if energies.shape == (values.shape[0], 1):
        energies = energies[:, 0]
    elif energies.shape != (values.shape[0],):
        raise ValueError(
            "potential must return one energy per sample with shape "
            f"({values.shape[0]},) or ({values.shape[0]}, 1); got {energies.shape}."
        )
    if not np.all(np.isfinite(energies)):
        raise ValueError("potential values must be finite.")

    log_weights = -delta_beta * energies
    if not np.all(np.isfinite(log_weights)):
        raise ValueError("Boltzmann log weights must be finite.")

    return log_weights


def _resolve_potential(potential: object, *, n_samples: int) -> ResolvedPotential:
    """Resolve a callable potential or validate precomputed potential energies."""

    if isinstance(potential, (np.ndarray, str, Path)):
        # Verifies that the precomputed potential values have the correct shape and number of samples.
        potential_values = _open_array(potential, name="precomputed potential values")
        if potential_values.ndim not in (1, 2) or (potential_values.ndim == 2 and potential_values.shape[1] != 1):
            raise ValueError(
                "precomputed potential values must have shape "
                f"({n_samples},) or ({n_samples}, 1); got {potential_values.shape}."
            )
        if potential_values.shape[0] != n_samples:
            raise ValueError(
                "precomputed potential values must contain one value per sample; "
                f"got {potential_values.shape[0]} values for {n_samples} samples."
            )
        return potential_values

    if callable(potential):
        return potential

    potential_method = getattr(potential, "potential", None)
    if callable(potential_method):
        return potential_method

    raise TypeError(
        "potential must be a NumPy array, a path to a .npy array, callable, "
        "or an object that exposes a callable .potential(samples) method."
    )


def _validate_beta(beta: float, *, name: str) -> float:
    """Validate and normalize a positive inverse temperature."""

    if isinstance(beta, bool) or not isinstance(beta, Real):
        raise TypeError(f"{name} must be a finite positive real scalar.")

    beta = float(beta)

    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"{name} must be a finite positive real scalar.")

    return beta


def _iter_array_batches(values: np.ndarray, batch_size: int | None) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield floating-point array batches with their positions in the input."""
    n_samples = values.shape[0]
    if batch_size is None:
        yield 0, n_samples, np.asarray(values, dtype=np.float64)
        return

    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        yield start, stop, np.asarray(values[start:stop], dtype=np.float64)
