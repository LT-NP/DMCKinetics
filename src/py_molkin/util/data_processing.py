import numpy as np

from py_molkin.util.validation import _is_integer


def split_by_lag(data, lag):
    """
    Build lagged data pairs for EDMD.

    Parameters
    ----------
    data : ndarray or list of ndarray
        List of lifted data arrays with shape :math:``(m_i, n)``.
    lag : int
        Positive lag time for the Koopman Operator.

    Returns
    -------
    X, Y : ndarray
        Concatenated lagged arrays. Each row in ``Y`` is the time-shifted data point for the same row in ``X``.
    """
    data = _validate_data_blocks(data)
    lag = _validate_lag(lag)
    _validate_lagged_pairs_available(data, lag)
    d = data[0].shape[1]
    X = np.zeros((0, d))
    Y = np.zeros((0, d))
    for Xii in data:
        X = np.concatenate((X, Xii[:-lag, :]), axis=0)
        Y = np.concatenate((Y, Xii[lag:, :]), axis=0)

    return X, Y


def _standardize_data(data):
    """Standardize input data to a list of numpy arrays.

    Parameters
    ----------
    data : ndarray or list of ndarray
        Input data, either as a single array or a list of arrays.

    Returns
    -------
    data : list of ndarray

    """

    if isinstance(data, np.ndarray):
        data = [data]
    if not isinstance(data, list):
        raise TypeError("Data must be a numpy array or a list of numpy arrays.")

    if len(data) == 0:
        raise ValueError("Data cannot be empty.")
    for d in data:
        if not isinstance(d, np.ndarray):
            raise ValueError("All entries in data must be numpy arrays.")
    return data


def _validate_data_blocks(data, state_dim=None):
    """Standardize and validate data used to fit an operator or generator model.

    A single array is converted to a list so downstream code can
    handle one or multiple data blocks uniformly.

    Parameters
    ----------
    data : ndarray or list of ndarray
        A single array with shape ``(m, d)`` or a list of arrays where each
        array has shape :math:``(m_i, d)``.
    state_dim : int, optional
        Expected state-space dimension, typically ``basis.d``. If omitted,
        the first block determines the expected dimension.

    Returns
    -------
    list of ndarray
        Validated data blocks :math:``[X_0, X_1, ...]``, each with shape
        :math:``(m_i, d)``.

    Raises
    ------
    TypeError
        If ``data`` is not an ndarray or a list of ndarrays.
    ValueError
        If ``data`` is empty, contains non-array entries, contains arrays with
        the wrong rank or state dimension, or contains no samples or state
        dimensions.
    """
    data = _standardize_data(data)
    expected_dim = state_dim
    n_samples = 0

    for i, points in enumerate(data):
        if points.ndim != 2:
            raise ValueError(f"Data[{i}] must be 2D with shape (m, d), got shape {points.shape}.")

        if expected_dim is None:
            expected_dim = points.shape[1]
        if points.shape[1] != expected_dim:
            if state_dim is None:
                raise ValueError(f"Data[{i}] has dimension {points.shape[1]}, expected {expected_dim}.")
            raise ValueError(f"Data[{i}] has dimension {points.shape[1]}, expected basis dimension d={expected_dim}.")

        n_samples += points.shape[0]

    if expected_dim == 0:
        raise ValueError("Data must contain at least one state dimension.")
    if n_samples == 0:
        raise ValueError("Data must contain at least one sample.")

    return data


def _validate_lagged_pairs_available(data, lag):
    """Raise an error unless the data contain at least one pair for ``lag``."""
    if not any(points.shape[0] > lag for points in data):
        raise ValueError(f"Data must contain at least one lagged pair for lag={lag}.")


def _validate_data_shapes(data1, data2):
    """Compare two data inputs for shape compatibility.

    Parameters
    ----------
    data1, data2 : ndarray or list of ndarray
        Data inputs to compare.

    Returns
    -------
    data1, data2 : list of ndarray

    """

    data1 = _standardize_data(data1)
    data2 = _standardize_data(data2)
    if len(data1) != len(data2):
        raise ValueError(f"Data lists must have the same number of blocks, got {len(data1)} and {len(data2)}.")
    for i, (d1, d2) in enumerate(zip(data1, data2)):
        if d1.shape != d2.shape:
            raise ValueError(f"Data1[{i}] shape {d1.shape} does not match Data2[{i}] shape {d2.shape}.")
    return data1, data2


def _prepare_edmd_weights(weights, data, lag):
    """
    Return weights that are compatible with the lagged pairs produced by ``split_by_lag``.

    For a trajectory with ``m`` samples, the lagged pairs are

    ``(data[t], data[t + lag])``

    for ``t = 0, ..., m - lag - 1``.

    For each trajectory, weights may be supplied in either of two forms:

    - ``m`` sample weights, in which case the weight of the starting sample
      is used for each lagged pair;
    - ``m - lag`` weights already aligned with the lagged pairs.

    For a single trajectory, ``weights`` may be a one-dimensional array or
    flat sequence. For multiple trajectories, it must contain one weight
    array per trajectory.

    The returned arrays preserve trajectory order, with one aligned weight
    array per input trajectory.

    Parameters
    ----------
    weights
        Sample weights or lagged-pair weights. If ``None``, return ``None``.

    data
        Sequence of trajectory arrays.

    lag
        Nonnegative integer separating the two samples in each lagged pair.

    Returns
    -------
    list[numpy.ndarray] or None
        One-dimensional weight arrays containing one weight per lagged pair
        for each trajectory, or ``None`` when no weights are provided.
    """
    weight_arrays = _prepare_weight_arrays(weights, data)
    if weight_arrays is None:
        return None

    aligned_weights = []

    for i, (weights_i, data_i) in enumerate(zip(weight_arrays, data)):
        weights_i = np.asarray(weights_i, dtype=float).reshape(-1)

        if not np.all(np.isfinite(weights_i)):
            raise ValueError(f"weights[{i}] must contain only finite values.")

        if np.any(weights_i < 0):
            raise ValueError(f"weights[{i}] must be nonnegative.")

        n_points = data_i.shape[0]
        n_pairs = max(n_points - lag, 0)
        n_weights = weights_i.shape[0]

        if n_weights == n_points:
            weights_i = weights_i[:n_pairs]
        elif n_weights != n_pairs:
            raise ValueError(
                f"weights[{i}] has length {n_weights}; expected either "
                f"{n_points} sample weights or {n_pairs} lagged-pair weights."
            )

        aligned_weights.append(weights_i)

    return aligned_weights


def _prepare_gedmd_weights(weights, data):
    """
    Return weight arrays aligned with the gEDMD data list.

    Each input weight array must have the same length as its matching
    data array.
    """
    weight_arrays = _prepare_weight_arrays(weights, data)
    if weight_arrays is None:
        return None

    validated_weights = []

    for i, (weights_i, data_i) in enumerate(zip(weight_arrays, data)):
        weights_i = np.asarray(weights_i, dtype=float).reshape(-1)

        if weights_i.shape[0] != data_i.shape[0]:
            raise ValueError(
                f"weights[{i}] has length {weights_i.shape[0]}; expected {data_i.shape[0]} sample weights."
            )

        if not np.all(np.isfinite(weights_i)):
            raise ValueError(f"weights[{i}] must contain only finite values.")

        if np.any(weights_i < 0):
            raise ValueError(f"weights[{i}] must be nonnegative.")

        validated_weights.append(weights_i)

    return validated_weights


def _apply_sample_weights(
    values,
    weights: None,
):
    """
    Multiply each sample by its corresponding scalar weight.
    If ``weights`` is ``None``, the original array is returned unchanged.
    """
    if weights is None:
        return values

    # construct a tuple (n, 1, 1, ...) to reshape the weights for broadcasting
    shape = (weights.shape[0],) + (1,) * (values.ndim - 1)

    return weights.reshape(shape) * values


def _validate_batch_size(batch_size):
    """
    Validate and normalize a batch-size parameter.

    ``None`` means no batching and is returned unchanged. Booleans,
    non-integers, zero, and negative values are rejected.
    """
    if batch_size is None:
        return None
    if not _is_integer(batch_size):
        raise ValueError("batch_size must be a positive integer or None.")
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer or None.")
    return batch_size


def _iter_batch_slices(n_items, batch_size):
    """
    Yield ``(start, stop)`` slices for ``n_items`` split into batches.

    If ``batch_size`` is ``None``, yield one slice covering all items.
    """
    if batch_size is None:
        yield 0, n_items
        return
    for start in range(0, n_items, batch_size):
        stop = min(start + batch_size, n_items)
        yield start, stop


def _matrix_dtype_from_arrays(arrays, complex_valued=False, minimum_dtype=None):
    """
    Determine a matrix dtype from input arrays and optional complex promotion.
    """
    if minimum_dtype is None:
        dtype = np.result_type(*(np.asarray(array).dtype for array in arrays))
    else:
        dtype = np.result_type(*(np.asarray(array).dtype for array in arrays), minimum_dtype)

    if complex_valued:
        dtype = np.result_type(dtype, np.complex128)

    return dtype


def _prepare_weight_arrays(weights, data):
    """
    Convert user-provided weights into a standardized form:
    a list containing one weight array per trajectory.

    Parameters
    ----------
    weights
        Weight specification. Allowed forms:
        - None
        - a 1D numpy array for a single trajectory
        - a flat list/tuple for a single trajectory
        - a list/tuple containing one weight array per trajectory

    data
        Sequence of trajectory arrays.

    Returns
    -------
    list[numpy.ndarray] or None
        One array per trajectory, or None if weights is None.
    """
    if weights is None:
        return None

    n_trajectories = len(data)

    # Case 1: a numpy array is interpreted as weights for one trajectory.
    if isinstance(weights, np.ndarray):
        weight_arrays = [weights]

    # Case 2: a list or tuple.
    elif isinstance(weights, (list, tuple)):
        if len(weights) == 0:
            raise ValueError("weights must not be empty.")

        # A flat sequence represents weights for the single trajectory.
        if n_trajectories == 1 and np.isscalar(weights[0]):
            weight_arrays = [np.asarray(weights)]
        else:
            weight_arrays = list(weights)

    else:
        raise ValueError(
            "weights must be None, a numpy array, or a sequence containing one weight array per trajectory."
        )

    if len(weight_arrays) != n_trajectories:
        raise ValueError(f"Expected {n_trajectories} weight arrays, received {len(weight_arrays)}.")

    return weight_arrays


def _standardize_drift(drift, data_points):
    """
    Standardize drift input to a validated list aligned with data blocks.

    The returned list has the same length and per-block shapes as
    ``data_points``.

    Parameters
    ----------
    drift : ndarray, list of ndarray, None, or 0
        Accepted forms:
        - single array ``(m, d)``, treated as one block
        - list of arrays matching ``data_points``
        - ``None`` or scalar zero, interpreted as zero drift for each block
    data_points : list of ndarray
        Canonical list of data blocks (typically output of ``_validate_data_blocks``),
        each shaped ``(m_i, d)``.

    Returns
    -------
    list of ndarray
        Drift blocks ``[b_0, b_1, ...]`` with ``b_i.shape == data_points[i].shape``.

    Raises
    ------
    ValueError
        If drift format is unsupported, list lengths mismatch, entries are not
        ndarrays, or per-block shapes do not match ``data_points``.
    """
    # Convert supported shorthand forms to a list representation.
    if isinstance(drift, np.ndarray):
        drift_values = [drift]
    elif drift is None or (np.isscalar(drift) and float(drift) == 0.0):
        # Common shorthand: no drift provided => use zeros with matching shapes.
        drift_values = [np.zeros_like(points) for points in data_points]
    elif isinstance(drift, list):
        drift_values = drift
    else:
        raise ValueError("drift must be an ndarray, list of ndarrays, None, or 0.")

    # Enforce one drift block per data block.
    if len(drift_values) != len(data_points):
        raise ValueError(f"drift list length ({len(drift_values)}) must match data length ({len(data_points)}).")
    # Enforce per-block shape compatibility.
    for i, (points, drift_i) in enumerate(zip(data_points, drift_values)):
        if not isinstance(drift_i, np.ndarray):
            raise ValueError(f"drift[{i}] is not a numpy array.")
        if drift_i.shape != points.shape:
            raise ValueError(f"drift[{i}] shape {drift_i.shape} must match data[{i}] shape {points.shape}.")
    return drift_values


def _standardize_diffusion(diffusion, data_points):
    """
    Standardize diffusion input to scalar or validated tensor-list form.

    Parameters
    ----------
    diffusion : float/int or ndarray or list of ndarray
        Accepted forms:
        - scalar ``float``/``int``: isotropic diffusion shared by all blocks
        - single ndarray: interpreted as one diffusion tensor block
        - list of ndarrays: one tensor block per data block
    data_points : list of ndarray
        Canonical data blocks with shape ``(m_i, d)``.

    Returns
    -------
    float or list of ndarray
        - Scalar float for isotropic diffusion.
        - Otherwise a validated list where each entry has shape
          ``(m_i, d, d)`` and aligns with ``data_points[i]``.

    Raises
    ------
    ValueError
        If diffusion format is unsupported, list lengths mismatch, entries are
        not ndarrays, or tensor shapes are inconsistent with ``data_points``.
    """
    # Scalar path: keep isotropic diffusion compact and cheap.
    if isinstance(diffusion, (float, int, np.floating, np.integer)):
        return float(diffusion)

    # Convert collection-like inputs to list representation.
    if isinstance(diffusion, np.ndarray):
        diffusion = [diffusion]
    elif isinstance(diffusion, list):
        pass
    else:
        raise ValueError("diffusion must be a scalar or a list of ndarrays.")

    # Enforce one diffusion tensor block per data block.
    if len(diffusion) != len(data_points):
        raise ValueError(f"diffusion list length ({len(diffusion)}) must match data length ({len(data_points)}).")
    # Validate each tensor block shape against its data block.
    for i, (points, diffusion_i) in enumerate(zip(data_points, diffusion)):
        if not isinstance(diffusion_i, np.ndarray):
            raise ValueError(f"diffusion[{i}] is not a numpy array.")

        expected_tensor_shape = (points.shape[0], points.shape[1], points.shape[1])
        if diffusion_i.shape != expected_tensor_shape:
            raise ValueError(f"diffusion[{i}] shape {diffusion_i.shape} must be {expected_tensor_shape}.")
    return diffusion


def _validate_lag(lag: int) -> int:
    if not _is_integer(lag):
        raise ValueError("lag must be a positive integer.")
    lag_int = int(lag)
    if lag_int < 1:
        raise ValueError("lag must be a positive integer.")
    return lag_int
