import numpy as np

from py_molkin.util.data_processing import (
    _apply_sample_weights,
    _iter_batch_slices,
    _matrix_dtype_from_arrays,
    _prepare_gedmd_weights,
    _standardize_diffusion,
    _standardize_drift,
    _validate_batch_size,
    _validate_data_blocks,
)
from py_molkin.util.validation import _validate_real
from py_molkin.util.whitening import whitening_transform_eig

DEFAULT_GEDMD_BATCH_SIZE = 4096


def gedmd(
    basis,
    data,
    drift=None,
    diffusion=1.0,
    tol=1e-6,
    reversible=False,
    weights=None,
    batch_size=DEFAULT_GEDMD_BATCH_SIZE,
):
    """
    Generator Extended Dynamic Mode Decomposition (gEDMD) for data-driven approximation of the Koopman generator

    Parameters
    ----------
    basis : BasisSet
        Callable basis evaluator. For an input array of shape ``(m, d)`` it
        returns an array of shape ``(m, n)``. The object must provide a
        ``gradient`` method that returns the gradient of the basis functions with
        (shape ``(m, n, d)``) and, for non-reversible gEDMD, both
        ``hessian``/``laplacian`` methods.
    data : ndarray or list of ndarray
        Data arrays used to fit the model. A single array with shape
        :math:`(m, d)` is treated as one trajectory. A list represents
        multiple trajectories, each with shape :math:`(m_i, d)`.
    drift : ndarray, list of ndarray, None, or 0, optional
        Drift vectors evaluated along each trajectory. A single array is
        treated as one trajectory. ``None`` or scalar zero uses zero drift.
        Ignored for reversible gEDMD.
    diffusion : scalar, ndarray, or list of ndarray
        Diffusion specification. Either a scalar isotropic diffusion constant
        or per-trajectory diffusion arrays with shape :math:`(m_i, d, d)`.
    tol : float
        Relative cutoff for the whitening transformation (SVD truncation).
    reversible : bool, default=False
        If ``True``, use reversible gEDMD. Otherwise, use non-reversible gEDMD.
    weights : ndarray or list of ndarray, optional
        Nonnegative sample weights aligned with ``data``.
    batch_size : int or None, optional
        Number of samples processed at once when assembling the empirical
        matrices. If omitted, ``DEFAULT_GEDMD_BATCH_SIZE`` is used. If
        ``None``, all samples in each data block are processed as one batch.

    Returns
    -------
    generator_matrix : ndarray, shape ``(r, r)``
        Reduced generator matrix in the whitened subspace of dimension ``r``.
    W : ndarray, shape ``(n, r)``
        Whitening transformation matrix that maps the original basis space to
        the reduced whitened space.

    Notes
    -----
    This function avoids full-data feature and derivative arrays by processing
    samples in batches. The basis-specific ``gedmd_update`` hook is tried first
    for each batch. When it returns ``NotImplemented``, the generic path evaluates
    batch-local basis values and derivatives, then immediately reduces them
    into the ``n``-by-``n`` gEDMD matrices.
    """
    data = _validate_data_blocks(data, state_dim=basis.d)
    tol = _validate_real(tol, name="tol", minimum=0.0, maximum=1.0, strict_minimum=True)
    if reversible:
        drift = None
    else:
        drift = _standardize_drift(drift, data)
    diffusion = _standardize_diffusion(diffusion, data)
    weights = _prepare_gedmd_weights(weights, data)
    batch_size = _validate_batch_size(batch_size)

    matrix_dtype = _gedmd_matrix_dtype(basis, data)

    G = np.zeros((basis.n, basis.n), dtype=matrix_dtype)
    A = np.zeros_like(G)

    for data_batch, weights_batch, diffusion_batch, drift_batch in _iter_data_batches(
        data,
        weights,
        diffusion,
        batch_size,
        drift=drift,
    ):
        # Try the basis-specific gEDMD update hook first. If it is not implemented, fall back to the generic path.
        result = basis.gedmd_update(
            G,
            A,
            data_batch,
            weights_batch,
            diffusion_batch,
            reversible=reversible,
            drift=drift_batch,
        )
        if result is NotImplemented:
            _generic_gedmd_batch_update(
                basis,
                G,
                A,
                data_batch,
                weights_batch,
                diffusion_batch,
                reversible=reversible,
                drift=drift_batch,
            )

    # Whiten the Gram matrix using a relative eigenvalue cutoff of tol**2.
    W = whitening_transform_eig(G, tol**2)

    generator_matrix = W.conj().T @ A @ W

    return generator_matrix, W


def _generic_gedmd_batch_update(
    basis,
    G,
    A,
    data_batch,
    weights,
    diffusion,
    *,
    reversible,
    drift=None,
):
    """
    Accumulate one batch using the generic gEDMD algorithm.

    Basis evaluation, mass-matrix ``G`` accumulation, and gradient evaluation are
    shared by the reversible and nonreversible formulations. Only the
    stiffness-matrix ``A`` construction differs between them.
    """
    if not reversible and drift is None:
        raise ValueError("drift must be provided for a nonreversible gEDMD batch update.")

    values = np.asarray(basis(data_batch))
    gradient = np.asarray(basis.gradient(data_batch))
    weighted_values = _apply_sample_weights(values, weights)

    G += values.T @ weighted_values.conj()

    if reversible:
        _reversible_stiffness_update(A, gradient, weights, diffusion) 
    else:
        _nonreversible_stiffness_update(
            basis,
            A,
            data_batch,
            gradient,
            weighted_values,
            diffusion,
            drift=drift,
        )


def _nonreversible_stiffness_update(
    basis,
    A,
    data_batch,
    gradient,
    weighted_values,
    diffusion,
    *,
    drift,
):
    """
    Accumulate one nonreversible gEDMD batch contribution into ``A``.

    This evaluates the diffusion-dependent second-order term, combines it with
    the drift-gradient contraction to obtain ``L phi``, and reduces that result
    into the feature-space stiffness matrix.
    """
    drift = np.asarray(drift)

    if _is_scalar_diffusion(diffusion):
        laplacian = np.asarray(basis.laplacian(data_batch))
        generator_values = (
            np.einsum("gij, gj -> gi", gradient, drift, optimize=True) + 0.5 * float(diffusion) * laplacian
        )
    else:
        hessian = np.asarray(basis.hessian(data_batch))
        generator_values = np.einsum(
            "gij, gj -> gi",
            gradient,
            drift,
            optimize=True,
        )
        generator_values += 0.5 * np.einsum(
            "gnij, gij -> gn",
            hessian,
            diffusion,
            optimize=True,
        )

    A += generator_values.T @ weighted_values.conj()


def _reversible_stiffness_update(A, gradient, weights, diffusion):
    """
    Accumulate one batch contribution to the reversible gEDMD stiffness matrix ``A``.

    ``gradient`` has shape ``(B, n, d)``. Scalar diffusion contracts gradients
    directly over samples and state dimensions. Tensor diffusion first applies
    the per-sample diffusion tensor.

    """
    gradient_weighted = _apply_sample_weights(gradient, weights)

    if _is_scalar_diffusion(diffusion):
        contraction = np.tensordot(
            gradient,
            gradient_weighted.conj(),
            axes=[(0, 2), (0, 2)],
        )
        A -= 0.5 * float(diffusion) * contraction
        return

    weighted_diffused_gradient = _apply_sample_weights(
        0.5 * np.einsum("gij, gjk -> gik", gradient, diffusion, optimize=True),
        weights,
    )
    A -= np.tensordot(weighted_diffused_gradient, gradient.conj(), axes=[(0, 2), (0, 2)])


# Batch and matrix helpers.


def _is_scalar_diffusion(diffusion):
    """
    Return whether ``diffusion`` is a scalar coefficient, excluding booleans.
    """
    scalar_types = (int, float, np.integer, np.floating)
    bool_types = (bool, np.bool_)
    return isinstance(diffusion, scalar_types) and not isinstance(diffusion, bool_types)


def _gedmd_matrix_dtype(basis, data):
    """
    Determine the dtype to be used for the gEDMD matrices.

    The dtype is inferred from the input data. If the basis is complex-valued,
    the dtype is promoted to ``complex128``.

    Parameters
    ----------
    basis
        Basis object used by the gEDMD model. It is expected to expose the
        boolean attribute ``_complex_valued``.
    data : iterable of array_like
        Input samples used to assemble the gEDMD matrices.

    Returns
    -------
    numpy.dtype
        Dtype used for the assembled gEDMD matrices.
    """
    return _matrix_dtype_from_arrays(data, complex_valued=basis._complex_valued)


def _iter_data_batches(data, weights, diffusion, batch_size, drift=None):
    """
    Yield matching batches of data, weights, diffusion, and drift for gEDMD algorithms.

    The gEDMD estimators accept ``data`` as a sequence of data arrays. Optional
    inputs such as weights, diffusion tensors, and drift values use the same
    indexing convention: when present, ``weights[i]``, ``diffusion[i]``,
    and ``drift[i]`` correspond to ``data[i]``.

    This helper slices all sample-dependent quantities with the same batch
    indices, so the estimator code can focus on updating the matrices.
    """

    for data_index, data_block in enumerate(data):
        n_samples = data_block.shape[0]
        if n_samples == 0:
            continue

        weights_block = None if weights is None else weights[data_index]
        drift_block = None if drift is None else drift[data_index]

        if _is_scalar_diffusion(diffusion):
            diffusion_block = float(diffusion)
            diffusion_block_is_scalar = True
        else:
            diffusion_block = diffusion[data_index]
            diffusion_block_is_scalar = _is_scalar_diffusion(diffusion_block)

        # slice this data block into batches.
        for start, stop in _iter_batch_slices(n_samples, batch_size):
            data_batch = data_block[start:stop]
            weights_batch = None if weights_block is None else weights_block[start:stop]
            drift_batch = None if drift_block is None else drift_block[start:stop]

            diffusion_batch = float(diffusion_block) if diffusion_block_is_scalar else diffusion_block[start:stop]

            yield data_batch, weights_batch, diffusion_batch, drift_batch


def _gedmd_matrices(basis, data, diffusion, weights=None):
    """
    Helper function for reversible GEDMD that constructs and returns the basis evaluation and stiffness matrices;
      no whitening is applied.

    Parameters
    ----------
    basis : BasisSet
        Callable basis evaluator. For an input array of shape :math:``(m, d)`` it
        returns an array of shape :math:``(m, n)``. The object must provide a
        ``_gradient`` method that returns the gradients of the basis functions
        with shape :math:``(m, n, d)``. If the basis is complex-valued, set
        ``basis._complex_valued = True``.
    data : ndarray or list of ndarray
        Data arrays used to fit the model. A single array with shape
        :math:`(m, d)` is treated as one trajectory. A list represents
        multiple trajectories, each with shape :math:`(m_i, d)`.
    diffusion : float, ndarray, or list of ndarray
        Diffusion specification. Either a scalar isotropic diffusion constant
        or per-trajectory diffusion arrays with shape :math:`(m_i, d, d)`.
    weights : ndarray or list of ndarray, optional
        Nonnegative sample weights aligned with ``data``.
        Nonnegative sample weights aligned with ``data``.

    Returns
    -------
    Evaluation matrix : ndarray, shape :math:``(m, n)``
        Basis functions evaluation.
    Stiffness matrix : ndarray, shape :math:``(n, n)``
        Stiffness matrix.


    """
    data = _validate_data_blocks(data, state_dim=basis.d)
    diffusion = _standardize_diffusion(diffusion, data)
    weights = _prepare_gedmd_weights(weights, data)
    sqrt_weights = None if weights is None else np.sqrt(np.concatenate(weights, axis=0))

    # Evaluate the basis:
    PsiX = np.concatenate([basis(t) for t in data], axis=0)
    weighted_PsiX = _apply_sample_weights(PsiX, sqrt_weights)

    PsiX_grad = np.concatenate([basis.gradient(t) for t in data], axis=0)
    weighted_PsiX_grad = _apply_sample_weights(PsiX_grad, sqrt_weights)

    # Contract with drift and diffusion to obtain generator approximation:
    if isinstance(diffusion, float):
        A = -0.5 * diffusion * np.tensordot(weighted_PsiX_grad, weighted_PsiX_grad.conj(), axes=[(0, 2), (0, 2)])
    elif isinstance(diffusion, list):
        diffusion = np.concatenate(diffusion, axis=0)
        weighted_A_aux = _apply_sample_weights(
            0.5 * np.einsum("gij, gjk -> gik", PsiX_grad, diffusion),
            sqrt_weights,
        )
        A = -np.tensordot(weighted_A_aux, weighted_PsiX_grad.conj(), axes=[(0, 2), (0, 2)])
    else:
        raise ValueError("The diffusion term is not a float or a list of ndarray.")

    return weighted_PsiX, A
