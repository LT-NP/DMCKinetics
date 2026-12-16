from __future__ import annotations

from typing import Sequence, Union

import numpy as np
from scipy.linalg import eig, eigh, expm

from py_molkin.algorithms.edmd import DEFAULT_TICA_BATCH_SIZE, edmd
from py_molkin.algorithms.gedmd import DEFAULT_GEDMD_BATCH_SIZE, gedmd
from py_molkin.models.kinetic_model.base_kinetic_model import BaseKineticModel
from py_molkin.util import pcca
from py_molkin.util.data_processing import (
    _standardize_diffusion,
    _validate_data_blocks,
    _validate_lag,
)
from py_molkin.util.validation import _is_integer, _validate_integer

Array = np.ndarray
Data = Union[Array, Sequence[Array]]
Drift = Union[Array, Sequence[Array], None]
Diffusion = Union[float, Array, Sequence[Array]]


class KoopmanOperatorModel(BaseKineticModel):
    """
    Discrete-time Koopman operator model (EDMD).
    """

    def __init__(
        self,
        basis,
        *,
        reversible: bool = False,
        lag: int = 1,
    ):
        super().__init__(basis, model_type="operator", reversible=reversible)
        self.lag = _validate_lag(lag)

    def fit(
        self,
        data: Data,
        lagged_data: Data = None,
        lag: int | None = None,
        tol: float = 1e-6,
        weights=None,
        batch_size: int | None = DEFAULT_TICA_BATCH_SIZE,
    ):
        """
        Fit a Koopman operator using EDMD.

        Parameters
        ----------
        data : ndarray or sequence of ndarray
            One data array ``(m, d)`` or a list of data arrays with matching
            state dimension ``d``.
        lagged_data : ndarray or sequence of ndarray
            One time-shifted data array ``(m, d)`` or a list of data arrays with matching
            state dimension ``d``.
        lag : int, optional
            Positive lag (index shift) used to build EDMD data pairs.
            If omitted, the model's configured lag is used.
        tol : float, default=1e-6
            Relative truncation threshold for whitening/SVD.
        weights : ndarray or sequence of ndarray, optional
            Nonnegative weights used when estimating the EDMD matrices. Weights may
            be provided either for every data point or for every lagged data pair.
            When one weight is provided per data point, the weight associated with
            the first point of each pair is used. For multiple data arrays, provide
            a matching sequence of weight arrays.
        batch_size : int or None, optional
            Number of lifted lagged sample pairs processed at once while assembling
            the EDMD/TICA matrices. If omitted, ``DEFAULT_TICA_BATCH_SIZE`` is
            used. If ``None``, all lifted lagged sample pairs are processed as one batch.

        Returns
        -------
        KoopmanOperatorModel
            Fitted model instance.
        """
        if lagged_data is None:
            data_points = _validate_data_blocks(data, state_dim=self.basis.d)
            lagged_data_points = None
        else:
            data_points = _validate_data_blocks(data, state_dim=self.basis.d)
            lagged_data_points = _validate_data_blocks(lagged_data, state_dim=self.basis.d)
        fit_lag = self.lag if lag is None else _validate_lag(lag)
        tol = float(tol)

        koopman_matrix, whitening_matrix = edmd(
            self.basis,
            data_points,
            lagged_data=lagged_data_points,
            lag=fit_lag,
            tol=tol,
            reversible=self.reversible,
            weights=weights,
            batch_size=batch_size,
        )
        self.koopman_matrix = koopman_matrix
        self.whitening_matrix = whitening_matrix
        self._clear_eigendecomposition()
        self.lag = fit_lag

        return self


    def eigendecomposition(self, skip_trivial=False):
        """
        Compute eigendecomposition of the fitted Koopman/generator matrix.

        The method stores ``eigvals`` and ``eigvecs`` on the instance. For
        reversible models a symmetric solver is used; otherwise a general
        eigensolver is applied. Eigenpairs are sorted by magnitude for
        Koopman models and by real part for generator models.

        Raises
        ------
        ValueError
            If the model has not been fitted yet (no operator available).
        """
        if self.koopman_matrix is None:
            raise ValueError("Kinetic model must be fitted before eigendecomposition.")

        # Solve the appropriate eigenvalue problem:
        if self.reversible:
            eigvals, eigvecs = eigh(self.koopman_matrix)
        else:
            eigvals, eigvecs = eig(self.koopman_matrix)

        # Sort eigenvalues and eigenvectors by magnitude of eigenvalues:
        ind = np.argsort(np.abs(eigvals))[::-1]
        self.eigvals = eigvals[ind]
        self.eigvecs = self.whitening_matrix @ eigvecs[:, ind]

        if skip_trivial:
            return self.eigvals[1:], self.eigvecs[:, 1:]
        
        return self.eigvals, self.eigvecs

    def timescales(self, dt=1.0, skip_trivial=False):
        r"""
        Compute implied timescales from the model eigenvalues.

        Parameters
        ----------
        dt : float, optional
            Sampling time step of the original data. Default is ``1.0``.

        Returns
        -------
        timescales : ndarray
            If the instance represents a generator model, the timescales are
            computed as :math:`\tau_i = -1 / \mathrm{Re}(\lambda_i)`, where
            :math:`\lambda_i` are generator eigenvalues. For Koopman models
            the implied timescales are computed as
            :math:`\tau_i = -\ell\,\Delta t / \log|\mu_i|`, where
            :math:`\mu_i` are Koopman eigenvalues and :math:`\ell` is the
            lag time.
        """

        if self.eigvals is None:
            _, _ = self.eigendecomposition()

        if skip_trivial:
            return -self.lag * dt / np.log(np.abs(self.eigvals[1:]))
        return -self.lag * dt / np.log(np.abs(self.eigvals))

    def pcca(self, data, n_clusters):
        """
        PCCA+ spectral clustering method using the inner simplex algorithm.

        Parameters
        ----------
        data : ndarray or sequence of ndarray
            One data array ``(m, d)`` or a list of data arrays with matching
            state dimension ``d``.
        n_clusters : int
            Number of clusters to group to.


        Returns
        -------
        chi : ndarray `(m, n)` or list of ndarray `(m_i, n)`
            A matrix or a list of matrices containing the probability or
            membership of each state to be assigned to each cluster.
            The rows sum to 1.

        rot_mat : ndarray `(n, n)`
            A rotation matrix that rotates the dominant eigenvectors to
            yield the PCCA memberships.
        """
        # Verify input data and convert to a list of arrays
        data_points = _validate_data_blocks(data, state_dim=self.basis.d)

        # Verify that n_clusters is a positive integer
        n_clusters = _validate_integer(n_clusters, name="n_clusters", minimum=1)

        # Verify that the model has been fitted and eigendecomposition has been performed:
        if self.eigvals is None:
            _, _ = self.eigendecomposition()

        # evaluate basis functions and concatenate into a single array
        eigenfunctions = [self.eigenfunctions(points, modes=np.arange(n_clusters))
                                  for points in data_points]
        W_data = np.concatenate(eigenfunctions, axis=0)

        # Project onto eigenvectors and make first eigenvector constant:
        W_data[:, 0] = np.mean(W_data[:, 0])

        # Compute PCCA memberships and rotation matrix:
        chi, pcca_transform = pcca(W_data, n_clusters)

        if len(data_points) == 1:
            return chi, pcca_transform
        else:
            # Recast chi into a list of arrays corresponding to the original data blocks:
            traj_lengths = [len(t) for t in data_points]
            split_indices = np.cumsum(traj_lengths)[:-1]
            chi_list = np.split(chi, split_indices, axis=0)

            return chi_list, pcca_transform



class KoopmanGeneratorModel(BaseKineticModel):
    """
    Continuous-time Koopman generator model (gEDMD).
    """

    def __init__(
        self,
        basis,
        *,
        reversible: bool = False,
    ):
        super().__init__(basis, model_type="generator", reversible=reversible)

    def fit(
        self,
        data: Data,
        drift: Drift = None,
        diffusion: Diffusion = 1.0,
        tol: float = 1e-6,
        weights=None,
        batch_size: int | None = DEFAULT_GEDMD_BATCH_SIZE,
    ):
        """
        Fit a Koopman generator using gEDMD.

        Parameters
        ----------
        data : ndarray or sequence of ndarray
            One data array ``(m, d)`` or a list of data arrays with matching
            state dimension ``d``.
        drift : ndarray or sequence of ndarray, optional
            Drift values aligned with ``data`` (shape ``(m_i, d)`` per
            data block). Ignored for reversible fits. If omitted for
            non-reversible fits, zeros are used.
        diffusion : float or sequence of ndarray, optional
            Scalar isotropic diffusion or anisotropic diffusion tensors with
            shape ``(m_i, d, d)`` per data block.
        tol : float, default=1e-6
            Relative truncation threshold for whitening/SVD.
        weights : ndarray or sequence of ndarray, optional
            Nonnegative gEDMD sample weights aligned with ``data``.
        batch_size : int or None, optional
            Number of samples processed at once while assembling the gEDMD
            matrices. If omitted, ``DEFAULT_GEDMD_BATCH_SIZE`` is used. If
            ``None``, all samples in each data block are processed as one batch.

        Returns
        -------
        KoopmanGeneratorModel
            Fitted model instance.
        """
        data_points = _validate_data_blocks(data, state_dim=self.basis.d)
        diffusion_values = _standardize_diffusion(diffusion, data_points)
        tol = float(tol)

        koopman_matrix, whitening_matrix = gedmd(
            self.basis,
            data_points,
            drift=drift,
            diffusion=diffusion_values,
            tol=tol,
            reversible=self.reversible,
            weights=weights,
            batch_size=batch_size,
        )

        self.koopman_matrix = koopman_matrix
        self.whitening_matrix = whitening_matrix
        self._clear_eigendecomposition()
        return self


    def eigendecomposition(self, skip_trivial=False):
        """
        Compute eigendecomposition of the fitted Koopman/generator matrix.

        The method stores ``eigvals`` and ``eigvecs`` on the instance. For
        reversible models a symmetric solver is used; otherwise a general
        eigensolver is applied. Eigenpairs are sorted by magnitude for
        Koopman models and by real part for generator models.

        Raises
        ------
        ValueError
            If the model has not been fitted yet (no operator available).
        """
        if self.koopman_matrix is None:
            raise ValueError("Kinetic model must be fitted before eigendecomposition.")

        # Solve the appropriate eigenvalue problem:
        if self.reversible:
            eigvals, eigvecs = eigh(self.koopman_matrix)
        else:
            eigvals, eigvecs = eig(self.koopman_matrix)

        # Sort eigenvalues and eigenvectors by real part of eigenvalues:
        ind = np.argsort(np.real(eigvals))[::-1]
        self.eigvals = eigvals[ind]
        self.eigvecs = self.whitening_matrix @ eigvecs[:, ind]

        if skip_trivial:
            return self.eigvals[1:], self.eigvecs[:, 1:]
        return self.eigvals, self.eigvecs 

    def timescales(self, skip_trivial=False):
        r"""
        Compute implied timescales from the model eigenvalues.

        Returns
        -------
        timescales : ndarray
            If the instance represents a generator model, the timescales are
            computed as :math:`\tau_i = -1 / \mathrm{Re}(\lambda_i)`, where
            :math:`\lambda_i` are generator eigenvalues. For Koopman models
            the implied timescales are computed as
            :math:`\tau_i = -\ell\,\Delta t / \log|\mu_i|`, where
            :math:`\mu_i` are Koopman eigenvalues and :math:`\ell` is the
            lag time.
        """

        if self.eigvals is None:
            _, _ = self.eigendecomposition()

        # Exclude the first eigenvalue as it should be zero for the generator
        timescales = -1 / np.real(self.eigvals[1:])
        return timescales


    def pcca(self, data, n_clusters):
        """
        PCCA+ spectral clustering method using the inner simplex algorithm.

        Parameters
        ----------
        data : ndarray or sequence of ndarray
            One data array ``(m, d)`` or a list of data arrays with matching
            state dimension ``d``.
        n_clusters : int
            Number of clusters to group to.


        Returns
        -------
        chi : ndarray `(m, n)` or list of ndarray `(m_i, n)`
            A matrix or a list of matrices containing the probability or
            membership of each state to be assigned to each cluster.
            The rows sum to 1.

        rot_mat : ndarray `(n, n)`
            A rotation matrix that rotates the dominant eigenvectors to
            yield the PCCA memberships.
        """
        # Verify input data and convert to a list of arrays
        data_points = _validate_data_blocks(data, state_dim=self.basis.d)
        # Verify that n_clusters is a positive integer
        n_clusters = _validate_integer(n_clusters, name="n_clusters", minimum=1)
        # Verify that the model has been fitted and eigendecomposition has been performed:
        if self.eigvals is None:
            _, _ = self.eigendecomposition()

        # evaluate basis functions and concatenate into a single array
        eigenfunctions = [self.eigenfunctions(points, modes=np.arange(n_clusters))
                          for points in data_points]
                          
        W_data = np.concatenate(eigenfunctions, axis=0)

        # Project onto eigenvectors and make first eigenvector constant:
        W_data[:, 0] = np.mean(W_data[:, 0])
        
        # Compute PCCA memberships and rotation matrix:
        chi, pcca_transform = pcca(W_data, n_clusters)

        if len(data_points) == 1:
            return chi, pcca_transform
        else:
            # Recast chi into a list of arrays corresponding to the original data blocks:
            traj_lengths = [len(t) for t in data_points]
            split_indices = np.cumsum(traj_lengths)[:-1]
            chi_list = np.split(chi, split_indices, axis=0)

            return chi_list, pcca_transform

    def prediction(self, x0: np.ndarray, dt: float, steps: int, observable: np.ndarray):
        r"""
        Predict expectation of observables forward in time under the Koopman generator.


        Given an initial condition x0, the approximation of continuous time dependent expection of observables

        is determined by the solution of the linear ODE:

            \frac{d}{dt}z(t) = A @ z(t) with z0_red

        which has an anlytical form

           E[f(x(t)) | x0] = observable @ exp(A * t) @ z0_red

        for t = dt, 2*dt, ..., steps*dt, where A is the fitted generator matrix
        and z0_red is the reduced-basis embedding of x0.

        The matrix exponential is computed once for the single step exp(A * dt)
        and then applied iteratively:  z(k+1) = exp(A*dt) @ z(k).

        Parameters
        ----------
        x0: ndarray, shape (d,) or (1, d) or (n_ic, d)
            One or more initial states.
            A single state can be passed as a flat array of shape (d,) or a row vector (1, d).
        dt: float
            Positive time step between prediction points.
        steps: int
                Number of steps to predict forward. Must be a positive integer.
                Output contains steps+1 columns: t=0, dt, 2*dt, ..., steps*dt.
        observable: ndarray, shape (n_observables, r)
                    Observable coefficients in the reduced basis. Each row defines
                    one observable as a linear combination of reduced basis functions.

        Returns
        -------
        expectations: ndarray, shape (n_ic, n_observables, steps+1)
                    Predicted observable expectations at each time point for each
                    initial condition.
                    For a single initial condition the leading dimension is 1.


        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        ValueError
            If dt <= 0, steps is not a positive integer, or observable has
            incompatible shape.

        """

        if not hasattr(self, "koopman_matrix"):
            raise RuntimeError("Model must be fitted before calling prediction().")

        # dt must be strictly positive
        if not isinstance(dt, (int, float)) or dt <= 0:
            raise ValueError(f"dt must be a strictly positive number, got {dt!r}")

        # Guard: steps must be a positive integer
        if not _is_integer(steps):
            raise ValueError(f"steps must be a positive integer, got {type(steps).__name__!r}")
        if int(steps) < 1:
            raise ValueError(f"steps must be a positive integer, got {steps!r}")
        steps = int(steps)

        # ------------------------------------------------------------------
        # Basis evaluation: lift x0 into the full feature space
        # ------------------------------------------------------------------
        x0 = np.atleast_2d(x0)  # (d,) -> (1, d),  (n_ic, d) stays as-is
        n_ic = x0.shape[0]

        # ------------------------------------------------------------------
        # Basis evaluation: lift all initial conditions at once
        # basis(x0) must return shape (n_ic, n_basis)
        # ------------------------------------------------------------------

        z0 = self.basis(x0)  # shape (n_ic, n_basis)

        if z0.ndim != 2:
            raise ValueError("basis(x) must return a 2D array (n_ic, n_basis)")

        # ------------------------------------------------------------------
        # Project into reduced basis via whitening matrix
        # whitening_matrix: (n_basis, r),
        #
        # z0 @ W  gives (n_ic, r) — one reduced vector per initial condition.
        #
        # ------------------------------------------------------------------
        z0_red = z0 @ self.whitening_matrix.conj()  # (n_ic, r)
        r = z0_red.shape[1]

        # -------------------------------------------------
        # Observable matrix validation
        # -------------------------------------------------

        is_complex = getattr(self.basis, "_complex_valued", False)
        dtype = complex if is_complex else float

        observable = np.asarray(observable, dtype=dtype)

        if observable.ndim != 2 or observable.shape[1] != r:
            raise ValueError(f"observable must have shape (n_observables, {r}), got {observable.shape}")

        # ------------------------------------------------------------------
        # Time integration via iterative matrix exponential
        #
        # Compute the one-step propagator  P = exp(A * dt)  once,
        # then iterate:  z(k+1) = P @ z(k)
        # ------------------------------------------------------------------
        P = expm(self.koopman_matrix * dt)  # one-step propagator, shape (r, r)

        # Pre-allocate trajectory array and fill column by column

        ztraj = np.empty((n_ic, r, steps + 1), dtype=dtype)

        ztraj[:, :, 0] = z0_red
        for k in range(1, steps + 1):
            # P @ z for all initial conditions simultaneously: (r,r) @ (r, n_ic)

            ztraj[:, :, k] = (P @ ztraj[:, :, k - 1].T).T

        # ------------------------------------------------------------------
        # Project onto observables.
        # observable: (n_obs, r),  ztraj: (n_ic, r, steps+1)
        # einsum: for each ic, compute (n_obs, r) @ (r, steps+1)
        # result: (n_ic, n_obs, steps+1)
        # ------------------------------------------------------------------
        expectations = np.einsum("or, irt -> iot", observable, ztraj)
        # Trim first dimension if only one initial condition was provided
        if n_ic == 1:
            expectations = expectations[0, :, :]

        return expectations
