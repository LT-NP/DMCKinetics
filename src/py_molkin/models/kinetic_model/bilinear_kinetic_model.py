from __future__ import annotations

from typing import Callable, List

import numpy as np
from scipy.sparse.linalg import expm_multiply

from py_molkin.models.kinetic_model.base_kinetic_model import BaseKineticModel

Array = np.ndarray


class BilinearKineticModel(BaseKineticModel):
    r"""
    Koopman generator model with control-affine structure.

    The model represents a fixed collection of fitted generators as

    .. math:: L(u) = L_0 + \sum_{i=1}^m u_i L_i

    where the first supplied generator is the baseline generator :math:`L_0`
    and each later generator is :math:`L_i := L_{e_i} - L_0`.
    """

    def __init__(
        self,
        basis,
        generator_matrices: List[Array] | None = None,
        whitening_matrix: Array | None = None,
    ):
        """
        Initialize the bilinear model from generator matrices.

        Parameters
        ----------
        basis : BasisSet
            Basis object used by the generator matrices.
        generator_matrices : list of ndarray or None
            Generator matrices ordered as ``[L_0, L_1, ..., L_m]``. All matrices must
            have the same square shape ``(r, r)``, where ``r`` is the dimension of
            the whitened basis and may be smaller than the number of basis functions ``n``.
            If None, the model is initialized without generator matrices and must be set later.
        whitening_matrix : ndarray, optional
            Whitening matrix defined when fitting the generator models, with shape
            ``(n, r)``. If not supplied and the generator matrices have full
            basis shape ``(n, n)``, the identity matrix is used so the full
            basis is evolved without whitening/truncation. Otherwise, the model
            keeps ``whitening_matrix`` unset until it is provided explicitly.

        Raises
        ------
        TypeError
            If ``generator_matrices`` is not a list or None.
        ValueError
            If fewer than two matrices are supplied, or if their shapes are not
            mutually compatible.
        """
        super().__init__(basis, model_type="bilinear")

        self._generator_matrices: List[Array] = []
        self._whitening_matrix_is_identity = False
        if whitening_matrix is not None:
            self.whitening_matrix = whitening_matrix
        self.generator_matrices = generator_matrices

    @property
    def L0(self) -> Array:
        if not self._generator_matrices:
            raise RuntimeError("No generator matrices are set.")
        return self._generator_matrices[0]

    @property
    def generator_matrices(self) -> List[Array]:
        return self._generator_matrices

    @generator_matrices.setter
    def generator_matrices(self, value: List[Array] | None):
        if value is None:
            self._generator_matrices = []
        else:
            matrices = self._check_generator_matrices(value)
            # If the whitening matrix is already set and not the identity, validate against it:
            if self._whitening_matrix is not None and not self._whitening_matrix_is_identity:
                reduced_dim = self._whitening_matrix.shape[1]
                expected_generator_shape = (reduced_dim, reduced_dim)
                if matrices[0].shape != expected_generator_shape:
                    raise ValueError("Generator matrix shapes must match the whitening matrix reduced dimension.")
            else:
                # If the whitening matrix is not set or is the identity:
                self._set_default_whitening_matrix_from_generators(matrices)
            self._generator_matrices = matrices

    @property
    def whitening_matrix(self):
        return super().whitening_matrix

    @whitening_matrix.setter
    def whitening_matrix(self, value: Array | None):
        if value is None:
            if self._generator_matrices:
                self._set_default_whitening_matrix_from_generators(self._generator_matrices)
            else:
                self._whitening_matrix = None
                self._whitening_matrix_is_identity = False
            return
        self._whitening_matrix = self._check_whitening_matrix(value)
        self._whitening_matrix_is_identity = False

    def _set_default_whitening_matrix_from_generators(self, generator_matrices: List[Array]) -> None:
        self._whitening_matrix = self._get_identity_whitening_matrix_or_none(generator_matrices)
        self._whitening_matrix_is_identity = self._whitening_matrix is not None

    def _get_identity_whitening_matrix_or_none(self, generator_matrices: List[Array]) -> Array | None:
        """
        Build an identity whitening matrix when generators already use the full basis.

        If the generators are reduced, or if the full basis dimension cannot be
        inferred, return None and let prediction require an explicit whitening matrix.

        Parameters
        ----------
        generator_matrices : list of ndarray
            Validated generator matrices.

        Returns
        -------
        ndarray, shape (n, n), or None
            An identity matrix of the appropriate dimension, or None when an
            identity whitening matrix cannot be inferred.
        """
        if self.basis.n is None:
            return None

        generator_dim = generator_matrices[0].shape[0]
        if generator_dim != self.basis.n:
            return None

        return np.eye(self.basis.n, dtype=np.result_type(float, *generator_matrices))

    def predict(self, x0: Array, dt: float, control_array: Array, observable: Callable | Array) -> Array:
        r"""
        Predict observable expectations under a supplied piecewise-constant control.

        The reduced lifted state is evolved according to

        .. math:: \dot z(t) = L(u(t)) z(t)

        with

        .. math:: L(u_k) = L_0 + \sum_{i=1}^m u_{k,i} L_i

        on each interval ``[k * dt, (k + 1) * dt)``.
        The control schedule determines the number of prediction steps: a control array
        with ``steps`` rows produces output at ``t = 0, dt, ..., steps * dt``.

        The parameter ``observable`` must be an array of coefficients in the reduced
        basis. Callable observables are not yet supported.

        Parameters
        ----------
        x0 : ndarray, shape (d,) or (1, d)
            Initial state.
        dt : float
            Positive time step between prediction points.
        control_array : ndarray
            Piecewise-constant controls. For one control input, shape ``(steps,)``
            or ``(steps, 1)`` is accepted. For multiple control inputs, use shape
            ``(steps, n_controls)``. A one-dimensional array of length
            ``n_controls`` is accepted as a single-step control vector.
        observable : ndarray, shape (n_observables, r) or (r,)
            Observable coefficients in the reduced basis.

        Returns
        -------
        expectations : ndarray, shape (n_observables, steps+1)
            Predicted observable expectations at each time point.

        Raises
        ------
        RuntimeError
            If generator matrices or the whitening matrix are not set.
        ValueError
            If ``dt``, ``control_array``, ``x0``, or ``observable`` has an
            incompatible shape or value.
        NotImplementedError
            If ``observable`` is callable.
        """
        if not self._generator_matrices:
            raise RuntimeError("No generator matrices are set.")
        if self._whitening_matrix is None:
            raise RuntimeError(
                "whitening_matrix is None. Set the whitening_matrix explicitly "
                "or use an identity matrix if no truncation/whitening is desired."
            )

        if not isinstance(dt, (int, float, np.integer, np.floating)) or dt <= 0:
            raise ValueError(f"dt must be a strictly positive number, got {dt!r}")
        dt = float(dt)

        if callable(observable):
            raise NotImplementedError("Callable observables must first be projected onto the reduced basis.")
        if not isinstance(observable, (np.ndarray, list, tuple)):
            raise ValueError(
                f"observable must be an array of coefficients in the reduced basis, got {type(observable)}."
            )

        controls = self._check_control_array(control_array)
        steps = controls.shape[0]

        z0_red = self._reduced_initial_state(x0)
        r = z0_red.shape[0]

        observable_matrix = np.asarray(observable)
        if observable_matrix.ndim == 1:
            observable_matrix = observable_matrix.reshape(1, -1)
        if observable_matrix.ndim != 2 or observable_matrix.shape[1] != r:
            raise ValueError(
                f"observable must have shape (n_observables, {r}) or ({r},), got {observable_matrix.shape}"
            )

        dtype = np.result_type(z0_red, observable_matrix, *self._generator_matrices)
        ztraj = np.empty((r, steps + 1), dtype=dtype)
        ztraj[:, 0] = z0_red

        controlled_generators = self._generator_matrices[1:]
        generator = np.empty_like(self.L0, dtype=dtype)

        for k, control_values in enumerate(controls, start=1):
            generator[...] = self.L0

            for control_value, control_generator in zip(control_values, controlled_generators):
                generator += control_value * control_generator

            ztraj[:, k] = expm_multiply(dt * generator, ztraj[:, k - 1])

        return observable_matrix @ ztraj

    def _reduced_initial_state(self, x0: Array) -> Array:
        """
        Lift one initial state using the chosen basis and project it into the
        reduced basis defined by the whitening matrix.

        Parameters
        ----------
        x0 : ndarray
            Initial state with shape ``(d,)`` or ``(1, d)``.

        Returns
        -------
        ndarray, shape (r,)
            Reduced-basis coordinates of the initial lifted state.
        """
        x0 = np.atleast_2d(x0)

        # Propagate one initial state at a time.
        if x0.shape[0] != 1:
            raise ValueError(f"x0 must contain exactly one initial state, got shape {x0.shape}.")

        z0 = np.asarray(self.basis(x0))
        if z0.ndim != 2 or z0.shape[0] != 1 or (self.basis.n is not None and z0.shape[1] != self.basis.n):
            raise ValueError(f"basis(x0) must return shape (1, {self.basis.n}), got {z0.shape}.")

        return self.whitening_matrix.conj().T @ z0.ravel()

    def _check_control_array(self, control_array: Array) -> Array:
        """
        Normalize and validate controls against the number of controlled generators.

        Returns
        -------
        ndarray, shape (steps, n_controls)
            Control schedule with one row per time interval.
        """
        n_controls = len(self._generator_matrices) - 1  # Each L_i for i > 0 corresponds to one control direction.
        controls = np.asarray(control_array, dtype=float)

        if controls.ndim == 0:
            if n_controls != 1:
                raise ValueError(f"control_array must have shape (steps, {n_controls}); got scalar.")
            controls = controls.reshape(
                1, 1
            )  # reshape scalar to a single-step control with a single control direction.

        elif controls.ndim == 1:
            # this case could be either a single-step multi-control vector or a multi-step single control vector.
            if n_controls == 1:
                controls = controls.reshape(-1, 1)  # single control direction, reshape to (steps, 1)
            elif controls.shape[0] == n_controls:
                controls = controls.reshape(1, n_controls)  # single step with multiple control directions
            else:
                raise ValueError(f"control_array must have shape (steps, {n_controls}), got {controls.shape}.")

        elif controls.ndim == 2:
            if controls.shape[1] != n_controls:
                raise ValueError(f"control_array must have shape (steps, {n_controls}), got {controls.shape}.")
        else:
            raise ValueError(f"control_array must be one or two-dimensional, got shape {controls.shape}.")

        if controls.shape[0] < 1:
            raise ValueError("control_array must contain at least one prediction step.")

        return controls

    def _check_whitening_matrix(self, whitening_matrix: Array) -> Array:
        """
        Validate the whitening matrix against the generator matrices.

        Parameters
        ----------
        whitening_matrix : ndarray
            Candidate whitening matrix.

        Returns
        -------
        ndarray or None
            Validated whitening matrix.

        Raises
        ------
        ValueError
            If the whitening matrix is not two-dimensional, its basis dimension is wrong,
            or its reduced dimension does not match the generator matrix shapes.
        """

        matrix = np.asarray(whitening_matrix)

        if len(matrix.shape) != 2:
            raise ValueError("Whitening matrix must have shape (n, r).")

        if self.basis.n is not None and matrix.shape[0] != self.basis.n:
            raise ValueError(f"Whitening matrix must have {self.basis.n} rows.")

        if self.basis.n is not None and matrix.shape[1] > self.basis.n:
            raise ValueError(
                "Whitening matrix reduced dimension r must be no larger than the number of basis functions n."
            )

        if self._generator_matrices:
            reduced_dim = matrix.shape[1]
            expected_generator_shape = (reduced_dim, reduced_dim)
            if self._generator_matrices[0].shape != expected_generator_shape:
                raise ValueError("Whitening matrix reduced dimension must match generator matrix shapes.")

        return matrix

    def _check_generator_matrices(self, generator_matrices: List[Array]) -> List[Array]:
        """
        Validate the full generator matrix sequence.

        Parameters
        ----------
        generator_matrices : List of ndarray
            Candidate generator matrices ordered as ``[L_0, L_1, ..., L_m]``.

        Returns
        -------
        list of ndarray
            Validated generator matrices as a concrete list.

        Raises
        ------
        TypeError
            If ``generator_matrices`` is not a list.
        ValueError
            If fewer than two matrices are supplied, if their shapes differ, or if
            their dimension is incompatible with the basis/whitening matrix.
        """

        if not isinstance(generator_matrices, list):
            raise TypeError("generator_matrices must be a list of arrays.")

        matrices = [np.asarray(matrix) for matrix in generator_matrices]
        if len(matrices) < 2:
            raise ValueError("generator_matrices must contain L_0 and at least one control generator matrix.")

        baseline_shape = matrices[0].shape
        if len(baseline_shape) != 2 or baseline_shape[0] != baseline_shape[1]:
            raise ValueError("Generator matrices must be square.")

        if self.basis.n is not None and baseline_shape[0] > self.basis.n:
            raise ValueError("Generator matrix dimension r must be no larger than the number of basis functions n.")

        for matrix in matrices[1:]:
            if matrix.shape != baseline_shape:
                raise ValueError("All generator matrices must have the same shape.")

        return matrices
