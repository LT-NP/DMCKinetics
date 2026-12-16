from py_molkin.models.basis_sets import BasisSet
from py_molkin.util.validation import _is_integer


class BaseKineticModel:
    """
    Shared interface and utilities for kinetic-model variants.

    Subclasses are responsible for implementing ``fit`` and for setting
    the needed matrices (e.g. ``whitening_matrix``) during fitting.
    """

    def __init__(self, basis, model_type=None, reversible=False):
        if not isinstance(basis, BasisSet):
            raise TypeError("Basis must be an instance of BasisSet.")
        self.basis = basis
        if model_type not in ("generator", "operator", "bilinear"):
            raise ValueError("Model type must be 'generator', 'operator', or 'bilinear'.")
        self.model_type = model_type
        self.reversible = reversible
        self.koopman_matrix = None
        self._whitening_matrix = None
        self.eigvals = None
        self.eigvecs = None

    def eigendecomposition(self):
        """ """
        pass

    def timescales(self, dt=1.0):
        """
        Compute implied timescales from the model eigenvalues.

        Parameters
        ----------
        dt : float, optional
            Sampling time step of the original data. Default is ``1.0``.

        Returns
        -------
        timescales : ndarray

        """
        pass

    def eigenfunctions(self, data, modes=None):
        r"""
        Evaluate Koopman eigenfunctions at given data points.

        Eigenvectors of ``koopman_matrix`` are expressed in the reduced,
        whitened basis. This method transforms their coefficients back to the
        original feature space and evaluates

        .. math::

            \varphi_i(x) = \overline{\psi(x)} W v_i,

        where :math:`\psi` is the model basis, :math:`W` is the whitening
        matrix, and :math:`v_i` is a Koopman eigenvector.

        Note:  A single integer selects one mode but preserves the (m, 1) shape.

        Parameters
        ----------
        data : array-like
            States at which to evaluate the eigenfunctions;
            data is expected to have shape ``(m, d)`` but (m,) is valid for a single-dimensional input.
        modes : int or one-dimensional sequence of int, optional
            Eigenfunction indices to evaluate.If omitted, all modes
            are evaluated.

        Returns
        -------
        ndarray of shape (m, n_modes)
            Eigenfunction values. The columns follow the order requested in
            ``modes``.

        Notes
        -----
        Eigenfunctions are defined only up to multiplication by a nonzero
        scalar. Consequently, separate valid fits may return eigenfunctions
        with different scales or signs; complex eigenfunctions may also differ
        by an arbitrary complex phase.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        TypeError
            If ``modes`` is not an integer or a collection of integers.
        ValueError
            If ``modes`` is empty or contains an index outside the available
            range.
        """
        if self.koopman_matrix is None:
            raise RuntimeError("The model must be fitted before evaluating eigenfunctions.")

        if self.eigvecs is None:
            self.eigendecomposition()

        if modes is None:
            selected_eigvecs = self.eigvecs
        else:
            modes = self._validate_eigenfunction_modes(modes, self.eigvecs.shape[1])
            selected_eigvecs = self.eigvecs[:, modes]

        # original_basis_coefficients = self.whitening_matrix @ selected_eigvecs

        return self.basis(data).conj() @ selected_eigvecs

    @staticmethod
    def _validate_eigenfunction_modes(modes, n_modes):
        """Validate requested eigenfunction modes."""
        if _is_integer(modes):
            modes = [modes]
        else:
            try:
                n_selected = len(modes)
            except TypeError as exc:
                raise TypeError("modes must be an integer or a collection of integers.") from exc

            if n_selected == 0:
                raise ValueError("modes must select at least one eigenfunction.")
            if not all(_is_integer(mode) for mode in modes):
                raise TypeError("modes must be an integer or a collection of integers.")

        if any(mode < 0 or mode >= n_modes for mode in modes):
            raise ValueError(f"modes must contain indices between 0 and {n_modes - 1}.")

        return modes

    def _clear_eigendecomposition(self):
        """Clear previously computed eigenvalues and eigenvectors.."""
        self.eigvals = None
        self.eigvecs = None

    @property
    def whitening_matrix(self):
        """Return whitening matrix, raising when unavailable."""
        if self._whitening_matrix is None:
            raise RuntimeError("whitening_matrix is None. Fit the model first or set whitening_matrix explicitly.")
        return self._whitening_matrix

    @whitening_matrix.setter
    def whitening_matrix(self, value):
        self._whitening_matrix = value
