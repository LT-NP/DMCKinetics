import numpy as np
from scipy.linalg import (
    eig,
    eigh,
)
from sklearn.model_selection import train_test_split

from py_molkin.algorithms.edmd import tica
from py_molkin.algorithms.gedmd import _gedmd_matrices, gedmd
from py_molkin.models.basis_sets.basis_sets import BasisSet
from py_molkin.util.data_processing import (
    _standardize_diffusion,
    _validate_data_blocks,
    _validate_lag,
    split_by_lag,
)
from py_molkin.util.validation import _validate_integer, _validate_real
from py_molkin.util.whitening import (
    whitening_transform_eig,
    whitening_transform_svd,
)


def _basis_check(bases):
    """
    Validate that all basis sets in a list have consistent input dimensions.

    Parameters
    ----------
    bases : list of BasisSet
        List of basis objects to validate.

    Returns
    -------
    list of BasisSets

    Raises
    ------
    ValueError
        If the list is empty or if any basis has a different input dimension than the others.
    """

    # Standardize container type first so all downstream code can assume list semantics.
    if isinstance(bases, BasisSet):
        bases = [bases]
    if not isinstance(bases, list):
        raise TypeError("bases must be a BasisSet or a list of BasisSet instances.")
    if len(bases) == 0:
        raise ValueError("At least one basis set must be provided.")

    if isinstance(bases[0], BasisSet):
        expected_dim = bases[0].d
    for i, basis in enumerate(bases):
        if not isinstance(basis, BasisSet):
            raise ValueError(f"bases[{i}] is not an instance of BasisSet.")
        if basis.d != expected_dim:
            raise ValueError(f"Basis set {i} has input dimension {basis.d}, expected {expected_dim}.")

    return bases


class ModelValidation:
    """ Class for validating Koopman generator and operator models using VAMP scores.
    This class provides methods for cross-validation of generator and operator models
      based on pre-selected basis sets and data.
    """

    def __init__(
        self,
        model_type,
        bases,
        data,
        n_eigvals,
        n_tests,
        vamp_exponent=1,
        fit_tol: float = 1e-6,
        ratio_train: float = 0.65,
        reversible: bool = True,
        **kwargs,
    ):
        self.model_type: str = str(model_type).lower()
        self.bases = _basis_check(bases)
        self.n_eigvals: int = n_eigvals
        self.n_tests: int = n_tests
        self.data = _validate_data_blocks(data, state_dim=self.bases[0].d)
        self.vamp_exponent: int = vamp_exponent
        self.reversible: bool = reversible
        self.fit_tol: float = fit_tol
        self.ratio_train = _validate_real(
            ratio_train,
            name="ratio_train",
            minimum=0.0,
            maximum=1.0,
            strict_minimum=True,
            strict_maximum=True,
        )

        for key, value in kwargs.items():
            if key in ("lagged_data", "lag", "diffusion"):
                setattr(self, key, value)

        if self.model_type not in ("generator", "operator"):
            raise ValueError("Model type must be 'generator' or 'operator'.")

    @property
    def vamp_exponent(self):
        return self._vamp_exponent

    @vamp_exponent.setter
    def vamp_exponent(self, value):
        self._vamp_exponent = _validate_integer(value, name="vamp_exponent", minimum=1)

    def cv(self):
        """Main method for cross-validation.
        Computes VAMP scores for either generator or operator models based on the specified model type.
        Returns:
        -------
        scores, ndarray ``(2, n_bases, n_tests)``
            VAMP scores for training and validation sets across all bases and tests.:
        """
        if self.model_type == "generator":
            scores = self.cv_generator()
        else:
            scores = self.cv_operator()
        return scores

    def cv_generator(self):
        """Compute VAMP-score for pre-selected basis sets for the Koopman generator. This function is intended for
        hyper-parameter tuning.

        Returns:
        -------
        vamp, ndarray ``(2, n_bases, n_tests)``
            VAMP scores for training and validation sets across all bases and tests.:
        """
        if not self.reversible:
            raise NotImplementedError("Non-reversible VAMP score is not implemented yet.")

        if not hasattr(self, "diffusion") or self.diffusion is None:
            self.diffusion = 1.0

        diffusion_values = _standardize_diffusion(self.diffusion, self.data)

        scores = np.zeros((2, len(self.bases), self.n_tests))
        for basis_counter, basis in enumerate(self.bases):
            for test_counter in range(self.n_tests):
                X = np.concatenate([t for t in self.data], axis=0)

                if isinstance(diffusion_values, list):
                    X_train, X_val, diffusion_values_train, diffusion_values_val = train_test_split(
                        X, diffusion_values, train_size=self.ratio_train
                    )
                else:
                    X_train, X_val = train_test_split(X, train_size=self.ratio_train)
                    diffusion_values_train = diffusion_values
                    diffusion_values_val = diffusion_values

                generator_matrix, whitening_matrix = gedmd(
                    basis,
                    X_train,
                    diffusion=diffusion_values_train,
                    tol=self.fit_tol,
                    reversible=True,
                )
                eigvals, eigvecs = eigh(generator_matrix)

                # Sort eigenvalues and eigenvectors by real part of eigenvalues in descending order:
                ind = np.argsort(np.real(eigvals))[::-1]
                eigvals = eigvals[ind]
                eigvecs = eigvecs[:, ind]

                transformation_to_eigvec_space = whitening_matrix @ eigvecs[:, : self.n_eigvals]

                # Vamp score for the training dataset:
                scores[0, basis_counter, test_counter] = np.sum(
                    np.abs(np.real(eigvals[: self.n_eigvals])) ** self.vamp_exponent
                )

                PsiX, A = _gedmd_matrices(basis, X_val, diffusion_values_val)

                PsiX = PsiX @ transformation_to_eigvec_space

                # Compute whitening transformation:
                L = whitening_transform_svd(PsiX, self.fit_tol, return_svd=False, complex_valued=basis._complex_valued)
                L = transformation_to_eigvec_space @ L

                # Compute reduced matrix:
                if basis._complex_valued:
                    generator_matrix = L.conj().T @ A @ L
                else:
                    generator_matrix = L.T @ A @ L

                eigvals, eigvecs = eigh(generator_matrix)

                # Sort eigenvalues and eigenvectors by real part of eigenvalues in descending order:
                ind = np.argsort(np.real(eigvals))[::-1]
                eigvals = eigvals[ind]

                # Vamp score for the validation dataset:
                scores[1, basis_counter, test_counter] = np.sum(
                    np.abs(np.real(eigvals[: self.n_eigvals])) ** self.vamp_exponent
                )

        return scores

    def cv_operator(self):
        """Compute VAMP-score for pre-selected basis sets for the Koopman operator. This function is intended for
        hyper-parameter tuning.

        Returns:
        -------
        vamp, ndarray ``(2, n_bases, n_tests)``
            VAMP scores for training and validation sets across all bases and tests.:
        """

        scores = np.zeros((2, len(self.bases), self.n_tests))

        if hasattr(self, "lagged_data"):
            self.lagged_data = _validate_data_blocks(self.lagged_data, state_dim=self.bases[0].d)
        else:
            if hasattr(self, "lag"):
                self.lag = _validate_lag(self.lag)
            else:
                self.lag = 1

        for basis_counter, basis in enumerate(self.bases):
            if not hasattr(self, "lagged_data"):
                lifted_data = [basis(t) for t in self.data]
                PsiX, PsiY = split_by_lag(lifted_data, self.lag)
            else:
                PsiX = np.vstack([basis(t) for t in self.data])
                PsiY = np.vstack([basis(t) for t in self.lagged_data])

            for test_counter in range(self.n_tests):
                PsiX_train, PsiX_test, PsiY_train, PsiY_test = train_test_split(PsiX, PsiY, train_size=self.ratio_train)
                m_test = PsiX_test.shape[0]

                K, whitening_transform = tica(PsiX_train, PsiY_train, tol=self.fit_tol, reversible=self.reversible)
                if self.reversible:
                    eigvals, evecs_reduced = eigh(K)
                else:
                    eigvals, evecs_reduced = eig(K)

                # Sort eigenvalues and eigenvectors by real part of eigenvalues in descending order:
                ind = np.argsort(np.real(eigvals))[::-1]
                eigvals = eigvals[ind]
                evecs_reduced = evecs_reduced[:, ind]

                # Vamp score for the training dataset:
                train_vamp_values = np.abs(np.real(eigvals[: self.n_eigvals])) ** self.vamp_exponent
                scores[0, basis_counter, test_counter] = np.sum(train_vamp_values)

                # eigenvectors in the original basis
                transformation_to_eigvec_space = whitening_transform @ evecs_reduced[:, : self.n_eigvals]
                PsiX_test_eigen_proj = PsiX_test @ transformation_to_eigvec_space
                transformation_to_eigvec_space = whitening_transform @ evecs_reduced[:, : self.n_eigvals]
                PsiX_test_eigen_proj = PsiX_test @ transformation_to_eigvec_space

                if not self.reversible:
                    whitening_eigen_proj, usv = whitening_transform_svd(
                        PsiX_test_eigen_proj, tol=self.fit_tol, return_svd=True, complex_valued=basis._complex_valued
                    )
                    L0 = transformation_to_eigvec_space @ whitening_eigen_proj
                    R = usv[0].T @ PsiY_test @ L0
                    R = usv[0].T @ PsiY_test @ L0
                    eigvals, _ = eig(R)

                if self.reversible:
                    PsiY_test_eigen_proj = PsiY_test @ transformation_to_eigvec_space

                    C0 = (
                        PsiX_test_eigen_proj.T @ PsiX_test_eigen_proj + PsiY_test_eigen_proj.T @ PsiY_test_eigen_proj
                    ) / (2 * m_test)
                    whitening_eigen_proj = whitening_transform_eig(C0, tol=self.fit_tol)
                    L0 = transformation_to_eigvec_space @ whitening_eigen_proj

                    Ct_original_basis = (PsiX_test.T @ PsiY_test + PsiY_test.T @ PsiX_test) / (2 * PsiX_test.shape[0])
                    R = L0.T @ Ct_original_basis @ L0

                    eigvals, _ = eigh(R)

                # Vamp score for the validation dataset:
                scores[1, basis_counter, test_counter] = np.sum(np.abs(np.real(eigvals)) ** self.vamp_exponent)

        return scores
