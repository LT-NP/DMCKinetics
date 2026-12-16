from typing import List

import numpy as np

from py_molkin.models.kinetic_model.bilinear_kinetic_model import BilinearKineticModel
from py_molkin.models.kinetic_model.koopman_models import KoopmanGeneratorModel, KoopmanOperatorModel

Array = np.ndarray


class KineticModel:
    """
    Public entry point for kinetic-model construction.

    This factory returns a concrete model implementation according to ``model_type``.

    Parameters
    ----------
    basis : BasisSet
        Basis object used to lift input data.
    model_type : {"generator", "operator", "bilinear"}
        Model family to construct. No default is set.
    reversible : bool
        Whether reversible estimators/eigensolvers should be used for operator
        and generator models. Ignored for bilinear models.
    generator_matrices : list of ndarray, optional
        Generator matrices for bilinear models, ordered as
        ``[L_0, L_1, ..., L_m]``.
    whitening_matrix : ndarray, optional
        Whitening matrix for bilinear models, defined when fitting the generator models.

    Returns
    -------
    BaseKineticModel
        One of ``KoopmanGeneratorModel``, ``KoopmanOperatorModel``, or
        ``BilinearKineticModel``.
    """

    def __new__(
        cls,
        basis,
        model_type: str = "",
        *,
        reversible: bool = False,
        generator_matrices: List[Array] = None,
        whitening_matrix: Array | None = None,
    ):
        model_type = str(model_type).lower()
        if model_type == "operator":
            return KoopmanOperatorModel(
                basis,
                reversible=reversible,
            )
        if model_type == "generator":
            return KoopmanGeneratorModel(
                basis,
                reversible=reversible,
            )
        if model_type == "bilinear":
            return BilinearKineticModel(
                basis,
                generator_matrices=generator_matrices,
                whitening_matrix=whitening_matrix,
            )
        raise ValueError("Model type must be 'operator', 'generator', or 'bilinear'.")
