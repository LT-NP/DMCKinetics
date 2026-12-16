from typing import Any

import numpy as np

from py_molkin.models.basis_sets import BasisSet
from py_molkin.util.validation import _validate_integer


class PolynomialBasis(BasisSet):
    """
    Polynomial basis functions up to a specified degree.

    Currently only the degree-0 case is implemented. It contains one constant
    feature and has zero gradient, Hessian, and Laplacian. Higher-degree
    monomials are the intended next step.

    Parameters
    ----------
    d : int
        State dimension.
    degree : int, default=0
        Maximum polynomial degree. Currently only ``degree=0`` is supported.
    constant_value : float, default=1.0
        Value of the constant feature.
    autodiff : bool, default=False
        Request the JAX backend for automatic differentiation if installed.
    dtype : data-type, default=np.float64
        Floating-point dtype used for inputs and outputs.
    """

    def __init__(
        self,
        *,
        d: int,
        degree: int = 0,
        constant_value: float = 1.0,
        autodiff: bool = False,
        dtype=np.float64,
    ):
        degree = _validate_integer(degree, name="degree")
        if degree != 0:
            raise NotImplementedError("PolynomialBasis currently supports only degree=0.")

        super().__init__(
            autodiff=autodiff,
            dtype=dtype,
            d=d,
            degree=degree,
            constant_value=float(constant_value),
        )
        self.degree = degree
        self.constant_value = float(constant_value)
        self._set_basis_shape(d=d, n=1)

    def _evaluate(self, x: Any) -> Any:
        x_arr = self._format_input(x, expected_dim=self.d)
        return self._xp.full((*x_arr.shape[:-1], 1), self.constant_value, dtype=self._dtype)

    def _gradient(self, x: Any) -> Any:
        x_arr = self._format_input(x, expected_dim=self.d)
        return self._xp.zeros((*x_arr.shape[:-1], 1, self.d), dtype=self._dtype)

    def _hessian(self, x: Any) -> Any:
        x_arr = self._format_input(x, expected_dim=self.d)
        return self._xp.zeros((*x_arr.shape[:-1], 1, self.d, self.d), dtype=self._dtype)

    def _laplacian(self, x: Any) -> Any:
        x_arr = self._format_input(x, expected_dim=self.d)
        return self._xp.zeros((*x_arr.shape[:-1], 1), dtype=self._dtype)
