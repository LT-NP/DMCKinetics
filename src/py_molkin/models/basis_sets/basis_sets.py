import warnings
from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence

import numpy as np

from py_molkin.util.validation import _validate_integer


class BasisSet(ABC):
    r"""
    Abstract base class for basis sets.

    Subclasses implement their own basis functions through ``_evaluate`` and may
    provide manual derivative methods ``_gradient``, ``_hessian``, and
    ``_laplacian``.

    It supports automatic differentiation using JAX if available, and falls back to NumPy if not.

    Basis sets can be combined explicitly with ``basis_a + basis_b``.

    Parameters
    ----------
    autodiff : bool, default=False
        Request the JAX backend for automatic differentiation if installed.
    dtype : data-type, default=np.float64
        Floating-point dtype used for inputs and internal arrays.
    **params
        Basis-specific parameters stored on ``self.params`` and available as
        attributes.



    Attributes:
        params (dict): Dictionary of parameters for the basis set.
        autodiff_enabled (bool): True if JAX backend was requested and available.
        _xp: Active array module (NumPy or JAX NumPy).
        _jax: JAX module when autodiff is enabled, else ``None``.
        _complex_valued (bool): Whether basis evaluations are complex-valued.
        d (int): State dimension (must be set by subclasses).
        n (Optional[int]): Number of basis functions (set after inference if not provided).

    Notes
    -----

    We denote by ``d`` the input dimension, ``n`` the number of basis functions, and ``m`` the
    batch size.
    For an input batch ``x`` with shape ``(m, d)`` and ``n`` basis functions:

    * ``__call__(x)`` returns ``(m, n)``.
    * ``_gradient(x)`` returns ``(m, n, d)``.
    * ``_hessian(x)`` returns ``(m, n, d, d)``.
    * ``_laplacian(x)`` returns ``(m, n)``.

    ----
    """

    def __init__(
        self,
        *,
        autodiff: bool = False,
        dtype=np.float64,
        **params,
    ):
        self.params = params
        self.autodiff_enabled = autodiff
        self._complex_valued = False
        self._requested_dtype = self._normalize_dtype(dtype)
        if "n" not in self.__dict__:
            object.__setattr__(self, "n", None)
        if "d" not in self.__dict__:
            object.__setattr__(self, "d", None)

        # Lazy caches for JAX-jitted autodiff functions
        self._ad_gradient_fn = None
        self._ad_hessian_fn = None
        self._ad_laplacian_fn = None

        # Keep JAX 64-bit mode aligned with the requested floating dtype.
        self._initialize_backend(
            autodiff=autodiff,
            enable_x64=self._requested_dtype.itemsize > np.dtype(np.float32).itemsize,
        )

    def _initialize_backend(
        self,
        *,
        autodiff: bool,
        enable_x64: Optional[bool],
    ) -> None:
        """
        Central place to pick and configure the backend.
        Parameters:
        -----------
            autodiff: If True, use JAX backend for derivative-related computations.
            enable_x64: If using JAX, whether to enable 64-bit float/complex types.
                        Leave as None to keep JAX's current setting.
        """
        if autodiff:
            try:
                import jax  # type: ignore

                if enable_x64 is not None:
                    jax.config.update("jax_enable_x64", enable_x64)
                import jax.numpy as jnp  # type: ignore

                self._jax = jax
                self._xp = jnp
                self._set_backend_dtype()
                return
            except ModuleNotFoundError:
                warnings.warn(
                    "JAX not found; falling back to NumPy. Autodiff will be unavailable.",
                    RuntimeWarning,
                )
        # NumPy backend
        self._jax = None
        self._xp = np
        self._set_backend_dtype()

    def _normalize_dtype(self, dtype):
        # Only float32/float64 are accepted for input/state arrays.
        # Returns the resolved dtype object.
        dtype_obj = np.dtype(dtype)
        if dtype_obj.kind != "f" or dtype_obj.itemsize not in (4, 8):
            raise TypeError("dtype must be a 32-bit or 64-bit floating-point type.")
        return dtype_obj

    def _set_backend_dtype(self):
        # Ensures the backend uses the correct requested dtype.
        if self._requested_dtype.itemsize <= 4:
            self._dtype = self._xp.float32
        else:
            self._dtype = self._xp.float64

    @property
    def dtype(self):
        return self._requested_dtype

    # ------------------------
    # Input formatting utility
    # ------------------------

    def _get_state_dimension(self, d: int) -> int:
        """Validate the state dimension (d) and returns it."""
        return _validate_integer(d, name="State dimension", minimum=1)

    def _set_basis_dimension(self, own_n: int) -> None:
        """
        Set the public basis dimension from this basis.

        Subclasses should pass the number of basis functions they implement
        directly.
        """
        own_n = _validate_integer(own_n, name="Number of basis functions", minimum=1)
        self._own_n = own_n
        self.n = own_n

    def _set_basis_shape(self, *, d: int, n: int) -> None:
        """Set state and public basis dimensions."""
        self.d = self._get_state_dimension(d)
        self._set_basis_dimension(n)

    def _infer_basis_dimension(self) -> None:
        """
        Infer basis set dimension (n) by evaluating `_evaluate` on a single sample.

        Subclasses must set the state dimension `d` before calling this method.
        """
        d = self.d
        if d is None:
            raise ValueError("State dimension 'd' must be set before inferring basis dimension.")
        try:
            d = self._get_state_dimension(d)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "State dimension 'd' must be a positive integer before inferring basis dimension."
            ) from exc
        x_sample = self._xp.zeros((1, d), dtype=self._dtype)
        y_sample = self._xp.asarray(self._evaluate(x_sample))
        if y_sample.ndim != 2:
            raise ValueError(f"{self.__class__.__name__}._evaluate must return shape (m, n); got {y_sample.shape}.")

        self._set_basis_dimension(y_sample.shape[1])

    def _format_input(self, x: Any, *, expected_dim: int, dtype=None):
        """
        Normalize input to shape (m, expected_dim).

        Scalars become shape (1, 1). For one-dimensional systems, 1-D arrays
        become a batch with shape (m, 1); otherwise, 1-D arrays become one
        point with shape (1, d). Higher-dimensional arrays must have the
        trailing dimension of length ``expected_dim``.
        """
        xp = self._xp
        target_dtype = self._dtype if dtype is None else dtype
        x_arr = xp.asarray(x, dtype=target_dtype)
        if x_arr.ndim == 0:
            x_arr = x_arr.reshape(1, 1)
        elif x_arr.ndim == 1:
            if expected_dim == 1:
                x_arr = x_arr[:, None]
            else:
                x_arr = x_arr[None, :]
        if x_arr.shape[-1] != expected_dim:
            raise ValueError(f"x has shape {x_arr.shape}; expected (..., {expected_dim}).")
        return x_arr

    def __repr__(self) -> str:
        """Returns a string representation with class name and parameters."""
        cls_name = self.__class__.__name__
        params_str = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{cls_name}({params_str})"

    def __str__(self):
        """
        User friendly string representation of the basis set.
        """
        return f"{self.__class__.__name__} with parameters: {self.params}"

    def __getattr__(self, name):
        """Allows access to parameters as attributes."""
        if "params" in self.__dict__ and name in self.params:
            return self.params[name]
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def __setattr__(self, name, value):
        """Allows setting parameters as attributes."""
        if name == "params" or name in self.__dict__:
            object.__setattr__(self, name, value)
        elif "params" in self.__dict__ and name in self.params:
            self.params[name] = value
        else:
            object.__setattr__(self, name, value)

    def __add__(self, other: object):
        """
        Allows combining two basis sets using the ``+`` operator.

        Thus, ``basis_a + basis_b`` creates a :class:`CombinedBasis` containing
        the features of ``basis_a`` followed by the features of ``basis_b``.

        Python calls this method when this object appears on the left-hand side
        of the addition:

        ``self + other``

        Numeric zero is treated as the additive identity. If ``other`` is not a
        :class:`BasisSet` or numeric zero, the method returns ``NotImplemented``
        and Python will automatically try the reflected method
        ``other.__radd__(self)``.

        Parameters
        ----------
        other : object
            The right-hand operand.

        Returns
        -------
        BasisSet
            ``self`` when ``other`` is numeric zero, otherwise a combined basis
            containing ``self`` followed by ``other``.
        """
        if isinstance(other, (int, float)) and other == 0:
            return self

        if not isinstance(other, BasisSet):
            return NotImplemented

        return CombinedBasis([self, other])

    def __radd__(self, other: object):
        """
        Handle addition when this basis set is the right-hand operand of ``+``.

        The zero case supports summing with :func:`sum`:

        ``sum([basis_a, basis_b, basis_c])``


        Parameters
        ----------
        other : object
            The left-hand operand. Supported values are zero and another
            :class:`BasisSet`.

        Returns
        -------
        BasisSet
            ``self`` when ``other`` is zero, otherwise a combined basis
            containing ``other`` followed by ``self``.
        """
        if isinstance(other, (int, float)) and other == 0:
            return self

        if not isinstance(other, BasisSet):
            return NotImplemented

        return CombinedBasis([other, self])

    # ------------------------
    # Public methods
    # ------------------------

    def gedmd_update(
        self,
        G,
        A,
        x,
        weights,
        diffusion,
        *,
        reversible,
        drift=None,
    ):
        """
        Accumulate a basis-specific gEDMD update for one data batch.

        This method is an optional extension point for basis classes that can
        compute their gEDMD matrix contributions more efficiently than the generic
        implementation. Supported implementations must add the contribution of
        ``x`` to ``G`` and ``A`` in place.

        If the basis set does not support this type of updates, then it should
        return  ``NotImplemented``, causing the caller to use the
        generic gEDMD update instead.

        Parameters
        ----------
        G : ndarray
            Gram matrix to update in place.
        A : ndarray
            Stiffness matrix to update in place.
        x : ndarray
            Batch of state-space samples.
        weights : ndarray
            Sample weights for the batch.
        diffusion
            Diffusion evaluated on the batch, or an equivalent scalar or
            state-independent representation.
        reversible : bool
            Whether to compute the reversible gEDMD formulation.
        drift : ndarray, optional
            Drift evaluated on the batch. Required by non-reversible
            implementations when the generator action depends on the drift.

        Returns
        -------
        object
            ``NotImplemented`` if the caller should use the generic
            implementation. Any other return value means the batch was handled.

        """
        return NotImplemented

    def gradient(self, x: Any) -> Any:
        """
        Computes the gradient of the basis functions with respect to x.

        When `autodiff` is enabled and JAX is available, uses the jitted JAX
        autodiff path. If that is unavailable, falls back to a manual `_gradient`
        implementation (if provided by the subclass).

        """
        if self.autodiff_enabled:
            try:
                return self._ad_gradient(x)
            except NotImplementedError:
                pass
            except Exception as e:
                # JAX was enabled, but the computation itself failed.
                raise RuntimeError(f"JAX autodiff failed for gradient computation in {self.__class__.__name__}.") from e
        try:
            # Try the manual _gradient if JAX path is unavailable/disabled
            return self._validate_basis_output(self._gradient(x), required_ndim=3, method_name="_gradient")
        except NotImplementedError as e:
            raise NotImplementedError(
                f"No manual gradient implemented for {self.__class__.__name__}. "
                "Enable autodiff (`autodiff=True`) to use JAX for this computation."
            ) from e

    def hessian(self, x: Any) -> Any:
        """
        Computes the Hessian of the basis functions with respect to x.

        When `autodiff` is enabled and JAX is available, uses the jitted JAX
        autodiff path. If that is unavailable, falls back to a manual `_hessian`
        implementation (if provided by the subclass).
        """
        if self.autodiff_enabled:
            try:
                return self._ad_hessian(x)
            except NotImplementedError:
                pass
            except Exception as e:
                # JAX was enabled, but the computation itself failed.
                raise RuntimeError(f"JAX autodiff failed for Hessian computation in {self.__class__.__name__}.") from e
        # 1. Try the manual _hessian if JAX path is unavailable/disabled
        try:
            return self._validate_basis_output(self._hessian(x), required_ndim=4, method_name="_hessian")
        except NotImplementedError as e:
            raise NotImplementedError(
                f"No manual Hessian implemented for {self.__class__.__name__}. "
                "Enable autodiff (`autodiff=True`) to use JAX for this computation."
            ) from e

    def laplacian(self, x: Any) -> Any:
        """
        Computes the Laplacian of the basis functions with respect to x.

        When `autodiff` is enabled and JAX is available, uses the jitted JAX
        autodiff path. Otherwise tries the manual Laplacian, then the trace of a
        manual Hessian.
        """
        if self.autodiff_enabled:
            try:
                return self._ad_laplacian(x)
            except NotImplementedError:
                pass
            except Exception as e:
                raise RuntimeError(
                    f"JAX autodiff failed for Laplacian computation in {self.__class__.__name__}."
                ) from e

        # 1. Manual Laplacian
        try:
            return self._validate_basis_output(self._laplacian(x), required_ndim=2, method_name="_laplacian")
        except NotImplementedError:
            pass

        # 2. Manual Hessian trace fallback
        try:
            hess = self._validate_basis_output(self._hessian(x), required_ndim=4, method_name="_hessian")
            return self._xp.trace(hess, axis1=-2, axis2=-1)
        except NotImplementedError:
            pass

        # 3. Nothing available
        raise RuntimeError(
            f"No manual Laplacian or Hessian implemented for {self.__class__.__name__}. "
            "Enable autodiff (`autodiff=True`) if JAX is installed."
        )

    # ------------------------
    # AD helpers
    # ------------------------

    def _require_autodiff_backend(self):
        """
        Ensure that JAX-based automatic differentiation is available.

        Returns
        -------
        Tuple[module, module]
            The JAX module and numerical backend to use for AD computations.

        Raises
        ------
        RuntimeError
            If the object is not configured with a JAX backend.
        """
        has_autodiff = getattr(self, "autodiff_enabled", False)
        jax_mod = getattr(self, "_jax", None)
        xp_mod = getattr(self, "_xp", None)
        if not has_autodiff or jax_mod is None:
            raise RuntimeError(
                "Automatic differentiation requires the JAX backend. Instantiate with `autodiff=True` to enable."
            )
        if xp_mod is None:
            raise RuntimeError("Automatic differentiation backend not fully initialized; missing array module.")
        return jax_mod, xp_mod

    def _ad_gradient(self, x: Any):
        """
        Compute Jacobians via JAX autodiff.

        Returns an array of shape (m, n, d):
        for each sample, the Jacobian of f: R^d -> R^n (or C^n when `real=False`),
        i.e. ∂f_i/∂x_j.

        Notes:
            - Requires the JAX backend. Raises if not enabled.
            - `__call__` must return shape (m, n) for a batch input of shape (m, d).

        Returns
        -------
        array-like of shape (m, n, d)
        """
        jax, xp = self._require_autodiff_backend()
        if self._ad_gradient_fn is None:
            f_single = self._single_eval_function(xp=xp)
            jac_f = jax.jacfwd(f_single)
            batched = jax.vmap(jac_f)
            self._ad_gradient_fn = jax.jit(batched)
        x_arr = self._format_input(x, expected_dim=self.d, dtype=self._dtype)
        return self._ad_gradient_fn(x_arr)

    def _ad_hessian(self, x: Any):
        """
        Compute per-sample Hessian via JAX autodiff.

        Returns
        -------
        array-like of shape (m, n, d, d)
        """
        jax, xp = self._require_autodiff_backend()
        if self._ad_hessian_fn is None:
            f_single = self._single_eval_function(xp=xp)
            hess_f = jax.jacfwd(jax.jacfwd(f_single))
            batched = jax.vmap(hess_f)
            self._ad_hessian_fn = jax.jit(batched)
        x_arr = self._format_input(x, expected_dim=self.d, dtype=self._dtype)
        return self._ad_hessian_fn(x_arr)

    def _ad_laplacian(self, x: Any):
        """
        Compute the Laplacian via JAX autodiff (trace of the Hessian).

        Returns
        -------
        array-like of shape (m, n)
            Per-sample Laplacian values for each basis function.
        """
        jax, xp = self._require_autodiff_backend()
        if self._ad_laplacian_fn is None:

            def lap_fn(arr):
                h = self._ad_hessian(arr)
                return xp.trace(h, axis1=-2, axis2=-1)

            self._ad_laplacian_fn = jax.jit(lap_fn)
        x_arr = self._format_input(x, expected_dim=self.d, dtype=self._dtype)
        return self._ad_laplacian_fn(x_arr)

    def _single_eval_function(self, xp):
        """
        Returns a function that evaluates the basis set on a single input sample.
        This is used to vectorize computations over batches in a JAX-compatible way.
        """

        def f_single(x_single):
            # x_single: shape (d,)
            # Evaluate on a batch of size 1 to reuse batching logic in `__call__`
            y = self.__call__(x_single[None, :])  # shape (1, n)
            return xp.asarray(y)[0]

        return f_single

    # ------------------------

    def __call__(self, x: Any) -> Any:
        """
        Evaluate the basis set at input x.

        The returned array contains this basis set's own functions.
        """
        return self._validate_basis_output(self._evaluate(x), required_ndim=2, method_name="_evaluate")

    @abstractmethod
    def _evaluate(self, x: Any) -> Any:
        """
        Evaluate the basis functions implemented directly by the subclass.

        Must be implemented by subclasses.
        """
        raise NotImplementedError("_evaluate must be implemented by subclasses.")

    def _validate_basis_output(self, output: Any, *, required_ndim: int, method_name: str):
        """
        Convert a basis-method result to an array and validate its shape.

        ``required_ndim`` is the minimum rank for the derivative object:
        values/laplacians use ``2``, gradients use ``3``, and Hessians use ``4``.

        Parameters
        ----------
        output : Any
            Result returned by a basis evaluation or derivative method.
        required_ndim : int
            Minimum number of dimensions expected in the output array.
        method_name : str
            Name of the method being validated, used for error messages.


        """
        output_array = self._xp.asarray(output)
        if output_array.ndim < required_ndim:
            raise ValueError(
                f"{self.__class__.__name__}.{method_name} must return at least "
                f"{required_ndim}D output; got {output_array.shape}."
            )
        return output_array

    def _gradient(self, x: Any) -> Any:
        """Subclasses should override this for manual gradient computation."""
        raise NotImplementedError

    def _hessian(self, x: Any) -> Any:
        """Subclasses should override this for manual Hessian computation."""
        raise NotImplementedError

    def _laplacian(self, x: Any) -> Any:
        """Subclasses should override this for manual Laplacian computation."""
        raise NotImplementedError


class CombinedBasis(BasisSet):
    """
    Basis set formed by concatenating several basis sets.

    For bases ``A`` and ``B``, ``A + B`` returns a ``CombinedBasis`` whose
    evaluations are ``[A(x), B(x)]`` along the feature axis.

    >>> A(x).shape == (m, 3)
    >>> B(x).shape == (m, 4)
    >>> (A + B)(x).shape == (m, 7)

    Derivatives are concatenated along the axis that indexes basis functions.

    >>> A.gradient(x).shape == (m, 3, d)
    >>> B.gradient(x).shape == (m, 4, d)
    >>> (A + B).gradient(x).shape == (m, 7, d)

    Combined bases use each component's public methods.
    """

    def __init__(self, bases: Sequence[BasisSet]):
        """
        Create a basis set from already-initialized component basis sets.

        All components must have the same state dimension ``d``. The public
        basis count ``n`` is the sum of the component basis counts.
        """
        flattened = self._flatten_bases(bases)
        self._validate_bases(flattened)

        self.bases = tuple(flattened)
        dtype = np.result_type(*(basis.dtype for basis in self.bases))
        super().__init__(autodiff=False, dtype=dtype, bases=self.bases)
        self._set_basis_shape(d=self.bases[0].d, n=sum(basis.n for basis in self.bases))
        self._complex_valued = any(basis._complex_valued for basis in self.bases)

    @staticmethod
    def _flatten_bases(bases: Sequence[BasisSet]) -> list[BasisSet]:
        """
        Return a single-level list of component basis sets.

        Nested combinations can appear when users chain additions, for example
        ``(basis_a + basis_b) + basis_c``. By flattening we prevent ``[CombinedBasis([basis_a, basis_b]), basis_c]``
        from appearing, instead of the intended ``[basis_a, basis_b, basis_c]``.

        """
        flattened = []
        for basis in bases:
            if isinstance(basis, CombinedBasis):
                flattened.extend(basis.bases)
            else:
                flattened.append(basis)
        return flattened

    @staticmethod
    def _validate_bases(bases: Sequence[BasisSet]) -> None:
        """
        Validate component types and dimensions.

        Every component must be a fully initialized ``BasisSet`` and all
        components must be defined over the same state dimension.
        """
        if not bases:
            raise ValueError("CombinedBasis requires at least one basis set.")
        for basis in bases:
            if not isinstance(basis, BasisSet):
                raise TypeError("CombinedBasis entries must be BasisSet instances.")
            if basis.d is None or basis.n is None:
                raise ValueError("CombinedBasis entries must have initialized d and n dimensions.")

        d = bases[0].d
        for basis in bases[1:]:
            if basis.d != d:
                raise ValueError("Combined basis sets must have the same state dimension d.")

    def _concatenate_component_outputs(self, outputs: Sequence[Any], *, basis_axis: int):
        """
        Concatenate component outputs along their basis-function axis.

        This helper is used by all evaluation methods (e.g. _evaluate, _gradient, etc)) to concatenate
        the multiple component outputs into a single output.

        The caller chooses ``basis_axis`` according to the derivative object:
        values and Laplacians use ``-1``, gradients use ``-2``, and Hessians use
        ``-3``.
        """
        arrays = [self._xp.asarray(output) for output in outputs]
        return self._xp.concatenate(arrays, axis=basis_axis)

    def _evaluate(self, x: Any) -> Any:
        """
        Evaluate all component basis sets and concatenate their values.

        Returns an array with shape ``(..., n_total)``.
        """
        return self._concatenate_component_outputs([basis(x) for basis in self.bases], basis_axis=-1)

    def _gradient(self, x: Any) -> Any:
        """
        Evaluate all component gradients and concatenate along the basis axis.

        Returns an array with shape ``(..., n_total, d)``.
        """
        return self._concatenate_component_outputs([basis.gradient(x) for basis in self.bases], basis_axis=-2)

    def _hessian(self, x: Any) -> Any:
        """
        Evaluate all component Hessians and concatenate along the basis axis.

        Returns an array with shape ``(..., n_total, d, d)``.
        """
        return self._concatenate_component_outputs([basis.hessian(x) for basis in self.bases], basis_axis=-3)

    def _laplacian(self, x: Any) -> Any:
        """
        Evaluate all component Laplacians and concatenate their values.

        Returns an array with shape ``(..., n_total)``.
        """
        return self._concatenate_component_outputs([basis.laplacian(x) for basis in self.bases], basis_axis=-1)
