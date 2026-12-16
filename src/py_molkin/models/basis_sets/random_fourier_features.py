from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from py_molkin.models.basis_sets import BasisSet
from py_molkin.util.data_processing import _apply_sample_weights
from py_molkin.util.validation import _validate_integer, _validate_real

FloatArray = NDArray[np.floating[Any]]


class SpectralMeasure(ABC):
    """Base class for spectral measures used to sample frequencies for random Fourier features."""

    def sample(
        self,
        n_samples: int,
        input_dim: int,
        *,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Draw frequencies with shape ``(n_samples, input_dim)``."""

        n_samples = _validate_integer(n_samples, name="n_samples", minimum=1)
        input_dim = _validate_integer(input_dim, name="input_dim", minimum=1)
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be an instance of numpy.random.Generator.")

        omega = np.asarray(
            self._sample(n_samples, input_dim, rng=rng),
            dtype=np.float64,
        )

        expected_shape = (n_samples, input_dim)
        if omega.shape != expected_shape:
            raise RuntimeError(f"{type(self).__name__} returned shape {omega.shape}; expected {expected_shape}.")

        if not np.all(np.isfinite(omega)):
            raise RuntimeError(f"{type(self).__name__} returned non-finite frequencies.")

        return omega

    @abstractmethod
    def _sample(
        self,
        n_samples: int,
        input_dim: int,
        *,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Distribution-specific sampling implementation."""


class MaternSampler(SpectralMeasure):
    r"""Sample frequencies for the Matérn kernel.

    For the Matérn kernel

    .. math::

        k_\nu(x, y)
        =
        \frac{2^{1-\nu}}{\Gamma(\nu)}
        \left(
            \frac{\sqrt{2\nu}\lVert x-y\rVert}{\ell}
        \right)^\nu
        K_\nu\left(
            \frac{\sqrt{2\nu}\lVert x-y\rVert}{\ell}
        \right),

    the Bochner spectral measure is a multivariate Student distribution,

    .. math::

        \omega
        \sim
        t_{2\nu}\left(
            0,
            \frac{1}{\ell^2}I_d
        \right).

    and it can be sampled using

    .. math::

        \omega
        =
        \frac{1}{\ell}
        \frac{Z}{\sqrt{U/(2\nu)}},

    where

    .. math::

        Z \sim \mathcal{N}(0, I_d),
        \qquad
        U \sim \chi^2_{2\nu}.

    Parameters
    ----------
    length_scale : float, default=1.0
        Positive kernel length scale :math:`\ell`.
    smoothness : float, default=2.5
        Positive Matérn smoothness parameter :math:`\nu`.

    Examples
    --------
    >>> sampler = MaternSampler(length_scale=2.0, smoothness=2.5)
    >>> rng = np.random.default_rng(7)
    >>> omega = sampler.sample(4, 2, rng=rng)
    >>> omega.shape
    (4, 2)
    >>> rff = RandomFourierFeatures(omega=omega, real=False)
    """

    def __init__(
        self,
        *,
        length_scale: float = 1.0,
        smoothness: float = 2.5,
    ) -> None:
        self.length_scale = _validate_real(
            length_scale,
            name="length_scale",
            minimum=0.0,
            strict_minimum=True,
        )
        self.smoothness = _validate_real(
            smoothness,
            name="smoothness",
            minimum=0.0,
            strict_minimum=True,
        )

    def _sample(
        self,
        n_samples: int,
        input_dim: int,
        *,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Draw frequencies with shape ``(n_samples, input_dim)``."""

        degrees_of_freedom = 2.0 * self.smoothness

        gaussian = rng.normal(
            loc=0.0,
            scale=1.0,
            size=(n_samples, input_dim),
        )

        chi_square = rng.chisquare(
            df=degrees_of_freedom,
            size=(n_samples, 1),
        )

        scale = np.sqrt(chi_square / degrees_of_freedom)

        return gaussian / (self.length_scale * scale)


class GaussianSampler(SpectralMeasure):
    r"""Sample frequencies for the ordinary Gaussian/RBF kernel.

    For the kernel

    .. math::

        k(x, y) = \exp\left(-\frac{\lVert x-y\rVert^2}{2\ell^2}\right),

    Bochner's theorem gives the spectral measure

    .. math::

        \omega \sim \mathcal{N}\left(0, \frac{1}{\ell^2}I_d\right).

    Samples are returned in the ``(n_samples, input_dim)`` layout expected by
    :class:`RandomFourierFeatures`.

    Parameters
    ----------
    length_scale : float, default=1.0
        Positive kernel length scale :math:`\ell`.

    Examples
    --------
    >>> sampler = GaussianSampler(length_scale=2.0)
    >>> rng = np.random.default_rng(7)
    >>> omega = sampler.sample(4, 2, rng=rng)
    >>> omega.shape
    (4, 2)
    >>> rff = RandomFourierFeatures(omega=omega, real=False)
    """

    def __init__(
        self,
        *,
        length_scale: float = 1.0,
    ) -> None:
        self.length_scale = _validate_real(
            length_scale,
            name="length_scale",
            minimum=0.0,
            strict_minimum=True,
        )

    def _sample(
        self,
        n_samples: int,
        input_dim: int,
        *,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Draw frequencies with shape ``(n_samples, input_dim)``."""

        return rng.normal(
            loc=0.0,
            scale=1.0 / self.length_scale,
            size=(n_samples, input_dim),
        )


class PeriodicGaussianSampler(SpectralMeasure):
    r"""Sample frequencies for the periodic Gaussian kernel.


    Parameters
    ----------
    length_scale : float or array-like, default=1.0
        Positive periodic kernel length scale. A scalar is shared by every
        input coordinate; a one-dimensional array supplies one value
        :math:`\ell_j` per coordinate.
    period : float or array-like, default=2*pi
        Positive period. A scalar is shared by every input coordinate; a
        one-dimensional array supplies one value :math:`p_j` per coordinate.
        Coordinates whose period is :math:`2\pi` have integer frequencies.

    Notes
    -----
    For the product kernel on a periodic domain,

    .. math::

        k(x, y)
        =
        \prod_{j=1}^d
        \exp\left[
            -\frac{2}{\ell_j^2}
            \sin^2\left(
                \frac{\pi(x_j-y_j)}{p_j}
            \right)
        \right],

    where :math:`p_j` and :math:`\ell_j` are the period and the length scale
    for each coordinate, respectively.
    The spectral measure is supported on the lattice

    .. math::

        \omega_j = \frac{2\pi}{p_j}N_j,
        \qquad N_j \in \mathbb{Z}.

    The coordinates of :math:`N` are independent and satisfy

    .. math::

        \mathbb{P}(N_j=n)
        =
        \exp\left(-\ell_j^{-2}\right)
        I_n\left(\ell_j^{-2}\right),

        \qquad n\in\mathbb{Z},

    where :math:`I_n` is the modified Bessel function of the first kind [1]_.

    This distribution is a symmetric Skellam distribution [2]_. It can be sampled
    exactly as

    .. math::

        N_j = P_j^+ - P_j^-,

        \qquad
        P_j^+, P_j^-
        \overset{\mathrm{iid}}{\sim}
        \operatorname{Poisson}\left(\frac{1}{2\ell_j^2}\right).

    If either parameter is an array, its length is checked against
    ``input_dim`` when :math:`sample` is called.

    References
    ----------
    .. [1] F. Nüske and S. Klus, "Efficient approximation of molecular
       kinetics using random Fourier features," *Journal of Chemical
       Physics*, vol. 159, no. 7, article 074105, 2023.
       doi: 10.1063/5.0162619.

    .. [2] J. O. Irwin, "The frequency distribution of the difference
       between two independent variates following the same Poisson
       distribution," *Journal of the Royal Statistical Society*,
       vol. 100, no. 3, pp. 415--416, 1937.
       JSTOR: 2980526.



    Examples
    --------
    >>> sampler = PeriodicGaussianSampler(
    ...     length_scale=2.0,
    ...     period=2.0 * np.pi,
    ... )
    >>> rng = np.random.default_rng(7)
    >>> omega = sampler.sample(4, 2, rng=rng)
    >>> rff = RandomFourierFeatures(omega=omega, real=False)

    >>> anisotropic = PeriodicGaussianSampler(
    ...     length_scale=[0.5, 2.0],
    ...     period=[2.0 * np.pi, 1.0],
    ... )
    >>> omega = anisotropic.sample(4, 2, rng=rng)
    >>> rff = RandomFourierFeatures(omega=omega, real=False)
    """

    def __init__(
        self,
        *,
        length_scale: float | ArrayLike = 1.0,
        period: float | ArrayLike = 2.0 * np.pi,
    ) -> None:
        self.length_scale = self._validate_parameter(length_scale, name="length_scale")
        self.period = self._validate_parameter(period, name="period")

    @staticmethod
    def _validate_parameter(
        value: float | ArrayLike,
        *,
        name: str,
    ) -> float | FloatArray:
        """Return a positive scalar or a validated one-dimensional array."""

        values = np.asarray(value, dtype=object)

        if values.ndim == 0:
            return _validate_real(
                values.item(),
                name=name,
                minimum=0.0,
                strict_minimum=True,
            )

        if values.ndim != 1:
            raise ValueError(f"{name} must be a scalar or one-dimensional array; received shape {values.shape}.")
        if values.size == 0:
            raise ValueError(f"{name} must not be empty.")

        return np.array(
            [
                _validate_real(
                    coordinate_value,
                    name=f"{name}[{index}]",
                    minimum=0.0,
                    strict_minimum=True,
                )
                for index, coordinate_value in enumerate(values)
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _validate_parameter_length(
        value: float | FloatArray,
        *,
        name: str,
        input_dim: int,
    ) -> float | FloatArray:
        """
        Return a scalar parameter or the array after validating its length against ``input_dim``.
        """

        if not isinstance(value, np.ndarray):
            return value

        if value.size != input_dim:
            raise ValueError(
                f"{name} must contain one value per input coordinate; "
                f"expected length {input_dim}, received {value.size}."
            )

        return value

    def _sample(
        self,
        n_samples: int,
        input_dim: int,
        *,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Draw frequencies with shape ``(n_samples, input_dim)``."""

        length_scale = self._validate_parameter_length(
            self.length_scale,
            name="length_scale",
            input_dim=input_dim,
        )
        period = self._validate_parameter_length(
            self.period,
            name="period",
            input_dim=input_dim,
        )

        # A symmetric Skellam variable is the difference of two Poisson variables.
        poisson_rate = 1.0 / (2.0 * length_scale**2)

        positive_counts = rng.poisson(
            lam=poisson_rate,
            size=(n_samples, input_dim),
        )
        negative_counts = rng.poisson(
            lam=poisson_rate,
            size=(n_samples, input_dim),
        )

        lattice_indices = positive_counts - negative_counts
        fundamental_frequency = 2.0 * np.pi / period

        return fundamental_frequency * lattice_indices


class RandomFourierFeatures(BasisSet):
    r"""
    Random Fourier Feature basis with optional real-valued cosine features.

    Each frequency vector :math:`\omega_k \in \mathbb{R}^d` defines a basis function:

    * Complex version (``real=False``):
      :math:`\phi_k(x) = \frac{1}{\sqrt{n}}\exp\!\left(i\,\omega_k^\top x\right)`.
    * Real version (``real=True``):
      :math:`\phi_k(x) = \sqrt{\frac{2}{n}}\cos\!\left(\omega_k^\top x + b_k\right)`
      with phase shifts :math:`b_k \sim \mathcal{U}(0, 2\pi)` sampled internally.



    Parameters
    ----------
    omega : array-like of shape (n, d)
        Frequency matrix whose rows contain the :math:`\omega_k`. ``n`` is the number
        of basis functions (features) and ``d`` is the dimensionality of ``x``.
    real : bool, default=True
        Whether to use the real cosine basis. If ``False`` the complex exponential is used.
    autodiff : bool, default=False
        Request the JAX backend for automatic differentiation (if installed).
    seed : int, optional
        Seed used to sample phase offsets when ``real=True``. Also useful to
        reproduce externally sampled ``omega``.
    dtype : data-type, default=np.float64
        Floating-point dtype to be used for the computation.



    Attributes
    ----------
    d : int
        State dimension inferred from ``omega``.
    n : int
        Number of basis functions inferred from ``omega``.
    phase : array-like of shape (1, n) or None
        Phase offsets :math:`b_k` used when ``real=True``; ``None`` otherwise.
    _complex_valued: bool
        Whether the basis functions are complex-valued (only used when ``real=False``).

    Notes
    -----
    When ``real=True``, phases are sampled once at initialization from a NumPy
    ``Generator`` seeded by ``seed``, independently of the active backend (NumPy or JAX).

    When ``real=False``, the output dtype is a complex type derived from the
    configured real dtype: ``float32`` leads to ``complex64``, and ``float64`` to
    ``complex128``.


    Examples
    --------
    Sample :math:`\omega_k` directly from the Gaussian kernel's spectral measure
    to approximate an RBF kernel in 3D using five real-valued features (``n=5``, ``d=3``).
    Both ``omega`` and the random phase offsets are seeded for reproducibility:

    >>> import numpy as np
    >>> rng = np.random.default_rng(123)
    >>> omega = rng.normal(0.0, 1.0, size=(5, 3)) # n=5, d=3
    >>> rff = RandomFourierFeatures(omega=omega, real=True, seed=123)
    >>> x = np.array([[0.2, -0.1, 0.3], [1.0, 0.5, -0.2]]) # m=2 samples in 3D
    >>> np.round(rff(x), 4)
    array([[-0.1255,  0.5673,  0.2823,  0.5124, -0.0883],
           [-0.607 ,  0.4045,  0.2968,  0.2352, -0.1201]])

    Here :math:`\omega_k \sim \mathcal{N}(0, I_3)` and, when ``real=True``,
    phases satisfy :math:`b_k \sim \mathcal{U}(0, 2\pi)`.

    Complex features (``real=False``) with the same ``omega``:

    >>> omega_c = np.random.default_rng(321).normal(0.0, 1.0, size=(2, 3)) # n=2, d=3
    >>> rff_c = RandomFourierFeatures(omega=omega_c, real=False)
    >>> x = np.array([[0.2, -0.1, 0.3], [1.0, 0.5, -0.2]]) # m=2 samples in 3D
    >>> np.round(rff_c(x), 4)
    array([[ 0.5782-0.4071j,  0.6766-0.2055j],
           [ 0.6974-0.1171j, -0.0742-0.7032j]])

    For the complex case the same :math:`\omega_k \sim \mathcal{N}(0, I_3)` is used
    but no phase offsets are needed.
    """

    def __init__(
        self,
        *,
        omega,
        real: bool = True,
        autodiff: bool = False,
        seed: Optional[int] = None,
        dtype=np.float64,
    ) -> None:
        super().__init__(
            autodiff=autodiff,
            dtype=dtype,
            omega=omega,
            real=real,
            seed=seed,
        )
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._real = bool(real)
        self._complex_valued = not self._real
        self._initialize_parameters()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _initialize_parameters(self) -> None:
        """Initialize cached arrays and phase offsets."""
        xp = self._xp

        self.omega = xp.asarray(self.omega, dtype=self._dtype)  # (n, d)
        if self.omega.ndim != 2:
            raise ValueError("'omega' must have shape (n, d).")

        n_random_features = self.omega.shape[0]
        self._set_basis_shape(d=self.omega.shape[1], n=n_random_features)

        self._omega_outer_cache = None  # lazily computed (1, n, d, d)
        self._omega_norm_sq_cache = None  # lazily computed (1, n)
        self._omega_gram_cache = None  # lazily computed (n, n)

        # phases are only used for real features:
        if self._real:
            self._phase = xp.asarray(
                self._rng.uniform(0.0, 2.0 * np.pi, size=(1, n_random_features)),
                dtype=self._dtype,
            )
        else:
            self._phase = None
        # keep the user-facing attribute synchronized with the processed array
        self.phase = self._phase
        normalization = 2.0 if self._real else 1.0
        self._scale = xp.sqrt(xp.asarray(normalization / n_random_features, dtype=self._dtype))

    # ------------------------------------------------------------------
    # Evaluations
    # ------------------------------------------------------------------
    def _basis_arguments(self, x: Any):
        """Helper function to compute the argument used when evaluating the basis."""

        x_arr = self._format_input(x, expected_dim=self.d)
        arguments = x_arr @ self.omega.T

        if self._real:
            arguments = arguments + self._phase

        return arguments

    def _evaluate(self, x: Any):
        """Evaluate the basis functions."""
        arguments = self._basis_arguments(x)

        if self._real:
            return self._scale * self._xp.cos(arguments)

        return self._scale * self._xp.exp(1j * arguments)

    def _gradient_factor(self, arguments):
        """Return the scalar part of the factorization ``grad(phi_j) = factor_j * omega_j``.

        Optimized gEDMD updates use these factors to avoid constructing
        the full gradient tensor.
        """

        if self._real:
            return -self._scale * self._xp.sin(arguments)

        return 1j * self._scale * self._xp.exp(1j * arguments)

    def _evaluate_with_gradient_factor(self, x: Any):
        """Evaluate basis values and gradient factors in one pass.

        Reuses the shared arguments to avoid duplicate computation and
        provideds the gradient factor needed for optimized gEDMD updates.
        """
        arguments = self._basis_arguments(x)

        if self._real:
            values = self._scale * self._xp.cos(arguments)
            gradient_factor = -self._scale * self._xp.sin(arguments)
        else:
            values = self._scale * self._xp.exp(1j * arguments)
            gradient_factor = 1j * values

        return values, gradient_factor

    def _gradient(self, x: Any):
        arguments = self._basis_arguments(x)
        gradient_factor = self._gradient_factor(arguments)
        return gradient_factor[..., None] * self.omega[None, :, :]

    def _hessian(self, x: Any):
        values = self._evaluate(x)
        return -values[..., None, None] * self._omega_outer()

    def _laplacian(self, x: Any):
        values = self._evaluate(x)
        return -values * self._omega_norm_sq()

    def gedmd_update(self, G, A, x, weights, diffusion, *, reversible, drift=None):
        """
        Accumulate a batch contribution to the gEDMD matrices ``G`` and ``A``.
        This is a faster, basis-specific approach to constructing both matrices that exploits the RFF factorization
        ``grad phi_j = s_j(x) omega_j`` and thus avoids materializing the full gradient or Hessian tensors.

        When ``reversible=False``, a drift has to be provided via the ``drift`` parameter.
        """
        if not reversible and drift is None:
            raise ValueError("drift must be provided for a nonreversible RFF gEDMD update.")

        # Compute the shared quantities and update the mass matrix G.
        values, gradient_factor = self._evaluate_with_gradient_factor(x)
        values = np.asarray(values)
        gradient_factor = np.asarray(gradient_factor)
        weights = None if weights is None else np.asarray(weights)

        weighted_values = _apply_sample_weights(values, weights)
        G += values.T @ weighted_values.conj()

        # The update to the stiffness matrix A is handled by one of the methods below:
        if reversible:
            self._reversible_stiffness_update(A, gradient_factor, weights, diffusion)
        else:
            self._nonreversible_stiffness_update(
                A,
                values,
                gradient_factor,
                weighted_values,
                diffusion,
                drift=drift,
            )

    def _reversible_stiffness_update(self, A, gradient_factor, weights, diffusion):
        """
        Basis-specific update to matrix ``A`` that exploits the RFF gradient factorization and
        avoids materializing the full gradient tensor.
        """
        omega = np.asarray(self.omega)

        weighted_gradient_factor = _apply_sample_weights(gradient_factor, weights)

        if np.isscalar(diffusion):
            scalar_gram = gradient_factor.T @ weighted_gradient_factor.conj()
            A -= 0.5 * float(diffusion) * scalar_gram * np.asarray(self._omega_gram())
            return

        diffusion = np.asarray(diffusion)
        A -= 0.5 * np.einsum(
            "bp,pd,bq,bdk,qk->pq",
            gradient_factor,
            omega,
            weighted_gradient_factor.conj(),
            diffusion,
            omega,
            optimize=True,
        )

    def _nonreversible_stiffness_update(
        self,
        A,
        values,
        gradient_factor,
        weighted_values,
        diffusion,
        *,
        drift,
    ):
        """
        Basis-specific update to matrix ``A`` that exploits the RFF gradient and Hessian
        factorizations and requires drift values for the current batch.
        """
        omega = np.asarray(self.omega)

        drift = np.asarray(drift)
        drift_frequency = drift @ omega.T
        generator_values = gradient_factor * drift_frequency

        if np.isscalar(diffusion):
            omega_norm_sq = np.asarray(self._omega_norm_sq())
            generator_values = generator_values - 0.5 * float(diffusion) * values * omega_norm_sq
        else:
            diffusion = np.asarray(diffusion)
            diffused_omega = np.einsum("bdk,nk->bnd", diffusion, omega, optimize=True)
            omega_diffusion_omega = np.einsum("nd,bnd->bn", omega, diffused_omega, optimize=True)
            generator_values = generator_values - 0.5 * values * omega_diffusion_omega

        A += generator_values.T @ weighted_values.conj()

    # ------------------------------------------------------------------
    # Lazy caches
    # ------------------------------------------------------------------
    def _omega_outer(self):
        if self._omega_outer_cache is None:
            self._omega_outer_cache = (self.omega[:, :, None] * self.omega[:, None, :])[None, :, :, :]
        return self._omega_outer_cache

    def _omega_norm_sq(self):
        if self._omega_norm_sq_cache is None:
            xp = self._xp
            self._omega_norm_sq_cache = xp.sum(self.omega * self.omega, axis=1)[None, :]
        return self._omega_norm_sq_cache

    def _omega_gram(self):
        """
        Return the frequency Gram matrix ``omega @ omega.T``.
        """
        if self._omega_gram_cache is None:
            self._omega_gram_cache = self.omega @ self.omega.T
        return self._omega_gram_cache
