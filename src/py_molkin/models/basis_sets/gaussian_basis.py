from typing import Any

import numpy as np

from py_molkin.models.basis_sets import BasisSet


class Gaussian(BasisSet):
    r"""
    Gaussian basis set with shared or per-center bandwidth.

    Each basis function is
    :math:`\phi_k(x) = \exp\!\left(-\frac{\|x-c_k\|^2}{2\,\sigma_k^2}\right)`,
    where :math:`c_k \in \mathbb{R}^d` is the :math:`k`-th center.
    You can pass a single scalar ``sigma`` (shared across all centers) or
    an array of per-center sigmas with shape ``(n,)`` (or ``(n, 1)``).

    Parameters
    ----------
    centers : array-like of shape (n, d)
        Gaussian centers :math:`c_k`.
    sigma : float or array-like
        Bandwidth(s), each :math:`\sigma_k` must be greater than zero.
        If a scalar, the same :math:`\sigma` is used for every center.
        If array-like, must have shape ``(n,)`` or ``(n, 1)``.
    autodiff : bool, optional
        If ``True``, use the JAX backend (if available) to enable autodiff.
        Defaults to ``False``.
    dtype : data-type, default=np.float64
        Floating-point dtype used for inputs and stored parameters.

    Attributes
    ----------
    centers : array-like of shape (n, d)
        Stored centers (kept in the active backend's array type).
    d : int
        State dimension inferred from ``centers``.
    n : int
        Number of basis functions inferred from ``centers``.
    sigma : float or array-like
        Stored bandwidth parameter(s) in the original form passed by the user.
    _complex_valued: bool
        Always ``False`` for Gaussian basis.
    _backend : {"numpy", "jax"}
        Active numerical backend.
    _autodiff_enabled : bool
        ``True`` iff the JAX backend is active.

    Notes
    -----
    Let ``d`` be the input dimension, ``n`` the number of basis functions, and ``m`` the
    batch size.
    Given an input batch ``x`` with shape ``(m, d)`` and ``n`` basis functions:

    * ``__call__(x)`` returns ``(m, n)``.
    * ``_gradient(x)`` returns ``(m, n, d)`` with
      :math:`\nabla_x \phi_k(x) = -\frac{x-c_k}{\sigma_k^2}\,\phi_k(x)`.
    * ``_hessian(x)`` returns ``(m, n, d, d)`` with
      :math:`\nabla_x^2 \phi_k(x) = \left(\frac{(x-c_k)(x-c_k)^\top}{\sigma_k^4}
      - \frac{I}{\sigma_k^2}\right)\phi_k(x)`.
    * ``_laplacian(x)`` returns ``(m, n)`` with
      :math:`\Delta \phi_k(x) = \left(\frac{\|x-c_k\|^2}{\sigma_k^4} - \frac{d}{\sigma_k^2}\right)\phi_k(x)`.

    Examples
    --------
    Build three Gaussians (``n=3``) in 2D (``d=2``) with a shared bandwidth:

    >>> import numpy as np
    >>> centers = [[0., 0.], [1., -1.5], [-1.2, 0.5]]
    >>> g = Gaussian(centers=centers, sigma=0.7, autodiff=False)
    >>> x = np.array([[0.2, -0.1], [1.0, -1.0], [-0.5, 0.5]]) # shape (m, d) with m=3, d=2
    >>> np.round(g(x), 4)
    array([[0.9503, 0.0704, 0.0937],
           [0.1299, 0.7748, 0.0007],
           [0.6004, 0.0017, 0.6065]])

    The three basis functions created above are:

    * :math:`\phi_1(x) = \exp\!\left(-\frac{\|x - [0, 0]\|^2}{2 \cdot 0.7^2}\right)`
    * :math:`\phi_2(x) = \exp\!\left(-\frac{\|x - [1, -1.5]\|^2}{2 \cdot 0.7^2}\right)`
    * :math:`\phi_3(x) = \exp\!\left(-\frac{\|x - [-1.2, 0.5]\|^2}{2 \cdot 0.7^2}\right)`

    Use per-center sigmas in 1D (``d=1``) with three basis functions:

    >>> g1d = Gaussian(centers=[[-1.], [0.5], [1.75]], sigma=[0.3, 0.8, 1.2])
    >>> np.round(g1d(np.array([[0.0], [1.0]])), 4)
    array([[0.0039, 0.8226, 0.3453],
           [0.    , 0.8226, 0.8226]])

    The three basis functions created above are:
    * :math:`\phi_1(x) = \exp\!\left(-\frac{(x + 1)^2}{2 \cdot 0.3^2}\right)`
    * :math:`\phi_2(x) = \exp\!\left(-\frac{(x - 0.5)^2}{2 \cdot 0.8^2}\right)`
    * :math:`\phi_3(x) = \exp\!\left(-\frac{(x - 1.75)^2}{2 \cdot 1.2^2}\right)`

    """

    def __init__(
        self,
        *,
        centers,
        sigma,
        autodiff: bool = False,
        dtype=np.float64,
    ):
        super().__init__(
            autodiff=autodiff,
            dtype=dtype,
            centers=centers,
            sigma=sigma,
        )
        self.centers = self._xp.asarray(centers, dtype=self._dtype)

        if self.centers.ndim != 2:
            raise ValueError("'centers' must have shape (n, d).")
        self._set_basis_shape(d=self.centers.shape[1], n=self.centers.shape[0])
        self._sigma_is_scalar = np.isscalar(sigma)
        self._sigma_scalar_value = float(sigma) if self._sigma_is_scalar else None
        # Validate and cache sigma immediately so shape errors appear on initialization
        self._sigma_cache = self._standardize_sigma(sigma)
        xp = self._xp
        centers_arr = xp.asarray(self.centers)  # (n, d)
        # fmt: off
        # Precompute powers of sigma and center norms up front.
        self._sigma_squared_cache = self._sigma_cache**2       # sigma^2 
        self._inv_sigma_squared_cache = 1.0 / self._sigma_squared_cache   # 1 / sigma^2
        self._inv_sigma_fourth_cache = self._inv_sigma_squared_cache**2   # 1 / sigma^4
        self._centers_norm_sq_cache = (centers_arr * centers_arr).sum(axis=-1)
        # fmt: on

    # ---------- core helpers ----------
    def _pairwise_diff(self, x):
        """
        Compute pairwise differences x - c_k.

        This is only used in gradient and Hessian computations due to the memory cost of
        constructing (m, n, d) arrays.

        Parameters
        ----------
        x : array-like of shape (m, d)

        Returns
        -------
        diff : array-like of shape (m, n, d)
            ``diff[i, k, :] = x[i, :] - centers[k, :]``.
        """
        xp = self._xp
        x = xp.asarray(x)
        c = xp.asarray(self.centers)
        return x[:, None, :] - c[None, :, :]

    def _centers_norm_sq(self, centers):
        """
        Lazily cache squared norms of centers to avoid recomputing in repeated calls.
        """
        if self._centers_norm_sq_cache is None:
            self._centers_norm_sq_cache = (centers * centers).sum(axis=-1)
        return self._centers_norm_sq_cache

    def _squared_distances(self, x, centers):
        r"""
        Compute squared distances via quadratic expansion:

        .. math:: \|x_i - c_k\|^2 = \|x_i\|^2 + \|c_k\|^2 - 2 x_i^\top c_k

        note: this avoids constructing (m, n, d) matrices as in _pairwise_diff.
        """
        xp = self._xp
        x_norm = xp.sum(x * x, axis=-1, keepdims=True)  # (m, 1)
        c_norm = self._centers_norm_sq(centers)[None, :]  # (1, n)
        cross = x @ centers.T  # (m, n)
        return x_norm + c_norm - 2.0 * cross

    def _standardize_sigma(self, sigma):
        """
        Normalize ``sigma`` to shape (n,) and validate that all values are positive.
        Parameters
        ----------
        sigma : float or array-like
            Bandwidth(s) as passed by the user;
            will be normalized to shape (n,) if a scalar is given or (n, 1).
        Returns
        -------
        sigma_vec : array-like of shape (n,)
            Same as ``self.sigma`` but guaranteed to have shape (n,).
        Raises
        ------
        ValueError
            If ``sigma`` has incompatible shape (not scalar, (n,), or (n, 1)).
        """
        xp = self._xp
        c = xp.asarray(self.centers)
        n = c.shape[0]

        if np.isscalar(sigma):
            sigma_vec = xp.full((n,), sigma, dtype=self._dtype)
        else:
            s = xp.asarray(sigma, dtype=self._dtype)
            if s.ndim == 1 and s.shape[0] == n:
                sigma_vec = s
            elif s.ndim == 2 and s.shape == (n, 1):
                sigma_vec = s[:, 0]
            else:
                raise ValueError(
                    f"'sigma' must be scalar or have shape (n,) or (n,1); got shape {getattr(s, 'shape', None)}."
                )

        if xp.any(sigma_vec <= 0.0):
            raise ValueError("'sigma' values must be positive.")

        return sigma_vec

    def _sigma_squared(self):
        if self._sigma_squared_cache is None:
            self._sigma_squared_cache = self._sigma_cache**2
        return self._sigma_squared_cache

    def _inv_sigma_squared(self):
        if self._inv_sigma_squared_cache is None:
            self._inv_sigma_squared_cache = 1.0 / (self._sigma_cache**2)
        return self._inv_sigma_squared_cache

    def _inv_sigma_fourth(self):
        if self._inv_sigma_fourth_cache is None:
            inv_s2 = self._inv_sigma_squared()
            self._inv_sigma_fourth_cache = inv_s2**2
        return self._inv_sigma_fourth_cache

    # ---------- evaluations ----------
    def _evaluate(self, x: Any):
        r"""
        Evaluate all Gaussians at a batch of inputs.

        Parameters
        ----------
        x : array-like of shape (m, d)

        Returns
        -------
        phi : array-like of shape (m, n)
            Values :math:`\phi_k(x_i)`.
        """
        xp = self._xp
        centers = xp.asarray(self.centers)
        x_arr = self._format_input(x, expected_dim=centers.shape[1])
        sq = self._squared_distances(x_arr, centers)  # (m, n)

        return self._phi_from_squared(sq)

    def _phi_from_squared(self, sq):
        r"""
        Compute phi (the Gaussian basis) from squared distances.

        This is a helper to avoid redundant calls in gradient/hessian/laplacian evaluations.

        Parameters
        ----------
        sq : array-like of shape (m, n)
            Squared distances :math:`\vert x_i - c_k\vert ^2`.
        Returns
        -------
        phi : array-like of shape (m, n)
            Values :math:`\phi_k(x_i) = \exp\!\left(-\frac{\|x_i-c_k\|^2}{2\,\sigma_k^2}\right)`.
        """
        xp = self._xp
        if self._sigma_is_scalar:
            s2_scalar = self._sigma_scalar_value * self._sigma_scalar_value
            return xp.exp(-sq / (2.0 * s2_scalar))
        s2 = self._sigma_squared()  # (n,)
        return xp.exp(-sq / (2.0 * s2[None, :]))  # (m, n)

    def _gradient(self, x: Any):
        r"""
        Closed-form gradient :math:`\nabla_x \phi_k(x)`.

        Parameters
        ----------
        x : array-like of shape (m, d)

        Returns
        -------
        grad : array-like of shape (m, n, d)
            :math:`\nabla_x \phi_k(x) = -\frac{x-c_k}{\sigma_k^2}\,\phi_k(x)`.
        """
        centers = self._xp.asarray(self.centers)
        x_arr = self._format_input(x, expected_dim=centers.shape[1])
        diff = self._pairwise_diff(x_arr)  # (m, n, d)
        sq = (diff * diff).sum(axis=-1)  # (m, n)
        phi = self._phi_from_squared(sq)  # (m, n)
        inv_s2 = self._inv_sigma_squared()  # (n,)
        return (-diff * inv_s2[None, :, None]) * phi[..., None]

    def _hessian(self, x: Any):
        r"""
        Closed-form Hessian :math:`\nabla_x^2 \phi_k(x)`.

        Parameters
        ----------
        x : array-like of shape (m, d)

        Returns
        -------
        hess : array-like of shape (m, n, d, d)
            :math:`\nabla_x^2 \phi_k(x) =
            \left(\frac{(x-c_k)(x-c_k)^\top}{\sigma_k^4} - \frac{I}{\sigma_k^2}\right)\phi_k(x)`.
        """
        xp = self._xp
        centers = xp.asarray(self.centers)
        x_arr = self._format_input(x, expected_dim=centers.shape[1])
        diff = self._pairwise_diff(x_arr)  # (m, n, d)
        m, n, d = diff.shape
        sq = (diff * diff).sum(axis=-1)  # (m, n)
        phi = self._phi_from_squared(sq)  # (m, n)

        inv_s2 = self._inv_sigma_squared()  # (n,)
        inv_s4 = self._inv_sigma_fourth()  # (n,)

        # (m, n, d, d) outer products
        outer = diff[..., :, None] * diff[..., None, :]
        term_outer = outer * inv_s4[None, :, None, None]
        term_eye = xp.eye(d)[None, None, :, :] * inv_s2[None, :, None, None]
        hessian_matrix = phi[..., None, None] * (term_outer - term_eye)

        return hessian_matrix

    def _laplacian(self, x: Any):
        r"""
        Closed-form Laplacian :math:`\Delta \phi_k(x)`.

        Parameters
        ----------
        x : array-like of shape (m, d)

        Returns
        -------
        laplacian : array-like of shape (m, n)
            :math:`\Delta \phi_k(x) =
            \left(\frac{\|x-c_k\|^2}{\sigma_k^4} - \frac{d}{\sigma_k^2}\right)\phi_k(x)`.
        """
        xp = self._xp
        centers = xp.asarray(self.centers)
        x_arr = self._format_input(x, expected_dim=centers.shape[1])
        sq = self._squared_distances(x_arr, centers)  # (m, n)
        d = centers.shape[1]

        inv_s2 = self._inv_sigma_squared()  # (n,)
        inv_s4 = self._inv_sigma_fourth()  # (n,)

        phi = self._phi_from_squared(sq)
        laplacian = (sq * inv_s4[None, :] - d * inv_s2[None, :]) * phi

        return laplacian
