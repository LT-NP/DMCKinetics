import numpy as np

from py_molkin.systems.potential import Potential
from py_molkin.util.validation import _validate_integer

""" Two-dimensional potentials for testing and demonstration purposes. """


# Mueller-Brown potential:
class MuellerBrownPotential(Potential):
    def __init__(
        self,
        beta: float,
        K: np.ndarray = np.array([-20.0, -10.0, -17.0, 1.50]),
        A: np.ndarray = np.array([-1.0, -1.0, -6.5, 0.7]),
        B: np.ndarray = np.array([0.0, 0.0, 11.0, 0.6]),
        C: np.ndarray = np.array([-10.0, -10.0, -6.5, 0.7]),
        x0: np.ndarray = np.array([1.0, 0.0, -0.5, -1.0]),
        y0: np.ndarray = np.array([0.0, 0.5, 1.5, 1.0]),
        offset: float = 0.0,
    ):
        """Initialize the two-dimensional Mueller-Brown MD potential.
        The potential is defined as:
            ::math:: V(x, y) = sum_{i=1}^4 K_i * exp( A_i*(x - x0_i)^2 + B_i*(x - x0_i)*(y - y0_i) + C_i*(y - y0_i)^2 )

        Parameters
        ----------
        beta : float
            inverse temperature
        K : np.ndarray, optional
            force constants of the Gaussian terms, by default np.array([ -20.0, -10.0, -17.0, 1.50])
        A : np.ndarray, optional
            parameter A of the Gaussian terms, by default np.array([ -1.0, -1.0, -6.5, 0.7])
        B : np.ndarray, optional
            parameter B of the Gaussian terms, by default np.array([ 0.0, 0.0, 11.0, 0.6])
        C : np.ndarray, optional
            parameter C of the Gaussian terms, by default np.array([ -10.0, -10.0, -6.5, 0.7])
        x0 : np.ndarray, optional
            x-coordinates of the Gaussian centers, by default np.array([ 1.0, 0.0, -0.5, -1.0])
        y0 : np.ndarray, optional
            y-coordinates of the Gaussian centers, by default np.array([ 0.0, 0.5, 1.5, 1.0])
        offset : float, optional
            energy offset to add to the potential, by default 0.0
        """
        # Initialize parent class:
        super().__init__(beta, d=2)
        # Set force constants and parameters:
        self.K = K
        self.A = A
        self.B = B
        self.C = C
        self.x0 = x0
        self.y0 = y0
        self.offset = offset

    # Names of parameters that must be 1-D float arrays of length 4.
    # Stored as a class-level frozenset so __setattr__ can look them up cheaply.
    _ARRAY_PARAMS = frozenset({"K", "A", "B", "C", "x0", "y0"})

    def __setattr__(self, name: str, value) -> None:
        """Intercept every attribute assignment to validate the MB parameters.

        Python calls __setattr__ for *all* assignments (including those made by
        the parent __init__ and internal numpy operations), so the ``else`` branch
        passes anything that is not a recognised parameter straight through to the
        normal object machinery via super().__setattr__.
        """
        if name in self._ARRAY_PARAMS:
            # Convert to a float64 numpy array so plain lists/tuples also work.
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim != 1 or arr.shape[0] != 4:
                raise ValueError(f"{name} must be a 1-D array of length 4, got shape {arr.shape}.")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must contain only finite values.")
            super().__setattr__(name, arr)
        elif name == "offset":
            # offset is a plain scalar - guard against booleans and non-numerics.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"offset must be a float, got {type(value).__name__}.")
            if not np.isfinite(value):
                raise ValueError(f"offset must be finite, got {value}.")
            # Store as float regardless of whether an int was passed in.
            super().__setattr__(name, float(value))
        else:
            # All other attributes (beta, d, _beta, _d, internal arrays, ...)
            # are forwarded unchanged to the default assignment mechanism.
            super().__setattr__(name, value)

    """ - Potential, gradient, and Laplacian implementations - """

    def _potential(self, x: np.ndarray) -> np.ndarray:
        """Implements the 2d Mueller-Brown potential

        Parameters
        ----------
        x : np.ndarray (2,) or (m, 2)
            m data points in 2 dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the Mueller-Brown potential at the given positions
        """
        # Compute potential terms by term:
        V = np.zeros(x.shape[0])
        for i in range(len(self.K)):
            a = self.A[i]
            b = self.B[i]
            c = self.C[i]
            V += self.K[i] * np.exp(
                a * (x[:, 0] - self.x0[i]) ** 2
                + b * (x[:, 0] - self.x0[i]) * (x[:, 1] - self.y0[i])
                + c * (x[:, 1] - self.y0[i]) ** 2
            )
        V += self.offset

        return V

    def _gradient(self, x: np.ndarray) -> np.ndarray:
        """Implements the potential gradient (forces)

        Parameters
        ----------
        x : np.ndarray (2,) or (m, 2)
            m data points in 2 dimensions

        Returns
        -------
        np.ndarray (m, 2)
            values of the potential gradient (forces) at the given positions
        """
        # Compute gradient term by term:
        grad = np.zeros_like(x)
        for i in range(len(self.K)):
            a = self.A[i]
            b = self.B[i]
            c = self.C[i]
            exp_term = np.exp(
                a * (x[:, 0] - self.x0[i]) ** 2
                + b * (x[:, 0] - self.x0[i]) * (x[:, 1] - self.y0[i])
                + c * (x[:, 1] - self.y0[i]) ** 2
            )
            grad[:, 0] += self.K[i] * exp_term * (2.0 * a * (x[:, 0] - self.x0[i]) + b * (x[:, 1] - self.y0[i]))
            grad[:, 1] += self.K[i] * exp_term * (2.0 * c * (x[:, 1] - self.y0[i]) + b * (x[:, 0] - self.x0[i]))
        return grad

    def _laplacian(self, x: np.ndarray) -> np.ndarray:
        """Implements the potential Laplacian

        Parameters
        ----------
        x : np.ndarray (2,) or (m, 2)
            m data points in 2 dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the potential Laplacian at the given positions
        """
        raise NotImplementedError("_laplacian not implemented for Mueller-Brown potential.")


# Lemon Slice potential:
class LemonSlice(Potential):
    def __init__(self, beta, k, warn_r=0.0):
        """Initialized two-dimensional Lemon Slice potential. The potential is defined as:
        ::math:: V(x, y) = cos(k * phi) + 10 * (r - 1)^2

            Parameters
            ----------
            beta : float
                Inverse temperature controlling noise intensity.
            k : int
                Number of minima along the polar axis.
            warn_r : float, optional
                If warn_r > 0, a warning is issued when the radial coordinate is below this value.
                The gradient of the potential contains (1/r) terms, which can lead to
                  very large forces when r is close to zero.
                Default is 0.0 (no warning).

        """
        super().__init__(beta, d=2)
        self.k = k
        self.warn_r = warn_r

    @property
    def k(self) -> int:
        return self._k

    @k.setter
    def k(self, value: int):
        self._k = _validate_integer(value, name="k", minimum=1)

    def _potential(self, x):
        """Implements the 2d Lemon Slice potential

        Parameters
        ----------
        x : np.ndarray (2,) or (m, 2)
            m data points in 2 dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the Lemon Slice potential at the given positions
        """
        # Transform first two dimensions to polar coordinates and compute "Lemon Slice"
        # part of the potential:
        r, phi = self._polar_rep(x[:, 0], x[:, 1])
        # Evaluate potential:
        V = np.cos(self.k * phi) + 10 * (r - 1) ** 2

        return V

    def _gradient(self, x):
        """Implements the gradient of the 2d Lemon Slice potential

        Parameters
        ----------
        x : np.ndarray (2,) or (m, 2)
            m data points in 2 dimensions

        Returns
        -------
        np.ndarray (m, 2)
            Gradient of the potential for all m data points in x.
        """
        dV = np.zeros_like(x)
        # Transform first two dimensions to polar coordinates and compute "Lemon Slice"
        # part of the gradient:
        r, phi = self._polar_rep(x[:, 0], x[:, 1])
        if self.warn_r > 0 and np.any(r < self.warn_r):
            print(f"Warning: LemonSlice gradient evaluated at radii below warn_r={self.warn_r}.")
        dV[:, 0] = (self.k * np.sin(self.k * phi)) * (x[:, 1] / r**2) + 20 * (r - 1) * (x[:, 0] / r)
        dV[:, 1] = (-self.k * np.sin(self.k * phi)) * (x[:, 0] / r**2) + 20 * (r - 1) * (x[:, 1] / r)
        return dV

    def _polar_rep(self, x, y):
        """
        Compute polar coordinates from 2d Euclidean coordinates:

        x, y, nd-array (m,):
            Arrays of two-dimensional Euclidean coordinates to be transformed.

        Returns:
        --------
        r, phi, nd-array (m,):
            Arrays of polar coordinates corresponding to x and y.
        """
        r = np.sqrt(x**2 + y**2)
        phi = np.arctan2(y, x)
        return r, phi
