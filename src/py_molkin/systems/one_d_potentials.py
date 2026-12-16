import numpy as np

from py_molkin.systems.potential import Potential
from py_molkin.util.validation import _validate_real

""" One-dimensional potentials for testing and demonstration purposes. """

class Harmonic1D(Potential):
    """1D harmonic potential with minimum at x = 0 and stiffness K.
    
    The potential is defined as :math:`V(x) = 0.5 * K * x^2`.
    """

    def __init__(self, beta: float, K: float = 1.0):
        """Initializes the harmonic potential.

        Parameters
        ----------
        beta : float
            Inverse temperature (1/kT).
        K : float, optional
            Stiffness of the potential, by default 1.0.
        """
        super().__init__(beta=beta, d=1)
        self.K = K

    @property
    def K(self) -> float:
        return self._K

    @K.setter
    def K(self, value: float):
        self._K = _validate_real(value, name="K", minimum=0.0, strict_minimum=True)

    def _potential(self, x: np.ndarray) -> np.ndarray:
        """ Implements the underlying potential

        Parameters
        ----------
        x : np.ndarray (m,) or (m, 1)
            m data points in 1 dimension

        Returns
        -------
        np.ndarray (m,)
            values of the MD potential at the given positions
        """
        return 0.5 * self.K * x[:, 0]**2
    
    def _gradient(self, x):
        """ Implements the gradients (forces) of the potential
        
        Parameters
        ----------
        x : np.ndarray (m,) or (m, 1)
            m data points in 1 dimension

        Returns
        -------
        np.ndarray (m, 1)
            values of the potential gradient (forces) at the given positions
        """
        grad = self.K * x[:, 0]
        
        return grad[:, None]
    
    def _laplacian(self, x):
        """ Implements the Laplacian of the potential
        
        Parameters
        ----------
        x : np.ndarray (m,) or (m, 1)
            m data points in 1 dimension

        Returns
        -------
        np.ndarray (m,)
            values of the potential Laplacian at the given positions
        """
        return self.K * np.ones(x.shape[0])
        


# Double well potential in 1D:
class DoubleWell1D(Potential):
    """1D double well potential with two minima at x = ±1 and a barrier at x = 0.
    
    The potential is defined as :math:`V(x) = K * (x^2 - 1)^2`.
    """

    def __init__(self, beta: float, K: float = 1.0):
        """Initializes the double well potential.

        Parameters
        ----------
        beta : float
            Inverse temperature (1/kT).
        K : float, optional
            Strength of the potential, by default 1.0.
        """
        super().__init__(beta=beta, d=1)
        self.K = K

    @property
    def K(self) -> float:
        return self._K

    @K.setter
    def K(self, value: float):
        self._K = _validate_real(value, name="K", minimum=0.0, strict_minimum=True)

    def _potential(self, x: np.ndarray) -> np.ndarray:
        """ Implements the underlying potential

        Parameters
        ----------
        x : np.ndarray (m,) or (m, 1)
            m data points in 1 dimension

        Returns
        -------
        np.ndarray (m,)
            values of the potential at the given positions
        """
        return self.K * (x[:, 0]**2 - 1)**2
    
    def _gradient(self, x: np.ndarray) -> np.ndarray:
        """ Implements the gradients (forces) of the potential

        Parameters
        ----------
        x : np.ndarray (m,) or (m, 1)
            m data points in 1 dimension

        Returns
        -------
        np.ndarray (m, 1)
            values of the potential gradient (forces) at the given positions
        """
        grad = 4 * self.K * x[:, 0] * (x[:, 0]**2 - 1)
        return grad[:, None]
    
    def _laplacian(self, x: np.ndarray) -> np.ndarray:
        """ Implements the Laplacian of the potential

        Parameters
        ----------
        x : np.ndarray (m,) or (m, 1)
            m data points in 1 dimension

        Returns
        -------
        np.ndarray (m,)
            values of the potential Laplacian at the given positions
        """
        laplacian = 12 * self.K * x[:, 0]**2 - 4 * self.K
        return laplacian
