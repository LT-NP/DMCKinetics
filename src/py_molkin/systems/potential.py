from typing import Any, Dict

import numpy as np

from py_molkin.util.validation import _validate_integer, _validate_real

""" Base Class """
class Potential:
    """Base class systems using Langevin dynamics driven by a potential energy.

    Subclasses should implement methods `_potential`, `_gradient`, and `_laplacian`
    to define the actual potential function,  its gradient and its Laplacian.

    """

    def __init__(self, beta: float, d: int):
        """Initialize the MD potential with the given inverse temperature parameter.

        Parameters:
        ------------
            beta: float
              Inverse temperature parameter.
            d: int
              Dimension of the system.
        """
        self.beta = beta
        self.d = d

    """ -- Properties and Setters -- """
    @property
    def beta(self) -> float:
        return self._beta

    @beta.setter
    def beta(self, value: float):
        self._beta = _validate_real(value, name="beta", minimum=0.0, strict_minimum=True)

    @property
    def d(self) -> int:
        return self._d

    @d.setter
    def d(self, value: int):
        self._d = _validate_integer(value, name="d", minimum=1)
    
    """ --------------------------- Core Methods -------------------------- """

    def simulate(self, x0, dt, nsteps=1000, random_seed=None):
        """Generate simulations of Langevin dynamics with classical MD potential

        Parameters
        ----------
        x0 : ndarray (d,) or (nsim, d)
            initial conditions for simulations. 
            If d==1, x0 can also be a scalar.
        dt : float
            integration time step
        nsteps : int, optional
            number of simulation time steps, by default 1000
        random_seed : int, optional
            Seed for ``numpy.random.default_rng`` used to generate Gaussian noise.
            If None (default), entropy is drawn from the OS.
        
        Returns
        ----------
        ndarray (nsteps+1, d) or (nsteps+1, nsim, d)
            generated simulation data. If only a single initial condition is provided,
            the output has shape (nsteps+1, d). If multiple initial conditions are provided,
            the output has shape (nsteps+1, nsim, d).
        """
        if isinstance(dt, bool) or not isinstance(dt, float):
            raise TypeError(f"dt must be a float, got {type(dt).__name__}.")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"dt must be a finite positive real number, got {dt}.")
        nsteps = _validate_integer(nsteps, name="nsteps", minimum=0)
        if random_seed is not None:
            random_seed = _validate_integer(random_seed, name="random_seed")
        # Format input:
        x0 = self._format_input(x0, expected_dim=self.d)
        # Extract number of initial conditions:
        nsim = x0.shape[0]
        # Initialize local random number generator for reproducible simulations.
        rng = np.random.default_rng(random_seed)
        # Prepare array for output:
        X = np.zeros((nsteps+1, nsim, self.d))
        X[0, :, :] = x0
        # Main simulation:
        for t in range(1, nsteps+1):
            X[t, :, :] = (X[t-1, :, :] - dt * self._gradient(X[t-1, :, :]) + 
                          np.sqrt(2.0*dt / self.beta) * 
                          rng.normal(loc=np.zeros(self.d), scale=1.0, size=(nsim, self.d)))
        
        # If only a single initial condition was provided, reshape output to (nsteps+1, d)
        if nsim == 1:
            X = X[:, 0, :]
        
        return X
    
    def potential(self, x):
        """ Public method to evaluate potential at data points x

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the MD potential at the given positions
        """
        # Conform input to dimension (m, d) and forward to internal method:
        x = self._format_input(x, expected_dim=self.d)
        return self._potential(x)

    def gradient(self, x):
        """Public method to evaluate the potential gradient at data points x.

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m, d)
            values of the potential gradient at the given positions
        """
        # Conform input to dimension (m, d) and forward to internal method:
        x = self._format_input(x, expected_dim=self.d)
        return self._gradient(x)

    def laplacian(self, x):
        """Public method to evaluate the potential Laplacian at data points x.

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the potential Laplacian at the given positions
        """
        # Conform input to dimension (m, d) and forward to internal method:
        x = self._format_input(x, expected_dim=self.d)
        return self._laplacian(x)
        
    
    def _potential(self, x: np.ndarray) -> np.ndarray:
        """ Implements the underlying MD potential

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the MD potential at the given positions
        """
        raise NotImplementedError("Subclasses must override _potential")
    
    def _gradient(self, x: np.ndarray) -> np.ndarray:
        """ Implements the classical MD forces

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m, d)
            values of the MD forces at the given positions
        """
        raise NotImplementedError("Subclasses must override _gradient")
    
    def _laplacian(self, x: np.ndarray) -> np.ndarray:
        """ Implements the classical MD Laplacian

        Parameters
        ----------
        x : np.ndarray (m, d)
            m data points in d dimensions

        Returns
        -------
        np.ndarray (m,)
            values of the MD Laplacian at the given positions
        """
        raise NotImplementedError("Subclasses must override _laplacian")
    
    """-------------------------- Utility Functions --------------------------"""

    def _format_input(self, x: Any, *, expected_dim: int) -> np.ndarray:
        """
        Normalize input to shape (m, expected_dim).

        Scalars become shape (1, 1). For one-dimensional systems, 1-D arrays
        become shape (m, 1); otherwise 1-D arrays become a single point with
        shape (1, d). Higher-dimensional arrays must have the trailing
        dimension of length ``expected_dim``.

        Parameters
        ----------
        x : Any
            Input data to be formatted.
        expected_dim : int
            Expected dimension of the last axis of the input data.

        Returns
        -------
        np.ndarray
            Formatted input data with shape (m, expected_dim).

        """ 
        # Convert input to numpy array:
        try:
            x_arr = np.asarray(x, dtype=np.float64)
        except Exception as e:
            raise ValueError(f"Input x cannot be converted to a numpy array: {e}")
        # If input is scalar, reshape to (1, 1):
        if x_arr.ndim == 0:
            x_arr = x_arr.reshape(1, 1)
        # If the system is one-dimensional, a 1-D array is a batch of scalar samples.
        # Otherwise, a 1-D array is one point in d dimensions.
        elif x_arr.ndim == 1:
            if expected_dim == 1:
                x_arr = x_arr[:, None]
            else:
                x_arr = x_arr[None, :]
        # Raise error if input has more than 2 dimensions:
        elif x_arr.ndim > 2:
            raise ValueError(f"Input x has too many dimensions: {x_arr.ndim}. Expected 0, 1, or 2.")
        # raise error if last dimension does not match expected_dim:
        if x_arr.shape[-1] != expected_dim:
            raise ValueError(f"x has shape {x_arr.shape}; expected (..., {expected_dim}).")
        return x_arr

    def get_parameters(self) -> Dict[str, Any]:
        """Get all public attributes of the potential.

        Returns:
            Dict[str, Any]: A dictionary containing all public attributes and
            public property values.
        """
        params: Dict[str, Any] = {
            key: value
            for key, value in self.__dict__.items()
            if not key.startswith("_")
        }

        # Include values exposed via public @property descriptors.
        for cls in type(self).mro():
            for name, attr in cls.__dict__.items():
                if name.startswith("_") or not isinstance(attr, property):
                    continue
                params[name] = getattr(self, name)

        return params
