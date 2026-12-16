import numpy as np
from scipy.linalg import eigh, svd

from py_molkin.util.validation import _validate_real

# SVD whitens feature values; eigendecomposition whitens their Gram matrix.


def whitening_transform_svd(PhiX, tol=1e-4, rmin=0, return_svd=False, complex_valued=False):
    """
    Compute whitening transformation of the mass matrix based on truncated
    singular value decomposition.

    Parameters
    ----------
    PhiX, array(m, n):     functional (lifted) time series, i.e. evalutation of n
                           basis functions at m data points.
    tol, float:             relative truncation threshold for SVD
    rmin, int:             minimal rank to be retained when truncating singular values
    return_svd, bool:      return matrix of right singular vectors of the data matrix
    complex_val, bool:     True if PsiX is complex valued.

    Returns
    ----------
    L, array(n, r):          linear transformation to reduced basis obtained from SVD
    (U, s, V), tuple:        reduced singular values and vectors, if return_svd==True.

    """
    tol = _validate_real(tol, name="tol", minimum=0.0, maximum=1.0, strict_minimum=True)

    # Compute SVD:
    U, s, Vh = svd(PhiX, full_matrices=False)

    # Determine truncation rank and shrink SVD components:
    ind = np.where(s / s[0] >= tol)[0]
    r = np.maximum(ind.shape[0], rmin)
    U = U[:, :r]
    s = s[:r]

    if complex_valued:
        V = Vh[:r, :].conj().T
    else:
        V = Vh[:r, :].T

    # Compute whitening transformation:
    L = V * (s ** (-1))[None, :]

    if return_svd:
        return L, (U, s, V)
    else:
        return L


def whitening_transform_eig(G, tol=1e-8, rmin=0):
    """
    Compute whitening transformation of the mass matrix based on truncated
    eigenvalue decomposition.

    Parameters
    ----------
    G0, array(n,n):     Mass matrix
    tol, float:         cut-off for small singular values of mass matrix.
    rmin, int:          minimal rank to be retained when truncating singular values

    Returns
    ----------
    L, array(n, r):     linear transformation to reduced basis obtained from eigenvalue
                        decomposition
    """
    tol = _validate_real(tol, name="tol", minimum=0.0, maximum=1.0, strict_minimum=True)

    # Eigenvalue decomposition:
    s, U = eigh(G)

    # Sort in decreasing order
    s = s[::-1]
    U = U[:, ::-1]

    # Elminate small singular values:
    ind = np.where(s / s[0] >= tol)[0]

    s = s[ind]
    U = U[:, ind]

    r = np.maximum(ind.shape[0], rmin)
    U = U[:, :r]
    s = s[:r]

    # Compute whitening transformation:
    L = U * (s ** (-0.5))

    return L
