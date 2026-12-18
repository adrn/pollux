"""Utilities for building and repairing per-object covariance matrices."""

__all__ = ["covariance_from_correlations", "regularize_covariance"]

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


def _packed_indices(
    size: int, order: Literal["column_major_upper", "row_major_upper"]
) -> tuple[np.ndarray, np.ndarray]:
    """Row and column indices of the strict upper triangle, in packed order."""
    if order == "row_major_upper":
        return np.triu_indices(size, k=1)
    if order == "column_major_upper":
        # The strict lower triangle in row-major order, transposed, is the strict upper
        # triangle in column-major order: (0,1), (0,2), (1,2), (0,3), ...
        rows, cols = np.tril_indices(size, k=-1)
        return cols, rows
    msg = (
        f"Unknown packing order '{order}': expected 'column_major_upper' or "
        "'row_major_upper'."
    )
    raise ValueError(msg)


def covariance_from_correlations(
    err: ArrayLike,
    packed_corr: ArrayLike,
    order: Literal["column_major_upper", "row_major_upper"] = "column_major_upper",
) -> jax.Array:
    """Covariance matrices from per-element errors and packed correlation coefficients.

    Builds ``Σ = diag(err) · M · diag(err)``, where ``M`` is the correlation matrix whose
    strict upper triangle is given in packed form. This is how Gaia distributes its XP
    coefficient uncertainties, and other surveys do the same.

    Parameters
    ----------
    err
        Errors (standard deviations), shape ``(..., D)``.
    packed_corr
        The strict upper triangle of the correlation matrix, shape ``(..., D(D-1)/2)``.
    order
        How the triangle is packed. ``"column_major_upper"`` (the Gaia convention) walks
        the upper triangle column by column: ``M[0,1], M[0,2], M[1,2], M[0,3], ...``.
        ``"row_major_upper"`` walks it row by row: ``M[0,1], M[0,2], ..., M[1,2], ...``.

    Returns
    -------
    array
        Covariance matrices of shape ``(..., D, D)``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from pollux.data import covariance_from_correlations
    >>> cov = covariance_from_correlations(
    ...     jnp.array([1.0, 2.0, 4.0]), jnp.array([0.25, 0.5, 0.125])
    ... )
    >>> cov.tolist()
    [[1.0, 0.5, 2.0], [0.5, 4.0, 1.0], [2.0, 1.0, 16.0]]
    """
    err = jnp.asarray(err)
    packed_corr = jnp.asarray(packed_corr)
    size = err.shape[-1]
    n_packed = size * (size - 1) // 2
    if packed_corr.shape[-1] != n_packed:
        msg = (
            f"Errors of length {size} need {n_packed} packed correlation coefficients "
            f"(D(D-1)/2), but got {packed_corr.shape[-1]}."
        )
        raise ValueError(msg)

    # A floating dtype even for integer inputs, which would otherwise truncate every
    # correlation coefficient to zero
    dtype = jnp.result_type(err, packed_corr, 1.0)
    err = err.astype(dtype)
    rows, cols = _packed_indices(size, order)
    batch = jnp.broadcast_shapes(err.shape[:-1], packed_corr.shape[:-1])
    corr = jnp.broadcast_to(jnp.eye(size, dtype=dtype), (*batch, size, size))
    packed_corr = jnp.broadcast_to(packed_corr, (*batch, n_packed)).astype(dtype)
    corr = corr.at[..., rows, cols].set(packed_corr)
    corr = corr.at[..., cols, rows].set(packed_corr)
    return err[..., :, None] * corr * err[..., None, :]


def regularize_covariance(cov: ArrayLike, rel_floor: float = 1e-10) -> jax.Array:
    """Floor the eigenvalues of covariance matrices so that they factorize.

    Covariances assembled from rounded or single-precision correlation coefficients can
    have tiny negative eigenvalues, and then the Cholesky factorization that
    :class:`~pollux.data.OutputData` needs fails. This symmetrizes each matrix and
    raises every eigenvalue to at least ``rel_floor`` times that matrix's largest one.

    Pollux never applies this on its own: the data are what the caller passes. Use it
    explicitly, and only on matrices you know to be positive semi-definite up to
    rounding -- it will just as happily "fix" a genuinely wrong one.

    Parameters
    ----------
    cov
        Covariance matrices, shape ``(..., D, D)``.
    rel_floor
        The smallest eigenvalue allowed, relative to the largest of the same matrix.
        It is raised, if need be, to ``10 * D * eps`` for the matrices' floating
        dtype, which is the smallest floor that reliably survives rebuilding the
        matrix in that precision. Integer inputs are promoted to floating point.

    Returns
    -------
    array
        The regularized covariances, of the same shape.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from pollux.data import regularize_covariance
    >>> bad = jnp.array([[1.0, 1.0], [1.0, 1.0 - 1e-7]])  # one negative eigenvalue
    >>> fixed = regularize_covariance(bad, rel_floor=1e-6)
    >>> bool(jnp.all(jnp.linalg.eigvalsh(fixed) > 0))
    True
    """
    cov = jnp.asarray(cov)
    cov = cov.astype(jnp.result_type(cov, 1.0))
    size = cov.shape[-1]
    sym = 0.5 * (cov + jnp.swapaxes(cov, -1, -2))
    eigval, eigvec = jnp.linalg.eigh(sym)

    # Rebuilding the matrix from its eigendecomposition makes rounding errors of order
    # D * eps relative to the largest eigenvalue, so a floor below that -- 1e-10 in
    # float32, say -- would not survive the reconstruction. The floor is raised to a
    # safe multiple of that rounding level for the data's precision.
    min_rel = 10 * size * jnp.finfo(cov.dtype).eps
    floor = jnp.maximum(rel_floor, min_rel) * jnp.max(eigval, axis=-1, keepdims=True)
    eigval = jnp.maximum(eigval, floor)
    out = (eigvec * eigval[..., None, :]) @ jnp.swapaxes(eigvec, -1, -2)
    return 0.5 * (out + jnp.swapaxes(out, -1, -2))
