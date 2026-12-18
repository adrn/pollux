from abc import abstractmethod
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from ..typing import BatchedDataT


def _check_no_constant_features(scale: jax.Array) -> None:
    """Raise if any feature has zero spread (e.g. a bad detector pixel)."""
    constant_mask = scale == 0
    if jnp.any(constant_mask):
        (bad_idx,) = jnp.where(jnp.atleast_1d(constant_mask))
        msg = (
            f"Found {len(bad_idx)} feature(s) with identical values across all "
            f"samples (e.g., bad detector pixels). These features have zero "
            f"variance and cannot be normalized. Feature indices: "
            f"{bad_idx.tolist()}. Remove or mask these features before "
            "preprocessing."
        )
        raise ValueError(msg)


class AbstractPreprocessor(eqx.Module):
    """Base class for data preprocessors."""

    @classmethod
    @abstractmethod
    def from_data(cls, data: BatchedDataT) -> "AbstractPreprocessor":
        """Compute preprocessing parameters from data."""

    @abstractmethod
    def transform(self, X: BatchedDataT) -> BatchedDataT:
        """Apply preprocessing transform to the input data."""

    @abstractmethod
    def inverse_transform(self, X: BatchedDataT) -> BatchedDataT:
        """Apply inverse preprocessing transform to the input data."""

    @abstractmethod
    def transform_err(self, X_err: BatchedDataT) -> BatchedDataT:
        """Apply preprocessing transform to the input data uncertainties."""

    @abstractmethod
    def inverse_transform_err(self, X_err: BatchedDataT) -> BatchedDataT:
        """Apply inverse preprocessing transform to the input data uncertainties."""

    def select_dimensions(self, key: Any) -> "AbstractPreprocessor":
        """The preprocessor for a subset of the data's dimensions (the last axis).

        Used when an :class:`~pollux.data.OutputData` is indexed by dimension, so that
        the preprocessing parameters stay aligned with the data. Preprocessors whose
        parameters are not per dimension have to override this to say what selecting
        dimensions means for them.
        """
        msg = (
            f"{type(self).__name__} does not implement select_dimensions, so data "
            "carrying it cannot be indexed by dimension."
        )
        raise NotImplementedError(msg)

    # Covariances. These are not abstract, so that a preprocessor written before
    # covariances existed keeps working on diagonal outputs; it only fails if handed a
    # covariance. A preprocessor that is the linear map ``x -> A (x - loc)`` transforms
    # a covariance as ``A Σ A^T``. That covers maps that mix dimensions, so the
    # interface is phrased in full matrices; an elementwise map can also override the
    # Cholesky-factor versions with something cheaper, as ShiftScalePreprocessor does.

    def transform_cov(self, cov: jax.Array) -> jax.Array:
        """Apply the preprocessing transform to covariance matrices ``(N, D, D)``."""
        msg = (
            f"{type(self).__name__} does not implement transform_cov, so it cannot "
            "preprocess an output with per-object covariances."
        )
        raise NotImplementedError(msg)

    def inverse_transform_cov(self, cov: jax.Array) -> jax.Array:
        """Undo the preprocessing transform on covariance matrices ``(N, D, D)``."""
        msg = (
            f"{type(self).__name__} does not implement inverse_transform_cov, so it "
            "cannot unprocess an output with per-object covariances."
        )
        raise NotImplementedError(msg)

    def transform_cov_tril(self, cov_tril: jax.Array) -> jax.Array:
        """Apply the preprocessing transform to lower Cholesky factors ``(N, D, D)``.

        The default goes through the full covariance and refactorizes, which is right
        for any linear preprocessing. Override it when the transformed factor has a
        closed form.
        """
        cov = cov_tril @ jnp.swapaxes(cov_tril, -1, -2)
        return jnp.linalg.cholesky(self.transform_cov(cov))

    def inverse_transform_cov_tril(self, cov_tril: jax.Array) -> jax.Array:
        """Undo the preprocessing transform on lower Cholesky factors ``(N, D, D)``."""
        cov = cov_tril @ jnp.swapaxes(cov_tril, -1, -2)
        return jnp.linalg.cholesky(self.inverse_transform_cov(cov))


class ShiftScalePreprocessor(AbstractPreprocessor):
    """Shift and then scale the data.

    The data are shifted by the specified location parameter `loc` and then scaled by
    the `scale` parameter.

    Use the ``from_data()`` and ``from_data_percentiles()`` class methods to compute the
    preprocessing parameters from specified data. The ``from_data()`` method computes
    the mean and standard deviation of the data along the specified axis, while the
    ``from_data_percentiles()`` method computes the median and the difference between
    the specified percentiles as the scale.

    Examples
    --------
    The default way of computing the preprocessing parameters uses the ``from_data()``
    class method, which computes the mean and standard deviation of the data along
    axis=0:

    >>> import jax.numpy as jnp
    >>> data = jnp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    >>> from pollux.data import ShiftScalePreprocessor
    >>> preprocessor = ShiftScalePreprocessor.from_data(data)
    >>> processed_data = preprocessor.transform(data)
    >>> assert jnp.allclose(jnp.mean(processed_data, axis=0), 0.0, atol=1e-5)
    >>> assert jnp.allclose(jnp.std(processed_data, axis=0), 1.0, atol=1e-5)

    To instead use the mean and standard deviation computed over all axes at the same
    time, set the axis to None:

    >>> preprocessor = ShiftScalePreprocessor.from_data(data, axis=None)
    >>> processed_data = preprocessor.transform(data)
    >>> assert jnp.allclose(processed_data, (data - jnp.mean(data)) / jnp.std(data), atol=1e-5)

    An alternative way of computing the preprocessing parameters uses the
    ``from_data_percentiles()`` class method, which computes the median and the
    difference between the specified percentiles as the scale. Here we will specify
    using (1/2 times) the difference of the 84th and 16th percentile values as the
    scale:

    >>> preprocessor = ShiftScalePreprocessor.from_data_percentiles(
    ...     data, scale_percentiles=(5.0, 95.0)
    ... )
    >>> processed_data = preprocessor.transform(data)
    >>> assert jnp.allclose(jnp.median(processed_data, axis=0), 0.0, atol=1e-4)


    """

    loc: jax.Array = eqx.field(converter=jnp.asarray)
    scale: jax.Array = eqx.field(converter=jnp.asarray)

    @classmethod
    def from_data(cls, data: BatchedDataT, axis: int = 0) -> "ShiftScalePreprocessor":
        """Compute preprocessing parameters from data.

        Parameters
        ----------
        data
            The data to preprocess.
        axis
            The axis along which to compute the mean and standard deviation.
        """
        scale = jnp.std(data, axis=axis)
        _check_no_constant_features(scale)
        return cls(jnp.mean(data, axis=axis), scale)

    @classmethod
    def from_data_percentiles(
        cls,
        data: BatchedDataT,
        loc_percentile: float = 50.0,
        scale_percentiles: tuple[float, float] = (16.0, 84.0),
        axis: int = 0,
    ) -> "ShiftScalePreprocessor":
        """Compute preprocessing parameters from data.

        Parameters
        ----------
        data
            The data to preprocess.
        percentile_low
            The lower percentile to use for computing the scale.
        percentile_high
            The higher / upper percentile to use for computing the scale.
        axis
            The axis along which to compute the mean and standard deviation.
        """
        _scale = (
            jnp.diff(
                jnp.nanpercentile(
                    data,
                    jnp.array(scale_percentiles),
                    axis=axis,
                ),
                axis=0,
            )
            / 2.0
        )[0]
        _check_no_constant_features(jnp.std(data, axis=axis))
        return cls(jnp.nanpercentile(data, loc_percentile, axis=axis), _scale)

    def transform(self, X: BatchedDataT) -> BatchedDataT:
        """Apply preprocessing transform to the input data."""
        return (X - self.loc) / self.scale

    def inverse_transform(self, X: BatchedDataT) -> BatchedDataT:
        """Apply inverse preprocessing transform to the input data."""
        return X * self.scale + self.loc

    def transform_err(self, X_err: BatchedDataT) -> BatchedDataT:
        """Apply preprocessing transform to the input data uncertainties."""
        return X_err / self.scale

    def inverse_transform_err(self, X_err: BatchedDataT) -> BatchedDataT:
        """Apply inverse preprocessing transform to the input data uncertainties."""
        return X_err * self.scale

    def select_dimensions(self, key: Any) -> "ShiftScalePreprocessor":
        """The preprocessor for a subset of the dimensions.

        Per-dimension ``loc`` and ``scale`` are indexed along their last axis; a
        scalar one (from ``axis=None``) applies to every dimension and is kept.
        """

        def pick(x: jax.Array) -> jax.Array:
            return x if jnp.ndim(x) == 0 else x[..., key]

        return ShiftScalePreprocessor(pick(self.loc), pick(self.scale))

    def _scale_column(self) -> jax.Array:
        """The scale as a column, so it multiplies the rows of a ``(D, D)`` matrix."""
        return jnp.atleast_1d(self.scale)[..., :, None]

    def transform_cov(self, cov: jax.Array) -> jax.Array:
        """Apply the preprocessing transform to covariances: ``S^-1 Σ S^-1``."""
        col = self._scale_column()
        return cov / col / jnp.swapaxes(col, -1, -2)

    def inverse_transform_cov(self, cov: jax.Array) -> jax.Array:
        """Undo the preprocessing transform on covariances: ``S Σ S``."""
        col = self._scale_column()
        return cov * col * jnp.swapaxes(col, -1, -2)

    def transform_cov_tril(self, cov_tril: jax.Array) -> jax.Array:
        """Apply the preprocessing transform to Cholesky factors: ``S^-1 L``.

        Scaling the rows of a lower-triangular matrix by positive numbers leaves it
        lower-triangular, so no refactorization is needed.
        """
        return cov_tril / self._scale_column()

    def inverse_transform_cov_tril(self, cov_tril: jax.Array) -> jax.Array:
        """Undo the preprocessing transform on Cholesky factors: ``S L``."""
        return cov_tril * self._scale_column()
