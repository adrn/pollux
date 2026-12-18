__all__ = ["OutputData", "PolluxData"]

import warnings
from typing import TYPE_CHECKING, Any, Union

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
from jax.typing import ArrayLike
from xmmutablemap import ImmutableMap

from ..exceptions import PolluxPreprocessingWarning
from ..typing import BatchedDataT
from .preprocessor import AbstractPreprocessor


class OutputData(eqx.Module):
    """A container for single block of output data.

    This class is used to store data for a single output of a model, such as fluxes for
    a collection of stars, or stellar labels for a set of stars, or other data like
    broadband magnitudes, etc. Each instance of this class should correspond to a single
    output data type (e.g., spectral fluxes should be a separate instance from stellar
    labels).

    The uncertainties are given in one of two ways. ``err`` holds independent Gaussian
    errors, one per element: the likelihood is then a product of univariate normals.
    ``cov`` or ``cov_tril`` instead hold a full covariance matrix per object, for data
    whose errors are correlated across dimensions: the likelihood is then a
    multivariate normal per object. The two are mutually exclusive, and the model's
    error transform for this output has to match (see
    :class:`~pollux.models.transforms.CovScatterTransform`).

    Parameters
    ----------
    data : array-like
        The output data, shape ``(N, D)``.
    err : array-like, optional
        The uncertainties (errors) of the output data, broadcastable to the shape of
        ``data``. Cannot be combined with ``cov`` or ``cov_tril``.
    preprocessor : AbstractPreprocessor, optional
        A preprocessor to apply to the data. For example, this might recenter the data
        on the mean and scale to unit variance (using the ``NormalizePreprocessor``).
        Use the ``.processed`` attribute to check if an instance has already been
        preprocessed.
    processed : bool, optional
        Whether the data are already preprocessed.
    cov : array-like, optional
        Per-object covariance matrices, shape ``(N, D, D)``, symmetric positive
        definite. They are factorized once here, and only the lower Cholesky factor is
        stored (as ``cov_tril``). Factoring fails for a matrix that is not quite
        positive definite -- see :func:`~pollux.data.regularize_covariance`.
    cov_tril : array-like, optional
        Lower Cholesky factors of the per-object covariances, shape ``(N, D, D)``, for
        callers that already have them. Mutually exclusive with ``cov``.
    mask : array-like, optional
        Boolean, shape ``(N,)``: whether each object has data for this output. Masked
        objects (``False``) contribute nothing at all to the fit -- not to the
        likelihood, its gradients, the normal equations, or the curvature -- so their
        values may be anything, ``nan`` included. They are replaced here by harmless
        placeholders (zero data, unit errors, identity covariance), which is what keeps
        a ``nan`` from leaking into a gradient. For an output with per-element errors
        the mask may also be ``(N, D)``, masking individual elements.
    check_symmetric : bool, optional
        Check that ``cov`` is symmetric before factoring it (default True). The
        Cholesky factorization reads only the lower triangle, so an asymmetric input
        would otherwise be used silently.

    Examples
    --------
    Let's assume you have a set of spectra for a collection of 128 stars. The data are
    aligned on the same wavelength grid with 2048 pixels. The data can therefore be
    stored in a 2D array with shape (128, 2048). You also have the errors on the fluxes,
    which are stored in a 2D array with the same shape. You can create an instance of
    ``OutputData`` to store this data. In the example below, we will generate some
    random data to represent this case (for the sake of illustration):

    >>> import jax.numpy as jnp
    >>> import jax.random as jrnd
    >>> from pollux.data import OutputData
    >>> rngs = jrnd.split(jrnd.PRNGKey(0), 2)
    >>> spectra = jrnd.uniform(rngs[0], minval=0, maxval=10, shape=(128, 2048))
    >>> spectra_err = jrnd.uniform(rngs[1], minval=0.1, maxval=1, shape=spectra.shape)
    >>> flux_data = OutputData(data=spectra, err=spectra_err)
    >>> flux_data  # doctest: +ELLIPSIS
    OutputData(data=f...[128,2048], err=f...[128,2048])
    >>> assert flux_data.processed is False

    We did not specify a preprocessor, so the data are not preprocessed even if we call
    ``.preprocess()``. In this case, the processed data should equal the unprocessed
    data:

    >>> tmp = flux_data.preprocess()
    >>> assert tmp.processed
    >>> assert jnp.all(tmp.data == flux_data.data)

    We can instead specify a data preprocessor to rescale and center the input data. For
    this, we use the ``ShiftScalePreprocessor``, which centers the data on the specified
    location and scales the data by default along ``axis=0``:

    >>> from pollux.data import ShiftScalePreprocessor
    >>> flux_data = OutputData(
    ...     data=spectra,
    ...     err=spectra_err,
    ...     preprocessor=ShiftScalePreprocessor.from_data(spectra)
    ... )
    >>> processed_data = flux_data.preprocess()
    >>> assert processed_data.processed
    >>> assert jnp.allclose(jnp.mean(processed_data.data, axis=0), 0.0, atol=1e-5)
    >>> assert jnp.allclose(jnp.std(processed_data.data, axis=0), 1.0, atol=1e-5)

    Correlated errors are given as one covariance matrix per object. Here the second
    object has no data for this output, so it is masked, and its garbage values are
    never used:

    >>> data = jnp.array([[1.0, 2.0], [jnp.nan, jnp.nan]])
    >>> cov = jnp.array([[[1.0, 0.9], [0.9, 1.0]], jnp.full((2, 2), jnp.nan)])
    >>> xp = OutputData(data, cov=cov, mask=jnp.array([True, False]))
    >>> xp.is_mvn
    True
    >>> xp.cov_tril[1].tolist()
    [[1.0, 0.0], [0.0, 1.0]]

    """

    # The defaults are never used by __init__; they are here so that the repr leaves
    # out whatever an instance does not carry.
    data: BatchedDataT = eqx.field(converter=jnp.atleast_2d)
    err: BatchedDataT = eqx.field(
        default_factory=lambda: jnp.array(0.0), converter=jnp.asarray
    )
    preprocessor: AbstractPreprocessor | None = None
    processed: bool = False
    cov_tril: jax.Array | None = None
    mask: jax.Array | None = None

    def __init__(
        self,
        data: ArrayLike,
        err: ArrayLike | None = None,
        preprocessor: AbstractPreprocessor | None = None,
        processed: bool = False,
        *,
        cov: ArrayLike | None = None,
        cov_tril: ArrayLike | None = None,
        mask: ArrayLike | None = None,
        check_symmetric: bool = True,
    ) -> None:
        data = jnp.atleast_2d(jnp.asarray(data))
        n_obj, size = data.shape[0], data.shape[-1]

        if cov is not None and cov_tril is not None:
            msg = "Pass cov or cov_tril, not both: they describe the same covariance."
            raise ValueError(msg)
        has_cov = cov is not None or cov_tril is not None
        if has_cov and err is not None:
            msg = (
                "Pass err (independent per-element errors) or cov / cov_tril (a full "
                "covariance per object), not both."
            )
            raise ValueError(msg)

        err_arr = jnp.asarray(0.0 if err is None else err)
        _check_err_shape(err_arr, data)

        mask_arr = None if mask is None else _validate_mask(mask, data, has_cov)

        tril = None
        if has_cov:
            matrix = jnp.asarray(cov if cov is not None else cov_tril)
            # Integer matrices are promoted before anything else: the symmetry check
            # and the Cholesky factorization both need a floating dtype
            matrix = matrix.astype(jnp.result_type(matrix, 1.0))
            _check_cov_shape(
                matrix, n_obj, size, "cov" if cov is not None else "cov_tril"
            )
            if mask_arr is not None:
                # Before factoring, so a garbage matrix never reaches the Cholesky
                eye = jnp.eye(size, dtype=matrix.dtype)
                matrix = jnp.where(mask_arr[:, None, None], matrix, eye)
            if cov is not None:
                if check_symmetric:
                    _check_symmetric(matrix)
                # Without the check, the docs promise the lower triangle is used as
                # given; JAX would otherwise average it with the upper triangle
                tril = jnp.linalg.cholesky(matrix, symmetrize_input=check_symmetric)
                _check_factorized(tril, "cov")
            else:
                tril = matrix
                _check_lower_triangular(tril)
                _check_factorized(tril, "cov_tril")

        if mask_arr is not None:
            row = mask_arr[:, None] if mask_arr.ndim == 1 else mask_arr
            data = jnp.where(row, data, 0.0)
            if err is not None:
                # Broadcast first: errors given per dimension or per object, e.g. (D,)
                # or (N, 1), still have to be sanitized element by element under an
                # (N, D) mask
                err_arr = jnp.where(row, jnp.broadcast_to(err_arr, data.shape), 1.0)

        self.data = data
        self.err = err_arr
        self.preprocessor = preprocessor
        self.processed = processed
        self.cov_tril = tril
        self.mask = mask_arr

    @property
    def is_mvn(self) -> bool:
        """Whether this output carries a full covariance per object."""
        return self.cov_tril is not None

    @property
    def cov(self) -> jax.Array | None:
        """The per-object covariance matrices, rebuilt from ``cov_tril``.

        This allocates a new ``(N, D, D)`` array on every access; the fit itself only
        ever uses the Cholesky factor.
        """
        if self.cov_tril is None:
            return None
        return self.cov_tril @ jnp.swapaxes(self.cov_tril, -1, -2)

    def _replace(self, **changes: Any) -> "OutputData":
        """A copy with some fields replaced, re-validated through ``__init__``."""
        fields: dict[str, Any] = {
            "data": self.data,
            "err": None if self.is_mvn else self.err,
            "preprocessor": self.preprocessor,
            "processed": self.processed,
            "cov_tril": self.cov_tril,
            "mask": self.mask,
        }
        fields.update(changes)
        return OutputData(**fields)

    def preprocess(self) -> "OutputData":
        """Preprocess the data using the preprocessor."""
        if self.processed:
            return self

        if self.preprocessor is None:
            return self._replace(preprocessor=None, processed=True)

        return self._replace(
            data=self.preprocessor.transform(self.data),
            err=None if self.is_mvn else self.preprocessor.transform_err(self.err),
            cov_tril=(
                self.preprocessor.transform_cov_tril(self.cov_tril)
                if self.cov_tril is not None
                else None
            ),
            processed=True,
        )

    def unprocess(
        self, data: Union[BatchedDataT, "OutputData", None] = None
    ) -> "OutputData":
        """Unprocess the data using the preprocessor.

        Parameters
        ----------
        data
            The data to unprocess. If None, the instance's data will be unprocessed.
        """
        if data is None:
            data = self
        elif not isinstance(data, OutputData):
            # A bare array is assumed to already be in processed space
            data = OutputData(data=data, processed=True)

        if not data.processed:
            msg = "Data is not processed, so it cannot be unprocessed"
            raise ValueError(msg)

        if self.preprocessor is None:
            return data._replace(preprocessor=None, processed=False)

        return data._replace(
            data=self.preprocessor.inverse_transform(data.data),
            err=None
            if data.is_mvn
            else self.preprocessor.inverse_transform_err(data.err),
            cov_tril=(
                self.preprocessor.inverse_transform_cov_tril(data.cov_tril)
                if data.cov_tril is not None
                else None
            ),
            preprocessor=self.preprocessor,
            processed=False,
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, key: int | slice | ArrayLike) -> "OutputData":
        """Get a slice of the data. This preserves the preprocessor instance.

        The errors, covariances, and mask are sliced along the same (first) axis, so
        they stay aligned with the data.

        Parameters
        ----------
        key : int, slice, or array-like
            The indexing key

        Returns
        -------
        OutputData
            A new OutputData instance with the sliced data
        """
        # A tuple selects objects and then dimensions. Only the object part applies to
        # a per-object mask; for a covariance, selecting dimensions means taking the
        # marginal covariance of those dimensions and refactoring it.
        obj_key = key[0] if isinstance(key, tuple) else key
        dim_key = key[1:] if isinstance(key, tuple) else ()
        if len(dim_key) > 1:
            msg = f"Expected at most two indices (objects, dimensions), got {key!r}"
            raise IndexError(msg)
        # A single integer (Python, numpy or JAX) becomes a length-1 slice, so neither
        # the object axis nor the dimension axis is dropped
        obj_key = _keep_axis(obj_key)
        dim_key = tuple(_keep_axis(k) for k in dim_key)

        # Objects first, then dimensions, applied one after the other. Two index
        # arrays are *not* paired element by element as numpy would: that would pick
        # single elements, which cannot be squared with a covariance per object.
        def take(arr: jax.Array) -> jax.Array:
            out = arr[obj_key]
            return out[:, dim_key[0]] if dim_key else out

        mask = None
        if self.mask is not None:
            mask = self.mask[obj_key] if self.mask.ndim == 1 else take(self.mask)

        preprocessor = self.preprocessor
        if dim_key and preprocessor is not None:
            preprocessor = preprocessor.select_dimensions(dim_key[0])

        if self.cov_tril is not None:
            tril = self.cov_tril[obj_key]
            cov_kw: dict[str, Any] = {"cov_tril": tril}
            if dim_key:
                # The marginal covariance of the selected dimensions, refactored
                cols = dim_key[0]
                cov = tril @ jnp.swapaxes(tril, -1, -2)
                cov_kw = {"cov": cov[:, cols, :][:, :, cols], "check_symmetric": False}
            return OutputData(
                data=take(self.data),
                preprocessor=preprocessor,
                processed=self.processed,
                mask=mask,
                **cov_kw,
            )

        if self.err.shape != self.data.shape:
            err = jnp.broadcast_to(self.err, self.data.shape)
        else:
            err = self.err
        return OutputData(
            data=take(self.data),
            err=take(err),
            preprocessor=preprocessor,
            processed=self.processed,
            mask=mask,
        )


def _is_integer_scalar(key: Any) -> bool:
    """Whether an index is a single integer: a Python, numpy or 0-d JAX one."""
    if isinstance(key, bool):
        return False
    if isinstance(key, int):
        return True
    return (
        hasattr(key, "dtype")
        and jnp.ndim(key) == 0
        and jnp.issubdtype(key.dtype, jnp.integer)
    )


def _keep_axis(key: Any) -> Any:
    """An integer index as a length-1 slice; anything else unchanged."""
    if not _is_integer_scalar(key):
        return key
    if isinstance(key, jax.Array):
        # A JAX scalar may be traced (indexing inside jit or vmap), so it cannot be
        # turned into a Python int; a length-1 index array keeps the axis just the same
        return jnp.reshape(key, (1,))
    idx = int(key)
    return slice(idx, idx + 1 or None)


def _is_concrete(x: jax.Array) -> bool:
    """Whether an array has values to inspect, as opposed to being traced under jit."""
    return not isinstance(x, jax.core.Tracer)


def _check_err_shape(err: jax.Array, data: jax.Array) -> None:
    msg = (
        "Data and error arrays must have the same shape, or error array must "
        "be broadcastable to the shape of the input data."
    )
    try:
        is_broadcastable = jnp.broadcast_shapes(err.shape, data.shape) == data.shape
    except Exception as e:
        raise ValueError(msg) from e
    if not is_broadcastable:
        raise ValueError(msg)


def _validate_mask(mask: ArrayLike, data: jax.Array, has_cov: bool) -> jax.Array:
    mask_arr = jnp.asarray(mask)
    if mask_arr.dtype != jnp.bool_:
        msg = f"mask must be boolean, got dtype {mask_arr.dtype}"
        raise TypeError(msg)
    allowed = [(data.shape[0],)]
    if not has_cov:
        allowed.append(data.shape)
    if mask_arr.shape not in allowed:
        what = "(N,)" if has_cov else "(N,) or (N, D)"
        msg = (
            f"mask must have shape {what} = {' or '.join(map(str, allowed))}, got "
            f"{mask_arr.shape}."
        )
        if has_cov and mask_arr.shape == data.shape:
            msg += (
                " An output with a full covariance can only be masked per object: "
                "dropping single elements would mean marginalizing the covariance."
            )
        raise ValueError(msg)
    return mask_arr


def _check_cov_shape(matrix: jax.Array, n_obj: int, size: int, name: str) -> None:
    if matrix.ndim != 3 or matrix.shape[-1] != matrix.shape[-2]:
        msg = (
            f"{name} must be a stack of square matrices with shape (N, D, D), got "
            f"{matrix.shape}."
        )
        raise ValueError(msg)
    if matrix.shape != (n_obj, size, size):
        msg = (
            f"{name} has shape {matrix.shape}, but the data have shape "
            f"({n_obj}, {size}), so it must be ({n_obj}, {size}, {size})."
        )
        raise ValueError(msg)


def _check_symmetric(cov: jax.Array) -> None:
    if not _is_concrete(cov):
        return
    # Per object: one large covariance must not hide an asymmetric small one
    scale = jnp.max(jnp.abs(cov), axis=(-2, -1))
    asym_per_obj = jnp.max(jnp.abs(cov - jnp.swapaxes(cov, -1, -2)), axis=(-2, -1))
    tol = 1e3 * jnp.finfo(cov.dtype).eps * scale
    bad = asym_per_obj > tol
    if jnp.any(bad):
        asym = jnp.max(jnp.where(bad, asym_per_obj, 0.0))
        msg = (
            f"cov is not symmetric (largest |cov - cov^T| = {float(asym):.3g}). "
            "Symmetrize it first, or pass check_symmetric=False to factor its lower "
            "triangle as is."
        )
        raise ValueError(msg)


def _check_lower_triangular(tril: jax.Array) -> None:
    """Raise if a Cholesky factor has anything above its diagonal.

    The multivariate normal reads only the lower triangle, so a full matrix passed as
    ``cov_tril`` -- a covariance by mistake, or an upper factor -- would silently be
    treated as a different covariance.
    """
    if not _is_concrete(tril):
        return
    upper = jnp.triu(tril, k=1)
    if jnp.any(upper != 0):
        n_bad = int(jnp.sum(jnp.any(upper != 0, axis=(-2, -1))))
        msg = (
            f"cov_tril must be lower-triangular, but {n_bad} object(s) have nonzero "
            "entries above the diagonal. Pass a covariance as cov= instead, or "
            "transpose an upper Cholesky factor."
        )
        raise ValueError(msg)


def _check_factorized(tril: jax.Array, name: str) -> None:
    if not _is_concrete(tril):
        return
    diag = jnp.diagonal(tril, axis1=-2, axis2=-1)
    bad = ~jnp.all(jnp.isfinite(tril), axis=(-2, -1)) | jnp.any(diag <= 0, axis=-1)
    n_bad = int(jnp.sum(bad))
    if n_bad:
        (idx,) = jnp.nonzero(bad)
        shown = idx[:10].tolist()
        msg = (
            f"{n_bad} object(s) have a {name} that is not positive definite (or "
            f"contains non-finite values), e.g. at indices {shown}. "
        )
        if name == "cov":
            msg += (
                "Covariances built from rounded correlations can have tiny negative "
                "eigenvalues: see pollux.data.regularize_covariance. "
            )
        msg += "Objects with no data for this output should be masked instead."
        raise ValueError(msg)


class PolluxData(ImmutableMap[str, OutputData]):
    def __init__(self, **kwargs: OutputData) -> None:  # noqa: ARG002
        """A data container for observed outputs from a Pollux model.

        For example, this could be the observed fluxes, labels, and errors for a set of
        stars.

        Parameters
        ----------
        **kwargs
            The output data to store. Each keyword argument should be a string key
            corresponding to the name of the output data, and the value should be an
            OutputData instance.

        """
        # ImmutableMap (a frozendict) is filled in __new__.
        self._validate()

    def __getitem__(self, key: slice | ArrayLike | str) -> Union["OutputData", Any]:
        if isinstance(key, str):
            return super().__getitem__(key)
        return self.__class__(**{name: output[key] for name, output in self.items()})

    def _validate(self) -> None:
        for name, output in self.items():
            if not TYPE_CHECKING and not isinstance(output, OutputData):
                msg = (
                    f"Output data must be instances of OutputData, not {type(output)} "
                    f"(invalid key: {name})"
                )
                raise ValueError(msg)

            if len(output) != len(self):
                msg = (
                    "All output data must have the same length along axis=0 (invalid "
                    f"key: {name})"
                )
                raise ValueError(msg)

    def preprocess(self) -> "PolluxData":
        """Preprocess all output data."""
        return self.__class__(
            **{name: output.preprocess() for name, output in self.items()}
        )

    def unprocess(
        self, data: Union["PolluxData", dict[str, BatchedDataT], None] = None
    ) -> "PolluxData":
        """Unprocess all output data.

        Parameters
        ----------
        data
            Data to unprocess. If None, unprocess self. Must have the same keys
            as this instance.
        """
        data = data or self

        if set(self.keys()) != set(data.keys()):
            msg = "Data to unprocess must have the same keys as the instance"
            raise ValueError(msg)

        return self.__class__(
            **{name: self[name].unprocess(data[name]) for name in self}
        )

    def __len__(self) -> int:
        return len(next(iter(self.values())).data)


def warn_if_unprocessed(data: PolluxData, caller: str) -> None:
    """Warn when fitting data that carries a preprocessor it has not been through.

    Attaching a preprocessor and then forgetting to call :meth:`PolluxData.preprocess`
    is a quiet failure: the fit runs, but the model sees the raw values while the priors
    and any fitted scatter are specified on the preprocessed scale. Nothing downstream
    can detect it, so it is caught here, at the point the data enter a fit.

    Parameters
    ----------
    data
        The data about to be fitted.
    caller
        Name of the fitting entry point, used in the message.
    """
    pending = [
        name
        for name, output in data.items()
        if not output.processed and output.preprocessor is not None
    ]
    if not pending:
        return

    msg = (
        f"{caller} was given data whose output(s) {sorted(pending)} carry a "
        "preprocessor but have not been preprocessed. Call data.preprocess() first, "
        "or the model will fit the raw values while the priors and any fitted scatter "
        "assume the preprocessed scale."
    )
    warnings.warn(msg, PolluxPreprocessingWarning, stacklevel=3)
