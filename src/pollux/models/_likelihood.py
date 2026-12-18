"""The Gaussian likelihood of one output, for diagonal errors and full covariances alike.

Every part of a fit that touches the likelihood -- the closed-form solves, the loss that
measures convergence, the Laplace curvature -- goes through the helpers here, so the
two error models are handled in exactly one place. The numpyro model in
:meth:`~pollux.models.LVM.setup_numpyro` builds the same likelihood out of numpyro
distributions.

An output's errors as the model sees them (after its err_transform) are a
:class:`WeightOperator`: elementwise inverse variances for an output with ``err``, or
per-object lower Cholesky factors for an output with ``cov`` / ``cov_tril``. Precision
matrices are never formed; everything is done with triangular solves.

Masked objects contribute exactly zero. Their data and covariances were replaced by
placeholders when the :class:`~pollux.data.OutputData` was built, so every quantity
computed for them is finite, and their contribution is then dropped with ``where``
rather than multiplied by zero -- a ``0 * nan`` in a gradient is still ``nan``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve, solve_triangular

from .transforms import AbstractMultiTransform, AbstractTransform, NoOpTransform

if TYPE_CHECKING:
    from ..data import PolluxData
    from .lvm import LVM


class WeightOperator(NamedTuple):
    """An output's errors as the likelihood uses them.

    Exactly one of ``ivar`` and ``tril`` is set.

    Attributes
    ----------
    ivar
        Elementwise inverse variances ``(N, D)``, for an output with per-element
        errors. A mask is folded in: masked elements have zero weight.
    tril
        Lower Cholesky factors ``(N, D, D)`` of the per-object covariances, for an
        output with a full covariance.
    mask
        The output's mask, ``(N,)`` or ``(N, D)``, or None if nothing is masked.
    """

    ivar: jax.Array | None = None
    tril: jax.Array | None = None
    mask: jax.Array | None = None

    @property
    def is_mvn(self) -> bool:
        return self.tril is not None

    def ivar_or_raise(self) -> jax.Array:
        """``ivar``, for code that has already established this is a diagonal output."""
        if self.ivar is None:
            msg = "This output has a full covariance, not elementwise inverse variances"
            raise ValueError(msg)
        return self.ivar


def error_model_kind(transform: AbstractTransform) -> str | None:
    """What an err_transform acts on: ``"err"``, ``"cov"``, or None if either.

    A :class:`~pollux.models.transforms.NoOpTransform` passes anything through, so it
    fits both kinds of output. A sequence takes the kind of its members, which must
    agree.
    """
    if type(transform) is NoOpTransform:
        return None
    if isinstance(transform, AbstractMultiTransform):
        kinds = {error_model_kind(t) for t in transform.transforms} - {None}
        if len(kinds) > 1:
            msg = (
                f"The err_transform {type(transform).__name__} mixes transforms acting "
                "on per-element errors with ones acting on covariances."
            )
            raise ValueError(msg)
        return kinds.pop() if kinds else None
    return transform.acts_on


def check_error_model(model: LVM, data: PolluxData, output_name: str) -> None:
    """Raise if an output's err_transform does not match the kind of errors it has.

    A per-element transform applied to a stack of Cholesky factors would broadcast
    without complaint and return nonsense, so the mismatch has to be caught up front.
    """
    transform = model.outputs[output_name].err_transform
    kind = error_model_kind(transform)
    has_cov = data[output_name].is_mvn
    name = type(transform).__name__

    if has_cov and kind == "err":
        msg = (
            f"Output '{output_name}' has data with a full covariance per object "
            f"(cov / cov_tril), but its err_transform {name} acts on per-element "
            "errors. Register the output with a covariance error transform instead, "
            "e.g. pollux.models.transforms.CovScatterTransform for a fitted intrinsic "
            "scatter, or CovNoOpTransform for none. The Lux and Cannon architectures "
            f"do this when given covariance_outputs=['{output_name}']."
        )
        raise ValueError(msg)
    if not has_cov and kind == "cov":
        msg = (
            f"Output '{output_name}' has per-element errors (err), but its "
            f"err_transform {name} acts on per-object covariances. Pass the data "
            "with cov= or cov_tril=, or use a per-element error transform such as "
            "ScatterTransform."
        )
        raise ValueError(msg)


def _err_params(params: dict[str, Any], output_name: str) -> Any:
    return params.get(output_name, {}).get("err", {})


def _apply_err_transform(transform: AbstractTransform, x: jax.Array, pars: Any) -> Any:
    if isinstance(pars, dict):
        return transform.apply(x, **pars)
    return transform.apply(x, *pars)


def weight_operator(
    model: LVM, data: PolluxData, output_name: str, params: dict[str, Any]
) -> WeightOperator:
    """An output's errors as the *model* sees them, i.e. through its err_transform.

    The err_transform is part of the model -- intrinsic scatter added in quadrature,
    a scale factor on reported uncertainties -- so the weights have to come through
    it rather than from the raw errors. Weighting by the raw errors while another block
    fits the scatter would leave the two blocks minimizing different objectives, and
    block coordinate descent only converges when they share one.

    Where the err parameters are not available yet -- e.g. initial_params supplied
    without them -- the reported errors are used as the best guess to hand. For an
    output with per-element errors, unit weights are used where none were given at all.
    """
    check_error_model(model, data, output_name)
    output_data = data[output_name]
    transform = model.outputs[output_name].err_transform
    pars = _err_params(params, output_name)

    if output_data.cov_tril is not None:
        try:
            tril = _apply_err_transform(transform, output_data.cov_tril, pars)
        except RuntimeError:
            tril = output_data.cov_tril
        return WeightOperator(tril=tril, mask=output_data.mask)

    try:
        err = _apply_err_transform(transform, output_data.err, pars)
    except RuntimeError:
        err = output_data.err

    # "No errors given" is judged on the unmasked elements only: masked rows carry a
    # placeholder error of 1, which would otherwise hide an all-zero err column
    given = (
        err
        if output_data.mask is None
        else jnp.where(_elementwise_mask(output_data.mask), err, 0.0)
    )
    ivar = jnp.ones_like(output_data.data) if jnp.all(given <= 0) else 1.0 / err**2

    if output_data.mask is not None:
        ivar = jnp.where(_elementwise_mask(output_data.mask), ivar, 0.0)
    return WeightOperator(ivar=ivar, mask=output_data.mask)


def _elementwise_mask(mask: jax.Array) -> jax.Array:
    """A per-object ``(N,)`` mask as a column, so it broadcasts against ``(N, D)``."""
    return mask[..., None] if mask.ndim == 1 else mask


def has_data(op: WeightOperator, n_obj: int) -> jax.Array:
    """Boolean ``(N,)``: whether each object has any unmasked data in this output."""
    if op.mask is None:
        return jnp.ones(n_obj, dtype=bool)
    return op.mask if op.mask.ndim == 1 else jnp.any(op.mask, axis=-1)


def apply_precision(op: WeightOperator, x: jax.Array) -> jax.Array:
    """``Σ⁻¹ x`` for each object, with masked objects (or elements) set to zero.

    ``x`` is ``(N, D)``. For a full covariance this is a Cholesky solve, two triangular
    solves per object; the precision matrix itself is never formed.
    """
    if op.tril is None:
        return op.ivar_or_raise() * x
    out = cho_solve((op.tril, True), x[..., None])[..., 0]
    if op.mask is not None:
        out = jnp.where(op.mask[..., None], out, 0.0)
    return out


def whiten(op: WeightOperator, r: jax.Array) -> jax.Array:
    """``L⁻¹ r`` for a full covariance, ``r / err`` for per-element errors.

    The squared norm of the result is ``rᵀ Σ⁻¹ r``. Masked objects come back as zero.
    Works for any leading batch shape, including a single object (``r`` of shape
    ``(D,)``, ``tril`` of ``(D, D)``).
    """
    if op.tril is None:
        return r * jnp.sqrt(op.ivar_or_raise())
    w = solve_triangular(op.tril, r[..., None], lower=True)[..., 0]
    if op.mask is not None:
        w = jnp.where(op.mask[..., None], w, 0.0)
    return w


def chi2(op: WeightOperator, r: jax.Array) -> jax.Array:
    """``Σ rᵀ Σ⁻¹ r`` summed over everything in ``r``, masked parts excluded."""
    if op.tril is None:
        # Not via whiten: this is the expression the diagonal path has always used,
        # and keeping it keeps those fits' numbers unchanged to the last digit
        return jnp.sum(r**2 * op.ivar_or_raise())
    return jnp.sum(whiten(op, r) ** 2)


def neg_log_likelihood(op: WeightOperator, r: jax.Array) -> jax.Array:
    """Gaussian negative log-likelihood of residuals ``r``, less ``log 2π`` terms.

    ``0.5 Σ_i [r_iᵀ Σ_i⁻¹ r_i + log det Σ_i]``, with the log-determinant taken from the
    Cholesky diagonal. The normalization is kept because it is only constant when the
    errors are: with an err_transform fitting a scatter, dropping it would let the loss
    fall without bound as the modelled scatter grows.
    """
    if op.tril is None:
        ivar = op.ivar_or_raise()
        if op.mask is None:
            return 0.5 * jnp.sum(r**2 * ivar - jnp.log(ivar))
        keep = jnp.broadcast_to(_elementwise_mask(op.mask), ivar.shape)
        log_ivar = jnp.where(keep, jnp.log(jnp.where(keep, ivar, 1.0)), 0.0)
        return 0.5 * jnp.sum(r**2 * ivar - log_ivar)

    w = whiten(op, r)
    logdet = 2 * jnp.sum(jnp.log(jnp.diagonal(op.tril, axis1=-2, axis2=-1)), axis=-1)
    if op.mask is not None:
        logdet = jnp.where(op.mask, logdet, 0.0)
    return 0.5 * (jnp.sum(w**2) + jnp.sum(logdet))
