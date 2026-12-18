"""Iterative optimization strategies for latent variable models.

This module provides an alternating/block coordinate descent optimization scheme
that exploits the structure of an LVM for faster convergence.
"""

from __future__ import annotations

__all__ = [
    "IterativeOptimizationResult",
    "ParameterBlock",
    "default_blocks",
    "optimize_iterative",
]

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta
from numpyro.infer.initialization import init_to_value
from tqdm.auto import tqdm

from .._linalg import box_constrained_normal_equations, weighted_least_squares
from .._priors import prior_term
from ..data import PolluxData
from ..data.data import warn_if_unprocessed
from ..exceptions import PolluxLinearizationWarning
from ._likelihood import (
    apply_precision,
    neg_log_likelihood,
    weight_operator,
)
from .transforms import (
    AbstractTransform,
    AffineTransform,
    LinearTransform,
    TransformSequence,
)

if TYPE_CHECKING:
    from .lvm import LVM


@dataclass
class ParameterBlock:
    """Specification for a block of parameters to optimize together.

    This allows fine-grained control over which parameters are optimized in each
    iteration step and how they are optimized.

    Parameters
    ----------
    name
        Name of the parameter block (for logging and identification).
    params
        Which parameters to include. Can be:
        - ``"latents"``: Optimize latent vectors
        - ``"output_name"``: Optimize all parameters for a specific output
        - ``"output_name:data"``: Optimize only data transform parameters
        - ``"output_name:err"``: Optimize only error transform parameters
    optimizer
        The optimizer to use for this block. If ``"least_squares"``, uses a closed-form
        weighted least squares solution (only valid for linear models).
        If None, uses numpyro SVI with ``numpyro.optim.Adam`` at ``step_size=1e-3``
        by default. Pass a different optimizer class and/or set ``optimizer_kwargs``
        to override.
    optimizer_kwargs
        Keyword arguments to pass to the optimizer constructor. When ``optimizer``
        is None (i.e., Adam is used), the default is ``{"step_size": 1e-3}``; any
        keys provided here override that default. Ignored when using
        ``"least_squares"``.
    num_steps
        Number of optimization steps for this block (for SVI optimizers).
        Ignored for least_squares.

    Examples
    --------
    Optimize latents with least squares (fast, closed-form):

    >>> latent_block = ParameterBlock(
    ...     name="latents",
    ...     params="latents",
    ...     optimizer="least_squares",
    ... )

    Optimize flux parameters with Adam and custom learning rate:

    >>> flux_block = ParameterBlock(  # doctest: +SKIP
    ...     name="flux",
    ...     params="flux:data",
    ...     optimizer=numpyro.optim.Adam,
    ...     optimizer_kwargs={"step_size": 1e-3},
    ...     num_steps=1000,
    ... )

    Fit several parameter groups together in one block, by naming more than one spec.
    Take a flux output with both a linear ``data`` transform and a fitted scatter in
    its ``err`` transform: by default those are two separate blocks, cycled one after
    the other, and ``flux:data`` gets an exact least-squares solve while ``flux:err``
    gets SVI. Naming both in a single block optimizes them *jointly* with SVI instead:

    >>> joint = ParameterBlock(  # doctest: +SKIP
    ...     name="flux",
    ...     params=["flux:data", "flux:err"],
    ...     num_steps=2000,
    ...     optimizer_kwargs={"step_size": 1e-2},
    ... )
    >>> result = model.optimize_iterative(  # doctest: +SKIP
    ...     data, blocks=["latents", joint, "label:data"]
    ... )

    Naming the output on its own is equivalent and shorter -- ``params="flux"`` covers
    both ``flux:data`` and ``flux:err``.

    This is worth trying when the coefficients and the scatter are coupled tightly
    enough that alternating between them converges slowly, since each one's optimum
    depends on the other. It is not automatically better, though: joining them gives
    up the exact solve that ``flux:data`` would have had on its own, in exchange for
    gradient descent on both. Compare ``result.losses_per_cycle[-1]`` against the
    default before keeping it.

    """

    name: str
    params: str | list[str]
    optimizer: Literal["least_squares"] | type | None = None
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)
    num_steps: int = 1000

    @property
    def params_list(self) -> list[str]:
        """``params`` as a list, whether one spec or several were given."""
        return [self.params] if isinstance(self.params, str) else self.params


@dataclass
class IterativeOptimizationResult:
    """Result of iterative optimization.

    Parameters
    ----------
    params
        The optimized parameters in unpacked format.
    losses_per_cycle
        List of loss values at the end of each cycle.
    n_cycles
        Number of full cycles completed.
    converged
        Whether the loss stopped changing, by the ``tol`` test in
        :func:`optimize_iterative`. This says the fit stopped moving, not that where
        it stopped is any good: every block solve is exact, so alternating them
        reaches a stationary point in few cycles with nothing to push it off one. An
        under-determined fit can report ``True`` after a cycle or two at a useless
        answer, and be right to.
    blocks
        The parameter blocks as they were actually run, after checking which ones
        could use a closed-form solve. Inspect ``block.optimizer`` to see what each
        block got: ``"least_squares"`` for the exact solve, anything else for SVI.

    """

    params: dict[str, Any]
    losses_per_cycle: list[float]
    n_cycles: int
    converged: bool
    blocks: list[ParameterBlock] = field(default_factory=list)


def _split_param_layer(
    transform: AbstractTransform,
) -> tuple[TransformSequence | None, LinearTransform | AffineTransform] | None:
    """Split a transform into a parameter-free prefix and a trailing linear layer.

    The per-output-dimension least squares solve needs two things: the features
    arriving at the linear layer, and the layer itself. Running the prefix forward
    supplies the features, so it does not matter what the prefix *is* -- a latent
    slice, polynomial features, anything -- as long as it carries no parameters of
    its own to solve for.

    Returns ``(prefix, layer)``, with ``prefix`` None when the transform is already
    a bare linear layer, or None when the transform cannot be solved this way.

    The solve reads the layer's parameters, and writes the answer back, by the names
    ``"A"`` for the matrix and ``"b"`` for the bias -- and it relies on the bias
    occupying the appended column of the design matrix. Those names normally come from
    :class:`~pollux.models.transforms.LinearTransform` and
    :class:`~pollux.models.transforms.AffineTransform`, but a caller can pass a
    different ``transform`` function to either, in which case the parameter names come
    from *that* function's signature and no longer match. So the names are checked here
    rather than assumed: a layer that does not use them is refused, and the block falls
    back to an optimizer that reads parameters generically.
    """
    if isinstance(transform, (LinearTransform, AffineTransform)):
        return (None, transform) if _has_solvable_names(transform) else None

    if not isinstance(transform, TransformSequence):
        return None

    *head, last = transform.transforms
    if not head or not isinstance(last, (LinearTransform, AffineTransform)):
        return None

    # Parameters anywhere but the last layer would be silently left unoptimized
    if any(transform.names_nested[:-1]):
        return None

    if not _has_solvable_names(last):
        return None

    return TransformSequence(tuple(head)), last


def _has_solvable_names(layer: LinearTransform | AffineTransform) -> bool:
    """Whether the layer's parameters are the ``A`` (and ``b``) the solve expects."""
    expected = ("A", "b") if "b" in layer.shapes else ("A",)
    return tuple(layer._param_names) == expected


#: Relative tolerance for deciding that a prediction map is affine in the latents.
#: A composition of linear primitives reproduces its own linearization bitwise, while
#: a nonlinearity contributing 1e-4 of the signal shows up at ~1e-4, so anything in
#: 1e-6..1e-5 separates the two by orders of magnitude.
_AFFINE_RTOL = 1e-6


def _rows_are_independent(jvp: Callable[[jax.Array], jax.Array], shape: tuple) -> bool:
    """Whether each object's prediction depends only on its own latents.

    The per-object normal equations assume a block-diagonal Jacobian, one block per
    object. A transform written with ``vmap=False`` can quietly break that:
    ``z - z.mean(axis=0)`` is perfectly affine and passes every affineness probe, but
    couples every object to every other, and the solve would then return confident
    nonsense rather than refusing.

    Push a tangent supported on every other object through the Jacobian. If the rows
    are independent the response is supported on the same rows; any global reduction
    -- a mean, a sum, a normalization -- leaks outside them and is caught. A coupling
    between two objects that happen to fall on the same side of the split would slip
    through, but transforms couple objects globally or not at all in practice.
    """
    inside = (jnp.arange(shape[0]) % 2 == 0)[:, None]
    tangent = jnp.where(inside, jax.random.normal(jax.random.PRNGKey(2), shape), 0.0)
    response = jvp(tangent)
    leaked = jnp.abs(jnp.where(inside, 0.0, response)).max()
    return bool(leaked <= _AFFINE_RTOL * jnp.abs(response).max())


def _linearize_latents(
    f: Callable[[jax.Array], jax.Array],
    z0: jax.Array,
    probes: tuple[jax.Array, ...],
) -> tuple[jax.Array, Any, Any] | str:
    """Linearize a prediction map in the latents, or say why it cannot be used.

    Returns ``(c, jvp, vjpT)`` with ``f(z) == jvp(z) + c``, where ``jvp`` applies the
    effective design matrix ``J`` and ``vjpT`` applies its transpose, or a string
    describing why this map is not usable for a closed-form solve. ``J`` is never
    materialized: for spectra-sized outputs it would be ``latent_size`` copies of the
    data, while ``jvp``/``vjpT`` keep every temporary the size of one output array.

    :func:`jax.linearize` never fails -- handed a nonlinear function it returns the
    tangent plane, which would be silently wrong to use as a design matrix. So the
    verdict comes from testing the defining property, ``f(z) == f(0) + J z``, at the
    given probe points. That is one-sided: an affine map reproduces its linearization
    exactly and can never be wrongly refused, while a nonlinear one could in principle
    slip through by touching its tangent plane exactly where we look. See the
    "Closed-form solves, found by linearization" page in the documentation for why
    that is unlikely enough to rely on.

    Affine is necessary but not sufficient: the solve also needs each object's
    prediction to depend only on its own latents, which :func:`_rows_are_independent`
    checks. Being affine says nothing about that -- centering the latents across
    objects is affine and violates it.

    Note that both verdicts are properties of ``f``, which has the *current*
    parameters bound into it. A transform can be affine in the latents at one set of
    parameter values and not at another, so neither answer is settled for good.
    """
    c, jvp = jax.linearize(f, z0)

    for probe in probes:
        pred = f(probe)
        residual = jnp.abs(pred - (c + jvp(probe))).max()
        if residual > _AFFINE_RTOL * jnp.abs(pred).max():
            return "is not affine in the latents"

    if not _rows_are_independent(jvp, z0.shape):
        return "couples objects to one another, so there is no per-object solve to make"

    return c, jvp, jax.linear_transpose(jvp, z0)


def _output_predict_fn(
    model: LVM, output_name: str, params: dict[str, Any]
) -> Callable[[jax.Array], jax.Array]:
    """One output's latents -> prediction map, via predict_outputs so it cannot drift."""

    def predict(latents: jax.Array) -> jax.Array:
        return model.predict_outputs(params, latents, names=[output_name])[output_name]

    return predict


def _latents_probe_points(
    latents: jax.Array | None, shape: tuple[int, ...]
) -> tuple[jax.Array, ...]:
    """Points to test affineness at, scaled to the latents we are actually fitting.

    Each array is ``(n_data, latent_size)``, so it is ``n_data`` independent probe
    points rather than one -- the transform is applied per object. The second is an
    order of magnitude further out: a smooth nonlinearity's deviation from its tangent
    plane grows quadratically with amplitude, so it is ~100x more sensitive to a map
    that is only slightly non-affine. Fixed keys, so the verdict does not depend on
    when it is asked.
    """
    scale = 1.0 if latents is None else jnp.maximum(jnp.abs(latents).max(), 1.0)
    return (
        scale * jax.random.normal(jax.random.PRNGKey(0), shape),
        10 * scale * jax.random.normal(jax.random.PRNGKey(1), shape),
    )


def _linearize_outputs(
    model: LVM, data: PolluxData, current_params: dict[str, Any]
) -> dict[str, tuple[jax.Array, Any, Any]] | str:
    """Linearize every output that has data.

    Returns ``{output_name: (c, jvp, vjpT)}``, or a sentence naming the first output
    that cannot be used for a closed-form latent solve and saying why.
    """
    z0 = jnp.zeros((len(data), model.latent_size))
    probes = _latents_probe_points(current_params.get("latents"), z0.shape)

    linearized = {}
    for output_name in model.outputs:
        if output_name not in data:
            continue
        result = _linearize_latents(
            _output_predict_fn(model, output_name, current_params), z0, probes
        )
        if isinstance(result, str):
            return f"output '{output_name}' {result}"
        linearized[output_name] = result
    return linearized


def _participating_outputs(model: LVM, data: PolluxData) -> list[str]:
    """The registered outputs this dataset actually carries.

    A model is often applied to data holding only some of its outputs -- inferring
    labels from spectra alone, say. An output with no data contributes no likelihood
    term, so every part of the fit has to agree to leave it out: the closed-form
    solves, the SVI blocks, the prior initialization, the loss, and the default block
    list. Where they disagree, the ones that do not skip it fail looking for data or
    parameters that were never going to exist.
    """
    return [name for name in model.outputs if name in data]


def _has_learnable_params(
    transform: AbstractTransform, latent_size: int, data_size: int
) -> bool:
    """Whether a transform contributes any parameters to sample or solve for."""
    return bool(transform.get_expanded_priors(latent_size, data_size))


def _latents_from_data(model: LVM, data: PolluxData) -> jax.Array | None:
    """Observed latents, if some output reports them directly, else None.

    A model can observe its own latent vectors: the Cannon does, with labels behind a
    :class:`~pollux.models.transforms.NoOpTransform`. Where that is so, the observed
    values are a far better starting point than a draw from the prior -- the latents
    are then already at the answer, and the outputs that depend on them start from
    something meaningful rather than from noise.

    Whether an output is such a passthrough is *tested*, not assumed from its type: it
    must carry no learnable parameters, and must hand back a probe unchanged.
    """
    probe = jax.random.normal(jax.random.PRNGKey(0), (len(data), model.latent_size))

    for name, output in model.outputs.items():
        transform = output.data_transform
        if name not in data or _has_learnable_params(
            transform, model.latent_size, len(data)
        ):
            continue

        try:
            passthrough = transform.apply(probe)
        except (RuntimeError, TypeError, ValueError):
            # Takes parameters after all, or cannot accept latents of this shape
            continue

        if passthrough.shape == probe.shape and jnp.allclose(passthrough, probe):
            mask = data[name].mask
            if mask is not None and not jnp.all(mask):
                # Masked objects have placeholder values, not observed latents
                continue
            observed = data[name].data
            if jnp.all(jnp.isfinite(observed)):
                return observed

    return None


def _inverse_variance(
    model: LVM, data: PolluxData, output_name: str, params: dict[str, Any]
) -> jax.Array:
    """Inverse-variance weights for an output with per-element errors.

    A shorthand for ``weight_operator(...).ivar``: see
    :func:`~pollux.models._likelihood.weight_operator`, which also handles outputs with
    a full covariance per object, and which every solve and loss uses.
    """
    op = weight_operator(model, data, output_name, params)
    if op.ivar is None:
        msg = (
            f"Output '{output_name}' has a full covariance per object, so it has no "
            "elementwise inverse variance. Use weight_operator instead."
        )
        raise ValueError(msg)
    return op.ivar


def _broadcast_prior(
    value: jax.Array | float, shape: tuple[int, ...], name: str
) -> jax.Array:
    """Spread a prior's precision or mean over the parameter it describes.

    An elementwise prior may be a single number, one number per output dimension, or
    one number per element of the parameter -- a different regularization strength for
    each stellar label, say, or for each coefficient individually. All of those
    broadcast to the parameter's own shape.

    Anything else is a shape the solve cannot use. Reporting it here, against the shape
    that was expected, beats letting it surface as a bare broadcasting error from
    inside the linear algebra several frames down.
    """
    try:
        return jnp.broadcast_to(jnp.asarray(value, dtype=float), shape)
    except (ValueError, TypeError) as exc:
        msg = (
            f"The prior on '{name}' has shape {jnp.shape(value)}, which does not fit "
            f"the parameter it describes. Expected something broadcastable to {shape}: "
            "a scalar, one value per output dimension, or one value per element."
        )
        raise ValueError(msg) from exc


def _solve_priors(model: LVM, spec: str) -> dict[str, dist.Distribution]:
    """The priors a closed-form solve for ``spec`` would have to honor.

    ``spec`` is a block parameter specification: ``"latents"`` has its prior supplied
    by the caller rather than the model, so it is handled separately and comes back
    empty here.
    """
    output_name, _, param_type = spec.partition(":")
    if output_name not in model.outputs or param_type != "data":
        return {}

    split = _split_param_layer(model.outputs[output_name].data_transform)
    if split is None:
        return {}
    _, layer = split
    return {name: layer.priors[name] for name in layer.shapes if name in layer.priors}


def _solve_latents_least_squares(
    model: LVM,
    data: PolluxData,
    current_params: dict[str, Any],
    latents_prior: dist.Distribution | None = None,
) -> jax.Array | str:
    """Solve for optimal latents using weighted least squares.

    Each output contributes a prediction ``y ≈ J z + c``, where ``J`` is whatever
    effective design matrix the output's transform amounts to. Summing the outputs'
    contributions gives one normal-equation system per object::

        (sum_o Jo^T Wo Jo + λI) z = sum_o Jo^T Wo (yo - co) + λ μ

    ``J`` and ``c`` come from linearizing the transform (see
    :func:`_linearize_latents`), not from looking up a parameter by name, so any
    composition that happens to be affine in the latents works: a slice feeding a
    linear map, a :class:`~pollux.models.transforms.ConcatenateTransform` of linear
    children, a linear map plus a fixed per-object offset. Compositions that are not
    affine, like polynomial features of the latents, are rejected here and belong in
    an SVI block.

    Parameters
    ----------
    model
        The LVM instance.
    data
        The data to fit.
    current_params
        Current parameter estimates. Everything except the latents is held fixed.
    latents_prior
        Prior distribution for latents. If None, uses Normal(0, 1).
        The regularization strength is extracted from this prior.

    Returns
    -------
    latents
        Optimal latent vectors of shape (n_stars, latent_size), or a sentence saying
        why no closed-form solve applies at these parameter values. It is a caller's
        job to fall back to SVI on that: whether the solve applies can change from
        cycle to cycle, because it is a property of the parameters as much as of the
        model.

    Notes
    -----
    Memory: no design matrix is ever formed. The largest temporaries are one output
    array, ``(n_data, output_size)``, and the accumulated ``(n_data, latent_size,
    latent_size)`` system -- the same footprint as the explicit-``A`` version this
    replaces, and independent of how the transform is composed.

    """
    n_data = len(data)
    latent_size = model.latent_size

    linearized = _linearize_outputs(model, data, current_params)
    if isinstance(linearized, str):
        return linearized

    # Sum the per-output contributions to the normal equations
    AtWA = jnp.zeros((n_data, latent_size, latent_size))
    AtWy = jnp.zeros((n_data, latent_size))
    # Objects with any unmasked data in any output

    for output_name, (c, jvp, vjpT) in linearized.items():
        output_data = data[output_name]
        # W is the precision: elementwise 1/err^2, or a per-object Σ^-1 applied by
        # Cholesky solves (never formed). Masked objects get zero weight, so they
        # contribute nothing to either side.
        op = weight_operator(model, data, output_name, current_params)

        # J^T W (y - c), one VJP
        AtWy = AtWy + vjpT(apply_precision(op, output_data.data - c))[0]

        # J^T W J column by column: push a basis vector through J, weight it, pull it
        # back. Column k costs one JVP and one VJP, and no (n, output_size, latent_size)
        # intermediate is built.
        AtWA = AtWA + jnp.stack(
            [
                vjpT(
                    apply_precision(op, jvp(jnp.broadcast_to(e, (n_data, latent_size))))
                )[0]
                for e in jnp.eye(latent_size)
            ],
            axis=-1,
        )

    # Get regularization from latents prior
    if latents_prior is None:
        latents_prior = dist.Normal(0.0, 1.0)
    term = prior_term(latents_prior)
    if term is None:
        return (
            f"the latents prior {type(latents_prior).__name__} is not a bounded "
            "quadratic, so it cannot be folded into a linear solve"
        )

    # Add regularization: (A^T W A + Λ) z = A^T W y + Λ μ
    # For N(0, 1) prior, Λ is the identity and this reduces to (A^T W A + I) z = A^T W y
    if term.correlated:
        if term.event_shape != (latent_size,):
            return (
                f"the latents prior correlates {term.event_shape[0]} values, but the "
                f"latent vectors have size {latent_size}"
            )
        reg_matrix = jnp.asarray(term.precision)
        prior_rhs = reg_matrix @ jnp.broadcast_to(term.mean, (latent_size,))
    else:
        reg_matrix = term.precision * jnp.eye(latent_size)
        prior_rhs = term.precision * jnp.broadcast_to(term.mean, (latent_size,))

    AtWA = AtWA + reg_matrix[None, :, :]

    # Add prior mean contribution to RHS if non-zero
    if not jnp.allclose(prior_rhs, 0.0):
        AtWy = AtWy + prior_rhs

    if term.bounded:
        lower = jnp.broadcast_to(jnp.asarray(term.lower, float), (latent_size,))
        upper = jnp.broadcast_to(jnp.asarray(term.upper, float), (latent_size,))
        return box_constrained_normal_equations(AtWA, AtWy, lower, upper)

    if jnp.all(reg_matrix == 0):
        # Under a flat prior nothing guarantees a full-rank system: an object masked
        # in every output has AtWA = 0, and one with only some outputs (or a rank-
        # deficient design) is singular in the directions its data cannot see. A
        # plain solve gives nan or inf there, which then poisons the output solves
        # through their design matrices (a zero weight times nan is still nan). So
        # step from the current latents with the pseudo-inverse: directions the data
        # constrain are solved exactly, the rest stay where they are.
        current = current_params.get("latents")
        if current is None:
            current = jnp.zeros((n_data, latent_size))
        current = jnp.broadcast_to(current, (n_data, latent_size))
        rhs = AtWy - jnp.einsum("nij,nj->ni", AtWA, current)
        step = jnp.einsum("nij,nj->ni", jnp.linalg.pinv(AtWA), rhs)
        return current + step

    # Solve for each data point: z[i] = solve(AtWA[i], AtWy[i])
    result: jax.Array = jax.vmap(jnp.linalg.solve)(AtWA, AtWy)
    return result


def _solve_output_params_least_squares(
    model: LVM,
    data: PolluxData,
    output_name: str,
    params: dict[str, Any],
) -> dict[str, Any] | tuple[dict[str, Any], ...]:
    """Solve for optimal output parameters using weighted least squares.

    The output is modelled as a linear layer sitting on features ``X`` derived from
    the latents, ``y = A @ X + b``. Each output dimension j is then an independent
    small problem,

        A[j, :] = (X^T W_j X + λI)^{-1} X^T W_j y[:, j]

    with ``W_j = diag(1/err[:, j]^2)``, which is what makes this fast: ``output_size``
    independent ``n_features``-sized solves rather than one big system.

    ``X`` is whatever reaches the linear layer, not necessarily the latents: for a
    bare :class:`~pollux.models.transforms.LinearTransform` it *is* the latents, but
    for a sequence it is the prefix run forward -- a latent slice, or the polynomial
    expansion that makes this the Cannon. A bias term, if the layer has one, is
    solved jointly as an extra column of ones.

    The regularization strengths λ come from the layer's priors on ``A`` and ``b``.

    Parameters
    ----------
    model
        The LVM instance.
    data
        The data to fit.
    output_name
        Name of the output to optimize.
    params
        Current parameter estimates. The latents supply the features, and the
        output's err_transform parameters supply the weights.

    Returns
    -------
    params
        Optimized parameters for this output, in the nested format the transform
        expects: a dict for a bare layer, a tuple of per-child dicts for a sequence.

    """
    transform = model.outputs[output_name].data_transform
    split = _split_param_layer(transform)
    if split is None:
        msg = (
            f"Output '{output_name}' does not end in a linear layer with all of its "
            "parameters in that layer, so its parameters cannot be solved in closed "
            "form. Optimize this output with an SVI block instead."
        )
        raise ValueError(msg)
    prefix, layer = split
    latents = params["latents"]

    if output_name not in data:
        msg = f"No data found for output '{output_name}'"
        raise ValueError(msg)

    output_data = data[output_name]
    if output_data.is_mvn:
        msg = (
            f"Output '{output_name}' has a full covariance per object, which couples "
            "its dimensions, so its parameters cannot be solved one output dimension "
            "at a time. Optimize this output with an SVI block instead."
        )
        raise ValueError(msg)
    y = output_data.data  # (n_data, output_size)
    # Masked objects have zero weight here, so they drop out of the solve
    output_ivar = _inverse_variance(model, data, output_name, params)
    output_size = y.shape[1]

    # Features arriving at the linear layer. A parameter-free prefix takes no
    # arguments, which is exactly what _split_param_layer guarantees.
    features = latents if prefix is None else prefix.apply(latents)
    has_bias = "b" in layer.shapes
    design = (
        jnp.concatenate([features, jnp.ones((len(y), 1))], axis=1)
        if has_bias
        else features
    )
    n_design = design.shape[1]

    # Regularization from the layer's own priors; the bias column gets its own entry.
    # _least_squares_blocker has already refused any prior that is not a bounded
    # quadratic, so prior_term is not None here.
    term_A = prior_term(layer.priors.get("A", dist.Normal(0, 1)))
    assert term_A is not None
    latent_size = n_design - 1 if has_bias else n_design

    term_b = None
    if has_bias:
        term_b = prior_term(layer.priors.get("b", dist.Normal(0, 1)))
        assert term_b is not None

    if term_A.correlated:
        # A correlated prior over the latent axis: its precision matrix replaces the
        # scalar ridge, occupying the leading block when a bias column is appended.
        prec = jnp.asarray(term_A.precision)
        reg_matrix = (
            jnp.zeros((n_design, n_design)).at[:latent_size, :latent_size].set(prec)
        )
        row = prec @ jnp.broadcast_to(term_A.mean, (latent_size,))
        rhs_extra = jnp.zeros((output_size, n_design)).at[:, :latent_size].set(row)
        if term_b is not None:
            reg_matrix = reg_matrix.at[-1, -1].set(term_b.precision)
            rhs_extra = rhs_extra.at[:, -1].set(term_b.precision * term_b.mean)
        reg_matrix = jnp.broadcast_to(reg_matrix, (output_size, n_design, n_design))
    else:
        # An elementwise prior contributes a diagonal ridge, and it may differ from one
        # output dimension to the next -- a different regularization strength for each
        # stellar label, say. The solve is already one system per output dimension, so
        # give each its own diagonal rather than sharing a single matrix.
        prec = _broadcast_prior(term_A.precision, (output_size, latent_size), "A")
        mean = _broadcast_prior(term_A.mean, (output_size, latent_size), "A")
        if term_b is not None:
            # b is one value per output dimension, so its prior spreads over a column
            bias_prec = _broadcast_prior(term_b.precision, (output_size,), "b")
            bias_mean = _broadcast_prior(term_b.mean, (output_size,), "b")
            prec = jnp.concatenate([prec, bias_prec[:, None]], axis=1)
            mean = jnp.concatenate([mean, bias_mean[:, None]], axis=1)
        reg_matrix = jax.vmap(jnp.diag)(prec)  # (output_size, n_design, n_design)
        rhs_extra = prec * mean

    lower = jnp.full(n_design, term_A.lower, dtype=float)
    upper = jnp.full(n_design, term_A.upper, dtype=float)
    bounded = term_A.bounded
    if term_b is not None:
        lower = lower.at[-1].set(term_b.lower)
        upper = upper.at[-1].set(term_b.upper)
        bounded = bounded or term_b.bounded

    if bounded:
        # The design matrix is shared across output dimensions, so the normal-equation
        # matrix is too; only the right-hand side varies.
        DtW = design.T * output_ivar.T[:, None, :]  # (output_size, n_design, n_data)
        H = DtW @ design + reg_matrix
        b = jnp.einsum("dpn,nd->dp", DtW, y) + rhs_extra
        solution = box_constrained_normal_equations(H, b, lower, upper)
    else:
        # One independent solve per output dimension -> (output_size, n_design). The
        # regularization is vmapped along with the data, so a prior that differs from
        # one output dimension to the next is carried through rather than shared.
        solution = jax.vmap(
            lambda y_dim, ivar_dim, reg_dim, rhs_row: weighted_least_squares(
                design, y_dim, ivar_dim, reg_dim, rhs_row
            )
        )(y.T, output_ivar.T, reg_matrix, rhs_extra)

    solved = (
        {"A": solution[:, :-1], "b": solution[:, -1]} if has_bias else {"A": solution}
    )
    if prefix is None:
        return solved

    # Name the parameters for their position in the sequence, then let the transform
    # put them back into its own nested layout
    last = len(prefix.transforms)
    return transform.unpack_pars(
        {f"{last}:{name}": value for name, value in solved.items()}, ignore_missing=True
    )


def default_blocks(model: LVM, data: PolluxData) -> list[ParameterBlock]:
    """The parameter blocks :func:`optimize_iterative` fits when given none.

    The latents, plus every transform that has something to fit -- error transforms
    included, since their parameters are as much a part of the model as the data
    transforms'. A transform carrying no learnable parameters (a
    :class:`~pollux.models.transforms.NoOpTransform`, a bare
    :class:`~pollux.models.transforms.PolyFeatureTransform`) gets no block.

    Call this to see what a fit is going to do, or to adjust one block and hand the
    list back::

        from dataclasses import replace

        blocks = pollux.models.default_blocks(model, train_data)
        blocks = [
            replace(b, num_steps=100) if b.name == "flux:err" else b for b in blocks
        ]
        model.optimize_iterative(train_data, blocks=blocks)

    For the common case of adjusting one block, ``block_options`` does the same thing
    in one line -- see :func:`optimize_iterative`.

    Parameters
    ----------
    model
        The LVM instance.
    data
        The data to be fitted, which decides which outputs participate.

    Returns
    -------
    list
        The blocks, in the order they would be cycled through.
    """
    participating = _participating_outputs(model, data)
    output_blocks = [
        f"{name}:{kind}"
        for name in participating
        for kind, transform in (
            ("data", model.outputs[name].data_transform),
            ("err", model.outputs[name].err_transform),
        )
        if _has_learnable_params(transform, model.latent_size, len(data))
    ]
    # Start from whichever end the data pins down. With the latents already at their
    # observed values, fit the outputs to them first: going the other way would spend
    # the first latents step chasing prior-sampled output parameters and undo the
    # head start.
    names = (
        [*output_blocks, "latents"]
        if _latents_from_data(model, data) is not None
        else ["latents", *output_blocks]
    )
    return [_string_to_parameter_block(model, name) for name in names]


def _apply_block_options(
    blocks: list[ParameterBlock], options: dict[str, dict[str, Any]]
) -> list[ParameterBlock]:
    """Merge per-block settings onto blocks, keyed by block name."""
    unknown = set(options) - {block.name for block in blocks}
    if unknown:
        msg = (
            f"block_options names {sorted(unknown)}, which are not blocks of this "
            f"fit. The blocks are {[b.name for b in blocks]} -- see "
            "pollux.models.default_blocks to inspect them."
        )
        raise ValueError(msg)

    return [
        replace(block, **options[block.name]) if block.name in options else block
        for block in blocks
    ]


def _string_to_parameter_block(model: LVM, name: str) -> ParameterBlock:
    """A block that asks for a closed form; :func:`_resolve_blocks` decides if it gets
    one, once there are parameters to test the transform with."""
    if name != "latents" and name.split(":", maxsplit=1)[0] not in model.outputs:
        msg = f"Unknown parameter block: '{name}'"
        raise ValueError(msg)
    # Error-transform parameters enter the likelihood through the variance, never as
    # least squares, so don't ask for a closed form we know cannot exist
    optimizer = None if name.endswith(":err") else "least_squares"
    return ParameterBlock(name=name, params=name, optimizer=optimizer)


def _least_squares_blocker(
    model: LVM,
    data: PolluxData,
    current_params: dict[str, Any],
    block: ParameterBlock,
    latents_prior: dist.Distribution | None = None,
) -> str | None:
    """Why this block cannot be solved in closed form, or None if it can be."""
    for spec in block.params_list:
        if spec == "latents":
            linearized = _linearize_outputs(model, data, current_params)
            if isinstance(linearized, str):
                return f"{linearized}, so the latents cannot be solved in closed form"
            if prior_term(latents_prior or dist.Normal(0.0, 1.0)) is None:
                return (
                    f"the latents prior is a {type(latents_prior).__name__}, which is "
                    "not a bounded quadratic and so cannot enter a linear solve"
                )
            continue

        output_name, _, param_type = spec.partition(":")
        if param_type == "err":
            return f"'{spec}' is an error transform, which has no closed-form solve"
        if output_name in data and data[output_name].is_mvn:
            # The solve is one independent system per output dimension, which is only
            # valid when the dimensions' errors are independent
            return f"output '{output_name}' has a full covariance"
        if _split_param_layer(model.outputs[output_name].data_transform) is None:
            return (
                f"output '{output_name}' does not end in a linear layer holding all "
                "of its parameters"
            )
        # A prior that is not a bounded quadratic cannot be represented in the normal
        # equations. Dropping it silently would return a fit that violates it, so the
        # block is refused and falls back to an optimizer that can honor it.
        for name, prior in _solve_priors(model, spec).items():
            term = prior_term(prior)
            if term is None:
                return (
                    f"the prior on '{output_name}:{name}' is a "
                    f"{type(prior).__name__}, which is not a bounded quadratic and so "
                    "cannot enter a linear solve"
                )
            # A correlated prior can only replace the ridge if it correlates the axis
            # the solve is over. Correlating the output axis instead would couple the
            # per-output-dimension solves into one system, which this path cannot do.
            if term.correlated and term.event_shape != (model.latent_size,):
                return (
                    f"the prior on '{output_name}:{name}' correlates "
                    f"{term.event_shape} values, but a closed-form solve can only use "
                    f"a prior correlating the latent axis, of size {model.latent_size}"
                )
    return None


def _resolve_blocks(
    model: LVM,
    data: PolluxData,
    current_params: dict[str, Any],
    blocks: list[ParameterBlock],
    latents_prior: dist.Distribution | None = None,
) -> list[ParameterBlock]:
    """Verify every block that wants a closed-form solve, downgrading those that can't.

    Blocks the caller explicitly assigned an SVI optimizer are left alone -- that was
    a choice, not a fallback, so it is not worth warning about.
    """
    resolved = []
    fallbacks = []
    for block in blocks:
        if block.optimizer == "least_squares":
            reason = _least_squares_blocker(
                model, data, current_params, block, latents_prior
            )
            if reason is not None:
                block = replace(block, optimizer=None)  # noqa: PLW2901
                fallbacks.append((block.name, reason))
        resolved.append(block)

    if fallbacks:
        detail = "\n".join(f"  {name:<12} - {reason}" for name, reason in fallbacks)
        warnings.warn(
            f"optimize_iterative could not use closed-form solves for "
            f"{len(fallbacks)} of {len(blocks)} blocks, falling back to SVI/Adam:\n"
            f"{detail}\n"
            'Silence with warnings.filterwarnings("ignore", '
            "category=pollux.exceptions.PolluxLinearizationWarning)",
            PolluxLinearizationWarning,
            stacklevel=3,
        )
    return resolved


def _build_initial_params_from_fixed(
    model: LVM,
    data: PolluxData,
    fixed_pars: dict[str, Any],
    blocks: list[ParameterBlock],
) -> dict[str, Any]:
    """Build initial params by merging fixed_pars with initialized optimized params."""
    initial: dict[str, Any] = dict(fixed_pars)

    if "latents" not in initial and any("latents" in b.params_list for b in blocks):
        observed = _latents_from_data(model, data)
        initial["latents"] = (
            jnp.zeros((len(data), model.latent_size)) if observed is None else observed
        )

    return initial


def _relative_change(losses: list[float]) -> float:
    """The last cycle's change in loss, as a fraction of the total change so far.

    Numerator and denominator are both differences, so any constant in the loss
    cancels. That is the point: the ``-0.5 * sum(log ivar)`` normalization is constant
    whenever the uncertainties are, and it is not small -- on a spectroscopic fit it
    can exceed the whole loss and flip its sign. Dividing by ``abs(loss)`` instead
    would leave the threshold depending on the units of the data and the size of the
    uncertainties rather than on how converged the fit is.

    Returns ``inf`` for a single cycle, there being no change to measure yet.
    """
    if len(losses) < 2:
        return float("inf")
    change = losses[-2] - losses[-1]
    total = losses[0] - losses[-1]
    scale = max(abs(total), abs(change))
    return abs(change) / scale if scale > 0 else 0.0


def optimize_iterative(
    model: LVM,
    data: PolluxData,
    blocks: list[ParameterBlock] | list[str] | None = None,
    fixed_pars: dict[str, Any] | None = None,
    max_cycles: int = 100,
    tol: float = 1e-6,
    rng_key: jax.Array | None = None,
    initial_params: dict[str, Any] | None = None,
    latents_prior: dist.Distribution | bool | None = None,
    progress: bool = True,
    block_options: dict[str, dict[str, Any]] | None = None,
) -> IterativeOptimizationResult:
    """Optimize model using iterative block coordinate descent.

    This implements an alternating optimization strategy that cycles through
    parameter blocks, optimizing each while holding others fixed. Where a block's
    sub-problem is quadratic it is solved exactly by weighted least squares, which
    needs no learning rate and no step count.

    Which blocks those are is decided by measurement rather than by transform type,
    so it is a property of the model rather than a list of supported classes:

    - the **latents** can be solved exactly when every output with data is affine in
      them. That covers a bare linear map, but equally a slice of the latents feeding
      a linear branch, a ``ConcatenateTransform`` of linear children, or a linear map
      plus a fixed per-object offset.
    - an **output's own parameters** can be solved exactly when its transform ends in
      a linear layer that holds all of the transform's parameters. Anything before
      that layer is just run forward to make features -- which is what lets the
      Cannon's polynomial expansion work.

    Blocks that do not qualify fall back to SVI, and say so with a
    :class:`~pollux.exceptions.PolluxLinearizationWarning` naming each block and the
    reason. ``result.blocks`` reports what each block actually ran with. See the
    "Closed-form solves, found by linearization" page in the documentation for how
    the decision is made and what it does and does not guarantee.

    Initialization matters at least as much as any of that. Where an output reports
    the latents directly -- labels behind a
    :class:`~pollux.models.transforms.NoOpTransform`, as in the Cannon -- that
    output's data is used to start the latents instead of a draw from the prior, and
    the default block order flips so the outputs are fitted to those latents before
    the latents are touched. Otherwise the first latents step spends itself chasing
    prior-sampled output parameters. Pass ``initial_params`` to override.

    The default strategy alternates between:
    1. Optimize latents (with output parameters fixed)
    2. Optimize each output's parameters (with latents and other outputs fixed)

    Parameters
    ----------
    model
        The model to optimize.
    data
        The training data.
    blocks
        List of :class:`ParameterBlock` specifications, or a list of strings
        naming which parameter groups to optimize (e.g. ``["latents"]``).
        If strings are given, :class:`ParameterBlock` instances are constructed
        automatically with an inferred optimizer (``"least_squares"`` for linear
        transforms). If None, uses a default strategy that alternates between
        latents and each output.
    fixed_pars
        Parameters to hold fixed during optimization. When provided alongside
        string ``blocks``, the function initializes latents to zero and merges
        ``fixed_pars`` with the optimized parameters before returning, so the
        result contains a complete parameter dict. Ignored when ``initial_params``
        is also provided (caller is responsible for merging in that case).
    max_cycles
        Maximum number of full optimization cycles.
    tol
        Convergence tolerance. Each cycle is measured by the fraction of the total
        loss improvement so far that it contributed, and the fit stops once that
        fraction stays below ``tol`` for two consecutive cycles. Being a ratio of
        two differences it is free of the constant in the loss, so it does not
        depend on the units of the data or the size of the uncertainties.
    rng_key
        JAX random key. Required when any block uses SVI (i.e., ``optimizer !=
        "least_squares"``) or when ``initial_params`` is None (used to sample
        initial values from the model priors; falls back to
        ``jax.random.PRNGKey(0)`` if not provided in that case).
    initial_params
        Initial parameter values. If None and ``fixed_pars`` is provided, built
        automatically by merging ``fixed_pars`` with zero-initialized optimized
        params. If both are None, initialized from priors.
    latents_prior
        Prior distribution for latents. If None, uses Normal(0, 1).
        Used to determine regularization strength for latent least squares.
        ``False`` means an improper uniform, which regularizes not at all: the latent
        solve becomes a plain weighted least squares, and can be singular for an
        object the data barely constrain.
    progress
        Whether to display a tqdm progress bar showing optimization progress.

    Returns
    -------
    IterativeOptimizationResult
        The optimization result containing optimized parameters and convergence
        info. When ``fixed_pars`` is provided, ``result.params`` includes both
        the fixed and optimized parameters.

    Notes
    -----
    When a block has ``optimizer=None``, SVI is run with ``numpyro.optim.Adam``
    at ``step_size=1e-3``. Override via ``optimizer_kwargs`` on the block, e.g.
    ``ParameterBlock(..., optimizer_kwargs={"step_size": 1e-4})``.

    Examples
    --------
    Basic usage with default blocks:

    >>> result = optimize_iterative(model, data, max_cycles=20)  # doctest: +SKIP
    >>> opt_params = result.params  # doctest: +SKIP

    Custom block specification:

    >>> blocks = [  # doctest: +SKIP
    ...     ParameterBlock("latents", "latents", optimizer="least_squares"),
    ...     ParameterBlock("flux", "flux:data", optimizer="least_squares"),
    ...     ParameterBlock("labels", "label:data", num_steps=500),
    ... ]
    >>> result = optimize_iterative(model, data, blocks=blocks)  # doctest: +SKIP

    Blocks with no closed form run Adam at ``step_size=1e-3`` for 1000 steps by
    default; both are set per block, and a different optimizer goes in the same place:

    >>> blocks = [  # doctest: +SKIP
    ...     ParameterBlock(
    ...         "latents", "latents",
    ...         num_steps=500, optimizer_kwargs={"step_size": 1e-2},
    ...     ),
    ...     ParameterBlock(
    ...         "flux:err", "flux:err",
    ...         optimizer=numpyro.optim.SGD, optimizer_kwargs={"step_size": 1e-4},
    ...     ),
    ... ]

    Optimizing only latents with fixed output parameters (e.g. applying a
    trained model to new test data):

    >>> result = optimize_iterative(  # doctest: +SKIP
    ...     model, test_data, blocks=["latents"], fixed_pars=trained_pars
    ... )
    >>> test_opt_pars = result.params  # already contains fixed + optimized  # doctest: +SKIP

    """
    warn_if_unprocessed(data, "optimize_iterative()")

    # Resolved once, here, rather than in each of the block solves, the blocker and the
    # loss below: they all take a distribution, and only this boundary should have to
    # know that None means a unit Gaussian and False means an improper uniform.
    latents_prior = model._resolve_latents_prior(latents_prior)

    # Latents the data reports directly beat a draw from the prior, and also decide
    # which end of the model it makes sense to start from
    observed_latents = _latents_from_data(model, data)

    participating = _participating_outputs(model, data)

    if blocks is None:
        _blocks = default_blocks(model, data)
    else:
        # String specs are converted per element rather than by sniffing blocks[0],
        # so a mixed list works.
        _blocks = [
            _string_to_parameter_block(model, b) if isinstance(b, str) else b
            for b in blocks
        ]

    if block_options:
        _blocks = _apply_block_options(_blocks, block_options)

    # Build initial_params from fixed_pars if not provided
    if initial_params is None and fixed_pars is not None:
        initial_params = _build_initial_params_from_fixed(
            model, data, fixed_pars, _blocks
        )

    # Warn if any output has err_transform parameters that are neither being
    # optimized (in active blocks) nor intentionally held fixed (in fixed_pars).
    # A block may name several parameter specs, so read params_list rather than
    # params -- and a bare output name covers both of that output's specs.
    active_block_params: set[str] = set()
    for block in _blocks:
        for spec in block.params_list:
            active_block_params.add(spec)
            if spec in model.outputs:
                active_block_params.update({f"{spec}:data", f"{spec}:err"})
    for output_name in participating:
        output = model.outputs[output_name]
        err_key = f"{output_name}:err"
        err_is_fixed = (
            fixed_pars is not None
            and output_name in fixed_pars
            and "err" in fixed_pars[output_name]
        )
        if (
            err_key not in active_block_params
            and not err_is_fixed
            and _has_learnable_params(
                output.err_transform, model.latent_size, len(data)
            )
        ):
            warnings.warn(
                f"Output '{output_name}' has an err_transform with learnable "
                f"parameters, but '{err_key}' is not in the active optimization "
                "blocks. These parameters will not be updated during iterative "
                f"optimization. To optimize them, add a ParameterBlock with "
                f"params='{err_key}'.",
                UserWarning,
                stacklevel=2,
            )

    # Initialize parameters by sampling from priors
    if initial_params is None:
        if rng_key is None:
            rng_key = jax.random.PRNGKey(0)
        rng_key, init_key = jax.random.split(rng_key)
        # names: the prior draw has to skip absent outputs too, or setup_numpyro
        # indexes the dataset for an output it does not hold
        predictive = Predictive(
            partial(model.default_numpyro_model, names=participating), num_samples=1
        )
        packed_samples = predictive(init_key, data)
        # Remove the batch dimension from num_samples=1, and filter out
        # observed samples (keys starting with "obs:")
        packed_samples = {
            k: v[0] for k, v in packed_samples.items() if not k.startswith("obs:")
        }
        current_params = model.unpack_numpyro_pars(packed_samples)

        if observed_latents is not None:
            current_params["latents"] = observed_latents
    else:
        current_params = initial_params

    # Now that there are parameters to probe with, settle which blocks get a
    # closed-form solve. This is not settled for good: whether a transform is affine
    # in the latents can depend on its parameters, and those move during the fit, so
    # the cycle loop downgrades a block if the closed form stops applying.
    _blocks = _resolve_blocks(model, data, current_params, _blocks, latents_prior)

    losses_per_cycle: list[float] = []

    # Set up progress bar
    pbar = tqdm(
        range(max_cycles),
        desc="Iterative optimization",
        disable=not progress,
    )

    n_cycles = 0
    converged = False
    n_below_tol = 0

    for cycle in pbar:
        n_cycles = cycle + 1

        for index, block in enumerate(_blocks):
            if block.optimizer == "least_squares":
                outcome = _optimize_block_least_squares(
                    model, data, block, current_params, latents_prior
                )
                if not isinstance(outcome, str):
                    current_params = outcome
                    continue

                # Whether a closed form applies depends on the parameters, and they
                # have moved since the blocks were resolved -- a transform can be
                # affine in the latents at one set of values and not at another.
                # Downgrade for the rest of the fit rather than failing it.
                _blocks[index] = replace(block, optimizer=None)
                warnings.warn(
                    f"Block '{block.name}' can no longer use a closed-form solve "
                    f"({outcome}); it will use SVI/Adam for the rest of the fit.",
                    PolluxLinearizationWarning,
                    stacklevel=2,
                )
                block = _blocks[index]  # noqa: PLW2901

            # Use numpyro SVI for non-linear blocks
            if rng_key is None:
                msg = "rng_key required for SVI-based optimization"
                raise ValueError(msg)
            rng_key, subkey = jax.random.split(rng_key)
            current_params = _optimize_block_numpyro(
                model, data, block, current_params, subkey, latents_prior
            )

        # Compute loss at end of cycle
        loss = _compute_loss(model, data, current_params, latents_prior)
        losses_per_cycle.append(float(loss))

        # Update progress bar with loss info
        rel_change = _relative_change(losses_per_cycle)
        pbar.set_postfix(
            loss=f"{loss:.4g}",
            rel_change=f"{rel_change:.2e}",
        )

        # Check convergence. Two cycles in a row, not one: the SVI blocks take a fixed
        # number of stochastic steps, so a single quiet cycle is not evidence that the
        # fit has stopped moving.
        n_below_tol = n_below_tol + 1 if rel_change < tol else 0
        converged = n_below_tol >= 2
        if converged:
            pbar.set_description("Converged")
            pbar.update(max_cycles - pbar.n)  # Complete the bar
            pbar.set_postfix(loss=f"{loss:.4g}")
            break

    pbar.colour = "green" if converged else "red"
    pbar.close()

    return IterativeOptimizationResult(
        params=current_params,
        losses_per_cycle=losses_per_cycle,
        n_cycles=n_cycles,
        converged=converged,
        blocks=_blocks,
    )


def _optimize_block_least_squares(
    model: LVM,
    data: PolluxData,
    block: ParameterBlock,
    current_params: dict[str, Any],
    latents_prior: dist.Distribution | None = None,
) -> dict[str, Any] | str:
    """Optimize a parameter block using least squares.

    Returns the updated parameters, or a sentence saying why the closed form no
    longer applies at these parameter values.
    """
    new_params = dict(current_params)

    for param_spec in block.params_list:
        if param_spec == "latents":
            solved = _solve_latents_least_squares(
                model, data, current_params, latents_prior
            )
            if isinstance(solved, str):
                return solved
            new_params["latents"] = solved
            continue

        # An output name, optionally qualified: only "data" params are solvable here
        output_name, _, param_type = param_spec.partition(":")
        if param_type not in ("", "data"):
            continue

        # Rebuild this output's dict rather than writing into it: the shallow copy
        # above shares it with `current_params`, and on the first cycle that is the
        # caller's `initial_params`, which must not be mutated.
        new_params[output_name] = {
            **new_params.get(output_name, {"data": {}, "err": {}}),
            "data": _solve_output_params_least_squares(
                model, data, output_name, current_params
            ),
        }

    return new_params


def _optimize_block_numpyro(
    model: LVM,
    data: PolluxData,
    block: ParameterBlock,
    current_params: dict[str, Any],
    rng_key: jax.Array,
    latents_prior: dist.Distribution | None = None,
) -> dict[str, Any]:
    """Optimize a parameter block using numpyro SVI.

    This function optimizes a subset of parameters (specified in the block)
    while holding all other parameters fixed. It uses numpyro's SVI with
    AutoDelta guide for MAP estimation.

    Parameters
    ----------
    model
        The LVM instance.
    data
        The training data.
    block
        ParameterBlock specification including which parameters to optimize,
        the optimizer to use, and the number of optimization steps.
    current_params
        Current parameter estimates (unpacked format). Parameters not being
        optimized will be held fixed.
    rng_key
        JAX random key for SVI.
    latents_prior
        Prior distribution for latents. If None, uses Normal(0, 1).

    Returns
    -------
    dict
        Updated parameters with the optimized block values merged in.

    Notes
    -----
    The optimizer defaults to Adam with step_size=1e-3 if not specified
    in the block.
    """
    # Build fixed_pars containing everything NOT being optimized
    fixed_pars = _build_fixed_pars(model, current_params, block.params_list)

    # Build the optimizer
    optimizer_cls = block.optimizer
    if optimizer_cls is None:
        optimizer_cls = numpyro.optim.Adam
    elif optimizer_cls == "least_squares":
        msg = (
            "Least squares optimization should be handled by "
            "_optimize_block_least_squares"
        )
        raise ValueError(msg)

    optimizer_kwargs = {"step_size": 1e-3, **block.optimizer_kwargs}
    optimizer = optimizer_cls(**optimizer_kwargs)

    # Pack fixed parameters for numpyro
    packed_fixed_pars = model.pack_numpyro_pars(fixed_pars, ignore_missing=True)

    partial_model = partial(
        model.default_numpyro_model,
        fixed_pars=packed_fixed_pars,
        latents_prior=latents_prior,
        names=_participating_outputs(model, data),
    )

    # Run SVI optimization, warm-started from where the last cycle left this block.
    # Without this the guide re-initializes from the prior every cycle, so the block
    # never accumulates progress and the overall loss is free to go *up* between
    # cycles -- which block coordinate descent must never do.
    svi_key, sample_key = jax.random.split(rng_key)
    guide = AutoDelta(
        partial_model,
        init_loc_fn=init_to_value(
            values=model.pack_numpyro_pars(current_params, ignore_missing=True)
        ),
    )
    svi = SVI(partial_model, guide, optimizer, Trace_ELBO())
    svi_results = svi.run(svi_key, block.num_steps, data, progress_bar=False)

    # Extract optimized parameters
    packed_map_pars = guide.sample_posterior(sample_key, svi_results.params)
    optimized_subset = model.unpack_numpyro_pars(packed_map_pars, ignore_missing=True)

    # Merge optimized parameters with current parameters
    new_params = dict(current_params)
    for param_spec in block.params_list:
        if param_spec == "latents" and "latents" in optimized_subset:
            new_params["latents"] = optimized_subset["latents"]
        elif ":" in param_spec:
            output_name, param_type = param_spec.split(":", 1)
            if output_name in optimized_subset:
                opt_output = optimized_subset[output_name]
                # As above: replace the output's dict, never write into the one we
                # were handed.
                merged = dict(new_params.get(output_name, {"data": {}, "err": {}}))
                if param_type == "data" and "data" in opt_output:
                    merged["data"] = opt_output["data"]
                elif param_type == "err" and "err" in opt_output:
                    merged["err"] = opt_output["err"]
                new_params[output_name] = merged
        elif param_spec in optimized_subset:
            new_params[param_spec] = optimized_subset[param_spec]

    return new_params


def _build_fixed_pars(
    model: LVM,
    current_params: dict[str, Any],
    optimize_params: list[str],
) -> dict[str, Any]:
    """Build fixed_pars dict containing everything not being optimized."""
    fixed: dict[str, Any] = {}

    # Check if latents should be fixed
    if "latents" not in optimize_params:
        fixed["latents"] = current_params.get("latents")

    # Check each output: hold "data" / "err" fixed unless this block optimizes them
    for output_name in model.outputs:
        output_params = current_params.get(output_name, {})
        output_fixed = {
            key: output_params[key]
            for key in ("data", "err")
            if key in output_params
            and output_name not in optimize_params
            and f"{output_name}:{key}" not in optimize_params
        }
        if output_fixed:
            fixed[output_name] = output_fixed

    return fixed


def _log_prior(
    model: LVM,
    data: PolluxData,
    params: dict[str, Any],
    latents_prior: dist.Distribution | bool | None = None,
) -> float:
    """Total log prior density over every parameter the model samples.

    Taken from the model's own numpyro model rather than re-derived here, so it stays
    in step with the priors the block solves actually regularize towards.
    """
    participating = _participating_outputs(model, data)
    packed = model.pack_numpyro_pars(params, ignore_missing=True)
    model_fn = partial(
        model.default_numpyro_model, latents_prior=latents_prior, names=participating
    )
    # Seeded so that a site params did not cover is drawn rather than tripping an
    # opaque assert inside numpyro; the check below turns it into a real message.
    site_trace = numpyro.handlers.trace(
        numpyro.handlers.seed(numpyro.handlers.substitute(model_fn, packed), rng_seed=0)
    ).get_trace(data)

    sites = [
        site
        for site in site_trace.values()
        if site["type"] == "sample" and not site.get("is_observed", False)
    ]

    # An unsubstituted site would have been drawn at random, which would put noise
    # into the loss rather than raising -- so insist that params covered them all.
    absent = [site["name"] for site in sites if site["name"] not in packed]
    if absent:
        msg = f"No parameter values given for prior site(s) {sorted(absent)}"
        raise ValueError(msg)

    return sum(float(jnp.sum(site["fn"].log_prob(site["value"]))) for site in sites)


def _compute_loss(
    model: LVM,
    data: PolluxData,
    params: dict[str, Any],
    latents_prior: dist.Distribution | bool | None = None,
) -> float:
    """Compute the negative log posterior density.

    This is the objective the block solves descend: the closed-form solves minimize
    chi-squared *plus* the quadratic prior term, and the SVI blocks descend the same
    log joint. A likelihood-only loss is not the objective, and so is not guaranteed
    to decrease from cycle to cycle -- which makes it useless to test convergence on.

    When the latents are observed rather than free (as in
    :class:`~pollux.models.Cannon`) their prior contributes a term the solves do not
    see, but it is constant across cycles and so does not affect convergence.
    """
    latents = params["latents"]
    participating = _participating_outputs(model, data)
    # Predicting an absent output would demand parameters it was never fitted with,
    # and its prediction is discarded by the loop below in any case
    predictions = model.predict_outputs(params, latents, names=participating)

    total_loss = 0.0
    for output_name in participating:
        output_data = data[output_name]
        pred = predictions[output_name]
        obs = output_data.data

        # Gaussian negative log likelihood. The normalization is only constant
        # when the variance is; with an err_transform fitting the scatter, dropping
        # it would let the loss fall without bound as the modelled scatter grows.
        # For a full covariance this is 0.5 Σ_i [r_iᵀ Σ_i⁻¹ r_i + log det Σ_i], and
        # masked objects are left out.
        op = weight_operator(model, data, output_name, params)
        total_loss = float(total_loss) + float(neg_log_likelihood(op, pred - obs))

    return total_loss - _log_prior(model, data, params, latents_prior)
