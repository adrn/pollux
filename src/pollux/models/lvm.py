"""The general latent variable model (LVM) framework."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta, AutoGuide
from numpyro.infer.initialization import init_to_value

from ..data import PolluxData
from ..data.data import warn_if_unprocessed
from ..typing import (
    BatchedLatentsT,
    BatchedOutputT,
    OptimizerT,
    PackedParamsT,
    UnpackedParamsT,
)
from ._likelihood import (
    WeightOperator,
    check_error_model,
    chi2,
    weight_operator,
)
from .iterative import _participating_outputs, optimize_iterative
from .transforms import AbstractSingleTransform, NoOpTransform, TransformSequence

if TYPE_CHECKING:
    from .iterative import IterativeOptimizationResult, ParameterBlock


def select_outputs(
    spec: bool | Sequence[str] | Mapping[str, float] | None,
    names: Iterable[str],
    what: str,
) -> dict[str, float | None]:
    """Resolve an architecture's per-output selector into ``{name: value}``.

    Architectures take options that apply to some subset of their outputs. Rather
    than one argument per output, they take a single selector: ``True`` for every
    output, ``False`` for none, a sequence of names, or a mapping from name to a
    scalar setting.

    Parameters
    ----------
    spec
        The selector: ``True``, ``False``/``None``, a single output name, a sequence
        of output names, or a mapping from output name to a scalar.
    names
        The output names the selector is allowed to mention.
    what
        What is being selected, used in the error message for unknown names.

    Returns
    -------
    dict
        The selected output names, mapped to the given scalar or to ``None`` where
        no scalar was supplied.

    Examples
    --------
    >>> from pollux.models.lvm import select_outputs
    >>> select_outputs(True, ["label", "flux"], "scatter")
    {'label': None, 'flux': None}
    >>> select_outputs(["flux"], ["label", "flux"], "scatter")
    {'flux': None}
    >>> select_outputs({"flux": 5.0}, ["label", "flux"], "scatter")
    {'flux': 5.0}
    >>> select_outputs(False, ["label", "flux"], "scatter")
    {}

    A single name need not be wrapped in a list:

    >>> select_outputs("flux", ["label", "flux"], "scatter")
    {'flux': None}
    """
    names = list(names)

    if spec is True:
        return dict.fromkeys(names)
    if spec is False or spec is None:
        return {}

    # A str is a Sequence[str] of its own characters, so quadratic="flux" would
    # otherwise select 'f', 'l', 'u', 'x' and report all four as unknown outputs
    if isinstance(spec, str):
        spec = [spec]

    selected: dict[str, float | None] = (
        dict(spec) if isinstance(spec, Mapping) else dict.fromkeys(spec)
    )

    unknown = [name for name in selected if name not in names]
    if unknown:
        msg = (
            f"{what} names {sorted(unknown)} are not outputs of this model. "
            f"Expected some of: {names}"
        )
        raise ValueError(msg)

    return selected


def _latents_from_pars(
    pars: Mapping[str, Any], latents: BatchedLatentsT | None
) -> BatchedLatentsT:
    """The latents to work with: the ones passed, else the ones in ``pars``.

    Every method that takes both accepts the latents either way round, so the
    fallback and its error message live here rather than at each call site.
    """
    if latents is not None:
        return latents
    if "latents" not in pars:
        msg = (
            "No latents given and none found in pars['latents']. Either pass "
            "latents=... explicitly, or pass the parameters returned by "
            "optimize() / optimize_iterative(), which include the latents."
        )
        raise KeyError(msg)
    return pars["latents"]


class LVMOutput(eqx.Module):
    data_transform: AbstractSingleTransform | TransformSequence
    err_transform: AbstractSingleTransform | TransformSequence

    def unpack_pars(
        self, packed_pars: dict[str, Any], ignore_missing: bool = False
    ) -> tuple[
        dict[str, Any] | tuple[dict[str, Any], ...],
        dict[str, Any] | tuple[dict[str, Any], ...],
    ]:
        """Unpack parameters for this output's data and error transforms.

        Parameters
        ----------
        packed_pars
            Dictionary of packed parameters with "err:" prefixed keys for error
            transform parameters.
        ignore_missing
            If True, skip missing parameters instead of raising an error.

        Returns
        -------
        tuple
            A tuple of (data_pars, err_pars) where each element is either a
            dict (for single transforms) or a tuple of dicts (for transform sequences).
        """
        packed_data_pars: UnpackedParamsT = {}
        packed_err_pars: UnpackedParamsT = {}
        for name, value in packed_pars.items():
            if name.startswith("err:"):
                packed_err_pars[name[4:]] = value
            else:
                packed_data_pars[name] = value

        return self.data_transform.unpack_pars(
            packed_data_pars, ignore_missing=ignore_missing
        ), self.err_transform.unpack_pars(
            packed_err_pars, ignore_missing=ignore_missing
        )

    def pack_pars(
        self, unpacked_pars: dict[str, Any], ignore_missing: bool = False
    ) -> PackedParamsT:
        """Pack data and error parameters for this output.

        Parameters
        ----------
        unpacked_pars
            Dictionary with "data" and "err" keys containing the unpacked parameters
            for the data and error transforms respectively.
        ignore_missing
            If True, skip missing parameters instead of raising an error.

        Returns
        -------
        dict
            Flat dictionary with parameter names that include any necessary prefixes
            (e.g., "err:" for error parameters, "0:" for TransformSequence indices).
        """
        packed: dict[str, jax.Array] = {}

        # Pack data transform parameters
        data_pars = unpacked_pars.get("data", {})
        packed_data = self.data_transform.pack_pars(
            data_pars, ignore_missing=ignore_missing
        )
        packed.update(packed_data)

        # Pack error transform parameters with "err:" prefix
        err_pars = unpacked_pars.get("err", {})
        packed_err = self.err_transform.pack_pars(
            err_pars, ignore_missing=ignore_missing
        )
        for key, value in packed_err.items():
            packed[f"err:{key}"] = value

        return packed


class LVM(eqx.Module):
    """A generative latent variable model with multiple outputs.

    This is a general model-construction framework for constructing Latent Variable
    Models (LVMs). Each object is represented by a latent vector, and every observed
    output is generated as a transformation away from that vector. The outputs can be
    heterogeneous -- spectra, photometry, stellar labels, or anything else measured for
    the same objects -- and each one carries its own transform from the latents, plus an
    optional transform of its reported errors. The observed data (observed output
    values) are assumed to be drawn from a Gaussian about the predicted values. While
    the framework is general, it was written with stellar spectroscopic data in mind.

    Build a model by specifying the latent size and using :meth:`register_output` to
    create transforms to outputs. Then fit the model with :meth:`optimize` or
    :meth:`optimize_iterative`.

    We provide specific architectures for stellar spectroscopy as subclasses that
    register their own outputs: :class:`~pollux.models.Lux` and
    :class:`~pollux.models.Cannon`.

    Parameters
    ----------
    latent_size : int
        The size of the latent vector representation for each object (i.e. the embedded
        dimensionality).

    Examples
    --------
    >>> import pollux as plx
    >>> from pollux.models.transforms import LinearTransform, ScatterTransform
    >>> model = plx.LVM(latent_size=4)
    >>> model.register_output("label", LinearTransform(output_size=3))
    >>> model.register_output(
    ...     "flux",
    ...     LinearTransform(output_size=128),
    ...     err_transform=ScatterTransform(output_size=128),
    ... )
    >>> sorted(model.outputs)
    ['flux', 'label']

    Notes
    -----
    **Parameter Format**

    The :meth:`optimize` method returns parameters in a nested format::

        {
            "output_name": {
                "data": {"A": array, ...},  # Transform parameters
                "err": {"s": array, ...}    # Error transform parameters
            },
            "latents": array  # Per-object latent vectors
        }

    This same format should be used when passing parameters to :meth:`predict_outputs`.

    **Naming Restrictions**

    Output names and transform parameter names cannot contain colons (``':'``) as they
    are reserved for internal parameter naming in numpyro.
    """

    latent_size: int
    outputs: dict[str, LVMOutput] = eqx.field(default_factory=dict)

    def register_output(
        self,
        name: str,
        data_transform: AbstractSingleTransform | TransformSequence,
        err_transform: AbstractSingleTransform | TransformSequence | None = None,
    ) -> None:
        """Register a new output of the model given a specified transform.

        Parameters
        ----------
        name
            The name of the output. If you intend to use this model with numpyro and
            specified data, this name should correspond to the name of data passed in
            via a `pollux.data.PolluxData` object. The name cannot contain colons (':')
            as they are reserved for internal parameter naming.
        data_transform
            A specification of the transformation function that takes a latent vector
            representation in and predicts the output values.
        """
        if ":" in name:
            msg = (
                f"Output name '{name}' contains ':' which is reserved for internal "
                "parameter naming. Please use a different name."
            )
            raise ValueError(msg)
        if name in self.outputs:
            msg = f"Output with name {name} already exists"
            raise ValueError(msg)
        if err_transform is None:
            err_transform = NoOpTransform()
        self.outputs[name] = LVMOutput(data_transform, err_transform)

    def predict_outputs(
        self,
        pars: dict[str, Any],
        latents: BatchedLatentsT | None = None,
        names: list[str] | str | None = None,
    ) -> dict[str, BatchedOutputT]:
        """Predict output values for given parameters and latent vectors.

        Parameters
        ----------
        pars
            A dictionary of parameters for each output transformation in the model,
            in the nested format returned by :meth:`optimize`::

                {
                    "output_name": {
                        "data": {...} or [...],  # Transform parameters
                        "err": {...}             # Error transform parameters
                    },
                    "latents": array  # Used when ``latents`` is not passed
                }

            For single transforms, ``"data"`` is a dict: ``{"A": array, "b": array}``

            For :class:`TransformSequence`, ``"data"`` is a tuple of dicts:
            ``({"A": array}, {"b": array})``

        latents
            The latent vectors that transform into the outputs, with shape
            ``(n_objects, latent_size)``. If not passed, the latents are read from
            ``pars["latents"]`` -- which is where :meth:`optimize` puts them, so a
            round trip needs nothing but the optimized parameters. Pass this
            explicitly to predict for one set of objects using output parameters
            fitted on another, as when applying a trained model to a test set.
        names
            A single string or a list of output names to predict. If ``None``, predict
            all outputs (default).

        Returns
        -------
        dict
            A dictionary of predicted output values, where the keys are the output
            names and values are arrays of shape ``(n_objects, output_size)``.

        Examples
        --------
        Predict for the objects the model was optimized against::

            pars, _ = model.optimize(train_data, num_steps=1000, rng_key=key)
            predictions = model.predict_outputs(pars)

        Predict for a test set, holding the output parameters at their trained
        values::

            predictions = model.predict_outputs(
                model.output_pars(pars), latents=test_pars["latents"]
            )
        """
        # The argument order used to be (latents, pars). Stale positional calls would
        # otherwise reach the parameter walk below and fail somewhere confusing.
        if not isinstance(pars, Mapping):
            msg = (
                f"Expected a dict of parameters as the first argument, got "
                f"{type(pars).__name__}. predict_outputs() takes the parameters "
                "first and the latents second: predict_outputs(pars) reads the "
                "latents from pars['latents'], or pass "
                "predict_outputs(pars, latents=...) explicitly."
            )
            raise TypeError(msg)

        latents = _latents_from_pars(pars, latents)

        if latents.shape[-1] != self.latent_size:
            msg = (
                f"Latent vectors have size {latents.shape[-1]} along their final axis, "
                f"but expected them to have size {self.latent_size} "
            )
            raise ValueError(msg)

        if names is None:
            names = list(self.outputs.keys())
        elif isinstance(names, str):
            names = [names]

        data_pars = {}
        for name in names:
            # A transform with no learnable parameters -- NoOpTransform,
            # PolyFeatureTransform -- never appears in a parameter dict, so a missing
            # entry means "this output has no parameters", not "the caller forgot one"
            output_pars = pars.get(name, {})
            if not isinstance(output_pars, dict):
                msg = (
                    f"Expected dict for parameters of output '{name}', "
                    f"got {type(output_pars).__name__}"
                )
                raise TypeError(msg)

            if output_pars and "data" not in output_pars and "err" not in output_pars:
                msg = (
                    f"Parameters for output '{name}' have no 'data' or 'err' key. "
                    "Transform parameters must be nested under 'data' (and error "
                    f"transform parameters under 'err'), as in "
                    f"{{'{name}': {{'data': {{'A': ...}}}}}} -- which is the format "
                    "optimize() returns."
                )
                raise ValueError(msg)

            data_pars[name] = output_pars.get("data", {})

        results = {}
        for name in names:
            if isinstance(data_pars[name], dict):
                results[name] = self.outputs[name].data_transform.apply(
                    latents, **data_pars[name]
                )
            else:
                results[name] = self.outputs[name].data_transform.apply(
                    latents, *data_pars[name]
                )

        return results

    def per_object_param_names(self) -> set[str]:
        """Packed names of the parameters that are one-per-object.

        The latents are the obvious ones, but a transform can declare parameters
        shaped by ``"data_size"`` too -- a per-object offset, say -- and those are
        equally tied to the objects they were fitted on.

        Which parameters those are is *measured* rather than read off a type: the
        transform's priors are expanded at two different data sizes, and any
        parameter whose shape moves with the data size is per-object. That way it
        works for any transform, including ones defined by a user.
        """
        per_object = {"latents"}

        for output_name, output in self.outputs.items():
            for kind, transform in (
                ("", output.data_transform),
                ("err:", output.err_transform),
            ):
                small = transform.get_expanded_priors(self.latent_size, data_size=2)
                large = transform.get_expanded_priors(self.latent_size, data_size=3)
                per_object.update(
                    f"{output_name}:{kind}{name}"
                    for name, prior in small.items()
                    if prior.batch_shape != large[name].batch_shape
                )

        return per_object

    def output_pars(self, pars: dict[str, Any]) -> dict[str, Any]:
        """Return the parameters that carry over from one set of objects to another.

        That is everything except the parameters tied to the objects they were fitted
        on: the latents, and any transform parameter shaped by ``"data_size"``. This
        is the dict to pass as ``fixed_pars`` when applying a trained model to new
        objects.

        Parameters
        ----------
        pars
            A parameter dictionary, as returned by :meth:`optimize` or
            :meth:`optimize_iterative`.

        Returns
        -------
        dict
            ``pars`` with the per-object entries removed. Outputs left with no
            parameters at all are dropped entirely.

        Examples
        --------
        >>> import pollux as plx
        >>> from pollux.models.transforms import LinearTransform
        >>> model = plx.LVM(latent_size=2)
        >>> model.register_output("flux", LinearTransform(output_size=3))
        >>> pars = {"latents": [[0.0, 0.0]], "flux": {"data": {"A": 2}, "err": {}}}
        >>> model.output_pars(pars)
        {'flux': {'data': {'A': 2}, 'err': {}}}

        See Also
        --------
        per_object_param_names : which parameters this drops, and why.
        """
        per_object = self.per_object_param_names()

        # Work in the flat "output:param" naming, which is what the prior expansion
        # used to decide what is per-object, then rebuild the nested layout
        packed = self.pack_numpyro_pars(pars, ignore_missing=True)
        kept = {k: v for k, v in packed.items() if k not in per_object}
        return self.unpack_numpyro_pars(kept, ignore_missing=True)

    def setup_numpyro(
        self,
        latents: BatchedLatentsT,
        data: PolluxData,
        names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Sample parameters and set up basic numpyro model.

        Parameters
        ----------
        latents
            The latent vectors that transform into the outputs. Whether these are
            inferred or known depends on the architecture: in
            :class:`~pollux.models.Lux` they are free parameters, whereas in
            :class:`~pollux.models.Cannon` they are the observed stellar labels of the
            training set.
        data
            A dictionary-like object of observed data for each output. The keys should
            correspond to the output names.
        names
            A single string or a list of output names to set up. If None, set up all
            outputs (default).

        Returns
        -------
        dict
            A dictionary of sampled parameters for each output.
        """
        output_names = names or list(self.outputs.keys())

        data_pars: dict[str, dict[str, jax.Array]] = {}
        err_pars: dict[str, dict[str, jax.Array]] = {}
        for output_name in output_names:
            output = self.outputs[output_name]

            # Priors for latent -> data transformation. Use the naming scheme
            # "output_name:param_name"; for a TransformSequence, param_name
            # already includes its own "{index}:{param}" prefix.
            data_priors = output.data_transform.get_expanded_priors(
                latent_size=self.latent_size, data_size=len(data)
            )
            data_pars[output_name] = {
                param_name: numpyro.sample(f"{output_name}:{param_name}", prior)
                for param_name, prior in data_priors.items()
            }

            # Priors and parameters for transformation of the errors:
            err_priors = output.err_transform.get_expanded_priors(
                latent_size=self.latent_size, data_size=len(data)
            )
            err_pars[output_name] = {
                param_name: numpyro.sample(f"{output_name}:err:{param_name}", prior)
                for param_name, prior in err_priors.items()
            }

        # Wrap data_pars in nested format for predict_outputs
        nested_pars = {k: {"data": v} for k, v in data_pars.items()}
        outputs = self.predict_outputs(nested_pars, latents, names=output_names)
        for output_name in output_names:
            pred = outputs[output_name]
            output_data = data[output_name]
            err_transform = self.outputs[output_name].err_transform
            check_error_model(self, data, output_name)

            if output_data.is_mvn:
                # A full covariance per object: batch (N,), event (D,). The
                # err_transform maps the stored Cholesky factors to the ones the model
                # uses; with no error parameters it hands them back untouched, so a
                # fixed covariance is never refactorized.
                tril = err_transform.apply(
                    output_data.cov_tril, **err_pars[output_name]
                )
                obs_dist = dist.MultivariateNormal(pred, scale_tril=tril)
                if output_data.mask is not None:
                    obs_dist = obs_dist.mask(output_data.mask)
            else:
                # TODO NOTE: failure mode where .err is None and the err_transform
                # doesn't add a modeled intrinsic scatter. Detect this and raise?
                err = err_transform.apply(output_data.err, **err_pars[output_name])
                obs_dist = dist.Normal(pred, err)
                if output_data.mask is not None:
                    mask = output_data.mask
                    obs_dist = obs_dist.mask(mask[:, None] if mask.ndim == 1 else mask)

            # Masked objects carry placeholder data and covariances (see OutputData),
            # so their log-probability is finite and the mask's `where` drops it
            # without a nan reaching any gradient.
            numpyro.sample(f"obs:{output_name}", obs_dist, obs=output_data.data)

        for output_name in output_names:
            data_pars[output_name].update(err_pars.get(output_name, {}))

        return data_pars

    def _resolve_latents_prior(
        self, latents_prior: dist.Distribution | bool | None
    ) -> dist.Distribution:
        """The latents prior as a distribution, expanded to the latent size.

        ``None`` means a unit Gaussian and ``False`` means an improper uniform, which
        is the convention every method taking a ``latents_prior`` follows.
        """
        if latents_prior is None:
            prior = dist.Normal()

        elif latents_prior is False:
            prior = dist.ImproperUniform(dist.constraints.real, (), event_shape=())

        elif not isinstance(latents_prior, dist.Distribution):
            msg = "latents_prior must be a numpyro distribution instance"
            raise TypeError(msg)

        else:
            prior = latents_prior

        # A prior with event dimensions of its own -- a MultivariateNormal over the
        # whole latent vector -- already covers the latent axis, so there is nothing
        # to expand; expanding it would add a trailing axis instead.
        event = tuple(prior.event_shape)
        if event:
            if event != (self.latent_size,):
                msg = (
                    f"latents_prior has event shape {event}, but the latent vectors "
                    f"have size {self.latent_size}. A correlated prior over the "
                    f"latents needs event shape ({self.latent_size},)."
                )
                raise ValueError(msg)
        elif prior.batch_shape != (self.latent_size,):
            prior = prior.expand((self.latent_size,))

        return prior

    def latent_uncertainties(
        self,
        data: PolluxData,
        pars: dict[str, Any],
        *,
        latents: BatchedLatentsT | None = None,
        names: list[str] | str | None = None,
        latents_prior: dist.Distribution | bool | None = None,
        covariance: bool = False,
    ) -> jax.Array:
        """Per-object latent uncertainties from Hessian of the likelihood.

        This computes estimates of the uncertainties on the latents for each object,
        given the fitted model parameters and the data the latents were determined from.

        This inverts the Hessian of the objective with respect to each object's latent
        vector (at fixed output parameters) evaluated at the fitted latents. This is the
        Laplace approximation to the latents' posterior: the width of the Gaussian that
        matches the objective's curvature at the optimum.

        Parameters
        ----------
        data
            The data the latents were fitted to.
        pars
            Fitted parameters, as returned by :meth:`optimize` or
            :meth:`optimize_iterative`.
        latents
            The latents to evaluate the curvature at. If not passed, read from
            ``pars["latents"]``.
        names
            Which outputs contribute. If ``None``, every registered output the data
            carries -- the right choice when the latents were fitted against all of
            them. Pass a subset to match a fit that used one: inferring labels from
            spectra alone means ``names="flux"``, and the uncertainties are then a
            statement about what the spectrum alone constrains.
        latents_prior
            The prior on the latents, which contributes its own curvature. Follows the
            same convention as :meth:`optimize`: ``None`` for a unit Gaussian, ``False``
            for none at all. **Pass the same value you fitted with**, or the width will
            not correspond to the optimum it is reported at.
        covariance
            If True, return the full ``(n_objects, latent_size, latent_size)``
            covariance matrices instead of just the standard deviations. The
            off-diagonals are the correlations between latents.

        Returns
        -------
        array
            Standard deviations of shape ``(n_objects, latent_size)``, or covariance
            matrices of shape ``(n_objects, latent_size, latent_size)``. An object
            whose curvature implies a negative variance gets ``nan`` -- see below.

        Examples
        --------
        After inferring labels from spectra alone, with the trained output parameters
        held fixed::

            res = model.optimize_iterative(
                test_data, blocks=["latents"], fixed_pars=model.output_pars(pars)
            )
            errs = model.latent_uncertainties(test_data, res.params, names="flux")

        Notes
        -----
        These are formal errors: they do not incorporate model uncertainty (either from
        training or from incomplete or faulty optimization of the model).

        This is only meaningful evaluated *at* an optimum. A model whose outputs are
        nonlinear in the latents -- :class:`~pollux.models.Cannon`,
        :class:`~pollux.models.Clam` -- is not convex in them, so away from a stationary
        point the Hessian can be indefinite, and a negative curvature direction is not
        an uncertainty. Those entries come back as ``nan`` rather than as a number, so a
        fit that did not converge for some objects shows up instead of quietly reporting
        a tiny error bar for them. The pseudo-inverse is used for the same reason: an
        object that the data barely constrain can produce a singular Hessian.

        For a model that *is* linear in the latents, like :class:`~pollux.models.Lux`,
        the objective is exactly quadratic and these are the exact posterior widths
        rather than an approximation.
        """
        latents = _latents_from_pars(pars, latents)

        if isinstance(names, str):
            names = [names]
        active = _participating_outputs(self, data) if names is None else names

        missing = [name for name in active if name not in data]
        if missing:
            msg = (
                f"No data for output(s) {sorted(missing)}, so they contribute no "
                "curvature. Pass only outputs the data carries."
            )
            raise ValueError(msg)

        observed = {name: data[name].data for name in active}
        weights = {name: weight_operator(self, data, name, pars) for name in active}

        prior = self._resolve_latents_prior(latents_prior)
        # An improper uniform is flat, so it adds nothing to the curvature -- and has
        # no log_prob to ask for
        # (looking through the expand() wrapper _resolve_latents_prior puts on it)
        base = prior
        while isinstance(base, dist.ExpandedDistribution | dist.Independent):
            base = base.base_dist
        use_prior = not isinstance(base, dist.ImproperUniform)

        def neg_log_post(
            z: jax.Array,
            obs: dict[str, jax.Array],
            weight: dict[str, WeightOperator],
        ) -> jax.Array:
            # One object: rᵀ Σ⁻¹ r per output, by whitening for a full covariance.
            # A masked object's term is zero, so it adds no curvature.
            pred = self.predict_outputs(pars, latents=z[None], names=active)
            total = sum(
                chi2(weight[name], obs[name] - pred[name][0]) for name in active
            )
            if use_prior:
                return 0.5 * total - jnp.sum(prior.log_prob(z))
            return jnp.array(0.5 * total)

        hess = jax.vmap(jax.hessian(neg_log_post))(latents, observed, weights)
        cov = jnp.linalg.pinv(hess)
        # A singular Hessian -- an object masked in every output, or one whose data
        # cannot see some latent direction, under a flat prior -- has no inverse.
        # The pseudo-inverse reports zero variance along the unseen directions,
        # which would read as perfectly measured when nothing constrains them. Such
        # objects get nan, for the full covariance and the standard deviations alike.
        # (The threshold matches the one pinv uses to drop singular values.)
        eig = jnp.abs(jnp.linalg.eigvalsh(hess))
        rtol = 10 * hess.shape[-1] * jnp.finfo(hess.dtype).eps
        singular = jnp.min(eig, axis=-1) <= rtol * jnp.max(eig, axis=-1)
        cov = jnp.where(singular[:, None, None], jnp.nan, cov)
        if covariance:
            return cov

        # A negative variance means the Hessian is indefinite for that object, which
        # means it is not at a minimum and there is no width to report. NaN says so;
        # clipping to zero would read as an infinitely well-measured latent.
        var = jnp.diagonal(cov, axis1=-2, axis2=-1)
        return jnp.where(var > 0, jnp.sqrt(var), jnp.nan)

    def default_numpyro_model(
        self,
        data: PolluxData,
        latents_prior: dist.Distribution | bool | None = None,
        fixed_pars: PackedParamsT | None = None,
        names: list[str] | None = None,
        custom_model: Callable[[BatchedLatentsT, dict[str, Any], PolluxData], None]
        | None = None,
    ) -> None:
        """Create the default numpyro model for this LVM model.

        The default model uses the specified latent vector prior and assumes that the
        data are Gaussian distributed away from the true (predicted) values given the
        specified errors.

        Parameters
        ----------
        data
            A dictionary of observed data.
        latents_prior
            The prior distribution for the latent vectors. If not specified, use a unit
            Gaussian. If False, use an improper uniform prior.
        fixed_pars
            A dictionary of fixed parameters to condition on. If None, all parameters
            will be sampled.
        names
            A list of output names to include in the model. If None, include all outputs.
        custom_model
            Optional callable that takes latents, pars, and data and adds custom
            modeling components.
        """
        n_data = len(data)
        _latents_prior = self._resolve_latents_prior(latents_prior)

        # Use condition handler to fix parameters if specified
        with numpyro.handlers.condition(data=fixed_pars or {}):
            latents = numpyro.sample(
                "latents",
                _latents_prior,
                sample_shape=(n_data,),
            )
            pars = self.setup_numpyro(latents, data, names=names)

        # Call the custom model function if provided
        if custom_model is not None:
            custom_model(latents, pars, data)

    def optimize(
        self,
        data: PolluxData,
        num_steps: int,
        rng_key: jax.Array,
        optimizer: OptimizerT | None = None,
        latents_prior: dist.Distribution | bool | None = None,
        custom_model: Callable[[BatchedLatentsT, dict[str, Any], PolluxData], None]
        | None = None,
        fixed_pars: UnpackedParamsT | None = None,
        initial_params: UnpackedParamsT | None = None,
        names: list[str] | None = None,
        svi_run_kwargs: dict[str, Any] | None = None,
        progress: bool = True,
        guide: type[AutoGuide] | AutoGuide | None = None,
        init_loc_fn: Callable[..., Any] | None = None,
    ) -> tuple[UnpackedParamsT, Any]:
        """Optimize the model parameters using SVI.

        Parameters
        ----------
        data
            The observed data to optimize against.
        num_steps
            Number of SVI optimization steps.
        rng_key
            JAX random key for the optimization.
        optimizer
            Numpyro optimizer to use. Defaults to
            ``numpyro.optim.Adam(step_size=1e-3)``.
        latents_prior
            Prior distribution for the latent vectors. If ``None``, uses a unit
            Gaussian. If ``False``, uses an improper uniform prior.
        custom_model
            Optional callable for custom modeling components.
        fixed_pars
            Parameters to hold fixed during optimization.
        initial_params
            Where to start the fit, as an unpacked parameter dict of the same shape
            :meth:`optimize_iterative` takes and this method returns, so the output of
            one fit can seed the next. If ``None``, the guide picks its own starting
            point, which for ``AutoDelta`` is ``init_to_median`` -- a draw from the
            priors, and a poor start for anything with a badly multi-modal or highly
            structured optimum.

            A partial dict is allowed, but mind what it costs: naming *any* site here
            switches every site to numpyro's ``init_to_value``, and the ones left out
            fall back to ``init_to_uniform`` -- a uniform draw on ``(-2, 2)`` in
            *unconstrained* space, not the prior median. So ``{"latents": z}`` alone
            leaves a linear map at a random draw rather than at its median. Pass the
            full dict unless you mean that.

            Values have to lie inside each site's support. A scatter parameter
            warm-started at exactly zero becomes ``log(0)`` and surfaces as numpyro's
            unhelpful "Cannot find valid initial parameters".

            Mutually exclusive with ``init_loc_fn``, which is the same knob spelled out
            longhand.
        names
            Output names to include. If ``None``, includes all outputs.
        svi_run_kwargs
            Additional keyword arguments passed to ``SVI.run()``. An explicit
            ``progress_bar`` here wins over ``progress``.
        progress
            Whether to display a progress bar.
        guide
            The autoguide to use for variational inference. Can be:

            - ``None`` (default): uses ``AutoDelta`` for MAP estimation.
            - A guide class (e.g. ``AutoNormal``): will be instantiated with the
              model function.
            - A guide instance: used directly (must already be constructed with
              the model function).
        init_loc_fn
            Where the guide starts from, as one of numpyro's ``init_to_*`` functions --
            the escape hatch for the strategies ``initial_params`` cannot express, such
            as ``init_to_sample`` or a non-default ``init_to_uniform`` radius. To start
            from known parameter values, use ``initial_params`` instead; it builds the
            ``init_to_value`` strategy for you. Mutually exclusive with
            ``initial_params``, and cannot be combined with an already-constructed
            ``guide`` instance, which carries its own.

        Examples
        --------
        Seed a fit with the parameters from a previous one::

            pars, _ = model.optimize(
                data, num_steps=1000, rng_key=key, initial_params=earlier_pars
            )

        """

        warn_if_unprocessed(data, "optimize()")

        # Default to using Adam optimizer. numpyro's Adam has no default step
        # size; 1e-3 matches the default used by optimize_iterative's SVI blocks.
        optimizer = optimizer or numpyro.optim.Adam(step_size=1e-3)

        # ignore_missing=True: fixed_pars typically holds only a subset of the
        # parameters, namely the ones to hold fixed during optimization
        model: Any = partial(
            self.default_numpyro_model,
            fixed_pars=(
                None
                if fixed_pars is None
                else self.pack_numpyro_pars(fixed_pars, ignore_missing=True)
            ),
            names=names,
            latents_prior=latents_prior,
            custom_model=custom_model,
        )

        # The RNG key shouldn't have a massive impact here, since it is only used
        # internally by stochastic optimizers:
        svi_key, sample_key = jax.random.split(rng_key, 2)

        # An explicit svi_run_kwargs['progress_bar'] still wins over progress=
        svi_run_kwargs = {"progress_bar": progress, **(svi_run_kwargs or {})}

        # Assigning init_loc_fn here rather than branching later means the
        # already-constructed-guide check below covers initial_params too
        if initial_params:
            if init_loc_fn is not None:
                msg = (
                    "Pass initial_params or init_loc_fn, one or the other: "
                    "initial_params is a shorthand for building an init_to_value "
                    "strategy, so passing both is ambiguous."
                )
                raise ValueError(msg)
            # ignore_missing=True: a partial dict is allowed, e.g. carrying only the
            # output parameters over from an earlier fit
            init_loc_fn = init_to_value(
                values=self.pack_numpyro_pars(initial_params, ignore_missing=True)
            )

        # init_loc_fn is keyword-only on every numpyro AutoGuide, so this is uniform
        guide_kwargs = {} if init_loc_fn is None else {"init_loc_fn": init_loc_fn}

        if guide is None:
            _guide = AutoDelta(model, **guide_kwargs)
        elif isinstance(guide, type) and issubclass(guide, AutoGuide):
            _guide = guide(model, **guide_kwargs)
        elif isinstance(guide, AutoGuide):
            if init_loc_fn is not None:
                msg = (
                    "initial_params/init_loc_fn has no effect on an already-constructed "
                    "guide, which has picked its starting point. Pass init_loc_fn to the "
                    "guide's own constructor, or pass a guide class here and let "
                    "optimize() build it."
                )
                raise ValueError(msg)
            _guide = guide
        else:
            msg = (
                "guide must be None, an AutoGuide subclass, or an AutoGuide instance, "
                f"got {type(guide)}"
            )
            raise TypeError(msg)

        svi = SVI(model, _guide, optimizer, Trace_ELBO())
        svi_results = svi.run(svi_key, num_steps, data, **svi_run_kwargs)
        packed_MAP_pars = _guide.sample_posterior(sample_key, svi_results.params)

        unpacked_pars = self.unpack_numpyro_pars(
            packed_MAP_pars,
            ignore_missing=bool(fixed_pars is not None or names is not None),
        )
        # TODO: should the pars get their own object?
        return unpacked_pars, svi_results

    def optimize_iterative(
        self,
        data: PolluxData,
        blocks: "list[ParameterBlock] | list[str] | None" = None,
        fixed_pars: UnpackedParamsT | None = None,
        max_cycles: int = 10,
        tol: float = 1e-6,
        rng_key: jax.Array | None = None,
        initial_params: UnpackedParamsT | None = None,
        latents_prior: dist.Distribution | bool | None = None,
        progress: bool = True,
        block_options: "dict[str, dict[str, Any]] | None" = None,
    ) -> "IterativeOptimizationResult":
        """Optimize using iterative parameter block coordinate descent.

        This cycles through blocks of parameters, optimizing each while holding the
        others fixed. Wherever a sub-problem turns out to be quadratic it is solved
        exactly by weighted least squares, which needs no learning rate and no step
        count. Whether it is quadratic is established by linearizing the transform, so
        composed models count too -- a slice of the latents feeding a linear branch,
        polynomial features feeding a linear layer, a linear map plus a fixed offset.

        Which blocks those are is decided by measurement rather than by transform type:

        - the **latents** can be solved exactly when every output with data is affine
          in them. That covers a bare linear map, but equally a slice of the latents
          feeding a linear branch, a ``ConcatenateTransform`` of linear children, or a
          linear map plus a fixed per-object offset.
        - an **output's own parameters** can be solved exactly when its transform ends
          in a linear layer that holds all of the transform's parameters. Anything
          before that layer is just run forward to make features -- which is what lets
          the Cannon's polynomial expansion work.

        Blocks that do not qualify fall back to SVI, and say so with a
        :class:`~pollux.exceptions.PolluxLinearizationWarning` naming each block and
        the reason. ``result.blocks`` reports what each block actually ran with.

        Parameters
        ----------
        data
            The training data.
        blocks
            List of :class:`~pollux.models.ParameterBlock` specifications, or a list of
            strings naming which parameter groups to optimize (e.g. ``["latents"]``).
            Strings become blocks with an inferred optimizer (``"least_squares"`` where
            the sub-problem allows it). If ``None``, alternates between the latents and
            each output that has something to fit. A block spec is ``"latents"``,
            ``"output_name"``, ``"output_name:data"`` or ``"output_name:err"``.
        fixed_pars
            Parameters to hold fixed during optimization. When provided alongside
            string ``blocks``, ``fixed_pars`` is merged with the optimized parameters
            before returning, so the result is a complete parameter dict. Ignored when
            ``initial_params`` is also given (you are responsible for merging then).
            :meth:`output_pars` builds the right dict for applying a trained model to
            new objects.
        max_cycles
            Maximum number of full optimization cycles. Note this method defaults to
            10, where :func:`~pollux.models.optimize_iterative` defaults to 100.
        tol
            Convergence tolerance. Each cycle is measured by the fraction of the total
            loss improvement so far that it contributed, and the fit stops once that
            fraction stays below ``tol`` for two consecutive cycles. Being a ratio of
            two differences it is free of the constant in the loss, so it does not
            depend on the units of the data or the size of the uncertainties.
        rng_key
            JAX random key. Required when any block uses SVI (i.e. its optimizer is not
            ``"least_squares"``) or when ``initial_params`` is None, where it is used to
            sample starting values from the priors.
        initial_params
            Initial parameter values. If None and ``fixed_pars`` is given, built by
            merging ``fixed_pars`` with zero-initialized optimized params. If both are
            None, initialized from the priors.
        latents_prior
            Prior distribution for the latents. If None, uses ``Normal(0, 1)``. This
            also sets the regularization strength of the closed-form latent solve.
            ``False`` means an improper uniform, which regularizes not at all: the
            latent solve becomes a plain weighted least squares, and can be singular
            for an object the data barely constrain.
        progress
            Whether to display a progress bar.

        Returns
        -------
        IterativeOptimizationResult
            Holds ``params`` (the optimized parameters, including any ``fixed_pars``),
            ``losses_per_cycle``, ``n_cycles``, ``converged``, and ``blocks`` as they
            were actually run.

        Examples
        --------
        Default blocks, letting the model decide what can be solved exactly::

            result = model.optimize_iterative(train_data, max_cycles=20)
            opt_pars = result.params

        Applying a trained model to new objects: fit only the latents, holding
        everything that carries over fixed::

            test_result = model.optimize_iterative(
                test_data, blocks=["latents"], fixed_pars=model.output_pars(opt_pars)
            )

        **Controlling the SVI blocks.** Any block that cannot be solved in closed form
        runs Adam at ``step_size=1e-3`` for 1000 steps. Both are usually worth raising.
        Pass :class:`~pollux.models.ParameterBlock` instances instead of strings to set
        them per block, and mix in ``optimizer="least_squares"`` for the blocks that do
        have an exact solve::

            from pollux.models import ParameterBlock

            result = model.optimize_iterative(
                train_data,
                blocks=[
                    ParameterBlock(
                        "latents", "latents",
                        num_steps=500, optimizer_kwargs={"step_size": 1e-2},
                    ),
                    ParameterBlock("flux:data", "flux:data", optimizer="least_squares"),
                    ParameterBlock(
                        "flux:err", "flux:err",
                        num_steps=500, optimizer_kwargs={"step_size": 1e-2},
                    ),
                ],
                max_cycles=20,
                rng_key=jax.random.PRNGKey(42),
            )

        A different optimizer entirely goes in the same place::

            import numpyro.optim

            block = ParameterBlock(
                "flux:err", "flux:err",
                optimizer=numpyro.optim.SGD, optimizer_kwargs={"step_size": 1e-4},
            )

        See Also
        --------
        pollux.models.optimize_iterative : the underlying function.
        pollux.models.ParameterBlock : per-block optimizer, step size and step count.
        """
        return optimize_iterative(
            model=self,
            data=data,
            blocks=blocks,
            fixed_pars=fixed_pars,
            max_cycles=max_cycles,
            tol=tol,
            rng_key=rng_key,
            initial_params=initial_params,
            latents_prior=latents_prior,
            progress=progress,
            block_options=block_options,
        )

    def unpack_numpyro_pars(
        self, pars: PackedParamsT, ignore_missing: bool = False
    ) -> dict[str, Any]:
        """Unpack numpyro parameters into separate data and error parameter structures.

        numpyro parameters use names like "output_name:param_name" to make the numpyro
        internal names unique. This method unpacks these into two nested dictionaries:
        one for data transform parameters and one for error transform parameters.

        For TransformSequence outputs, data parameters are further unpacked from the
        flattened "{index}:{param}" format into a tuple of parameter dictionaries.

        Parameters
        ----------
        pars
            A dictionary of numpyro parameters. The keys should be in the format
            "output_name:param_name" or "output_name:err:param_name".
        ignore_missing
            If True, skip parameters that are missing from the pars dict.

        Returns
        -------
        dict
            A nested dictionary with keys as output names. Each output name is a key with
            a dict value containing "data" and "err" keys:

            - For single transforms, "data" values are parameter dictionaries
            - For TransformSequence, "data" values are tuples of parameter dictionaries
            - "err" values follow the same structure as "data" for the error transforms
            - "err" will be an empty dict {} if there are no error parameters
            - Non-output parameters (like "latents") are passed through at the top level

            Example structure::

                {
                    # "err" is empty if the output has no error parameters
                    "flux": {"data": {...} or (...), "err": {}},
                    "label": {"data": {...}, "err": {...}},
                    "latents": array
                }
        """
        unpacked_pars: dict[str, Any] = {}

        pars_by_output: dict[str, dict[str, Any]] = defaultdict(dict)
        for name, value in pars.items():
            if ":" in name:  # name associated with an output, like "flux:p1"
                output_name, *therest = name.split(":")

                if output_name not in self.outputs:
                    msg = (
                        f"Invalid output name {output_name} - expected one of: "
                        f"{list(self.outputs.keys())}"
                    )
                    raise ValueError(msg)

                pars_by_output[output_name][":".join(therest)] = value

            else:  # names not associated with outputs, like "latents", get passed thru
                unpacked_pars[name] = value

        for output, _pars in pars_by_output.items():
            data_pars, err_pars = self.outputs[output].unpack_pars(
                _pars, ignore_missing=ignore_missing
            )
            unpacked_pars[output] = {"data": data_pars, "err": err_pars}

        return unpacked_pars

    def pack_numpyro_pars(
        self,
        pars: UnpackedParamsT,
        ignore_missing: bool = False,
    ) -> PackedParamsT:
        """Pack parameters into a flat dictionary keyed on numpyro names.

        This method is the inverse of `unpack_numpyro_pars`. It takes a nested
        dictionary of parameters and flattens it into a dictionary keyed on numpyro
        parameter names.

        Parameters
        ----------
        pars
            A nested dictionary with keys as output names. Each output name should
            be a key with a dict value containing "data" and optionally "err" keys.
            The "err" key can be omitted if there are no error parameters for that output.
            For TransformSequence outputs, "data" values should be tuples/lists of
            parameter dictionaries. Non-output parameters (like "latents") can exist at
            the top level.

            Example structure::

                {
                    "flux": {"data": {...} or (...)},  # err key optional
                    "label": {"data": {...}, "err": {...}},  # err key included
                    "latents": array
                }

        Returns
        -------
        dict
            A dictionary of numpyro parameters. The keys are in the format
            "output_name:param_name" for data parameters and "output_name:err:param_name"
            for error parameters.
        """
        packed: dict[str, jax.Array] = {}

        for output_name, output in self.outputs.items():
            if output_name not in pars and not ignore_missing:
                msg = f"Missing parameters for output {output_name}"
                raise ValueError(msg)

            output_pars = dict(pars.get(output_name, {}))
            tmp = output.pack_pars(
                {
                    "data": output_pars.get("data", {}),
                    "err": output_pars.get("err", {}),
                },
                ignore_missing=ignore_missing,
            )
            # Add output name prefix to all parameter keys
            for key, value in tmp.items():
                packed[f"{output_name}:{key}"] = value

        # Handle non-output parameters (like latents)
        for name in pars:
            if name not in self.outputs:
                packed[name] = jnp.array(pars[name])

        return packed
