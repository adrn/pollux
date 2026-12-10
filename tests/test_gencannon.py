"""Tests for the GenCannon architecture."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pollux as plx
import pollux.exceptions as plx_exceptions
from pollux._linalg import weighted_least_squares
from pollux.models import Cannon, GenCannon
from pollux.models.transforms import LinearTransform, TransformSequence

jax.config.update("jax_enable_x64", True)


# With poly_degree above 1 the spectrum is not affine in the latents, so the latents
# block is downgraded from a closed form to gradient descent -- correctly, and loudly.
# GenCannon users will meet this warning too, and unlike a Cannon they cannot avoid it
# by pinning the latents, because the extra latents have nothing to be pinned to.
expect_latents_fallback = pytest.mark.filterwarnings(
    "ignore:optimize_iterative could not use closed-form:"
    "pollux.exceptions.PolluxLinearizationWarning"
)


def _make_data(model, rng, n_stars, label_err=1e-3, flux_err_range=(0.02, 0.2)):
    """Data generated from a known design matrix and known coefficients.

    The labels are the head of the latent vector, so they are reported exactly (up to
    ``label_err``) while the extra latents are never observed -- which is the situation
    the model is meant to be fitted in.
    """
    n_flux = model.outputs["flux"].data_transform.output_size
    latents = jnp.array(rng.normal(size=(n_stars, model.latent_size)))
    theta = jnp.array(rng.normal(size=(n_flux, model.n_features)))
    flux_err = jnp.array(rng.uniform(*flux_err_range, size=(n_stars, n_flux)))
    flux = (
        model.get_features(latents) @ theta.T
        + jnp.array(rng.normal(size=flux_err.shape)) * flux_err
    )
    labels = latents[:, : model.label_size]
    data = plx.data.PolluxData(
        label=plx.data.OutputData(
            labels, err=jnp.full((n_stars, model.label_size), label_err)
        ),
        flux=plx.data.OutputData(flux, err=flux_err),
    )
    return {
        "data": data,
        "latents": latents,
        "labels": labels,
        "theta": theta,
        "flux": flux,
        "flux_err": flux_err,
    }


@pytest.fixture
def gencannon_and_data():
    """A GenCannon with two extra latents, plus data from known coefficients.

    No intrinsic scatter, so the weights in the closed-form solve are exactly the
    inverse variances of the reported errors.
    """
    rng = np.random.default_rng(42)
    model = GenCannon(
        label_size=3,
        output_size=25,
        n_extra_latents=2,
        poly_degree=2,
        intrinsic_scatter=False,
    )
    return {"model": model, **_make_data(model, rng, n_stars=200)}


class TestGenCannonBasic:
    """Construction and the feature bookkeeping."""

    def test_init(self):
        model = GenCannon(label_size=3, output_size=100, n_extra_latents=2)
        assert model.latent_size == 5  # labels plus the extras
        assert model.label_size == 3
        assert model.n_extra_latents == 2
        assert model.poly_degree == 2
        assert model.include_bias is True
        assert model.extra_latents_in_poly is False
        assert isinstance(model, plx.LVM)

    @pytest.mark.parametrize(
        (
            "label_size",
            "n_extra",
            "poly_degree",
            "include_bias",
            "in_poly",
            "expected",
        ),
        [
            (3, 2, 2, True, False, 12),  # C(3+2, 2) + 2
            (3, 0, 2, True, False, 10),  # C(3+2, 2), i.e. a Cannon
            (4, 4, 2, True, False, 19),  # C(4+2, 2) + 4
            (3, 2, 1, True, False, 6),  # C(3+1, 1) + 2
            (3, 2, 2, False, False, 11),  # C(3+2, 2) - 1 + 2
            (3, 2, 2, True, True, 21),  # C(5+2, 2) -- the whole latent vector
            (4, 4, 2, True, True, 45),  # C(8+2, 2), the cost of routing extras in
        ],
    )
    def test_n_features(
        self, label_size, n_extra, poly_degree, include_bias, in_poly, expected
    ):
        model = GenCannon(
            label_size=label_size,
            output_size=100,
            n_extra_latents=n_extra,
            poly_degree=poly_degree,
            include_bias=include_bias,
            extra_latents_in_poly=in_poly,
        )
        assert model.n_features == expected

    def test_get_features_puts_the_extras_last_and_untouched(self):
        """The loadings C are the trailing columns of A, which relies on this order."""
        model = GenCannon(label_size=2, output_size=10, n_extra_latents=1)
        latents = jnp.array([[1.0, 2.0, -3.0]])
        features = model.get_features(latents)

        assert features.shape == (1, 7)  # C(2+2, 2) + 1
        # Degree 2 with bias on the labels: [1, x1, x2, x1^2, x1*x2, x2^2], then the
        # extra latent passed through as itself
        expected = jnp.array([1.0, 1.0, 2.0, 1.0, 2.0, 4.0, -3.0])
        assert jnp.allclose(features[0], expected)

    def test_extras_in_poly_expands_everything(self):
        model = GenCannon(
            label_size=2, output_size=10, n_extra_latents=1, extra_latents_in_poly=True
        )
        latents = jnp.array([[1.0, 2.0, -3.0]])
        # C(3+2, 2) = 10: [1, x1, x2, x3, x1^2, x1x2, x1x3, x2^2, x2x3, x3^2]
        expected = jnp.array([1.0, 1.0, 2.0, -3.0, 1.0, 2.0, -3.0, 4.0, -6.0, 9.0])
        assert jnp.allclose(model.get_features(latents)[0], expected)

    @pytest.mark.parametrize("n_extra", [-1, -5])
    def test_negative_extras_is_refused(self, n_extra):
        with pytest.raises(ValueError, match="n_extra_latents must be non-negative"):
            GenCannon(label_size=3, output_size=10, n_extra_latents=n_extra)

    def test_zero_labels_is_refused(self):
        with pytest.raises(ValueError, match="label_size must be at least 1"):
            GenCannon(label_size=0, output_size=10, n_extra_latents=2)

    def test_duplicate_output_names_is_refused(self):
        with pytest.raises(ValueError, match="already exists"):
            GenCannon(
                label_size=3,
                output_size=10,
                n_extra_latents=2,
                label_name="x",
                output_name="x",
            )


class TestGenCannonStructure:
    """The registered outputs are what make this a generalized Cannon."""

    @pytest.fixture
    def model(self):
        return GenCannon(label_size=3, output_size=25, n_extra_latents=2)

    def test_label_output_is_a_parameter_free_slice(self, model):
        """The labels are read off the head of the latent vector, and nothing is fitted.

        A NoOpTransform -- what the Cannon uses -- would hand back the whole latent
        vector, extra latents included, and the likelihood would not line up with
        label-shaped data.
        """
        transform = model.outputs["label"].data_transform
        assert transform.output_size == 3
        assert transform.get_expanded_priors(model.latent_size) == {}

        latents = jnp.arange(2 * 5, dtype=float).reshape(2, 5)
        assert jnp.allclose(transform.apply(latents), latents[:, :3])

    def test_flux_output_is_a_parameter_free_prefix_then_a_linear_layer(self, model):
        """This exact shape is what buys the closed-form coefficient solve."""
        transform = model.outputs["flux"].data_transform
        assert isinstance(transform, TransformSequence)
        assert len(transform.transforms) == 2
        assert isinstance(transform.transforms[1], LinearTransform)
        # No parameters anywhere but the last layer
        assert not any(transform.names_nested[:-1])

    def test_coefficients_span_features_and_loadings(self, model):
        """A is one matrix: polynomial coefficients then the extra latents' loadings."""
        priors = model.outputs["flux"].data_transform.get_expanded_priors(
            model.latent_size
        )
        assert priors["1:A"].batch_shape == (25, model.n_features)

    def test_scatter_defaults_to_the_flux_only(self, model):
        assert type(model.outputs["flux"].err_transform).__name__ == "ScatterTransform"
        assert type(model.outputs["label"].err_transform).__name__ == "NoOpTransform"

    def test_scatter_selector(self):
        model = GenCannon(
            label_size=3,
            output_size=25,
            n_extra_latents=2,
            intrinsic_scatter={"label": 0.1, "flux": 5.0},
        )
        assert float(model.outputs["flux"].err_transform.priors["s"].scale) == 5.0
        assert float(model.outputs["label"].err_transform.priors["s"].scale) == 0.1


class TestGenCannonMatchesCannon:
    """With no extra latents the model *is* a Cannon, and must fit like one.

    This is the test that pins the whole construction against a known-good reference:
    a different feature ordering, a stray bias column or a lost closed-form solve all
    show up here as a different loss.
    """

    @pytest.fixture
    def sizes(self):
        return {"label_size": 3, "output_size": 25}

    @pytest.fixture
    def pair(self, sizes):
        return (
            Cannon(poly_degree=2, **sizes),
            GenCannon(n_extra_latents=0, poly_degree=2, **sizes),
        )

    @pytest.fixture
    def data(self, pair):
        _, gen = pair
        return _make_data(gen, np.random.default_rng(42), n_stars=150)["data"]

    def test_same_expanded_priors(self, pair):
        cannon, gen = pair
        c_priors = cannon.outputs["flux"].data_transform.get_expanded_priors(
            cannon.latent_size
        )
        g_priors = gen.outputs["flux"].data_transform.get_expanded_priors(
            gen.latent_size
        )
        assert c_priors.keys() == g_priors.keys()
        for key in c_priors:
            assert c_priors[key].batch_shape == g_priors[key].batch_shape

    def test_same_predictions(self, pair, data):
        cannon, gen = pair
        assert cannon.latent_size == gen.latent_size
        rng = np.random.default_rng(7)
        latents = jnp.array(rng.normal(size=(len(data), cannon.latent_size)))
        theta = jnp.array(rng.normal(size=(25, cannon.n_features)))
        pars = {"flux": {"data": ({}, {"A": theta})}}

        c_pred = cannon.predict_outputs(pars, latents=latents, names="flux")["flux"]
        g_pred = gen.predict_outputs(pars, latents=latents, names="flux")["flux"]
        assert jnp.allclose(c_pred, g_pred)

    @expect_latents_fallback
    def test_same_optimized_loss(self, pair, data):
        """Identical structure and identical seed must give an identical fit."""
        cannon, gen = pair
        kwargs = {"max_cycles": 3, "rng_key": jax.random.PRNGKey(0), "progress": False}
        c_res = cannon.optimize_iterative(data, **kwargs)
        g_res = gen.optimize_iterative(data, **kwargs)

        assert [b.name for b in c_res.blocks] == [b.name for b in g_res.blocks]
        assert [b.optimizer for b in c_res.blocks] == [
            b.optimizer for b in g_res.blocks
        ]
        assert np.allclose(c_res.losses_per_cycle, g_res.losses_per_cycle, rtol=1e-10)


class TestGenCannonSolvers:
    """Which blocks get a closed form, and which are honestly refused."""

    @expect_latents_fallback
    def test_flux_coefficients_stay_closed_form(self, gencannon_and_data):
        """The extra latents' columns must not cost the exact coefficient solve.

        A ConcatenateTransform of a polynomial branch and a linear branch would compute
        the same predictions and silently fall back to Adam here.
        """
        c = gencannon_and_data
        model = c["model"]
        res = model.optimize_iterative(
            c["data"],
            blocks=["flux:data"],
            fixed_pars={"latents": c["latents"]},
            max_cycles=1,
            progress=False,
        )
        solvers = {b.name: b.optimizer for b in res.blocks}
        assert solvers["flux:data"] == "least_squares"

    def test_matches_per_pixel_weighted_least_squares(self, gencannon_and_data):
        """The framework must land on the same closed form solved by hand.

        With the latents pinned, the design matrix is fixed and each output element is
        an independent ridge-regularized weighted least squares problem.
        """
        c = gencannon_and_data
        model = c["model"]
        features = model.get_features(c["latents"])

        # LinearTransform's default Normal(0, 1) prior is a ridge term of strength 1.0,
        # which is what optimize_iterative derives from it.
        reg = 1.0 * jnp.eye(model.n_features)
        ivar = 1.0 / c["flux_err"] ** 2
        expected = jax.vmap(lambda y, w: weighted_least_squares(features, y, w, reg))(
            c["flux"].T, ivar.T
        )

        res = model.optimize_iterative(
            c["data"],
            blocks=["flux:data"],
            fixed_pars={"latents": c["latents"]},
            max_cycles=1,
            progress=False,
        )
        assert jnp.allclose(res.params["flux"]["data"][1]["A"], expected)

    def test_degree_two_refuses_the_latents_solve(self, gencannon_and_data):
        c = gencannon_and_data
        with pytest.warns(
            plx_exceptions.PolluxLinearizationWarning,
            match="not affine in the latents",
        ):
            c["model"].optimize_iterative(c["data"], max_cycles=1, progress=False)

    def test_degree_one_is_affine_so_every_block_is_exact(self):
        """A linear polynomial plus additive extras is affine in the latents.

        So this is the one configuration where the latents get a closed form too, and
        nothing warns. Someone "simplifying" the feature map into a
        ConcatenateTransform would break this, because a concatenation is refused for
        the coefficient block whatever its children are.
        """
        rng = np.random.default_rng(11)
        model = GenCannon(
            label_size=3,
            output_size=25,
            n_extra_latents=2,
            poly_degree=1,
            intrinsic_scatter=False,
        )
        c = _make_data(model, rng, n_stars=150)

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any fallback at all fails the test
            res = model.optimize_iterative(
                c["data"], max_cycles=2, rng_key=jax.random.PRNGKey(0), progress=False
            )

        solvers = {b.name: b.optimizer for b in res.blocks}
        assert solvers["latents"] == "least_squares"
        assert solvers["flux:data"] == "least_squares"

    def test_label_output_contributes_no_block(self, gencannon_and_data):
        """The label slice has no parameters, so it never becomes a block."""
        c = gencannon_and_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = c["model"].optimize_iterative(c["data"], max_cycles=1, progress=False)
        assert "label:data" not in [b.name for b in res.blocks]


class TestGenCannonLabelTransfer:
    """Fitting stars that have a spectrum but no labels."""

    @expect_latents_fallback
    def test_flux_only_data_needs_no_label_key(self, gencannon_and_data):
        """An absent output contributes no likelihood, no block and no KeyError."""
        c = gencannon_and_data
        model = c["model"]
        trained = model.optimize_iterative(
            c["data"],
            blocks=["flux:data"],
            fixed_pars={"latents": c["latents"]},
            max_cycles=1,
            progress=False,
        )
        fixed = model.output_pars(trained.params)

        flux_only = plx.data.PolluxData(flux=c["data"]["flux"])
        applied = model.optimize_iterative(
            flux_only,
            blocks=["latents"],
            fixed_pars=fixed,
            max_cycles=4,
            rng_key=jax.random.PRNGKey(0),
            progress=False,
        )
        assert applied.params["latents"].shape == (200, model.latent_size)

    @expect_latents_fallback
    def test_labels_are_recovered_from_the_spectra(self, gencannon_and_data):
        """Bulk recovery, not RMS: a degree-2 polynomial is not convex in the latents.

        A minority of stars settle into a different basin however long the optimizer
        runs, and an RMS over all of them is dominated by those.
        """
        c = gencannon_and_data
        model = c["model"]
        trained = model.optimize_iterative(
            c["data"],
            blocks=["flux:data"],
            fixed_pars={"latents": c["latents"]},
            max_cycles=1,
            progress=False,
        )
        fixed = model.output_pars(trained.params)

        flux_only = plx.data.PolluxData(flux=c["data"]["flux"])
        applied = model.optimize_iterative(
            flux_only,
            blocks=["latents"],
            fixed_pars=fixed,
            # initial_params must be a complete parameter dict -- passing only the
            # latents drops the coefficients instead of falling back to their priors,
            # and the linearization then dies on a missing 'A'
            initial_params={**fixed, "latents": c["latents"]},
            max_cycles=8,
            rng_key=jax.random.PRNGKey(0),
            progress=False,
        )
        inferred = applied.params["latents"][:, : model.label_size]
        err = jnp.abs(inferred - c["labels"])
        assert jnp.median(err) < 0.05
        off = jnp.mean(jnp.max(err, axis=1) > 0.2)
        assert off < 0.1, f"{off:.1%} of stars found a different basin"

    @expect_latents_fallback
    def test_latent_uncertainties_expose_the_label_extra_degeneracy(
        self, gencannon_and_data
    ):
        """The covariance is how the price of the extra latents is read off.

        The label--extra off-diagonal blocks are the degeneracy itself, so they must be
        available and finite at a fit optimum -- this is the diagnostic the model's own
        docstring points users at.
        """
        c = gencannon_and_data
        model = c["model"]
        trained = model.optimize_iterative(
            c["data"],
            blocks=["flux:data"],
            fixed_pars={"latents": c["latents"]},
            max_cycles=1,
            progress=False,
        )
        pars = {**model.output_pars(trained.params), "latents": c["latents"]}

        flux_only = plx.data.PolluxData(flux=c["data"]["flux"])
        cov = model.latent_uncertainties(flux_only, pars, names="flux", covariance=True)
        assert cov.shape == (200, model.latent_size, model.latent_size)

        n_lab = model.label_size
        cross = cov[:, :n_lab, n_lab:]
        assert cross.shape == (200, n_lab, model.n_extra_latents)
        assert jnp.all(jnp.isfinite(cross))
        # Symmetric, as a covariance must be
        assert jnp.allclose(cov, jnp.swapaxes(cov, -1, -2), atol=1e-8)
