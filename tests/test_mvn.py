"""Outputs with a full covariance per object (multivariate-normal errors)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer.util import log_density

import pollux as plx
from pollux.data import (
    AbstractPreprocessor,
    OutputData,
    PolluxData,
    ShiftScalePreprocessor,
    covariance_from_correlations,
    regularize_covariance,
)
from pollux.exceptions import PolluxLinearizationWarning
from pollux.models._likelihood import (
    WeightOperator,
    check_error_model,
    neg_log_likelihood,
    weight_operator,
)
from pollux.models.iterative import ParameterBlock, _compute_loss, _log_prior
from pollux.models.transforms import (
    CovLowRankScatterTransform,
    CovNoOpTransform,
    CovScaleTransform,
    CovScatterTransform,
    EquinoxNNTransform,
    LinearTransform,
    NoOpTransform,
    ScatterTransform,
    TransformSequence,
)

jax.config.update("jax_enable_x64", True)

ignore_fallback = pytest.mark.filterwarnings(
    "ignore::pollux.exceptions.PolluxLinearizationWarning"
)


# ---------------------------------------------------------------------------
# Helpers


def correlated_covs(rng, n_obj, size, rho=0.9, err_range=(0.05, 0.2)):
    """Per-object covariances with |correlations| = rho and a random sign pattern."""
    err = rng.uniform(*err_range, size=(n_obj, size))
    signs = rng.choice([-1.0, 1.0], size=(n_obj, size))
    corr = rho * signs[:, :, None] * signs[:, None, :]
    corr[:, np.arange(size), np.arange(size)] = 1.0
    return err[:, :, None] * corr * err[:, None, :]


def mvn_noise(rng, cov):
    tril = np.linalg.cholesky(cov)
    return np.einsum("nij,nj->ni", tril, rng.normal(size=cov.shape[:2]))


def obs_log_prob(model, data, params):
    """Sum of the observed sites' log-probabilities under the numpyro model."""
    packed = model.pack_numpyro_pars(params, ignore_missing=True)
    names = [n for n in model.outputs if n in data]
    fn = numpyro.handlers.substitute(
        lambda d: model.default_numpyro_model(d, names=names), packed
    )
    trace = numpyro.handlers.trace(numpyro.handlers.seed(fn, 0)).get_trace(data)
    return sum(
        jnp.sum(site["fn"].log_prob(site["value"]))
        for site in trace.values()
        if site["type"] == "sample" and site.get("is_observed", False)
    )


def numpyro_log_density_and_grad(model, data, params):
    packed = model.pack_numpyro_pars(params)

    def f(p):
        return log_density(model.default_numpyro_model, (data,), {}, p)[0]

    return f(packed), jax.grad(f)(packed)


@pytest.fixture(scope="module")
def lux_pair():
    """The same Lux data with diagonal errors, and with cov = diag(err^2)."""
    rng = np.random.default_rng(1)
    N, K, L, D = 60, 2, 3, 5
    z = rng.normal(size=(N, K))
    A_l, A_f = rng.normal(size=(L, K)), rng.normal(size=(D, K))
    el = np.full((N, L), 0.1)
    ef = rng.uniform(0.05, 0.2, size=(N, D))
    lab = z @ A_l.T + el * rng.normal(size=el.shape)
    flx = z @ A_f.T + np.sqrt(ef**2 + 0.05**2) * rng.normal(size=ef.shape)
    label = OutputData(lab, err=el)
    diag = PolluxData(label=label, flux=OutputData(flx, err=ef))
    full = PolluxData(label=label, flux=OutputData(flx, cov=jax.vmap(jnp.diag)(ef**2)))
    m_diag = plx.Lux(latent_size=K, label_size=L, flux_size=D)
    m_full = plx.Lux(
        latent_size=K, label_size=L, flux_size=D, covariance_outputs="flux"
    )
    params = {
        "latents": jnp.asarray(z),
        "label": {"data": {"A": jnp.asarray(A_l)}, "err": {}},
        "flux": {"data": {"A": jnp.asarray(A_f)}, "err": {"s": jnp.full(D, 0.07)}},
    }
    return (m_diag, diag), (m_full, full), params


@pytest.fixture(scope="module")
def cannon_pair():
    rng = np.random.default_rng(2)
    N, K, D = 60, 2, 5
    labels = rng.normal(size=(N, K))
    cannon = plx.Cannon(label_size=K, output_size=D)
    n_feat = cannon.n_features
    A = rng.normal(size=(D, n_feat)) * 0.3
    pars = {
        "latents": jnp.asarray(labels),
        "label": {"data": {}, "err": {}},
        "flux": {"data": ({}, {"A": jnp.asarray(A)}), "err": {"s": jnp.full(D, 0.05)}},
    }
    flx = cannon.predict_outputs(pars, labels)["flux"]
    ef = rng.uniform(0.05, 0.2, size=(N, D))
    flx = flx + ef * rng.normal(size=ef.shape)
    label = OutputData(labels, err=np.full(labels.shape, 0.01))
    diag = PolluxData(label=label, flux=OutputData(flx, err=ef))
    full = PolluxData(label=label, flux=OutputData(flx, cov=jax.vmap(jnp.diag)(ef**2)))
    m_full = plx.Cannon(label_size=K, output_size=D, covariance_outputs="flux")
    return (cannon, diag), (m_full, full), pars


# ---------------------------------------------------------------------------
# 1. cov = diag(err^2) reduces to the diagonal path


@pytest.mark.parametrize("pair", ["lux_pair", "cannon_pair"])
class TestReductionToDiagonal:
    def test_log_density_and_gradients(self, pair, request):
        (m_d, d_d), (m_f, d_f), params = request.getfixturevalue(pair)
        lp_d, g_d = numpyro_log_density_and_grad(m_d, d_d, params)
        lp_f, g_f = numpyro_log_density_and_grad(m_f, d_f, params)
        # Normal drops nothing, MVN drops nothing: the two are the same density
        np.testing.assert_allclose(lp_f, lp_d, rtol=1e-12)
        for key in g_d:
            np.testing.assert_allclose(g_f[key], g_d[key], rtol=1e-9, atol=1e-9)

    def test_loss(self, pair, request):
        (m_d, d_d), (m_f, d_f), params = request.getfixturevalue(pair)
        np.testing.assert_allclose(
            _compute_loss(m_f, d_f, params), _compute_loss(m_d, d_d, params), rtol=1e-12
        )

    def test_latent_uncertainties(self, pair, request):
        (m_d, d_d), (m_f, d_f), params = request.getfixturevalue(pair)
        for cov in (False, True):
            np.testing.assert_allclose(
                m_f.latent_uncertainties(d_f, params, covariance=cov),
                m_d.latent_uncertainties(d_d, params, covariance=cov),
                rtol=1e-9,
            )

    def test_optimize(self, pair, request):
        (m_d, d_d), (m_f, d_f), _ = request.getfixturevalue(pair)
        kw = {"num_steps": 300, "rng_key": jax.random.PRNGKey(3), "progress": False}
        p_d, r_d = m_d.optimize(d_d, **kw)
        p_f, r_f = m_f.optimize(d_f, **kw)
        np.testing.assert_allclose(r_f.losses, r_d.losses, rtol=1e-8)
        np.testing.assert_allclose(p_f["latents"], p_d["latents"], rtol=1e-6, atol=1e-8)
        np.testing.assert_allclose(
            p_f["flux"]["err"]["s"], p_d["flux"]["err"]["s"], rtol=1e-6
        )

    def test_optimize_iterative(self, pair, request):
        """Same blocks on both: the diagonal path also fits its outputs with SVI here,
        since the covariance path has no closed-form output solve to compare with."""
        (m_d, d_d), (m_f, d_f), params = request.getfixturevalue(pair)
        blocks = [
            "latents",
            ParameterBlock("flux:data", "flux:data", num_steps=100),
            ParameterBlock("flux:err", "flux:err", num_steps=100),
        ]
        if pair == "lux_pair":
            blocks.append(ParameterBlock("label:data", "label:data", num_steps=100))
        kw = {
            "blocks": blocks,
            "max_cycles": 3,
            "rng_key": jax.random.PRNGKey(4),
            "initial_params": params,
            "progress": False,
        }
        if pair == "cannon_pair":
            kw["blocks"] = blocks[1:]  # the Cannon's latents are its observed labels
        r_d = m_d.optimize_iterative(d_d, **kw)
        r_f = m_f.optimize_iterative(d_f, **kw)
        np.testing.assert_allclose(
            r_f.losses_per_cycle, r_d.losses_per_cycle, rtol=1e-9
        )
        np.testing.assert_allclose(
            r_f.params["latents"], r_d.params["latents"], rtol=1e-7
        )
        np.testing.assert_allclose(
            r_f.params["flux"]["err"]["s"], r_d.params["flux"]["err"]["s"], rtol=1e-7
        )


# ---------------------------------------------------------------------------
# 3. Correlated noise: the MVN fit is calibrated, the diagonal fit is not


@pytest.fixture(scope="module")
def correlated_toy():
    rng = np.random.default_rng(7)
    N, K, D = 500, 2, 8
    z = rng.normal(size=(N, K))
    A = rng.normal(size=(D, K))
    cov = correlated_covs(rng, N, D, rho=0.9)
    y = z @ A.T + mvn_noise(rng, cov)
    labels = z + 0.05 * rng.normal(size=z.shape)

    model = plx.LVM(latent_size=K)
    # The labels observe the latents directly, which fixes the rotation the latents
    # would otherwise be free to make
    model.register_output("label", NoOpTransform(output_size=K))
    model.register_output("xp", LinearTransform(output_size=D))

    err = jnp.sqrt(jnp.diagonal(cov, axis1=-2, axis2=-1))
    label = OutputData(labels, err=np.full(labels.shape, 0.05))
    full = PolluxData(label=label, xp=OutputData(y, cov=cov))
    diag = PolluxData(label=label, xp=OutputData(y, err=err))
    return model, full, diag, z, A


def _latent_errors(model, data_xp_only, z_true, A):
    """Pull std and rms error of latents inferred with the true transform."""
    fixed = {"xp": {"data": {"A": jnp.asarray(A)}, "err": {}}}
    res = model.optimize_iterative(
        data_xp_only, blocks=["latents"], fixed_pars=fixed, progress=False
    )
    sig = model.latent_uncertainties(data_xp_only, res.params)
    dz = res.params["latents"] - z_true
    return float(jnp.std(dz / sig)), float(jnp.sqrt(jnp.mean(dz**2)))


class TestCorrelatedNoise:
    def test_latents(self, correlated_toy):
        """With the true transform, latents inferred from xp alone have unit pulls --
        the prior is the true distribution of the latents, so this is exact. Treating
        the same noise as independent throws away most of the information: its
        latents are several times further from the truth."""
        model, full, diag, z, A = correlated_toy
        pull_mvn, rms_mvn = _latent_errors(model, PolluxData(xp=full["xp"]), z, A)
        _, rms_diag = _latent_errors(model, PolluxData(xp=diag["xp"]), z, A)
        assert abs(pull_mvn - 1) < 0.07
        assert rms_diag > 2 * rms_mvn

    @ignore_fallback
    def test_parameter_recovery(self, correlated_toy):
        """A full fit recovers the transform and the latents. The transform is pinned
        by hundreds of objects either way; the per-object latents are where ignoring
        the correlations costs."""
        model, full, diag, z, A = correlated_toy
        # Output parameters first: the latents start at the observed labels
        blocks = [
            ParameterBlock(
                "xp:data",
                "xp:data",
                num_steps=300,
                optimizer_kwargs={"step_size": 3e-2},
            ),
            "latents",
        ]
        kw = {"blocks": blocks, "max_cycles": 15, "rng_key": jax.random.PRNGKey(0)}
        res_f = model.optimize_iterative(full, progress=False, **kw)
        res_d = model.optimize_iterative(diag, progress=False, **kw)
        err_A = float(jnp.sqrt(jnp.mean((res_f.params["xp"]["data"]["A"] - A) ** 2)))
        z_err_f = float(jnp.sqrt(jnp.mean((res_f.params["latents"] - z) ** 2)))
        z_err_d = float(jnp.sqrt(jnp.mean((res_d.params["latents"] - z) ** 2)))
        assert err_A < 0.02
        assert z_err_f < 0.75 * z_err_d


# ---------------------------------------------------------------------------
# 4. A learned per-dimension scatter on top of the covariances


@pytest.fixture(scope="module")
def scatter_toy():
    rng = np.random.default_rng(11)
    N, K, D = 1500, 2, 4
    z = rng.normal(size=(N, K))
    A = rng.normal(size=(D, K))
    cov = correlated_covs(rng, N, D, rho=0.8, err_range=(0.05, 0.1))
    s_true = np.array([0.05, 0.1, 0.15, 0.08])
    y = z @ A.T + mvn_noise(rng, cov + np.diag(s_true**2))

    model = plx.LVM(latent_size=K)
    model.register_output(
        "xp", LinearTransform(output_size=D), err_transform=CovScatterTransform(D)
    )
    data = PolluxData(xp=OutputData(y, cov=cov))
    fixed = {"latents": jnp.asarray(z), "xp": {"data": {"A": jnp.asarray(A)}}}

    # Laplace errors on s, from the curvature of the likelihood at the truth
    def nll(s):
        op = weight_operator(model, data, "xp", {"xp": {"err": {"s": s}}})
        return neg_log_likelihood(op, data["xp"].data - z @ A.T)

    s_err = jnp.sqrt(jnp.diag(jnp.linalg.inv(jax.hessian(nll)(jnp.asarray(s_true)))))
    return model, data, fixed, s_true, s_err


class TestLearnedScatter:
    def test_optimize(self, scatter_toy):
        model, data, fixed, s_true, s_err = scatter_toy
        pars, _ = model.optimize(
            data,
            num_steps=1500,
            rng_key=jax.random.PRNGKey(0),
            optimizer=numpyro.optim.Adam(1e-2),
            fixed_pars=fixed,
            progress=False,
        )
        s_fit = pars["xp"]["err"]["s"]
        assert jnp.all(jnp.abs(s_fit - s_true) < 4 * s_err), (s_fit, s_true, s_err)

    def test_optimize_iterative(self, scatter_toy):
        model, data, fixed, s_true, s_err = scatter_toy
        res = model.optimize_iterative(
            data,
            blocks=[
                ParameterBlock(
                    "xp:err",
                    "xp:err",
                    num_steps=1500,
                    optimizer_kwargs={"step_size": 1e-2},
                )
            ],
            fixed_pars=fixed,
            max_cycles=2,
            rng_key=jax.random.PRNGKey(0),
            progress=False,
        )
        s_fit = res.params["xp"]["err"]["s"]
        assert jnp.all(jnp.abs(s_fit - s_true) < 4 * s_err), (s_fit, s_true, s_err)

    def test_noop_transform_never_refactorizes(self, scatter_toy):
        """A fixed covariance is factorized once, when the data are built."""
        _, data, _, _, _ = scatter_toy
        K, D = 2, data["xp"].data.shape[1]
        params = {"latents": jnp.zeros((len(data), K))}
        for err_transform, expect in [
            (None, False),
            (CovNoOpTransform(), False),
            (CovScaleTransform(), False),
            (CovScatterTransform(D), True),
        ]:
            model = plx.LVM(latent_size=K)
            model.register_output(
                "xp", LinearTransform(output_size=D), err_transform=err_transform
            )
            pars = {**params, "xp": {"data": {"A": jnp.ones((D, K))}, "err": {}}}
            if isinstance(err_transform, CovScatterTransform):
                pars["xp"]["err"] = {"s": jnp.ones(D)}
            if isinstance(err_transform, CovScaleTransform):
                pars["xp"]["err"] = {"f": jnp.array(1.5)}
            packed = model.pack_numpyro_pars(pars)
            jaxpr = jax.make_jaxpr(
                lambda p, m=model: log_density(m.default_numpyro_model, (data,), {}, p)[
                    0
                ]
            )(packed)
            assert ("cholesky" in str(jaxpr)) is expect, type(err_transform)


# ---------------------------------------------------------------------------
# 5. Masked objects


@pytest.fixture(scope="module")
def masked_toy():
    rng = np.random.default_rng(5)
    N, K, L, D = 120, 2, 3, 6
    z = rng.normal(size=(N, K))
    A_l, A_x = rng.normal(size=(L, K)), rng.normal(size=(D, K))
    cov = correlated_covs(rng, N, D)
    lab = z @ A_l.T + 0.1 * rng.normal(size=(N, L))
    y = z @ A_x.T + mvn_noise(rng, cov)

    has_xp = rng.uniform(size=N) > 0.3
    y_bad, cov_bad = y.copy(), cov.copy()
    y_bad[~has_xp] = np.nan
    cov_bad[~has_xp] = np.nan

    model = plx.LVM(latent_size=K)
    model.register_output("label", LinearTransform(output_size=L))
    model.register_output(
        "xp", LinearTransform(output_size=D), err_transform=CovScatterTransform(D)
    )
    label = OutputData(lab, err=np.full(lab.shape, 0.1))
    masked = PolluxData(label=label, xp=OutputData(y_bad, cov=cov_bad, mask=has_xp))
    params = {
        "latents": jnp.asarray(z),
        "label": {"data": {"A": jnp.asarray(A_l)}, "err": {}},
        "xp": {"data": {"A": jnp.asarray(A_x)}, "err": {"s": jnp.full(D, 0.02)}},
    }
    # The same objects without the mask: those with xp keep both outputs, the rest
    # only have labels
    idx_with, idx_without = np.nonzero(has_xp)[0], np.nonzero(~has_xp)[0]
    with_xp = PolluxData(
        label=label[idx_with], xp=OutputData(y[idx_with], cov=cov[idx_with])
    )
    without_xp = PolluxData(label=label[idx_without])
    return model, masked, params, with_xp, without_xp, idx_with, idx_without


def _sub_params(params, idx):
    return {**params, "latents": params["latents"][idx]}


class TestMask:
    def test_placeholders_replace_garbage(self, masked_toy):
        _, masked, *_ = masked_toy
        xp = masked["xp"]
        assert jnp.all(jnp.isfinite(xp.data))
        assert jnp.all(jnp.isfinite(xp.cov_tril))

    def test_likelihood_decomposes(self, masked_toy):
        model, masked, params, with_xp, without_xp, i_w, i_wo = masked_toy
        total = obs_log_prob(model, masked, params)
        parts = obs_log_prob(model, with_xp, _sub_params(params, i_w)) + obs_log_prob(
            model, without_xp, _sub_params(params, i_wo)
        )
        np.testing.assert_allclose(total, parts, rtol=1e-12)

        loss = _compute_loss(model, masked, params, latents_prior=False)
        loss_parts = _compute_loss(
            model, with_xp, _sub_params(params, i_w), latents_prior=False
        ) + _compute_loss(
            model, without_xp, _sub_params(params, i_wo), latents_prior=False
        )
        # The label priors are counted once in the total and twice in the parts (the
        # label-only part has no xp parameters to put a prior on)
        prior = _log_prior(model, without_xp, _sub_params(params, i_wo), False)
        np.testing.assert_allclose(loss, loss_parts + prior, rtol=1e-10)

    def test_gradients_finite(self, masked_toy):
        model, masked, params, *_ = masked_toy
        lp, grad = numpyro_log_density_and_grad(model, masked, params)
        assert jnp.isfinite(lp)
        for g in jax.tree.leaves(grad):
            assert jnp.all(jnp.isfinite(g))

    def test_latent_solve_and_uncertainties(self, masked_toy):
        model, masked, params, with_xp, without_xp, i_w, i_wo = masked_toy
        fixed = {k: v for k, v in params.items() if k != "latents"}

        def solve(data):
            res = model.optimize_iterative(
                data, blocks=["latents"], fixed_pars=fixed, progress=False
            )
            return res.params["latents"], model.latent_uncertainties(data, res.params)

        z, sig = solve(masked)
        z_w, sig_w = solve(with_xp)
        z_wo, sig_wo = solve(without_xp)
        np.testing.assert_allclose(z[i_w], z_w, rtol=1e-10)
        np.testing.assert_allclose(z[i_wo], z_wo, rtol=1e-10)
        np.testing.assert_allclose(sig[i_w], sig_w, rtol=1e-10)
        np.testing.assert_allclose(sig[i_wo], sig_wo, rtol=1e-10)

    @ignore_fallback
    def test_fit_end_to_end(self, masked_toy):
        model, masked, *_ = masked_toy
        res = model.optimize_iterative(
            masked,
            max_cycles=3,
            rng_key=jax.random.PRNGKey(0),
            progress=False,
            block_options={"xp:data": {"num_steps": 100}, "xp:err": {"num_steps": 100}},
        )
        assert np.all(np.isfinite(res.losses_per_cycle))
        assert res.losses_per_cycle[-1] < res.losses_per_cycle[0]
        pars, svi = model.optimize(
            masked, num_steps=200, rng_key=jax.random.PRNGKey(1), progress=False
        )
        assert jnp.all(jnp.isfinite(svi.losses))

    def test_diagonal_output_mask(self):
        """A per-object mask works on a diagonal output too, as does (N, D)."""
        rng = np.random.default_rng(0)
        y = rng.normal(size=(10, 3))
        err = np.full_like(y, 0.1)
        y[:3] = np.nan
        err[:3] = np.nan
        mask = np.arange(10) >= 3
        model = plx.LVM(latent_size=2)
        model.register_output("y", LinearTransform(output_size=3), ScatterTransform(3))
        params = {
            "latents": jnp.ones((10, 2)),
            "y": {"data": {"A": jnp.ones((3, 2))}, "err": {"s": jnp.full(3, 0.1)}},
        }
        sub = PolluxData(y=OutputData(y[3:], err=err[3:]))
        sub_params = {**params, "latents": params["latents"][3:]}
        for m in (mask, np.broadcast_to(mask[:, None], y.shape)):
            data = PolluxData(y=OutputData(y, err=err, mask=m))
            lp, grad = numpyro_log_density_and_grad(model, data, params)
            assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad))
            np.testing.assert_allclose(
                obs_log_prob(model, data, params), obs_log_prob(model, sub, sub_params)
            )
            # With a flat latents prior only the parameter priors remain, and those
            # are the same for both
            np.testing.assert_allclose(
                _compute_loss(model, data, params, False),
                _compute_loss(model, sub, sub_params, False),
            )


# ---------------------------------------------------------------------------
# 6. Preprocessing


class TestPreprocessing:
    def test_round_trip(self):
        rng = np.random.default_rng(3)
        y = rng.normal(size=(50, 4)) * [1, 10, 100, 0.1] + 5
        cov = correlated_covs(rng, 50, 4)
        out = OutputData(y, cov=cov, preprocessor=ShiftScalePreprocessor.from_data(y))
        proc = out.preprocess()
        assert proc.processed
        back = out.unprocess(proc)
        np.testing.assert_allclose(back.data, y, rtol=1e-12)
        np.testing.assert_allclose(back.cov, cov, rtol=1e-10, atol=1e-16)
        # Processed covariance is S^-1 Σ S^-1
        s = out.preprocessor.scale
        np.testing.assert_allclose(proc.cov, cov / s[:, None] / s[None, :], rtol=1e-10)

    def test_likelihood_invariant_up_to_jacobian(self):
        rng = np.random.default_rng(4)
        N, D = 30, 4
        y = rng.normal(size=(N, D)) * [1, 10, 100, 0.1]
        pred = y + 0.1 * rng.normal(size=(N, D))
        cov = correlated_covs(rng, N, D)
        pre = ShiftScalePreprocessor.from_data(y)
        raw = OutputData(y, cov=cov, preprocessor=pre)
        proc = raw.preprocess()
        nll_raw = neg_log_likelihood(WeightOperator(tril=raw.cov_tril), pred - y)
        nll_proc = neg_log_likelihood(
            WeightOperator(tril=proc.cov_tril), pre.transform(pred) - proc.data
        )
        np.testing.assert_allclose(
            nll_proc, nll_raw - N * jnp.sum(jnp.log(pre.scale)), rtol=1e-10
        )

    def test_generic_preprocessor_goes_through_full_covariance(self):
        """A preprocessor that only knows A Σ A^T still transforms Cholesky factors."""

        class Rotate(AbstractPreprocessor):
            R: jax.Array

            @classmethod
            def from_data(cls, data):
                raise NotImplementedError

            def transform(self, X):
                return X @ self.R.T

            def inverse_transform(self, X):
                return X @ self.R

            def transform_err(self, X_err):
                raise NotImplementedError

            def inverse_transform_err(self, X_err):
                raise NotImplementedError

            def transform_cov(self, cov):
                return self.R @ cov @ self.R.T

            def inverse_transform_cov(self, cov):
                return self.R.T @ cov @ self.R

        rng = np.random.default_rng(0)
        R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        cov = correlated_covs(rng, 5, 3)
        out = OutputData(rng.normal(size=(5, 3)), cov=cov, preprocessor=Rotate(R))
        np.testing.assert_allclose(out.preprocess().cov, R @ cov @ R.T, atol=1e-14)
        np.testing.assert_allclose(out.unprocess(out.preprocess()).cov, cov, atol=1e-14)

    def test_preprocessor_without_cov_support_says_so(self):
        class Old(AbstractPreprocessor):
            @classmethod
            def from_data(cls, data):  # noqa: ARG003
                return cls()

            def transform(self, X):
                return X

            def inverse_transform(self, X):
                return X

            def transform_err(self, X_err):
                return X_err

            def inverse_transform_err(self, X_err):
                return X_err

        out = OutputData(
            jnp.ones((2, 2)), cov=jnp.tile(jnp.eye(2), (2, 1, 1)), preprocessor=Old()
        )
        with pytest.raises(
            NotImplementedError, match="Old does not implement transform_cov"
        ):
            out.preprocess()


# ---------------------------------------------------------------------------
# 7. A model mixing a diagonal output and an MVN output


def _mlp(in_size, out_size, key):
    return eqx.nn.MLP(in_size, out_size, width_size=8, depth=1, key=key)


@pytest.fixture(scope="module")
def mixed_data():
    rng = np.random.default_rng(9)
    N, K, Df, Dx = 80, 2, 10, 5
    z = rng.normal(size=(N, K))
    flux = z @ rng.normal(size=(Df, K)).T + 0.1 * rng.normal(size=(N, Df))
    cov = correlated_covs(rng, N, Dx)
    xp = np.tanh(z @ rng.normal(size=(Dx, K)).T) + mvn_noise(rng, cov)
    return PolluxData(
        flux=OutputData(flux, err=np.full(flux.shape, 0.1)), xp=OutputData(xp, cov=cov)
    )


class TestMixedModel:
    @pytest.mark.parametrize("xp_transform", ["linear", "mlp"])
    @ignore_fallback
    def test_fits_end_to_end(self, mixed_data, xp_transform):
        K, Df, Dx = 2, 10, 5
        model = plx.LVM(latent_size=K)
        model.register_output(
            "flux", LinearTransform(output_size=Df), err_transform=ScatterTransform(Df)
        )
        xp = (
            LinearTransform(output_size=Dx)
            if xp_transform == "linear"
            else EquinoxNNTransform(
                output_size=Dx, nn_factory=_mlp, weight_prior=dist.Normal(0, 1)
            )
        )
        model.register_output("xp", xp, err_transform=CovScatterTransform(Dx))

        pars, svi = model.optimize(
            mixed_data, num_steps=300, rng_key=jax.random.PRNGKey(0), progress=False
        )
        assert jnp.all(jnp.isfinite(svi.losses))
        assert svi.losses[-1] < svi.losses[0]

        res = model.optimize_iterative(
            mixed_data,
            max_cycles=3,
            rng_key=jax.random.PRNGKey(1),
            progress=False,
            block_options={
                "xp:data": {"num_steps": 100},
                "xp:err": {"num_steps": 100},
                "flux:err": {"num_steps": 100},
            },
        )
        assert np.all(np.isfinite(res.losses_per_cycle))
        optimizers = {b.name: b.optimizer for b in res.blocks}
        # The diagonal output's parameters are solved exactly; the MVN output's,
        # whose dimensions are coupled, fall back to SVI
        assert optimizers["flux:data"] == "least_squares"
        assert optimizers["xp:data"] is None
        expected_latents = "least_squares" if xp_transform == "linear" else None
        assert optimizers["latents"] == expected_latents
        unc = model.latent_uncertainties(mixed_data, res.params)
        assert unc.shape == (len(mixed_data), K)

    def test_fallback_says_why(self, mixed_data):
        model = plx.LVM(latent_size=2)
        model.register_output("flux", LinearTransform(output_size=10))
        model.register_output("xp", LinearTransform(output_size=5))
        with pytest.warns(PolluxLinearizationWarning, match="has a full covariance"):
            model.optimize_iterative(
                mixed_data,
                max_cycles=1,
                rng_key=jax.random.PRNGKey(0),
                progress=False,
                block_options={"xp:data": {"num_steps": 5}},
            )


# ---------------------------------------------------------------------------
# 8. Slicing keeps covariances and masks aligned


class TestSlicing:
    @pytest.mark.parametrize(
        "key", [slice(2, 7), np.array([5, 0, 3]), np.arange(10) % 3 == 0, 4]
    )
    def test_slice(self, key):
        rng = np.random.default_rng(0)
        y = rng.normal(size=(10, 3))
        cov = correlated_covs(rng, 10, 3)
        mask = rng.uniform(size=10) > 0.3
        data = PolluxData(
            label=OutputData(rng.normal(size=(10, 2)), err=0.1),
            xp=OutputData(y, cov=cov, mask=mask),
        )
        sub = data[key]
        idx = np.arange(10)[key]
        idx = np.atleast_1d(idx)
        xp = sub["xp"]
        assert len(sub) == len(idx)
        np.testing.assert_array_equal(xp.mask, mask[idx])
        np.testing.assert_allclose(xp.data, data["xp"].data[idx])
        np.testing.assert_allclose(xp.cov_tril, data["xp"].cov_tril[idx])
        np.testing.assert_allclose(xp.cov[xp.mask], cov[idx][mask[idx]], atol=1e-15)


# ---------------------------------------------------------------------------
# Data validation and the error-model check


class TestOutputDataValidation:
    def test_err_and_cov_exclusive(self):
        with pytest.raises(ValueError, match="not both"):
            OutputData(jnp.ones((2, 2)), err=0.1, cov=jnp.tile(jnp.eye(2), (2, 1, 1)))

    def test_cov_and_cov_tril_exclusive(self):
        eye = jnp.tile(jnp.eye(2), (2, 1, 1))
        with pytest.raises(ValueError, match="cov or cov_tril"):
            OutputData(jnp.ones((2, 2)), cov=eye, cov_tril=eye)

    @pytest.mark.parametrize(
        ("shape", "match"),
        [
            ((2, 2, 3), "square"),
            ((2, 3, 3), r"must be \(2, 2, 2\)"),
            ((2, 2), "square"),
        ],
    )
    def test_shape_errors(self, shape, match):
        with pytest.raises(ValueError, match=match):
            OutputData(jnp.ones((2, 2)), cov=jnp.ones(shape))

    def test_asymmetric(self):
        cov = jnp.array([[[1.0, 0.5], [0.1, 1.0]]])
        with pytest.raises(ValueError, match="not symmetric"):
            OutputData(jnp.ones((1, 2)), cov=cov)
        OutputData(jnp.ones((1, 2)), cov=cov, check_symmetric=False)

    def test_not_positive_definite(self):
        cov = jnp.array([[[1.0, 1.0], [1.0, 1.0 - 1e-9]]])
        with pytest.raises(ValueError, match="regularize_covariance"):
            OutputData(jnp.ones((1, 2)), cov=cov)
        OutputData(jnp.ones((1, 2)), cov=regularize_covariance(cov, rel_floor=1e-8))

    def test_mask_validation(self):
        eye = jnp.tile(jnp.eye(2), (3, 1, 1))
        with pytest.raises(TypeError, match="boolean"):
            OutputData(jnp.ones((3, 2)), cov=eye, mask=jnp.ones(3))
        with pytest.raises(ValueError, match="only be masked per object"):
            OutputData(jnp.ones((3, 2)), cov=eye, mask=jnp.ones((3, 2), dtype=bool))

    def test_cov_tril_used_as_is(self):
        cov = correlated_covs(np.random.default_rng(0), 4, 3)
        L = np.linalg.cholesky(cov)
        a = OutputData(jnp.ones((4, 3)), cov=cov)
        b = OutputData(jnp.ones((4, 3)), cov_tril=L)
        np.testing.assert_allclose(a.cov_tril, b.cov_tril, rtol=1e-12)
        assert b.is_mvn
        assert not OutputData(jnp.ones((4, 3)), err=0.1).is_mvn


class TestErrorModelCheck:
    def _data(self, mvn):
        y = jnp.ones((4, 3))
        return PolluxData(
            xp=OutputData(y, cov=jnp.tile(jnp.eye(3), (4, 1, 1)))
            if mvn
            else OutputData(y, err=0.1)
        )

    def test_diagonal_scatter_on_mvn_output_raises(self):
        model = plx.LVM(latent_size=2)
        model.register_output("xp", LinearTransform(output_size=3), ScatterTransform(3))
        with pytest.raises(ValueError, match="CovScatterTransform"):
            check_error_model(model, self._data(True), "xp")
        with pytest.raises(ValueError, match="CovScatterTransform"):
            model.optimize(
                self._data(True),
                num_steps=1,
                rng_key=jax.random.PRNGKey(0),
                progress=False,
            )

    def test_cov_scatter_on_diagonal_output_raises(self):
        model = plx.LVM(latent_size=2)
        model.register_output(
            "xp", LinearTransform(output_size=3), CovScatterTransform(3)
        )
        with pytest.raises(ValueError, match="per-element errors"):
            check_error_model(model, self._data(False), "xp")

    def test_noop_fits_either(self):
        model = plx.LVM(latent_size=2)
        model.register_output("xp", LinearTransform(output_size=3))
        check_error_model(model, self._data(True), "xp")
        check_error_model(model, self._data(False), "xp")

    def test_sequence_of_cov_transforms(self):
        model = plx.LVM(latent_size=2)
        seq = TransformSequence(
            transforms=(CovScatterTransform(3), CovScaleTransform())
        )
        model.register_output("xp", LinearTransform(output_size=3), seq)
        check_error_model(model, self._data(True), "xp")

        mixed = plx.LVM(latent_size=2)
        mixed.register_output(
            "xp",
            LinearTransform(output_size=3),
            TransformSequence(transforms=(ScatterTransform(3), CovScaleTransform())),
        )
        with pytest.raises(ValueError, match="mixes"):
            check_error_model(mixed, self._data(True), "xp")

    def test_architectures_build_cov_scatter(self):
        lux = plx.Lux(
            latent_size=2, label_size=2, flux_size=3, covariance_outputs="flux"
        )
        assert isinstance(lux.outputs["flux"].err_transform, CovScatterTransform)
        assert isinstance(lux.outputs["label"].err_transform, NoOpTransform)
        cannon = plx.Cannon(label_size=2, output_size=3, covariance_outputs=["flux"])
        assert isinstance(cannon.outputs["flux"].err_transform, CovScatterTransform)
        with pytest.raises(ValueError, match="are not outputs"):
            plx.Lux(latent_size=2, label_size=2, flux_size=3, covariance_outputs="xp")


class TestCovTransforms:
    def test_scale_and_low_rank(self):
        rng = np.random.default_rng(0)
        cov = correlated_covs(rng, 3, 4)
        L = jnp.linalg.cholesky(cov)
        out = CovScaleTransform().apply(L, f=2.0)
        np.testing.assert_allclose(out @ jnp.swapaxes(out, -1, -2), 4 * cov, rtol=1e-12)
        C = rng.normal(size=(4, 2))
        s = rng.uniform(size=4)
        lr = CovLowRankScatterTransform(output_size=4, rank=2).apply(L, s=s, C=C)
        np.testing.assert_allclose(
            lr @ jnp.swapaxes(lr, -1, -2), cov + np.diag(s**2) + C @ C.T, rtol=1e-12
        )

    def test_low_rank_fits(self):
        """The low-rank term samples with the right shapes inside a model."""
        rng = np.random.default_rng(1)
        y = rng.normal(size=(20, 4))
        data = PolluxData(xp=OutputData(y, cov=correlated_covs(rng, 20, 4)))
        model = plx.LVM(latent_size=2)
        model.register_output(
            "xp", LinearTransform(4), CovLowRankScatterTransform(output_size=4, rank=2)
        )
        pars, svi = model.optimize(
            data, num_steps=20, rng_key=jax.random.PRNGKey(0), progress=False
        )
        assert pars["xp"]["err"]["C"].shape == (4, 2)
        assert jnp.all(jnp.isfinite(svi.losses))


class TestCovarianceFromCorrelations:
    def test_gaia_column_major_order(self):
        """M[0,1] = C[0], M[0,2] = C[1], M[1,2] = C[2], M[0,3] = C[3], ..."""
        C = jnp.arange(1, 7) / 10.0
        cov = covariance_from_correlations(jnp.ones(4), C)
        assert cov[0, 1] == C[0]
        assert cov[0, 2] == C[1]
        assert cov[1, 2] == C[2]
        assert cov[0, 3] == C[3]
        assert cov[1, 3] == C[4]
        assert cov[2, 3] == C[5]
        np.testing.assert_array_equal(cov, cov.T)
        np.testing.assert_array_equal(jnp.diag(cov), 1.0)

    def test_row_major_and_batched(self):
        C = jnp.arange(1, 7) / 10.0
        cov = covariance_from_correlations(
            jnp.ones((2, 4)) * jnp.array([[1.0], [2.0]]),
            jnp.stack([C, C]),
            order="row_major_upper",
        )
        assert cov.shape == (2, 4, 4)
        assert cov[0, 0, 3] == C[2]
        assert cov[0, 1, 2] == C[3]
        np.testing.assert_allclose(cov[1], 4 * cov[0])

    def test_wrong_length(self):
        with pytest.raises(ValueError, match="need 6 packed"):
            covariance_from_correlations(jnp.ones(4), jnp.ones(5))


class TestEdgeCases:
    def test_all_zero_err_with_mask_falls_back_to_unit_weights(self):
        """Masked rows' placeholder errors must not hide that no errors were given."""
        y = np.arange(12.0).reshape(4, 3)
        mask = np.array([True, False, True, True])
        model = plx.LVM(latent_size=2)
        model.register_output("y", LinearTransform(output_size=3))
        data = PolluxData(y=OutputData(y, err=np.zeros_like(y), mask=mask))
        op = weight_operator(model, data, "y", {})
        expected = np.where(mask[:, None], 1.0, 0.0) * np.ones_like(y)
        np.testing.assert_array_equal(op.ivar, expected)

    @pytest.mark.parametrize("key", [np.int64(2), jnp.array(2), 2, np.int32(-1)])
    def test_integer_scalar_keys(self, key):
        rng = np.random.default_rng(0)
        cov = correlated_covs(rng, 5, 3)
        xp = OutputData(rng.normal(size=(5, 3)), cov=cov, mask=np.arange(5) != 1)
        sub = xp[key]
        i = int(key)
        assert sub.data.shape == (1, 3)
        assert sub.cov_tril.shape == (1, 3, 3)
        np.testing.assert_allclose(sub.cov_tril[0], xp.cov_tril[i])
        np.testing.assert_array_equal(sub.mask, xp.mask[i : i + 1 or None])

    def test_column_slice_with_object_mask(self):
        rng = np.random.default_rng(0)
        mask = np.arange(6) % 2 == 0
        diag = OutputData(rng.normal(size=(6, 4)), err=np.ones((6, 4)), mask=mask)
        sub = diag[:, :2]
        assert sub.data.shape == (6, 2)
        np.testing.assert_array_equal(sub.mask, mask)

        # For a covariance, selecting dimensions is marginalizing
        cov = correlated_covs(rng, 6, 4)
        xp = OutputData(rng.normal(size=(6, 4)), cov=cov, mask=mask)
        cols = np.array([3, 1])
        sub = xp[1:5, cols]
        np.testing.assert_array_equal(sub.mask, mask[1:5])
        for j, i in enumerate(range(1, 5)):
            if mask[i]:
                np.testing.assert_allclose(
                    sub.cov[j], cov[i][np.ix_(cols, cols)], rtol=1e-10
                )

    def test_fully_masked_object_has_no_latent_uncertainty(self):
        """Under a flat prior, an object with no data at all is unconstrained."""
        rng = np.random.default_rng(0)
        cov = correlated_covs(rng, 5, 3)
        mask = np.array([True, True, False, True, True])
        model = plx.LVM(latent_size=2)
        model.register_output("xp", LinearTransform(output_size=3))
        data = PolluxData(xp=OutputData(rng.normal(size=(5, 3)), cov=cov, mask=mask))
        params = {
            "latents": jnp.zeros((5, 2)),
            "xp": {"data": {"A": jnp.asarray(rng.normal(size=(3, 2)))}, "err": {}},
        }
        for covariance in (False, True):
            unc = model.latent_uncertainties(
                data, params, latents_prior=False, covariance=covariance
            )
            assert jnp.all(jnp.isnan(unc[2]))
            assert jnp.all(jnp.isfinite(unc[mask]))
        # With a prior there is still a width to report: the prior's
        unc = model.latent_uncertainties(data, params)
        np.testing.assert_allclose(unc[2], 1.0)


class TestPRReviewFixes:
    """Regressions for the review of PR #74."""

    def test_fully_masked_object_keeps_latents_under_flat_prior(self):
        rng = np.random.default_rng(0)
        N, K, D = 8, 2, 3
        cov = correlated_covs(rng, N, D)
        mask = np.arange(N) != 3
        model = plx.LVM(latent_size=K)
        model.register_output("xp", LinearTransform(output_size=D))
        data = PolluxData(xp=OutputData(rng.normal(size=(N, D)), cov=cov, mask=mask))
        start = jnp.asarray(rng.normal(size=(N, K)))
        params = {
            "latents": start,
            "xp": {"data": {"A": jnp.asarray(rng.normal(size=(D, K)))}, "err": {}},
        }
        res = model.optimize_iterative(
            data,
            blocks=["latents"],
            initial_params=params,
            latents_prior=False,
            max_cycles=2,
            progress=False,
        )
        z = res.params["latents"]
        assert jnp.all(jnp.isfinite(z))
        np.testing.assert_array_equal(z[3], start[3])

    def test_integer_inputs_to_covariance_helpers(self):
        cov = covariance_from_correlations(jnp.array([1, 2]), jnp.array([0.5]))
        assert jnp.issubdtype(cov.dtype, jnp.floating)
        np.testing.assert_allclose(cov, [[1.0, 1.0], [1.0, 4.0]])
        assert jnp.issubdtype(
            regularize_covariance(jnp.array([[2, 1], [1, 2]])).dtype, jnp.floating
        )

    def test_float32_floor_survives_reconstruction(self):
        rng = np.random.default_rng(0)
        B = rng.normal(size=(500, 55, 3)).astype(np.float32)
        singular = jnp.asarray(B @ B.transpose(0, 2, 1))
        fixed = regularize_covariance(singular)
        assert fixed.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(jnp.linalg.cholesky(fixed)))

    def test_integer_covariance_is_promoted(self):
        cov = np.tile(np.array([[2, 1], [1, 2]]), (3, 1, 1))
        out = OutputData(np.ones((3, 2)), cov=cov)
        assert jnp.issubdtype(out.cov_tril.dtype, jnp.floating)
        np.testing.assert_allclose(out.cov, cov)

    def test_cov_tril_with_upper_entries_rejected(self):
        upper = np.tile(np.array([[1.0, 0.5], [0.0, 1.0]]), (3, 1, 1))
        with pytest.raises(ValueError, match="lower-triangular"):
            OutputData(np.ones((3, 2)), cov_tril=upper)

    def test_broadcast_errors_sanitized_under_element_mask(self):
        mask = np.ones((4, 3), dtype=bool)
        mask[:, 1] = False
        err = np.array([0.1, np.nan, 0.2])  # per dimension, nan where masked
        out = OutputData(np.ones((4, 3)), err=err, mask=mask)
        assert out.err.shape == (4, 3)
        assert jnp.all(jnp.isfinite(out.err))

    def test_paired_index_arrays_select_objects_then_dimensions(self):
        rng = np.random.default_rng(0)
        y = rng.normal(size=(5, 4))
        cov = correlated_covs(rng, 5, 4)
        objs, cols = np.array([1, 3]), np.array([2, 0])
        for out in (
            OutputData(y, cov=cov),
            OutputData(y, err=np.abs(y) + 0.1),
        ):
            sub = out[objs, cols]
            np.testing.assert_allclose(sub.data, y[np.ix_(objs, cols)])
            if out.is_mvn:
                np.testing.assert_allclose(
                    sub.cov, cov[objs][:, cols][:, :, cols], rtol=1e-10
                )
            else:
                assert sub.err.shape == (2, 2)

    def test_dimension_selection_slices_preprocessor(self):
        rng = np.random.default_rng(0)
        y = rng.normal(size=(6, 4)) * [1.0, 10.0, 100.0, 0.1]
        cols = np.array([3, 1])
        pre = ShiftScalePreprocessor.from_data(y)
        for out in (
            OutputData(y, cov=correlated_covs(rng, 6, 4), preprocessor=pre),
            OutputData(y, err=np.full_like(y, 0.1), preprocessor=pre),
        ):
            sub = out[:, cols]
            np.testing.assert_allclose(
                sub.preprocess().data, out.preprocess().data[:, cols], rtol=1e-12
            )
        # A scalar (axis=None) preprocessor applies to every dimension
        scalar = ShiftScalePreprocessor.from_data(y, axis=None)
        assert scalar.select_dimensions(cols).scale.shape == ()

    def test_low_rank_prior_with_event_shape(self):
        t = CovLowRankScatterTransform(
            output_size=5,
            rank=2,
            priors={
                "s": dist.HalfNormal(1.0),
                "C": dist.MultivariateNormal(jnp.zeros(2), jnp.eye(2)),
            },
        )
        prior = t.get_expanded_priors(latent_size=3)["C"]
        assert prior.batch_shape == (5,)
        assert prior.event_shape == (2,)


class TestPRReviewFixesRound2:
    """Regressions for the second review of PR #74."""

    @staticmethod
    def _partially_masked_problem():
        # Two latents; "one" sees a single direction of them, "xp" sees both but is
        # masked for object 3. Object 3's system is then rank 1 under a flat prior.
        rng = np.random.default_rng(1)
        N, K, D = 8, 2, 3
        model = plx.LVM(latent_size=K)
        model.register_output("one", LinearTransform(output_size=1))
        model.register_output("xp", LinearTransform(output_size=D))
        mask = np.arange(N) != 3
        data = PolluxData(
            one=OutputData(rng.normal(size=(N, 1)), err=np.full((N, 1), 0.1)),
            xp=OutputData(
                rng.normal(size=(N, D)), cov=correlated_covs(rng, N, D), mask=mask
            ),
        )
        params = {
            "latents": jnp.asarray(rng.normal(size=(N, K))),
            "one": {"data": {"A": jnp.array([[1.0, 0.0]])}, "err": {}},
            "xp": {"data": {"A": jnp.asarray(rng.normal(size=(D, K)))}, "err": {}},
        }
        return model, data, params

    def test_partially_masked_object_under_flat_prior(self):
        model, data, params = self._partially_masked_problem()
        start = params["latents"]
        res = model.optimize_iterative(
            data,
            blocks=["latents"],
            initial_params=params,
            latents_prior=False,
            max_cycles=2,
            progress=False,
        )
        z = res.params["latents"]
        assert jnp.all(jnp.isfinite(z))
        # The direction "one" sees is fitted exactly; the other is left alone
        np.testing.assert_allclose(z[3, 0], data["one"].data[3, 0], rtol=1e-8)
        np.testing.assert_allclose(z[3, 1], start[3, 1], rtol=1e-12)

    def test_singular_hessian_gives_nan_uncertainty(self):
        model, data, params = self._partially_masked_problem()
        for covariance in (False, True):
            unc = model.latent_uncertainties(
                data, params, latents_prior=False, covariance=covariance
            )
            assert jnp.all(jnp.isnan(unc[3]))
            others = np.delete(np.asarray(unc), 3, axis=0)
            assert np.all(np.isfinite(others))

    def test_unchecked_cov_uses_lower_triangle(self):
        # With the check off, only the lower triangle is read (no averaging with
        # the upper one)
        lower = np.array([[[4.0, 0.0], [2.0, 3.0]]])
        out = OutputData(
            np.zeros((1, 2)),
            cov=lower + np.array([[[0, 5.0], [0, 0]]]),
            check_symmetric=False,
        )
        np.testing.assert_allclose(out.cov[0], [[4.0, 2.0], [2.0, 3.0]])

    def test_traced_integer_index(self):
        rng = np.random.default_rng(2)
        out = OutputData(rng.normal(size=(5, 3)), cov=correlated_covs(rng, 5, 3))
        picked = jax.jit(lambda i: out[i].cov_tril)(jnp.asarray(2))
        np.testing.assert_allclose(picked, out.cov_tril[2:3])

    def test_symmetry_check_is_per_object(self):
        cov = np.stack([1e8 * np.eye(2), np.array([[1.0, 0.1], [0.2, 1.0]])])
        with pytest.raises(ValueError, match="not symmetric"):
            OutputData(np.zeros((2, 2)), cov=cov)
