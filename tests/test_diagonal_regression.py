"""Pin the numbers of one diagonal-error fit.

These values were recorded on ``main`` before per-object covariances were added, so a
change that perturbs the diagonal likelihood path -- even at the level of floating-point
reordering -- shows up here rather than silently shifting every existing fit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pollux as plx
from pollux.data import OutputData, PolluxData

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def fit_inputs():
    rng = np.random.default_rng(42)
    N, K, L, D = 40, 2, 3, 6
    z = rng.normal(size=(N, K))
    A_l = rng.normal(size=(L, K))
    A_f = rng.normal(size=(D, K))
    el = np.full((N, L), 0.1)
    ef = rng.uniform(0.05, 0.2, size=(N, D))
    lab = z @ A_l.T + el * rng.normal(size=el.shape)
    flx = z @ A_f.T + ef * rng.normal(size=ef.shape)
    data = PolluxData(label=OutputData(lab, err=el), flux=OutputData(flx, err=ef))
    model = plx.Lux(latent_size=K, label_size=L, flux_size=D, intrinsic_scatter=False)
    return model, data


def test_optimize_iterative_pinned(fit_inputs):
    model, data = fit_inputs
    res = model.optimize_iterative(
        data, max_cycles=5, progress=False, rng_key=jax.random.PRNGKey(0)
    )
    np.testing.assert_allclose(
        res.losses_per_cycle,
        [
            6965.176757144566,
            -406.7076262016593,
            -521.6904172782838,
            -522.67980293135,
            -522.9101865382921,
        ],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        res.params["latents"][:3],
        [
            [0.15430994741792936, 0.4013988149958387],
            [0.21587461929873766, -0.40888438413406447],
            [-0.5661469987258878, 0.6148554596647511],
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        res.params["flux"]["data"]["A"][:2],
        [
            [-1.2799143512977356, 0.24932556839166833],
            [1.080575759855512, -1.338734703924681],
        ],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        model.latent_uncertainties(data, res.params)[:3],
        [
            [0.01769128991972192, 0.027358408188646],
            [0.01581313634467786, 0.02137018643787473],
            [0.01688367467178835, 0.02702087489920639],
        ],
        rtol=1e-9,
    )


def test_optimize_pinned(fit_inputs):
    model, data = fit_inputs
    pars, svi = model.optimize(
        data, num_steps=200, rng_key=jax.random.PRNGKey(1), progress=False
    )
    np.testing.assert_allclose(
        svi.losses[jnp.array([0, -1])],
        [15310.004781556749, 12640.221745957726],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        pars["flux"]["data"]["A"][:2],
        [
            [-0.5690665771499037, -0.2997537339343648],
            [0.6750851524592922, -0.15817067208639696],
        ],
        rtol=1e-8,
    )
