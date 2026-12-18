# Correlated errors and missing outputs

By default every output's data are assumed to have independent Gaussian errors, one
standard deviation per element (`OutputData(data, err=...)`). Some data come with
uncertainties that are strongly correlated within each object and differ from object to
object. Gaia's XP spectra are an example: they are distributed as basis-function
coefficients with a full covariance matrix per star. Treating those errors as
independent throws away information and mis-states the uncertainties. This page shows
how to give pollux a full covariance per object, and how to fit objects that lack some
outputs.

## Giving an output a covariance per object

Pass `cov` (shape `(N, D, D)`) instead of `err`:

```python
import jax.numpy as jnp
import numpy as np

import pollux as plx
from pollux.data import OutputData, PolluxData
from pollux.models.transforms import LinearTransform

rng = np.random.default_rng(7)
N, K, D = 500, 2, 8

# Per-object covariances with |correlation| = 0.9 between every pair of dimensions
err = rng.uniform(0.05, 0.2, size=(N, D))
signs = rng.choice([-1.0, 1.0], size=(N, D))
corr = 0.9 * signs[:, :, None] * signs[:, None, :]
corr[:, np.arange(D), np.arange(D)] = 1.0
cov = err[:, :, None] * corr * err[:, None, :]

z = rng.normal(size=(N, K))
A = rng.normal(size=(D, K))
noise = np.einsum("nij,nj->ni", np.linalg.cholesky(cov), rng.normal(size=(N, D)))
y = z @ A.T + noise

xp = OutputData(y, cov=cov)
```

The covariances are factorized once, when the `OutputData` is built, and only the lower
Cholesky factor is kept (`xp.cov_tril`). If you already have the factors, pass
`cov_tril=` instead. A covariance that is not quite positive definite raises an error
that says so. This happens with matrices built from rounded single-precision
correlations. {py:func}`~pollux.data.regularize_covariance` floors their eigenvalues,
but pollux never does this on its own.

Surveys often ship a covariance as errors plus a packed correlation matrix.
{py:func}`~pollux.data.covariance_from_correlations` unpacks the Gaia convention: the
strict upper triangle in column-major order.

## The error model has to match

The `err_transform` of an output with covariances acts on the covariances. Use
{py:class}`~pollux.models.transforms.CovScatterTransform` for a fitted intrinsic scatter
`Σ_i + diag(s²)`. Use {py:class}`~pollux.models.transforms.CovScaleTransform` for an
inflation factor `f² Σ_i`. Use
{py:class}`~pollux.models.transforms.CovLowRankScatterTransform` to add a learned
`C Cᵀ`. A plain `NoOpTransform`, the default, works for either kind of output.

```python
model = plx.LVM(latent_size=K)
model.register_output("xp", LinearTransform(output_size=D))  # covariances as given
```

A per-element transform such as `ScatterTransform` on an output with covariances raises
an error, as does the reverse. The two would otherwise broadcast silently into nonsense.
The architectures are built before they see any data, so tell them which outputs carry
covariances:

```python
lux = plx.Lux(latent_size=K, label_size=3, flux_size=D, covariance_outputs="flux")
type(lux.outputs["flux"].err_transform).__name__  # 'CovScatterTransform'
```

With no error parameters to fit, the stored Cholesky factors are used as they are. With
a fitted scatter, every object's covariance is refactorized at every evaluation. That
costs `O(N D³)`, which is fast on a GPU for `D` of a few tens.

## Fitting

Nothing else changes. `optimize` uses a `MultivariateNormal` likelihood for the output,
and `latent_uncertainties` uses `rᵀ Σ⁻¹ r`, so the latent uncertainties account for the
correlations. `optimize_iterative` solves the latents in closed form exactly as before,
with each object's precision applied by Cholesky solves. An output's own parameters are
solved in closed form one output dimension at a time, which is only valid for
independent errors. So for an output with covariances that block falls back to SVI, and
a `PolluxLinearizationWarning` says so.

In the toy above, latents inferred with the true `A` have the same unit pulls either
way. But they are about three times closer to the truth when the correlations are used,
which is the information a diagonal likelihood throws away:

```python
fixed = {"xp": {"data": {"A": jnp.asarray(A)}, "err": {}}}
err_diag = jnp.sqrt(jnp.diagonal(cov, axis1=-2, axis2=-1))
for xp in (OutputData(y, cov=cov), OutputData(y, err=err_diag)):
    data = PolluxData(xp=xp)
    res = model.optimize_iterative(data, blocks=["latents"], fixed_pars=fixed)
    sigma = model.latent_uncertainties(data, res.params)
    dz = res.params["latents"] - z
    print(jnp.std(dz / sigma), jnp.sqrt(jnp.mean(dz**2)))
# full covariance: pull std 0.98, rms error 0.032
# diagonal:        pull std 1.04, rms error 0.095
```

## Objects missing an output

Pass a boolean `mask` of shape `(N,)`. `False` means the object has no data for this
output. Masked objects contribute exactly nothing to that output's likelihood,
gradients, normal equations, or curvature. Their data, errors, or covariances may be
anything, including `nan`. They are replaced by harmless placeholders when the
`OutputData` is built (zero data, unit errors, identity covariance), so a `nan` cannot
leak into a gradient.

```python
has_xp = rng.uniform(size=N) > 0.3
y_missing = np.where(has_xp[:, None], y, np.nan)
cov_missing = np.where(has_xp[:, None, None], cov, np.nan)
data = PolluxData(
    label=OutputData(z + 0.05 * rng.normal(size=z.shape), err=np.full((N, K), 0.05)),
    xp=OutputData(y_missing, cov=cov_missing, mask=has_xp),
)
```

For a masked object, a fit on `data` gives the same latents and the same latent
uncertainties as a fit using its other outputs alone. An output with per-element errors
can also be masked per element, with a mask of shape `(N, D)`. Note that
`ShiftScalePreprocessor.from_data` does not know about masks. Compute its parameters
from the unmasked rows.
