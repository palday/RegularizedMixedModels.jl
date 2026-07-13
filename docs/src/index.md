# RegularizedMixedModels.jl Documentation

```@meta
CurrentModule = RegularizedMixedModels
```

*RegularizedMixedModels.jl* fits linear mixed-effects models with L1 (lasso),
L2 (ridge), and elastic-net penalties on the fixed-effects coefficients,
building on [MixedModels.jl](https://github.com/JuliaStats/MixedModels.jl).

## The model

For a linear mixed model with fixed effects ``β`` and covariance parameters
``θ``, the package minimizes the penalized objective

```math
\log|Λ_θ'Z'ZΛ_θ + I| + n \left(1 + \log(2π) +
    \log\frac{\mathrm{pwrss}(β, θ) + P(β)}{n}\right)
```

where ``\mathrm{pwrss}`` is MixedModels.jl's penalized weighted residual sum
of squares and

```math
P(β) = λ \sum_j w_j \left( α |β_j| + \frac{1-α}{2} β_j^2 \right)
```

is the elastic-net penalty (``α = 1``: lasso; ``α = 0``: ridge) with
per-coefficient weights ``w_j``. By default all coefficients are penalized
with weight one except the intercept, which is unpenalized.

Two properties of this formulation are worth spelling out:

- **The penalty lives inside `pwrss`, on the same footing as the
  random-effects contribution ``‖u‖^2``.** Equivalently, the fit minimizes
  ``-2ℓ(β, θ, σ) + P(β)/σ^2``, which is the MAP estimate under a prior on
  ``β`` whose scale is proportional to ``σ`` (as in the Bayesian lasso of
  Park & Casella, 2008). This keeps the profiling of ``σ`` — and all of
  MixedModels.jl's machinery built on it — exact. It also means ``λ`` is
  *not* directly comparable to the ``λ`` of Schelldorfer, Bühlmann & van de
  Geer's (2011) `lmmLasso`, which adds ``λ‖β‖_1`` to ``-2ℓ`` outside the
  residual sum of squares; the two conventions differ by a factor of
  ``σ^2``.
- **Only maximum likelihood is supported.** REML integrates the fixed
  effects out of the likelihood and is incoherent with a penalty on them;
  requesting REML throws an error.

Optimization alternates between derivative-free optimization over ``θ``
(reusing MixedModels.jl's optimizer backend) and an exact coordinate-descent
solve for the penalized ``β`` at each candidate ``θ``, so L1 penalties
produce exact zeros.

Because penalized estimates do not have a usable closed-form covariance
matrix, `vcov` and `stderror` throw an error for penalized fits; use the
bootstrap to characterize uncertainty.

## Quickstart

```julia
using RegularizedMixedModels
using MixedModelsDatasets: dataset

# fit at a fixed penalty
m = fit(RegularizedLinearMixedModel,
        @formula(reaction ~ 1 + days + (1 + days | subj)),
        dataset(:sleepstudy), Lasso(100.0))

# an entire regularization path with warm starts
path = fitpath(RegularizedLinearMixedModel,
               @formula(reaction ~ 1 + days + (1 + days | subj)),
               dataset(:sleepstudy))
coefpath(path)  # p × nλ coefficient matrix

# λ selected by cluster-blocked cross-validation
cv = cvfit(RegularizedLinearMixedModel,
           @formula(reaction ~ 1 + days + (1 + days | subj)),
           dataset(:sleepstudy); k=6)
cv.model  # refit on the full data at cv.λmin
```

Penalties are composable structs: `Lasso(λ)`, `Ridge(λ)`, and
`ElasticNet(λ, α)`, each accepting a `weights` keyword argument with one
non-negative penalty multiplier per fixed-effects column (in the original
column order; use `0.0` to leave a coefficient unpenalized).

Cross-validation assigns entire levels of a grouping factor to folds, so no
cluster is split between training and test sets, and held-out clusters are
predicted from the fixed effects alone. For fully crossed designs this still
leaks partial information through the other grouping factors; supply a
precomputed `folds` vector for full control.

## Degrees of freedom and information criteria

`dof` for a penalized model counts the *nonzero* fixed-effects coefficients
(the Zou–Hastie–Tibshirani estimator of the lasso's effective degrees of
freedom) plus the variance-component parameters. `loglikelihood` — and
therefore `aic`, `bic`, and friends — is based on the *penalized* objective
and should be interpreted as a pseudo-criterion.

## References

- Friedman, J., Hastie, T., & Tibshirani, R. (2010). Regularization paths
  for generalized linear models via coordinate descent. *Journal of
  Statistical Software*, 33(1).
- Park, T., & Casella, G. (2008). The Bayesian lasso. *Journal of the
  American Statistical Association*, 103(482), 681–686.
- Schelldorfer, J., Bühlmann, P., & van de Geer, S. (2011). Estimation for
  high-dimensional linear mixed-effects models using ℓ1-penalization.
  *Scandinavian Journal of Statistics*, 38(2), 197–214.
- Zou, H., Hastie, T., & Tibshirani, R. (2007). On the "degrees of freedom"
  of the lasso. *The Annals of Statistics*, 35(5), 2173–2192.

```@contents
Pages = [
        "api.md",
]
Depth = 2
```
