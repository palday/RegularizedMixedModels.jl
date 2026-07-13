# Regularized Mixed-effects models in Julia

RegularizedMixedModels.jl fits linear mixed-effects models with L1 (lasso),
L2 (ridge), and elastic-net penalties on the fixed-effects coefficients,
building on [MixedModels.jl](https://github.com/JuliaStats/MixedModels.jl).

Models are fit by penalized maximum likelihood: derivative-free optimization
over the covariance parameters alternates with an exact coordinate-descent
solve for the penalized fixed effects, so L1 penalties produce exact zeros.
The intercept is unpenalized by default and per-coefficient penalty weights
are supported.

```julia
using RegularizedMixedModels
using MixedModelsDatasets: dataset

slp = dataset(:sleepstudy)
f = @formula(reaction ~ 1 + days + (1 + days | subj))

# fit at a fixed penalty: Lasso(λ), Ridge(λ), ElasticNet(λ, α)
m = fit(RegularizedLinearMixedModel, f, slp, Lasso(100.0))

# a full regularization path with warm starts
path = fitpath(RegularizedLinearMixedModel, f, slp)

# λ selected by cluster-blocked cross-validation
cv = cvfit(RegularizedLinearMixedModel, f, slp; k=6)
```

See the documentation for the exact objective convention (the penalty enters
on the `pwrss` scale, keeping σ-profiling exact), why REML is not supported,
and details on path fitting and cross-validation.
