"""
    RegularizedLinearMixedModel

Linear mixed-effects model with a penalty on the fixed-effects coefficients.

The model is fit by minimizing

```math
\\log|Λ'Z'ZΛ + I| + n \\left(1 + \\log(2π) + \\log((\\mathrm{pwrss}(β, θ) + P(β))/n)\\right)
```

i.e. `-2` times the profiled log-likelihood with the penalty ``P(β)`` added to
the penalized weighted residual sum of squares. This corresponds to a MAP
estimate under a prior on ``β`` whose scale is proportional to ``σ`` (the same
convention as the random-effects contribution ``‖u‖²`` to `pwrss`).

Only maximum-likelihood fits are supported: REML integrates the fixed effects
out of the likelihood and is incoherent with a penalty on them.

The fields `β` (pivoted, truncated to the rank of `X`), `penalty`, and
`penaltyweights` (resolved per-coefficient weights in pivoted order) are
specific to this type; other properties are forwarded to the wrapped
`LinearMixedModel`.
"""
struct RegularizedLinearMixedModel{T<:AbstractFloat,P<:AbstractPenalty{T}} <:
       RegularizedMixedModel{T}
    lmm::LinearMixedModel{T}
    penalty::P
    penaltyweights::Vector{T}
    β::Vector{T}
    # scratch storage for the inner penalized least squares problem,
    # refreshed by update_inner! after each updateL!
    G::Matrix{T}
    g::Vector{T}
    ℓ::Vector{T}
    βscratch::Vector{T}
end

function _convert_penalty(::Type{T}, pen::ElasticNet) where {T<:AbstractFloat}
    return ElasticNet{T}(T(pen.λ), T(pen.α), convert(Vector{T}, pen.weights))
end

function RegularizedLinearMixedModel(lmm::LinearMixedModel{T},
                                     penalty::AbstractPenalty) where {T}
    lmm.optsum.REML && throw(
        ArgumentError(
            "REML is not supported for models with penalized fixed effects"
        ),
    )
    pen = _convert_penalty(T, penalty)
    w = resolve_weights(pen, lmm.feterm)
    r = lmm.feterm.rank
    return RegularizedLinearMixedModel{T,typeof(pen)}(
        lmm, pen, w, zeros(T, r),
        Matrix{T}(undef, r, r), Vector{T}(undef, r), Vector{T}(undef, r),
        Vector{T}(undef, r),
    )
end

function RegularizedLinearMixedModel(f::FormulaTerm, tbl,
                                     penalty::AbstractPenalty;
                                     contrasts=Dict{Symbol,Any}(),
                                     weights=[])
    return RegularizedLinearMixedModel(
        LinearMixedModel(f, tbl; contrasts, weights), penalty
    )
end

"""
    RegularizedLinearMixedModel(m::RegularizedLinearMixedModel, penalty; warmstart=true)

Create a new, unfitted model from `m` with a different penalty.

The wrapped `LinearMixedModel` is copied, so fitting the new model does not
invalidate `m`. When `warmstart` is `true` (the default) and `m` has been
fitted, the optimizer for the new model starts at `m`'s solution.
"""
function RegularizedLinearMixedModel(m::RegularizedLinearMixedModel{T},
                                     penalty::AbstractPenalty;
                                     warmstart::Bool=true) where {T}
    fitted = isfitted(m)
    θfitted = fitted ? copy(getfield(m, :lmm).optsum.final) : nothing
    lmm = deepcopy(getfield(m, :lmm))
    unfit!(lmm)
    mnew = RegularizedLinearMixedModel(lmm, penalty)
    if warmstart && fitted
        copyto!(lmm.optsum.initial, θfitted)
        copyto!(lmm.optsum.final, θfitted)
        copyto!(getfield(mnew, :β), getfield(m, :β))
    end
    return mnew
end

"""
    _repenalize(m::RegularizedLinearMixedModel, penalty)

Create a model with a different penalty that *shares* the wrapped
`LinearMixedModel` and all scratch storage (including `β`, as a warm start)
with `m`. Fitting either model invalidates the other, so this is only for
internal use (e.g. along a regularization path) where the intermediate
models are never exposed.
"""
function _repenalize(m::RegularizedLinearMixedModel{T},
                     penalty::AbstractPenalty) where {T}
    pen = _convert_penalty(T, penalty)
    lmm = getfield(m, :lmm)
    return RegularizedLinearMixedModel{T,typeof(pen)}(
        lmm, pen, resolve_weights(pen, lmm.feterm), getfield(m, :β),
        getfield(m, :G), getfield(m, :g), getfield(m, :ℓ),
        getfield(m, :βscratch),
    )
end

"""
    update_inner!(m::RegularizedLinearMixedModel)

Refresh the Gram form (`G = feL·feL'`, `g = feL·ℓ`, and `ℓ`) of the inner
penalized least squares problem from the current blocked Cholesky factor of
the wrapped model. Must be called after every `updateL!`.
"""
function update_inner!(m::RegularizedLinearMixedModel{T}) where {T}
    lmm = getfield(m, :lmm)
    G = getfield(m, :G)
    g = getfield(m, :g)
    ℓ = getfield(m, :ℓ)
    XyL = last(lmm.L)::Matrix{T}
    r = lmm.feterm.rank
    k = size(XyL, 1)
    for j in 1:r
        ℓ[j] = XyL[k, j]
    end
    L = feL(lmm)
    # G = L*L' (dense symmetric result of the lower-triangular factor)
    copyto!(G, L.data)
    for j in 2:r, i in 1:(j - 1)
        G[i, j] = zero(T)
    end
    rmul!(G, L')
    # g = L*ℓ
    mul!(g, L, ℓ)
    return m
end

"""
    _feregrss(m::RegularizedLinearMixedModel)

The fixed-effects regression contribution `‖Rβ - ℓ‖²` (with `R = feL'`) to
the penalized weighted residual sum of squares, evaluated at the current `β`
and cached `ℓ`.
"""
function _feregrss(m::RegularizedLinearMixedModel{T}) where {T}
    lmm = getfield(m, :lmm)
    β = getfield(m, :β)
    ℓ = getfield(m, :ℓ)
    v = mul!(getfield(m, :βscratch), feL(lmm)', β)
    val = zero(T)
    for j in eachindex(v, ℓ)
        val += abs2(v[j] - ℓ[j])
    end
    return val
end

function MixedModels.pwrss(m::RegularizedLinearMixedModel{T}) where {T}
    lmm = getfield(m, :lmm)
    return abs2(last(last(lmm.L)::Matrix{T})) + _feregrss(m) +
           penalty_value(getfield(m, :penalty), getfield(m, :penaltyweights),
                         getfield(m, :β))
end

function MixedModels.objective(m::RegularizedLinearMixedModel{T}) where {T}
    lmm = getfield(m, :lmm)
    wts = lmm.sqrtwts
    denomdf = T(ssqdenom(lmm))
    σ = lmm.optsum.sigma
    val = if isnothing(σ)
        logdet(lmm) + denomdf * (one(T) + log2π + log(pwrss(m) / denomdf))
    else
        denomdf * (log2π + 2 * log(σ)) + logdet(lmm) + pwrss(m) / σ^2
    end
    return isempty(wts) ? val : val - T(2.0) * sum(log, wts)
end

function StatsAPI.deviance(m::RegularizedLinearMixedModel)
    return objective(m)
end

"""
    loglikelihood(m::RegularizedLinearMixedModel)

Return `-objective(m)/2`, i.e. minus half the *penalized* deviance.

!!! warning
    This is a penalized log-likelihood, not the log-likelihood of the model
    at the penalized estimates. Information criteria (`aic`, `bic`, …)
    derived from it are correspondingly pseudo-criteria.
"""
function StatsAPI.loglikelihood(m::RegularizedLinearMixedModel)
    return -objective(m) / 2
end

function MixedModels.fixef!(v::AbstractVector{Tv},
                            m::RegularizedLinearMixedModel{T}) where {Tv,T}
    β = getfield(m, :β)
    fill!(v, -zero(Tv))
    copyto!(view(v, 1:length(β)), β)
    return v
end

function MixedModels.fixef(m::RegularizedLinearMixedModel)
    return copy(getfield(m, :β))
end

function StatsAPI.coef(m::RegularizedLinearMixedModel{T}) where {T}
    piv = MixedModels.pivot(m)
    v = fill(-zero(T), length(piv))
    copyto!(view(v, 1:length(getfield(m, :β))), getfield(m, :β))
    return invpermute!(v, piv)
end

function MixedModels.fixefnames(m::RegularizedLinearMixedModel)
    return MixedModels.fixefnames(getfield(m, :lmm))
end

"""
    dof(m::RegularizedLinearMixedModel)

The number of nonzero fixed-effects coefficients, plus the number of
variance-component parameters, plus one for the residual variance.

The nonzero count is the standard (Zou, Hastie & Tibshirani, 2007) unbiased
estimator of the effective degrees of freedom of the lasso.
"""
function StatsAPI.dof(m::RegularizedLinearMixedModel)
    lmm = getfield(m, :lmm)
    return count(!iszero, getfield(m, :β)) + length(lmm.parmap) + 1
end

function StatsAPI.dof_residual(m::RegularizedLinearMixedModel)
    return nobs(m) - dof(m)
end

function MixedModels.varest(m::RegularizedLinearMixedModel)
    lmm = getfield(m, :lmm)
    σ = lmm.optsum.sigma
    return isnothing(σ) ? pwrss(m) / ssqdenom(lmm) : σ^2
end

function MixedModels.sdest(m::RegularizedLinearMixedModel)
    return √varest(m)
end

function MixedModels.dispersion(m::RegularizedLinearMixedModel,
                                sqr::Bool=false)
    return sqr ? varest(m) : sdest(m)
end

function MixedModels.dispersion_parameter(m::RegularizedLinearMixedModel)
    return true
end

function MixedModels.ranef(m::RegularizedLinearMixedModel; uscale=false)
    lmm = getfield(m, :lmm)
    v = MixedModels._allocate_ranef_buffers(lmm)
    return ranef!(v, lmm, getfield(m, :β), uscale)
end

function StatsAPI.fitted(m::RegularizedLinearMixedModel{T}) where {T}
    lmm = getfield(m, :lmm)
    b = MixedModels._allocate_ranef_buffers(lmm)
    ranef!(b, lmm, getfield(m, :β), false)
    return MixedModels._fitted!(Vector{T}(undef, nobs(lmm)), lmm,
                                getfield(m, :β), b)
end

function StatsAPI.predict(m::RegularizedLinearMixedModel,
                          newdata::Tables.ColumnTable;
                          new_re_levels=:population)
    return MixedModels._predict(m, newdata, coef(m)[MixedModels.pivot(m)];
                                new_re_levels)
end

function StatsAPI.vcov(m::RegularizedLinearMixedModel; corr::Bool=false)
    pen = getfield(m, :penalty)
    if !iszero(pen.λ)
        throw(
            ArgumentError(
                "the covariance matrix of penalized estimates is not " *
                "well-defined; use the bootstrap to characterize uncertainty",
            ),
        )
    end
    return vcov(getfield(m, :lmm); corr)
end

function StatsAPI.coeftable(m::RegularizedLinearMixedModel)
    co = coef(m)
    nms = coefnames(m)
    return StatsBase.CoefTable([co], ["Coef."], nms)
end

function Base.getproperty(m::RegularizedLinearMixedModel{T},
                          s::Symbol) where {T}
    if s in (:lmm, :penalty, :penaltyweights, :G, :g, :ℓ, :βscratch)
        return getfield(m, s)
    elseif s === :β || s === :beta
        return coef(m)
    elseif s === :θ || s === :theta
        return getproperty(getfield(m, :lmm), :θ)
    elseif s === :σ || s === :sigma
        return sdest(m)
    elseif s === :σs || s === :sigmas
        return MixedModels.σs(m)
    elseif s === :σρs || s === :sigmarhos
        return MixedModels.σρs(m)
    elseif s === :objective
        return objective(m)
    elseif s === :b
        return ranef(m)
    elseif s === :u
        return ranef(m; uscale=true)
    elseif s === :vcov
        return vcov(m)
    elseif s === :corr
        return vcov(m; corr=true)
    elseif s === :stderror || s === :pvalues
        return vcov(m)  # throws informatively for penalized fits
    else
        return getproperty(getfield(m, :lmm), s)
    end
end

function Base.propertynames(m::RegularizedLinearMixedModel,
                            private::Bool=false)
    return (
        fieldnames(RegularizedLinearMixedModel)...,
        propertynames(getfield(m, :lmm), private)...,
    )
end

function Base.show(io::IO, ::MIME"text/plain",
                   m::RegularizedLinearMixedModel)
    if !isfitted(m)
        print(io, "Regularized linear mixed model (unfitted)")
        return nothing
    end
    println(io, "Regularized linear mixed model fit by penalized maximum likelihood")
    println(io, " ", formula(m))
    println(io, " penalty: ", getfield(m, :penalty))
    w = getfield(m, :penaltyweights)
    β = getfield(m, :β)
    npen = count(!iszero, w)
    nnzpen = count(j -> !iszero(w[j]) && !iszero(β[j]), eachindex(w, β))
    println(io, " penalized coefficients: ", npen, " (", nnzpen, " nonzero)")
    println(io, " objective: ", objective(m))
    println(io)
    show(io, MIME("text/plain"), VarCorr(m))
    println(io)
    println(io, "Fixed-effects coefficients:")
    show(io, MIME("text/plain"), coeftable(m))
    return nothing
end

function Base.show(io::IO, m::RegularizedLinearMixedModel)
    return Base.show(io, MIME("text/plain"), m)
end
