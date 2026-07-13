"""
    RegularizedLinearMixedModelPath

The result of fitting a [`RegularizedLinearMixedModel`](@ref) along a
decreasing sequence of penalty strengths `λ` (with warm starts).

# Fields
- `model`: the fitted model at the smallest (last) `λ`
- `λ`: the penalty strengths, in decreasing order
- `β`: `rank(X) × length(λ)` matrix of pivoted fixed-effects coefficients
- `θ`: `nθ × length(λ)` matrix of covariance parameters
- `objective`: the penalized objective at each `λ`
- `dof`: the number of nonzero coefficients (plus variance parameters) at each `λ`

Use [`coefpath`](@ref) for the coefficients in original (unpivoted) column
order, and `path[i]` for a summary of the fit at `λ[i]`.
"""
struct RegularizedLinearMixedModelPath{T<:AbstractFloat,P<:AbstractPenalty{T}}
    model::RegularizedLinearMixedModel{T,P}
    λ::Vector{T}
    β::Matrix{T}
    θ::Matrix{T}
    objective::Vector{T}
    dof::Vector{Int}
end

function Base.length(path::RegularizedLinearMixedModelPath)
    return length(path.λ)
end

function Base.getindex(path::RegularizedLinearMixedModelPath, i::Integer)
    return (;
        λ=path.λ[i],
        β=path.β[:, i],
        θ=path.θ[:, i],
        objective=path.objective[i],
        dof=path.dof[i],
    )
end

"""
    coefpath(path::RegularizedLinearMixedModelPath)

Return the fixed-effects coefficients along the path as a
`p × length(path.λ)` matrix in the original column order of the
fixed-effects model matrix.
"""
function coefpath(path::RegularizedLinearMixedModelPath{T}) where {T}
    piv = pivot(path.model)
    p = length(piv)
    r = size(path.β, 1)
    out = fill(-zero(T), p, length(path.λ))
    ord = invperm(piv)
    for i in axes(path.β, 2), j in 1:r
        out[ord[j], i] = path.β[j, i]
    end
    return out
end

function Base.show(io::IO, ::MIME"text/plain",
                   path::RegularizedLinearMixedModelPath)
    println(io, "RegularizedLinearMixedModelPath with ", length(path),
            " values of λ")
    println(io, " ", formula(path.model))
    println(io, " α = ", getfield(path.model, :penalty).α)
    println(io)
    println(io, rpad("λ", 14), rpad("dof", 6), "objective")
    for i in eachindex(path.λ)
        println(io, rpad(string(round(path.λ[i]; sigdigits=5)), 14),
                rpad(string(path.dof[i]), 6),
                round(path.objective[i]; digits=4))
    end
    return nothing
end

function Base.show(io::IO, path::RegularizedLinearMixedModelPath)
    return Base.show(io, MIME("text/plain"), path)
end

"""
    _lambda_max(m::RegularizedLinearMixedModel)

The smallest `λ` for which all penalized coefficients are zero, computed
from the current inner caches (i.e. at the current `θ`): with the
unpenalized coordinates `U` solved at their restricted least squares value
`β_U`, the KKT conditions of the elastic net give

```math
λ_{max} = \\max_j \\frac{2 |g_j - G_{j,U} β_U|}{w_j \\max(α, 10^{-3})}
```

over the penalized coordinates `j`. The floor on `α` follows the glmnet
convention so that near-ridge models still get a finite grid.
"""
function _lambda_max(m::RegularizedLinearMixedModel{T}) where {T}
    G = getfield(m, :G)
    g = getfield(m, :g)
    w = getfield(m, :penaltyweights)
    α = getfield(m, :penalty).α
    U = findall(iszero, w)
    pen = findall(!iszero, w)
    isempty(pen) &&
        throw(ArgumentError("no coefficients are penalized; λ_max is undefined"))
    βU = isempty(U) ? T[] : G[U, U] \ g[U]
    λmax = zero(T)
    for j in pen
        resid = g[j] - dot(view(G, j, U), βU)
        λmax = max(λmax, 2 * abs(resid) / (w[j] * max(α, T(1e-3))))
    end
    return λmax
end

"""
    _pathfit!(callback, m::RegularizedLinearMixedModel, λs; progress, kwargs...)

Fit `m` at each penalty strength in `λs` (assumed decreasing), warm-starting
`β` and `θ` from the previous fit, and call `callback(m, i)` after each fit.
Returns the model fitted at the last `λ`. The intermediate model states share
storage with the returned model; `callback` must copy anything it keeps.
"""
function _pathfit!(callback, m::RegularizedLinearMixedModel{T}, λs;
                   progress::Bool=true, kwargs...) where {T}
    pen = getfield(m, :penalty)
    optsum = getfield(m, :lmm).optsum
    meter = Progress(length(λs); desc="Fitting λ path: ", enabled=progress)
    for (i, λi) in enumerate(λs)
        if i > 1
            m = _repenalize(m, ElasticNet{T}(T(λi), pen.α, pen.weights))
            optsum.feval = -1
            copyto!(optsum.initial, optsum.final)
        else
            m = _repenalize(m, ElasticNet{T}(T(λi), pen.α, pen.weights))
        end
        fit!(m; progress=false, kwargs...)
        callback(m, i)
        ProgressMeter.next!(meter)
    end
    ProgressMeter.finish!(meter)
    return m
end

"""
    _lambda_grid(λmax, nλ, λminratio)

Log-spaced grid of `nλ` penalty strengths from `λmax` down to
`λmax * λminratio`.
"""
function _lambda_grid(λmax::T, nλ::Integer, λminratio::Real) where {T}
    0 < λminratio < 1 ||
        throw(ArgumentError("λminratio must be in (0, 1)"))
    return exp.(range(log(λmax), log(λmax * T(λminratio)); length=nλ))
end

"""
    fitpath(RegularizedLinearMixedModel, f::FormulaTerm, tbl;
            α=1.0, penaltyweights=Float64[], λ=nothing, nλ=100,
            λminratio=nothing, contrasts=Dict{Symbol,Any}(), weights=[],
            progress=true, kwargs...)

Fit an elastic-net regularization path for a linear mixed model.

The unpenalized model is fit first; its estimate of `θ` determines `λ_max`
(the smallest `λ` at which all penalized coefficients are zero) and provides
warm starts. Unless a user-supplied `λ` vector is given, the grid consists
of `nλ` log-spaced values from `λ_max` down to `λ_max * λminratio` (default
`1e-4` when there are more observations than fixed-effects columns, `1e-2`
otherwise). Fits proceed from the largest to the smallest `λ`, warm-starting
`β` and `θ` at each step.

A user-supplied `λ` is required for a pure ridge path (`α = 0`), for which
`λ_max` is unbounded.

Returns a [`RegularizedLinearMixedModelPath`](@ref).
"""
function fitpath(::Type{RegularizedLinearMixedModel}, f::FormulaTerm, tbl;
                 α::Real=1.0, penaltyweights::AbstractVector{<:Real}=Float64[],
                 λ=nothing, nλ::Integer=100, λminratio=nothing,
                 contrasts=Dict{Symbol,Any}(), weights=[],
                 progress::Bool=true, kwargs...)
    lmm = fit!(LinearMixedModel(f, tbl; contrasts, weights); progress=false)
    return fitpath(lmm; α, penaltyweights, λ, nλ, λminratio, progress,
                   kwargs...)
end

"""
    fitpath(lmm::LinearMixedModel; kwargs...)

Fit a regularization path starting from an already *fitted* unpenalized
model. The model is reset (and thereby mutated) in the process.
"""
function fitpath(lmm::LinearMixedModel{T};
                 α::Real=1.0, penaltyweights::AbstractVector{<:Real}=Float64[],
                 λ=nothing, nλ::Integer=100, λminratio=nothing,
                 progress::Bool=true, kwargs...) where {T}
    isfitted(lmm) ||
        throw(ArgumentError("the unpenalized model must be fitted first"))
    θhat = copy(lmm.optsum.final)
    m = RegularizedLinearMixedModel(lmm, ElasticNet(zero(T), T(α); weights=penaltyweights))
    λs = if isnothing(λ)
        iszero(α) && throw(
            ArgumentError(
                "λ_max is unbounded for a pure ridge path (α = 0); " *
                "supply an explicit λ vector",
            ),
        )
        update_inner!(m)  # caches are at θ̂ from the unpenalized fit
        ratio = something(λminratio,
                          nobs(lmm) > lmm.feterm.rank ? 1e-4 : 1e-2)
        _lambda_grid(_lambda_max(m), nλ, ratio)
    else
        sort!(convert(Vector{T}, collect(λ)); rev=true)
    end

    r = lmm.feterm.rank
    nθ = length(lmm.parmap)
    βmat = Matrix{T}(undef, r, length(λs))
    θmat = Matrix{T}(undef, nθ, length(λs))
    objs = Vector{T}(undef, length(λs))
    dofs = Vector{Int}(undef, length(λs))

    # reset the wrapped model for the first penalized fit, warm-started at θ̂
    unfit!(lmm)
    copyto!(lmm.optsum.initial, θhat)
    copyto!(lmm.optsum.final, θhat)

    m = _pathfit!(m, λs; progress, kwargs...) do mi, i
        βmat[:, i] = getfield(mi, :β)
        θmat[:, i] = getθ(getfield(mi, :lmm))
        objs[i] = objective(mi)
        dofs[i] = dof(mi)
        return nothing
    end
    return RegularizedLinearMixedModelPath(m, collect(λs), βmat, θmat, objs,
                                           dofs)
end
