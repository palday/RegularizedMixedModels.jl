"""
    AbstractPenalty{T<:AbstractFloat}

Abstract supertype for penalties on the fixed-effects coefficients.
"""
abstract type AbstractPenalty{T<:AbstractFloat} end

"""
    ElasticNet(λ, α; weights=T[])

Elastic-net penalty on the fixed-effects coefficients:

```math
P(β) = λ \\sum_j w_j \\left( α |β_j| + \\frac{1-α}{2} β_j^2 \\right)
```

`α = 1` gives the lasso ([`Lasso`](@ref)), `α = 0` the ridge penalty
([`Ridge`](@ref)).

The penalty enters the objective on the `pwrss` scale, i.e. the fitted model
minimizes `-2` log-likelihood with `pwrss + P(β)` in place of `pwrss`, which
corresponds to a MAP estimate under a prior on `β` whose scale is
proportional to `σ`.

`weights` are per-coefficient penalty multipliers in the order of the columns
of the fixed-effects model matrix. When empty (the default), all coefficients
are penalized with weight one except the intercept, which is unpenalized.
"""
struct ElasticNet{T} <: AbstractPenalty{T}
    λ::T
    α::T
    weights::Vector{T}
    function ElasticNet{T}(λ::T, α::T, weights::Vector{T}) where {T}
        λ ≥ 0 || throw(ArgumentError("λ must be non-negative"))
        0 ≤ α ≤ 1 || throw(ArgumentError("α must be in [0, 1]"))
        all(≥(0), weights) ||
            throw(ArgumentError("penalty weights must be non-negative"))
        return new{T}(λ, α, weights)
    end
end

function ElasticNet(λ::Real, α::Real; weights::AbstractVector{<:Real}=Float64[])
    T = float(promote_type(typeof(λ), typeof(α), eltype(weights)))
    return ElasticNet{T}(T(λ), T(α), convert(Vector{T}, weights))
end

"""
    Lasso(λ; weights=T[])

L1 penalty on the fixed-effects coefficients: `ElasticNet(λ, 1; weights)`.
"""
function Lasso(λ::Real; kwargs...)
    return ElasticNet(λ, one(float(λ)); kwargs...)
end

"""
    Ridge(λ; weights=T[])

L2 penalty on the fixed-effects coefficients: `ElasticNet(λ, 0; weights)`.
"""
function Ridge(λ::Real; kwargs...)
    return ElasticNet(λ, zero(float(λ)); kwargs...)
end

function Base.:(==)(a::ElasticNet, b::ElasticNet)
    return a.λ == b.λ && a.α == b.α && a.weights == b.weights
end

function Base.show(io::IO, pen::ElasticNet)
    name = pen.α == 1 ? "Lasso" : pen.α == 0 ? "Ridge" : "ElasticNet"
    print(io, name, "(λ = ", pen.λ)
    if 0 < pen.α < 1
        print(io, ", α = ", pen.α)
    end
    isempty(pen.weights) || print(io, ", weights = ", pen.weights)
    print(io, ")")
    return nothing
end

"""
    resolve_weights(pen::AbstractPenalty{T}, feterm) -> Vector{T}

Return the per-coefficient penalty weights in *pivoted* order, truncated to
the rank of the fixed-effects model matrix.

When `pen.weights` is empty, all coefficients receive weight one except
columns named `"(Intercept)"`, which receive weight zero. A user-supplied
weight vector is interpreted in the original column order of the model
matrix and is permuted (and, for rank-deficient matrices, truncated)
accordingly.
"""
function resolve_weights(pen::AbstractPenalty{T}, feterm::FeTerm) where {T}
    piv = feterm.piv
    r = feterm.rank
    if isempty(pen.weights)
        # feterm.cnames is already permuted to pivoted order
        w = [feterm.cnames[j] == "(Intercept)" ? zero(T) : one(T) for j in 1:r]
    else
        p = length(piv)
        length(pen.weights) == p || throw(
            DimensionMismatch(
                "length of penalty weights ($(length(pen.weights))) does not match " *
                "the number of fixed-effects columns ($p)",
            ),
        )
        permuted = pen.weights[piv]
        if r < p && any(!iszero, view(permuted, (r + 1):p))
            @warn "nonzero penalty weights on columns dropped due to rank deficiency are ignored"
        end
        w = permuted[1:r]
    end
    return w
end

"""
    penalty_value(pen::AbstractPenalty, w::AbstractVector, β::AbstractVector)

Evaluate the penalty `P(β)` with resolved per-coefficient weights `w`.
"""
function penalty_value(pen::ElasticNet{T}, w::AbstractVector{T},
                       β::AbstractVector{T}) where {T}
    val = zero(T)
    for j in eachindex(w, β)
        val += w[j] * (pen.α * abs(β[j]) + (1 - pen.α) / 2 * abs2(β[j]))
    end
    return pen.λ * val
end

"""
    softthreshold(z, t)

The soft-thresholding operator `sign(z) * max(abs(z) - t, 0)`.
"""
function softthreshold(z::T, t::T) where {T<:Real}
    return sign(z) * max(abs(z) - t, zero(T))
end

"""
    cd_update(pen::ElasticNet, wⱼ, zⱼ, Gⱼⱼ)

The coordinate-descent update for coordinate `j` of the penalized least
squares problem `‖Rβ - ℓ‖² + P(β)` in Gram form: given the partial residual
`zⱼ = gⱼ - Σ_{k≠j} G[j,k] βₖ` and the diagonal element `Gⱼⱼ`, return the
minimizing value of `βⱼ`.
"""
function cd_update(pen::ElasticNet{T}, wⱼ::T, zⱼ::T, Gⱼⱼ::T) where {T}
    denom = Gⱼⱼ + pen.λ * wⱼ * (1 - pen.α) / 2
    iszero(denom) && return zero(T)
    return softthreshold(zⱼ, pen.λ * wⱼ * pen.α / 2) / denom
end
