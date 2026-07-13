"""
    cd!(β, G, g, pen::AbstractPenalty, w; rtol, maxiter=10_000)

Solve the penalized least squares problem

```math
\\min_β \\; β'Gβ - 2β'g + P(β)
```

(the Gram form of `‖Rβ - ℓ‖² + P(β)` with `G = R'R` and `g = R'ℓ`) by cyclic
coordinate descent, starting from the current value of `β` (warm start).

Returns `(β, niter, converged)`. Convergence is declared when the largest
single-coordinate decrease of the objective in a full sweep,
`max_j Gⱼⱼ (Δβⱼ)²`, falls below `rtol * max(objective scale, 1)` where the
objective scale is `abs(β'Gβ - 2β'g)` at the sweep's end.

Uses the glmnet-style active-set strategy: after each full sweep, iterate
over the currently nonzero coordinates until converged, then run one more
full sweep to check for violations.
"""
function cd!(β::AbstractVector{T}, G::AbstractMatrix{T}, g::AbstractVector{T},
             pen::AbstractPenalty{T}, w::AbstractVector{T};
             rtol::T=eps(T)^(3 // 4), maxiter::Integer=10_000) where {T}
    r = length(β)
    length(g) == r && size(G) == (r, r) && length(w) == r ||
        throw(DimensionMismatch("β, g, w must have equal length matching size(G)"))
    niter = 0
    converged = r == 0  # trivially converged when there is nothing to optimize
    while !converged && niter < maxiter
        # full sweep
        niter += 1
        Δ = _cd_sweep!(β, G, g, pen, w, eachindex(β))
        tol = rtol * max(abs(_quadobj(β, G, g)), one(T))
        if Δ < tol
            converged = true
            break
        end
        # active-set iterations over the nonzero coordinates
        active = findall(!iszero, β)
        while niter < maxiter
            niter += 1
            Δa = _cd_sweep!(β, G, g, pen, w, active)
            Δa < rtol * max(abs(_quadobj(β, G, g)), one(T)) && break
        end
    end
    return β, niter, converged
end

"""
    _cd_sweep!(β, G, g, pen, w, idx)

Perform one coordinate-descent pass over the coordinates in `idx`, updating
`β` in place. Returns `max_j Gⱼⱼ (Δβⱼ)²` over the pass.
"""
function _cd_sweep!(β::AbstractVector{T}, G::AbstractMatrix{T},
                    g::AbstractVector{T}, pen::AbstractPenalty{T},
                    w::AbstractVector{T}, idx) where {T}
    Δ = zero(T)
    for j in idx
        Gⱼⱼ = G[j, j]
        if iszero(Gⱼⱼ)
            # degenerate coordinate: no information, leave at zero
            β[j] = zero(T)
            continue
        end
        # zⱼ = gⱼ - Σ_{k≠j} G[j,k] βₖ
        zⱼ = g[j] - (dot(view(G, :, j), β) - Gⱼⱼ * β[j])
        βⱼ = cd_update(pen, w[j], zⱼ, Gⱼⱼ)
        Δ = max(Δ, Gⱼⱼ * abs2(βⱼ - β[j]))
        β[j] = βⱼ
    end
    return Δ
end

"""
    _quadobj(β, G, g)

The quadratic part of the objective, `β'Gβ - 2β'g`, used for scaling the
convergence tolerance.
"""
function _quadobj(β::AbstractVector{T}, G::AbstractMatrix{T},
                  g::AbstractVector{T}) where {T}
    val = zero(T)
    for j in eachindex(β)
        iszero(β[j]) && continue
        val += β[j] * (dot(view(G, :, j), β) - 2 * g[j])
    end
    return val
end
