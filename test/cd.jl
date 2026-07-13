using LinearAlgebra
using RegularizedMixedModels
using RegularizedMixedModels: cd!, softthreshold
using StableRNGs
using Test

# reference implementation: proximal gradient (ISTA) for the elastic net in
# Gram form, min β'Gβ - 2β'g + λ Σⱼ wⱼ (α|βⱼ| + (1-α)/2 βⱼ²)
function ista(G, g, pen, w; maxiter=200_000)
    β = zeros(length(g))
    t = 1 / (2 * opnorm(G) + pen.λ * maximum(w; init=0.0) * (1 - pen.α))
    for _ in 1:maxiter
        grad = 2 .* (G * β .- g) .+ pen.λ .* (1 - pen.α) .* w .* β
        βnew = softthreshold.(β .- t .* grad, t * pen.λ * pen.α .* w)
        maximum(abs, βnew - β) < 1e-14 && return βnew
        β = βnew
    end
    return β
end

rng = StableRNG(20260712)
r = 8
R = triu(randn(rng, r, r)) + 4I
G = R'R
βtrue = [3.0, -2.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.5]
g = G * βtrue .+ 0.1 .* randn(rng, r)
w = ones(r)
w[1] = 0.0  # first coordinate unpenalized

@testset "unpenalized limit" begin
    β = zeros(r)
    _, niter, converged = cd!(β, G, g, Lasso(0.0), w)
    @test converged
    @test β ≈ G \ g atol = 2e-4
end

@testset "ridge closed form" begin
    for λ in (0.5, 5.0, 50.0)
        β = zeros(r)
        _, _, converged = cd!(β, G, g, Ridge(λ), w)
        @test converged
        @test β ≈ (G + (λ / 2) * Diagonal(w)) \ g atol = 2e-4
    end
end

@testset "lasso and elastic net vs ISTA" begin
    for (λ, α) in ((1.0, 1.0), (10.0, 1.0), (100.0, 1.0), (10.0, 0.5))
        pen = ElasticNet(λ, α)
        β = zeros(r)
        _, _, converged = cd!(β, G, g, pen, w)
        @test converged
        @test β ≈ ista(G, g, pen, w) atol = 1e-4
    end
end

@testset "huge λ gives exact zeros, unpenalized coordinate survives" begin
    β = zeros(r)
    cd!(β, G, g, Lasso(1e12), w)
    @test all(iszero, β[2:end])
    # unpenalized coordinate at its restricted least squares value
    @test β[1] ≈ g[1] / G[1, 1] atol = 1e-10
end

@testset "warm starts converge to the same solution" begin
    pen = Lasso(10.0)
    βcold = zeros(r)
    cd!(βcold, G, g, pen, w)
    βwarm = copy(βtrue)
    cd!(βwarm, G, g, pen, w)
    @test βcold ≈ βwarm atol = 1e-5
end

@testset "degenerate diagonal" begin
    Gdeg = zeros(2, 2)
    Gdeg[1, 1] = 1.0
    β = ones(2)
    cd!(β, Gdeg, [1.0, 1.0], Lasso(0.1), ones(2))
    @test β[2] == 0.0
end

@testset "dimension checks" begin
    @test_throws DimensionMismatch cd!(zeros(3), G, g, Lasso(1.0), w)
end
