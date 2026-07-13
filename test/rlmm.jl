using LinearAlgebra
using MixedModels
using MixedModelsDatasets: dataset
using RegularizedMixedModels
using RegularizedMixedModels: cd!, update_inner!
using StableRNGs
using Statistics
using Tables
using Test

slp = dataset(:sleepstudy)
fslp = @formula(reaction ~ 1 + days + (1 + days | subj))
lmmref = fit(MixedModel, fslp, slp; progress=false)

"""
Simulated data with a sparse fixed-effects signal: 10 predictors of which
only x1, x2, x3 have nonzero coefficients, plus a subject random intercept.
"""
function simdata(rng, nsubj=30, nper=10)
    n = nsubj * nper
    subj = repeat(string.("S", lpad.(1:nsubj, 2, '0')); inner=nper)
    X = randn(rng, n, 10)
    βtrue = [4.0, -3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    b = 2.0 .* randn(rng, nsubj)
    y = 1.0 .+ X * βtrue .+ repeat(b; inner=nper) .+ randn(rng, n)
    return (; y, subj, (Symbol("x", j) => X[:, j] for j in 1:10)...)
end

const fsim = @formula(y ~ 1 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 +
                          x10 + (1 | subj))
const simtbl = simdata(StableRNG(20260712))

@testset "construction and properties" begin
    m = RegularizedLinearMixedModel(fslp, slp, Lasso(1.0))
    @test m isa RegularizedLinearMixedModel{Float64}
    @test m isa MixedModel{Float64}
    @test !isfitted(m)
    @test m.penaltyweights == [0.0, 1.0]
    @test nobs(m) == 180
    @test m.penalty == Lasso(1.0)
    @test coefnames(m) == ["(Intercept)", "days"]
    @test formula(m) === m.lmm.formula
    @test length(propertynames(m)) > length(fieldnames(typeof(m)))
    @test sprint(show, m) == "Regularized linear mixed model (unfitted)"

    # REML is rejected
    lmm = LinearMixedModel(fslp, slp)
    lmm.optsum.REML = true
    @test_throws ArgumentError RegularizedLinearMixedModel(lmm, Lasso(1.0))
end

@testset "inner problem at fixed θ recovers the profiled β̂" begin
    m = RegularizedLinearMixedModel(fslp, slp, Lasso(0.0))
    updateL!(setθ!(m.lmm, lmmref.θ))
    update_inner!(m)
    β = zeros(2)
    cd!(β, m.G, m.g, m.penalty, m.penaltyweights)
    @test β ≈ fixef(lmmref) atol = 1e-6
    copyto!(getfield(m, :β), β)
    @test objective(m) ≈ objective(lmmref) atol = 1e-8
    @test pwrss(m) ≈ pwrss(lmmref) rtol = 1e-8
end

@testset "λ = 0 reproduces the unpenalized fit" begin
    m = fit(RegularizedLinearMixedModel, fslp, slp, Lasso(0.0);
            progress=false)
    @test isfitted(m)
    @test objective(m) ≈ objective(lmmref) atol = 1e-6
    @test fixef(m) ≈ fixef(lmmref) atol = 1e-4
    @test m.θ ≈ lmmref.θ atol = 1e-4
    @test coef(m) ≈ coef(lmmref) atol = 1e-4
    @test varest(m) ≈ varest(lmmref) rtol = 1e-4
    @test sdest(m) ≈ sdest(lmmref) rtol = 1e-4
    @test loglikelihood(m) ≈ loglikelihood(lmmref) atol = 1e-6
    @test deviance(m) == objective(m)
    # unpenalized vcov delegates
    @test vcov(m) ≈ vcov(lmmref) rtol = 1e-3
    # BLUPs and fitted values match
    @test ranef(m)[1] ≈ ranef(lmmref)[1] atol = 1e-3
    @test fitted(m) ≈ fitted(lmmref) atol = 1e-3
    @test residuals(m) ≈ residuals(lmmref) atol = 1e-3
end

@testset "large λ zeroes penalized coefficients exactly" begin
    m = fit(RegularizedLinearMixedModel, fslp, slp, Lasso(1e10);
            progress=false)
    @test fixef(m)[2] == 0.0
    @test fixef(m)[1] != 0.0
    @test dof(m) == 1 + 3 + 1
    @test dof_residual(m) == nobs(m) - dof(m)
    # with days zeroed out, the model is reaction ~ 1 + (1 + days | subj)
    @test_throws ArgumentError vcov(m)
    @test_throws ArgumentError stderror(m)
    @test_throws ArgumentError m.vcov
    out = sprint(show, m)
    @test occursin("penalized maximum likelihood", out)
    @test occursin("1 (0 nonzero)", out)
end

@testset "ridge matches the closed form at the fitted θ" begin
    λ = 100.0
    m = fit(RegularizedLinearMixedModel, fslp, slp, Ridge(λ);
            progress=false)
    βclosed = (m.G + (λ / 2) * Diagonal(m.penaltyweights)) \ m.g
    @test fixef(m) ≈ βclosed atol = 1e-6
    # ridge shrinks but does not zero
    @test 0 < abs(fixef(m)[2]) < abs(fixef(lmmref)[2])
    # the intercept is unpenalized in the default weights
    @test m.penaltyweights[1] == 0.0
end

@testset "already-fitted and refit!" begin
    m = fit(RegularizedLinearMixedModel, fslp, slp, Lasso(1.0);
            progress=false)
    @test_throws ArgumentError fit!(m)
    obj = objective(m)
    refit!(m; progress=false)
    @test objective(m) ≈ obj atol = 1e-6
end

@testset "creating a new model with a different penalty" begin
    m = fit(RegularizedLinearMixedModel, fslp, slp, Lasso(1.0);
            progress=false)
    obj = objective(m)
    β = fixef(m)
    m2 = RegularizedLinearMixedModel(m, Lasso(50.0))
    @test !isfitted(m2)
    @test isfitted(m)
    fit!(m2; progress=false)
    # the original fit is untouched
    @test objective(m) == obj
    @test fixef(m) == β
    @test objective(m2) > obj
end

@testset "predict" begin
    m = fit(RegularizedLinearMixedModel, fslp, slp, Lasso(10.0);
            progress=false)
    tbl = Tables.columntable(slp)
    # known levels: prediction includes the BLUPs, i.e. matches fitted
    @test predict(m, tbl) ≈ fitted(m) atol = 1e-10
    # unseen levels fall back to the fixed effects
    newtbl = merge(tbl, (; subj=fill("S999", length(tbl.subj))))
    Xnew = hcat(ones(180), float.(tbl.days))
    @test predict(m, newtbl) ≈ Xnew * coef(m) atol = 1e-10
end

@testset "support recovery on simulated sparse data" begin
    lmm = fit(MixedModel, fsim, simtbl; progress=false)
    m0 = RegularizedLinearMixedModel(lmm, Lasso(0.0))
    update_inner!(m0)
    λ = RegularizedMixedModels._lambda_max(m0) / 20
    m = fit(RegularizedLinearMixedModel, fsim, simtbl, Lasso(λ);
            progress=false)
    β = coef(m)
    # the three true signals survive …
    @test all(!iszero, β[2:4])
    @test sign.(β[2:4]) == [1.0, -1.0, 1.0]
    # … and most of the seven true zeros are zeroed exactly
    @test count(iszero, β[5:end]) ≥ 5
    # unpenalized fit has no exact zeros
    @test all(!iszero, coef(lmm)[2:end])
end
