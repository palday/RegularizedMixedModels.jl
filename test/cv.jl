using MixedModels
using MixedModelsDatasets: dataset
using RegularizedMixedModels
using StableRNGs
using Tables
using Test

slp = dataset(:sleepstudy)
fslp = @formula(reaction ~ 1 + days + (1 + days | subj))
subj = Tables.getcolumn(Tables.columntable(slp), :subj)

@testset "cvfit on sleepstudy" begin
    rng = StableRNG(20260712)
    cv = cvfit(RegularizedLinearMixedModel, fslp, slp; k=6, nλ=20,
               rng, progress=false)
    @test cv isa RegularizedLinearMixedModelCV
    @test length(cv.λ) == 20
    @test length(cv.meanloss) == 20
    @test all(≥(0), cv.meanloss)
    @test cv.λmin in cv.λ
    @test cv.λ1se in cv.λ
    @test cv.λ1se ≥ cv.λmin
    @test isfitted(cv.model)
    @test cv.model.penalty.λ == cv.λmin

    # folds never split a cluster
    @test length(cv.folds) == nobs(cv.model)
    for s in unique(subj)
        @test length(unique(cv.folds[subj .== s])) == 1
    end
    @test length(unique(cv.folds)) == 6

    out = sprint(show, cv)
    @test occursin("6 folds", out)
    @test occursin("λmin", out)
end

@testset "onese selection and user-supplied folds" begin
    folds = [mod1(findfirst(==(s), unique(subj)), 3) for s in subj]
    cv = cvfit(RegularizedLinearMixedModel, fslp, slp; folds,
               λ=[100.0, 10.0, 1.0], select=:onese, progress=false)
    @test cv.model.penalty.λ == cv.λ1se
    @test cv.folds == folds
end

@testset "argument checking" begin
    @test_throws ArgumentError cvfit(RegularizedLinearMixedModel, fslp,
                                     slp; select=:bogus, progress=false)
    @test_throws ArgumentError cvfit(RegularizedLinearMixedModel, fslp,
                                     slp; α=0.0, progress=false)
    @test_throws ArgumentError cvfit(RegularizedLinearMixedModel, fslp,
                                     slp; k=100, progress=false)
    @test_throws DimensionMismatch cvfit(RegularizedLinearMixedModel, fslp,
                                         slp; folds=[1, 2], progress=false)
end

@testset "blocking on a named column" begin
    rng = StableRNG(1)
    cv = cvfit(RegularizedLinearMixedModel, fslp, slp; blocking=:subj,
               k=3, nλ=5, rng, progress=false)
    for s in unique(subj)
        @test length(unique(cv.folds[subj .== s])) == 1
    end
end
