using MixedModels
using MixedModelsDatasets: dataset
using RegularizedMixedModels
using StableRNGs
using Test

slp = dataset(:sleepstudy)
fslp = @formula(reaction ~ 1 + days + (1 + days | subj))

@testset "λ path on sleepstudy" begin
    nλ = 25
    path = fitpath(RegularizedLinearMixedModel, fslp, slp; nλ,
                   progress=false)
    @test path isa RegularizedLinearMixedModelPath
    @test length(path) == nλ
    @test issorted(path.λ; rev=true)
    @test size(path.β) == (2, nλ)
    @test size(path.θ) == (3, nλ)

    # at λ_max all penalized coefficients are zero
    @test path.β[2, 1] == 0.0
    @test path.β[1, 1] != 0.0  # the intercept is unpenalized
    # at the smallest λ we are near the unpenalized fit
    lmmref = fit(MixedModel, fslp, slp; progress=false)
    @test path.β[:, end] ≈ fixef(lmmref) rtol = 1e-2
    # the nonzero count trends upward as λ decreases
    @test issorted(path.dof)
    # the final model is the fit at the smallest λ
    @test fixef(path.model) == path.β[:, end]
    @test objective(path.model) == path.objective[end]

    # indexing and coefpath
    fit1 = path[1]
    @test fit1.λ == path.λ[1]
    @test fit1.β == path.β[:, 1]
    cp = coefpath(path)
    @test size(cp) == (2, nλ)
    @test cp ≈ path.β  # full-rank, identity pivot

    out = sprint(show, path)
    @test occursin("25 values of λ", out)

    # warm-started path fits agree with cold fits at spot-checked λ
    for i in (1, 13, nλ)
        mcold = fit(RegularizedLinearMixedModel, fslp, slp,
                    Lasso(path.λ[i]); progress=false)
        @test objective(mcold) ≈ path.objective[i] atol = 1e-4
        @test fixef(mcold) ≈ path.β[:, i] atol = 1e-3
    end
end

@testset "user-supplied λ grid" begin
    λs = [10.0, 1.0, 100.0]  # deliberately unsorted
    path = fitpath(RegularizedLinearMixedModel, fslp, slp; λ=λs,
                   progress=false)
    @test path.λ == [100.0, 10.0, 1.0]
    @test length(path) == 3
end

@testset "ridge path requires explicit λ" begin
    @test_throws ArgumentError fitpath(RegularizedLinearMixedModel, fslp,
                                       slp; α=0.0, progress=false)
    path = fitpath(RegularizedLinearMixedModel, fslp, slp; α=0.0,
                   λ=[100.0, 10.0], progress=false)
    @test all(!iszero, path.β)
end

@testset "argument checking" begin
    @test_throws ArgumentError fitpath(RegularizedLinearMixedModel, fslp,
                                       slp; λminratio=2.0, progress=false)
    lmm = LinearMixedModel(fslp, slp)
    @test_throws ArgumentError fitpath(lmm)  # unfitted
end
