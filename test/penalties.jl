using RegularizedMixedModels
using RegularizedMixedModels: resolve_weights, softthreshold, cd_update
using MixedModels: FeTerm
using Test

@testset "penalty constructors" begin
    pen = ElasticNet(1.5, 0.5)
    @test pen.λ == 1.5
    @test pen.α == 0.5
    @test isempty(pen.weights)

    @test Lasso(2.0) == ElasticNet(2.0, 1.0)
    @test Ridge(2.0) == ElasticNet(2.0, 0.0)
    @test Lasso(2) isa ElasticNet{Float64}

    @test_throws ArgumentError ElasticNet(-1.0, 0.5)
    @test_throws ArgumentError ElasticNet(1.0, 1.5)
    @test_throws ArgumentError ElasticNet(1.0, -0.5)
    @test_throws ArgumentError ElasticNet(1.0, 1.0; weights=[-1.0, 1.0])

    @test sprint(show, Lasso(1.0)) == "Lasso(λ = 1.0)"
    @test startswith(sprint(show, Ridge(1.0)), "Ridge")
    @test occursin("α = 0.5", sprint(show, ElasticNet(1.0, 0.5)))
end

@testset "penalty_value" begin
    β = [1.0, -2.0, 0.0]
    w = [1.0, 1.0, 1.0]
    @test penalty_value(Lasso(2.0), w, β) ≈ 2.0 * 3.0
    @test penalty_value(Ridge(2.0), w, β) ≈ 2.0 * (1.0 + 4.0) / 2
    @test penalty_value(ElasticNet(2.0, 0.5), w, β) ≈
          2.0 * (0.5 * 3.0 + 0.25 * 5.0)
    # weights scale per coordinate
    @test penalty_value(Lasso(1.0), [0.0, 1.0, 1.0], β) ≈ 2.0
end

@testset "softthreshold" begin
    @test softthreshold(3.0, 1.0) == 2.0
    @test softthreshold(-3.0, 1.0) == -2.0
    @test softthreshold(0.5, 1.0) == 0.0
    @test softthreshold(-0.5, 1.0) == 0.0
end

@testset "cd_update" begin
    # unpenalized coordinate: plain least squares update
    @test cd_update(Lasso(10.0), 0.0, 3.0, 2.0) ≈ 1.5
    # lasso: soft threshold at λw/2
    @test cd_update(Lasso(2.0), 1.0, 3.0, 2.0) ≈ softthreshold(3.0, 1.0) / 2.0
    # ridge: shrink denominator
    @test cd_update(Ridge(2.0), 1.0, 3.0, 2.0) ≈ 3.0 / (2.0 + 1.0)
    # degenerate diagonal
    @test cd_update(Lasso(0.0), 0.0, 1.0, 0.0) == 0.0
end

@testset "resolve_weights" begin
    x = collect(1.0:10.0)
    X = hcat(ones(10), x, x .^ 2)
    fe = FeTerm(X, ["(Intercept)", "a", "b"])
    pen = Lasso(1.0)
    @test resolve_weights(pen, fe) == [0.0, 1.0, 1.0]

    penw = Lasso(1.0; weights=[0.5, 2.0, 3.0])
    @test resolve_weights(penw, fe) == [0.5, 2.0, 3.0]

    @test_throws DimensionMismatch resolve_weights(Lasso(1.0; weights=[1.0]), fe)

    # rank-deficient: duplicated column is pivoted out
    Xdef = hcat(ones(10), x, x)
    fedef = FeTerm(Xdef, ["(Intercept)", "a", "adup"])
    @test fedef.rank == 2
    w = resolve_weights(pen, fedef)
    @test length(w) == 2
    @test w[findfirst(==("(Intercept)"), fedef.cnames[1:2])] == 0.0
    # user weights are permuted and truncated, with a warning for a
    # nonzero weight on a dropped column
    wuser = [0.0, 2.0, 3.0]
    @test_logs (:warn, r"rank deficiency") match_mode = :any begin
        wres = resolve_weights(Lasso(1.0; weights=wuser), fedef)
        @test length(wres) == 2
        @test wres == wuser[fedef.piv][1:2]
    end
end
