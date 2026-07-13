"""
    RegularizedLinearMixedModelCV

The result of [`cvfit`](@ref): cluster-blocked cross-validation of the
penalty strength `λ` for a [`RegularizedLinearMixedModel`](@ref).

# Fields
- `λ`: the penalty strengths, in decreasing order
- `meanloss`: mean across folds of the held-out mean squared error at each `λ`
- `sdloss`: standard deviation across folds of the held-out loss at each `λ`
- `λmin`: the `λ` minimizing `meanloss`
- `λ1se`: the largest `λ` whose `meanloss` is within one standard error of
  the minimum
- `model`: the model refit on the full data at the selected `λ`
- `folds`: the fold assignment of each observation
"""
struct RegularizedLinearMixedModelCV{T<:AbstractFloat,P<:AbstractPenalty{T}}
    λ::Vector{T}
    meanloss::Vector{T}
    sdloss::Vector{T}
    λmin::T
    λ1se::T
    model::RegularizedLinearMixedModel{T,P}
    folds::Vector{Int}
end

function Base.show(io::IO, ::MIME"text/plain",
                   cv::RegularizedLinearMixedModelCV)
    k = maximum(cv.folds)
    println(io, "Cross-validated regularized linear mixed model (", k,
            " folds, ", length(cv.λ), " values of λ)")
    println(io, " λmin: ", round(cv.λmin; sigdigits=5), " (loss ",
            round(cv.meanloss[findfirst(==(cv.λmin), cv.λ)]; sigdigits=5),
            ")")
    println(io, " λ1se: ", round(cv.λ1se; sigdigits=5))
    println(io)
    println(io, "Selected model:")
    show(io, MIME("text/plain"), cv.model)
    return nothing
end

function Base.show(io::IO, cv::RegularizedLinearMixedModelCV)
    return Base.show(io, MIME("text/plain"), cv)
end

"""
    _make_folds(tbl, lmm, blocking, k, rng)

Assign each observation to one of `k` folds such that all observations
sharing a level of the blocking grouping factor land in the same fold.
`blocking = :first` uses the first grouping factor of the model; any other
`Symbol` is interpreted as a column name in `tbl`.
"""
function _make_folds(tbl, lmm::LinearMixedModel, blocking::Symbol,
                     k::Integer, rng::AbstractRNG)
    col = blocking === :first ? Symbol(first(fnames(lmm))) : blocking
    vals = Tables.getcolumn(tbl, col)
    lvls = unique(vals)
    k ≤ length(lvls) || throw(
        ArgumentError(
            "cannot make $k folds from $(length(lvls)) levels of $col"
        ),
    )
    perm = randperm(rng, length(lvls))
    lvlfold = Dict(lvls[perm[i]] => mod1(i, k) for i in eachindex(perm))
    return [lvlfold[v] for v in vals]
end

function _subset(tbl::Tables.ColumnTable, mask::AbstractVector{Bool})
    return map(c -> c[mask], tbl)
end

"""
    cvfit(RegularizedLinearMixedModel, f::FormulaTerm, tbl;
          α=1.0, penaltyweights=Float64[], k=10, blocking=:first, folds=nothing,
          rng=Random.default_rng(), λ=nothing, nλ=100, λminratio=nothing,
          select=:min, multithreaded=false,
          contrasts=Dict{Symbol,Any}(), progress=true, kwargs...)

Select the penalty strength `λ` of an elastic-net regularized linear mixed
model by cluster-blocked cross-validation.

Folds are formed by assigning entire levels of the blocking factor
(`blocking = :first`, the first grouping factor of the model, or any column
name of `tbl`) to folds, so no cluster is split between training and test
sets. For fully crossed designs, blocking on one factor still leaks partial
information through the other grouping factors; pass a precomputed integer
`folds` vector (one entry per observation) for full control.

The `λ` grid is computed once, on the full data, exactly as in
[`fitpath`](@ref). Held-out observations are predicted with
`new_re_levels = :population`, so unseen clusters contribute through the
fixed effects alone; the loss is the held-out mean squared error, averaged
across folds. `select = :min` refits the full data at the loss-minimizing
`λ`; `select = :onese` uses the largest `λ` within one standard error of the
minimum.

With `multithreaded = true`, folds are fit in parallel with
`Threads.@threads`.

Returns a [`RegularizedLinearMixedModelCV`](@ref).
"""
function cvfit(::Type{RegularizedLinearMixedModel}, f::FormulaTerm, tbl;
               α::Real=1.0, penaltyweights::AbstractVector{<:Real}=Float64[],
               k::Integer=10, blocking::Symbol=:first, folds=nothing,
               rng::AbstractRNG=Random.default_rng(),
               λ=nothing, nλ::Integer=100, λminratio=nothing,
               select::Symbol=:min, multithreaded::Bool=false,
               contrasts=Dict{Symbol,Any}(), progress::Bool=true,
               kwargs...)
    select in (:min, :onese) ||
        throw(ArgumentError("select must be :min or :onese"))
    tbl = Tables.columntable(tbl)
    lmm = fit!(LinearMixedModel(f, tbl; contrasts); progress=false)
    T = eltype(lmm.y)
    θhat = copy(lmm.optsum.final)

    # the λ grid is computed once, on the full data
    λs = if isnothing(λ)
        iszero(α) && throw(
            ArgumentError(
                "λ_max is unbounded for a pure ridge path (α = 0); " *
                "supply an explicit λ vector",
            ),
        )
        m0 = RegularizedLinearMixedModel(lmm,
                                         ElasticNet(zero(T), T(α); weights=penaltyweights))
        update_inner!(m0)
        ratio = something(λminratio,
                          nobs(lmm) > lmm.feterm.rank ? 1e-4 : 1e-2)
        _lambda_grid(_lambda_max(m0), nλ, ratio)
    else
        sort!(convert(Vector{T}, collect(λ)); rev=true)
    end
    nλs = length(λs)

    foldvec = if isnothing(folds)
        _make_folds(tbl, lmm, blocking, k, rng)
    else
        length(folds) == nobs(lmm) || throw(
            DimensionMismatch("folds must have one entry per observation")
        )
        convert(Vector{Int}, collect(folds))
    end
    foldids = sort!(unique(foldvec))
    nfolds = length(foldids)
    nfolds ≥ 2 || throw(ArgumentError("cross-validation requires ≥ 2 folds"))

    ysym = Symbol(responsename(lmm))
    loss = Matrix{T}(undef, nλs, nfolds)
    meter = Progress(nfolds; desc="Cross-validating: ", enabled=progress)

    function fitfold!(i)
        testmask = foldvec .== foldids[i]
        traintbl = _subset(tbl, .!testmask)
        testtbl = _subset(tbl, testmask)
        ytest = Tables.getcolumn(testtbl, ysym)
        trainlmm = fit!(LinearMixedModel(f, traintbl; contrasts);
                        progress=false)
        θtrain = copy(trainlmm.optsum.final)
        mtrain = RegularizedLinearMixedModel(
            trainlmm, ElasticNet(zero(T), T(α); weights=penaltyweights)
        )
        unfit!(trainlmm)
        copyto!(trainlmm.optsum.initial, θtrain)
        copyto!(trainlmm.optsum.final, θtrain)
        _pathfit!(mtrain, λs; progress=false, kwargs...) do mi, j
            ŷ = predict(mi, testtbl; new_re_levels=:population)
            loss[j, i] = mean(abs2, ŷ .- ytest)
            return nothing
        end
        ProgressMeter.next!(meter)
        return nothing
    end

    if multithreaded
        Threads.@threads for i in 1:nfolds
            fitfold!(i)
        end
    else
        for i in 1:nfolds
            fitfold!(i)
        end
    end
    ProgressMeter.finish!(meter)

    meanloss = vec(mean(loss; dims=2))
    sdloss = vec(std(loss; dims=2))
    imin = argmin(meanloss)
    λmin = λs[imin]
    threshold = meanloss[imin] + sdloss[imin] / sqrt(nfolds)
    i1se = findfirst(≤(threshold), meanloss)
    λ1se = λs[i1se]
    λsel = select === :min ? λmin : λ1se

    # refit on the full data at the selected λ, warm-started at θ̂
    unfit!(lmm)
    copyto!(lmm.optsum.initial, θhat)
    copyto!(lmm.optsum.final, θhat)
    model = fit!(
        RegularizedLinearMixedModel(lmm, ElasticNet(T(λsel), T(α); weights=penaltyweights));
        progress=false, kwargs...,
    )
    return RegularizedLinearMixedModelCV(collect(λs), meanloss, sdloss,
                                         λmin, λ1se, model, foldvec)
end
