"""
    objective!(m::RegularizedLinearMixedModel, θ)

Install the covariance parameters `θ` in the wrapped model, update its
blocked Cholesky factor, solve the inner penalized least squares problem for
`β` by coordinate descent (warm-started from the current value), and return
the penalized objective.
"""
function MixedModels.objective!(m::RegularizedLinearMixedModel{T},
                                θ; kwargs...) where {T}
    lmm = getfield(m, :lmm)
    updateL!(setθ!(lmm, θ))
    update_inner!(m)
    _, _, converged = cd!(getfield(m, :β), getfield(m, :G), getfield(m, :g),
                          getfield(m, :penalty), getfield(m, :penaltyweights);
                          kwargs...)
    converged ||
        @warn "coordinate descent did not converge in the inner β solve"
    return objective(m)
end

# mirrors MixedModelsNLoptExt._check_nlopt_return, which is not part of the
# parent module's namespace
const _NLOPT_FAILURE_MODES = (
    :FAILURE, :INVALID_ARGS, :OUT_OF_MEMORY, :FORCED_STOP,
    :MAXEVAL_REACHED, :MAXTIME_REACHED,
)

function _check_nlopt_return(ret)
    ret == :ROUNDOFF_LIMITED && @warn("NLopt was roundoff limited")
    if ret in _NLOPT_FAILURE_MODES
        @warn("NLopt optimization failure: $ret")
    end
    return nothing
end

function MixedModels.optimize!(m::RegularizedLinearMixedModel,
                               ::Val{:nlopt};
                               progress::Bool=true, kwargs...)
    optsum = getfield(m, :lmm).optsum
    prog = ProgressUnknown(; desc="Minimizing", showspeed=true)
    empty!(optsum.fitlog)

    function obj(x, g)
        isempty(g) || throw(ArgumentError("g should be empty for this objective"))
        val = if x == optsum.initial
            # fast path since we've already evaluated the initial value
            optsum.finitial
        else
            try
                objective!(m, x; kwargs...)
            catch ex
                # same fallback as MixedModels: the optimizer can drift into
                # regions without enough shrinkage; finitial is a near-worst
                # case value that won't be mistaken for an optimum
                ex isa PosDefException || rethrow()
                optsum.finitial
            end
        end
        progress && ProgressMeter.next!(prog; showvalues=[(:objective, val)])
        push!(optsum.fitlog, (; θ=copy(x), objective=val))
        return val
    end

    opt = Opt(optsum)
    NLopt.min_objective!(opt, obj)
    fmin, xmin, ret = NLopt.optimize!(opt, copyto!(optsum.final, optsum.initial))
    ProgressMeter.finish!(prog)
    optsum.feval = opt.numevals
    optsum.returnvalue = ret
    _check_nlopt_return(ret)
    return xmin, fmin
end

function MixedModels.optimize!(m::RegularizedLinearMixedModel,
                               ::Val{B}; kwargs...) where {B}
    throw(
        ArgumentError(
            "backend :$B is not supported for RegularizedLinearMixedModel; " *
            "only :nlopt is currently available",
        ),
    )
end

"""
    fit!(m::RegularizedLinearMixedModel; progress=true,
         inner_rtol=eps()^(3//4), inner_maxiter=10_000)

Optimize the penalized objective of `m`: derivative-free optimization over
the covariance parameters `θ`, with the penalized fixed effects `β` computed
at each candidate `θ` by coordinate descent with relative tolerance
`inner_rtol` and at most `inner_maxiter` sweeps.
"""
function StatsAPI.fit!(m::RegularizedLinearMixedModel{T};
                       progress::Bool=true,
                       inner_rtol::T=eps(T)^(3 // 4),
                       inner_maxiter::Integer=10_000) where {T}
    lmm = getfield(m, :lmm)
    optsum = lmm.optsum
    if optsum.feval > 0
        throw(ArgumentError("This model has already been fitted. Use refit!() instead."))
    end
    optsum.REML &&
        throw(ArgumentError("REML is not supported for models with penalized fixed effects"))
    if all(==(first(lmm.y)), lmm.y)
        throw(ArgumentError("The response is constant and thus model fitting has failed"))
    end

    innerkw = (; rtol=inner_rtol, maxiter=inner_maxiter)
    optsum.finitial = objective!(m, optsum.initial; innerkw...)
    xmin, fmin = optimize!(m, Val(optsum.backend); progress, innerkw...)

    setθ!(lmm, xmin)
    rectify!(lmm)
    getθ!(xmin, lmm)

    ## check if small non-negative θ values can be set to zero
    xmin_ = copy(xmin)
    for (i, pm) in enumerate(lmm.parmap)
        if pm[2] == pm[3] && zero(T) < xmin_[i] < optsum.xtol_zero_abs
            xmin_[i] = zero(T)
        end
    end
    if xmin ≠ xmin_
        if (zeroobj = objective!(m, xmin_; innerkw...)) ≤ (fmin + optsum.ftol_zero_abs)
            fmin = zeroobj
            copyto!(xmin, xmin_)
            push!(optsum.fitlog, (; θ=copy(xmin), objective=fmin))
        end
    end

    ## ensure the parameter values and inner solution saved in m are at xmin
    objective!(m, xmin; innerkw...)

    optsum.final = xmin
    optsum.fmin = fmin
    return m
end

function StatsAPI.fit(::Type{RegularizedLinearMixedModel},
                      f::FormulaTerm, tbl, penalty::AbstractPenalty;
                      contrasts=Dict{Symbol,Any}(), weights=[],
                      progress::Bool=true, kwargs...)
    return fit!(
        RegularizedLinearMixedModel(f, tbl, penalty; contrasts, weights);
        progress, kwargs...,
    )
end

function StatsAPI.fit(::Type{RegularizedLinearMixedModel}, f::FormulaTerm,
                      tbl; penalty::AbstractPenalty, kwargs...)
    return fit(RegularizedLinearMixedModel, f, tbl, penalty; kwargs...)
end

"""
    refit!(m::RegularizedLinearMixedModel; progress=true, kwargs...)

Reset `m` to an unfitted state and fit it again.
"""
function MixedModels.refit!(m::RegularizedLinearMixedModel{T};
                            kwargs...) where {T}
    unfit!(getfield(m, :lmm))
    fill!(getfield(m, :β), zero(T))
    return fit!(m; kwargs...)
end
