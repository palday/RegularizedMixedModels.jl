module RegularizedMixedModels

using LinearAlgebra
using MixedModels
using NLopt
using ProgressMeter
using Random
using StatsAPI
using StatsBase
using StatsModels
using Tables

using LinearAlgebra: PosDefException, dot, mul!, ldiv!, rmul!
using MixedModels: FeTerm,
    _allocate_ranef_buffers,
    _fitted!,
    _predict,
    feL,
    fixef!,
    getθ,
    getθ!,
    log2π,
    objective!,
    optimize!,
    pivot,
    ranef!,
    rectify!,
    setθ!,
    ssqdenom,
    unfit!,
    updateL!,
    σs,
    σρs
using NLopt: Opt
using ProgressMeter: ProgressUnknown, Progress
using StatsAPI: fit, fit!
using StatsModels: FormulaTerm

export RegularizedMixedModel,
    RegularizedLinearMixedModel,
    RegularizedLinearMixedModelPath,
    RegularizedLinearMixedModelCV,
    AbstractPenalty,
    ElasticNet,
    Lasso,
    Ridge,
    penalty_value,
    coefpath,
    fitpath,
    cvfit

# things from MixedModels.jl
export @formula,
    AbstractReMat,
    BlockDescription,
    BlockedSparse,
    DummyCoding,
    EffectsCoding,
    Grouping,
    HelmertCoding,
    HypothesisCoding,
    LinearMixedModel,
    MixedModel,
    OptSummary,
    RaggedArray,
    RandomEffectsTerm,
    ReMat,
    SeqDiffCoding,
    UniformBlockDiagonal,
    VarCorr,
    aic,
    aicc,
    bic,
    coef,
    coefnames,
    coeftable,
    columntable,
    cond,
    deviance,
    dof,
    dof_residual,
    fit,
    fit!,
    fitted,
    fixef,
    fixefnames,
    formula,
    fulldummy,
    fnames,
    isfitted,
    islinear,
    issingular,
    levels,
    logdet,
    loglikelihood,
    lowerbd,
    modelmatrix,
    nobs,
    objective,
    predict,
    pwrss,
    ranef,
    raneftables,
    rank,
    refit!,
    residuals,
    response,
    responsename,
    sdest,
    setθ!,
    settheta!,
    updateL!,
    varest,
    zerocorr

"""
    RegularizedMixedModel

Abstract supertype for mixed-effects models with regularized (penalized)
fixed-effects coefficients.
"""
abstract type RegularizedMixedModel{T} <: MixedModel{T} end

include("penalties.jl")
include("cd.jl")
include("rlmm.jl")
include("fit.jl")
include("path.jl")
include("cv.jl")

end # module
