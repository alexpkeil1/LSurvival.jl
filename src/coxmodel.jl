##################################################################################################################### 
# structs
#####################################################################################################################

mutable struct PHParms{
    D<:Matrix{<:Real},
    B<:Vector{<:Float64},
    R<:Vector{<:Float64},
    L<:Vector{<:Float64},
    G<:Union{Nothing,Vector{<:Float64}},
    H<:Union{Nothing,Matrix{<:Float64}},
    I<:Int,
} <: AbstractLSurvivalParms
    X::Union{Nothing,D}
    _B::B                        # coefficient vector
    _r::R                        # linear predictor/risk
    _LL::L                 # partial likelihood history
    _grad::G     # gradient vector
    _hess::H     # Hessian matrix
    n::I                     # number of observations
    p::I                     # number of parameters
end

function PHParms(
    X::Union{Nothing,D},
    _B::B,
    _r::R,
    _LL::L,
    _grad::G,
    _hess::H,
) where {
    D<:Matrix{<:Real},
    B<:Vector{<:Float64},
    R<:Vector{<:Float64},
    L<:Vector{<:Float64},
    G<:Union{Nothing,Vector{<:Float64}},
    H<:Union{Nothing,Matrix{<:Float64}},
}
    n = length(_r)
    p = length(_B)
    return PHParms(X, _B, _r, _LL, _grad, _hess, n, p)
end

function PHParms(X::Union{Nothing,D}) where {D<:AbstractMatrix}
    n, p = size(X)
    PHParms(X, fill(0.0, p), fill(0.0, n), zeros(Float64, 1), fill(0.0, p), fill(0.0, p, p))
end

function Base.show(io::IO, x::PHParms)
    Base.println(io, "Slots: X, _B, _grad, _hess, _r, n, p\n")
    Base.println(io, "Predictor matrix (X):")
    Base.show(io, "text/plain", x.X)
end
Base.show(x::PHParms) = Base.show(stdout, x::PHParms)

Base.size(x::PHParms) = size(x.X)

"""
$DOC_PHMODEL    
"""
mutable struct PHModel{G<:LSurvivalResp,L<:AbstractLSurvivalParms} <: AbstractPH
    R::Union{Nothing,G}        # Survival response
    P::L        # parameters
    formula::Union{FormulaTerm,Nothing}
    ties::String
    fit::Bool
    bh::Matrix{Float64}
    RL::Union{Nothing,Vector{Matrix{Float64}}}        # residual matrix    
end

function PHModel(
    R::Union{Nothing,G},
    P::L,
    formula::Union{FormulaTerm,Nothing},
    ties::String,
    fit::Bool,
    bh::Matrix{Float64},
) where {G<:LSurvivalResp,L<:AbstractLSurvivalParms}
    tl = ["efron", "breslow"]
    if !issubset([ties], tl)
        jtl = join(tl, ", ")
        throw("`ties` must be one of: $jtl")
    end
    return PHModel(R, P, formula, ties, fit, bh, nothing)
end

function PHModel(
    R::Union{Nothing,G},
    P::L,
    formula::Union{FormulaTerm,Nothing},
    ties::String,
    fit::Bool,
) where {G<:LSurvivalResp,L<:AbstractLSurvivalParms}
    return PHModel(R, P, formula, ties, fit, zeros(Float64, length(R.eventtimes), 6))
end

function PHModel(
    R::Union{Nothing,G},
    P::L,
    formula::Union{FormulaTerm,Nothing},
    ties::String,
) where {G<:LSurvivalResp,L<:AbstractLSurvivalParms}
    return PHModel(R, P, formula, ties, false)
end

function PHModel(
    R::Union{Nothing,G},
    P::L,
    ties::String,
) where {G<:LSurvivalResp,L<:AbstractLSurvivalParms}
    return PHModel(R, P, nothing, ties, false)
end

function PHModel(
    R::Union{Nothing,G},
    P::L,
    formula::Union{FormulaTerm,Nothing},
) where {G<:LSurvivalResp,L<:AbstractLSurvivalParms}
    return PHModel(R, P, formula, "efron", false)
end

function PHModel(
    R::Union{Nothing,G},
    P::L,
) where {G<:LSurvivalResp,L<:AbstractLSurvivalParms}
    return PHModel(R, P, "efron")
end

"""
$DOC_PHSURV
"""
mutable struct PHSurv{G<:Array{T} where {T<:PHModel}} <: AbstractNPSurv
    fitlist::G        # Survival response
    eventtypes::Vector
    times::Vector
    surv::Vector{Float64}
    risk::Matrix{Float64}
    basehaz::Vector{Float64}
    event::Vector{Float64}
    fit::Bool
end

function PHSurv(fitlist::Array{T}, eventtypes) where {T<:PHModel}
    bhlist = [ft.bh for ft in fitlist]
    bhlist = [hcat(bh, fill(eventtypes[i], size(bh, 1))) for (i, bh) in enumerate(bhlist)]
    bh = reduce(vcat, bhlist)
    sp = sortperm(bh[:, 4])
    bh = bh[sp, :]
    ntimes::Int = size(bh, 1)
    risk, surv = zeros(Float64, ntimes, length(eventtypes)), fill(1.0, ntimes)
    times = bh[:, 4]
    event = bh[:, end]
    PHSurv(fitlist, eventtypes, times, surv, risk, bh[:, 1], event, false)
end

function PHSurv(fitlist::Array{T}) where {T<:PHModel}
    eventtypes = collect(eachindex(fitlist))
    PHSurv(fitlist, eventtypes)
end

StatsModels.drop_intercept(::Type{T}) where {T<:PHModel} = true

##################################################################################################################### 
# fitting functions for PHModel objects
#####################################################################################################################



function StatsBase.fit!(m::PHModel; verbose::Bool = false, maxiter::Integer = 500,
    eps::Float64 = 1e-9, start = nothing, kwargs...)
    if !issubset(keys(kwargs), (:maxIter, :convTol, :tol, :gtol, :keepx, :keepy, :getbasehaz))
        throw(ArgumentError("unsupported keyword argument in: $(kwargs...)"))
    end
    haskey(kwargs, :maxIter) && (maxiter = kwargs[:maxIter])
    for k in (:convTol, :tol, :gtol)
        haskey(kwargs, k) && (eps = kwargs[k])
    end
    kwvec = [kw for kw in kwargs if !(kw.first in (:maxIter, :convTol, :gtol, :tol))]
    _fit!(m; verbose = verbose, maxiter = maxiter, eps = eps, start = start, kwvec...)
end


function _fit!(
    m::PHModel;
    verbose::Bool = false,
    maxiter::Integer = 500,
    eps::Float64 = 1e-9,
    start = nothing,
    keepx = true,
    keepy = true,
    bootstrap_sample = false,
    bootstrap_rng = Xoshiro(),
    getbasehaz = true,
    kwargs...,
)
    m = bootstrap_sample ? LSurvival.bootstrap(bootstrap_rng, m) : m
    # copy: the package assigns `start` itself, so a user's start vector gets mutated by the NR steps
    m.P._B = isnothing(start) ? zeros(m.P.p) : Float64.(copy(start))
    if haskey(kwargs, :ties)
        m.ties = kwargs[:ties]
    end
    length(m.P._r) == m.P.n || (m.P._r = zeros(m.P.n))
    length(m.P._LL) >= 1 || (m.P._LL = zeros(1))
    idx = SweepIndex(m.R)   # replaces risksetidxs/caseidxs: 2n Ints instead of Σ|R_j|
    ws = SweepWork(m.P)
    λ = 1.0
    totiter = 0
    oldQ = floatmax()
    _update_PHParms_sweep!(m, idx, ws)
    _llhistory = [m.P._LL[1]]
    while totiter < maxiter
        totiter += 1
        converged = (totiter > 1) && (abs(1.0 - _llhistory[end] / _llhistory[end-1]) <= eps)
        converged && break
        Q = dot(m.P._grad, m.P._grad)
        λ = Q > oldQ ? 0.5λ : min(2.0λ, 1.0)
        isnan(m.P._LL[1]) && throw("Log-partial-likelihood is NaN: try different starting values")
        if abs(m.P._LL[1]) != Inf
            # Newton step via a solve (Cholesky when -H is PD, the usual case) instead of inv()
            F = cholesky(Symmetric(-m.P._hess), check = false)
            Δ = issuccess(F) ? (F \ m.P._grad) : ((-m.P._hess) \ m.P._grad)
            m.P._B .+= λ .* Δ
            oldQ = Q
        else
            throw("Log-partial-likelihood is not finite: check model inputs")
        end
        _update_PHParms_sweep!(m, idx, ws)
        push!(_llhistory, m.P._LL[1])
        verbose && println(m.P._LL[1])
    end
    if (totiter == maxiter) && (maxiter > 0)
        @warn "Algorithm did not converge after $totiter iterations: check for collinearity of predictors"
    end
    if verbose && (maxiter == 0)
        @warn "maxiter = 0, model coefficients set to starting values"
    end
    m.P._LL = _llhistory
    m.fit = true
    getbasehaz && basehaz_sweep!(m; idx = idx)
    m.P.X = keepx ? m.P.X : nothing
    m.R = keepy ? m.R : nothing
    m
end



function _fit_old!(
    m::PHModel;
    verbose::Bool = false,
    maxiter::Integer = 500,
    eps::Float64 = 1e-9,
    start = nothing,
    keepx = true,
    keepy = true,
    bootstrap_sample = false,
    bootstrap_rng = Xoshiro(),
    getbasehaz = true,
    kwargs...,
)
    # NOTE: this is the workhorse function for fitting a Cox model
    m = bootstrap_sample ? bootstrap(bootstrap_rng, m) : m
    start = isnothing(start) ? zeros(length(m.P._B)) : start
    m.P._B = start
    if haskey(kwargs, :ties)
        m.ties = kwargs[:ties]
    end
    # Newton Raphson step size scaler
    λ = 1.0
    #
    totiter = 0
    oldQ = floatmax()
    ne = length(m.R.eventtimes)
    risksetidxs, caseidxs =
        Array{Array{Int,1},1}(undef, ne), Array{Array{Int,1},1}(undef, ne)
    @inbounds @simd for j = 1:ne
        _outj = m.R.eventtimes[j]
        # risk set and case set defined for model outcome type - be cognizent of weaknesses of `isapprox` if times are very, very small
        fr = findall(                 (m.R.enter .< _outj) .&&          (m.R.exit .>= _outj))
        fc = findall((m.R.y .> 0) .&& (m.R.enter .< _outj) .&& isapprox.(m.R.exit, _outj))
        risksetidxs[j] = fr
        caseidxs[j] = fc
    end
    # cox risk and set to zero were both in step cox - return them?
    # loop over event times
    _update_PHParms!(m, ne, caseidxs, risksetidxs)
    _llhistory = [m.P._LL[1]] # if inits are zero, 2*(_llhistory[end] - _llhistory[1]) is the likelihood ratio test on all predictors
    # repeat newton raphson steps until convergence or max iterations
    while totiter < maxiter
        totiter += 1
        # check convergence using infinite norm of gradient
        #converged = (maximum(abs.(m.P._grad)) < gtol)
        # check convergence using log partial likelihood
        #converged = (totiter > 1) && ((abs(_llhistory[end]-_llhistory[end-1])/abs(_llhistory[end-1]) < eps) || (abs(_llhistory[end]-_llhistory[end-1]) < sqrt(eps)))
        converged = (totiter > 1) && (abs(1.0 - _llhistory[end]/_llhistory[end-1]) <= eps)
        if converged
            break
        end
        # check for descent and modify step size if needed
        #Q = 0.5 * (m.P._grad' * m.P._grad) #modified step size if gradient increases
        Q = m.P._grad' * m.P._grad #l2 norm of vector
        if Q > oldQ # gradient has increased, indicating the maximum  was overshot
            λ *= 0.5  # step-halving
        else
            λ = min(2.0λ, 1.0) # de-halving
        end
        isnan(m.P._LL[1]) ?
        throw("Log-partial-likelihood is NaN: try different starting values") : true
        if abs(m.P._LL[1]) != Inf
            m.P._B .-= inv(m.P._hess) * m.P._grad .* λ # newton raphson step
            oldQ = Q
        else
            @debug "Log-partial-likelihood history: $_llhistory $(m.P._LL[1])"
            throw("Log-partial-likelihood is not finite: check model inputs")
        end
        #lastLL = m.P._LL[1]
        _update_PHParms!(m, ne, caseidxs, risksetidxs)
        push!(_llhistory, m.P._LL[1])
        verbose ? println(m.P._LL[1]) : true
    end
    if (totiter == maxiter) && (maxiter > 0)
        @warn "Algorithm did not converge after $totiter iterations: check for collinearity of predictors"
        @debug "recent log-partial-likelihood history: $(_llhistory[end-max(10,maxiter-1):end]) $(m.P._LL[1])"
    end
    if verbose && (maxiter == 0)
        @warn "maxiter = 0, model coefficients set to starting values"
    end
    m.P._LL = _llhistory
    m.fit = true
    getbasehaz && basehaz!(m)
    m.P.X = keepx ? m.P.X : nothing
    m.R = keepy ? m.R : nothing
    m
end

function fit_old!(
    m::AbstractPH;
    verbose::Bool = false,
    maxiter::Integer = 500,
    eps::Float64 = 1e-9,
    start = nothing,
    kwargs...
)
if !issubset(keys(kwargs), (:maxIter, :convTol, :tol, :gtol, :keepx, :keepy, :getbasehaz))
    throw(ArgumentError("unsupported keyword argument in: $(kwargs...)"))
end
if haskey(kwargs, :maxIter)
        Base.depwarn("'maxIter' argument is deprecated, use 'maxiter' instead", :fit!)
        maxiter = kwargs[:maxIter]
    end
    if haskey(kwargs, :convTol)
        Base.depwarn("'convTol' argument is deprecated, use `eps` instead", :fit!)
        eps = kwargs[:convTol]
    end
    if haskey(kwargs, :tol)
        Base.depwarn("`tol` argument is deprecated, use `eps` instead", :fit!)
        eps = kwargs[:tol]
    end
    if haskey(kwargs, :gtol)
        Base.depwarn("`gtol` argument is deprecated, use `eps` instead", :fit!)
        eps = kwargs[:gtol]
    end
    start = isnothing(start) ? zeros(Float64, m.P.p) : start
    banlist = [:maxIter, :convTol, :gtol, :tol]
    kwvec =  [kw for kw in kwargs if !any(kw.first .== banlist)]

    _fit_old!(m, verbose = verbose, maxiter = maxiter, eps = eps, start = start; kwvec...)
end


"""
$DOC_FIT_ABSTRACPH
"""
function fit(
    ::Type{M},
    X::Matrix{<:Real},#{<:FP},
    enter::Vector{<:Real},
    exit::Vector{<:Real},
    y::Y;
    ties = "efron",
    id::Vector{<:AbstractLSurvivalID} = [ID(i) for i in eachindex(y)],
    wts::Vector{<:Real} = similar(enter, 0),
    offset::Vector{<:Real} = similar(enter, 0),
    fitargs...,
) where {M<:AbstractPH,Y<:Union{Vector{<:Real},BitVector}}

    # Check that X and y have the same number of observations
    if size(X, 1) != size(y, 1)
        throw(DimensionMismatch("number of rows in X and y must match"))
    end

    R = LSurvivalResp(enter, exit, y, wts, id)
    survcheck(R)
    P = PHParms(X)

    m = M(R, P, ties)

    return _fit!(m; fitargs...)
end


"""
$DOC_FIT_ABSTRACPH
"""
function fit(
    ::Type{M},
    f::FormulaTerm,
    data;
    ties = "efron",
    id::AbstractVector{<:AbstractLSurvivalID} = ID.(Int[]),
    wts::AbstractVector{<:Real} = Float64[],
    offset::AbstractVector{<:Real} = Float64[],
    contrasts::AbstractDict{Symbol} = Dict{Symbol,Any}(),
    fitargs...,
) where {M<:AbstractPH}
    f, (y, X) = modelframe(f, data, contrasts, M)
    if length(id) == 0
        id = [ID(i) for i in eachindex(y)]
    end
    R = LSurvivalResp(y, wts, id)
    survcheck(R)
    P = PHParms(X[:, :])
    res = M(R, P, f, ties)
    return fit!(res; fitargs...)
end


function fit_old(
    ::Type{M},
    X::Matrix{<:Real},#{<:FP},
    enter::Vector{<:Real},
    exit::Vector{<:Real},
    y::Y;
    ties = "efron",
    id::Vector{<:AbstractLSurvivalID} = [ID(i) for i in eachindex(y)],
    wts::Vector{<:Real} = similar(enter, 0),
    offset::Vector{<:Real} = similar(enter, 0),
    fitargs...,
) where {M<:AbstractPH,Y<:Union{Vector{<:Real},BitVector}}

    # Check that X and y have the same number of observations
    if size(X, 1) != size(y, 1)
        throw(DimensionMismatch("number of rows in X and y must match"))
    end

    R = LSurvivalResp(enter, exit, y, wts, id)
    survcheck(R)
    P = PHParms(X)

    res = M(R, P, ties)

    return fit_old!(res; fitargs...)
end

function fit_old(
    ::Type{M},
    f::FormulaTerm,
    data;
    ties = "efron",
    id::AbstractVector{<:AbstractLSurvivalID} = ID.(Int[]),
    wts::AbstractVector{<:Real} = Float64[],
    offset::AbstractVector{<:Real} = Float64[],
    contrasts::AbstractDict{Symbol} = Dict{Symbol,Any}(),
    fitargs...,
) where {M<:AbstractPH}
    f, (y, X) = modelframe(f, data, contrasts, M)
    if length(id) == 0
        id = [ID(i) for i in eachindex(y)]
    end
    R = LSurvivalResp(y, wts, id)
    survcheck(R)
    P = PHParms(X[:, :])
    res = M(R, P, f, ties)
    return fit_old!(res; fitargs...)
end



function modelframe(
    f::FormulaTerm,
    data,
    contrasts::AbstractDict,
    ::Type{M},
) where {M<:Union{AbstractPH,AbstractNPSurv}}
    # closely adapted from GLM.jl
    Tables.istable(data) ||
        throw(ArgumentError("expected data in a Table, got $(typeof(data))"))
    t = Tables.columntable(data)
    msg = StatsModels.checknamesexist(f, t)
    msg != "" && throw(ArgumentError(msg))
    data, _ = StatsModels.missing_omit(t, f)
    sch = schema(f, data, contrasts)
    f = apply_schema(f, sch, M)
    f, modelcols(f, data)
end



"""
$DOC_FIT_ABSTRACPH
"""
coxph_old(X, enter, exit, y, args...; kwargs...) =
    fit_old(PHModel, X, enter, exit, y, args...; kwargs...)

coxph_old(f::FormulaTerm, data; kwargs...) = fit_old(PHModel, f, data; kwargs...)


##################################################################################################################### 
# summary functions for PHModel objects
#####################################################################################################################

# x = m.P.X
"""
Cumulative probability of an outcome by some discrete time t

i.e. for a cox model λ(t|X) = λ_0(t)exp(Xβ)
    estimate of  F(t | X=newX)
     = 1 - exp(-Λ(t | X = newX))
     = 1- exp(-∑ λ(t | X = newX)) 
     = 1- exp(-∑ λ_0(t)exp(newXβ)) 
      where λ_0(t) is an estimate of the baseline hazard 

```julia
    using LSurvival
    dat1clust= (
       id = [1,2,3,3,4,4,5,5,6,6],
       enter = [0,0,0,1,0,1,0,1,0,1],
       exit = [1,1,1,6,1,6,1,8,1,9],
       status = [1,0,0,1,0,1,0,0,0,1],
       x = [1,1,1,1,0,0,0,0,0,0]
    )
   
    # use the `id` parameter with the ID struct
    ft2 = coxph(@formula(Surv(enter, exit, status) ~ x),dat1clust, id=ID.(dat1clust.id))
    # use the `id` parameter with the ID struct
    newids = ID.([1,2,3,4,5])
    newX = [1,1,1,0,0][:,:]
    entertime = [0,0,0,0,0]
    exittime = [8,8,9,10,9]

    try 
        predict(ft2) # throws an error due to late entry in initial fit
    catch e
        println(e)
    end
    predict(ft2,newX,entertime,exittime,newids)[1] # warns about carrying forward covariate values
    preds, times = predict(ft2,newX) # no warning
    hcat(times, preds)

    # id specific cumulative hazard 

    # contrast with competing-risk methods from risk_from_coxphmodels,
    #  which don't perform as well in small samples (overall survival is identical for cheng method)
    risk_from_coxphmodels([ft2], pred_profile=[1][:,:], method="cheng")
    risk_from_coxphmodels([ft2], pred_profile=[1][:,:], method="aalen")

```

"""
function StatsBase.predict(m::M, newX::X, entertime::V, exittime::V2, newids::Vector{<:I}) where {M<:AbstractPH, X<:AbstractArray, V<:AbstractVector, V2<:AbstractVector, I<:ID}
    ch, times = cumhaz(m, newX, entertime, exittime, newids)
    1.0 .- exp.(-ch), times
end

StatsBase.predict(m::M, newX, entertime, exittime) where {M <: AbstractPH} = StatsBase.predict(m, newX, entertime, exittime, ID.(1:size(newX,1)))
StatsBase.predict(m::M, newX, exittime) where {M <: AbstractPH} = StatsBase.predict(m, newX, zeros(size(newX,1)), exittime, ID.(1:size(newX,1)))
StatsBase.predict(m::M, newX) where {M <: AbstractPH} = StatsBase.predict(m, newX, zeros(size(newX,1)), fill(m.bh[end,4], size(newX,1)), ID.(1:size(newX,1)))
StatsBase.predict(m::M) where {M <: AbstractPH} = StatsBase.predict(m, m.P.X, m.R.enter, m.R.exit, m.R.id)


# cumulative hazard at values of newX
"""
Cumulative hazard functions for sets of covariate values.

    i.e. for a cox model λ(t|X) = λ_0(t)exp(Xβ)
    estimate of  Λ(t | X = newX)
     = Λ(t | X = newX)
     = ∑ λ(t | X = newX)
     = ∑ λ_0(t)exp(newXβ)

      where λ_0(t) is an estimate of the baseline hazard 


This function does not accomodate late entry

```julia
    using LSurvival
    dt = (
       id = [1,2,3,3,4,4,5,5,6,6],
       enter = [0,0,0,1,0,3,0,3,0,3],
       exit = [1,1,1,6,1,6,1,8,1,9],
       status = [1,1,0,1,0,1,0,1,0,0],
       x = [1,1,1,1,0,0,0,0,0,0]
    )
   
    # use the `id` parameter with the ID struct
    ft2 = coxph(@formula(Surv(enter, exit, status) ~ x),dt, id=ID.(dt.id))
    ft3 = coxph(@formula(Surv(enter, exit, status) ~ x),dt)
    newids = ID.([1,2,3,4,5])
    newX = [1,1,1,0,0][:,:]
    entertime = [0,0,0,0,0]
    exittime = [8,8,9,10,9]

    try 
        cumhaz(ft2) # throws an error due to late entry in initial fit
    catch e
        println(e)
    end
    cumhaz(ft2,newX,entertime,exittime,newids) # warns about carrying forward covariate values
    cumhaz(ft2,newX) # no warning
```

"""
function cumhaz(m::M, newX::X, entertime::V, exittime::V2, newids::Vector{<:I}) where {M<:AbstractPH, X<:AbstractArray, V<:AbstractVector, V2<:AbstractVector, I<:ID}
    uids = unique(newids)
    basehaz = m.bh[:,1]
    bhtime =  m.bh[:,4]
    if (length(unique(entertime)) > 1) || (length(newids) != length(uids))
        error("cumhaz/predict functions do not accomodate late entry or person-period data structures")
    end
    if length(unique(exittime)) > 1
        @warn "cumhaz/predict functions will carry forward covariate values after observed event/censoring times"
        exittime = fill(bhtime[end], length(exittime))
    end
    lnhrs = coef(m)
    #ex = hcat(m.R.enter, m.R.exit)
    ex = hcat(entertime, exittime)
    ntimes = size(bhtime,1)
    nunits = length(uids)
    hazmat = zeros(ntimes, nunits)
    for i in 1:length(uids)
        idv = values(uids)[i]
        fidx = findall(values(newids) .== idv)
        for fid in fidx
            bhidx = findall(ex[fid,1] .< bhtime .<= ex[fid,2])
            hazmat[bhidx,i] = basehaz[bhidx] .* exp.(newX[fid:fid,:] * lnhrs)
        end
    end    
    cumsum(hazmat, dims=1), bhtime
end

cumhaz(m::M, newX, entertime, exittime) where {M <: AbstractPH} = cumhaz(m, newX, entertime, exittime, ID.(1:size(newX,1)))
cumhaz(m::M, newX, exittime) where {M <: AbstractPH} = cumhaz(m, newX, zeros(size(newX,1)), exittime, ID.(1:size(newX,1)))
cumhaz(m::M, newX) where {M <: AbstractPH} = cumhaz(m, newX, zeros(size(newX,1)), fill(m.bh[end,4], size(newX,1)), ID.(1:size(newX,1)))
cumhaz(m::M) where {M <: AbstractPH} = cumhaz(m, m.P.X, m.R.enter, m.R.exit, m.R.id)


formula(x::M) where {M<:AbstractPH} = x.formula

StatsBase.coefnames(x::M) where {M<:AbstractPH} =
    x.formula === nothing ? ["β$i" for i = 1:length(coef(x))] : coefnames(formula(x).rhs)

function StatsBase.coef(m::M) where {M<:AbstractPH}
    mwarn(m)
    m.P._B
end

# quantile function for standard normal

#function StatsBase.coeftable(m::M; level::Float64 = 0.95) where {M<:AbstractPH}
function coeftable(m::M; level::Float64 = 0.95) where {M<:AbstractPH}
        mwarn(m)
    β = coef(m)
    std_err = stderror(m)
    #zcrit = quantile.(Normal(), [(1 - level) / 2, 1 - (1 - level) / 2])
    zcrit = qstdnorm.([(1 - level) / 2, 1 - (1 - level) / 2])
    lci = β .+ zcrit[1] * std_err
    uci = β .+ zcrit[2] * std_err
    z = β ./ std_err
    pval = calcp.(z)
    op = hcat(β, std_err, lci, uci, z, pval)
    head = ["ln(HR)", "StdErr", "LCI", "UCI", "Z", "P(>|Z|)"]
    pcol = 6
    zcol = 5
    if !isnothing(m.RL)
        std_err_rob = stderror(m, type = "robust")
        z = β ./ std_err_rob
        pval = calcp.(z)
        lci = β .+ zcrit[1] * std_err_rob
        uci = β .+ zcrit[2] * std_err_rob
        op = hcat(β, std_err, std_err_rob, lci, uci, z, pval)
        pcol += 1
        zcol += 1
        head = ["ln(HR)", "StdErr", "RobustSE", "LCI", "UCI", "Z", "P(>|Z|)"]
    end
    #rown = ["b$i" for i = 1:size(op)[1]]
    rown = coefnames(m)
    rown = typeof(rown) <: AbstractVector ? rown : [rown]
    CoefTable(op, head, rown, pcol, zcol)
end



"""
$DOC_CONFINT
"""
#function StatsBase.confint(m::M; level::Float64 = 0.95, kwargs...) where {M<:AbstractPH}
function confint(m::M; level::Float64 = 0.95, kwargs...) where {M<:AbstractPH}
        mwarn(m)
    beta = coef(m)
    std_err = stderror(m; kwargs...) # can have type="robust"
    z = beta ./ std_err
    #zcrit = quantile.(Distributions.Normal(), [(1 - level) / 2, 1 - (1 - level) / 2])
    zcrit = qstdnorm.([(1 - level) / 2, 1 - (1 - level) / 2])
    lci = beta .+ zcrit[1] * std_err
    uci = beta .+ zcrit[2] * std_err
    hcat(lci, uci)
end

function StatsBase.fitted(m::M) where {M<:AbstractPH}
    mwarn(m)
    D = modelmatrix(m)
    D * coef(m)
end

function StatsBase.isfitted(m::M) where {M<:AbstractPH}
    m.fit
end

function StatsBase.deviance(m::M) where {M<:AbstractPH}
    mwarn(m)
    -2 * loglikelihood(m)
end

function StatsBase.aic(m::M) where {M<:AbstractPH}
    deviance(m) + 2 * dof(m)
end

function StatsBase.aicc(m::M) where {M<:AbstractPH}
    df = dof(m)
    aic(m) + 2 * df * (df - 1) / (dof_residual(m) - 1)
end

function StatsBase.bic(m::M) where {M<:AbstractPH}
    deviance(m) + dof(m) * log(nobs(m))
end


function StatsBase.nulldeviance(m::M) where {M<:AbstractPH}
    mwarn(m)
    -2 * nullloglikelihood(m)
end

function StatsBase.dof(m::M) where {M<:AbstractPH}
    mwarn(m)
    m.P.p
end

function StatsBase.dof_residual(m::M) where {M<:AbstractPH}
    mwarn(m)
    nobs(m) - dof(m)
end


function StatsBase.nobs(m::M) where {M<:AbstractPH}
    mwarn(m)
    length(unique(m.R.id))
end

"""
Maximum log partial likelihood for a fitted `AbstractPH` model
Efron or Breslow (depending on the `ties`` parameter)
"""
function StatsBase.loglikelihood(m::M) where {M<:AbstractPH}
    mwarn(m)
    m.P._LL[end]
end
logpartiallikelihood(m::M) where {M<:AbstractPH} = loglikelihood(m)

function StatsBase.modelmatrix(m::M) where {M<:AbstractPH}
    mwarn(m)
    m.P.X
end

"""
Null log-partial likelihood for a fitted `AbstractPH` model
Efron or Breslow (depending on the `ties`` parameter)

Note: this is just the log partial likelihood at the initial values of the model, which default to 0. If initial values are non-null, then this function no longer validly returns the null log-partial likelihood.
"""
function StatsBase.nullloglikelihood(m::M) where {M<:AbstractPH}
    mwarn(m)
    m.P._LL[1]
end
nulllogpartiallikelihood(m::M) where {M<:AbstractPH} = nullloglikelihood(m)

function StatsBase.model_response(m::M) where {M<:AbstractPH}
    mwarn(m)
    m.R
end

StatsBase.response(m::M) where {M<:AbstractPH} = StatsBase.model_response(m)

function StatsBase.score(m::M) where {M<:AbstractPH}
    mwarn(m)
    m.P._grad
end

function StatsBase.stderror(m::M; kwargs...) where {M<:AbstractPH}
    mwarn(m)
    sqrt.(diag(vcov(m; kwargs...)))
end

"""
$DOC_VCOV
"""
function StatsBase.vcov(
    m::M;
    type::Union{String,Nothing} = nothing,
    seed = nothing,
    iter = 200,
) where {M<:AbstractPH}
    mwarn(m)
    if type == "robust"
        res = robust_vcov(m)
    elseif type == "jackknife"
        res = jackknife_vcov(m)
    elseif type == "bootstrap"
        res = bootstrap_vcov(m, iter, seed = seed)
    else
        res = -inv(m.P._hess)
        if any(eigen(res).values .< 0.0)
            @warn(
                "Covariance matrix is not positive semi-definite, model likely not converged"
            )
            if any(diag(res) .< 0.0)
                res = zeros(size(m.P._hess))
            end
        end
    end
    res
end

function StatsBase.weights(m::M) where {M<:AbstractPH}
    mwarn(m)
    m.R.wts
end


function show(io::IO, m::M; level::Float64 = 0.95) where {M<:AbstractPH}
    if !m.fit
        println(io, "Model not yet fitted")
        return nothing
    end
    ll = loglikelihood(m)
    llnull = nullloglikelihood(m)
    chi2 = 2 * (ll - llnull)
    coeftab = coeftable(m, level = level)
    df = length(coeftab.rownms)
    #lrtp = 1 - cdf(Distributions.Chisq(df), chi2)
    #lrtp = 1 - cdf(Chisq(df), chi2)
    lrtp = 1 - cdfchisq(df, chi2)
    iob = IOBuffer()
    #println(iob, coeftab)
    show(iob, "text/plain", coeftab)
    println(iob, "")
    str = """Maximum partial likelihood estimates (alpha=$(@sprintf("%.2g", 1-level))):\n"""
    str *= String(take!(iob))
    str *= "Partial log-likelihood (null): $(@sprintf("%8g", llnull))\n"
    str *= "Partial log-likelihood (fitted): $(@sprintf("%8g", ll))\n"
    str *= "LRT p-value (χ²=$(round(chi2, digits=2)), df=$df): $(@sprintf("%.5g", lrtp))\n"
    str *= "Newton-Raphson iterations: $(length(m.P._LL)-1)"
    println(io, str)
end

show(m::M; kwargs...) where {M<:AbstractPH} = show(stdout, m; kwargs...)

##################################################################################################################### 
# helper functions
####################################################################################################################

function mwarn(m)
    if !isfitted(m)
        @warn "Model not yet fitted"
    end
end

function _coxrisk!(p::P) where {P<:PHParms}
    map!(z -> exp(z), p._r, p.X * p._B)
    #p._r .= exp.(p.X * p._B)
    nothing
end


##################################################################################################################### 
# partial likelihood/gradient/hessian functions for tied events
####################################################################################################################

"""
$DOC_LGH_BRESLOW
"""
function lgh_breslow!(m::M, j, caseidx, risksetidx) where {M<:AbstractPH}
    Xcases = view(m.P.X, caseidx, :)
    Xriskset = view(m.P.X, risksetidx, :)
    _rcases = view(m.P._r, caseidx)
    _rriskset = view(m.P._r, risksetidx)
    _wtcases = view(m.R.wts, caseidx)
    _wtriskset = view(m.R.wts, risksetidx)

    rw = _rriskset .* _wtriskset
    sw = sum(_wtcases)
    _den = sum(rw)
    if !isnothing(m.P._LL)
        #m.P._LL .+= sum(_wtcases .* log.(_rcases)) .- log(_den) * sw
        n = length(_wtcases)
        m.P._LL[1] -= log(_den) * sw
        for i = 1:n
            m.P._LL[1] += _wtcases[i] * log(_rcases[i])
        end
    end
    #
    if !isnothing(m.P._grad)
        numg = Xriskset' * rw
        xbar = numg / _den # risk-score-weighted average of X columns among risk set
        m.P._grad .+= (Xcases .- xbar')' * _wtcases
        #
    end
    if !isnothing(m.P._hess)
        numgg = (Xriskset' * Diagonal(rw) * Xriskset)
        xxbar = numgg / _den
        m.P._hess .+= -(xxbar - xbar * xbar') * sw
    end
    nothing
end

function efron_weights(m)
    [(l - 1) / m for l = 1:m]
end

"""
$DOC_LGH_EFRON
"""
function lgh_efron!(m::M, j, caseidx, risksetidx) where {M<:AbstractPH}
    nties = length(caseidx)
    Xcases = view(m.P.X, caseidx, :)
    Xriskset = view(m.P.X, risksetidx, :)
    _rcases = view(m.P._r, caseidx)
    _rriskset = view(m.P._r, risksetidx)
    _wtcases = view(m.R.wts, caseidx)
    _wtriskset = view(m.R.wts, risksetidx)

    sw = sum(_wtcases)
    aw = sw / nties

    effwts = efron_weights(nties)
    WR = _wtriskset .* _rriskset
    WC = _wtcases .* _rcases
    deni = sum(WR)
    denc = sum(WC)
    dens = [deni - denc * ew for ew in effwts]
    if !isnothing(m.P._LL)
        m.P._LL .+=
            sum(_wtcases .* log.(_rcases)) .- sum(log.(dens)) * 1 / nties * sum(_wtcases)
    end
    if !isnothing(m.P._grad)
        numg = Xriskset' * (WR)
        XtW = Xcases' * WC
        numgs = [numg .- ew * XtW for ew in effwts]
        xbars = numgs ./ dens # risk-score-weighted average of X columns among risk set
        m.P._grad .+= Xcases' * _wtcases
        m.P._grad .-= sum(xbars) * aw
    end
    if !isnothing(m.P._hess)
        numgg = Xriskset' * Diagonal(WR) * Xriskset
        XtWX = Xcases' * Diagonal(WC) * Xcases
        numggs = [numgg .- ew .* XtWX for ew in effwts]
        xxbars = numggs ./ dens
        for i = 1:nties
            m.P._hess .-= (xxbars[i] - xbars[i] * xbars[i]') * aw
        end
    end
    nothing
end


"""
$DOC_LGH
"""
#function lgh!(lowermethod3, _den, _LL, _grad, _hess, j, p, X, _r, _wt, caseidx, risksetidx)
function lgh!(m::M, j, caseidx, risksetidx) where {M<:AbstractPH}
    if m.ties == "efron"
        lgh_efron!(m, j, caseidx, risksetidx)
    elseif m.ties == "breslow"
        lgh_breslow!(m, j, caseidx, risksetidx)
    end
end


function _initializeobjective!(P::PHParms)
    fill!(P._LL, 0.0)
    fill!(P._grad, 0.0)
    fill!(P._hess, 0.0)
end

"""
$DOC__UPDATE_PHPARMS
_update_PHParms!(m, risksetidxs, caseidxs, ne, den)
"""
function _update_PHParms!(
    m::M,
    # big indexes
    ne::I,
    caseidxs::Vector{Vector{T}},
    risksetidxs::Vector{Vector{T}},
) where {M<:AbstractPH,I<:Int,T<:Int}
    _coxrisk!(m.P) # updates all elements of _r as exp(X*_B)
    _initializeobjective!(m.P)
    @inbounds @simd for j = 1:ne
        lgh!(m, j, caseidxs[j], risksetidxs[j])
    end # j
    m.P._LL
end #function _update_PHParms!


##################################################################################################################### 
# baseline
#####################################################################################################################

function basehaz!(m::M) where {M<:PHModel}
    ne = length(m.R.eventtimes)
    risksetidxs, caseidxs =
        Array{Array{Int,1},1}(undef, ne), Array{Array{Int,1},1}(undef, ne)
    #    
    den, _sumwtriskset, _sumwtcase, _sumuwtriskset, _sumuwtcase = zeros(Float64, ne),
    zeros(Float64, ne),
    zeros(Float64, ne),
    zeros(Float64, ne),
    zeros(Float64, ne)
    @inbounds @simd for j = 1:ne
        _outj = m.R.eventtimes[j]
        risksetidx = findall((m.R.enter .< _outj) .&& (m.R.exit .>= _outj))
        caseidx =
            findall((m.R.y .> 0) .&& isapprox.(m.R.exit, _outj) .&& (m.R.enter .< _outj))
        nties = length(caseidx)
        denj!(den, m.P._r, m.R.wts, m.ties, caseidx, risksetidx, nties, j)
        _sumwtriskset[j] = sum(m.R.wts[risksetidx])
        _sumwtcase[j] = sum(m.R.wts[caseidx])
        _sumuwtriskset[j] = length(risksetidx)
        _sumuwtcase[j] = length(caseidx)
    end
    # baseline hazard (increment of cum hazard), risk set size, numer of cases, time, repeated columns [2]
    if m.ties == "breslow"
        m.bh =
            [_sumwtcase ./ den _sumwtriskset _sumwtcase m.R.eventtimes _sumuwtriskset _sumuwtcase]
    elseif m.ties == "efron"
        m.bh =
            [1.0 ./ den _sumwtriskset _sumwtcase m.R.eventtimes _sumuwtriskset _sumuwtcase]
    end
end

function denj!(den, _r, wts, method, caseidx, risksetidx, nties, j)
    _rcases = view(_r, caseidx)
    _rriskset = view(_r, risksetidx)
    _wtcases = view(wts, caseidx)
    _wtriskset = view(wts, risksetidx)
    deni = sum(_wtriskset .* _rriskset)
    if method == "breslow"
        den[j] = deni
    elseif method == "efron"
        effwts = efron_weights(nties)
        sw = sum(_wtcases)
        aw = sw / nties
        denc = sum(_wtcases .* _rcases)
        dens = [deni - denc * ew for ew in effwts]
        den[j] = 1.0 ./ sum(aw ./ dens) # using Efron estimator
    end
end



##################################################################################################################### 
# fitting functions for PHSurv objects
#####################################################################################################################

function _fit!(
    m::M;
    coef_vectors = nothing,
    pred_profile = nothing,
    method = "cheng-fine-wei",
) where {M<:PHSurv}
    hr = ones(Float64, length(m.eventtypes))
    ch::Float64 = 0.0
    surv_previous::Float64 = 1.0
    if (isnothing(coef_vectors))
        coef_vectors = [coef(fit) for fit in m.fitlist]
    end
    if (!isnothing(coef_vectors) && !isnothing(pred_profile))
        @inbounds for (j, d) in enumerate(m.eventtypes)
            # hazard ratio for a predictor profile relative to unspecified baseline hazard at the referent levels of the predictors
            hr[j] = exp(dot(pred_profile, coef_vectors[j]))
        end
    end
    lci = zeros(length(m.eventtypes))
    @inbounds for i in eachindex(m.basehaz)
        @inbounds for (j, d) in enumerate(m.eventtypes)
            if m.event[i] == d
                m.basehaz[i] *= hr[j]                        # baseline hazard times hazard ratio
                if lowercase(method[1:3]) == "aal"
                    m.risk[i, j] = lci[j] + surv_previous * m.basehaz[i]  # F(t) = int_0^t f(t) = int_0^t S(t) * h(t)
                elseif lowercase(method[1:3]) == "che"
                    m.risk[i, j] = lci[j] + surv_previous * (1-exp(-m.basehaz[i]))  # F(t) = int_0^t f(t) = int_0^t S(t) * [F(t)-F(t-)]
                end
            else
                m.risk[i, j] = lci[j]
            end
        end
        if lowercase(method[1:3]) == "aal"
            ## aalen-johansen: increment the survival curve with a kaplan-meier jump
            m.surv[i] = surv_previous - surv_previous * m.basehaz[i]
        elseif lowercase(method[1:3]) == "che"
            #Cheng, Fine and Wei: calculate the survival curve by exponentiating the cumulative hazard (basehaz = basehaz*hr from a previous step)
            ch += m.basehaz[i]
            m.surv[i] = exp(-ch)
        else
            throw(
                "method $method not recognized (use 'aalen-johansen' or 'cheng-fine-wei')",
            )
        end
        surv_previous = m.surv[i]
        lci = m.risk[i, :]
    end
    m.fit = true
    m
end

"""
$DOC_FIT_PHSURV   
"""
function fit(::Type{M}, fitlist::Vector{T}, ;  fitargs...) where {M<:PHSurv,T<:PHModel}
    res = M(fitlist)
    return fit!(res; fitargs...)
end

# fits with multiple covariate profiles
function fit(::Type{M}, fitlist::Vector{T}, pred_profiles::Matrix; fitargs...) where {M<:PHSurv,T<:PHModel}
    if size(pred_profiles,1)<1
        throw("pred_profiles must be specified")
    end
    if haskey(fitargs, :pred_profile)
        @warn "pred_profile argument not allowed when `pred_profiles` is used. Deleting keyword and continuing."
        kwargs = [fitargs...]
        ifitargs = [a for a in kwargs if a.first != :pred_profile]      
    else
        ifitargs=[fitargs...]
    end
    resall = [fit(M, fitlist, pred_profile=pred_profiles[i,:]; ifitargs...) for i in 1:size(pred_profiles,1)]
    return resall
end


"""
$DOC_FIT_PHSURV
"""
risk_from_coxphmodels(fitlist::Vector{T}, args...; kwargs...) where {T<:PHModel} =
    fit(PHSurv, fitlist, args...; kwargs...)


##################################################################################################################### 
# summary functions for PHSurv objects
#####################################################################################################################


function Base.show(io::IO, m::M; maxrows = 20) where {M<:PHSurv}
    if !m.fit
        println("Survival not yet calculated (use fit function)")
        return ""
    end
    types = m.eventtypes
    ev = ["# events (j=$jidx)" for (jidx, j) in enumerate(types)]
    rr = ["risk (j=$jidx)" for (jidx, j) in enumerate(types)]

    resmat = hcat(m.times, m.surv, m.event, m.basehaz, m.risk)
    head = ["time", "survival", "event type", "cause-specific hazard", rr...]
    nr = size(resmat)[1]
    rown = ["$i" for i = 1:nr]

    op = CoefTable(resmat, head, rown)
    iob = IOBuffer()
    if nr < maxrows
        #println(iob, op)
        show(iob, "text/plain", op)
    else
        len = floor(Int, maxrows / 2)
        op1, op2 = deepcopy(op), deepcopy(op)
        op1.rownms = op1.rownms[1:len]
        op1.cols = [c[1:len] for c in op1.cols]
        op2.rownms = op2.rownms[(end-len+1):end]
        op2.cols = [c[(end-len+1):end] for c in op2.cols]
        #println(iob, op1)
        show(iob, "text/plain", op1)
        println(iob, "\n...")
        #println(iob, op2)
        show(iob, "text/plain", op2)
    end
    println(iob, "")
    str = """\nCox-model based survival, risk, baseline cause-specific hazard\n"""
    str *= String(take!(iob))
    for (jidx, j) in enumerate(types)
        str *= "Number of events (j=$j): $(@sprintf("%8g", sum(m.event .== m.eventtypes[jidx])))\n"
    end
    str *= "Number of unique event times: $(@sprintf("%8g", length(m.times)))"
    println(io, str)
end

Base.show(m::M; kwargs...) where {M<:PHSurv} = Base.show(stdout, m; kwargs...)



##################################################################################################################### 
# Test implementations
#####################################################################################################################


"Observation orderings for the backward sweep: 2n Ints, built once per fit."
struct SweepIndex
    exit_order::Vector{Int}   # observations sorted by exit time, descending
    enter_order::Vector{Int}  # observations sorted by entry time, descending
end
SweepIndex(R::LSurvivalResp) =
    SweepIndex(sortperm(R.exit, rev = true), sortperm(R.enter, rev = true))

"Work buffers reused across Newton-Raphson iterations (O(n + p^2))."
struct SweepWork
    η::Vector{Float64}   # centered linear predictor (X .- μ')β
    rc::Vector{Float64}  # exp(η): centered risk score, internal only
    xi::Vector{Float64}  # centered covariate row
    μ::Vector{Float64}   # column means of X (centering for numerical stability)
    S1::Vector{Float64}
    S2::Matrix{Float64}
    C1::Vector{Float64}
    C2::Matrix{Float64}
    sumwx::Vector{Float64}
end
function SweepWork(P::PHParms)
    n, p = size(P.X)
    μ = vec(sum(P.X, dims = 1)) ./ n
    SweepWork(zeros(n), zeros(n), zeros(p), μ, zeros(p), zeros(p, p), zeros(p),
        zeros(p, p), zeros(p))
end

##########################################################################
# Array-level kernels (function barriers; called only from the PHModel API)
##########################################################################

# S[a,b] += α x[a] x[b], upper triangle only
@inline function rank1_upper!(S::Matrix{Float64}, α::Float64, x::Vector{Float64})
    p = length(x)
    @inbounds for b = 1:p
        αxb = α * x[b]
        @simd for a = 1:b
            S[a, b] += αxb * x[a]
        end
    end
    S
end

@inline function load_centered_row!(xi, X, i, μ)
    @inbounds for k in eachindex(xi)
        xi[k] = X[i, k] - μ[k]
    end
    xi
end

#=
Log partial likelihood, gradient, Hessian in one backward pass over event times.
  risk set at t:  { i : enter_i < t <= exit_i }     (kept from original)
  cases at t:     { i : y_i > 0 && exit_i == t }    (now relies on exact match)
=#
function _sweep_lgh!(grad, hess, X, β, wts, enter, exit, y, eventtimes,
    idx::SweepIndex, ws::SweepWork, efron::Bool)
    n, p = size(X)
    η, rc, xi, μ = ws.η, ws.rc, ws.xi, ws.μ
    S1, S2, C1, C2, sumwx = ws.S1, ws.S2, ws.C1, ws.C2, ws.sumwx
    # centered linear predictor: (X .- μ')β = Xβ - μ'β. The constant cancels
    # exactly in LL, gradient and Hessian, but keeps exp() well scaled.
    mul!(η, X, β)
    c = dot(μ, β)
    @inbounds for i = 1:n
        η[i] -= c
        rc[i] = exp(η[i])
    end
    fill!(grad, 0.0); fill!(hess, 0.0); fill!(S1, 0.0); fill!(S2, 0.0)
    S0 = 0.0
    nrisk = 0
    LL = 0.0
    eo, no = idx.exit_order, idx.enter_order
    pe = 1
    pn = 1
    @inbounds for j = length(eventtimes):-1:1
        t = eventtimes[j]
        C0 = 0.0; sw = 0.0; swη = 0.0; d = 0
        fill!(C1, 0.0); fill!(C2, 0.0); fill!(sumwx, 0.0)
        # add everyone with exit >= t (they join the risk set going backwards in time)
        while pe <= n && exit[eo[pe]] >= t
            i = eo[pe]; pe += 1
            wi = Float64(wts[i])
            wr = wi * rc[i]
            load_centered_row!(xi, X, i, μ)
            S0 += wr
            nrisk += 1
            axpy!(wr, xi, S1)
            rank1_upper!(S2, wr, xi)
            if y[i] > 0 && exit[i] == t
                d += 1
                C0 += wr
                sw += wi
                swη += wi * η[i]
                axpy!(wr, xi, C1)
                rank1_upper!(C2, wr, xi)
                axpy!(wi, xi, sumwx)
            end
        end
        # remove everyone with enter >= t (late entry: not yet at risk at t)
        while pn <= n && enter[no[pn]] >= t
            i = no[pn]; pn += 1
            wr = Float64(wts[i]) * rc[i]
            load_centered_row!(xi, X, i, μ)
            S0 -= wr
            nrisk -= 1
            axpy!(-wr, xi, S1)
            rank1_upper!(S2, -wr, xi)
        end
        if nrisk == 0   # empty risk set: wipe accumulated round-off
            S0 = 0.0; fill!(S1, 0.0); fill!(S2, 0.0)
        end
        d == 0 && continue
        LL += swη
        # Efron: den_l = S0 - ew_l C0, ew_l = (l-1)/d, aw = sw/d. The sum over l of
        # (S2 - ew C2)/den - (S1 - ew C1)(S1 - ew C1)'/den^2 collapses to five scalars.
        if efron && d > 1
            aw = sw / d
            s1 = 0.0; s2 = 0.0; t0 = 0.0; t1 = 0.0; t2 = 0.0
            for l = 1:d
                ew = (l - 1) / d
                den = S0 - ew * C0
                LL -= aw * log(den)
                iv = 1.0 / den
                iv2 = iv * iv
                s1 += iv; s2 += ew * iv
                t0 += iv2; t1 += ew * iv2; t2 += ew * ew * iv2
            end
        else  # Breslow (or Efron with a single case)
            aw = sw
            LL -= sw * log(S0)
            s1 = 1.0 / S0; s2 = 0.0; t0 = s1 * s1; t1 = 0.0; t2 = 0.0
        end
        for a = 1:p
            grad[a] += sumwx[a] - aw * (s1 * S1[a] - s2 * C1[a])
        end
        for b = 1:p, a = 1:b
            hess[a, b] -= aw * (s1 * S2[a, b] - s2 * C2[a, b] -
                           (t0 * S1[a] * S1[b] - t1 * (S1[a] * C1[b] + C1[a] * S1[b]) +
                            t2 * C1[a] * C1[b]))
        end
    end
    for b = 1:p, a = 1:(b-1)
        hess[b, a] = hess[a, b]
    end
    LL, c
end

# Baseline hazard: O(n + ne), uses the uncentered risk r = exp(Xβ) (same scale as m.bh)
function _sweep_basehaz(r, wts, enter, exit, y, eventtimes, idx::SweepIndex, efron::Bool)
    n = length(r)
    ne = length(eventtimes)
    bh = zeros(ne, 6)
    S0 = 0.0; W0 = 0.0; nrisk = 0
    eo, no = idx.exit_order, idx.enter_order
    pe = 1; pn = 1
    @inbounds for j = ne:-1:1
        t = eventtimes[j]
        C0 = 0.0; sw = 0.0; d = 0
        while pe <= n && exit[eo[pe]] >= t
            i = eo[pe]; pe += 1
            wi = Float64(wts[i])
            S0 += wi * r[i]; W0 += wi; nrisk += 1
            if y[i] > 0 && exit[i] == t
                d += 1; C0 += wi * r[i]; sw += wi
            end
        end
        while pn <= n && enter[no[pn]] >= t
            i = no[pn]; pn += 1
            wi = Float64(wts[i])
            S0 -= wi * r[i]; W0 -= wi; nrisk -= 1
        end
        if nrisk == 0
            S0 = 0.0; W0 = 0.0
        end
        if efron && d > 1
            aw = sw / d
            haz = 0.0
            for l = 1:d
                haz += aw / (S0 - (l - 1) / d * C0)
            end
        else
            haz = sw / S0
        end
        # same columns as LSurvival: hazard increment, Σw risk set, Σw cases, time, n risk set, n cases
        bh[j, 1] = haz; bh[j, 2] = W0; bh[j, 3] = sw
        bh[j, 4] = t;   bh[j, 5] = nrisk; bh[j, 6] = d
    end
    bh
end

# x̄(t_j) at each event time (uncentered scale), O((n + ne) p) time, O(ne p) memory
function _sweep_xbar(X, r, wts, enter, exit, eventtimes, idx::SweepIndex)
    n, p = size(X)
    μ = vec(sum(X, dims = 1)) ./ n
    ne = length(eventtimes)
    xbar = zeros(ne, p)
    S0 = 0.0; S1 = zeros(p); xi = zeros(p); nrisk = 0
    eo, no = idx.exit_order, idx.enter_order
    pe = 1; pn = 1
    @inbounds for j = ne:-1:1
        t = eventtimes[j]
        while pe <= n && exit[eo[pe]] >= t
            i = eo[pe]; pe += 1
            wr = wts[i] * r[i]
            load_centered_row!(xi, X, i, μ)
            S0 += wr; axpy!(wr, xi, S1); nrisk += 1
        end
        while pn <= n && enter[no[pn]] >= t
            i = no[pn]; pn += 1
            wr = wts[i] * r[i]
            load_centered_row!(xi, X, i, μ)
            S0 -= wr; axpy!(-wr, xi, S1); nrisk -= 1
        end
        nrisk == 0 && (S0 = 0.0; fill!(S1, 0.0))
        for k = 1:p
            xbar[j, k] = S1[k] / S0 + μ[k]
        end
    end
    xbar
end

#=
Breslow score residuals without n × ne matrices:
  U_i = δ_i (x_i - x̄(t_i)) - r_i Σ_{t_j ∈ (enter_i, exit_i]} (x_i - x̄(t_j)) dΛ0(t_j)
      = δ_i (x_i - x̄(t_i)) - r_i [x_i ΔH_i - ΔG_i],  H = cumsum(dΛ0), G = cumsum(x̄ dΛ0)
=#
function _score_resid_breslow(X, r, y, enter, exit, eventtimes, dΛ, xbar)
    n, p = size(X)
    H = cumsum(dΛ)
    G = cumsum(xbar .* dΛ, dims = 1)
    U = zeros(n, p)
    @inbounds for i = 1:n
        jhi = searchsortedlast(eventtimes, exit[i])
        jlo = searchsortedlast(eventtimes, enter[i])   # times <= enter are excluded
        jhi <= jlo && continue                          # never at risk at an event time
        ΔH = H[jhi] - (jlo > 0 ? H[jlo] : 0.0)
        for k = 1:p
            ΔG = G[jhi, k] - (jlo > 0 ? G[jlo, k] : 0.0)
            U[i, k] = -r[i] * (X[i, k] * ΔH - ΔG)
            y[i] > 0 && (U[i, k] += X[i, k] - xbar[jhi, k])
        end
    end
    U
end

# cluster sums of rows in O(n p) (replaces findall(id .== i) per id: O(n * nid))
function _groupsum_rows(M::AbstractMatrix, ids::AbstractVector)
    g = Dict{eltype(ids),Int}()
    grp = Vector{Int}(undef, length(ids))
    for i in eachindex(ids)
        grp[i] = get!(g, ids[i], length(g) + 1)
    end
    D = zeros(length(g), size(M, 2))
    @inbounds for i in eachindex(ids), k in axes(M, 2)
        D[grp[i], k] += M[i, k]
    end
    D
end

##########################################################################
# PHModel-level API (mirrors LSurvival's functions of the same role)
##########################################################################

"""
    _update_PHParms_sweep!(m::PHModel, idx::SweepIndex, ws::SweepWork)

Counterpart of `LSurvival._update_PHParms!`: at the current `m.P._B`, fills
`m.P._LL[1]`, `m.P._grad`, `m.P._hess` and `m.P._r` (= exp(Xβ), uncentered).
"""
function _update_PHParms_sweep!(m::PHModel, idx::SweepIndex, ws::SweepWork)
    P, R = m.P, m.R
    LL, c = _sweep_lgh!(P._grad, P._hess, P.X, P._B, R.wts, R.enter, R.exit, R.y,
        R.eventtimes, idx, ws, m.ties == "efron")
    η = ws.η
    @inbounds for i in eachindex(η)
        P._r[i] = exp(η[i] + c)
    end
    P._LL[1] = LL
    P._LL
end

"""
    basehaz_sweep!(m::PHModel; idx = SweepIndex(m.R))

Counterpart of `basehaz!`: sets `m.bh` (same 6 columns) in O(n + ne).
"""
function basehaz_sweep!(m::PHModel; idx::SweepIndex = SweepIndex(m.R))
    R = m.R
    m.bh = _sweep_basehaz(m.P._r, R.wts, R.enter, R.exit, R.y, R.eventtimes, idx,
        m.ties == "efron")
end


"""
    coxph_sweep(X, enter, exit, y; ties, id, wts, fitargs...)
    coxph_sweep(f::FormulaTerm, data; ties, id, wts, contrasts, fitargs...)

Counterparts of `coxph`: build the PHModel exactly as `fit(PHModel, ...)` does,
then fit with `fit_sweep!`. Returns a regular `PHModel`.
"""
function coxph(X::Matrix{<:Real}, enter::Vector{<:Real}, exit::Vector{<:Real},
    y::Union{Vector{<:Real},BitVector}; ties = "efron",
    id::Vector{<:AbstractLSurvivalID} = [ID(i) for i in eachindex(y)],
    wts::Vector{<:Real} = similar(enter, 0), fitargs...)
    size(X, 1) == size(y, 1) || throw(DimensionMismatch("number of rows in X and y must match"))
    R = LSurvivalResp(enter, exit, y, wts, id)
    LSurvival.survcheck(R)
    m = PHModel(R, PHParms(X), ties)
    fit!(m; fitargs...)
end

function coxph(f::FormulaTerm, data; ties = "efron",
    id::AbstractVector{<:AbstractLSurvivalID} = ID.(Int[]),
    wts::AbstractVector{<:Real} = Float64[],
    contrasts::AbstractDict{Symbol} = Dict{Symbol,Any}(), fitargs...)
    f, (y, X) = LSurvival.modelframe(f, data, contrasts, PHModel)
    length(id) == 0 && (id = [ID(i) for i in eachindex(y)])
    R = LSurvivalResp(y, wts, id)
    LSurvival.survcheck(R)
    Xm = X isa AbstractMatrix ? X : reshape(X, :, 1)  # avoids the X[:, :] copy
    m = PHModel(R, PHParms(Xm), f, ties)
    fit!(m; fitargs...)
end

