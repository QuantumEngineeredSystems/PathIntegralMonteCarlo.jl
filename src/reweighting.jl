# Time-series streaming to caller-supplied IO, exact single-state Ferrenberg-Swendsen
# reweighting, and multi-state Bennett acceptance ratio (MBAR) estimation
# (docs/architecture/decisions/0166-timeseries-reweighting-and-mbar.md, docs/derivations.md §42).

const SERIES_MAGIC = (0x50, 0x49, 0x4d, 0x43, 0x54, 0x53, 0x45, 0x52) # "PIMCTSER"
const SERIES_VERSION = UInt32(1)
const MBAR_DEFAULT_BLOCKS = 32
const MBAR_MIN_OVERLAP = 1.0e-12

# ---------------------------------------------------------------------------------------------
# Scalar observable extraction for TimeSeries

"""
    series_value(channel, s::System) -> Float64

Evaluate a single scalar sample of `channel` on the closed configuration of `s` without
mutating any accumulator. Built-in direct scalar observables implement this directly;
user-defined observables may define a method of `PathIntegralMonteCarlo.series_value` so
they can be streamed by [`TimeSeries`](@ref). Any `Function` `f` falls back to
`Float64(f(s))`.
"""
series_value(f::Function, s::System) = Float64(f(s))
series_value(::ThermodynamicEnergy, s::System) = thermodynamic_energy(s)
series_value(::VirialEnergy, s::System) = virial_energy(s)
series_value(e::CentroidVirialEnergy, s::System) = centroid_virial_energy(e, s)
series_value(::ParticleNumber, s::System) = Float64(nparticles(s))
series_value(::Pressure, s::System) = pressure(s)
series_value(d::FreeEnergyDerivative, s::System) = action_parameter_derivative(s, d.parameter) / s.β

function series_value(w::WindingNumber, s::System)
    val, _, _, _ = observable_sample_and_derivative(w, s, Parameter.ChemicalPotential)
    return val
end

function series_ratio_value(obs, s::System)
    num, den, _, _ = observable_sample_and_derivative(obs, s, Parameter.ChemicalPotential)
    return den == 0.0 ? 0.0 : num / den
end

series_value(g::PairDistance, s::System) = series_ratio_value(g, s)
series_value(c::PermutationCycles, s::System) = series_ratio_value(c, s)
series_value(f::WindingSuperfluidFraction, s::System) = series_ratio_value(f, s)

# Channel that evaluates an observable on `s`'s configuration under a target System's Hamiltonian.
# Owns a private reseeded clone of the target System so concurrent Tempering threads never alias
# workspace buffers.
struct TargetChannel{O, S <: System}
    observable::O
    target::S
end

function series_value(tc::TargetChannel, s::System)
    copy_configuration!(tc.target, s)
    return series_value(tc.observable, tc.target)
end

# Zero-sized policy type for a TimeSeries with no log-weight targets (avoids Union fields).
struct EmptyTargets end

ntargets(::EmptyTargets) = 0
ntargets(v::Vector{<:System}) = length(v)
ntargets(t::Tuple) = length(t)

const RATIO_CHANNEL_HINT =
    "stream numerator and denominator channels separately and pass them to reweight(num, den, lw) or mbar_expectation(res, num, den, ...)"

function refuse_ratio_channel(name::String, reason::String)
    throw(ArgumentError("$name is a ratio estimator ⟨A⟩/⟨B⟩ whose $reason; $RATIO_CHANNEL_HINT"))
end

# Clone scratch buffers so a TimeSeries never aliases another observable or live Tempering rung.
prepare_channel(e::CentroidVirialEnergy) = fresh(e, ())
prepare_channel(::RotationalSuperfluidFraction) =
    refuse_ratio_channel("RotationalSuperfluidFraction", "denominator fluctuates even in Canonical")
prepare_channel(::PairDistance{<:Any, <:RatioAccumulator}) =
    refuse_ratio_channel("PairDistance", "denominator fluctuates in GrandCanonical")
prepare_channel(::PermutationCycles{<:Any, <:RatioAccumulator}) =
    refuse_ratio_channel("PermutationCycles", "denominator fluctuates in GrandCanonical")
prepare_channel(::WindingSuperfluidFraction{<:Any, <:Any, <:RatioAccumulator}) =
    refuse_ratio_channel("WindingSuperfluidFraction", "denominator fluctuates in GrandCanonical")
function prepare_channel(p::Pair{O, S}) where {O, S <: System}
    return TargetChannel(prepare_channel(p.first), reseeded(p.second, rng_seed(p.second)))
end
function prepare_channel(ch)
    if ch isa Function
        hasmethod(ch, Tuple{System}) ||
            throw(ArgumentError("function channel $(typeof(ch)) has no method accepting a System"))
    else
        hasmethod(series_value, Tuple{typeof(ch), System}) ||
            throw(ArgumentError("channel of type $(typeof(ch)) does not implement PathIntegralMonteCarlo.series_value(ch, s::System) and cannot be streamed by TimeSeries"))
    end
    return ch
end

prepare_targets(::Tuple{}) = EmptyTargets()
function prepare_targets(targets::AbstractVector{S}) where {S <: System}
    isconcretetype(S) ||
        throw(ArgumentError("target systems in a vector must share one concrete type; pass a Tuple for heterogeneous target systems"))
    return S[reseeded(o, rng_seed(o)) for o in targets]
end
prepare_target_system(o::System) = reseeded(o, rng_seed(o))
prepare_target_system(o) = throw(ArgumentError("every target in a target tuple must be a System, got $(typeof(o))"))
prepare_targets(targets::Tuple) = map(prepare_target_system, targets)
prepare_targets(t::Tempering) = [reseeded(t[i], rng_seed(t[i])) for i in eachindex(t)]
prepare_targets(x) =
    throw(ArgumentError("targets must be a Vector of Systems, a Tuple of Systems, or a Tempering ladder, got $(typeof(x))"))

function check_target_compatible(o::System, f::SystemFacts)
    o.dim == f.dim || throw(ArgumentError("target system has dim = $(o.dim), expected $(f.dim)"))
    o.M == f.M || throw(ArgumentError("target system has M = $(o.M), expected $(f.M)"))
    o.cell == f.cell || throw(ArgumentError("target system has cell = $(o.cell), expected $(f.cell)"))
    o.λ == f.λ || throw(ArgumentError("target system has λ = $(o.λ), expected $(f.λ)"))
    capacity(o) == f.capacity || throw(ArgumentError("target system has capacity = $(capacity(o)), expected $(f.capacity)"))
    fixed_particle_number(o) == f.canonical ||
        throw(ArgumentError("target system ensemble kind does not match the sampled system"))
    is_open_time(o) == f.open_time ||
        throw(ArgumentError("target system time boundary (PeriodicTime or OpenTime) does not match the sampled system"))
    return nothing
end

check_targets(::EmptyTargets, ::SystemFacts) = nothing
function check_targets(targets::Vector{<:System}, f::SystemFacts)
    for o in targets
        check_target_compatible(o, f)
    end
    return nothing
end
@generated function check_targets(targets::Tuple, f::SystemFacts)
    calls = (:(check_target_compatible(targets[$i], f)) for i in 1:fieldcount(targets))
    return :($(calls...); nothing)
end

function check_channel(tc::TargetChannel, f::SystemFacts)
    check_target_compatible(tc.target, f)
    check_channel(tc.observable, SystemFacts(tc.target))
    return nothing
end
# The time-series sample of the pair distance averages over every slice, which on an open path mixes the projected
# ground state of the middle slice with the ends.
function check_channel(g::PairDistance, f::SystemFacts)
    refuse_open_time_observable("a PairDistance channel of TimeSeries", f)
    f.canonical || refuse_ratio_channel("PairDistance", "denominator fluctuates in GrandCanonical")
    return check_observable(g, f)
end
function check_channel(c::PermutationCycles, f::SystemFacts)
    f.canonical || refuse_ratio_channel("PermutationCycles", "denominator fluctuates in GrandCanonical")
    return check_observable(c, f)
end
function check_channel(w::WindingSuperfluidFraction, f::SystemFacts)
    f.canonical || refuse_ratio_channel("WindingSuperfluidFraction", "denominator fluctuates in GrandCanonical")
    return check_observable(w, f)
end
check_channel(ch, f::SystemFacts) = check_observable(ch, f)

@generated function check_channels(channels::Tuple, f::SystemFacts)
    calls = (:(check_channel(channels[$i], f)) for i in 1:fieldcount(channels))
    return :($(calls...); nothing)
end

# ---------------------------------------------------------------------------------------------
# TimeSeries observable and binary stream IO

"""
    TimeSeries(io::IO, channels; targets = ())

Observable that streams one fixed-width little-endian binary record per closed-sector
(`Sector.Z`) sample to the caller-supplied `io`, with zero global-stream output (safe under
`juliac --trim=safe`). Read the recorded stream back with [`read_series`](@ref).

`channels` is a tuple (or named tuple) of scalar channels evaluated on each sample:
- any built-in direct scalar observable ([`ThermodynamicEnergy`](@ref), [`VirialEnergy`](@ref),
  [`CentroidVirialEnergy`](@ref), [`ParticleNumber`](@ref), [`Pressure`](@ref),
  [`WindingNumber`](@ref), [`FreeEnergyDerivative`](@ref)), and in [`Canonical`](@ref) also
  [`PairDistance`](@ref), [`PermutationCycles`](@ref), and [`WindingSuperfluidFraction`](@ref)
  (whose denominators are fixed in [`Canonical`](@ref) but fluctuate in [`GrandCanonical`](@ref);
  ratio estimators with fluctuating denominators, including [`RotationalSuperfluidFraction`](@ref),
  are refused at the boundary so users stream numerator and denominator channels separately for
  [`reweight`](@ref)`(num, den, lw)` or [`mbar_expectation`](@ref)`(res, num, den, ...)`;
  [`PairDistance`](@ref) is refused on [`OpenTime`](@ref) systems);
- a pair `obs => target::System`, which evaluates `obs` on the sampled configuration under
  `target`'s Hamiltonian (required when reweighting parameter-dependent estimators across `β`
  or model parameters, including [`ThermodynamicEnergy`](@ref), [`VirialEnergy`](@ref) under
  fourth-order actions or exact pair propagators, [`Pressure`](@ref),
  [`FreeEnergyDerivative`](@ref), [`WindingSuperfluidFraction`](@ref),
  [`WindingNumber`](@ref) when periodic images are non-negligible, and [`PairDistance`](@ref)
  under [`TakahashiImada`](@ref)/[`Chin`](@ref));
- any `Function` `f(s::System) -> Real`, or a custom type implementing
  [`PathIntegralMonteCarlo.series_value`](@ref).

`targets` optionally supplies target [`System`](@ref)s (a vector of systems of one concrete
type, a tuple of systems, or a [`Tempering`](@ref) ladder) whose exact finite-`M`
[`log_weight_ratio`](@ref PathIntegralMonteCarlo.log_weight_ratio) `ln[W_k(X) / W_source(X)]`
is appended to each record for [`reweight`](@ref) or [`mbar`](@ref). Private clones of all
target systems and scratch buffers are owned by the `TimeSeries`, so each rung of a
[`Tempering`](@ref) ladder can stream safely under [`SerialEx`](@ref) or [`ThreadedEx`](@ref).

A `TimeSeries` owns one caller-supplied `IO` handle; on [`Tempering`](@ref) it supports
[`SerialEx`](@ref) and [`ThreadedEx`](@ref) (one `TimeSeries` per rung) and is refused at the
boundary on [`Replicas`](@ref), [`MPIEx`](@ref), [`KernelEx`](@ref), [`CheckerboardEx`](@ref),
[`TemperingBatch`](@ref), [`pool!`](@ref PathIntegralMonteCarlo.pool!), [`write_state`](@ref),
and [`run_checkpointed!`](@ref).
Throws an `ArgumentError` if both `channels` and `targets` are empty.
"""
mutable struct TimeSeries{IOType <: IO, C <: Tuple, T}
    const io::IOType
    const channels::C
    const targets::T
    const buffer::Vector{Float64}
    count::Int
end

function write_series_header(io::IO, nobservables::Int, ntarget::Int)
    for b in SERIES_MAGIC
        write_scalar(io, b)
    end
    write_scalar(io, SERIES_VERSION)
    write_scalar(io, Int64(nobservables))
    write_scalar(io, Int64(ntarget))
    return nothing
end

function TimeSeries(io::IOType, channels::Tuple; targets = ()) where {IOType <: IO}
    prepared_channels = map(prepare_channel, channels)
    prepared_targets = prepare_targets(targets)
    nobs = length(prepared_channels)
    ntgt = ntargets(prepared_targets)
    nobs + ntgt >= 1 || throw(ArgumentError("TimeSeries requires at least one observable channel or target system"))
    write_series_header(io, nobs, ntgt)
    return TimeSeries{IOType, typeof(prepared_channels), typeof(prepared_targets)}(
        io, prepared_channels, prepared_targets, zeros(Float64, nobs + ntgt), 0,
    )
end

TimeSeries(io::IO, channels::NamedTuple; targets = ()) =
    TimeSeries(io, values(channels); targets)

function check_observable(ts::TimeSeries, f::SystemFacts)
    check_channels(ts.channels, f)
    check_targets(ts.targets, f)
    return nothing
end

sample_count(ts::TimeSeries) = ts.count
select_stream!(::TimeSeries, ::Int128) = nothing

# A TimeSeries owns one caller-supplied IO stream and cannot be duplicated across Replicas,
# pooled, or written into an accumulator state checkpoint.
const TIMESERIES_REPLICAS_MSG =
    "TimeSeries streams samples to a single caller-supplied IO and cannot be shared across Replicas; give each system or Tempering rung its own TimeSeries(io, ...)"
fresh(::TimeSeries, ::Tuple) = throw(ArgumentError(TIMESERIES_REPLICAS_MSG))
check_pool(::TimeSeries, ::TimeSeries) = throw(ArgumentError("TimeSeries cannot be pooled; read each stream with read_series and pass the chains to reweight or mbar"))
add_pool!(::TimeSeries, ::TimeSeries) = throw(ArgumentError("TimeSeries cannot be pooled; read each stream with read_series and pass the chains to reweight or mbar"))
load_chains!(::TimeSeries, ::TimeSeries, _) = throw(ArgumentError(TIMESERIES_REPLICAS_MSG))
store_chains!(::TimeSeries, ::TimeSeries) = throw(ArgumentError(TIMESERIES_REPLICAS_MSG))
write_obs_field(::IO, ::TimeSeries) = throw(ArgumentError("TimeSeries streams directly to its own IO and is not saved in a state checkpoint"))
read_obs_field!(::IO, ::TimeSeries) = throw(ArgumentError("TimeSeries streams directly to its own IO and is not read from a state checkpoint"))
pool_obs_field!(::IO, ::TimeSeries) = throw(ArgumentError("TimeSeries streams directly to its own IO and cannot be pooled from a state checkpoint"))
check_obs_field(::IO, ::TimeSeries) = throw(ArgumentError("TimeSeries streams directly to its own IO and cannot be pooled from a state checkpoint"))
check_checkpointable(::TimeSeries) = throw(ArgumentError("TimeSeries streams directly to its own IO and is not saved in a state checkpoint"))

check_mpi_observable(::Any) = nothing
check_mpi_observable(::Tuple{}) = nothing
check_mpi_observable(obs::Tuple) = (check_mpi_observable(first(obs)); check_mpi_observable(Base.tail(obs)))
check_mpi_observable(::TimeSeries) =
    throw(ArgumentError("TimeSeries is not supported on MPIEx because it streams to a local IO handle; on Tempering use SerialEx or ThreadedEx with one TimeSeries per rung"))

@generated function fill_channels!(ts::TimeSeries{IOType, C, T}, s::System) where {IOType, C <: Tuple, T}
    n = fieldcount(C)
    stmts = [:(buf[$i] = series_value(channels[$i], s)) for i in 1:n]
    return quote
        buf = ts.buffer
        channels = ts.channels
        # bounds: TimeSeries constructor sizes ts.buffer to fieldcount(C) + ntargets(ts.targets)
        @inbounds begin
            $(stmts...)
        end
        return nothing
    end
end

fill_targets!(::TimeSeries{<:IO, <:Tuple, EmptyTargets}, ::System) = nothing
function fill_targets!(ts::TimeSeries{<:IO, C, <:Vector{<:System}}, s::System) where {C <: Tuple}
    buf = ts.buffer
    targets = ts.targets
    offset = fieldcount(C)
    # bounds: TimeSeries constructor sizes ts.buffer to fieldcount(C) + length(ts.targets)
    @inbounds for k in eachindex(targets)
        buf[offset + k] = log_weight_ratio(s, (), targets[k], ())
    end
    return nothing
end
@generated function fill_targets!(ts::TimeSeries{<:IO, C, T}, s::System) where {C <: Tuple, T <: Tuple}
    offset = fieldcount(C)
    n = fieldcount(T)
    stmts = [:(buf[$(offset + k)] = log_weight_ratio(s, (), targets[$k], ())) for k in 1:n]
    return quote
        buf = ts.buffer
        targets = ts.targets
        # bounds: TimeSeries constructor sizes ts.buffer to fieldcount(C) + fieldcount(T)
        @inbounds begin
            $(stmts...)
        end
        return nothing
    end
end

function observe!(ts::TimeSeries, s::System)
    fill_channels!(ts, s)
    fill_targets!(ts, s)
    write_array(ts.io, ts.buffer)
    ts.count += 1
    return nothing
end

"""
    read_series(io::IO) -> (; observables::Matrix{Float64}, log_weights::Matrix{Float64})

Read a binary time series written by [`TimeSeries`](@ref) from `io` until end-of-file.

Returns a named tuple with:
- `observables::Matrix{Float64}` of size `(nobservables, nsamples)`, where row `i` is
  channel `i` and column `n` is sample `n`;
- `log_weights::Matrix{Float64}` of size `(ntargets, nsamples)`, where row `k` is the
  log-weight ratio `ln[W_k(X_n) / W_source(X_n)]` to target `k` at sample `n`.

Throws an `ArgumentError` if the magic header, version, channel counts, or trailing byte
count are invalid.
"""
function read_series(io::IO)
    for b in SERIES_MAGIC
        got = read_scalar(io, UInt8)
        got == b || throw(ArgumentError("not a PIMC time-series stream: invalid magic header"))
    end
    version = read_scalar(io, UInt32)
    version == SERIES_VERSION || throw(ArgumentError("unsupported time-series format version $version (expected $SERIES_VERSION)"))
    nobs = Int(read_scalar(io, Int64))
    ntgt = Int(read_scalar(io, Int64))
    max_cols = typemax(Int) ÷ sizeof(Float64)
    (nobs >= 0 && ntgt >= 0 && nobs <= max_cols && ntgt <= max_cols - nobs && nobs + ntgt >= 1) ||
        throw(ArgumentError("invalid channel counts in time-series header: nobservables = $nobs, ntargets = $ntgt"))
    ncols = nobs + ntgt
    raw = read(io)
    record_bytes = ncols * sizeof(Float64)
    length(raw) % record_bytes == 0 ||
        throw(ArgumentError("truncated record at end of time-series stream: $(length(raw)) bytes is not a multiple of $record_bytes"))
    nsamples = length(raw) ÷ record_bytes
    observables = Matrix{Float64}(undef, nobs, nsamples)
    log_weights = Matrix{Float64}(undef, ntgt, nsamples)
    nsamples == 0 && return (; observables, log_weights)
    vals = reinterpret(Float64, raw)
    # bounds: length(vals) == ncols * nsamples, observables is nobs × nsamples, log_weights is ntgt × nsamples
    @inbounds for s in 1:nsamples
        base = (s - 1) * ncols
        for i in 1:nobs
            observables[i, s] = ltoh(vals[base + i])
        end
        for k in 1:ntgt
            log_weights[k, s] = ltoh(vals[base + nobs + k])
        end
    end
    return (; observables, log_weights)
end

# ---------------------------------------------------------------------------------------------
# Exact single-state Ferrenberg-Swendsen reweighting (docs/derivations.md §42.2)

# Validate a log-weight vector against NaN/+Inf and update the running maximum `lmax`,
# allowing `-Inf` (zero-weight configurations such as hard-core overlaps).
function update_max_log_weight(lmax::Float64, log_weights::AbstractVector{<:Real})
    for x in log_weights
        xf = Float64(x)
        (isnan(xf) || xf == Inf) && throw(ArgumentError("log_weights must not contain NaN or +Inf, got $xf"))
        xf > lmax && (lmax = xf)
    end
    return lmax
end

function checked_max_log_weight(log_weights::AbstractVector{<:Real})
    isempty(log_weights) && throw(ArgumentError("log_weights must be non-empty"))
    lmax = update_max_log_weight(-Inf, log_weights)
    isfinite(lmax) || throw(ArgumentError("all reweighting weights vanished (every log_weight is -Inf)"))
    return lmax
end

function reweight_result(est, ew, lmax::Float64, sw::Float64, sw2::Float64)
    return (;
        est.mean,
        est.error,
        est.effective_samples,
        weight_effective_samples = sw2 > 0.0 ? (sw * sw) / sw2 : 0.0,
        log_Z_ratio = lmax + log(ew.mean),
        log_Z_error = ew.error / ew.mean,
        est.slow_excess,
        est.chains,
        est.plateau,
    )
end

function push_reweight_series!(
        acc::RatioAccumulator, observables::AbstractVector{<:Real}, log_weights::AbstractVector{<:Real}, lmax::Float64,
    )
    sw = 0.0
    sw2 = 0.0
    for (o, lw) in zip(observables, log_weights)
        lwf = Float64(lw)
        if lwf == -Inf
            push!(acc, 0.0, 0.0)
        else
            of = Float64(o)
            isfinite(of) || throw(ArgumentError("observable sample with non-zero weight must be finite, got $of"))
            w = exp(lwf - lmax)
            push!(acc, of * w, w)
            sw += w
            sw2 += w * w
        end
    end
    return sw, sw2
end

function reweight_single(observables::AbstractVector{<:Real}, log_weights::AbstractVector{<:Real})
    n = length(observables)
    n == length(log_weights) ||
        throw(ArgumentError("observables (length $n) and log_weights (length $(length(log_weights))) must have the same length"))
    n >= 2 || throw(ArgumentError("reweight needs at least two samples, got $n"))
    lmax = checked_max_log_weight(log_weights)
    acc = RatioAccumulator()
    sw, sw2 = push_reweight_series!(acc, observables, log_weights, lmax)
    return reweight_result(estimate(acc), estimate(acc.denominator), lmax, sw, sw2)
end

function reweight_chains(
        observables::AbstractVector{<:AbstractVector{<:Real}},
        log_weights::AbstractVector{<:AbstractVector{<:Real}},
    )
    nchains = length(observables)
    nchains >= 1 || throw(ArgumentError("reweight needs at least one chain"))
    nchains == length(log_weights) ||
        throw(ArgumentError("observables ($nchains chains) and log_weights ($(length(log_weights)) chains) must have the same number of chains"))
    lmax = -Inf
    total_samples = 0
    for c in 1:nchains
        n = length(observables[c])
        n == length(log_weights[c]) ||
            throw(ArgumentError("chain $c: observables (length $n) and log_weights (length $(length(log_weights[c]))) must have the same length"))
        total_samples += n
        lmax = update_max_log_weight(lmax, log_weights[c])
    end
    total_samples >= 2 || throw(ArgumentError("reweight needs at least two samples in total, got $total_samples"))
    isfinite(lmax) || throw(ArgumentError("all reweighting weights vanished (every log_weight is -Inf)"))
    pooled = RatioAccumulator()
    sw = 0.0
    sw2 = 0.0
    for c in 1:nchains
        isempty(observables[c]) && continue
        part = RatioAccumulator(; stream = c)
        cw, cw2 = push_reweight_series!(part, observables[c], log_weights[c], lmax)
        sw += cw
        sw2 += cw2
        pool!(pooled, part)
    end
    return reweight_result(estimate(pooled), estimate(pooled.denominator), lmax, sw, sw2)
end

"""
    reweight(observables, log_weights)
    reweight(numerators, denominators, log_weights)

Exact Ferrenberg-Swendsen single-state reweighting of recorded observable samples
`O_1, ..., O_n` under log-weight ratios `Δℓ_k = ln[W'(X_k) / W(X_k)]` (docs/derivations.md §42.2):

    ⟨O⟩' = (Σ_k O_k exp(Δℓ_k - ℓ_max)) / (Σ_k exp(Δℓ_k - ℓ_max)),

with `ℓ_max = max_k Δℓ_k` for log-sum-exp stability. Works identically for shifts in chemical
potential (`Δℓ_k = β (μ' - μ) N_k`), inverse temperature `β`, or external/interaction
parameters `θ` (recorded via [`log_weight_ratio`](@ref PathIntegralMonteCarlo.log_weight_ratio)
or [`TimeSeries`](@ref)). Configurations with `Δℓ_k == -Inf` receive zero weight cleanly.

Autocorrelation-corrected standard errors and diagnostics are computed by feeding the
weighted series `(O_k w_k, w_k)` into [`RatioAccumulator`](@ref PathIntegralMonteCarlo.RatioAccumulator),
which accounts for both weight inequality and Markov-chain blocking. The three-argument form
reweights a ratio observable `⟨A⟩' / ⟨B⟩' = (Σ_k A_k w_k) / (Σ_k B_k w_k)`. Passing vectors
of chains `reweight(O_chains, lw_chains)` pools independent chains with a common shift `ℓ_max`
and distinct stream labels.

Returns `(; mean, error, effective_samples, weight_effective_samples, log_Z_ratio, log_Z_error,
slow_excess, chains, plateau)`, where `weight_effective_samples = (Σ w_k)² / (Σ w_k²)` is the
Kish weight effective sample size and `log_Z_ratio = ℓ_max + ln(Σ w_k / n)` estimates
`ln(Z' / Z)`. Throws an `ArgumentError` if lengths differ, fewer than two samples are given,
any log-weight is `NaN`/`+Inf`, all weights vanish, or an observable with non-zero weight is
non-finite.
"""
function reweight(observables::AbstractVector, log_weights::AbstractVector)
    isempty(observables) && throw(ArgumentError("reweight needs at least two samples, got 0"))
    if eltype(observables) <: Real && eltype(log_weights) <: Real
        return reweight_single(observables, log_weights)
    elseif eltype(observables) <: AbstractVector{<:Real} && eltype(log_weights) <: AbstractVector{<:Real}
        return reweight_chains(observables, log_weights)
    end
    throw(
        ArgumentError(
            "reweight expects vectors of Reals or vectors of Real chains, got $(typeof(observables)) and $(typeof(log_weights))",
        ),
    )
end

function reweight(
        numerators::AbstractVector{<:Real}, denominators::AbstractVector{<:Real}, log_weights::AbstractVector{<:Real},
    )
    n = length(numerators)
    n == length(denominators) && n == length(log_weights) ||
        throw(ArgumentError("numerators, denominators, and log_weights must have the same length"))
    n >= 2 || throw(ArgumentError("reweight needs at least two samples, got $n"))
    lmax = checked_max_log_weight(log_weights)
    acc = RatioAccumulator()
    wacc = BinningAccumulator()
    sw = 0.0
    sw2 = 0.0
    for (a, b, lw) in zip(numerators, denominators, log_weights)
        lwf = Float64(lw)
        if lwf == -Inf
            push!(acc, 0.0, 0.0)
            push!(wacc, 0.0)
        else
            af, bf = Float64(a), Float64(b)
            (isfinite(af) && isfinite(bf)) ||
                throw(ArgumentError("numerator and denominator samples with non-zero weight must be finite"))
            w = exp(lwf - lmax)
            push!(acc, af * w, bf * w)
            push!(wacc, w)
            sw += w
            sw2 += w * w
        end
    end
    return reweight_result(estimate(acc), estimate(wacc), lmax, sw, sw2)
end

# ---------------------------------------------------------------------------------------------
# Multi-state Bennett acceptance ratio (MBAR, docs/derivations.md §42.3)

"""
    MBARResult

Result of [`mbar`](@ref) across `K >= 2` sampled thermodynamic states.

Fields:
- `free_energies::Vector{Float64}`: dimensionless free energies `f_k` with gauge `f_1 = 0`,
  where `f_k - f_j = -ln(Z_k / Z_j) = β_k F_k - β_j F_j`.
- `free_energy_differences::Matrix{Float64}`: `K × K` matrix with entry `(k, j) = f_k - f_j`.
- `free_energy_errors::Matrix{Float64}`: `K × K` matrix of delete-one-block jackknife
  standard errors for `f_k - f_j`.
- `counts::Vector{Int}`: sample counts `N_1, ..., N_K`.
- `log_denominators::Vector{Float64}`: `D_n = ln Σ_{j=1}^K N_j exp(f_j - u_j(x_n))` for each
  pooled sample `n = 1, ..., N_tot`.
- `effective_samples::Vector{Float64}`: Kish weight effective sample size `1 / Σ_n w_k(x_n)²`
  for each sampled state `k = 1, ..., K`.
- `potentials::Matrix{Float64}`: `K × N_tot` matrix of reduced potentials `u_k(x_n)`.
- `block_free_energies::Matrix{Float64}`: `K × B` matrix of delete-one-block jackknife free
  energies `f_k^(b)` (used by [`mbar_expectation`](@ref) for target-state error bars).
- `block_of::Vector{Int}`: chronological jackknife block index `1..B` for every pooled sample.
- `nblocks::Int`: number of jackknife blocks `B`.
- `converged::Bool`: whether the solver met `tol`.
- `iterations::Int`: total solver iterations on the full dataset.
- `max_residual::Float64`: maximum relative gradient residual `max_k |Σ_n p_{k,n} - N_k| / N_k`.
"""
struct MBARResult
    free_energies::Vector{Float64}
    free_energy_differences::Matrix{Float64}
    free_energy_errors::Matrix{Float64}
    counts::Vector{Int}
    log_denominators::Vector{Float64}
    effective_samples::Vector{Float64}
    potentials::Matrix{Float64}
    block_free_energies::Matrix{Float64}
    block_of::Vector{Int}
    nblocks::Int
    converged::Bool
    iterations::Int
    max_residual::Float64
end

# Pure-Julia in-place Cholesky factorization of symmetric matrix `H` (m × m) into lower
# triangular `L` with optional diagonal damping. Zero BLAS/LAPACK calls for `--trim=safe`.
function factor_cholesky!(L::Matrix{Float64}, H::Matrix{Float64}, m::Int, damping::Float64)
    checkbounds(L, 1:m, 1:m)
    checkbounds(H, 1:m, 1:m)
    # bounds: checkbounds above verifies L and H over 1:m × 1:m
    @inbounds for j in 1:m
        s = H[j, j] + damping
        for k in 1:(j - 1)
            l_jk = L[j, k]
            s -= l_jk * l_jk
        end
        s > 0.0 || return false
        diag = sqrt(s)
        L[j, j] = diag
        inv_diag = 1.0 / diag
        for i in (j + 1):m
            t = H[i, j]
            for k in 1:(j - 1)
                t -= L[i, k] * L[j, k]
            end
            L[i, j] = t * inv_diag
        end
    end
    return true
end

function solve_cholesky!(x::Vector{Float64}, L::Matrix{Float64}, rhs::Vector{Float64}, m::Int)
    checkbounds(x, 1:m)
    checkbounds(rhs, 1:m)
    checkbounds(L, 1:m, 1:m)
    # bounds: checkbounds above verifies x[1:m], rhs[1:m], and L[1:m, 1:m]
    @inbounds for i in 1:m
        s = rhs[i]
        for k in 1:(i - 1)
            s -= L[i, k] * x[k]
        end
        x[i] = s / L[i, i]
    end
    # bounds: checkbounds above verifies x[1:m] and L[1:m, 1:m]
    @inbounds for i in m:-1:1
        s = x[i]
        for k in (i + 1):m
            s -= L[k, i] * x[k]
        end
        x[i] = s / L[i, i]
    end
    return x
end

# Scratch buffers owned by one MBAR solve (and reused across all jackknife blocks).
struct MBARWork
    log_counts::Vector{Float64}
    grad::Vector{Float64}       # length K
    hess::Matrix{Float64}       # K × K
    h_red::Matrix{Float64}      # (K-1) × (K-1)
    chol::Matrix{Float64}       # (K-1) × (K-1)
    rhs::Vector{Float64}        # length K-1
    step::Vector{Float64}       # length K-1
    trial::Vector{Float64}      # length K
    probs::Vector{Float64}      # length K
    max_log::Vector{Float64}    # length K (for self-consistent step)
    sum_exp::Vector{Float64}    # length K (for self-consistent step)
    log_den::Vector{Float64}    # length N_tot
end

function MBARWork(K::Int, ntot::Int)
    m = K - 1
    return MBARWork(
        zeros(Float64, K),
        zeros(Float64, K),
        zeros(Float64, K, K),
        zeros(Float64, m, m),
        zeros(Float64, m, m),
        zeros(Float64, m),
        zeros(Float64, m),
        zeros(Float64, K),
        zeros(Float64, K),
        zeros(Float64, K),
        zeros(Float64, K),
        zeros(Float64, ntot),
    )
end

# Evaluate the convex MBAR objective Φ(f) = Σ_{n ∉ excluded} D_n(f) - Σ_k N_k f_k,
# its gradient g_k = Σ_n p_{k,n} - N_k, and its Hessian H_{kl} = δ_{kl} Σ_n p_{k,n} - Σ_n p_{k,n} p_{l,n},
# skipping samples with `block_of[n] == excluded_block` (use 0 to include all samples).
# Returns `Inf` if a trial `f` overflows `log_N[k] + f[k] - U[k, n]` so Newton backtracking rejects it.
function mbar_objective_grad_hess!(
        work::MBARWork, U::Matrix{Float64}, counts::Vector{Int}, f::Vector{Float64},
        block_of::Vector{Int}, excluded_block::Int, need_hess::Bool,
    )
    K, ntot = size(U)
    log_N = work.log_counts
    grad = work.grad
    hess = work.hess
    p = work.probs
    log_den = work.log_den

    checkbounds(counts, 1:K)
    checkbounds(f, 1:K)
    checkbounds(block_of, 1:ntot)
    checkbounds(log_N, 1:K)
    checkbounds(grad, 1:K)
    checkbounds(p, 1:K)
    checkbounds(log_den, 1:ntot)
    need_hess && checkbounds(hess, 1:K, 1:K)

    for k in 1:K
        log_N[k] = log(Float64(counts[k]))
        grad[k] = -Float64(counts[k])
    end
    if need_hess
        fill!(hess, 0.0)
    end
    phi = 0.0
    for k in 1:K
        phi -= Float64(counts[k]) * f[k]
    end
    isfinite(phi) || return Inf

    # bounds: checkbounds above verifies U[1:K, 1:ntot], block_of[1:ntot], log_den[1:ntot],
    # log_N[1:K], f[1:K], p[1:K], grad[1:K], and (when need_hess) hess[1:K, 1:K]
    @inbounds for n in 1:ntot
        excluded_block != 0 && block_of[n] == excluded_block && continue
        m = -Inf
        for k in 1:K
            u = U[k, n]
            u == Inf && continue
            v = log_N[k] + f[k] - u
            v > m && (m = v)
        end
        isfinite(m) || return Inf
        s = 0.0
        for k in 1:K
            u = U[k, n]
            if u == Inf
                p[k] = 0.0
            else
                w = exp(log_N[k] + f[k] - u - m)
                p[k] = w
                s += w
            end
        end
        inv_s = 1.0 / s
        dn = m + log(s)
        isfinite(dn) || return Inf
        log_den[n] = dn
        phi += dn
        for k in 1:K
            pk = p[k] * inv_s
            p[k] = pk
            grad[k] += pk
        end
        if need_hess
            for l in 1:K
                pl = p[l]
                pl == 0.0 && continue
                hess[l, l] += pl - pl * pl
                for k in (l + 1):K
                    hess[k, l] -= p[k] * pl
                end
            end
        end
    end
    if need_hess
        # bounds: checkbounds above verifies hess[1:K, 1:K]
        @inbounds for l in 1:K, k in (l + 1):K
            hess[l, k] = hess[k, l]
        end
    end
    return phi
end

function mbar_max_residual(grad::Vector{Float64}, counts::Vector{Int})
    res = 0.0
    for k in eachindex(grad, counts)
        r = abs(grad[k]) / Float64(counts[k])
        r > res && (res = r)
    end
    return res
end

# Evaluate Φ(f) and relative gradient residual `max_k |g_k| / N_k` without computing the Hessian.
function mbar_objective_and_residual(
        work::MBARWork, U::Matrix{Float64}, counts::Vector{Int}, f::Vector{Float64},
        block_of::Vector{Int}, excluded_block::Int,
    )
    phi = mbar_objective_grad_hess!(work, U, counts, f, block_of, excluded_block, false)
    isfinite(phi) || return Inf, Inf
    return phi, mbar_max_residual(work.grad, counts)
end

# Per-sample log-denominator D_n = ln Σ_k N_k exp(f_k - U[k, n]), skipping U[k, n] == Inf.
# Returns -Inf if every state has infinite reduced potential on sample `n`.
Base.@propagate_inbounds @inline function sample_log_denominator(
        U::Matrix{Float64}, n::Int, log_N::Vector{Float64}, f::AbstractVector{Float64}, K::Int,
    )
    m = -Inf
    for k in 1:K
        u = U[k, n]
        u == Inf && continue
        v = log_N[k] + f[k] - u
        v > m && (m = v)
    end
    isfinite(m) || return m
    s = 0.0
    for k in 1:K
        u = U[k, n]
        u == Inf && continue
        s += exp(log_N[k] + f[k] - u - m)
    end
    return m + log(s)
end

# One monotone self-consistent (EM) update of `f` (with gauge f[1] = 0).
function mbar_self_consistent_step!(
        f::Vector{Float64}, work::MBARWork, U::Matrix{Float64}, counts::Vector{Int},
        block_of::Vector{Int}, excluded_block::Int,
    )
    K, ntot = size(U)
    log_N = work.log_counts
    max_log = work.max_log
    sum_exp = work.sum_exp
    log_den = work.log_den

    checkbounds(f, 1:K)
    checkbounds(counts, 1:K)
    checkbounds(block_of, 1:ntot)
    checkbounds(log_N, 1:K)
    checkbounds(max_log, 1:K)
    checkbounds(sum_exp, 1:K)
    checkbounds(log_den, 1:ntot)

    for k in 1:K
        log_N[k] = log(Float64(counts[k]))
        max_log[k] = -Inf
        sum_exp[k] = 0.0
    end
    # bounds: checkbounds above verifies U[1:K, 1:ntot], block_of[1:ntot], log_den[1:ntot],
    # log_N[1:K], f[1:K], and max_log[1:K]
    @inbounds for n in 1:ntot
        excluded_block != 0 && block_of[n] == excluded_block && continue
        dn = sample_log_denominator(U, n, log_N, f, K)
        isfinite(dn) || throw(ArgumentError("sample $n has infinite reduced potential in every sampled state"))
        log_den[n] = dn
        for k in 1:K
            u = U[k, n]
            u == Inf && continue
            v = -u - dn
            v > max_log[k] && (max_log[k] = v)
        end
    end
    for k in 1:K
        isfinite(max_log[k]) ||
            throw(ArgumentError("state $k has infinite reduced potential on every active sample"))
    end
    # bounds: checkbounds above verifies U[1:K, 1:ntot], block_of[1:ntot], log_den[1:ntot],
    # max_log[1:K], and sum_exp[1:K]
    @inbounds for n in 1:ntot
        excluded_block != 0 && block_of[n] == excluded_block && continue
        dn = log_den[n]
        for k in 1:K
            u = U[k, n]
            u == Inf && continue
            sum_exp[k] += exp(-u - dn - max_log[k])
        end
    end
    f1 = -(max_log[1] + log(sum_exp[1]))
    f[1] = 0.0
    for k in 2:K
        f[k] = -(max_log[k] + log(sum_exp[k])) - f1
    end
    return f
end

# Forward Zwanzig estimate -ln(mean(exp(-(U[v, n] - U[u, n])))) over active samples drawn
# from state `u` (`range_u`), where samples with `U[v, n] == Inf` contribute 0 to the average
# (denominator is the full active sample count `n_active` drawn from state `u`).
# Returns `(finite_count, est)`.
function directed_zwanzig(
        U::Matrix{Float64}, u::Int, v::Int, range_u::UnitRange{Int},
        block_of::Vector{Int}, excluded_block::Int,
    )
    checkbounds(U, u, range_u)
    checkbounds(U, v, range_u)
    checkbounds(block_of, range_u)
    m = -Inf
    cnt = 0
    n_active = 0
    # bounds: checkbounds above verifies U[u, range_u], U[v, range_u], and block_of[range_u]
    @inbounds for n in range_u
        excluded_block != 0 && block_of[n] == excluded_block && continue
        uu = U[u, n]
        uu == Inf && continue
        n_active += 1
        uv = U[v, n]
        uv == Inf && continue
        val = -(uv - uu)
        cnt += 1
        val > m && (m = val)
    end
    cnt == 0 && return 0, 0.0
    isfinite(m) || return cnt, 0.0
    s = 0.0
    # bounds: checkbounds above verifies U[u, range_u], U[v, range_u], and block_of[range_u]
    @inbounds for n in range_u
        excluded_block != 0 && block_of[n] == excluded_block && continue
        uu = U[u, n]
        uv = U[v, n]
        (uu == Inf || uv == Inf) && continue
        s += exp(-(uv - uu) - m)
    end
    est = -(m + log(s / Float64(n_active)))
    return cnt, isfinite(est) ? est : 0.0
end

# BFS reachability from state 1 using directed edge predicate `has_edge(u, v)::Bool`.
function is_graph_reachable(has_edge::F, K::Int) where {F}
    visited = fill(false, K)
    queue = Vector{Int}(undef, K)
    visited[1] = true
    queue[1] = 1
    head = 1
    tail = 1
    while head <= tail
        u = queue[head]
        head += 1
        for v in 1:K
            visited[v] && continue
            if has_edge(u, v)
                visited[v] = true
                tail += 1
                queue[tail] = v
            end
        end
    end
    return tail == K
end

# Verify strong connectivity of the directed structural overlap graph G_dir on active samples:
# edge u -> v iff some active sample n in `ranges[u]` has `U[v, n] < Inf`. Combined with finite
# own-state potentials, strong connectivity is necessary and sufficient for coercivity of Φ(f)
# on {f_1 = 0} and existence of a unique finite global minimum (docs/derivations.md §42.3).
function check_directed_overlap(
        U::Matrix{Float64}, ranges::Vector{UnitRange{Int}},
        block_of::Vector{Int}, excluded_block::Int,
    )
    K, ntot = size(U)
    checkbounds(ranges, 1:K)
    checkbounds(block_of, 1:ntot)
    for u in 1:K
        checkbounds(U, 1:K, ranges[u])
    end
    dir_overlap = fill(false, K, K)
    # bounds: checkbounds above verifies ranges[1:K], U[1:K, ranges[u]], and block_of[1:ntot];
    # dir_overlap is allocated K × K above
    @inbounds for u in 1:K
        remaining = K
        for n in ranges[u]
            excluded_block != 0 && block_of[n] == excluded_block && continue
            for v in 1:K
                if !dir_overlap[u, v] && U[v, n] != Inf
                    dir_overlap[u, v] = true
                    remaining -= 1
                end
            end
            remaining == 0 && break
        end
    end
    if !(is_graph_reachable((u, v) -> dir_overlap[u, v], K) && is_graph_reachable((u, v) -> dir_overlap[v, u], K))
        throw(ArgumentError("MBAR states do not form a strongly connected directed overlap graph; free-energy differences are undefined or infinite"))
    end
    return dir_overlap
end

# Initialise `f` along a minimum-divergence spanning tree of the overlap graph using log-sum-exp
# two-sided Zwanzig midpoints, placing `f` within O(1) of the solution across arbitrarily tall
# ladders before EM / Newton-Raphson.
function init_mbar_spanning_tree!(
        f::Vector{Float64}, U::Matrix{Float64}, ranges::Vector{UnitRange{Int}},
        dir_overlap::Matrix{Bool}, block_of::Vector{Int}, excluded_block::Int,
    )
    K = size(U, 1)
    edge_df = zeros(Float64, K, K)
    edge_cost = fill(Inf, K, K)
    for u in 1:K, v in (u + 1):K
        (dir_overlap[u, v] || dir_overlap[v, u]) || continue
        nf, df_fwd = dir_overlap[u, v] ? directed_zwanzig(U, u, v, ranges[u], block_of, excluded_block) : (0, 0.0)
        nr, df_back = dir_overlap[v, u] ? directed_zwanzig(U, v, u, ranges[v], block_of, excluded_block) : (0, 0.0)
        df_rev = -df_back
        if nf > 0 && nr > 0
            est = 0.5 * (df_fwd + df_rev)
            cost = abs(df_fwd - df_rev)
            est = isfinite(est) ? est : 0.0
            cost = isfinite(cost) ? min(cost, 1.0e100) : 1.0e100
        elseif nf > 0
            est = isfinite(df_fwd) ? df_fwd : 0.0
            cost = 1.0e100
        else
            est = isfinite(df_rev) ? df_rev : 0.0
            cost = 1.0e100
        end
        edge_df[u, v] = est
        edge_df[v, u] = -est
        edge_cost[u, v] = cost
        edge_cost[v, u] = cost
    end

    # Prim's minimum-divergence spanning tree starting from state 1 (gauge f[1] = 0).
    in_tree = fill(false, K)
    best_cost = fill(Inf, K)
    best_parent = zeros(Int, K)
    in_tree[1] = true
    f[1] = 0.0
    for v in 2:K
        c = edge_cost[1, v]
        if isfinite(c)
            best_cost[v] = c
            best_parent[v] = 1
        end
    end
    for _ in 2:K
        next_v = 0
        min_c = Inf
        for v in 2:K
            if !in_tree[v] && best_cost[v] < min_c
                min_c = best_cost[v]
                next_v = v
            end
        end
        next_v != 0 ||
            throw(ArgumentError("MBAR states do not form a connected overlap graph; free-energy differences between disconnected components are undefined"))
        in_tree[next_v] = true
        parent = best_parent[next_v]
        f[next_v] = f[parent] + edge_df[parent, next_v]
        for v in 2:K
            if !in_tree[v]
                c = edge_cost[next_v, v]
                if c < best_cost[v]
                    best_cost[v] = c
                    best_parent[v] = next_v
                end
            end
        end
    end
    return nothing
end

# Verify posterior numerical overlap connectivity (edges (u, v) with -H_{uv}(f) = Σ_n p_{u,n} p_{v,n}
# above MBAR_MIN_OVERLAP) at the converged solution, catching finite-potential states whose Float64
# weights underflow or collapse below machine precision to zero effective overlap.
function check_hessian_connected(hess::Matrix{Float64}, K::Int)
    is_graph_reachable((u, v) -> hess[u, v] < -MBAR_MIN_OVERLAP, K) || throw(
        ArgumentError(
            "MBAR states have zero numerical overlap at the solution; free-energy differences between disconnected components are undetermined",
        ),
    )
    return nothing
end

# Solve the MBAR equations in-place into `f` (warm-started from its input values, gauge f[1] = 0).
# Verifies strong connectivity of the directed structural overlap graph whenever `has_inf` is
# true (when all entries of `U` are finite, the directed overlap graph is complete), initialises
# along a minimum-divergence spanning tree plus up to 3 monotone self-consistent steps when
# `warm_start` is false, refines via damped Newton-Raphson with Armijo backtracking, and
# verifies posterior numerical overlap connectivity (`H_{kl}(f) < 0`) at the final solution.
function solve_mbar!(
        f::Vector{Float64}, work::MBARWork, U::Matrix{Float64}, counts::Vector{Int},
        ranges::Vector{UnitRange{Int}}, block_of::Vector{Int}, excluded_block::Int;
        has_inf::Bool, tol::Float64, max_iterations::Int, warm_start::Bool,
    )
    K = size(U, 1)
    m = K - 1
    iters = 0
    if !warm_start
        dir_overlap = has_inf ? check_directed_overlap(U, ranges, block_of, excluded_block) : fill(true, K, K)
        init_mbar_spanning_tree!(f, U, ranges, dir_overlap, block_of, excluded_block)
        for _ in 1:min(3, max_iterations)
            mbar_self_consistent_step!(f, work, U, counts, block_of, excluded_block)
            iters += 1
        end
    elseif has_inf
        check_directed_overlap(U, ranges, block_of, excluded_block)
    end
    converged = false
    max_res = Inf
    while iters < max_iterations
        phi = mbar_objective_grad_hess!(work, U, counts, f, block_of, excluded_block, true)
        max_res = mbar_max_residual(work.grad, counts)
        if isfinite(phi) && max_res <= tol
            converged = true
            break
        end
        # Reduced (K - 1) × (K - 1) Newton system with gauge f[1] = 0.
        max_diag = 0.0
        for j in 1:m
            work.rhs[j] = -work.grad[j + 1]
            d = work.hess[j + 1, j + 1]
            d > max_diag && (max_diag = d)
            for i in 1:m
                work.h_red[i, j] = work.hess[i + 1, j + 1]
            end
        end
        factored = factor_cholesky!(work.chol, work.h_red, m, 0.0)
        if !factored
            scale = max(max_diag, 1.0)
            damp = 1.0e-12 * scale
            for _ in 1:24
                if factor_cholesky!(work.chol, work.h_red, m, damp)
                    factored = true
                    break
                end
                damp *= 10.0
            end
        end
        if !factored
            mbar_self_consistent_step!(f, work, U, counts, block_of, excluded_block)
            iters += 1
            continue
        end
        solve_cholesky!(work.step, work.chol, work.rhs, m)
        slope = 0.0
        for j in 1:m
            slope += work.grad[j + 1] * work.step[j]
        end
        if slope >= 0.0 || !isfinite(slope)
            mbar_self_consistent_step!(f, work, U, counts, block_of, excluded_block)
            iters += 1
            continue
        end
        # Armijo backtracking line search on the convex objective Φ(f). Near the optimum on
        # large-Δf ladders, Float64 rounding of Φ can mask tiny genuine decreases; accepting a
        # step that strictly lowers the exact relative gradient residual while keeping Φ within
        # rounding lets Newton converge quadratically to machine precision.
        alpha = 1.0
        accepted = false
        phi_tol = 16.0 * eps(max(abs(phi), 1.0)) * Float64(size(U, 2))
        work.trial[1] = 0.0
        for _ in 1:30
            trial_finite = true
            for j in 1:m
                val = f[j + 1] + alpha * work.step[j]
                if !isfinite(val)
                    trial_finite = false
                    break
                end
                work.trial[j + 1] = val
            end
            if !trial_finite
                alpha *= 0.5
                continue
            end
            phi_new, res_new = mbar_objective_and_residual(work, U, counts, work.trial, block_of, excluded_block)
            if isfinite(phi_new) && (
                    phi_new <= phi + 1.0e-4 * alpha * slope ||
                        (phi_new <= phi + phi_tol && res_new < max_res)
                )
                copyto!(f, work.trial)
                accepted = true
                break
            end
            alpha *= 0.5
        end
        if !accepted
            mbar_self_consistent_step!(f, work, U, counts, block_of, excluded_block)
        end
        iters += 1
    end
    # Ensure log_den, hess, max_res, and converged reflect the final `f`, and verify posterior
    # numerical overlap connectivity (`H_{kl}(f) < 0`) so disconnected states never pass silently.
    if !converged
        mbar_objective_grad_hess!(work, U, counts, f, block_of, excluded_block, true)
        max_res = mbar_max_residual(work.grad, counts)
        converged = max_res <= tol
    end
    check_hessian_connected(work.hess, K)
    return converged, iters, max_res
end

# Assign every sample of each state k chronologically to one of B contiguous blocks in 1:B,
# and record per-block counts `block_counts[k, b]`.
function assign_mbar_blocks(counts::Vector{Int}, nblocks::Int)
    K = length(counts)
    ntot = sum(counts)
    block_of = Vector{Int}(undef, ntot)
    block_counts = zeros(Int, K, nblocks)
    offset = 0
    for k in 1:K
        nk = counts[k]
        for idx in 1:nk
            b = ((idx - 1) * nblocks) ÷ nk + 1
            block_of[offset + idx] = b
            block_counts[k, b] += 1
        end
        offset += nk
    end
    return block_of, block_counts
end

# Normalized MBAR weights w_a(x_n) = exp(f_a - u_a(x_n) - D_n), target free energy f_a,
# and Kish weight effective sample size 1 / Σ_n w_a(x_n)².
function compute_target_weights!(
        weights::Vector{Float64}, u_target::AbstractVector{<:Real}, log_den::Vector{Float64},
    )
    Base.require_one_based_indexing(u_target)
    ntot = length(log_den)
    length(u_target) == ntot ||
        throw(ArgumentError("target potentials length ($(length(u_target))) must match total MBAR samples ($ntot)"))
    checkbounds(weights, 1:ntot)
    m = -Inf
    # bounds: require_one_based_indexing(u_target), length(u_target) == length(log_den) == ntot,
    # and checkbounds(weights, 1:ntot) above
    @inbounds for n in 1:ntot
        u = Float64(u_target[n])
        (isnan(u) || u == -Inf) && throw(ArgumentError("target potential must not be NaN or -Inf, got $u"))
        u == Inf && continue
        v = -u - log_den[n]
        v > m && (m = v)
    end
    isfinite(m) || throw(ArgumentError("all MBAR target weights vanished (every target potential is +Inf)"))
    s = 0.0
    # bounds: same entry checks as above
    @inbounds for n in 1:ntot
        u = Float64(u_target[n])
        if u == Inf
            weights[n] = 0.0
        else
            w = exp(-u - log_den[n] - m)
            weights[n] = w
            s += w
        end
    end
    inv_s = 1.0 / s
    sw2 = 0.0
    # bounds: checkbounds(weights, 1:ntot) above
    @inbounds for n in 1:ntot
        w = weights[n] * inv_s
        weights[n] = w
        sw2 += w * w
    end
    f_target = -(m + log(s))
    n_eff = sw2 > 0.0 ? 1.0 / sw2 : 0.0
    return f_target, n_eff
end

function check_mbar_options(tol::Real, max_iterations::Integer, nblocks::Integer)
    tol_f = Float64(tol)
    (isfinite(tol_f) && tol_f > 0.0) || throw(ArgumentError("tol must be positive and finite, got $tol"))
    max_iter = Int(max_iterations)
    max_iter >= 1 || throw(ArgumentError("max_iterations must be positive, got $max_iterations"))
    nb_req = Int(nblocks)
    nb_req >= 2 || throw(ArgumentError("nblocks must be at least 2, got $nblocks"))
    return tol_f, max_iter, nb_req
end

# Delete-one-block jackknife mean and standard error over B blocks `val(1), ..., val(B)`.
function jackknife_mean_error(val::F, B::Int) where {F}
    mean_val = 0.0
    for b in 1:B
        mean_val += val(b)
    end
    mean_val /= B
    ss = 0.0
    for b in 1:B
        d = val(b) - mean_val
        ss += d * d
    end
    return mean_val, sqrt((B - 1) / B * ss)
end

function solve_mbar_result(
        U::Matrix{Float64}, cnt::Vector{Int}, has_inf::Bool,
        tol_f::Float64, max_iter::Int, nb_req::Int,
    )
    K, ntot = size(U)
    ranges = Vector{UnitRange{Int}}(undef, K)
    min_count = typemax(Int)
    off = 0
    for k in 1:K
        nk = cnt[k]
        ranges[k] = (off + 1):(off + nk)
        off += nk
        nk < min_count && (min_count = nk)
    end

    B = min(nb_req, min_count)
    block_of, block_counts = assign_mbar_blocks(cnt, B)
    work = MBARWork(K, ntot)
    f = zeros(Float64, K)
    converged, iters, max_res = solve_mbar!(
        f, work, U, cnt, ranges, block_of, 0;
        has_inf, tol = tol_f, max_iterations = max_iter, warm_start = false,
    )
    log_den = copy(work.log_den)

    # Kish effective sample size for each sampled state.
    eff = Vector{Float64}(undef, K)
    w_buf = Vector{Float64}(undef, ntot)
    for k in 1:K
        _, neff_k = compute_target_weights!(w_buf, view(U, k, :), log_den)
        eff[k] = neff_k
    end

    # Simultaneous chronological delete-one-block jackknife across all K states.
    block_f = Matrix{Float64}(undef, K, B)
    f_b = Vector{Float64}(undef, K)
    cnt_b = Vector{Int}(undef, K)
    for b in 1:B
        copyto!(f_b, f)
        for k in 1:K
            cnt_b[k] = cnt[k] - block_counts[k, b]
        end
        conv_b, _, _ = solve_mbar!(
            f_b, work, U, cnt_b, ranges, block_of, b;
            has_inf, tol = tol_f, max_iterations = max_iter, warm_start = true,
        )
        converged &= conv_b
        for k in 1:K
            block_f[k, b] = f_b[k]
        end
    end

    df = zeros(Float64, K, K)
    df_err = zeros(Float64, K, K)
    for j in 1:K, k in (j + 1):K
        d_kj = f[k] - f[j]
        df[k, j] = d_kj
        df[j, k] = -d_kj
        _, err_kj = jackknife_mean_error(b -> block_f[k, b] - block_f[j, b], B)
        df_err[k, j] = err_kj
        df_err[j, k] = err_kj
    end

    return MBARResult(
        f, df, df_err, cnt, log_den, eff, U, block_f, block_of, B, converged, iters, max_res,
    )
end

# Validate and copy one state's reduced potentials into columns `(offset + 1):(offset + nk)` of `U`,
# applying `transform` (`identity` or `-`) to each entry and returning whether any `+Inf` appeared.
function copy_state_potentials!(
        transform::F, U::Matrix{Float64}, src::AbstractMatrix{<:Real}, owner::Int, offset::Int,
    ) where {F}
    Base.require_one_based_indexing(src)
    K, nk = size(src)
    checkbounds(U, 1:K, (offset + 1):(offset + nk))
    checkbounds(src, 1:K, 1:nk)
    has_inf = false
    # bounds: require_one_based_indexing(src) and checkbounds above verify U[1:K, (offset + 1):(offset + nk)]
    # and src[1:K, 1:nk]
    @inbounds for s in 1:nk, k in 1:K
        n = offset + s
        u = transform(Float64(src[k, s]))
        (isnan(u) || u == -Inf) && throw(ArgumentError("reduced potentials must not contain NaN or -Inf, got $u at ($k, $n)"))
        if u == Inf
            k == owner && throw(ArgumentError("sample $n drawn from state $owner has infinite reduced potential in its own state"))
            has_inf = true
        end
        U[k, n] = u
    end
    return has_inf
end

"""
    mbar(potentials::AbstractMatrix{<:Real}, counts::AbstractVector{<:Integer};
         tol = 1.0e-12, max_iterations = 1000, nblocks = 32) -> MBARResult
    mbar(log_weight_series::AbstractVector{<:AbstractMatrix{<:Real}};
         tol = 1.0e-12, max_iterations = 1000, nblocks = 32) -> MBARResult

Solve the multi-state Bennett acceptance ratio (MBAR) self-consistent free-energy equations
(Shirts & Chodera, J. Chem. Phys. 129, 124105 (2008); docs/derivations.md §42.3) across
`K >= 2` sampled states:

    f_k = -ln Σ_{n=1}^{N_tot} exp(-u_k(x_n)) / Σ_{j=1}^K N_j exp(f_j - u_j(x_n)),

with gauge `f_1 = 0`, where `potentials[k, n] = u_k(x_n)` is the reduced potential of state
`k` on pooled configuration `x_n` (defined up to any per-configuration additive constant
common to all `k`) and `counts = [N_1, ..., N_K]` lists the sample counts of states `1..K`
in column order (`size(potentials) == (K, sum(counts))`). Entries equal to `+Inf` represent
zero-weight configurations (such as hard-core overlaps); every sample drawn from state `k`
must have finite own-state potential `u_k(x_n) < Inf`.

The second method accepts a length-`K` vector of `(K, N_k)` matrices of
[`log_weight_ratio`](@ref PathIntegralMonteCarlo.log_weight_ratio) values
`Δℓ_{j,n} = ln[W_j(x_n) / W_k(x_n)]` directly from [`read_series`](@ref) across the rungs
of a [`Tempering`](@ref) ladder, negating them into reduced potentials `u_{j,n} = -Δℓ_{j,n}`.

Solves the strictly convex MBAR objective by self-consistent warm start followed by damped
Newton-Raphson with pure-Julia Cholesky factorisation and Armijo backtracking. Computes
autocorrelation- and cross-rung-correlation-corrected uncertainties via simultaneous
chronological delete-one-block jackknife over `B = min(nblocks, minimum(counts))` blocks.
Throws an `ArgumentError` on invalid dimensions, `K < 2`, fewer than 2 samples in any state,
`NaN`/`-Inf` reduced potentials, infinite own-state potentials, a non-strongly-connected
directed overlap graph, or zero posterior numerical overlap between states.
"""
function mbar(
        potentials::AbstractMatrix{<:Real}, counts::AbstractVector{<:Integer};
        tol::Real = 1.0e-12, max_iterations::Integer = 1000, nblocks::Integer = MBAR_DEFAULT_BLOCKS,
    )
    Base.require_one_based_indexing(potentials, counts)
    K, ntot = size(potentials)
    K >= 2 || throw(ArgumentError("mbar needs at least 2 states, got K = $K"))
    length(counts) == K || throw(ArgumentError("counts length ($(length(counts))) must match number of states K = $K"))
    tol_f, max_iter, nb_req = check_mbar_options(tol, max_iterations, nblocks)
    cnt = Vector{Int}(undef, K)
    sum_count = 0
    for k in 1:K
        c = Int(counts[k])
        c >= 2 || throw(ArgumentError("every state needs at least 2 samples for block jackknife, state $k has $c"))
        cnt[k] = c
        sum_count += c
    end
    sum_count == ntot ||
        throw(ArgumentError("sum(counts) = $sum_count does not match columns of potentials ($ntot)"))

    U = Matrix{Float64}(undef, K, ntot)
    has_inf = false
    offset = 0
    for owner in 1:K
        nk = cnt[owner]
        has_inf |= copy_state_potentials!(identity, U, view(potentials, :, (offset + 1):(offset + nk)), owner, offset)
        offset += nk
    end
    return solve_mbar_result(U, cnt, has_inf, tol_f, max_iter, nb_req)
end

function mbar(
        log_weight_series::AbstractVector{<:AbstractMatrix{<:Real}};
        tol::Real = 1.0e-12, max_iterations::Integer = 1000, nblocks::Integer = MBAR_DEFAULT_BLOCKS,
    )
    Base.require_one_based_indexing(log_weight_series)
    K = length(log_weight_series)
    K >= 2 || throw(ArgumentError("mbar needs at least 2 states, got K = $K"))
    tol_f, max_iter, nb_req = check_mbar_options(tol, max_iterations, nblocks)
    cnt = Vector{Int}(undef, K)
    ntot = 0
    for k in 1:K
        mat = log_weight_series[k]
        Base.require_one_based_indexing(mat)
        size(mat, 1) == K ||
            throw(ArgumentError("log_weight_series[$k] has $(size(mat, 1)) rows, expected $K"))
        nk = size(mat, 2)
        nk >= 2 || throw(ArgumentError("every state needs at least 2 samples for block jackknife, state $k has $nk"))
        cnt[k] = nk
        ntot += nk
    end
    U = Matrix{Float64}(undef, K, ntot)
    has_inf = false
    offset = 0
    for owner in 1:K
        nk = cnt[owner]
        has_inf |= copy_state_potentials!(-, U, log_weight_series[owner], owner, offset)
        offset += nk
    end
    return solve_mbar_result(U, cnt, has_inf, tol_f, max_iter, nb_req)
end

function state_potentials(res::MBARResult, state::Integer)
    K = length(res.counts)
    1 <= state <= K || throw(ArgumentError("state $state is outside 1:$K"))
    return view(res.potentials, Int(state), :)
end

"""
    mbar_weights(res::MBARResult, state::Integer) -> Vector{Float64}
    mbar_weights(res::MBARResult, target_potentials::AbstractVector{<:Real}) -> Vector{Float64}

Normalized MBAR importance weights `w_a(x_n)` (`Σ_n w_a(x_n) = 1`) over all pooled samples
`n = 1, ..., N_tot`, either for sampled state `state ∈ 1:K` or for an arbitrary target state
defined by its reduced potential vector `target_potentials` of length `N_tot`.
"""
mbar_weights(res::MBARResult, state::Integer) = mbar_weights(res, state_potentials(res, state))

function mbar_weights(res::MBARResult, target_potentials::AbstractVector{<:Real})
    w = Vector{Float64}(undef, length(res.log_denominators))
    compute_target_weights!(w, target_potentials, res.log_denominators)
    return w
end

# Zero-sized policy type for non-ratio MBAR expectations (avoids Union fields/arguments).
struct UnitDenominator end

check_denominator(::UnitDenominator, ::Int) = nothing
function check_denominator(den::AbstractVector{<:Real}, ntot::Int)
    Base.require_one_based_indexing(den)
    length(den) == ntot ||
        throw(ArgumentError("denominators length ($(length(den))) must match total MBAR samples ($ntot)"))
    return nothing
end

check_denominator_bounds(::UnitDenominator, ::Int) = nothing
function check_denominator_bounds(den::AbstractVector{<:Real}, ntot::Int)
    Base.require_one_based_indexing(den)
    checkbounds(den, 1:ntot)
    return nothing
end

# Compute delete-one-block target free energy and weighted ratio (Σ A_n w_n) / (Σ B_n w_n)
# (or Σ O_n w_n when `den isa UnitDenominator`) for excluded block `excluded_block`, caching the
# per-sample log-denominators in `log_den_b` so D_n^(b) is evaluated once per sample.
function mbar_block_target_stats(
        res::MBARResult, u_target::AbstractVector{<:Real},
        num::AbstractVector{<:Real}, den,
        excluded_block::Int, log_N_b::Vector{Float64}, log_den_b::Vector{Float64},
    )
    Base.require_one_based_indexing(u_target, num)
    U = res.potentials
    K, ntot = size(U)
    block_of = res.block_of
    checkbounds(u_target, 1:ntot)
    checkbounds(num, 1:ntot)
    check_denominator_bounds(den, ntot)
    checkbounds(block_of, 1:ntot)
    checkbounds(res.block_free_energies, 1:K, excluded_block)
    checkbounds(log_N_b, 1:K)
    checkbounds(log_den_b, 1:ntot)
    fb = view(res.block_free_energies, :, excluded_block)
    # First pass: compute and cache D_n^(b) and find m = max_n (-u_target[n] - D_n^(b)).
    m = -Inf
    # bounds: require_one_based_indexing and checkbounds above verify U[1:K, 1:ntot], u_target[1:ntot],
    # block_of[1:ntot], log_den_b[1:ntot], log_N_b[1:K], and fb[1:K]
    @inbounds for n in 1:ntot
        block_of[n] == excluded_block && continue
        ut = Float64(u_target[n])
        ut == Inf && continue
        dn = sample_log_denominator(U, n, log_N_b, fb, K)
        log_den_b[n] = dn
        lw = -ut - dn
        lw > m && (m = lw)
    end
    isfinite(m) || throw(ArgumentError("all MBAR target weights vanished when deleting block $excluded_block"))
    # Second pass: accumulate shifted weights and observable sums using cached D_n^(b).
    s_w = 0.0
    s_num = 0.0
    s_den = 0.0
    # bounds: checkbounds and check_denominator_bounds above verify block_of[1:ntot], u_target[1:ntot],
    # log_den_b[1:ntot], num[1:ntot], and (when not UnitDenominator) den[1:ntot]
    @inbounds for n in 1:ntot
        block_of[n] == excluded_block && continue
        ut = Float64(u_target[n])
        ut == Inf && continue
        w = exp(-ut - log_den_b[n] - m)
        w == 0.0 && continue
        s_w += w
        s_num += Float64(num[n]) * w
        if !(den isa UnitDenominator)
            s_den += Float64(den[n]) * w
        end
    end
    f_b = -(m + log(s_w))
    val_b = if den isa UnitDenominator
        s_num / s_w
    else
        s_den != 0.0 || throw(ArgumentError("MBAR denominator sum vanished when deleting block $excluded_block"))
        s_num / s_den
    end
    return val_b, f_b
end

function mbar_expectation_core(
        res::MBARResult, num::AbstractVector{<:Real}, den, u_target::AbstractVector{<:Real},
    )
    Base.require_one_based_indexing(num, u_target)
    K, ntot = size(res.potentials)
    length(num) == ntot ||
        throw(ArgumentError("observables length ($(length(num))) must match total MBAR samples ($ntot)"))
    check_denominator(den, ntot)
    w = Vector{Float64}(undef, ntot)
    f_target, n_eff = compute_target_weights!(w, u_target, res.log_denominators)
    full_num = 0.0
    full_den = 0.0
    # bounds: require_one_based_indexing, length check, and check_denominator above verify w, u_target,
    # num, and (when not UnitDenominator) den all have axes 1:ntot
    @inbounds for n in 1:ntot
        Float64(u_target[n]) == Inf && continue
        an = Float64(num[n])
        isfinite(an) || throw(ArgumentError("observable sample with finite target potential must be finite, got $an"))
        wn = w[n]
        if den isa UnitDenominator
            wn == 0.0 && continue
            full_num += an * wn
        else
            bn = Float64(den[n])
            isfinite(bn) || throw(ArgumentError("denominator sample with finite target potential must be finite, got $bn"))
            wn == 0.0 && continue
            full_num += an * wn
            full_den += bn * wn
        end
    end
    theta = if den isa UnitDenominator
        full_num
    else
        full_den != 0.0 || throw(ArgumentError("MBAR weighted denominator sum is zero"))
        full_num / full_den
    end

    B = res.nblocks
    block_counts = zeros(Int, K, B)
    offset = 0
    for k in 1:K
        nk = res.counts[k]
        for idx in 1:nk
            block_counts[k, res.block_of[offset + idx]] += 1
        end
        offset += nk
    end

    log_N_b = Vector{Float64}(undef, K)
    log_den_b = w
    theta_blocks = Vector{Float64}(undef, B)
    f_blocks = Vector{Float64}(undef, B)
    for b in 1:B
        for k in 1:K
            log_N_b[k] = log(Float64(res.counts[k] - block_counts[k, b]))
        end
        val_b, f_b = mbar_block_target_stats(res, u_target, num, den, b, log_N_b, log_den_b)
        theta_blocks[b] = val_b
        f_blocks[b] = f_b
    end

    theta_bar, err_val = jackknife_mean_error(b -> theta_blocks[b], B)
    _, err_f = jackknife_mean_error(b -> f_blocks[b], B)
    mean_val = B * theta - (B - 1) * theta_bar
    return (;
        mean = mean_val,
        error = err_val,
        weight_effective_samples = n_eff,
        free_energy = f_target,
        free_energy_error = err_f,
    )
end

"""
    mbar_expectation(res::MBARResult, observables, state::Integer)
    mbar_expectation(res::MBARResult, observables, target_potentials::AbstractVector{<:Real})
    mbar_expectation(res::MBARResult, numerators, denominators, state_or_target_potentials)

Compute the MBAR expectation value `⟨O⟩_a = Σ_n w_a(x_n) O(x_n)` (or ratio
`⟨A⟩_a / ⟨B⟩_a`) and dimensionless free energy `f_a - f_1 = -ln(Z_a / Z_1)` at either a
sampled state `state ∈ 1:K` or an arbitrary unsampled target state with reduced potentials
`target_potentials` (length `N_tot`, e.g., an intermediate inverse temperature `β_*` or
shifted model parameter `θ_*`).

Uncertainty is computed by simultaneous chronological delete-one-block jackknife over the
`res.nblocks` blocks stored in `res`, accounting for both within-rung autocorrelation and
cross-rung tempering swap correlations and removing leading `O(1/B)` ratio bias.

Returns `(; mean, error, weight_effective_samples, free_energy, free_energy_error)`.
"""
mbar_expectation(res::MBARResult, observables::AbstractVector{<:Real}, state::Integer) =
    mbar_expectation(res, observables, state_potentials(res, state))

function mbar_expectation(
        res::MBARResult, observables::AbstractVector{<:Real}, target_potentials::AbstractVector{<:Real},
    )
    return mbar_expectation_core(res, observables, UnitDenominator(), target_potentials)
end

mbar_expectation(
    res::MBARResult, numerators::AbstractVector{<:Real}, denominators::AbstractVector{<:Real}, state::Integer,
) = mbar_expectation(res, numerators, denominators, state_potentials(res, state))

function mbar_expectation(
        res::MBARResult, numerators::AbstractVector{<:Real}, denominators::AbstractVector{<:Real},
        target_potentials::AbstractVector{<:Real},
    )
    return mbar_expectation_core(res, numerators, denominators, target_potentials)
end
