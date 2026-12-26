# GPU-resident batched non-reversible parallel tempering (DEO, Syed et al. 2022) on KernelEx.
# Runs L independent tempering ladders of K inverse temperatures side by side in one Chains
# batch of R = L * K chains, with per-chain β and τ arrays and device-side DEO swap kernels
# so that thermalise! and measure! perform zero host-device transfers during a run
# (docs/architecture/decisions/0092-gpu-tempering.md).

"""
Device-resident swap and round-trip state for a [`TemperingBatch`](@ref), adapted alongside
its [`Chains`](@ref) storage so that DEO swaps execute in place on the device with zero
host-device transfers during a run.
"""
struct TemperingState{U <: AbstractMatrix{UInt64}, I2 <: AbstractMatrix{Int}, P <: AbstractMatrix{Float64}}
    K::Int               # inverse temperatures per ladder
    L::Int               # independent ladders run side by side
    swap_key::UInt64     # Philox key for per-pair swap streams
    swap_counters::U     # (K - 1) × L: Philox block counter per adjacent pair
    swap_accepted::I2    # (K - 1) × L: accepted swaps per adjacent pair
    swap_attempts::I2    # (K - 1) × L: attempted swaps per adjacent pair
    swap_probability::P  # (K - 1) × L: Σ min(1, e^Δ) over the attempts of each adjacent pair
    direction::I2        # K × L: +1 (up from slot 1), -1 (down from slot K), 0 (unmarked)
    walker::I2           # K × L: which configuration sits at each slot
    walker_trips::I2     # K × L: completed round trips (1 -> K -> 1) of each configuration
end

to_device(::SingleDeviceKernelEx{HostLoop}, ts::TemperingState) = ts
to_host(::SingleDeviceKernelEx{HostLoop}, ts::TemperingState) = ts

"""
    TemperingBatch(s::System, moves::Tuple, betas::AbstractVector{<:Real}; ladders = 1)

`ladders` independent non-reversible parallel tempering (DEO) ladders of `K = length(betas)`
inverse temperatures side by side, holding `R = ladders * K` canonical chains in total. Chain
`c = (l - 1) * K + k` belongs to ladder `l` at inverse temperature `betas[k]` and imaginary
time step `τ = betas[k] / nslices(s)`.

Each chain starts from the configuration of `s` with its caches recomputed at its own time
step and its generator seeded by [`replica_seed`](@ref)`(rng_seed(s), c)`; `s` and `moves`
are not modified and share nothing mutable with the batch.

[`thermalise!`](@ref) and [`measure!`](@ref) move the batch to the device of a
[`KernelEx`](@ref) executor once, alternate Monte Carlo sweeps and deterministic even-odd
(DEO) adjacent-pair swaps entirely on the device with zero host-device transfers during the
run, and write the updated configurations, tuned move sizes and swap statistics back to the
host. Read swap acceptance rates with [`swap_rates`](@ref) and completed round trips with
[`round_trips`](@ref); the other diagnostics of [`Tempering`](@ref) read the same way.
[`thermalise!`](@ref) with `adapt > 0` moves the interior inverse temperatures so that every
adjacent pair rejects equally (pooled over the ladders), with the two end points and `K` fixed.

Requires a canonical system in `Sector.Z`, canonical moves ([`Displace`](@ref),
[`Reshape`](@ref), [`Permute`](@ref)), an interaction valid at every time step `betas[k] / M`,
at least two positive finite inverse temperatures, and `ladders >= 1`; throws an
`ArgumentError` otherwise.
"""
mutable struct TemperingBatch{S <: System, M <: Tuple}
    const systems::Vector{S}
    const moves::Vector{M}
    const betas::Vector{Float64}
    const ladders::Int
    const swap_key::UInt64
    const swap_counters::Matrix{UInt64}
    const swap_accepted::Matrix{Int}
    const swap_attempts::Matrix{Int}
    const swap_probability::Matrix{Float64}
    const direction::Matrix{Int}
    const walker::Matrix{Int}
    const walker_trips::Matrix{Int}
    rounds::Int
    parity::Int
    frozen::Bool
end

function check_tempering_setup(s::System, moves::Tuple, beta_vec::Vector{Float64}, L::Int)
    K = length(beta_vec)
    K >= 2 || throw(ArgumentError("tempering needs at least two inverse temperatures, got $K"))
    L >= 1 || throw(ArgumentError("ladders must be positive, got $L"))
    s.ensemble isa Canonical || throw(ArgumentError("a tempering batch holds canonical systems only"))
    worm_open(s) && throw(ArgumentError("a tempering batch requires closed configurations (Sector.Z)"))
    cumulative_weights(moves)
    all(m -> m isa Displace || m isa Reshape || m isa Permute, moves) ||
        throw(ArgumentError("a tempering batch applies Displace, Reshape and Permute only"))
    check_sector(s, moves)
    for β in beta_vec
        0 < β < Inf || throw(ArgumentError("all inverse temperatures must be positive and finite, got $β"))
        (MAX_IMAGES * s.L)^2 >= 4 * IMAGES_VANISH * s.λ * β ||
            throw(ArgumentError("the box side L = $(s.L) is too small for β = $β"))
        τ = β / s.M
        prepare_interaction(s.interaction, s.dim, τ, s.λ, s.L)
        check_pair_box(s.interaction, s.dim, s.L, τ, s.λ)
    end
    return nothing
end

function TemperingBatch(
        s::System, moves::Tuple, betas::AbstractVector{<:Real};
        ladders::Integer = 1,
    )
    beta_vec = Float64[Float64(b) for b in betas]
    L = Int(ladders)
    check_tempering_setup(s, moves, beta_vec, L)
    K = length(beta_vec)
    R = L * K
    systems = Vector{typeof(s)}(undef, R)
    copies = Vector{typeof(moves)}(undef, R)
    base_seed = rng_seed(s)
    for l in 1:L, k in 1:K
        c = (l - 1) * K + k
        systems[c] = reseeded(s, beta_vec[k], replica_seed(base_seed, c))
        copies[c] = duplicate(moves)
    end
    swap_key = reinterpret(UInt128, replica_seed(base_seed, R + 1)) % UInt64
    direction = zeros(Int, K, L)
    direction[1, :] .= 1
    walker = repeat(collect(1:K), 1, L)
    return TemperingBatch(
        systems, copies, beta_vec, L, swap_key,
        zeros(UInt64, K - 1, L), zeros(Int, K - 1, L), zeros(Int, K - 1, L), zeros(Float64, K - 1, L),
        direction, walker, zeros(Int, K, L), 0, 0, false,
    )
end

Base.length(tb::TemperingBatch) = length(tb.systems)
nchains(tb::TemperingBatch) = length(tb.systems)
chain(tb::TemperingBatch, c::Int) = tb.systems[c]

"""
    swap_rates(tb::TemperingBatch) -> Vector{Float64}

Observed swap acceptance rate for each adjacent inverse-temperature pair `(k, k + 1)`,
pooled across all ladders of `tb`. Returns `0.0` for a pair with no swap attempts yet.
"""
function swap_rates(tb::TemperingBatch)
    K = length(tb.betas)
    rates = Vector{Float64}(undef, K - 1)
    for k in 1:(K - 1)
        acc = 0
        att = 0
        for l in 1:(tb.ladders)
            acc += tb.swap_accepted[k, l]
            att += tb.swap_attempts[k, l]
        end
        rates[k] = att > 0 ? acc / att : 0.0
    end
    return rates
end

"""
    round_trips(tb::TemperingBatch) -> Int

Total number of completed round trips (`1 -> K -> 1`) summed across all ladders of `tb`, since
construction or since the last move of the inverse temperatures.
"""
round_trips(tb::TemperingBatch) = sum(tb.walker_trips)

"""
    replica_round_trips(tb::TemperingBatch) -> Matrix{Int}

Completed round trips of each configuration: entry `(w, l)` follows the configuration that
started on rung `w` of ladder `l`, over the same period as [`round_trips`](@ref).
"""
replica_round_trips(tb::TemperingBatch) = copy(tb.walker_trips)

"""
    round_trip_rate(tb::TemperingBatch) -> Float64

Round trips per swap round and ladder, `round_trips(tb) / (rounds * ladders)`, over the same
period as [`round_trips`](@ref). It is `0.0` before the first swap round.
"""
round_trip_rate(tb::TemperingBatch) = tb.rounds == 0 ? 0.0 : round_trips(tb) / (tb.rounds * tb.ladders)

# Pair attempts and acceptance-probability sums pooled over the ladders.
pooled_attempts(tb::TemperingBatch) = vec(sum(tb.swap_attempts; dims = 2))
pooled_probability(tb::TemperingBatch) = vec(sum(tb.swap_probability; dims = 2))

"""
    rejection_rates(tb::TemperingBatch) -> Vector{Float64}

Mean rejection probability `1 - E[min(1, e^Δ)]` of each adjacent inverse-temperature pair,
pooled across the ladders of `tb`; see [`rejection_rates`](@ref) for a [`Tempering`](@ref).
"""
rejection_rates(tb::TemperingBatch) = rejection_from_sums(pooled_probability(tb), pooled_attempts(tb))

"""
    communication_barrier(tb::TemperingBatch) -> Float64

The estimate `Λ = Σ_i r_i` of the communication barrier of the inverse-temperature ladder from
its [`rejection_rates`](@ref).
"""
communication_barrier(tb::TemperingBatch) = barrier(rejection_rates(tb))

"""
    predicted_round_trip_rate(tb::TemperingBatch) -> Float64

The DEO round trip rate `1 / (2 + 2 Σ_i r_i / (1 - r_i))` per swap round and ladder implied by
the measured [`rejection_rates`](@ref).
"""
predicted_round_trip_rate(tb::TemperingBatch) = predicted_rate(rejection_rates(tb))

"""
    ladder(tb::TemperingBatch) -> Vector{Float64}

The `K` inverse temperatures of the ladders of `tb`: the end points set by the caller and the
interior points as adapted so far.
"""
ladder(tb::TemperingBatch) = copy(tb.betas)

# ---------------------------------------------------------------------------------------------
# DEO swap moves

# Number of active disjoint pairs per ladder in a DEO round of given parity:
# parity == 0 proposes odd pairs k = 1, 3, ...; parity == 1 proposes even pairs k = 2, 4, ...
@inline deo_pair_count(K::Int, parity::Int) = parity == 0 ? (K ÷ 2) : ((K - 1) ÷ 2)

# Canonical parallel-tempering swap between adjacent slots (k, k + 1) in ladder l.
# Acceptance log-ratio:
#   Δ = ln W(X_{k+1}; β_k) + ln W(X_k; β_{k+1}) - ln W(X_k; β_k) - ln W(X_{k+1}; β_{k+1})
# The kinetic prefactors (4πλτ)^(-dNM/2) cancel identically at fixed N and M.
# Disjoint pairs within one DEO parity touch disjoint chains and at most one pair per ladder
# touches k == 1, so round-trip updates require no atomic operations.
function deo_swap_pair!(b::Chains, ts::TemperingState, l::Int, k::Int)
    c1 = (l - 1) * ts.K + k
    c2 = c1 + 1
    s1 = chain(b, c1)
    s2 = chain(b, c2)
    τ1, τ2 = s1.τ, s2.τ
    Δ1 = log_weight_ratio(s1, τ2, false)
    Δ = Δ1 == -Inf ? -Inf : Δ1 + log_weight_ratio(s2, τ1, false)
    stream_id = UInt64((l - 1) * (ts.K - 1) + k)
    rng = PhiloxStream(ts.swap_key, stream_id, view(ts.swap_counters, k, l))
    accepted = metropolis(rng, Δ)
    ts.swap_attempts[k, l] += 1
    ts.swap_probability[k, l] += Δ >= 0 ? 1.0 : exp(Δ)
    if accepted
        swap_configurations!(s1, s2)
        ts.swap_accepted[k, l] += 1
        d1 = ts.direction[k, l]
        d2 = ts.direction[k + 1, l]
        ts.direction[k, l] = d2
        ts.direction[k + 1, l] = d1
        w1 = ts.walker[k, l]
        ts.walker[k, l] = ts.walker[k + 1, l]
        ts.walker[k + 1, l] = w1
        if k == 1
            if d2 == -1
                ts.walker_trips[ts.walker[1, l], l] += 1
            end
            ts.direction[1, l] = 1
        end
        if k + 1 == ts.K
            if d1 == 1
                ts.direction[ts.K, l] = -1
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Batching, host loop, and public drivers

function tempering_chains(tb::TemperingBatch, observables::Tuple, executor::KernelEx)
    s = first(tb.systems)
    K, L = length(tb.betas), tb.ladders
    R = L * K
    betas_all = Vector{Float64}(undef, R)
    taus_all = Vector{Float64}(undef, R)
    for l in 1:L, k in 1:K
        c = (l - 1) * K + k
        betas_all[c] = tb.betas[k]
        taus_all[c] = tb.betas[k] / s.M
    end
    return build_chains(tb.systems, tb.moves, observables, executor, betas_all, taus_all)
end

function tempering_state(tb::TemperingBatch)
    return TemperingState(
        length(tb.betas), tb.ladders, tb.swap_key,
        copy(tb.swap_counters), copy(tb.swap_accepted), copy(tb.swap_attempts), copy(tb.swap_probability),
        copy(tb.direction), copy(tb.walker), copy(tb.walker_trips),
    )
end

function sweep_host!(b::Chains, cumulative::Tuple, rem::Int, tune::Bool)
    Threads.@threads for c in 1:nchains(b)
        sweep!(chain(b, c), chain_moves(b, c), cumulative, rem, (), typemax(Int), tune)
    end
    return nothing
end

function observe_host!(b::Chains)
    Threads.@threads for c in 1:nchains(b)
        s = chain(b, c)
        observe_all!(chain_observables(b, c), s, sector(s))
    end
    return nothing
end

function deo_swap_host!(b::Chains, ts::TemperingState, parity::Int, npairs::Int)
    Threads.@threads for idx in 1:(ts.L * npairs)
        l = (idx - 1) ÷ npairs + 1
        p = (idx - 1) % npairs + 1
        k = 2 * p - 1 + parity
        deo_swap_pair!(b, ts, l, k)
    end
    return nothing
end

function tempering_loop!(
        ::SingleDeviceKernelEx{HostLoop}, b::Chains, ts::TemperingState, cumulative::Tuple,
        steps::Int, every::Int, swap_every::Int, tune::Bool, observe::Bool, parity::Int,
    )
    done = 0
    next_obs = observe ? every : typemax(Int)
    next_swap = swap_every
    while done < steps
        next_stop = min(steps, min(next_obs, next_swap))
        rem = next_stop - done
        rem > 0 && sweep_host!(b, cumulative, rem, tune)
        done = next_stop
        if observe && done == next_obs
            observe_host!(b)
            next_obs += every
        end
        if done == next_swap
            npairs = deo_pair_count(ts.K, parity)
            npairs > 0 && deo_swap_host!(b, ts, parity, npairs)
            parity = 1 - parity
            next_swap += swap_every
        end
    end
    return parity
end
tempering_loop!(
    ex::KernelEx, ::Chains, ::TemperingState, ::Tuple,
    ::Int, ::Int, ::Int, ::Bool, ::Bool, ::Int,
) = throw(missing_extension(ex))

function check_tempering_executor(executor::AbstractExecutor)
    executor isa KernelEx || throw(unsupported_executor("TemperingBatch", executor))
    executor.topology isa SingleDevice ||
        throw(ArgumentError("TemperingBatch requires a single-device KernelEx executor, got $(typeof(executor))"))
    return nothing
end

function run_tempering!(
        tb::TemperingBatch, observables::Tuple, executor::SingleDeviceKernelEx,
        steps::Int, every::Int, swap_every::Int, tune::Bool,
    )
    b = to_device(executor, tempering_chains(tb, observables, executor))
    ts = to_device(executor, tempering_state(tb))
    parity = tempering_loop!(executor, b, ts, cumulative_weights(b.moves), steps, every, swap_every, tune, !isempty(observables), tb.parity)
    h = to_host(executor, b)
    ts_host = to_host(executor, ts)
    for c in 1:nchains(tb)
        copy_system!(tb.systems[c], chain(h, c))
        foreach(copy_move!, tb.moves[c], chain_moves(h, c))
    end
    copyto!(tb.swap_counters, ts_host.swap_counters)
    copyto!(tb.swap_accepted, ts_host.swap_accepted)
    copyto!(tb.swap_attempts, ts_host.swap_attempts)
    copyto!(tb.swap_probability, ts_host.swap_probability)
    copyto!(tb.direction, ts_host.direction)
    copyto!(tb.walker, ts_host.walker)
    copyto!(tb.walker_trips, ts_host.walker_trips)
    tb.rounds += steps ÷ swap_every
    tb.parity = parity
    return h
end

# Move the interior inverse temperatures to those of equal rejection rates measured since the last
# move, pooled over the ladders (docs/derivations.md §21); called from `thermalise!` only. A chain
# rebuilt at its new β keeps its configuration and moves, and its caches are refreshed at the new τ.
function adapt_betas!(tb::TemperingBatch)
    new = adapted_ladder(tb.betas, rejection_rates(tb))
    K = length(tb.betas)
    s = first(tb.systems)
    check_tempering_setup(s, first(tb.moves), new, tb.ladders)
    for l in 1:(tb.ladders), k in 2:(K - 1)
        c = (l - 1) * K + k
        old = tb.systems[c]
        tb.systems[c] = reseeded(old, new[k], Int128(rand(old.rng, UInt64)))
    end
    copyto!(tb.betas, new)
    fill!(tb.swap_attempts, 0)
    fill!(tb.swap_accepted, 0)
    fill!(tb.swap_probability, 0.0)
    fill!(tb.walker_trips, 0)
    tb.rounds = 0
    return nothing
end

"""
    thermalise!(tb::TemperingBatch; steps, swap_every = 10, executor = KernelEx(HostLoop()), adapt = 0)

Thermalise every chain of `tb` for `steps` Monte Carlo moves while tuning move sizes and
performing a deterministic even-odd (DEO) swap round every `swap_every` moves, entirely on
the device of `executor`. Returns `nothing`.

With `adapt = A > 0` the interior inverse temperatures move `A` times, from the
[`rejection_rates`](@ref) of the stage just run, with the end points and `K` fixed: `A` stages
of doubling length fill the first half of `steps` and the second half runs on the final ladder,
as for [`Tempering`](@ref). [`measure!`](@ref) never moves them, and `thermalise!` with
`adapt > 0` after a `measure!` throws an `ArgumentError`. Needs
`steps >= 4 (2^A - 1) swap_every`.
"""
function thermalise!(
        tb::TemperingBatch; steps::Integer, swap_every::Integer = 10,
        executor::AbstractExecutor = KernelEx(HostLoop()), adapt::Integer = 0,
    )
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    swap_every >= 1 || throw(ArgumentError("swap_every must be positive"))
    adapt >= 0 || throw(ArgumentError("adapt must be non-negative"))
    check_tempering_executor(executor)
    check_thermalise(first(tb.systems), first(tb.moves))
    adapt > 0 && tb.frozen &&
        throw(ArgumentError("the ladder is frozen: measure! has run, and the schedule moves only in thermalise! before it"))
    stages = adapt > 0 ? adaptation_stages(Int(steps), Int(swap_every), Int(adapt)) : Int[]
    for stage in stages
        run_tempering!(tb, (), executor, stage, typemax(Int), Int(swap_every), true)
        adapt_betas!(tb)
    end
    run_tempering!(tb, (), executor, Int(steps) - sum(stages), typemax(Int), Int(swap_every), true)
    return nothing
end

function check_tempering_observables(tb::TemperingBatch, observables_per_temp::AbstractVector, executor::KernelEx)
    K = length(tb.betas)
    length(observables_per_temp) == K ||
        throw(ArgumentError("expected $K observable tuples (one per temperature), got $(length(observables_per_temp))"))
    for k in 1:K
        obs = values(observables_per_temp[k])
        all(is_batchable_observable, obs) ||
            throw(ArgumentError("a tempering batch measures Z-sector observables only"))
        check_gpu_observables(obs, executor.backend)
        any(o -> o isa DensityITCF, obs) &&
            throw(ArgumentError("a tempering batch does not support DensityITCF (its time lag τ varies across temperatures)"))
        check_measure(tb.systems[k], tb.moves[k], obs)
    end
    return nothing
end

"""
    measure!(tb::TemperingBatch, observables_per_temp;
             steps, every = 10, swap_every = 10, executor = KernelEx(HostLoop()))

Run every chain of `tb` for `steps` Monte Carlo moves with frozen move sizes, sampling
observables every `every` moves and performing a DEO swap round every `swap_every` moves,
entirely on the device of `executor`. `observables_per_temp` is a vector of `K` observable
tuples (or named tuples), one per inverse temperature; at the end of the run, samples from
all `ladders` chains at temperature `k` are pooled into `observables_per_temp[k]`. Returns
`nothing`.
"""
function measure!(
        tb::TemperingBatch, observables_per_temp::AbstractVector{<:Tuple};
        steps::Integer, every::Integer = 10, swap_every::Integer = 10,
        executor::AbstractExecutor = KernelEx(HostLoop()),
    )
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    every >= 1 || throw(ArgumentError("every must be positive"))
    swap_every >= 1 || throw(ArgumentError("swap_every must be positive"))
    check_tempering_executor(executor)
    check_tempering_observables(tb, observables_per_temp, executor)
    tb.frozen = true
    h = run_tempering!(tb, first(observables_per_temp), executor, Int(steps), Int(every), Int(swap_every), false)
    K = length(tb.betas)
    for k in 1:K, l in 1:(tb.ladders)
        c = (l - 1) * K + k
        pool!(observables_per_temp[k], chain_observables(h, c))
    end
    return nothing
end

function measure!(
        tb::TemperingBatch, observables_per_temp::AbstractVector{<:NamedTuple};
        steps::Integer, every::Integer = 10, swap_every::Integer = 10,
        executor::AbstractExecutor = KernelEx(HostLoop()),
    )
    return measure!(tb, map(values, observables_per_temp); steps, every, swap_every, executor)
end
