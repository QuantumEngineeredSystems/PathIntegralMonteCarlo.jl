# GPU-resident batched non-reversible parallel tempering (DEO, Syed et al. 2022) on KernelEx.
# Runs L independent tempering ladders of K inverse temperatures side by side in one Chains
# batch of R = L * K chains, with per-chain β and τ arrays and device-side DEO swap kernels
# so that thermalise! and measure! perform zero host-device transfers during a run
# (docs/architecture/decisions/0092-gpu-tempering.md).

"""
Device-resident swap state for a [`TemperingBatch`](@ref), adapted alongside its [`Chains`](@ref)
storage so that DEO swaps execute in place on the device with zero host-device transfers during a
run: the Philox counters of the swap streams and the swap statistics the swaps record.
"""
struct TemperingState{U <: AbstractMatrix{UInt64}, S <: SwapStatistics}
    K::Int               # inverse temperatures per ladder
    L::Int               # independent ladders run side by side
    swap_key::UInt64     # Philox key for per-pair swap streams
    swap_counters::U     # (K - 1) × L: Philox block counter per adjacent pair
    stats::S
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
mutable struct TemperingBatch{S <: System, M <: Tuple} <: AbstractLadder
    const systems::Vector{S}
    const moves::Vector{M}
    const betas::Vector{Float64}
    const ladders::Int
    const swap_key::UInt64
    const swap_counters::Matrix{UInt64}
    const stats::SwapStatistics{Matrix{Int}, Matrix{Float64}}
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
    check_sector(sector(s), moves)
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
    return TemperingBatch(
        systems, copies, beta_vec, L, swap_key,
        zeros(UInt64, K - 1, L), SwapStatistics(K, L), 0, 0, false,
    )
end

Base.length(tb::TemperingBatch) = length(tb.systems)
nchains(tb::TemperingBatch) = length(tb.systems)
chain(tb::TemperingBatch, c::Int) = tb.systems[c]

"""
    ladder_points(tb::TemperingBatch)

The `K` inverse temperatures of the ladders of `tb`; see [`ladder_points`](@ref) for a `Tempering`.
"""
ladder_points(tb::TemperingBatch) = copy(tb.betas)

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
    Δ1 = cached_log_weight_ratio(s1, τ2, false)
    Δ = Δ1 == -Inf ? -Inf : Δ1 + cached_log_weight_ratio(s2, τ1, false)
    stream_id = UInt64((l - 1) * (ts.K - 1) + k)
    rng = PhiloxStream(ts.swap_key, stream_id, view(ts.swap_counters, k, l))
    accepted = metropolis(rng, Δ)
    record_swap!(ts.stats, l, k, acceptance_probability(Δ), accepted)
    accepted && swap_configurations!(s1, s2)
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
        copy(tb.swap_counters), copy(tb.stats),
    )
end

function sweep_host!(b::Chains, cumulative::Tuple, rem::Int, tune::Bool)
    Threads.@threads for c in 1:nchains(b)
        sweep!(chain(b, c), chain_moves(b, c), cumulative, rem, (), typemax(Int), tune, Inlined())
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
        tb::TemperingBatch, observables::Tuple, per_temp::AbstractVector{<:Tuple}, executor::SingleDeviceKernelEx,
        steps::Int, every::Int, swap_every::Int, tune::Bool,
    )
    host = tempering_chains(tb, observables, executor)
    K = length(tb.betas)
    # the chain of ladder l at temperature k goes on with the chain of its stream in the observables of that temperature
    for c in 1:nchains(host)
        isempty(per_temp) || load_chains!(chain_observables(host, c), per_temp[mod1(c, K)], (rng_seed(tb.systems[c]),))
    end
    b = to_device(executor, host)
    ts = to_device(executor, tempering_state(tb))
    parity = tempering_loop!(executor, b, ts, cumulative_weights(b.moves), steps, every, swap_every, tune, !isempty(observables), tb.parity)
    h = to_host(executor, b)
    ts_host = to_host(executor, ts)
    for c in 1:nchains(tb)
        copy_system!(tb.systems[c], chain(h, c))
        foreach(copy_move!, tb.moves[c], chain_moves(h, c))
    end
    copyto!(tb.swap_counters, ts_host.swap_counters)
    copyto!(tb.stats, ts_host.stats)
    tb.rounds += steps ÷ swap_every
    tb.parity = parity
    return h
end

check_adaptable(tb::TemperingBatch) =
    tb.frozen ? throw(ArgumentError("the ladder is frozen: measure! has run, and the points move only before it")) : nothing

# The interior chains at the new inverse temperatures, all built and checked before any is
# installed. The batch has no rung constructor, so a rung is a copy of its chain at the new β; it
# keeps what `carry_over!` says it keeps, as on a `Tempering`.
function rebuilt_rungs(tb::TemperingBatch, betas::Vector{Float64})
    check_tempering_setup(first(tb.systems), first(tb.moves), betas, tb.ladders)
    K = length(tb.betas)
    rungs = Vector{eltype(tb.systems)}(undef, tb.ladders * (K - 2))
    for l in 1:(tb.ladders), k in 2:(K - 1)
        old = tb.systems[(l - 1) * K + k]
        rungs[(l - 1) * (K - 2) + k - 1] = carry_over!(reseeded(old, betas[k], rng_seed(old)), old)
    end
    return rungs
end

function install_rungs!(tb::TemperingBatch, rungs::Vector, betas::Vector{Float64})
    K = length(tb.betas)
    for l in 1:(tb.ladders), k in 2:(K - 1)
        tb.systems[(l - 1) * K + k] = rungs[(l - 1) * (K - 2) + k - 1]
    end
    copyto!(tb.betas, betas)
    return nothing
end

# The ladder scalars of a checkpoint (state_io.jl): the inverse temperatures as adapted so far,
# the parity, round count and frozen flag, and the Philox counters of the swap streams.
function write_ladder(io::IO, tb::TemperingBatch)
    write_scalar(io, LADDER_BATCH)
    write_scalar(io, Int64(length(tb.betas)))
    write_scalar(io, Int64(tb.ladders))
    write_scalar(io, tb.swap_key)
    write_array(io, tb.betas)
    write_scalar(io, Int64(tb.parity))
    write_scalar(io, Int64(tb.rounds))
    write_flag(io, tb.frozen)
    write_array(io, tb.swap_counters)
    return nothing
end

function read_ladder!(io::IO, tb::TemperingBatch)
    read_scalar(io, UInt8) == LADDER_BATCH || throw(ArgumentError("the state is not of a TemperingBatch"))
    K = Int(read_scalar(io, Int64))
    L = Int(read_scalar(io, Int64))
    K == length(tb.betas) && L == tb.ladders ||
        throw(ArgumentError("the state holds $L ladders of $K rungs, the batch $(tb.ladders) of $(length(tb.betas))"))
    key = read_scalar(io, UInt64)
    key == tb.swap_key || throw(ArgumentError("the state was written by a batch of another seed: build it from the system of the same seed"))
    betas = read_array!(io, similar(tb.betas))
    check_points(betas)
    betas[1] === tb.betas[1] && betas[end] === tb.betas[end] ||
        throw(ArgumentError("the state has the end points $(betas[1]) and $(betas[end]), the batch $(tb.betas[1]) and $(tb.betas[end])"))
    parity = Int(read_scalar(io, Int64))
    parity in (0, 1) || throw(ArgumentError("invalid swap parity $parity in the ladder state"))
    rounds = Int(read_scalar(io, Int64))
    rounds >= 0 || throw(ArgumentError("invalid swap round count $rounds in the ladder state"))
    frozen = read_flag(io)
    counters = read_ladder_counters(io, tb.swap_counters)
    isequal(betas, tb.betas) || install_rungs!(tb, rebuilt_rungs(tb, betas), betas)
    tb.parity = parity
    tb.rounds = rounds
    tb.frozen = frozen
    copyto!(tb.swap_counters, counters)
    return nothing
end

"""
    thermalise!(tb::TemperingBatch; steps, swap_every = 10, executor = KernelEx(HostLoop()), adapt = 0)

Thermalise every chain of `tb` for `steps` Monte Carlo moves while tuning move sizes and
performing a deterministic even-odd (DEO) swap round every `swap_every` moves, entirely on
the device of `executor`. Returns `nothing`.

With `adapt = A > 0` the interior inverse temperatures move `A` times, with the end points and `K`
fixed, exactly as for [`Tempering`](@ref) (`A` stages of doubling length in the first half of
`steps`, each followed by [`adapt_ladder!`](@ref), the second half on the final ladder), pooling the
rejection rates over the ladders. It equalises the rejection rates, which maximises the DEO round
trip rate only if the rung at the end of the ladder draws independent samples between swap rounds,
which a PIMC rung does not; see the `Tempering` method of `thermalise!` and
docs/architecture/decisions/0143-adaptive-tempering.md for what that costs. [`measure!`](@ref)
never moves the points, and `adapt > 0` after a `measure!` throws an `ArgumentError`. Needs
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
    run_stage(n) = run_tempering!(tb, (), Tuple{}[], executor, n, typemax(Int), Int(swap_every), true)
    adapt == 0 ? run_stage(Int(steps)) : thermalise_adapting!(run_stage, tb, Int(steps), Int(swap_every), Int(adapt))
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
    h = run_tempering!(tb, first(observables_per_temp), observables_per_temp, executor, Int(steps), Int(every), Int(swap_every), false)
    K = length(tb.betas)
    for k in 1:K, l in 1:(tb.ladders)
        c = (l - 1) * K + k
        store_chains!(observables_per_temp[k], chain_observables(h, c))
    end
    return nothing
end

function run_checkpointed!(
        path::AbstractString,
        tb::TemperingBatch,
        observables_per_temp::AbstractVector;
        total_steps::Integer,
        chunk_steps::Integer,
        swap_every::Integer = 10,
        every::Integer = 10,
        wall_seconds::Real = Inf,
        completed_steps::Integer = 0,
        executor::AbstractExecutor = KernelEx(HostLoop()),
    )
    check_checkpointed(total_steps, chunk_steps, every, wall_seconds, completed_steps)
    check_swap_chunks(chunk_steps, swap_every)
    return checkpointed_loop(
        n -> measure!(tb, observables_per_temp; steps = n, every, swap_every, executor), () -> save_state(path, tb, observables_per_temp), identity,
        Int(total_steps), Int(chunk_steps), Float64(wall_seconds), Int(completed_steps),
    )
end

function measure!(
        tb::TemperingBatch, observables_per_temp::AbstractVector{<:NamedTuple};
        steps::Integer, every::Integer = 10, swap_every::Integer = 10,
        executor::AbstractExecutor = KernelEx(HostLoop()),
    )
    return measure!(tb, map(values, observables_per_temp); steps, every, swap_every, executor)
end
