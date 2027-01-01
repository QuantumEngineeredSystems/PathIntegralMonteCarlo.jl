# GPU-resident batched non-reversible parallel tempering (DEO, Syed et al. 2022) on KernelEx.
# Runs L independent tempering ladders of K rungs side by side in one Chains batch of R = L * K
# chains, with per-rung parameters and tables in Chains.setup and device-side DEO swap kernels
# so that thermalise! and measure! perform zero host-device transfers during a run
# (docs/architecture/decisions/0092-gpu-tempering.md, 0156-general-coordinate-tempering-batch.md).

"""
Device-resident swap state for a [`TemperingBatch`](@ref), adapted alongside its [`Chains`](@ref)
storage so that DEO swaps execute in place on the device with zero host-device transfers during a
run: the Philox counters of the swap streams and the swap statistics the swaps record.
"""
struct TemperingState{U <: AbstractMatrix{UInt64}, S <: SwapStatistics}
    K::Int               # rungs per ladder
    L::Int               # independent ladders run side by side
    swap_key::UInt64     # Philox key for per-pair swap streams
    swap_counters::U     # (K - 1) × L: Philox block counter per adjacent pair
    stats::S
end

to_device(::SingleDeviceKernelEx{HostLoop}, ts::TemperingState) = ts
to_host(::SingleDeviceKernelEx{HostLoop}, ts::TemperingState) = ts

# The rungs of a `TemperingBatch` built from one template system and a vector of inverse
# temperatures: only β and τ vary across rungs, so the batch shares the potential, interaction,
# action and ensemble directly.
struct BetaRungs
    points::Vector{Float64}
end

"""
    TemperingBatch(s::System, moves::Tuple, betas::AbstractVector{<:Real}; ladders = 1)
    TemperingBatch(build, moves::Tuple, points::AbstractVector{<:Real}; ladders = 1, seed)

`ladders` independent non-reversible parallel tempering (DEO) ladders of `K` rungs side by
side, holding `R = ladders * K` chains in total. Chain `c = (l - 1) * K + k` belongs to ladder
`l` at rung `k`.

The first form varies inverse temperature only: each chain starts from the configuration of `s`
at `betas[k]` (time step `τ = betas[k] / nslices(s)`) with its caches recomputed and its
generator seeded by [`replica_seed`](@ref)`(rng_seed(s), c)`. It requires an interaction valid
at every time step `betas[k] / M` (an interaction tabulated for a single τ, such as a prepared
[`ContactPropagator`](@ref PathIntegralMonteCarlo.ContactPropagator), is refused; use the
second form).

The second form runs a ladder along any coordinate `x` of the Hamiltonian or ensemble (an
inverse temperature with per-τ pair tables, an interaction strength or [`ScaledInteraction`](@ref),
an external potential depth, or a [`GrandCanonical`](@ref) chemical potential μ).
`build(x::Float64, seed::Int128)` returns the [`System`](@ref) at coordinate `x` with the
generator of `seed`, always of one concrete type, sharing `dim`, `M`, `cell`, `λ`, particle
capacity, pair-cache mode and table array shapes across rungs. `points` is the strictly monotone
vector of the `K` coordinates, and `seed` seeds the rungs through [`replica_seed`](@ref) and the
swap streams (optional, drawn from the operating system by default). `build` is called once per
rung; additional ladders share the immutable setup products of rung `k` with distinct seeds and
mutable buffers.

`moves` is a single tuple of batchable moves ([`Displace`](@ref), [`MultiTryDisplace`](@ref),
[`EventChainDisplace`](@ref), [`Reshape`](@ref), [`Permute`](@ref), [`Wind`](@ref),
[`DelayedAcceptance`](@ref), [`OpenClose`](@ref), [`AdvanceRecede`](@ref), [`Swap`](@ref)),
duplicated once per chain so each chain tunes its own move sizes and sector weight independently.

[`thermalise!`](@ref) and [`measure!`](@ref) move the batch to the device of a
[`KernelEx`](@ref) executor once, alternate Monte Carlo sweeps and deterministic even-odd
(DEO) adjacent-pair swaps entirely on the device with zero host-device transfers during the
run, and write the updated configurations, tuned move sizes and swap statistics back to the
host. Read swap acceptance rates with [`swap_rates`](@ref) and completed round trips with
[`round_trips`](@ref); the other diagnostics of [`Tempering`](@ref) read the same way.
[`thermalise!`](@ref) with `adapt > 0` moves the interior coordinates so that every adjacent
pair rejects equally (pooled over the ladders), with the two end points and `K` fixed.
"""
mutable struct TemperingBatch{S <: System, M <: Tuple, R} <: AbstractLadder
    const systems::Vector{S}
    const moves::Vector{M}
    const rungs::R                       # BetaRungs or BuiltRungs{B}
    const ladders::Int
    const swap_key::UInt64
    const swap_counters::Matrix{UInt64}
    const stats::SwapStatistics{Matrix{Int}, Matrix{Float64}}
    rounds::Int
    parity::Int
    frozen::Bool
end

function check_tempering_moves(moves::Tuple)
    cumulative_weights(moves)
    all(is_batchable_move, moves) ||
        throw(ArgumentError("a tempering batch applies Displace, MultiTryDisplace, EventChainDisplace, Reshape, EndReshape, Permute, Wind, DelayedAcceptance, OpenClose, AdvanceRecede and Swap only"))
    return nothing
end

function check_tempering_setup(s::System, moves::Tuple, beta_vec::Vector{Float64}, L::Int)
    K = length(beta_vec)
    K >= 2 || throw(ArgumentError("tempering needs at least two inverse temperatures, got $K"))
    check_points(beta_vec)
    L >= 1 || throw(ArgumentError("ladders must be positive, got $L"))
    check_tempering_moves(moves)
    check_thermalise(s, moves)
    cell = s.cell
    L_min = min_periodic_length(cell)
    M_links = link_count(s)
    for β in beta_vec
        0 < β < Inf || throw(ArgumentError("all inverse temperatures must be positive and finite, got $β"))
        (MAX_IMAGES * L_min)^2 >= 4 * IMAGES_VANISH * s.λ * β ||
            throw(ArgumentError("the shortest box side L = $L_min is too small for β = $β"))
        τ = β / M_links
        U_rung = prepare_interaction(s.interaction, s.dim, τ, s.λ, cell)
        has_tau_table(U_rung) || U_rung === s.interaction || same_model(U_rung, s.interaction) ||
            throw(ArgumentError("$(nameof(typeof(U_rung))) prepares another interaction for the time step of β = $β, while the rungs of a ladder in β share one: build each rung, TemperingBatch((β, seed) -> System(...), moves, betas)"))
        check_pair_box(U_rung, cell, τ, s.λ)
        rung_facts = SystemFacts(
            s.potential, U_rung, s.action, s.time, s.dim, s.M, β, τ, s.cell, s.λ,
            capacity(s), fixed_particle_number(s),
            fixed_particle_number(s) ? 0.0 : chemical_potential(s), sector(s), state_limit(s.state),
        )
        check_moves_all(moves, rung_facts)
    end
    return nothing
end

function check_batch_rungs(rungs::AbstractVector{S}) where {S <: System}
    K = length(rungs)
    K >= 2 || throw(ArgumentError("tempering needs at least 2 rungs, got $K"))
    s1 = first(rungs)
    for k in 2:K
        sk = rungs[k]
        sk.dim == s1.dim || throw(ArgumentError("rung $k has dim = $(sk.dim), expected $(s1.dim)"))
        sk.M == s1.M || throw(ArgumentError("rung $k has M = $(sk.M), expected $(s1.M)"))
        sk.cell == s1.cell || throw(ArgumentError("rung $k has cell = $(sk.cell), expected $(s1.cell)"))
        sk.λ == s1.λ || throw(ArgumentError("rung $k has λ = $(sk.λ), expected $(s1.λ)"))
        capacity(sk) == capacity(s1) ||
            throw(ArgumentError("rung $k has capacity $(capacity(sk)), expected $(capacity(s1))"))
        pair_cached(sk) == pair_cached(s1) ||
            throw(ArgumentError("rung $k has cache_pairs = $(pair_cached(sk)), expected $(pair_cached(s1))"))
    end
    pack_setup(rungs)
    return nothing
end

function pack_setup(rungs::Vector{S}) where {S <: System}
    return (
        pack_rung_slot([s.β for s in rungs]),
        pack_rung_slot([s.τ for s in rungs]),
        pack_rung_slot([s.potential for s in rungs]),
        pack_rung_slot([s.interaction for s in rungs]),
        pack_rung_slot([s.action for s in rungs]),
        pack_rung_slot([s.ensemble for s in rungs]),
        pack_rung_slot([s.time for s in rungs]),
    )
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
        systems, copies, BetaRungs(beta_vec), L, swap_key,
        zeros(UInt64, K - 1, L), SwapStatistics(K, L), 0, 0, false,
    )
end

function TemperingBatch(
        build::B, moves::Tuple, points::AbstractVector{<:Real};
        ladders::Integer = 1,
        seed::Integer = rand(RandomDevice(), UInt64),
    ) where {B}
    x = Float64[Float64(v) for v in points]
    K = length(x)
    K >= 2 || throw(ArgumentError("tempering needs at least 2 rungs, got $K"))
    check_points(x)
    L = Int(ladders)
    L >= 1 || throw(ArgumentError("ladders must be positive, got $L"))
    typemin(Int128) <= seed <= typemax(Int128) || throw(ArgumentError("seed must fit in an Int128"))
    check_tempering_moves(moves)
    rung_seed = Int128(seed)
    built = [build(x[k], replica_seed(rung_seed, k)) for k in 1:K]
    all(s -> s isa System, built) || throw(ArgumentError("build must return a System"))
    S = typeof(first(built))
    all(s -> s isa S, built) ||
        throw(ArgumentError("build returned systems of different types: the rungs must share one concrete type"))
    base = Vector{S}(built)
    check_batch_rungs(base)
    R = L * K
    systems = Vector{S}(undef, R)
    copies = Vector{typeof(moves)}(undef, R)
    for k in 1:K
        systems[k] = base[k]
        copies[k] = duplicate(moves)
    end
    for l in 2:L, k in 1:K
        c = (l - 1) * K + k
        systems[c] = reseeded(base[k], replica_seed(rung_seed, c))
        copies[c] = duplicate(moves)
    end
    swap_key = reinterpret(UInt128, replica_seed(rung_seed, R + 1)) % UInt64
    return TemperingBatch(
        systems, copies, BuiltRungs(build, x, rung_seed), L, swap_key,
        zeros(UInt64, K - 1, L), SwapStatistics(K, L), 0, 0, false,
    )
end

Base.length(tb::TemperingBatch) = length(tb.systems)
nchains(tb::TemperingBatch) = length(tb.systems)
chain(tb::TemperingBatch, c::Int) = tb.systems[c]

"""
    ladder_points(tb::TemperingBatch)

The `K` coordinates of the ladders of `tb`; see [`ladder_points`](@ref) for a `Tempering`.
"""
ladder_points(tb::TemperingBatch) = copy(tb.rungs.points)

# ---------------------------------------------------------------------------------------------
# DEO swap moves

# Number of active disjoint pairs per ladder in a DEO round of given parity:
# parity == 0 proposes odd pairs k = 1, 3, ...; parity == 1 proposes even pairs k = 2, 4, ...
@inline deo_pair_count(K::Int, parity::Int) = parity == 0 ? (K ÷ 2) : ((K - 1) ÷ 2)

# Parallel-tempering swap between adjacent slots (k, k + 1) in ladder l (docs/derivations.md §21).
# Acceptance log-ratio:
#   Δ = ln[π_k(X_{k+1}) π_{k+1}(X_k) / (π_k(X_k) π_{k+1}(X_{k+1}))]
# For canonical closed β-only pairs sharing potential, interaction and action, the kinetic
# prefactors (4πλτ)^(-dNM/2) cancel identically and `cached_log_weight_ratio` evaluates Δ from
# the potential cache; all other pairs (per-τ tables, interaction/potential/μ ladders, open worms)
# evaluate the general `log_weight_ratio` of both configurations.
# Disjoint pairs within one DEO parity touch disjoint chains and at most one pair per ladder
# touches k == 1, so round-trip updates require no atomic operations.
function deo_swap_pair!(b::Chains, ts::TemperingState, l::Int, k::Int)
    c1 = (l - 1) * ts.K + k
    c2 = c1 + 1
    s1 = chain(b, c1)
    s2 = chain(b, c2)
    stream_id = UInt64((l - 1) * (ts.K - 1) + k)
    rng = PhiloxStream(ts.swap_key, stream_id, view(ts.swap_counters, k, l))
    if !has_worm(b.moves) && s1.ensemble isa Canonical &&
            !(b.setup.potential isa RungSlot) && !(b.setup.interaction isa RungSlot) && !(b.setup.action isa RungSlot) &&
            !(b.setup.time isa RungSlot)
        Δ1 = cached_log_weight_ratio(s1, s2.τ, s1.interaction, 0)
        Δ = Δ1 == -Inf ? -Inf : Δ1 + cached_log_weight_ratio(s2, s1.τ, s2.interaction, 0)
        accepted = metropolis(rng, Δ)
        record_swap!(ts.stats, l, k, acceptance_probability(Δ), accepted)
        accepted && swap_configurations!(s1, s2)
    else
        m1 = chain_moves(b, c1)
        m2 = chain_moves(b, c2)
        Δ1 = log_weight_ratio(s1, m1, s2, m2)
        Δ = Δ1 == -Inf ? -Inf : Δ1 + log_weight_ratio(s2, m2, s1, m1)
        accepted = metropolis(rng, Δ)
        record_swap!(ts.stats, l, k, acceptance_probability(Δ), accepted)
        accepted && swap_configurations!(s1, m1, s2, m2)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Batching, host loop, and public drivers

# The interaction of the rungs of a ladder in β: one per rung for a table of the time step, and else the one they share
# (`check_tempering_setup`).
@inline beta_rung_interaction(::Val{false}, s::System, ::Vector, ::Int) = s.interaction
@inline beta_rung_interaction(::Val{true}, ::System, systems::Vector, K::Int) =
    pack_rung_slot([systems[k].interaction for k in 1:K])

function tempering_setup(tb::TemperingBatch{<:System, <:Tuple, BetaRungs})
    s = first(tb.systems)
    K, L = length(tb.rungs.points), tb.ladders
    R = L * K
    betas_all = Vector{Float64}(undef, R)
    taus_all = Vector{Float64}(undef, R)
    M_links = link_count(s)
    for l in 1:L, k in 1:K
        c = (l - 1) * K + k
        betas_all[c] = tb.rungs.points[k]
        taus_all[c] = tb.rungs.points[k] / M_links
    end
    inter = beta_rung_interaction(Val(has_tau_table(typeof(s.interaction))), s, tb.systems, K)
    return betas_all, taus_all, s.potential, inter, s.action, s.ensemble, s.time
end

function tempering_setup(tb::TemperingBatch{<:System, <:Tuple, <:BuiltRungs})
    K = length(tb.rungs.points)
    return pack_setup(tb.systems[1:K])
end

# The chain of ladder l at rung k measures copies of the observables `per_rung[k]` of its rung.
function tempering_chains(tb::TemperingBatch, per_rung::AbstractVector{<:Tuple}, executor::KernelEx)
    K, R = length(tb.rungs.points), length(tb.systems)
    β, τ, potential, interaction, action, ensemble, time = tempering_setup(tb)
    return build_chains(
        tb.systems, tb.moves, [per_rung[mod1(c, K)] for c in 1:R], executor,
        β, τ, potential, interaction, action, ensemble, time,
    )
end

function tempering_state(tb::TemperingBatch)
    return TemperingState(
        length(tb.rungs.points), tb.ladders, tb.swap_key,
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
        observe_all!(chain_observables(b, c), observing(s), sector(s))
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
        tb::TemperingBatch, per_rung::AbstractVector{<:Tuple}, executor::SingleDeviceKernelEx,
        steps::Int, every::Int, swap_every::Int, tune::Bool,
    )
    check_kernel_time(first(tb.systems), executor)
    tune && foreach(resume_all!, tb.moves)
    host = tempering_chains(tb, per_rung, executor)
    K = length(tb.rungs.points)
    # the chain of ladder l at rung k goes on with the chain of its stream in the observables of that rung
    for c in 1:nchains(host)
        load_chains!(chain_observables(host, c), per_rung[mod1(c, K)], (chain_label(tb.systems[c]),))
    end
    b = to_device(executor, host)
    ts = to_device(executor, tempering_state(tb))
    parity = tempering_loop!(executor, b, ts, cumulative_weights(b.moves), steps, every, swap_every, tune, !isempty(first(per_rung)), tb.parity)
    h = to_host(executor, b)
    ts_host = to_host(executor, ts)
    for c in 1:nchains(tb)
        copy_system!(tb.systems[c], chain(h, c))
        copyto!(tb.systems[c].cells.paths, chain(h, c).cells.paths)
        copy_moves!(tb.moves[c], chain_moves(h, c))
        tune && settle_all!(tb.moves[c])
    end
    copyto!(tb.swap_counters, ts_host.swap_counters)
    copyto!(tb.stats, ts_host.stats)
    tb.rounds += steps ÷ swap_every
    tb.parity = parity
    return h
end

check_adaptable(tb::TemperingBatch) =
    tb.frozen ? throw(ArgumentError("the ladder is frozen: measure! has run, and the points move only before it")) : nothing

# The interior chains at the new coordinates, all built and checked before any is installed.
# Every rebuilt rung keeps what `carry_over!` says it keeps, as on a `Tempering`.
function rebuilt_rungs(tb::TemperingBatch{S, M, BetaRungs}, betas::Vector{Float64}) where {S <: System, M <: Tuple}
    check_tempering_setup(first(tb.systems), first(tb.moves), betas, tb.ladders)
    K = length(tb.rungs.points)
    rungs = Vector{S}(undef, tb.ladders * (K - 2))
    for l in 1:(tb.ladders), k in 2:(K - 1)
        old = tb.systems[(l - 1) * K + k]
        rungs[(l - 1) * (K - 2) + k - 1] = carry_over!(reseeded(old, betas[k], rng_seed(old)), old)
    end
    return rungs
end

function rebuilt_rungs(tb::TemperingBatch{S, M, <:BuiltRungs}, points::Vector{Float64}) where {S <: System, M <: Tuple}
    K = length(tb.rungs.points)
    base = Vector{S}(undef, K)
    base[1] = tb.systems[1]
    base[K] = tb.systems[K]
    for k in 2:(K - 1)
        rung = tb.rungs.build(points[k], replica_seed(tb.rungs.seed, k))
        rung isa S ||
            throw(ArgumentError("build returned a $(typeof(rung)) at coordinate $(points[k]) and a $S before: the rungs must share one concrete type"))
        base[k] = rung
    end
    check_batch_rungs(base)
    for k in 2:(K - 1)
        check_thermalise(base[k], tb.moves[k])
    end
    rungs = Vector{S}(undef, tb.ladders * (K - 2))
    for k in 2:(K - 1)
        rungs[k - 1] = carry_over!(base[k], tb.systems[k])
        for l in 2:(tb.ladders)
            old = tb.systems[(l - 1) * K + k]
            rungs[(l - 1) * (K - 2) + k - 1] = carry_over!(reseeded(base[k], rng_seed(old)), old)
        end
    end
    return rungs
end

function install_rungs!(tb::TemperingBatch, rungs::Vector, points::Vector{Float64})
    K = length(tb.rungs.points)
    for l in 1:(tb.ladders), k in 2:(K - 1)
        tb.systems[(l - 1) * K + k] = rungs[(l - 1) * (K - 2) + k - 1]
    end
    copyto!(tb.rungs.points, points)
    return nothing
end

# The ladder scalars of a checkpoint (state_io.jl): the rung coordinates as adapted so far,
# the parity, round count and frozen flag, and the Philox counters of the swap streams.
function write_ladder(io::IO, tb::TemperingBatch)
    write_scalar(io, LADDER_BATCH)
    write_scalar(io, Int64(length(tb.rungs.points)))
    write_scalar(io, Int64(tb.ladders))
    write_scalar(io, tb.swap_key)
    write_array(io, tb.rungs.points)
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
    K == length(tb.rungs.points) && L == tb.ladders ||
        throw(ArgumentError("the state holds $L ladders of $K rungs, the batch $(tb.ladders) of $(length(tb.rungs.points))"))
    key = read_scalar(io, UInt64)
    key == tb.swap_key || throw(ArgumentError("the state was written by a batch of another seed: build it from the same seed"))
    points = read_array!(io, similar(tb.rungs.points))
    check_points(points)
    points[1] === tb.rungs.points[1] && points[end] === tb.rungs.points[end] ||
        throw(ArgumentError("the state has the end points $(points[1]) and $(points[end]), the batch $(tb.rungs.points[1]) and $(tb.rungs.points[end])"))
    parity = Int(read_scalar(io, Int64))
    parity in (0, 1) || throw(ArgumentError("invalid swap parity $parity in the ladder state"))
    rounds = Int(read_scalar(io, Int64))
    rounds >= 0 || throw(ArgumentError("invalid swap round count $rounds in the ladder state"))
    frozen = read_flag(io)
    counters = read_ladder_counters(io, tb.swap_counters)
    isequal(points, tb.rungs.points) || install_rungs!(tb, rebuilt_rungs(tb, points), points)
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

With `adapt = A > 0` the interior coordinates move `A` times, with the end points and `K`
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
    K = length(tb.rungs.points)
    for k in 1:K
        check_thermalise(tb.systems[k], tb.moves[k])
    end
    run_stage(n) = run_tempering!(tb, fill((), K), executor, n, typemax(Int), Int(swap_every), true)
    adapt == 0 ? run_stage(Int(steps)) : thermalise_adapting!(run_stage, tb, Int(steps), Int(swap_every), Int(adapt))
    return nothing
end

function check_tempering_observables(tb::TemperingBatch, observables_per_rung::AbstractVector, executor::KernelEx)
    K = length(tb.rungs.points)
    length(observables_per_rung) == K ||
        throw(ArgumentError("expected $K observable tuples (one per rung), got $(length(observables_per_rung))"))
    isconcretetype(eltype(observables_per_rung)) ||
        throw(ArgumentError("the observable tuples of the rungs must be of one type, position by position"))
    check_batched_observables(observables_per_rung)
    for k in 1:K
        check_measure(tb.systems[k], tb.moves[k], values(fresh(observables_per_rung[k], tb.moves[k])))
    end
    for c in (K + 1):nchains(tb)
        check_tuned_all(tb.moves[c])
    end
    return nothing
end

"""
    measure!(tb::TemperingBatch, observables_per_rung;
             steps, every = 10, swap_every = 10, executor = KernelEx(HostLoop()))

Run every chain of `tb` for `steps` Monte Carlo moves with frozen move sizes, sampling
observables every `every` moves and performing a DEO swap round every `swap_every` moves,
entirely on the device of `executor`. `observables_per_rung` is a vector of `K` observable
tuples (or named tuples), one per rung; at the end of the run, samples from all `ladders`
chains at rung `k` are pooled into `observables_per_rung[k]`. Returns `nothing`.
"""
function measure!(
        tb::TemperingBatch, observables_per_rung::AbstractVector{<:Tuple};
        steps::Integer, every::Integer = 10, swap_every::Integer = 10,
        executor::AbstractExecutor = KernelEx(HostLoop()),
    )
    steps >= 0 || throw(ArgumentError("steps must be non-negative"))
    every >= 1 || throw(ArgumentError("every must be positive"))
    swap_every >= 1 || throw(ArgumentError("swap_every must be positive"))
    check_tempering_executor(executor)
    check_tempering_observables(tb, observables_per_rung, executor)
    tb.frozen = true
    h = run_tempering!(tb, observables_per_rung, executor, Int(steps), Int(every), Int(swap_every), false)
    K = length(tb.rungs.points)
    for k in 1:K, l in 1:(tb.ladders)
        c = (l - 1) * K + k
        store_chains!(observables_per_rung[k], chain_observables(h, c))
    end
    return nothing
end

function run_checkpointed!(
        path::AbstractString,
        tb::TemperingBatch,
        observables_per_rung::AbstractVector;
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
    foreach(check_checkpointable, observables_per_rung)
    return checkpointed_loop(
        n -> measure!(tb, observables_per_rung; steps = n, every, swap_every, executor), () -> save_state(path, tb, observables_per_rung), identity,
        Int(total_steps), Int(chunk_steps), Float64(wall_seconds), Int(completed_steps),
    )
end

function measure!(
        tb::TemperingBatch, observables_per_rung::AbstractVector{<:NamedTuple};
        steps::Integer, every::Integer = 10, swap_every::Integer = 10,
        executor::AbstractExecutor = KernelEx(HostLoop()),
    )
    return measure!(tb, map(values, observables_per_rung); steps, every, swap_every, executor)
end

# ---------------------------------------------------------------------------------------------
# `Tempering` on `KernelEx` and `CheckerboardEx` (ADR 0158):
# Reuses `pack_setup`, `build_chains`, `TemperingState` (L = 1, keyed by `ladder_key(t.seed)`
# so the DEO swap Philox streams match `SerialEx`/`ThreadedEx`/`MPIEx`), and the device-side
# `tempering_loop!` / `tempering_checkerboard_loop!`.

same_static_move(a::Displace, b::Displace) = a.weight == b.weight
same_static_move(a::MultiTryDisplace, b::MultiTryDisplace) = a.trials == b.trials && a.weight == b.weight
same_static_move(a::EventChainDisplace, b::EventChainDisplace) = a.chain_length == b.chain_length && a.weight == b.weight
same_static_move(a::Reshape, b::Reshape) =
    a.weight == b.weight && a.target_low == b.target_low && a.target_high == b.target_high && a.scale == b.scale
same_static_move(a::EndReshape, b::EndReshape) =
    a.weight == b.weight && a.target_low == b.target_low && a.target_high == b.target_high && a.scale == b.scale
same_static_move(a::Permute, b::Permute) = a.slices == b.slices && a.weight == b.weight && a.cutoff == b.cutoff
same_static_move(a::Wind, b::Wind) = a.weight == b.weight
same_static_move(a::DelayedAcceptance, b::DelayedAcceptance) =
    a.weight == b.weight && same_screen(a.screen, b.screen) && same_static_move(a.move, b.move)
same_screen(a::ShortRangeScreen, b::ShortRangeScreen) = a.rcut == b.rcut
same_screen(a::CoarseSliceScreen, b::CoarseSliceScreen) = a.stride == b.stride
same_screen(a::CoarseInteractionScreen, b::CoarseInteractionScreen) =
    a.stride == b.stride && same_model(a.interaction, b.interaction)
same_screen(::AbstractScreen, ::AbstractScreen) = false
same_static_tail(::AnalyticTail, ::AnalyticTail) = true
same_static_tail(a::AdaptiveTail, b::AdaptiveTail) =
    a.dim == b.dim && a.nbins == b.nbins && a.floor == b.floor && a.smoothing == b.smoothing
same_static_tail(::AbstractTailDensity, ::AbstractTailDensity) = false

same_static_move(a::OpenClose, b::OpenClose) = a.slices == b.slices && a.weight == b.weight && same_static_tail(a.tail, b.tail)
same_static_move(a::AdvanceRecede, b::AdvanceRecede) = a.slices == b.slices && a.weight == b.weight
same_static_move(a::Swap, b::Swap) = a.slices == b.slices && a.weight == b.weight && a.cutoff == b.cutoff
same_static_move(::Any, ::Any) = false

same_static_moves(::Tuple{}, ::Tuple{}) = true
same_static_moves(a::Tuple, b::Tuple) =
    same_static_move(first(a), first(b)) && same_static_moves(Base.tail(a), Base.tail(b))

function check_tempering_kernel_moves(moves_list::Vector{<:Tuple})
    m1 = first(moves_list)
    check_tempering_moves(m1)
    for k in 2:length(moves_list)
        same_static_moves(m1, moves_list[k]) ||
            throw(ArgumentError("Tempering on KernelEx requires all rungs to share the same static move parameters (weights, windows, trials, cutoffs)"))
    end
    return nothing
end

function tempering_state(t::Tempering)
    K = length(t)
    return TemperingState(K, 1, ladder_key(t.seed), reshape(copy(t.swap_counters), K - 1, 1), copy(t.stats))
end

function run_tempering_kernel!(
        t::Tempering, per_rung::Vector{O}, executor::SingleDeviceKernelEx,
        steps::Int, every::Int, swap_every::Int, tune::Bool,
    ) where {O <: Tuple}
    K = length(t)
    check_batch_rungs(t.systems)
    check_tempering_kernel_moves(t.moves)
    check_kernel_time(first(t.systems), executor)
    if tune
        for i in 1:K
            check_thermalise(t.systems[i], t.moves[i])
        end
        foreach(resume_all!, t.moves)
    else
        isconcretetype(O) ||
            throw(ArgumentError("the observable tuples of the rungs must be of one type, position by position"))
        for i in 1:K
            check_measure(t.systems[i], t.moves[i], per_rung[i])
        end
        check_batched_observables(per_rung)
    end
    β, τ, potential, interaction, action, ensemble, time = pack_setup(t.systems)
    host = build_chains(t.systems, t.moves, per_rung, executor, β, τ, potential, interaction, action, ensemble, time)
    observe = !tune && !isempty(first(per_rung))
    if observe
        for i in 1:K
            load_chains!(chain_observables(host, i), per_rung[i], (chain_label(t.systems[i]),))
        end
    end
    b = to_device(executor, host)
    ts = to_device(executor, tempering_state(t))
    parity = tempering_loop!(executor, b, ts, cumulative_weights(b.moves), steps, every, swap_every, tune, observe, t.even ? 0 : 1)
    h = to_host(executor, b)
    ts_host = to_host(executor, ts)
    for i in 1:K
        copy_system!(t.systems[i], chain(h, i))
        copyto!(t.systems[i].cells.paths, chain(h, i).cells.paths)
        copy_moves!(t.moves[i], chain_moves(h, i))
        tune && settle_all!(t.moves[i])
    end
    copyto!(t.swap_counters, vec(ts_host.swap_counters))
    copyto!(t.stats, ts_host.stats)
    t.rounds += steps ÷ swap_every
    t.even = parity == 0
    return h
end

function run_tempering_thermalise!(t::Tempering, steps::Int, swap_every::Int, executor::SingleDeviceKernelEx)
    run_tempering_kernel!(t, fill((), length(t)), executor, steps, typemax(Int), swap_every, true)
    return nothing
end

function run_tempering_measure!(
        t::Tempering, obs::Vector{O}, steps::Int, swap_every::Int, every::Int, executor::SingleDeviceKernelEx,
    ) where {O <: Tuple}
    h = run_tempering_kernel!(t, obs, executor, steps, every, swap_every, false)
    for i in 1:length(t)
        store_chains!(obs[i], chain_observables(h, i))
    end
    return nothing
end

run_tempering_thermalise!(::Tempering, ::Int, ::Int, executor::MultiDeviceKernelEx) =
    throw(ArgumentError("Tempering requires a single-device KernelEx executor, got $(typeof(executor))"))
run_tempering_measure!(::Tempering, ::Vector{<:Tuple}, ::Int, ::Int, ::Int, executor::MultiDeviceKernelEx) =
    throw(ArgumentError("Tempering requires a single-device KernelEx executor, got $(typeof(executor))"))

function sync_checkerboard_caches_host!(b::Chains)
    Threads.@threads for c in 1:nchains(b)
        cb_sync_system_caches!(chain(b, c))
    end
    return nothing
end

function tempering_checkerboard_host!(
        executor::CheckerboardEx{HostLoop}, b::Chains, cb::CheckerboardState, ts::TemperingState,
        steps::Int, every::Int, swap_every::Int, tune::Bool, observe::Bool, parity::Int, ::Val{D},
    ) where {D}
    grid = CheckerboardGrid{D}(cb)
    key = split64(b.key)
    for sw in 1:steps
        cb_sweep_step_host!(executor, b, cb, sw, key, grid, every, tune, observe, Val(D))
        if sw % swap_every == 0
            npairs = deo_pair_count(ts.K, parity)
            if npairs > 0
                sync_checkerboard_caches_host!(b)
                deo_swap_host!(b, ts, parity, npairs)
            end
            parity = 1 - parity
        end
    end
    return parity
end

function tempering_checkerboard_loop!(
        executor::CheckerboardEx{HostLoop}, b::Chains, cb::CheckerboardState, ts::TemperingState,
        steps::Int, every::Int, swap_every::Int, tune::Bool, observe::Bool, parity::Int,
    )
    D = b.setup.dim
    if D == 2
        return tempering_checkerboard_host!(executor, b, cb, ts, steps, every, swap_every, tune, observe, parity, Val(2))
    elseif D == 3
        return tempering_checkerboard_host!(executor, b, cb, ts, steps, every, swap_every, tune, observe, parity, Val(3))
    end
    return tempering_checkerboard_host!(executor, b, cb, ts, steps, every, swap_every, tune, observe, parity, Val(1))
end
tempering_checkerboard_loop!(
    executor::CheckerboardEx, ::Chains, ::CheckerboardState, ::TemperingState,
    ::Int, ::Int, ::Int, ::Bool, ::Bool, ::Int,
) = throw(missing_extension(executor))

function run_tempering_checkerboard!(
        t::Tempering, per_rung::Vector{O}, executor::CheckerboardEx,
        steps::Int, every::Int, swap_every::Int, tune::Bool,
    ) where {O <: Tuple}
    K = length(t)
    check_batch_rungs(t.systems)
    check_tempering_kernel_moves(t.moves)
    if tune
        for i in 1:K
            check_thermalise(t.systems[i], t.moves[i])
        end
    else
        isconcretetype(O) ||
            throw(ArgumentError("the observable tuples of the rungs must be of one type, position by position"))
        for i in 1:K
            check_measure(t.systems[i], t.moves[i], per_rung[i])
        end
        check_batched_observables(per_rung)
    end
    check_checkerboard(t.systems, t.moves, executor)
    if tune
        for i in 1:K
            resume_all!(t.moves[i])
        end
    end
    β, τ, potential, interaction, action, ensemble, time = pack_setup(t.systems)
    # Checkerboard passes do not update `s.pairs` or `s.cells`/`s.radius`; leaving `s.pairs`
    # empty and refreshing bounds/cells before each DEO swap round ensures `deo_swap_pair!`
    # evaluates exact pair actions directly from `s.r` without reading stale caches.
    host = build_chains(
        t.systems, t.moves, per_rung, KernelEx(HostLoop(); layout = executor.layout, shared_choices = false),
        β, τ, potential, interaction, action, ensemble, time;
        keep_pair_cache = false,
    )
    observe = !tune && !isempty(first(per_rung))
    if observe
        for i in 1:K
            load_chains!(chain_observables(host, i), per_rung[i], (chain_label(t.systems[i]),))
        end
    end
    cb_host = CheckerboardState(t.systems, t.moves, first(per_rung), executor)
    b = to_device(executor, host)
    cb = to_device(executor, cb_host)
    ts = to_device(executor, tempering_state(t))
    parity = tempering_checkerboard_loop!(executor, b, cb, ts, steps, every, swap_every, tune, observe, t.even ? 0 : 1)
    h = to_host(executor, b)
    cb_out = to_host(executor, cb)
    ts_out = to_host(executor, ts)
    for i in 1:K
        dst = t.systems[i]
        src = chain(h, i)
        copy_configuration!(dst, src)
        set_observer_base!(dst.state, observer_base(src.state))
        set_observer_stop!(dst.state, observer_stop(src.state))
        writeback_cb_step!(t.moves[i], cb_out.step[i])
        cb_record_attempts!(t.moves[i], cb_out, i)
        cb_writeback_worm!(t.moves[i], chain_moves(h, i))
        tune && settle_all!(t.moves[i])
    end
    copyto!(t.swap_counters, vec(ts_out.swap_counters))
    copyto!(t.stats, ts_out.stats)
    t.rounds += steps ÷ swap_every
    t.even = parity == 0
    return h
end

function run_tempering_thermalise!(t::Tempering, steps::Int, swap_every::Int, executor::CheckerboardEx)
    run_tempering_checkerboard!(t, fill((), length(t)), executor, steps, typemax(Int), swap_every, true)
    return nothing
end

function run_tempering_measure!(
        t::Tempering, obs::Vector{O}, steps::Int, swap_every::Int, every::Int, executor::CheckerboardEx,
    ) where {O <: Tuple}
    h = run_tempering_checkerboard!(t, obs, executor, steps, every, swap_every, false)
    for i in 1:length(t)
        store_chains!(obs[i], chain_observables(h, i))
    end
    return nothing
end
