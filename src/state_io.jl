# Versioned binary checkpoint and state IO for System, moves and observables, plus offline
# pooling of observables from saved state files. Uses pure Base binary IO in little-endian
# byte order with zero external dependencies so it remains trim-safe under `juliac --trim=safe`.

const STATE_MAGIC = (0x50, 0x49, 0x4d, 0x43, 0x53, 0x54, 0x41, 0x54) # "PIMCSTAT"
const STATE_VERSION = UInt32(13)

const SECTION_SYSTEM = UInt32(1)
const SECTION_MOVES = UInt32(2)
const SECTION_OBSERVABLES = UInt32(4)
const SECTION_LADDER = UInt32(8)
const SECTION_REPLICA_PAIR = UInt32(16)
const SECTION_MASK = SECTION_SYSTEM | SECTION_MOVES | SECTION_OBSERVABLES | SECTION_LADDER | SECTION_REPLICA_PAIR

const LADDER_TEMPERING = UInt8(1)
const LADDER_BATCH = UInt8(2)

# ---------------------------------------------------------------------------------------------
# Low-level little-endian IO helpers

write_scalar(io::IO, x::Float64) = (write(io, htol(x)); nothing)
write_scalar(io::IO, x::Int64) = (write(io, htol(x)); nothing)
write_scalar(io::IO, x::Int128) = (write(io, htol(x)); nothing)
write_scalar(io::IO, x::UInt64) = (write(io, htol(x)); nothing)
write_scalar(io::IO, x::UInt32) = (write(io, htol(x)); nothing)
write_scalar(io::IO, x::UInt8) = (write(io, x); nothing)

function read_scalar(io::IO, ::Type{T}) where {T}
    try
        return ltoh(read(io, T))
    catch e
        e isa EOFError && throw(ArgumentError("unexpected end of state stream"))
        rethrow()
    end
end

function write_array(io::IO, A::AbstractArray{T}) where {T}
    if ENDIAN_BOM == 0x04030201
        write(io, A)
    else
        for x in A
            write(io, htol(x))
        end
    end
    return nothing
end

function read_array!(io::IO, A::AbstractArray{T}) where {T}
    try
        read!(io, A)
    catch e
        e isa EOFError && throw(ArgumentError("unexpected end of state stream"))
        rethrow()
    end
    if ENDIAN_BOM != 0x04030201
        for i in eachindex(A)
            A[i] = ltoh(A[i])
        end
    end
    return A
end

function read_array!(io::IO, A::AbstractArray{Bool})
    for i in eachindex(A)
        byte = read_scalar(io, UInt8)
        byte <= 1 || throw(ArgumentError("invalid flag $byte in the state"))
        A[i] = byte == 1
    end
    return A
end

function skip_bytes(io::IO, nbytes::UInt64)
    remaining = nbytes
    buf = Vector{UInt8}(undef, Int(min(remaining, UInt64(4096))))
    while remaining > 0
        chunk = Int(min(remaining, UInt64(length(buf))))
        got = readbytes!(io, buf, chunk)
        got == chunk || throw(ArgumentError("unexpected end of state stream"))
        remaining -= UInt64(got)
    end
    return nothing
end

function write_header(io::IO, flags::UInt32)
    for b in STATE_MAGIC
        write_scalar(io, b)
    end
    write_scalar(io, STATE_VERSION)
    write_scalar(io, flags)
    return nothing
end

function read_header(io::IO)
    for b in STATE_MAGIC
        got = read_scalar(io, UInt8)
        got == b || throw(ArgumentError("not a PIMC state stream: invalid magic header"))
    end
    version = read_scalar(io, UInt32)
    version == STATE_VERSION || throw(ArgumentError("unsupported state format version $version (expected $STATE_VERSION)"))
    flags = read_scalar(io, UInt32)
    (flags & ~SECTION_MASK) == 0 || throw(ArgumentError("unknown section flags $flags in state header"))
    return flags
end

function write_section(io::IO, tag::UInt32, f::F) where {F}
    buf = IOBuffer()
    f(buf)
    data = take!(buf)
    write_scalar(io, tag)
    write_scalar(io, UInt64(length(data)))
    write(io, data)
    return nothing
end

function read_section_header(io::IO, expected_tag::UInt32)
    tag = read_scalar(io, UInt32)
    tag == expected_tag || throw(ArgumentError("expected state section tag $expected_tag, got $tag"))
    return read_scalar(io, UInt64)
end

function skip_section(io::IO, expected_tag::UInt32)
    nbytes = read_section_header(io, expected_tag)
    skip_bytes(io, nbytes)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# System section

function write_system(io::IO, s::System)
    N = nparticles(s)
    write_scalar(io, Int64(s.dim))
    write_scalar(io, Int64(s.M))
    write_scalar(io, Int64(capacity(s)))
    write_scalar(io, fixed_particle_number(s) ? UInt8(0) : UInt8(1))
    write_scalar(io, s.β)
    write_scalar(io, s.cell.length[1])
    write_scalar(io, s.cell.length[2])
    write_scalar(io, s.cell.length[3])
    write_scalar(io, s.λ)
    write_scalar(io, Int64(N))
    write_scalar(io, rng_seed(s))
    write_scalar(io, s.rng.s0)
    write_scalar(io, s.rng.s1)
    write_scalar(io, s.rng.s2)
    write_scalar(io, s.rng.s3)
    write_scalar(io, s.rng.s4)
    (; head, slice, gap, limit) = worm_state(s)
    write_scalar(io, Int64(head))
    write_scalar(io, Int64(slice))
    write_scalar(io, Int64(gap))
    write_scalar(io, Int64(limit))
    # the block from which the observers of the next sample draw (`sample!`); their key is a function of the seed
    write_scalar(io, observer_base(s.state))
    for p in 1:N
        write_scalar(io, Int64(s.next[p]))
    end
    write_array(io, view(s.r, :, :, 1:N))
    write_scalar(io, hamiltonian_hash(s))
    return nothing
end

function read_system!(io::IO, s::System)
    dim = Int(read_scalar(io, Int64))
    M = Int(read_scalar(io, Int64))
    cap = Int(read_scalar(io, Int64))
    ensemble_flag = read_scalar(io, UInt8)
    β = read_scalar(io, Float64)
    l1 = read_scalar(io, Float64)
    l2 = read_scalar(io, Float64)
    l3 = read_scalar(io, Float64)
    lengths = (l1, l2, l3)
    λ = read_scalar(io, Float64)

    dim == s.dim || throw(ArgumentError("state dim = $dim does not match system dim = $(s.dim)"))
    M == s.M || throw(ArgumentError("state M = $M does not match system M = $(s.M)"))
    cap == capacity(s) || throw(ArgumentError("state capacity = $cap does not match system capacity = $(capacity(s))"))
    expected_flag = fixed_particle_number(s) ? UInt8(0) : UInt8(1)
    ensemble_flag == expected_flag || throw(ArgumentError("state ensemble does not match system ensemble"))
    β === s.β || throw(ArgumentError("state β = $β does not match system β = $(s.β)"))
    lengths === s.cell.length ||
        throw(ArgumentError("state cell lengths = $lengths do not match system cell lengths = $(s.cell.length)"))
    λ === s.λ || throw(ArgumentError("state λ = $λ does not match system λ = $(s.λ)"))

    N = Int(read_scalar(io, Int64))
    0 <= N <= cap || throw(ArgumentError("state particle count N = $N is outside 0:$cap"))
    fixed_particle_number(s) && N != cap &&
        throw(ArgumentError("canonical state particle count N = $N does not match system N = $cap"))

    seed = read_scalar(io, Int128)
    # the generator state is that of the stream of `seed`, which names the chains the system's measurements continue
    seed == rng_seed(s) ||
        throw(ArgumentError("the state was written by a system of seed $seed, not $(rng_seed(s)): build the system with `seed = $seed`"))
    s0 = read_scalar(io, UInt64)
    s1 = read_scalar(io, UInt64)
    s2 = read_scalar(io, UInt64)
    s3 = read_scalar(io, UInt64)
    s4 = read_scalar(io, UInt64)

    head = Int(read_scalar(io, Int64))
    slice = Int(read_scalar(io, Int64))
    gap = Int(read_scalar(io, Int64))
    limit = Int(read_scalar(io, Int64))
    0 <= gap <= limit < M || throw(ArgumentError("invalid worm gap $gap and limit $limit for M = $M"))
    is_open_time(s) && gap > 0 &&
        throw(ArgumentError("OpenTime state cannot have an open worm (gap = $gap)"))
    if gap == 0
        head == 0 && slice == 0 && limit == 0 ||
            throw(ArgumentError("closed state records non-zero worm fields ($head, $slice, $limit)"))
    else
        1 <= head <= N && 1 <= slice <= M ||
            throw(ArgumentError("worm head ($head, $slice) lies outside system (N = $N, M = $M)"))
    end
    observed = read_scalar(io, UInt64)

    next_buf = Vector{Int}(undef, N)
    seen = fill(false, N)
    for p in 1:N
        q = Int(read_scalar(io, Int64))
        1 <= q <= N && !seen[q] || throw(ArgumentError("state permutation is not a bijection on 1:$N"))
        is_open_time(s) && q != p &&
            throw(ArgumentError("OpenTime state permutation must be the identity, got next[$p] = $q"))
        seen[q] = true
        next_buf[p] = q
    end

    r_buf = Array{Float64, 3}(undef, dim, M, N)
    read_array!(io, r_buf)
    for p in 1:N, j in 1:M, d in 1:dim
        x = r_buf[d, j, p]
        in_cell(x, s.cell, d) ||
            throw(ArgumentError("state bead coordinate $x lies outside the cell on axis $d"))
    end
    if is_open_time(s)
        isfinite(endpoints_log_trial(s.time, r_buf, N, s.cell)) ||
            throw(ArgumentError("OpenTime state has non-finite log_trial at path endpoints"))
    end

    hamiltonian_hash(s) == read_scalar(io, UInt64) ||
        throw(ArgumentError("the state was written by a system of another Hamiltonian: its parameters (chemical potential, interaction, potential, action or time step) differ from those of this system"))

    # Commit validated state and recompute all derived caches via system.jl.
    set_rng_state!(s, s0, s1, s2, s3, s4)
    load_configuration!(s, r_buf, next_buf, N, head, slice, gap, limit)
    set_observer_base!(s.state, observed)
    set_observer_stop!(s.state, observed)
    return s
end

# ---------------------------------------------------------------------------------------------
# Moves section

# A move is the hash of its type and of each of its fields, 0 for those that are not fixed, and then its arrays: the
# tuned values and the statistics.
function write_move(io::IO, m::AbstractMove)
    check_named(m)
    write_scalar(io, type_hash(m))
    foreach(h -> write_scalar(io, h), setting_hashes(m))
    return each_part(a -> write_array(io, a), AbstractArray, m)
end

function read_move!(io::IO, m::AbstractMove)
    check_named(m)
    read_scalar(io, UInt64) == type_hash(m) || throw(ArgumentError("the state holds another move than this $(nameof(typeof(m)))"))
    names, hashes = setting_names(m), setting_hashes(m)
    for i in eachindex(names)
        read_scalar(io, UInt64) == hashes[i] || throw(ArgumentError("the state holds a $(nameof(typeof(m))) of another `$(names[i])`"))
    end
    each_part(a -> read_array!(io, a), AbstractArray, m)
    is_consistent(m) || throw(ArgumentError("invalid $(nameof(typeof(m))) statistics or tuned values in the state"))
    return nothing
end

is_consistent(c::MoveStats) = all(>=(0), c.counts) && c.counts[ACCEPTED] <= c.counts[ATTEMPTED] && c.counts[WINDOW_ACCEPTED] <= c.counts[WINDOW_ATTEMPTED]
is_consistent(m::AbstractMove) = is_consistent(m.stats) && 0 < move_size(m) < Inf
is_consistent(m::Reshape) = is_consistent(m.stats) && m.slices[] >= 2
function is_consistent(m::DelayedAcceptance)
    total, stage1, stage2 = m.stats.counts, m.stage1_stats.counts, m.stage2_stats.counts
    return is_consistent(m.move) && all(is_consistent, (m.stats, m.stage1_stats, m.stage2_stats)) && stage1[ATTEMPTED] == total[ATTEMPTED] &&
        stage2[ATTEMPTED] == stage1[ACCEPTED] && stage2[ACCEPTED] == total[ACCEPTED]
end
is_consistent(m::OpenClose) = is_consistent(m.stats) && all(w -> 0 < w < Inf, m.weights) && is_consistent(m.ledger) && is_consistent(m.tail)
is_consistent(l::SectorLedger) = all(t -> t.g >= 0 && t.z >= 0 && t.attempts >= 0 && t.cycles >= 0, l.tallies) &&
    all(>=(0), l.cycle) && all(>=(0), l.state) && l.state[LEDGER_WAS_OPEN] <= 1 && l.state[LEDGER_BEGUN] <= 1
is_consistent(::AnalyticTail) = true
function is_consistent(t::AdaptiveTail)
    below = 0.0
    for k in eachindex(t.cdf, t.logp)
        p = exp(t.logp[k])
        # relative: the smallest cell probability, MIN_CELL_PROBABILITY, is known to about 1e-6 from the cdf
        isfinite(t.counts[k]) && t.counts[k] >= 0 && below <= t.cdf[k] <= 1 && abs(p - (t.cdf[k] - below)) <= 1.0e-5 * p || return false
        below = t.cdf[k]
    end
    return below == 1
end

function write_moves(io::IO, moves::Tuple)
    write_scalar(io, Int64(length(moves)))
    return each_entry(m -> write_move(io, m), moves)
end

function read_moves!(io::IO, moves::Tuple)
    nmoves = Int(read_scalar(io, Int64))
    nmoves == length(moves) || throw(ArgumentError("state holds $nmoves moves, expected $(length(moves))"))
    each_entry(m -> read_move!(io, m), moves)
    return moves
end

# ---------------------------------------------------------------------------------------------
# Observables and accumulators section

# The chains 2, 3, ... of an accumulator and the label of every chain.
function write_chains(io::IO, acc::SampleStore)
    write_scalar(io, Int64(nchains(acc)))
    write_array(io, acc.chains)
    for w in 1:(STREAM_WORDS * nchains(acc))
        write_scalar(io, Int64(acc.streams[w]))
    end
    return nothing
end

function read_chains!(io::IO, acc::SampleStore, stride::Int)
    n = Int(read_scalar(io, Int64))
    n >= 1 || throw(ArgumentError("invalid chain count $n in $(nameof(typeof(acc)))"))
    read_array!(io, resize!(acc.chains, stride * (n - 1)))
    words = STREAM_WORDS * n
    length(acc.streams) < words && resize!(acc.streams, words)
    for w in 1:words
        acc.streams[w] = Int(read_scalar(io, Int64))
    end
    return nothing
end

# The samples of an observable are those of its stores in order. A read that throws leaves the store half read:
# `read_or_restore!` restores it, and pooling reads into stores of its own.
write_samples(io::IO, o) = each_part(a -> write_samples(io, a), SampleStore, o)
read_samples!(io::IO, o) = each_part(a -> read_samples!(io, a), SampleStore, o)

function write_samples(io::IO, acc::BinningAccumulator)
    write_array(io, acc.deviations)
    write_array(io, acc.squares)
    write_array(io, acc.counts)
    write_array(io, acc.pending)
    write_array(io, acc.sums)
    write_array(io, acc.first_blocks)
    return write_chains(io, acc)
end

function read_samples!(io::IO, acc::BinningAccumulator)
    read_array!(io, acc.deviations)
    read_array!(io, acc.squares)
    all(>=(0), read_array!(io, acc.counts)) || throw(ArgumentError("negative block count in BinningAccumulator"))
    read_array!(io, acc.pending)
    read_array!(io, acc.sums)
    read_array!(io, acc.first_blocks)
    read_chains!(io, acc, CHAIN_STRIDE)
    return acc
end

function write_samples(io::IO, acc::HistogramAccumulator)
    write_array(io, acc.state)
    write_array(io, acc.numerators)
    write_array(io, acc.denominators)
    write_chains(io, acc)
    foreach(p -> write_samples(io, p), acc.projections)
    return nothing
end

function read_samples!(io::IO, acc::HistogramAccumulator)
    state = read_array!(io, similar(acc.state))
    block_length, complete, filling, samples = state[HIST_BLOCK_LENGTH], state[HIST_COMPLETE], state[HIST_FILLING], state[HIST_SAMPLES]
    block_length >= 1 && 0 <= complete < NBLOCKS && 0 <= filling < block_length && samples >= 0 &&
        all(e -> state[e] == acc.state[e], (HIST_STRIDE, HIST_N1, HIST_N2)) &&
        1 <= state[HIST_NEXT_READ] - samples <= state[HIST_STRIDE] &&
        state[HIST_BEFORE] == (state[HIST_NEXT_READ] == samples + 1 ? NBLOCKS : complete) ||
        throw(ArgumentError("invalid HistogramAccumulator block counts or shape"))
    copyto!(acc.state, state)
    read_array!(io, acc.numerators)
    read_array!(io, acc.denominators)
    read_chains!(io, acc, chain_stride(acc))
    foreach(p -> read_samples!(io, p), acc.projections)
    return acc
end

# An observable is the hash of its type and settings, and then its samples.
settings_hash(::RenyiSwap) =
    throw(ArgumentError("a RenyiSwap is a sampler and not an observable: write_state(io, rs) and read_state!(io, rs) store it whole"))
write_observable(io::IO, o) = (check_named(o); write_scalar(io, settings_hash(o)); write_samples(io, o))
function check_settings(io::IO, o)
    check_named(o)
    read_scalar(io, UInt64) == settings_hash(o) ||
        throw(ArgumentError("the state holds another observable than this $(nameof(typeof(o))), or one of other settings (such as bins, cutoff, order or temperature); a buffer of an observable of your own is named in `derived_fields`"))
    return nothing
end
read_observable!(io::IO, o) = (check_settings(io, o); read_samples!(io, o))

# `f(store, stored)` of every store of `o`, with the samples that the stream holds for it.
each_stored(f::F, io::IO, o) where {F} =
    (check_settings(io, o); each_part(a -> f(a, read_samples!(io, empty_like(a))), SampleStore, o))

function write_observables_payload(io::IO, obs::Tuple)
    write_scalar(io, Int64(length(obs)))
    each_entry(o -> write_observable(io, o), obs)
    return nothing
end

function read_observables_payload!(io::IO, obs::Tuple)
    nobs = Int(read_scalar(io, Int64))
    nobs == length(obs) || throw(ArgumentError("state holds $nobs observables, expected $(length(obs))"))
    each_entry(o -> read_observable!(io, o), obs)
    return obs
end

# Every refusal is found in a first pass that only reads, and the stream is pooled in a second, so that a refusal
# leaves `obs` as it was.
function pool_observables_payload!(io::IO, obs::Tuple)
    start = position(io)
    nobs = Int(read_scalar(io, Int64))
    nobs == length(obs) || throw(ArgumentError("state holds $nobs observables, expected $(length(obs))"))
    each_entry(o -> each_stored(check_pool, io, o), obs)
    seek(io, start)
    read_scalar(io, Int64)
    each_entry(o -> each_stored(add_pool!, io, o), obs)
    return obs
end

# ---------------------------------------------------------------------------------------------
# Ladder section: the state of a `Tempering` or `TemperingBatch` beyond its rungs. The rungs follow
# as one system payload and one move payload each, and the observables as one payload per entry of
# the observables vector. `write_ladder` and `read_ladder!` of each ladder type write and validate the
# scalars, points and swap counters (a ladder whose points moved is rebuilt at the stored points
# before its rungs are read, so that every rung has the Hamiltonian its configuration was drawn
# with); the swap statistics are shared.

function check_not_ladder(flags::UInt32)
    (flags & SECTION_LADDER) == 0 ||
        throw(ArgumentError("the stream holds the state of a tempering ladder: read it with `read_state!(io, ladder, observables)`"))
    (flags & SECTION_REPLICA_PAIR) == 0 ||
        throw(ArgumentError("the stream holds the state of a RenyiSwap: read it with `read_state!(io, rs)` or `pool_state!(rs, io)`"))
    return nothing
end

function write_swap_statistics(io::IO, st::SwapStatistics)
    write_array(io, st.attempts)
    write_array(io, st.accepts)
    write_array(io, st.probability)
    write_array(io, st.direction)
    write_array(io, st.walker)
    write_array(io, st.trips)
    return nothing
end

# Read into a copy and validate before anything of the ladder changes.
function read_swap_statistics(io::IO, like::SwapStatistics)
    st = copy(like)
    read_array!(io, st.attempts)
    read_array!(io, st.accepts)
    read_array!(io, st.probability)
    read_array!(io, st.direction)
    read_array!(io, st.walker)
    read_array!(io, st.trips)
    K = size(st.walker, 1)
    all(>=(0), st.attempts) && all(i -> 0 <= st.accepts[i] <= st.attempts[i], eachindex(st.accepts)) &&
        all(i -> 0 <= st.probability[i] <= st.attempts[i], eachindex(st.probability)) &&
        all(d -> -1 <= d <= 1, st.direction) && all(w -> 1 <= w <= K, st.walker) && all(>=(0), st.trips) ||
        throw(ArgumentError("invalid swap statistics in the ladder state"))
    return st
end

function read_ladder_counters(io::IO, like::AbstractArray{UInt64})
    c = similar(like)
    read_array!(io, c)
    return c
end

function write_rung_observables(io::IO, observables::AbstractVector)
    write_scalar(io, Int64(length(observables)))
    foreach(obs -> write_observables_payload(io, values(obs)), observables)
    return nothing
end

# The system and moves sections of several chains, one payload each.
function write_replicas(io::IO, systems, moves)
    write_section(io, SECTION_SYSTEM, buf -> foreach(s -> write_system(buf, s), systems))
    write_section(io, SECTION_MOVES, buf -> foreach(m -> write_moves(buf, m), moves))
    return nothing
end
function read_replicas!(io::IO, systems, moves)
    read_section_header(io, SECTION_SYSTEM)
    foreach(s -> read_system!(io, s), systems)
    read_section_header(io, SECTION_MOVES)
    foreach(m -> read_moves!(io, m), moves)
    return nothing
end

function write_ladder_state(io::IO, o::AbstractLadder, observables::AbstractVector, flags::UInt32)
    write_header(io, flags)
    write_section(io, SECTION_LADDER, buf -> (write_ladder(buf, o); write_swap_statistics(buf, o.stats)))
    write_replicas(io, o.systems, o.moves)
    if (flags & SECTION_OBSERVABLES) != 0
        write_section(io, SECTION_OBSERVABLES, buf -> write_rung_observables(buf, observables))
    end
    return nothing
end

# A read that is refused leaves its targets as they were: their state is written to a buffer first and
# read back, which reproduces it bit for bit, when the read throws.
function read_or_restore!(f::F, io::IO, targets::Tuple) where {F}
    snapshot = IOBuffer()
    write_state(snapshot, targets...)
    try
        f(io, targets...)
    catch
        f(seekstart(snapshot), targets...)
        rethrow()
    end
    return nothing
end

function read_ladder_state!(io::IO, o::AbstractLadder, observables::AbstractVector, with_observables::Bool)
    if with_observables
        read_or_restore!((io, o, obs) -> read_ladder_state_unchecked!(io, o, obs, true), io, (o, observables))
    else
        read_or_restore!((io, o) -> read_ladder_state_unchecked!(io, o, observables, false), io, (o,))
    end
    return nothing
end

function read_ladder_state_unchecked!(io::IO, o::AbstractLadder, observables::AbstractVector, with_observables::Bool)
    flags = read_header(io)
    (flags & SECTION_LADDER) != 0 || throw(ArgumentError("state stream does not contain a tempering ladder"))
    (flags & SECTION_MOVES) != 0 || throw(ArgumentError("state stream does not contain a moves section"))
    with_observables && (flags & SECTION_OBSERVABLES) == 0 &&
        throw(ArgumentError("state stream does not contain an observables section"))
    read_section_header(io, SECTION_LADDER)
    read_ladder!(io, o)
    stats = read_swap_statistics(io, o.stats)
    read_replicas!(io, o.systems, o.moves)
    if with_observables
        read_section_header(io, SECTION_OBSERVABLES)
        n = Int(read_scalar(io, Int64))
        n == length(observables) ||
            throw(ArgumentError("state holds observables of $n rungs, expected $(length(observables))"))
        foreach(obs -> read_observables_payload!(io, values(obs)), observables)
    end
    copyto!(o.stats, stats)
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Replica pair section: what a `RenyiSwap` holds beyond its two systems and their moves, which follow as in a
# ladder. It begins with the samples and what they mean, all that pooling reads.

const RENYI_FLAGS = SECTION_REPLICA_PAIR | SECTION_SYSTEM | SECTION_MOVES

# The weights come before the samples, whose settings they are.
function write_replica_pair(io::IO, rs::RenyiSwap)
    write_array(io, rs.log_weights)
    write_observable(io, samples(rs))
    write_array(io, rs.reached)
    write_scalar(io, Int64(rs.pairing.count))
    write_array(io, rs.pairing.members)
    foreach(partner -> write_array(io, partner), rs.pairing.partners)
    return nothing
end

function read_pair_weights!(io::IO, log_weights::Matrix{Float64})
    read_header(io) == RENYI_FLAGS || throw(ArgumentError("the stream does not hold the state of a RenyiSwap"))
    read_section_header(io, SECTION_REPLICA_PAIR)
    all(isfinite, read_array!(io, log_weights)) || throw(ArgumentError("the state holds invalid weights"))
    return nothing
end

function read_renyi_state!(io::IO, rs::RenyiSwap)
    read_pair_weights!(io, rs.log_weights)
    read_observable!(io, samples(rs))
    read_array!(io, rs.reached)
    rs.pairing.count = Int(read_scalar(io, Int64))
    read_array!(io, rs.pairing.members)
    foreach(partner -> read_array!(io, partner), rs.pairing.partners)
    read_replicas!(io, rs.systems, rs.moves)
    valid_pairing(rs) || throw(ArgumentError("the state holds an invalid swap"))
    rs.log_swap = current_log_swap!(rs.scratch, rs.pairing, rs.systems...)
    isfinite(rs.log_swap) || throw(ArgumentError("the state holds a configuration of zero swap weight"))
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Public API

"""
    write_state(io::IO, s::System)
    write_state(io::IO, s::System, moves::Tuple)
    write_state(io::IO, s::System, moves::Tuple, observables)
    write_state(io::IO, observables)
    write_state(io::IO, ladder)
    write_state(io::IO, ladder, observables::AbstractVector)
    write_state(io::IO, rs::RenyiSwap)

Write a versioned binary checkpoint to `io` containing the configuration and RNG state of
`s`, the tuned sizes and statistics of `moves`, and/or the accumulated samples of
`observables` (a `Tuple` or `NamedTuple`). Resuming a run after [`read_state!`](@ref)
reproduces the uninterrupted chain bit for bit. Returns `nothing`.

A tempering `ladder` ([`Tempering`](@ref) or [`TemperingBatch`](@ref)) is written whole: every rung
with its moves, the ladder points (as adapted so far), whether they are frozen, the swap parity,
round count and swap stream counters, the swap statistics, and with `observables` the vector of
observable tuples (or named tuples) that `measure!` of the ladder takes. Under [`MPIEx`](@ref) every
rank holds the whole ladder after a call, so the checkpoint of any rank is the one of `SerialEx`;
[`run_checkpointed!`](@ref) writes it from rank 0.

A [`RenyiSwap`](@ref) is a sampler and is written whole: both replicas with their moves, the
swapped pairs, the generators, the weights, the partition and the samples. It is refused
among `observables`.
"""
function write_state(io::IO, s::System)
    write_header(io, SECTION_SYSTEM)
    write_section(io, SECTION_SYSTEM, buf -> write_system(buf, s))
    return nothing
end

function write_state(io::IO, s::System, moves::Tuple)
    write_header(io, SECTION_SYSTEM | SECTION_MOVES)
    write_section(io, SECTION_SYSTEM, buf -> write_system(buf, s))
    write_section(io, SECTION_MOVES, buf -> write_moves(buf, moves))
    return nothing
end

function write_state(io::IO, s::System, moves::Tuple, observables::Tuple)
    write_header(io, SECTION_SYSTEM | SECTION_MOVES | SECTION_OBSERVABLES)
    write_section(io, SECTION_SYSTEM, buf -> write_system(buf, s))
    write_section(io, SECTION_MOVES, buf -> write_moves(buf, moves))
    write_section(io, SECTION_OBSERVABLES, buf -> write_observables_payload(buf, observables))
    return nothing
end

write_state(io::IO, s::System, moves::Tuple, observables::NamedTuple) =
    write_state(io, s, moves, values(observables))

function write_state(io::IO, observables::Tuple)
    write_header(io, SECTION_OBSERVABLES)
    write_section(io, SECTION_OBSERVABLES, buf -> write_observables_payload(buf, observables))
    return nothing
end

write_state(io::IO, observables::NamedTuple) = write_state(io, values(observables))

write_state(io::IO, o::AbstractLadder) = write_ladder_state(io, o, Tuple{}[], SECTION_LADDER | SECTION_SYSTEM | SECTION_MOVES)
write_state(io::IO, o::AbstractLadder, observables::AbstractVector) =
    write_ladder_state(io, o, observables, SECTION_LADDER | SECTION_SYSTEM | SECTION_MOVES | SECTION_OBSERVABLES)

function write_state(io::IO, rs::RenyiSwap)
    write_header(io, RENYI_FLAGS)
    write_section(io, SECTION_REPLICA_PAIR, buf -> write_replica_pair(buf, rs))
    write_replicas(io, rs.systems, rs.moves)
    return nothing
end

"""
    read_state!(io::IO, s::System)
    read_state!(io::IO, s::System, moves::Tuple)
    read_state!(io::IO, s::System, moves::Tuple, observables)
    read_state!(io::IO, observables)
    read_state!(io::IO, ladder)
    read_state!(io::IO, ladder, observables::AbstractVector)
    read_state!(io::IO, rs::RenyiSwap)

Restore a versioned binary checkpoint from `io` into `s`, `moves` and/or `observables` (a
`Tuple` or `NamedTuple`). Validates the format header, system dimensions, ensemble,
parameters, and the type and settings of every move and observable (its bins, cutoff, order, selection weight and
so on, by [`PathIntegralMonteCarlo.parameter_hash`](@ref)), throwing an `ArgumentError` on any mismatch or
truncation, and recomputes all derived caches of `s` so [`PathIntegralMonteCarlo.check_invariants`](@ref)
passes. A system section is read only into a system of the seed ([`rng_seed`](@ref)) that wrote it, since its
generator goes on with the stream of that seed, which names the chains its measurements continue; another seed
throws an `ArgumentError`, and so does a system of another Hamiltonian (chemical potential, interaction
or potential), found from a hash of its parameters ([`PathIntegralMonteCarlo.parameter_hash`](@ref)). A refused read leaves the
targets as they were. The accumulators keep the stream of each chain. Returns `nothing`.

A tempering `ladder` is read from the state that [`write_state`](@ref) wrote of a ladder built the same
way: the same number of rungs (and ladders of a [`TemperingBatch`](@ref)), the same seed of the ladder
and of its rungs, the same end points. A ladder whose interior points were adapted is rebuilt at the
stored points first, and the stored frozen flag holds, so that `thermalise!(...; adapt)` after a
restart of a measured ladder throws as it would have before. A state of a ladder is not read into a
single system, nor its observables by [`read_observables!`](@ref) or [`pool_state!`](@ref).

A [`RenyiSwap`](@ref) is read from the state of one with the same seeds, Hamiltonian and partition.
"""
read_state!(io::IO, rs::RenyiSwap) = read_or_restore!(read_renyi_state!, io, (rs,))
read_state!(io::IO, s::System) = read_or_restore!(read_system_state!, io, (s,))
read_state!(io::IO, s::System, moves::Tuple) = read_or_restore!(read_system_state!, io, (s, moves))
read_state!(io::IO, s::System, moves::Tuple, observables::Tuple) = read_or_restore!(read_system_state!, io, (s, moves, observables))

function read_system_state!(io::IO, s::System)
    flags = read_header(io)
    check_not_ladder(flags)
    (flags & SECTION_SYSTEM) != 0 || throw(ArgumentError("state stream does not contain a system section"))
    read_section_header(io, SECTION_SYSTEM)
    read_system!(io, s)
    return nothing
end

function read_system_state!(io::IO, s::System, moves::Tuple)
    flags = read_header(io)
    check_not_ladder(flags)
    (flags & SECTION_SYSTEM) != 0 || throw(ArgumentError("state stream does not contain a system section"))
    (flags & SECTION_MOVES) != 0 || throw(ArgumentError("state stream does not contain a moves section"))
    read_section_header(io, SECTION_SYSTEM)
    read_system!(io, s)
    read_section_header(io, SECTION_MOVES)
    read_moves!(io, moves)
    return nothing
end

function read_system_state!(io::IO, s::System, moves::Tuple, observables::Tuple)
    flags = read_header(io)
    check_not_ladder(flags)
    (flags & SECTION_SYSTEM) != 0 || throw(ArgumentError("state stream does not contain a system section"))
    (flags & SECTION_MOVES) != 0 || throw(ArgumentError("state stream does not contain a moves section"))
    (flags & SECTION_OBSERVABLES) != 0 || throw(ArgumentError("state stream does not contain an observables section"))
    read_section_header(io, SECTION_SYSTEM)
    read_system!(io, s)
    read_section_header(io, SECTION_MOVES)
    read_moves!(io, moves)
    read_section_header(io, SECTION_OBSERVABLES)
    read_observables_payload!(io, observables)
    return nothing
end

read_state!(io::IO, s::System, moves::Tuple, observables::NamedTuple) =
    read_state!(io, s, moves, values(observables))

read_state!(io::IO, observables::Tuple) = read_observables!(io, observables)
read_state!(io::IO, o::AbstractLadder) = read_ladder_state!(io, o, Tuple{}[], false)
read_state!(io::IO, o::AbstractLadder, observables::AbstractVector) = read_ladder_state!(io, o, observables, true)
read_state!(io::IO, observables::NamedTuple) = read_observables!(io, observables)

"""
    read_observables!(io::IO, observables)

Read only the observables section from a state stream `io` into `observables` (a `Tuple` or
`NamedTuple`), skipping any system or moves sections in the stream. Throws an `ArgumentError`
if the stream is invalid, lacks an observables section, or was written by observables of other types or
settings. Returns `nothing`.
"""
read_observables!(io::IO, observables::Tuple) =
    read_or_restore!(read_observables_unchecked!, io, (observables,))

function read_observables_unchecked!(io::IO, observables::Tuple)
    flags = read_header(io)
    check_not_ladder(flags)
    (flags & SECTION_OBSERVABLES) != 0 || throw(ArgumentError("state stream does not contain an observables section"))
    (flags & SECTION_SYSTEM) != 0 && skip_section(io, SECTION_SYSTEM)
    (flags & SECTION_MOVES) != 0 && skip_section(io, SECTION_MOVES)
    read_section_header(io, SECTION_OBSERVABLES)
    read_observables_payload!(io, observables)
    return nothing
end

read_observables!(io::IO, observables::NamedTuple) = read_observables!(io, values(observables))

"""
    pool_state!(observables, io::IO)
    pool_state!(observables, path::AbstractString)
    pool_state!(rs::RenyiSwap, io::IO)
    pool_state!(rs::RenyiSwap, path::AbstractString)

Read the observables section from a saved state stream or file and pool its accumulators into
`observables` (a `Tuple` or `NamedTuple`) via [`PathIntegralMonteCarlo.pool!`](@ref), preserving blocked errors
and between-replica moments for [`replica_error`](@ref). As `pool!`, throws an `ArgumentError` when the file holds a
chain of a stream that `observables` hold already, such as the same file pooled twice, and every refusal is found
before anything is pooled, so that `observables` are left as they were; `io` must therefore be seekable. Skips any system or moves sections
in the file, so independent cluster tasks can be merged offline without constructing a
[`System`](@ref) or moves for each file. Returns `observables`. The state of a [`RenyiSwap`](@ref) is pooled into
one of the same partition and weights, which it returns.
"""
function pool_state!(observables::Tuple, io::IO)
    flags = read_header(io)
    check_not_ladder(flags)
    (flags & SECTION_OBSERVABLES) != 0 || throw(ArgumentError("state stream does not contain an observables section"))
    (flags & SECTION_SYSTEM) != 0 && skip_section(io, SECTION_SYSTEM)
    (flags & SECTION_MOVES) != 0 && skip_section(io, SECTION_MOVES)
    read_section_header(io, SECTION_OBSERVABLES)
    pool_observables_payload!(io, observables)
    return observables
end

function pool_state!(rs::RenyiSwap, io::IO)
    read_pair_weights!(io, similar(rs.log_weights))
    start = position(io)
    each_stored(check_pool, io, samples(rs))
    seek(io, start)
    each_stored(add_pool!, io, samples(rs))
    return rs
end
pool_state!(rs::RenyiSwap, path::AbstractString) = open(io -> pool_state!(rs, io), path, "r")

function pool_state!(observables::NamedTuple, io::IO)
    pool_state!(values(observables), io)
    return observables
end

function pool_state!(observables::Tuple, path::AbstractString)
    open(path, "r") do io
        pool_state!(observables, io)
    end
    return observables
end

function pool_state!(observables::NamedTuple, path::AbstractString)
    open(path, "r") do io
        pool_state!(values(observables), io)
    end
    return observables
end

function save_atomic(f::F, path::AbstractString) where {F}
    dir = dirname(abspath(path))
    tmp_path, io = mktemp(dir)
    try
        f(io)
        flush(io)
        close(io)
        mv(tmp_path, path; force = true)
    catch
        isopen(io) && close(io)
        rm(tmp_path; force = true)
        rethrow()
    end
    return nothing
end

"""
    save_state(path::AbstractString, s::System)
    save_state(path::AbstractString, s::System, moves::Tuple)
    save_state(path::AbstractString, s::System, moves::Tuple, observables)
    save_state(path::AbstractString, observables)
    save_state(path::AbstractString, ladder[, observables])
    save_state(path::AbstractString, rs::RenyiSwap)

Atomically write a versioned binary checkpoint to `path` by writing to a temporary file in
the same directory and renaming it into place. See [`write_state`](@ref). Returns `nothing`.
"""
save_state(path::AbstractString, s::System) = save_atomic(io -> write_state(io, s), path)
save_state(path::AbstractString, s::System, moves::Tuple) = save_atomic(io -> write_state(io, s, moves), path)
save_state(path::AbstractString, s::System, moves::Tuple, observables::Tuple) =
    save_atomic(io -> write_state(io, s, moves, observables), path)
save_state(path::AbstractString, s::System, moves::Tuple, observables::NamedTuple) =
    save_atomic(io -> write_state(io, s, moves, observables), path)
save_state(path::AbstractString, observables::Tuple) = save_atomic(io -> write_state(io, observables), path)
save_state(path::AbstractString, observables::NamedTuple) = save_atomic(io -> write_state(io, observables), path)
save_state(path::AbstractString, rs::RenyiSwap) = save_atomic(io -> write_state(io, rs), path)
save_state(path::AbstractString, o::AbstractLadder) = save_atomic(io -> write_state(io, o), path)
save_state(path::AbstractString, o::AbstractLadder, observables::AbstractVector) =
    save_atomic(io -> write_state(io, o, observables), path)

"""
    load_state!(path::AbstractString, s::System)
    load_state!(path::AbstractString, s::System, moves::Tuple)
    load_state!(path::AbstractString, s::System, moves::Tuple, observables)
    load_state!(path::AbstractString, observables)
    load_state!(path::AbstractString, ladder[, observables]; executor = SerialEx())
    load_state!(path::AbstractString, rs::RenyiSwap)

Restore a versioned binary checkpoint from `path`. See [`read_state!`](@ref). Returns
`nothing`. A ladder resumed under [`MPIEx`](@ref) passes it as `executor`: rank 0 reads the file
and sends it to the other ranks, so that only rank 0 needs to see `path`, as only rank 0 writes it
in [`run_checkpointed!`](@ref).
"""
load_state!(path::AbstractString, s::System) = open(io -> read_state!(io, s), path, "r")
load_state!(path::AbstractString, s::System, moves::Tuple) = open(io -> read_state!(io, s, moves), path, "r")
load_state!(path::AbstractString, s::System, moves::Tuple, observables::Tuple) =
    open(io -> read_state!(io, s, moves, observables), path, "r")
load_state!(path::AbstractString, s::System, moves::Tuple, observables::NamedTuple) =
    open(io -> read_state!(io, s, moves, observables), path, "r")
load_state!(path::AbstractString, observables::Tuple) = open(io -> read_state!(io, observables), path, "r")
load_state!(path::AbstractString, observables::NamedTuple) = open(io -> read_state!(io, observables), path, "r")
load_state!(path::AbstractString, rs::RenyiSwap) = open(io -> read_state!(io, rs), path, "r")
load_state!(path::AbstractString, o::AbstractLadder; executor::AbstractExecutor = SerialEx()) =
    read_state!(IOBuffer(read_checkpoint(executor, path)), o)
load_state!(path::AbstractString, o::AbstractLadder, observables::AbstractVector; executor::AbstractExecutor = SerialEx()) =
    read_state!(IOBuffer(read_checkpoint(executor, path)), o, observables)

# The bytes of the checkpoint at `path` on this process: read here, or under `MPIEx` read by rank 0
# and sent to the others.
read_checkpoint(::AbstractExecutor, path::AbstractString) = read(path)

"""
    run_checkpointed!(path::AbstractString, s::System, moves::Tuple, observables;
        total_steps, chunk_steps, every = 10, wall_seconds = Inf, completed_steps = 0) -> Int
    run_checkpointed!(path::AbstractString, ladder, observables::AbstractVector;
        total_steps, chunk_steps, swap_every, every = 10, wall_seconds = Inf, completed_steps = 0, executor) -> Int

Measure `s` with `moves` into `observables` (a `Tuple` or `NamedTuple`) in chunks of
`chunk_steps` steps up to `total_steps`, starting from `completed_steps`, saving an atomic
checkpoint to `path` via [`save_state`](@ref) after every chunk.

`chunk_steps` must be a multiple of `every`, so that samples stay evenly spaced across
checkpoint boundaries and a run resumed via [`load_state!`](@ref) reproduces an
uninterrupted [`measure!`](@ref) call bit for bit. After each saved checkpoint, if elapsed
wall time has reached `wall_seconds`, the loop exits cleanly and returns the total number of
completed steps (`< total_steps`); otherwise it runs to `total_steps` and returns
`total_steps`.

A tempering `ladder` ([`Tempering`](@ref) or [`TemperingBatch`](@ref)) is measured the same way with
its `measure!` (`swap_every` and `executor` with the defaults of that `measure!`), and checkpointed
whole (see [`write_state`](@ref)); `chunk_steps` must also be a multiple of `swap_every`, so that
the swap rounds fall where they fall in one uninterrupted call. Under [`MPIEx`](@ref) rank 0 writes
the file, which is the checkpoint of the same run under `SerialEx`; the ranks stop together, after the
first chunk at which any of them is out of `wall_seconds`; and [`load_state!`](@ref) with the same
`executor` resumes every rank from the file that rank 0 reads.
"""
function run_checkpointed!(
        path::AbstractString,
        s::System,
        moves::Tuple,
        observables::Tuple;
        total_steps::Integer,
        chunk_steps::Integer,
        every::Integer = 10,
        wall_seconds::Real = Inf,
        completed_steps::Integer = 0,
    )
    check_checkpointed(total_steps, chunk_steps, every, wall_seconds, completed_steps)
    check_measure(s, moves, observables)
    check_checkpointable(observables)
    return checkpointed_loop(
        n -> measure!(s, moves, observables; steps = n, every = Int(every)), () -> save_state(path, s, moves, observables), identity,
        Int(total_steps), Int(chunk_steps), Float64(wall_seconds), Int(completed_steps),
    )
end

run_checkpointed!(
    path::AbstractString,
    s::System,
    moves::Tuple,
    observables::NamedTuple;
    total_steps::Integer,
    chunk_steps::Integer,
    every::Integer = 10,
    wall_seconds::Real = Inf,
    completed_steps::Integer = 0,
) = run_checkpointed!(path, s, moves, values(observables); total_steps, chunk_steps, every, wall_seconds, completed_steps)

function run_checkpointed!(
        path::AbstractString,
        t::Tempering,
        observables::AbstractVector;
        total_steps::Integer,
        chunk_steps::Integer,
        swap_every::Integer = 100,
        every::Integer = 10,
        wall_seconds::Real = Inf,
        completed_steps::Integer = 0,
        executor::AbstractExecutor = ThreadedEx(),
    )
    check_checkpointed(total_steps, chunk_steps, every, wall_seconds, completed_steps)
    check_swap_chunks(chunk_steps, swap_every)
    foreach(check_checkpointable, observables)
    return checkpointed_loop(
        n -> measure!(t, observables; steps = n, swap_every, every, executor), () -> (writes_checkpoint(executor) && save_state(path, t, observables); nothing), out -> agree_to_stop(executor, out),
        Int(total_steps), Int(chunk_steps), Float64(wall_seconds), Int(completed_steps),
    )
end

# Whether this process writes the checkpoints of a run under `executor`: every process does, except
# that under `MPIEx`, whose ranks all hold the whole ladder after a call, rank 0 alone does.
writes_checkpoint(::AbstractExecutor) = true

# Whether the run stops after a chunk, from this process's own clock: under `MPIEx` every rank stops
# when any rank is out of time, so that no rank enters a call that the others do not.
agree_to_stop(::AbstractExecutor, out_of_time::Bool) = out_of_time

check_checkpointable(::Any) = nothing
check_checkpointable(::Tuple{}) = nothing
check_checkpointable(obs::Tuple) = (check_checkpointable(first(obs)); check_checkpointable(Base.tail(obs)))
check_checkpointable(obs::NamedTuple) = check_checkpointable(values(obs))

function check_checkpointed(total_steps::Integer, chunk_steps::Integer, every::Integer, wall_seconds::Real, completed_steps::Integer)
    total_steps >= 0 || throw(ArgumentError("total_steps must be non-negative, got $total_steps"))
    completed_steps >= 0 || throw(ArgumentError("completed_steps must be non-negative, got $completed_steps"))
    chunk_steps >= 1 || throw(ArgumentError("chunk_steps must be positive, got $chunk_steps"))
    every >= 1 || throw(ArgumentError("every must be positive, got $every"))
    chunk_steps % every == 0 || throw(ArgumentError("chunk_steps must be a multiple of every, so that samples stay evenly spaced across checkpoints"))
    wall_s = Float64(wall_seconds)
    wall_s > 0.0 && !isnan(wall_s) || throw(ArgumentError("wall_seconds must be positive, got $wall_seconds"))
    return nothing
end

function check_swap_chunks(chunk_steps::Integer, swap_every::Integer)
    swap_every >= 1 || throw(ArgumentError("swap_every must be positive, got $swap_every"))
    chunk_steps % swap_every == 0 ||
        throw(ArgumentError("chunk_steps must be a multiple of swap_every, so that the swap rounds fall as in one uninterrupted run"))
    return nothing
end

# The one loop of every checkpointed run: `measure(n)` runs `n` steps and `save()` writes the checkpoint.
function checkpointed_loop(measure::M, save::S, stop::T, target::Int, chunk::Int, wall_s::Float64, done::Int) where {M, S, T}
    start_ns = time_ns()
    wall_ns = isfinite(wall_s) ? wall_s * 1.0e9 : Inf
    while done < target
        n = min(chunk, target - done)
        measure(n)
        done += n
        save()
        if done < target && stop(Float64(time_ns() - start_ns) >= wall_ns)
            break
        end
    end
    return done
end

# ---------------------------------------------------------------------------------------------
# Ladder scalars of `Tempering`

write_flag(io::IO, b::Bool) = write_scalar(io, b ? UInt8(1) : UInt8(0))

function read_flag(io::IO)
    b = read_scalar(io, UInt8)
    b <= 0x01 || throw(ArgumentError("invalid flag byte $b in the ladder state"))
    return b == 0x01
end

write_rungs(io::IO, ::FixedRungs) = write_flag(io, false)
function write_rungs(io::IO, r::BuiltRungs)
    write_flag(io, true)
    write_scalar(io, r.seed)
    write_array(io, r.points)
    return nothing
end

function read_rungs!(io::IO, t::Tempering{<:System, <:Tuple, <:FixedRungs})
    read_flag(io) && throw(ArgumentError("the state is of a ladder built from a rung constructor, the ladder is of given systems"))
    return nothing
end

# The points are read and checked, and the interior rungs rebuilt at them where they moved.
function read_rungs!(io::IO, t::Tempering)
    read_flag(io) || throw(ArgumentError("the state is of a ladder of given systems, the ladder is built from a rung constructor"))
    seed = read_scalar(io, Int128)
    seed == t.rungs.seed ||
        throw(ArgumentError("the state was written by a ladder whose rungs have seed $seed, not $(t.rungs.seed): build the ladder with `seed = $seed`"))
    points = read_array!(io, similar(t.rungs.points))
    check_points(points)
    points[1] === t.rungs.points[1] && points[end] === t.rungs.points[end] ||
        throw(ArgumentError("the state has the end points $(points[1]) and $(points[end]), the ladder $(t.rungs.points[1]) and $(t.rungs.points[end])"))
    isequal(points, t.rungs.points) || install_rungs!(t, rebuilt_rungs(t, points), points)
    return nothing
end

function write_ladder(io::IO, t::Tempering)
    write_scalar(io, LADDER_TEMPERING)
    write_scalar(io, Int64(length(t)))
    write_scalar(io, t.seed)
    write_rungs(io, t.rungs)
    write_flag(io, t.even)
    write_scalar(io, Int64(t.rounds))
    write_flag(io, t.frozen)
    write_array(io, t.swap_counters)
    return nothing
end

function read_ladder!(io::IO, t::Tempering)
    read_scalar(io, UInt8) == LADDER_TEMPERING || throw(ArgumentError("the state is not of a Tempering ladder"))
    K = Int(read_scalar(io, Int64))
    K == length(t) || throw(ArgumentError("the state holds a ladder of $K rungs, the ladder has $(length(t))"))
    seed = read_scalar(io, Int128)
    seed == t.seed ||
        throw(ArgumentError("the state was written by a ladder of seed $seed, not $(t.seed): build the ladder with `seed = $seed`"))
    read_rungs!(io, t)
    even = read_flag(io)
    rounds = Int(read_scalar(io, Int64))
    rounds >= 0 || throw(ArgumentError("invalid swap round count $rounds in the ladder state"))
    frozen = read_flag(io)
    counters = read_ladder_counters(io, t.swap_counters)
    t.even = even
    t.rounds = rounds
    t.frozen = frozen
    copyto!(t.swap_counters, counters)
    return nothing
end
