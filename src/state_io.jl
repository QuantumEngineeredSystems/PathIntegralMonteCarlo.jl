# Versioned binary checkpoint and state IO for System, moves and observables, plus offline
# pooling of observables from saved state files. Uses pure Base binary IO in little-endian
# byte order with zero external dependencies so it remains trim-safe under `juliac --trim=safe`.

const STATE_MAGIC = (0x50, 0x49, 0x4d, 0x43, 0x53, 0x54, 0x41, 0x54) # "PIMCSTAT"
const STATE_VERSION = UInt32(11)

const SECTION_SYSTEM = UInt32(1)
const SECTION_MOVES = UInt32(2)
const SECTION_OBSERVABLES = UInt32(4)
const SECTION_LADDER = UInt32(8)
const SECTION_MASK = SECTION_SYSTEM | SECTION_MOVES | SECTION_OBSERVABLES | SECTION_LADDER

const LADDER_TEMPERING = UInt8(1)
const LADDER_BATCH = UInt8(2)

const MOVE_DISPLACE = UInt8(1)
const MOVE_RESHAPE = UInt8(2)
const MOVE_PERMUTE = UInt8(3)
const MOVE_OPENCLOSE = UInt8(4)
const MOVE_ADVANCERECEDE = UInt8(5)
const MOVE_SWAP = UInt8(6)
const MOVE_MULTITRY_DISPLACE = UInt8(7)
const MOVE_EVENT_CHAIN_DISPLACE = UInt8(8)
const MOVE_WIND = UInt8(9)
const MOVE_END_RESHAPE = UInt8(10)
const MOVE_DELAYED_ACCEPTANCE = UInt8(11)

const SCREEN_SHORT_RANGE = UInt8(1)
const SCREEN_COARSE_SLICE = UInt8(2)
const SCREEN_COARSE_INTERACTION = UInt8(3)

const TAIL_ANALYTIC = UInt8(1)
const TAIL_ADAPTIVE = UInt8(2)

const ACC_BINNING = UInt8(1)
const ACC_RATIO = UInt8(2)
const ACC_HISTOGRAM = UInt8(3)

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

function write_stats(io::IO, c::MoveStats)
    write_scalar(io, Int64(c.counts[ATTEMPTED]))
    write_scalar(io, Int64(c.counts[ACCEPTED]))
    write_scalar(io, Int64(c.counts[WINDOW_ATTEMPTED]))
    write_scalar(io, Int64(c.counts[WINDOW_ACCEPTED]))
    return nothing
end

function read_stats_counts(io::IO)
    attempted = Int(read_scalar(io, Int64))
    accepted = Int(read_scalar(io, Int64))
    window_attempted = Int(read_scalar(io, Int64))
    window_accepted = Int(read_scalar(io, Int64))
    attempted >= 0 && accepted >= 0 && accepted <= attempted &&
        window_attempted >= 0 && window_accepted >= 0 && window_accepted <= window_attempted ||
        throw(ArgumentError("invalid move statistics counts"))
    return (attempted, accepted, window_attempted, window_accepted)
end

function set_stats_counts!(c::MoveStats, counts::NTuple{4, Int})
    c.counts[ATTEMPTED] = counts[1]
    c.counts[ACCEPTED] = counts[2]
    c.counts[WINDOW_ATTEMPTED] = counts[3]
    c.counts[WINDOW_ACCEPTED] = counts[4]
    return nothing
end

function read_stats!(io::IO, c::MoveStats)
    set_stats_counts!(c, read_stats_counts(io))
    return nothing
end

function write_move(io::IO, m::Displace)
    write_scalar(io, MOVE_DISPLACE)
    write_stats(io, m.stats)
    write_scalar(io, m.step[])
    return nothing
end

function read_move!(io::IO, m::Displace)
    tag = read_scalar(io, UInt8)
    tag == MOVE_DISPLACE || throw(ArgumentError("expected Displace move (tag $MOVE_DISPLACE), got tag $tag"))
    read_stats!(io, m.stats)
    step = read_scalar(io, Float64)
    0 < step < Inf || throw(ArgumentError("invalid Displace step $step"))
    m.step[] = step
    return nothing
end

function write_move(io::IO, m::MultiTryDisplace)
    write_scalar(io, MOVE_MULTITRY_DISPLACE)
    write_stats(io, m.stats)
    write_scalar(io, m.step[])
    write_scalar(io, Int64(m.trials))
    return nothing
end

function read_move!(io::IO, m::MultiTryDisplace)
    tag = read_scalar(io, UInt8)
    tag == MOVE_MULTITRY_DISPLACE || throw(ArgumentError("expected MultiTryDisplace move (tag $MOVE_MULTITRY_DISPLACE), got tag $tag"))
    read_stats!(io, m.stats)
    step = read_scalar(io, Float64)
    0 < step < Inf || throw(ArgumentError("invalid MultiTryDisplace step $step"))
    trials = Int(read_scalar(io, Int64))
    trials == m.trials || throw(ArgumentError("state MultiTryDisplace trials = $trials does not match move trials = $(m.trials)"))
    m.step[] = step
    return nothing
end

function write_move(io::IO, m::EventChainDisplace)
    write_scalar(io, MOVE_EVENT_CHAIN_DISPLACE)
    write_stats(io, m.stats)
    write_scalar(io, m.chain_length)
    return nothing
end

function read_move!(io::IO, m::EventChainDisplace)
    tag = read_scalar(io, UInt8)
    tag == MOVE_EVENT_CHAIN_DISPLACE || throw(ArgumentError("expected EventChainDisplace move (tag $MOVE_EVENT_CHAIN_DISPLACE), got tag $tag"))
    read_stats!(io, m.stats)
    chain_length = read_scalar(io, Float64)
    chain_length == m.chain_length || throw(ArgumentError("state EventChainDisplace chain_length = $chain_length does not match move chain_length = $(m.chain_length)"))
    return nothing
end

function write_move(io::IO, m::Reshape)
    write_scalar(io, MOVE_RESHAPE)
    write_stats(io, m.stats)
    write_scalar(io, Int64(m.slices[]))
    return nothing
end

function read_move!(io::IO, m::Reshape)
    tag = read_scalar(io, UInt8)
    tag == MOVE_RESHAPE || throw(ArgumentError("expected Reshape move (tag $MOVE_RESHAPE), got tag $tag"))
    read_stats!(io, m.stats)
    slices = Int(read_scalar(io, Int64))
    slices >= 2 || throw(ArgumentError("invalid Reshape slices $slices"))
    m.slices[] = slices
    return nothing
end

function write_move(io::IO, m::EndReshape)
    write_scalar(io, MOVE_END_RESHAPE)
    write_stats(io, m.stats)
    write_scalar(io, Int64(m.slices[]))
    return nothing
end

function read_move!(io::IO, m::EndReshape)
    tag = read_scalar(io, UInt8)
    tag == MOVE_END_RESHAPE || throw(ArgumentError("expected EndReshape move (tag $MOVE_END_RESHAPE), got tag $tag"))
    read_stats!(io, m.stats)
    slices = Int(read_scalar(io, Int64))
    slices >= 1 || throw(ArgumentError("invalid EndReshape slices $slices"))
    m.slices[] = slices
    return nothing
end

function write_move(io::IO, m::Permute)
    write_scalar(io, MOVE_PERMUTE)
    write_stats(io, m.stats)
    write_scalar(io, Int64(m.slices))
    return nothing
end

function read_move!(io::IO, m::Permute)
    tag = read_scalar(io, UInt8)
    tag == MOVE_PERMUTE || throw(ArgumentError("expected Permute move (tag $MOVE_PERMUTE), got tag $tag"))
    read_stats!(io, m.stats)
    slices = Int(read_scalar(io, Int64))
    slices == m.slices || throw(ArgumentError("state Permute slices = $slices does not match move slices = $(m.slices)"))
    return nothing
end

function write_move(io::IO, m::Wind)
    write_scalar(io, MOVE_WIND)
    write_stats(io, m.stats)
    return nothing
end

function read_move!(io::IO, m::Wind)
    tag = read_scalar(io, UInt8)
    tag == MOVE_WIND || throw(ArgumentError("expected Wind move (tag $MOVE_WIND), got tag $tag"))
    read_stats!(io, m.stats)
    return nothing
end

function write_screen(io::IO, sc::ShortRangeScreen)
    write_scalar(io, SCREEN_SHORT_RANGE)
    write_scalar(io, sc.rcut)
    return nothing
end

function read_screen!(io::IO, sc::ShortRangeScreen)
    tag = read_scalar(io, UInt8)
    tag == SCREEN_SHORT_RANGE || throw(ArgumentError("expected ShortRangeScreen (tag $SCREEN_SHORT_RANGE), got tag $tag"))
    rcut = read_scalar(io, Float64)
    rcut == sc.rcut || throw(ArgumentError("state ShortRangeScreen rcut = $rcut does not match move rcut = $(sc.rcut)"))
    return nothing
end

function write_screen(io::IO, sc::CoarseSliceScreen)
    write_scalar(io, SCREEN_COARSE_SLICE)
    write_scalar(io, Int64(sc.stride))
    return nothing
end

function read_screen!(io::IO, sc::CoarseSliceScreen)
    tag = read_scalar(io, UInt8)
    tag == SCREEN_COARSE_SLICE || throw(ArgumentError("expected CoarseSliceScreen (tag $SCREEN_COARSE_SLICE), got tag $tag"))
    stride = Int(read_scalar(io, Int64))
    stride == sc.stride || throw(ArgumentError("state CoarseSliceScreen stride = $stride does not match move stride = $(sc.stride)"))
    return nothing
end

function write_screen(io::IO, sc::CoarseInteractionScreen)
    write_scalar(io, SCREEN_COARSE_INTERACTION)
    write_scalar(io, Int64(sc.stride))
    write_scalar(io, parameter_hash(sc.interaction, UInt64(0)))
    return nothing
end

function read_screen!(io::IO, sc::CoarseInteractionScreen)
    tag = read_scalar(io, UInt8)
    tag == SCREEN_COARSE_INTERACTION || throw(ArgumentError("expected CoarseInteractionScreen (tag $SCREEN_COARSE_INTERACTION), got tag $tag"))
    stride = Int(read_scalar(io, Int64))
    stride == sc.stride || throw(ArgumentError("state CoarseInteractionScreen stride = $stride does not match move stride = $(sc.stride)"))
    h = read_scalar(io, UInt64)
    expected = parameter_hash(sc.interaction, UInt64(0))
    h == expected || throw(ArgumentError("state CoarseInteractionScreen interaction does not match move interaction"))
    return nothing
end

function write_move(io::IO, m::DelayedAcceptance)
    write_scalar(io, MOVE_DELAYED_ACCEPTANCE)
    write_stats(io, m.stats)
    write_stats(io, m.stage1_stats)
    write_stats(io, m.stage2_stats)
    write_screen(io, m.screen)
    write_move(io, m.move)
    return nothing
end

function read_move!(io::IO, m::DelayedAcceptance)
    tag = read_scalar(io, UInt8)
    tag == MOVE_DELAYED_ACCEPTANCE || throw(ArgumentError("expected DelayedAcceptance move (tag $MOVE_DELAYED_ACCEPTANCE), got tag $tag"))
    s_tot = read_stats_counts(io)
    s_1 = read_stats_counts(io)
    s_2 = read_stats_counts(io)
    s_1[1] == s_tot[1] && s_2[1] == s_1[2] && s_2[2] == s_tot[2] ||
        throw(ArgumentError("inconsistent DelayedAcceptance stage statistics counts"))
    read_screen!(io, m.screen)
    read_move!(io, m.move)
    set_stats_counts!(m.stats, s_tot)
    set_stats_counts!(m.stage1_stats, s_1)
    set_stats_counts!(m.stage2_stats, s_2)
    return nothing
end

function write_sector_tally(io::IO, t::SectorTally)
    write_scalar(io, t.g)
    write_scalar(io, t.z)
    write_scalar(io, t.attempts)
    write_scalar(io, Int64(t.cycles))
    write_scalar(io, t.g_cycles)
    write_scalar(io, t.z_cycles)
    write_scalar(io, t.gg)
    write_scalar(io, t.gz)
    write_scalar(io, t.zz)
    return nothing
end

function read_sector_tally(io::IO)
    g = read_scalar(io, Float64)
    z = read_scalar(io, Float64)
    attempts = read_scalar(io, Float64)
    cycles = Int(read_scalar(io, Int64))
    g_cycles = read_scalar(io, Float64)
    z_cycles = read_scalar(io, Float64)
    gg = read_scalar(io, Float64)
    gz = read_scalar(io, Float64)
    zz = read_scalar(io, Float64)
    cycles >= 0 && g >= 0 && z >= 0 && attempts >= 0 || throw(ArgumentError("invalid SectorTally values"))
    return SectorTally(g, z, attempts, cycles, g_cycles, z_cycles, gg, gz, zz)
end

write_tail(io::IO, ::AnalyticTail) = write_scalar(io, TAIL_ANALYTIC)

function write_tail(io::IO, t::AdaptiveTail)
    write_scalar(io, TAIL_ADAPTIVE)
    write_scalar(io, Int64(t.dim))
    write_scalar(io, Int64(t.nbins))
    write_scalar(io, t.floor)
    write_scalar(io, t.smoothing)
    write_array(io, t.counts)
    write_array(io, t.cdf)
    write_array(io, t.logp)
    return nothing
end

function read_tail!(io::IO, ::AnalyticTail)
    tag = read_scalar(io, UInt8)
    tag == TAIL_ANALYTIC || throw(ArgumentError("expected AnalyticTail (tag $TAIL_ANALYTIC), got tag $tag"))
    return nothing
end

function read_tail!(io::IO, t::AdaptiveTail)
    tag = read_scalar(io, UInt8)
    tag == TAIL_ADAPTIVE || throw(ArgumentError("expected AdaptiveTail (tag $TAIL_ADAPTIVE), got tag $tag"))
    dim = Int(read_scalar(io, Int64))
    nbins = Int(read_scalar(io, Int64))
    fl = read_scalar(io, Float64)
    sm = read_scalar(io, Float64)
    dim == t.dim || throw(ArgumentError("state AdaptiveTail dim = $dim does not match move dim = $(t.dim)"))
    nbins == t.nbins || throw(ArgumentError("state AdaptiveTail nbins = $nbins does not match move nbins = $(t.nbins)"))
    fl === t.floor || throw(ArgumentError("state AdaptiveTail floor = $fl does not match move floor = $(t.floor)"))
    sm === t.smoothing || throw(ArgumentError("state AdaptiveTail smoothing = $sm does not match move smoothing = $(t.smoothing)"))
    K = length(t.counts)
    counts = Vector{Float64}(undef, K)
    cdf = Vector{Float64}(undef, K)
    logp = Vector{Float64}(undef, K)
    read_array!(io, counts)
    read_array!(io, cdf)
    read_array!(io, logp)
    prev_cdf = 0.0
    for k in 1:K
        c = counts[k]
        f = cdf[k]
        lp = logp[k]
        (isfinite(c) && c >= 0.0) || throw(ArgumentError("invalid AdaptiveTail count $c at bin $k"))
        (isfinite(f) && prev_cdf <= f <= 1.0) || throw(ArgumentError("invalid AdaptiveTail cdf $f at bin $k"))
        # relative: the smallest cell probability, MIN_CELL_PROBABILITY, is known to about 1e-6 from the cdf
        isfinite(lp) && abs(exp(lp) - (f - prev_cdf)) <= 1.0e-5 * exp(lp) ||
            throw(ArgumentError("AdaptiveTail logp $lp at bin $k does not match the step $(f - prev_cdf) of its cdf"))
        prev_cdf = f
    end
    cdf[K] == 1.0 || throw(ArgumentError("invalid AdaptiveTail final cdf $(cdf[K]), expected 1.0"))
    copyto!(t.counts, counts)
    copyto!(t.cdf, cdf)
    copyto!(t.logp, logp)
    return nothing
end

function write_move(io::IO, m::OpenClose)
    write_scalar(io, MOVE_OPENCLOSE)
    write_stats(io, m.stats)
    write_scalar(io, Int64(m.slices))
    write_scalar(io, m.weights[OC_WEIGHT])
    write_scalar(io, m.weights[OC_ESTIMATE])
    write_scalar(io, m.tuned[] ? UInt8(1) : UInt8(0))
    l = m.ledger
    write_sector_tally(io, l.tallies[TALLY_CURRENT])
    write_sector_tally(io, l.tallies[TALLY_PREVIOUS])
    write_scalar(io, l.cycle[CYCLE_G])
    write_scalar(io, l.cycle[CYCLE_Z])
    write_scalar(io, Int64(l.state[LEDGER_WINDOWS]))
    write_scalar(io, Int64(l.state[LEDGER_EPOCH_END]))
    write_scalar(io, l.state[LEDGER_WAS_OPEN] != 0 ? UInt8(1) : UInt8(0))
    write_scalar(io, l.state[LEDGER_BEGUN] != 0 ? UInt8(1) : UInt8(0))
    write_tail(io, m.tail)
    return nothing
end

function read_move!(io::IO, m::OpenClose)
    tag = read_scalar(io, UInt8)
    tag == MOVE_OPENCLOSE || throw(ArgumentError("expected OpenClose move (tag $MOVE_OPENCLOSE), got tag $tag"))
    read_stats!(io, m.stats)
    slices = Int(read_scalar(io, Int64))
    slices == m.slices || throw(ArgumentError("state OpenClose slices = $slices does not match move slices = $(m.slices)"))
    w = read_scalar(io, Float64)
    0 < w < Inf || throw(ArgumentError("invalid OpenClose sector_weight $w"))
    est = read_scalar(io, Float64)
    0 < est < Inf || throw(ArgumentError("invalid OpenClose estimate $est"))
    tuned_byte = read_scalar(io, UInt8)
    tuned_byte == UInt8(0) || tuned_byte == UInt8(1) || throw(ArgumentError("invalid OpenClose tuned flag $tuned_byte"))
    current = read_sector_tally(io)
    previous = read_sector_tally(io)
    g_now = read_scalar(io, Float64)
    z_now = read_scalar(io, Float64)
    windows = Int(read_scalar(io, Int64))
    epoch_end = Int(read_scalar(io, Int64))
    was_open_byte = read_scalar(io, UInt8)
    begun_byte = read_scalar(io, UInt8)
    windows >= 0 && epoch_end >= 0 && g_now >= 0 && z_now >= 0 || throw(ArgumentError("invalid OpenClose ledger values"))
    (was_open_byte == UInt8(0) || was_open_byte == UInt8(1)) || throw(ArgumentError("invalid OpenClose was_open flag $was_open_byte"))
    (begun_byte == UInt8(0) || begun_byte == UInt8(1)) || throw(ArgumentError("invalid OpenClose begun flag $begun_byte"))
    read_tail!(io, m.tail)
    m.weights[OC_WEIGHT] = w
    m.weights[OC_ESTIMATE] = est
    m.tuned[] = tuned_byte == UInt8(1)
    l = m.ledger
    l.tallies[TALLY_CURRENT] = current
    l.tallies[TALLY_PREVIOUS] = previous
    l.cycle[CYCLE_G] = g_now
    l.cycle[CYCLE_Z] = z_now
    l.state[LEDGER_WINDOWS] = windows
    l.state[LEDGER_EPOCH_END] = epoch_end
    l.state[LEDGER_WAS_OPEN] = was_open_byte == UInt8(1) ? 1 : 0
    l.state[LEDGER_BEGUN] = begun_byte == UInt8(1) ? 1 : 0
    return nothing
end

function write_move(io::IO, m::AdvanceRecede)
    write_scalar(io, MOVE_ADVANCERECEDE)
    write_stats(io, m.stats)
    write_scalar(io, Int64(m.slices))
    return nothing
end

function read_move!(io::IO, m::AdvanceRecede)
    tag = read_scalar(io, UInt8)
    tag == MOVE_ADVANCERECEDE || throw(ArgumentError("expected AdvanceRecede move (tag $MOVE_ADVANCERECEDE), got tag $tag"))
    read_stats!(io, m.stats)
    slices = Int(read_scalar(io, Int64))
    slices == m.slices || throw(ArgumentError("state AdvanceRecede slices = $slices does not match move slices = $(m.slices)"))
    return nothing
end

function write_move(io::IO, m::Swap)
    write_scalar(io, MOVE_SWAP)
    write_stats(io, m.stats)
    write_scalar(io, Int64(m.slices))
    return nothing
end

function read_move!(io::IO, m::Swap)
    tag = read_scalar(io, UInt8)
    tag == MOVE_SWAP || throw(ArgumentError("expected Swap move (tag $MOVE_SWAP), got tag $tag"))
    read_stats!(io, m.stats)
    slices = Int(read_scalar(io, Int64))
    slices == m.slices || throw(ArgumentError("state Swap slices = $slices does not match move slices = $(m.slices)"))
    return nothing
end

write_moves_tuple(::IO, ::Tuple{}) = nothing
function write_moves_tuple(io::IO, moves::Tuple)
    write_move(io, first(moves))
    return write_moves_tuple(io, Base.tail(moves))
end

read_moves_tuple!(::IO, ::Tuple{}) = nothing
function read_moves_tuple!(io::IO, moves::Tuple)
    read_move!(io, first(moves))
    return read_moves_tuple!(io, Base.tail(moves))
end

function write_moves(io::IO, moves::Tuple)
    write_scalar(io, Int64(length(moves)))
    write_moves_tuple(io, moves)
    return nothing
end

function read_moves!(io::IO, moves::Tuple)
    nmoves = Int(read_scalar(io, Int64))
    nmoves == length(moves) || throw(ArgumentError("state holds $nmoves moves, expected $(length(moves))"))
    read_moves_tuple!(io, moves)
    return moves
end

# ---------------------------------------------------------------------------------------------
# Observables and accumulators section

function write_binning(io::IO, acc::BinningAccumulator)
    write_scalar(io, ACC_BINNING)
    write_scalar(io, Int64(NLEVELS))
    write_array(io, acc.deviations)
    write_array(io, acc.squares)
    for c in acc.counts
        write_scalar(io, Int64(c))
    end
    write_array(io, acc.pending)
    write_scalar(io, acc.sums[TOTAL])
    write_scalar(io, acc.sums[SHIFT])
    write_array(io, acc.first_blocks)
    write_scalar(io, Int64(length(acc.chains) ÷ CHAIN_STRIDE))
    write_array(io, acc.chains)
    for w in 1:(STREAM_WORDS * nchains(acc))
        write_scalar(io, Int64(acc.streams[w]))
    end
    return nothing
end

function read_binning!(io::IO, acc::BinningAccumulator)
    tag = read_scalar(io, UInt8)
    tag == ACC_BINNING || throw(ArgumentError("expected BinningAccumulator (tag $ACC_BINNING), got tag $tag"))
    nlevels = Int(read_scalar(io, Int64))
    nlevels == NLEVELS || throw(ArgumentError("state BinningAccumulator has $nlevels levels, expected $NLEVELS"))
    deviations = Vector{Float64}(undef, NLEVELS)
    squares = Vector{Float64}(undef, NLEVELS)
    counts = Vector{Int}(undef, NLEVELS)
    pending = Vector{Float64}(undef, NLEVELS)
    read_array!(io, deviations)
    read_array!(io, squares)
    for l in 1:NLEVELS
        c = Int(read_scalar(io, Int64))
        c >= 0 || throw(ArgumentError("negative block count $c in BinningAccumulator"))
        counts[l] = c
    end
    read_array!(io, pending)
    total = read_scalar(io, Float64)
    shift = read_scalar(io, Float64)
    first_blocks = Vector{Float64}(undef, NLEVELS)
    read_array!(io, first_blocks)
    nchains = Int(read_scalar(io, Int64))
    nchains >= 0 || throw(ArgumentError("negative chain count $nchains in BinningAccumulator"))
    chains = Vector{Float64}(undef, CHAIN_STRIDE * nchains)
    read_array!(io, chains)
    streams = Vector{Int}(undef, STREAM_WORDS * (nchains + 1))
    for w in eachindex(streams)
        streams[w] = Int(read_scalar(io, Int64))
    end
    copyto!(acc.deviations, deviations)
    copyto!(acc.squares, squares)
    copyto!(acc.counts, counts)
    copyto!(acc.pending, pending)
    acc.sums[TOTAL] = total
    acc.sums[SHIFT] = shift
    copyto!(acc.first_blocks, first_blocks)
    resize!(acc.chains, CHAIN_STRIDE * nchains)
    copyto!(acc.chains, chains)
    length(acc.streams) < length(streams) && resize!(acc.streams, length(streams))
    copyto!(acc.streams, streams)
    return acc
end

# Everything of `src` into `dest`, chains and streams included.
function copy_binning!(dest::BinningAccumulator, src::BinningAccumulator)
    copyto!(dest.deviations, src.deviations)
    copyto!(dest.squares, src.squares)
    copyto!(dest.counts, src.counts)
    copyto!(dest.pending, src.pending)
    copyto!(dest.sums, src.sums)
    copyto!(dest.first_blocks, src.first_blocks)
    resize!(dest.chains, length(src.chains))
    copyto!(dest.chains, src.chains)
    length(dest.streams) < length(src.streams) && resize!(dest.streams, length(src.streams))
    copyto!(dest.streams, src.streams)
    return dest
end

function write_ratio(io::IO, acc::RatioAccumulator)
    write_scalar(io, ACC_RATIO)
    write_binning(io, acc.numerator)
    write_binning(io, acc.denominator)
    write_binning(io, acc.sum)
    return nothing
end

function read_ratio!(io::IO, acc::RatioAccumulator)
    tag = read_scalar(io, UInt8)
    tag == ACC_RATIO || throw(ArgumentError("expected RatioAccumulator (tag $ACC_RATIO), got tag $tag"))
    read_binning!(io, acc.numerator)
    read_binning!(io, acc.denominator)
    read_binning!(io, acc.sum)
    return acc
end

function write_histogram(io::IO, acc::HistogramAccumulator)
    write_scalar(io, ACC_HISTOGRAM)
    write_scalar(io, Int64(size(acc.numerators, 1)))
    write_scalar(io, Int64(size(acc.denominators, 1)))
    write_scalar(io, Int64(size(acc.numerators, 2)))
    for e in 1:HIST_STATE_ENTRIES
        write_scalar(io, Int64(acc.state[e]))
    end
    write_array(io, acc.numerators)
    write_array(io, acc.denominators)
    write_scalar(io, Int64(nchains(acc) - 1))
    write_array(io, acc.chains)
    for w in 1:(STREAM_WORDS * nchains(acc))
        write_scalar(io, Int64(acc.streams[w]))
    end
    foreach(p -> write_binning(io, p), acc.projections)
    return nothing
end

# Everything is read and checked before `acc` changes, so that a stream that ends early or holds another shape leaves it as
# it was.
function read_histogram!(io::IO, acc::HistogramAccumulator)
    tag = read_scalar(io, UInt8)
    tag == ACC_HISTOGRAM || throw(ArgumentError("expected HistogramAccumulator (tag $ACC_HISTOGRAM), got tag $tag"))
    np = Int(read_scalar(io, Int64))
    nden = Int(read_scalar(io, Int64))
    nb = Int(read_scalar(io, Int64))
    np == size(acc.numerators, 1) || throw(ArgumentError("state HistogramAccumulator has $np points, expected $(size(acc.numerators, 1))"))
    nden == size(acc.denominators, 1) || throw(ArgumentError("state HistogramAccumulator has $nden denominators, expected $(size(acc.denominators, 1))"))
    nb == size(acc.numerators, 2) || throw(ArgumentError("state HistogramAccumulator has $nb blocks, expected $(size(acc.numerators, 2))"))
    state = [Int(read_scalar(io, Int64)) for _ in 1:HIST_STATE_ENTRIES]
    block_length, complete, filling, samples = state[HIST_BLOCK_LENGTH], state[HIST_COMPLETE], state[HIST_FILLING], state[HIST_SAMPLES]
    block_length >= 1 || throw(ArgumentError("invalid HistogramAccumulator block_length $block_length"))
    0 <= complete < NBLOCKS || throw(ArgumentError("invalid HistogramAccumulator complete count $complete"))
    0 <= filling < block_length || throw(ArgumentError("invalid HistogramAccumulator filling count $filling"))
    samples >= 0 || throw(ArgumentError("invalid HistogramAccumulator sample count $samples"))
    state[HIST_STRIDE] == acc.state[HIST_STRIDE] && state[HIST_N1] == acc.state[HIST_N1] && state[HIST_N2] == acc.state[HIST_N2] ||
        throw(ArgumentError("state HistogramAccumulator has another shape"))
    1 <= state[HIST_NEXT_READ] - samples <= state[HIST_STRIDE] ||
        throw(ArgumentError("invalid HistogramAccumulator next read $(state[HIST_NEXT_READ])"))
    state[HIST_BEFORE] == (state[HIST_NEXT_READ] == samples + 1 ? NBLOCKS : complete) ||
        throw(ArgumentError("invalid HistogramAccumulator column $(state[HIST_BEFORE] + 1)"))
    num_buf = Matrix{Float64}(undef, np, nb)
    den_buf = Matrix{Float64}(undef, nden, nb)
    read_array!(io, num_buf)
    read_array!(io, den_buf)
    nchains = Int(read_scalar(io, Int64))
    nchains >= 0 || throw(ArgumentError("negative chain count $nchains in HistogramAccumulator"))
    chains = Vector{Float64}(undef, chain_stride(acc) * nchains)
    read_array!(io, chains)
    streams = Vector{Int}(undef, STREAM_WORDS * (nchains + 1))
    for w in eachindex(streams)
        streams[w] = Int(read_scalar(io, Int64))
    end
    projections = ntuple(_ -> BinningAccumulator(), Val(NPROJECTIONS))
    foreach(p -> read_binning!(io, p), projections)
    copyto!(acc.numerators, num_buf)
    copyto!(acc.denominators, den_buf)
    copyto!(acc.state, state)
    resize!(acc.chains, length(chains))
    copyto!(acc.chains, chains)
    length(acc.streams) < length(streams) && resize!(acc.streams, length(streams))
    copyto!(acc.streams, streams)
    foreach(copy_binning!, acc.projections, projections)
    return acc
end

# Fieldwise traversal over observables: only the three accumulator types hold sample state;
# scratch arrays, OpenClose references and immutable setup parameters are skipped.
write_obs_field(io::IO, acc::BinningAccumulator) = (write_binning(io, acc); nothing)
write_obs_field(io::IO, acc::RatioAccumulator) = (write_ratio(io, acc); nothing)
write_obs_field(io::IO, acc::HistogramAccumulator) = (write_histogram(io, acc); nothing)
write_obs_field(io::IO, d::ParameterDerivative) = (write_histogram(io, d.moments); nothing)
write_obs_field(io::IO, o::CanonicalProjection) = (write_histogram(io, o.profile); nothing)
write_obs_field(io::IO, o::OperatorITCF) = (write_histogram(io, o.profile); nothing)
write_obs_field(io::IO, c::ControlVariateCalibration) = (write_histogram(io, c.samples); nothing)
function write_obs_field(io::IO, e::ControlVariateEnergy)
    write_scalar(io, Int64(length(e.weights)))
    write_array(io, e.weights)
    write_binning(io, e.acc)
    write_obs_tuple(io, e.components)
    return nothing
end
write_obs_field(::IO, ::AbstractArray) = nothing
write_obs_field(::IO, ::OpenClose) = nothing
@generated function write_obs_field(io::IO, x::T) where {T}
    isbitstype(T) && return :nothing
    return quote
        $((:(write_obs_field(io, getfield(x, $i))) for i in walked_fields(T))...)
        return nothing
    end
end

read_obs_field!(io::IO, acc::BinningAccumulator) = (read_binning!(io, acc); nothing)
read_obs_field!(io::IO, acc::RatioAccumulator) = (read_ratio!(io, acc); nothing)
read_obs_field!(io::IO, acc::HistogramAccumulator) = (read_histogram!(io, acc); nothing)
read_obs_field!(io::IO, d::ParameterDerivative) = (read_histogram!(io, d.moments); nothing)
read_obs_field!(io::IO, o::CanonicalProjection) = (read_histogram!(io, o.profile); nothing)
read_obs_field!(io::IO, o::OperatorITCF) = (read_histogram!(io, o.profile); nothing)
read_obs_field!(io::IO, c::ControlVariateCalibration) = (read_histogram!(io, c.samples); nothing)
function read_control_variate_state_weights(io::IO, e::ControlVariateEnergy)
    K = Int(read_scalar(io, Int64))
    K == length(e.weights) ||
        throw(ArgumentError("state ControlVariateEnergy has $K components, expected $(length(e.weights))"))
    w = Vector{Float64}(undef, K)
    read_array!(io, w)
    return w
end
function read_obs_field!(io::IO, e::ControlVariateEnergy)
    w = read_control_variate_state_weights(io, e)
    check_control_variate_weights(w)
    tmp_acc = BinningAccumulator()
    read_binning!(io, tmp_acc)
    tmp_components = map(_ -> BinningAccumulator(), e.components)
    read_obs_tuple!(io, tmp_components)
    copyto!(e.weights, w)
    copy_binning!(e.acc, tmp_acc)
    foreach(copy_binning!, e.components, tmp_components)
    return nothing
end
read_obs_field!(::IO, ::AbstractArray) = nothing
read_obs_field!(::IO, ::OpenClose) = nothing
@generated function read_obs_field!(io::IO, x::T) where {T}
    isbitstype(T) && return :nothing
    return quote
        $((:(read_obs_field!(io, getfield(x, $i))) for i in walked_fields(T))...)
        return nothing
    end
end

function pool_obs_field!(io::IO, acc::BinningAccumulator)
    tmp = BinningAccumulator()
    read_binning!(io, tmp)
    pool!(acc, tmp)
    return nothing
end
function pool_obs_field!(io::IO, acc::RatioAccumulator)
    tmp = RatioAccumulator()
    read_ratio!(io, tmp)
    pool!(acc, tmp)
    return nothing
end
function pool_obs_field!(io::IO, acc::HistogramAccumulator)
    tmp = empty_like(acc)
    read_histogram!(io, tmp)
    pool!(acc, tmp)
    return nothing
end
function check_control_variate_state_weights(io::IO, e::ControlVariateEnergy)
    w = read_control_variate_state_weights(io, e)
    w == e.weights ||
        throw(ArgumentError("cannot pool ControlVariateEnergy observables with different weights"))
    return nothing
end

pool_obs_field!(io::IO, d::ParameterDerivative) = pool_obs_field!(io, d.moments)
pool_obs_field!(io::IO, o::CanonicalProjection) = pool_obs_field!(io, o.profile)
pool_obs_field!(io::IO, o::OperatorITCF) = pool_obs_field!(io, o.profile)
function pool_obs_field!(io::IO, e::ControlVariateEnergy)
    check_control_variate_state_weights(io, e)
    pool_obs_field!(io, e.acc)
    pool_obs_tuple!(io, e.components)
    return nothing
end
pool_obs_field!(::IO, ::AbstractArray) = nothing
pool_obs_field!(::IO, ::OpenClose) = nothing
@generated function pool_obs_field!(io::IO, x::T) where {T}
    isbitstype(T) && return :nothing
    return quote
        $((:(pool_obs_field!(io, getfield(x, $i))) for i in walked_fields(T))...)
        return nothing
    end
end

write_obs_tuple(::IO, ::Tuple{}) = nothing
function write_obs_tuple(io::IO, obs::Tuple)
    write_obs_field(io, first(obs))
    return write_obs_tuple(io, Base.tail(obs))
end

read_obs_tuple!(::IO, ::Tuple{}) = nothing
function read_obs_tuple!(io::IO, obs::Tuple)
    read_obs_field!(io, first(obs))
    return read_obs_tuple!(io, Base.tail(obs))
end

# The refusals of pooling the observables of a stream into `obs`, read from the stream without changing `obs`.
function check_obs_field(io::IO, acc::BinningAccumulator)
    tmp = BinningAccumulator()
    read_binning!(io, tmp)
    return check_pool(acc, tmp)
end
function check_obs_field(io::IO, acc::RatioAccumulator)
    tmp = RatioAccumulator()
    read_ratio!(io, tmp)
    return check_pool(acc, tmp)
end
function check_obs_field(io::IO, acc::HistogramAccumulator)
    tmp = empty_like(acc)
    read_histogram!(io, tmp)
    return check_pool(acc, tmp)
end
check_obs_field(io::IO, d::ParameterDerivative) = check_obs_field(io, d.moments)
check_obs_field(io::IO, o::CanonicalProjection) = check_obs_field(io, o.profile)
check_obs_field(io::IO, o::OperatorITCF) = check_obs_field(io, o.profile)
function check_obs_field(io::IO, e::ControlVariateEnergy)
    check_control_variate_state_weights(io, e)
    check_obs_field(io, e.acc)
    check_obs_tuple(io, e.components)
    return nothing
end
check_obs_field(::IO, ::AbstractArray) = nothing
check_obs_field(::IO, ::OpenClose) = nothing
@generated function check_obs_field(io::IO, x::T) where {T}
    isbitstype(T) && return :nothing
    return quote
        $((:(check_obs_field(io, getfield(x, $i))) for i in walked_fields(T))...)
        return nothing
    end
end

check_obs_tuple(::IO, ::Tuple{}) = nothing
function check_obs_tuple(io::IO, obs::Tuple)
    check_obs_field(io, first(obs))
    return check_obs_tuple(io, Base.tail(obs))
end

pool_obs_tuple!(::IO, ::Tuple{}) = nothing
function pool_obs_tuple!(io::IO, obs::Tuple)
    pool_obs_field!(io, first(obs))
    return pool_obs_tuple!(io, Base.tail(obs))
end

function write_observables_payload(io::IO, obs::Tuple)
    write_scalar(io, Int64(length(obs)))
    write_obs_tuple(io, obs)
    return nothing
end

function read_observables_payload!(io::IO, obs::Tuple)
    nobs = Int(read_scalar(io, Int64))
    nobs == length(obs) || throw(ArgumentError("state holds $nobs observables, expected $(length(obs))"))
    read_obs_tuple!(io, obs)
    return obs
end

# Every refusal is found in a first pass that only reads, and the stream is pooled in a second, so that a refusal
# leaves `obs` as it was.
function pool_observables_payload!(io::IO, obs::Tuple)
    start = position(io)
    nobs = Int(read_scalar(io, Int64))
    nobs == length(obs) || throw(ArgumentError("state holds $nobs observables, expected $(length(obs))"))
    check_obs_tuple(io, obs)
    seek(io, start)
    read_scalar(io, Int64)
    pool_obs_tuple!(io, obs)
    return obs
end

# ---------------------------------------------------------------------------------------------
# Ladder section: the state of a `Tempering` or `TemperingBatch` beyond its rungs. The rungs follow
# as one system payload and one move payload each, and the observables as one payload per entry of
# the observables vector. `write_ladder` and `read_ladder!` of each ladder type write and validate the
# scalars, points and swap counters (a ladder whose points moved is rebuilt at the stored points
# before its rungs are read, so that every rung has the Hamiltonian its configuration was drawn
# with); the swap statistics are shared.

check_not_ladder(flags::UInt32) =
    (flags & SECTION_LADDER) == 0 ||
    throw(ArgumentError("the stream holds the state of a tempering ladder: read it with `read_state!(io, ladder, observables)`"))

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

function write_ladder_state(io::IO, o::AbstractLadder, observables::AbstractVector, flags::UInt32)
    write_header(io, flags)
    write_section(io, SECTION_LADDER, buf -> (write_ladder(buf, o); write_swap_statistics(buf, o.stats)))
    write_section(io, SECTION_SYSTEM, buf -> foreach(s -> write_system(buf, s), o.systems))
    write_section(io, SECTION_MOVES, buf -> foreach(m -> write_moves(buf, m), o.moves))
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
    read_section_header(io, SECTION_SYSTEM)
    for s in o.systems
        read_system!(io, s)
    end
    read_section_header(io, SECTION_MOVES)
    for m in o.moves
        read_moves!(io, m)
    end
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
# Public API

"""
    write_state(io::IO, s::System)
    write_state(io::IO, s::System, moves::Tuple)
    write_state(io::IO, s::System, moves::Tuple, observables)
    write_state(io::IO, observables)
    write_state(io::IO, ladder)
    write_state(io::IO, ladder, observables::AbstractVector)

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

"""
    read_state!(io::IO, s::System)
    read_state!(io::IO, s::System, moves::Tuple)
    read_state!(io::IO, s::System, moves::Tuple, observables)
    read_state!(io::IO, observables)
    read_state!(io::IO, ladder)
    read_state!(io::IO, ladder, observables::AbstractVector)

Restore a versioned binary checkpoint from `io` into `s`, `moves` and/or `observables` (a
`Tuple` or `NamedTuple`). Validates the format header, system dimensions, ensemble,
parameters, move types and accumulator shapes, throwing an `ArgumentError` on any mismatch or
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
"""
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
if the stream is invalid, lacks an observables section, or does not match the shapes of
`observables`. Returns `nothing`.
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

Read the observables section from a saved state stream or file and pool its accumulators into
`observables` (a `Tuple` or `NamedTuple`) via [`PathIntegralMonteCarlo.pool!`](@ref), preserving blocked errors
and between-replica moments for [`replica_error`](@ref). As `pool!`, throws an `ArgumentError` when the file holds a
chain of a stream that `observables` hold already, such as the same file pooled twice, and every refusal is found
before anything is pooled, so that `observables` are left as they were; `io` must therefore be seekable. Skips any system or moves sections
in the file, so independent cluster tasks can be merged offline without constructing a
[`System`](@ref) or moves for each file. Returns `observables`.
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
save_state(path::AbstractString, o::AbstractLadder) = save_atomic(io -> write_state(io, o), path)
save_state(path::AbstractString, o::AbstractLadder, observables::AbstractVector) =
    save_atomic(io -> write_state(io, o, observables), path)

"""
    load_state!(path::AbstractString, s::System)
    load_state!(path::AbstractString, s::System, moves::Tuple)
    load_state!(path::AbstractString, s::System, moves::Tuple, observables)
    load_state!(path::AbstractString, observables)
    load_state!(path::AbstractString, ladder[, observables]; executor = SerialEx())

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
