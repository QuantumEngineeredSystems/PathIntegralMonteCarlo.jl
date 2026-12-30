# MPIEx: independent replicas and coupled non-reversible parallel tempering across MPI ranks
# (docs/architecture/decisions/0094-mpi-extension.md). Loaded automatically by Julia when the
# user loads MPI. Core PIMC stays free of MPI and remains trimmable.
module PIMCMPIExt

using MPI: MPI
using PathIntegralMonteCarlo: PathIntegralMonteCarlo, MPIEx, SerialEx, Tempering, ThreadedEx, measure!, thermalise!

# ---------------------------------------------------------------------------------------------
# Boundary validation and rank partitioning

function check_mpi(executor::MPIEx)
    MPI.Initialized() || throw(ArgumentError("MPI must be initialized (`MPI.Init()`) before using MPIEx"))
    executor.comm isa MPI.Comm ||
        throw(ArgumentError("MPIEx requires an MPI.Comm, got $(typeof(executor.comm))"))
    (executor.local_executor isa SerialEx || executor.local_executor isa ThreadedEx) ||
        throw(ArgumentError("MPIEx local_executor must be SerialEx() or ThreadedEx(), got $(typeof(executor.local_executor))"))
    comm = executor.comm::MPI.Comm
    return comm, MPI.Comm_size(comm), MPI.Comm_rank(comm)
end

# Contiguous partition of `1:count` across `nprocs` ranks (0-based `rank`), in strict
# ascending order so gathered buffers are already ordered `1:count`.
function rank_replicas(count::Int, nprocs::Int, rank::Int)
    base, rem = divrem(count, nprocs)
    lo = rank * base + min(rank, rem) + 1
    len = base + (rank < rem ? 1 : 0)
    return lo:(lo + len - 1)
end

function run_local_range(f::F, local_executor::PathIntegralMonteCarlo.AbstractExecutor, range::UnitRange{Int}) where {F}
    isempty(range) && return nothing
    offset = first(range) - 1
    PathIntegralMonteCarlo.foreach_replica(k -> f(offset + k), local_executor, length(range))
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Gathering of observable accumulators: the parts travel as the observables of a state file do
# (`write_obs_field`, `read_obs_field!`), the one definition of what an observable holds.

function gather_observable_parts!(parts, local_range::UnitRange{Int}, comm::MPI.Comm)
    io = IOBuffer()
    for i in local_range
        PathIntegralMonteCarlo.write_obs_field(io, parts[i])
    end
    local_bytes = take!(io)
    counts = MPI.Allgather(Cint(length(local_bytes)), comm)
    recvbuf = Vector{UInt8}(undef, sum(Int, counts))
    MPI.Allgatherv!(local_bytes, MPI.VBuffer(recvbuf, counts), comm)
    rio = IOBuffer(recvbuf)
    for i in eachindex(parts)
        PathIntegralMonteCarlo.read_obs_field!(rio, parts[i])
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Independent Replicas on MPIEx

function PathIntegralMonteCarlo.run_thermalise!(r, steps::Int, executor::MPIEx)
    _, nprocs, rank = check_mpi(executor)
    local_range = rank_replicas(length(r), nprocs, rank)
    run_local_range(i -> thermalise!(r.systems[i], r.moves[i]; steps), executor.local_executor, local_range)
    return nothing
end

function PathIntegralMonteCarlo.converge_interval(r::PathIntegralMonteCarlo.Replicas, executor::MPIEx)
    comm, _, _ = check_mpi(executor)
    buf = Int[PathIntegralMonteCarlo.sampling_interval(r[1])]
    MPI.Bcast!(buf, comm; root = 0)
    return buf[1]
end

function PathIntegralMonteCarlo.run_measure!(r, parts, steps::Int, every::Int, executor::MPIEx)
    comm, nprocs, rank = check_mpi(executor)
    local_range = rank_replicas(length(r), nprocs, rank)
    abort_on_error(comm) do
        for i in local_range
            PathIntegralMonteCarlo.check_tuned_all(r.moves[i])
        end
        run_local_range(i -> measure!(r.systems[i], r.moves[i], parts[i]; steps, every), executor.local_executor, local_range)
        gather_observable_parts!(parts, local_range, comm)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Coupled non-reversible parallel tempering (DEO) on MPIEx
#
# Each rank runs a contiguous block of rungs (`rank_replicas`) and keeps a copy of every other rung.
# A pair inside a block swaps as on one process (`swap_pair!`). A pair across two blocks is decided by
# both of its ranks from the same numbers, so the chain is the one of `SerialEx` for any number of
# ranks: each rank evaluates its own configuration under the partner's Hamiltonian
# (`log_weight_ratio`, after taking the partner's tuned sector weight), the two ratios are exchanged
# and summed lower rung first as in `log_weight_difference`, and the decision is drawn from the keyed
# Philox stream of the pair (`swap_accepted`). The two ranks exchange their decisions and throw if they
# differ. An accepted swap carries what the in-memory swap moves (`foreach_moved_array`, received into
# the copy of the partner rung and copied in), and the receiving rank rebuilds the rest
# (`settle_received!`). At the end of every call each rank sends its rungs, with their moves, to every
# other rank as a state file holds them (`share_rungs!`), so that every rank holds the whole ladder
# of `SerialEx` between calls: `t[i]`, a checkpoint, and the rebuild of the rungs at adapted points read
# current rungs on every rank. An exception inside a call aborts the communicator, so that no rank
# waits on a partner that has stopped.

struct SwapBuffers
    ratio_send::Vector{Float64}
    ratio_recv::Vector{Float64}
    meta_send::Vector{Int}
    meta_recv::Vector{Int}
    decision_send::Vector{Int}
    decision_recv::Vector{Int}
end

SwapBuffers() = SwapBuffers(zeros(1), zeros(1), zeros(Int, 10), zeros(Int, 10), zeros(Int, 1), zeros(Int, 1))

function pack_meta!(buf::Vector{Int}, s::PathIntegralMonteCarlo.System, direction::Int, walker::Int)
    x = PathIntegralMonteCarlo.moved_scalars(s)
    buf[1] = x.count
    buf[2] = x.head
    buf[3] = x.slice
    buf[4] = x.gap
    buf[5] = x.limit
    buf[6] = reinterpret(Int, x.max_radius)
    buf[7] = x.spilled
    buf[8] = length(s.cells.label)
    buf[9] = direction
    buf[10] = walker
    return nothing
end

unpack_scalars(buf::Vector{Int}) =
    PathIntegralMonteCarlo.MovedScalars(buf[1], buf[2], buf[3], buf[4], buf[5], reinterpret(Float64, buf[6]), buf[7])

# The swap of pair `(i, i + 1)` across ranks, seen from rung `self` (`i` or `i + 1`) whose partner rung
# `other` lives on `partner`. Both ranks run it with the same `i` and reach the same decision.
function cross_swap!(t::Tempering, i::Int, self::Int, other::Int, partner::Int, comm::MPI.Comm, buf::SwapBuffers)
    s, m = t.systems[self], t.moves[self]
    o, mo = t.systems[other], t.moves[other]
    if PathIntegralMonteCarlo.has_worm(m)
        buf.ratio_send[1] = PathIntegralMonteCarlo.sector_weight(PathIntegralMonteCarlo.worm_move(m))
        MPI.Sendrecv!(buf.ratio_send, buf.ratio_recv, comm; dest = partner, source = partner, sendtag = 0, recvtag = 0)
        PathIntegralMonteCarlo.set_sector_weight!(PathIntegralMonteCarlo.worm_move(mo), buf.ratio_recv[1])
    end
    mine = PathIntegralMonteCarlo.log_weight_ratio(s, m, o, mo)
    buf.ratio_send[1] = mine
    MPI.Sendrecv!(buf.ratio_send, buf.ratio_recv, comm; dest = partner, source = partner, sendtag = 1, recvtag = 1)
    Δ = self == i ? mine + buf.ratio_recv[1] : buf.ratio_recv[1] + mine
    accepted = PathIntegralMonteCarlo.swap_accepted(t, i, Δ)
    buf.decision_send[1] = Int(accepted)
    MPI.Sendrecv!(buf.decision_send, buf.decision_recv, comm; dest = partner, source = partner, sendtag = 4, recvtag = 4)
    buf.decision_recv[1] == Int(accepted) ||
        error("the two ranks of swap pair $i reached different decisions: the ladders of the ranks differ")
    if accepted
        st = t.stats
        pack_meta!(buf.meta_send, s, st.direction[self, 1], st.walker[self, 1])
        MPI.Sendrecv!(buf.meta_send, buf.meta_recv, comm; dest = partner, source = partner, sendtag = 2, recvtag = 2)
        st.direction[other, 1] = buf.meta_recv[9]
        st.walker[other, 1] = buf.meta_recv[10]
        # the copy of the partner rung takes the partner's cell slots, so that both ranks see one shape
        label = buf.meta_recv[8]
        if PathIntegralMonteCarlo.cells_growable(o.cells) && length(o.cells.label) != label
            PathIntegralMonteCarlo.grow_cells!(o.cells, o.dim, label ÷ length(o.cells.occupancy))
        end
        mv = PathIntegralMonteCarlo.moved_caches(s, o, PathIntegralMonteCarlo.same_potential(s, o), PathIntegralMonteCarlo.same_interaction(s, o))
        PathIntegralMonteCarlo.foreach_moved_array(s, o, mv) do mine_array, received
            MPI.Sendrecv!(mine_array, received, comm; dest = partner, source = partner, sendtag = 3, recvtag = 3)
            copyto!(mine_array, received)
        end
        limit = PathIntegralMonteCarlo.has_worm(m) ? PathIntegralMonteCarlo.largest_gap(PathIntegralMonteCarlo.worm_move(m), s) : 0
        PathIntegralMonteCarlo.settle_received!(s, unpack_scalars(buf.meta_recv), limit, mv)
    end
    PathIntegralMonteCarlo.record_swap!(t.stats, 1, i, PathIntegralMonteCarlo.acceptance_probability(Δ), accepted)
    return nothing
end

# One DEO round on the block `rungs` of rank `rank`: the pairs inside the block, then the pairs across
# the block boundaries, those after even ranks first and after odd ranks second, so that every rank
# takes part in at most one exchange at a time and none waits on a chain of others.
function mpi_swap_round!(t::Tempering, rungs::UnitRange{Int}, rank::Int, nprocs::Int, comm::MPI.Comm, buf::SwapBuffers)
    active(i) = isodd(i) == t.even
    for i in first(rungs):(last(rungs) - 1)
        active(i) && PathIntegralMonteCarlo.swap_pair!(t, i)
    end
    for phase in 0:1
        if rank < nprocs - 1 && rank % 2 == phase
            i = last(rungs)
            active(i) && cross_swap!(t, i, i, i + 1, rank + 1, comm, buf)
        end
        if rank > 0 && (rank - 1) % 2 == phase
            i = first(rungs) - 1
            active(i) && cross_swap!(t, i, i + 1, i, rank - 1, comm, buf)
        end
    end
    t.even = !t.even
    t.rounds += 1
    return nothing
end

# The shared statistics and swap counters on every rank after a call: each entry comes from the rank
# that keeps it current (a pair from the rank of its lower rung, the label of a rung from its own rank,
# the round trips, counted at pair 1, from the rank of rung 1), the others contribute zero to the sum.
function sync_ladder!(t::Tempering, rungs::UnitRange{Int}, rank::Int, comm::MPI.Comm)
    K = length(t)
    st = t.stats
    for i in 1:(K - 1)
        i in rungs && continue
        st.attempts[i, 1] = 0
        st.accepts[i, 1] = 0
        st.probability[i, 1] = 0.0
        t.swap_counters[i] = 0
    end
    for k in 1:K
        k in rungs && continue
        st.direction[k, 1] = 0
        st.walker[k, 1] = 0
    end
    rank == 0 || fill!(st.trips, 0)
    MPI.Allreduce!(st.attempts, +, comm)
    MPI.Allreduce!(st.accepts, +, comm)
    MPI.Allreduce!(st.probability, +, comm)
    MPI.Allreduce!(st.direction, +, comm)
    MPI.Allreduce!(st.walker, +, comm)
    MPI.Allreduce!(st.trips, +, comm)
    MPI.Allreduce!(t.swap_counters, +, comm)
    return nothing
end

# Every rung and its moves on every rank: each rank sends its block as a state file holds it
# (`write_system`, `write_moves`) and reads the blocks of the others into its copies, so that a copy is
# the rung itself, generator state and caches included.
function share_rungs!(t::Tempering, rungs::UnitRange{Int}, nprocs::Int, comm::MPI.Comm)
    io = IOBuffer()
    for i in rungs
        PathIntegralMonteCarlo.write_system(io, t.systems[i])
        PathIntegralMonteCarlo.write_moves(io, t.moves[i])
    end
    local_bytes = take!(io)
    counts = MPI.Allgather(Cint(length(local_bytes)), comm)
    recvbuf = Vector{UInt8}(undef, sum(Int, counts))
    MPI.Allgatherv!(local_bytes, MPI.VBuffer(recvbuf, counts), comm)
    rio = IOBuffer(recvbuf)
    for r in 0:(nprocs - 1)
        block = rank_replicas(length(t), nprocs, r)
        if block == rungs
            skip(rio, length(local_bytes))
            continue
        end
        for i in block
            PathIntegralMonteCarlo.read_system!(rio, t.systems[i])
            PathIntegralMonteCarlo.read_moves!(rio, t.moves[i])
        end
    end
    return nothing
end

function check_mpi_tempering(t::Tempering, executor::MPIEx)
    comm, nprocs, rank = check_mpi(executor)
    K = length(t)
    nprocs <= K || throw(ArgumentError("MPIEx tempering needs at most one rank per replica, got $nprocs ranks for $K replicas"))
    return comm, rank_replicas(K, nprocs, rank), rank, nprocs
end

# The body of a call after its checks: an exception on one rank aborts the communicator, since its
# partners would otherwise wait on it for ever. `MPI.Abort` ends the process before the exception
# reaches a caller that could show it, so the extension writes it to `stderr` first: the one print of
# the package, in an extension that is not part of a trimmed binary (ADR 0150).
function abort_on_error(f::F, comm::MPI.Comm) where {F}
    try
        f()
    catch err
        showerror(stderr, err, catch_backtrace())
        println(stderr)
        MPI.Abort(comm, 1)
    end
    return nothing
end

function PathIntegralMonteCarlo.run_tempering_thermalise!(t::Tempering, steps::Int, swap_every::Int, executor::MPIEx)
    comm, rungs, rank, nprocs = check_mpi_tempering(t, executor)
    # every rank checks every rung, in the order of `SerialEx`, so that all of them refuse together
    cumulatives = [PathIntegralMonteCarlo.check_thermalise(t.systems[i], t.moves[i]) for i in eachindex(t)]
    abort_on_error(comm) do
        for i in rungs
            PathIntegralMonteCarlo.resume_all!(t.moves[i])
        end
        buf = SwapBuffers()
        done = 0
        while done < steps
            chunk = min(swap_every, steps - done)
            run_local_range(executor.local_executor, rungs) do i
                PathIntegralMonteCarlo.fit_cells!(t.systems[i])
                PathIntegralMonteCarlo.sweep!(t.systems[i], t.moves[i], cumulatives[i], chunk, (), typemax(Int), true)
            end
            done += chunk
            chunk == swap_every && mpi_swap_round!(t, rungs, rank, nprocs, comm, buf)
        end
        for i in rungs
            PathIntegralMonteCarlo.settle_all!(t.moves[i])
        end
        sync_ladder!(t, rungs, rank, comm)
        share_rungs!(t, rungs, nprocs, comm)
    end
    return nothing
end

function PathIntegralMonteCarlo.run_tempering_measure!(
        t::Tempering, obs::Vector{O}, steps::Int, swap_every::Int, every::Int, executor::MPIEx,
    ) where {O <: Tuple}
    comm, rungs, rank, nprocs = check_mpi_tempering(t, executor)
    cumulatives = [PathIntegralMonteCarlo.check_measure(t.systems[i], t.moves[i], obs[i]) for i in eachindex(t)]
    for i in eachindex(t)
        PathIntegralMonteCarlo.check_mpi_observable(obs[i])
    end
    abort_on_error(comm) do
        for i in rungs
            PathIntegralMonteCarlo.select_stream!(obs[i], PathIntegralMonteCarlo.chain_label(t.systems[i]))
        end
        buf = SwapBuffers()
        done = 0
        while done < steps
            chunk = min(swap_every, steps - done)
            start = done
            run_local_range(executor.local_executor, rungs) do i
                PathIntegralMonteCarlo.sweep_from!(t.systems[i], t.moves[i], cumulatives[i], start, chunk, obs[i], every, false)
            end
            done += chunk
            chunk == swap_every && mpi_swap_round!(t, rungs, rank, nprocs, comm, buf)
        end
        sync_ladder!(t, rungs, rank, comm)
        share_rungs!(t, rungs, nprocs, comm)
        gather_observable_parts!(obs, rungs, comm)
    end
    return nothing
end

# A checkpoint of a run under MPIEx is written by rank 0: after every call each rank holds the whole
# ladder, so one writer suffices. The ranks stop a checkpointed run together, when any of them is out
# of time, and resume from the bytes that rank 0 reads, so that only rank 0 needs the file.
PathIntegralMonteCarlo.writes_checkpoint(executor::MPIEx) = check_mpi(executor)[3] == 0

PathIntegralMonteCarlo.agree_to_stop(executor::MPIEx, out_of_time::Bool) =
    MPI.Allreduce(Int(out_of_time), max, check_mpi(executor)[1]) == 1

function PathIntegralMonteCarlo.read_checkpoint(executor::MPIEx, path::AbstractString)
    comm, _, rank = check_mpi(executor)
    readable = rank == 0 && isfile(path)
    bytes = readable ? read(path) : UInt8[]
    n = Int[readable ? length(bytes) : -1]
    MPI.Bcast!(n, comm; root = 0)
    n[1] < 0 && throw(ArgumentError("rank 0 cannot read the checkpoint $path"))
    rank == 0 || resize!(bytes, n[1])
    MPI.Bcast!(bytes, comm; root = 0)
    return bytes
end

end
