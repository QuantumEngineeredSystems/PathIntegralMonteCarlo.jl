# EXPERIMENT (ADR 0137, issue #325): is the sweep time of a large system a property of the state of
# the process (cell structure, step, acceptance) or of the node? One process reads one thermalised
# state, runs `chunks` pieces of `frac` of a sweep with the step sizes frozen, and after every
# piece reports the time, the state of the cell list and the state of the node. Run it several
# times on the same state in one job: the RNG is part of the state file, so every process makes the
# same chain, and a piece that is slow in one process and fast in another is the node (or the
# placement of memory), not the configuration.
#
#   julia --project=benchmark benchmark/pair_work_bimodal.jl <workload> <N> state=<file> [chunks=10] [frac=0.05] [tag=a]
#
# Lines: `result<TAB>workload<TAB>N<TAB>chunk_<i><TAB>key=value …`. The yardsticks are two fixed
# kernels (a compute-bound loop and a 64 MiB stream) timed before and after each piece: their
# time does not depend on the chain.
using PathIntegralMonteCarlo

const P = PathIntegralMonteCarlo
include(joinpath(@__DIR__, "large_n_common.jl"))

# the compute-bound yardstick: a fixed number of dependent exp calls and fused multiply-adds
function yard_compute(n)
    x = 0.5
    @inbounds for _ in 1:n
        x = exp(-x * x) + 0.5 * x
    end
    return x
end

# the memory-bound yardstick: a read-modify-write sweep over an array larger than the caches
function yard_stream(a::Vector{Float64}, reps)
    t = 0.0
    @inbounds for _ in 1:reps
        for i in eachindex(a)
            a[i] += 1.0e-9
            t += a[i]
        end
    end
    return t
end

function proc_stat()
    f = split(read("/proc/self/stat", String))
    st = Dict(split(l, ":\t")[1] => strip(split(l, ":\t")[2]) for l in eachline("/proc/self/status") if occursin(":\t", l))
    cpu = parse(Int, f[39])
    mhz = 0.0
    seen = -1
    for l in eachline("/proc/cpuinfo")
        startswith(l, "processor") && (seen = parse(Int, strip(split(l, ":")[2])))
        if seen == cpu && startswith(l, "cpu MHz")
            mhz = parse(Float64, strip(split(l, ":")[2]))
            break
        end
    end
    return (
        minflt = parse(Int, f[10]), majflt = parse(Int, f[12]), cpu = cpu, mhz = mhz,
        vcsw = parse(Int, st["voluntary_ctxt_switches"]), nvcsw = parse(Int, st["nonvoluntary_ctxt_switches"]),
        load = split(read("/proc/loadavg", String))[1],
    )
end

function main(args)
    workload, N = args[1], parse(Int, args[2])
    kv = Dict(split(a, '=') for a in args[3:end])
    chunks, frac, tag = parse(Int, get(kv, "chunks", "10")), parse(Float64, get(kv, "frac", "0.05")), get(kv, "tag", "a")
    s = build(workload, N)
    moves = canonical_moves(s)
    k = sweep_steps(s)
    statefile = kv["state"]
    if isfile(statefile)
        open(io -> read_state!(io, s, moves), statefile)
    else
        thermalise!(s, moves; steps = 2)
        for c in 1:parse(Int, get(kv, "therm", "8"))
            emit(workload, N, "therm_sweep_$(c)_s", timed(() -> thermalise!(s, moves; steps = k)))
        end
        open(io -> write_state(io, s, moves), statefile, "w")
    end
    while true
        try
            measure!(s, moves, (); steps = 100)
            break
        catch err
            err isa ArgumentError || rethrow()
            thermalise!(s, moves; steps = k)
        end
    end
    emit(workload, N, "proc_$tag", "host=$(gethostname()) cpu=$(Sys.CPU_NAME) pid=$(getpid()) thp=$(strip(read("/sys/kernel/mm/transparent_hugepage/enabled", String))) steps=$(move_size(moves[1]))")
    cl = s.cells
    nb = [length(P.near_worldlines(s, s.r[:, P.centre_slice(s), p]; radius = s.radius[p])) for p in 1:max(1, nparticles(s) ÷ 64):nparticles(s)]
    emit(
        workload, N, "cells_$tag", "ncells_per_axis=$(cl.ncells) slots=$(P.cell_slots(cl)) occupancy_max=$(maximum(cl.occupancy)) occupancy_mean=$(round(sum(cl.occupancy) / length(cl.occupancy); digits = 3)) " *
            "spilled=$(P.spilled_worldlines(s)) near_per_worldline_mean=$(round(sum(nb) / length(nb); digits = 2)) acceptance=$(join(round.([acceptance_rate(m) for m in moves]; digits = 4), ","))",
    )
    stream = rand(8 * 2^20)  # 64 MiB
    l3 = rand(3 * 2^19)      # 12 MiB: about the working set of the beads of N = 8192 (12.6 MiB), the cache share of one core of a busy node
    caches = join([strip(read("/sys/devices/system/cpu/cpu0/cache/index$(i)/size", String)) for i in 0:3 if isfile("/sys/devices/system/cpu/cpu0/cache/index$(i)/size")], ",")
    emit(workload, N, "caches_cpu0_$tag", caches)
    yard_compute(10^6); yard_stream(stream, 1); yard_stream(l3, 1)
    n = max(1, round(Int, frac * k))
    for c in 1:chunks
        y1c = timed(() -> yard_compute(2 * 10^7))
        y1s = timed(() -> yard_stream(stream, 3))
        y1l = timed(() -> yard_stream(l3, 40))
        p0 = proc_stat()
        acc0 = [P.attempts(m) for m in moves]
        t = timed(() -> measure!(s, moves, (); steps = n))
        p1 = proc_stat()
        y2c = timed(() -> yard_compute(2 * 10^7))
        y2s = timed(() -> yard_stream(stream, 3))
        y2l = timed(() -> yard_stream(l3, 40))
        emit(
            workload, N, "chunk_$(tag)_$c",
            "t=$(round(t; digits = 3)) us_per_step=$(round(1.0e6 * t / n; digits = 2)) spilled=$(P.spilled_worldlines(s)) ready=$(P.cells_ready(s)) " *
                "yard_compute_ms=$(round(1000 * (y1c + y2c) / 2; digits = 2)) yard_stream_ms=$(round(1000 * (y1s + y2s) / 2; digits = 2)) yard_l3_ms=$(round(1000 * (y1l + y2l) / 2; digits = 2)) " *
                "cpu=$(p1.cpu) mhz=$(p1.mhz) minflt=$(p1.minflt - p0.minflt) majflt=$(p1.majflt - p0.majflt) vcsw=$(p1.vcsw - p0.vcsw) nvcsw=$(p1.nvcsw - p0.nvcsw) load=$(p1.load) " *
                "att=$(join([P.attempts(m) - a for (m, a) in zip(moves, acc0)], ","))",
        )
    end
    emit(workload, N, "peak_rss_MiB_$tag", Sys.maxrss() / 2^20)
    return nothing
end

main(ARGS)
