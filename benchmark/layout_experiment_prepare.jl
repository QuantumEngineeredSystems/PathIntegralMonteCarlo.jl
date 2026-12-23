# EXPERIMENT (ADR 0127, decision 5 of ADR 0121): thermalise one system of benchmark/large_n.jl
# once and save it with `write_state`, so that benchmark/layout_experiment.jl reads it back.
#
#   julia --project=benchmark benchmark/layout_experiment_prepare.jl <contact|helium> <N> <out> [sweeps=8] [displace_step=<size>]
#
# The step of `Displace` is tuned by an acceptance rule that keeps wandering between thermalisation
# calls (5 to 9 at fixed density in the contact gas, 18 in a state thermalised for 10 sweeps at N = 8192),
# and a `Displace` attempt costs about its square, so `displace_step` fixes it after thermalisation:
# the timings of different N then compare the same move.
using PathIntegralMonteCarlo

include(joinpath(@__DIR__, "large_n_common.jl"))

function main(args)
    workload, N, out = args[1], parse(Int, args[2]), args[3]
    kv = Dict(split(a, '=') for a in args[4:end])
    sweeps = parse(Int, get(kv, "sweeps", "8"))
    s = build(workload, N)
    moves = canonical_moves(s)
    k = sweep_steps(s)
    thermalise!(s, moves; steps = 2)
    for c in 1:sweeps
        t = timed(() -> thermalise!(s, moves; steps = k))
        emit(workload, N, "sweep_$(c)_s", t)
    end
    haskey(kv, "displace_step") && (moves[1].step[] = parse(Float64, kv["displace_step"]))
    emit(workload, N, "displace_step", move_size(moves[1]))
    open(io -> write_state(io, s, moves), out, "w")
    emit(workload, N, "written", out)
    return nothing
end

main(ARGS)
