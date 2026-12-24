#!/usr/bin/env julia
# Device benchmark of the kernel executor (#350), three levels: category `Device`, scenario
# the workload, parameter `R=<chains> W=<lanes> layout=<first|last>` (and `host` for one core).
# One TSV row per parameter on stdout: category, scenario, parameter, steps/s over all
# chains, ns per step and chain, chains/s (chains that complete 1000 steps in a second).
# The rate is the slope between a run of n and of 4n steps, with n such that the steps take at
# least `tmin` seconds beyond the fixed cost of a call, so the transfer of the batch to and from
# the device and the first call cancel.
#
#   julia --project=<env with CUDA, KernelAbstractions, Adapt> benchmark/device.jl \
#       backend=cuda workloads=contact,gc,helium,worm R=256,4096 W=1,4,32 layout=last reps=3
# `backend=host` runs `KernelEx(HostLoop())` on one core (R and W do not apply there).
using Adapt, KernelAbstractions, PathIntegralMonteCarlo
using PathIntegralMonteCarlo: ChainFirst, ChainLast, HostLoop
if "backend=cuda" in ARGS
    using CUDA
end
include(joinpath(@__DIR__, "..", "workloads", "workloads.jl"))

const SCENARIOS = (
    contact = contact_N8_M20, gc = grand_canonical_N2_M10, helium = helium_N4_M20,
    worm = worm_N4_M16, contactgc = grand_canonical_contact_N4_M10,
)

function options(args)
    opts = Dict("backend" => "host", "workloads" => "contact,gc,helium,worm", "R" => "256", "W" => "1", "layout" => "last", "reps" => "3", "tmin" => "1.0", "therm" => "300")
    for a in args
        k, v = split(a, "="; limit = 2)
        haskey(opts, k) || throw(ArgumentError("unknown option $k"))
        opts[k] = v
    end
    return opts
end
ints(s) = parse.(Int, split(s, ","))

function backend_of(name)
    name == "host" && return HostLoop()
    name == "cuda" && return CUDA.CUDABackend()
    throw(ArgumentError("backend is host or cuda"))
end

timed(f) = (t = time_ns(); f(); (time_ns() - t) * 1.0e-9)

function rate(build, ex, R, tmin, reps, therm)
    s, moves, _ = build()
    r = Replicas(s, moves; count = R, executor = ex)
    thermalise!(r; steps = therm, executor = ex)
    o = (ThermodynamicEnergy(s),)
    run(n) = timed(() -> measure!(r, o; steps = n, every = n, executor = ex))
    run(8)                                   # compile
    fixed = minimum(run(1) for _ in 1:3)     # transfer of the batch, launch, observation
    n = 16
    while run(n) - fixed < tmin && n < 2^22  # grow n until the steps are most of the time
        n *= 2
    end
    rates = Float64[]
    for _ in 1:reps
        t1, t4 = run(n), run(4n)
        push!(rates, 3n * R / (t4 - t1))
    end
    sort!(rates)
    return rates[(end + 1) ÷ 2], n
end

function main(args)
    opts = options(args)
    backend = backend_of(opts["backend"])
    tmin, reps, therm = parse(Float64, opts["tmin"]), parse(Int, opts["reps"]), parse(Int, opts["therm"])
    layouts = Dict("first" => ChainFirst(), "last" => ChainLast())
    host = backend isa HostLoop
    println("# backend=", opts["backend"], " julia=", VERSION, " device=", host ? "one core" : CUDA.name(CUDA.device()))
    println("category\tscenario\tparameter\tsteps_per_s\tns_per_step_chain\tchains_per_s\tn")
    for name in split(opts["workloads"], ",")
        build = getproperty(SCENARIOS, Symbol(name))
        cases = host ? [(8, 1, "last")] : [(R, W, l) for R in ints(opts["R"]), W in ints(opts["W"]), l in split(opts["layout"], ",")]
        for (R, W, l) in cases
            ex = KernelEx(backend; layout = layouts[l], lanes_per_chain = W)
            param = host ? "host" : "R=$R W=$W layout=$l"
            try
                v, n = rate(build, ex, R, tmin, reps, therm)
                println("Device\t$name\t$param\t", round(v; sigdigits = 4), "\t", round(1.0e9 / v * R; sigdigits = 4), "\t", round(v / 1000; sigdigits = 4), "\t$n")
            catch err
                println("Device\t$name\t$param\tFAIL\t", first(split(sprint(showerror, err), '\n')), "\t\t")
                showerror(stderr, err, catch_backtrace()); println(stderr)
            end
            flush(stdout)
        end
    end
    return nothing
end

main(ARGS)
