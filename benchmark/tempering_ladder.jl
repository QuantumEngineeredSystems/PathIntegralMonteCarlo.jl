# Hand-set against adapted tempering ladders: round trips per swap round and the wall time to a target error of
# the energy of the target rung, on one workload per interaction family that a ladder supports
# (docs/architecture/decisions/0143-adaptive-tempering.md). The hand-set ladder has equally spaced points; the adapted
# one starts from it and moves the interior points in `thermalise!(...; adapt)`, with the same number of
# thermalisation steps. The time to target is the product the efficiency headline of efficiency.jl uses: the steps the
# target rung's energy needs to reach `percent` relative error on at least 200 effective samples, and the wall time
# of the measurement on one thread (`SerialEx`). The adaptation is paid in the thermalisation, reported apart.
#
# The second part, `cold_rung_cases`, is the check that the schedule pays for the quantity a user wants. One particle in
# the incoherent standing waves V = V0 cos²(πx) + 2 cos²(πx/4) (L = 4, M = 32), a ladder in the depth V0 or in β, with the
# end points fixed: the error of the energy of the cold (last) rung is the scatter of its mean over seeds, and the cost
# is σ² times the wall time of thermalisation plus measurement of one run. The schedule equalises rejection rates,
# which maximises the DEO round trip rate only for an independent hot end; a PIMC hot rung is not one, and the
# geometric β ladder is where the hand-set ladder wins (ADR 0143, #387).
#
# Run: julia --project=benchmark benchmark/tempering_ladder.jl [seeds]
#      julia --project=benchmark benchmark/tempering_ladder.jl cold [seeds]
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: prepare_interaction

const LADDER_SEEDS = 5
const LADDER_THERMALISE = 40_000
const LADDER_SWAP_EVERY = 20
const LADDER_CHUNK = 20_000
const LADDER_MAX_STEPS = 20_000_000

# smooth pair interaction and hard rods, a ladder in β; contact propagator, a ladder in the coupling scale from the ideal
# gas to the interacting target. The target rung is the last in each (the coldest, or the full coupling).
function ladder_workloads()
    contact = prepare_interaction(ContactInteraction(1.0; rmax = 3.0, ngrid = 64), 2, 1.0 / 16, 0.5)
    return (
        harmonic_beta_N4_M16 = (
            build = (x, seed) -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 16, β = x, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0),
            points = collect(range(0.4, 1.6; length = 7)), percent = 1.0,
        ),
        contact_scale_N12_M16 = (
            build = (x, seed) -> System(HarmonicTrap(1.0), ScaledInteraction(contact, x); N = 12, M = 16, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0),
            points = collect(range(0.0, 1.0; length = 7)), percent = 1.0,
        ),
        hardrod_beta_N6_M16 = (
            build = (x, seed) -> System(HarmonicTrap(1.0), HardRodInteraction(0.1); N = 6, M = 16, β = x, cell = Box(Periodic(16.0); dim = 1), seed, initial_extent = 1.0),
            points = collect(range(0.4, 1.6; length = 7)), percent = 1.0,
        ),
    )
end

# Measure in chunks until the energy of the last rung has `percent` relative error on 200 effective samples.
function time_to_target!(t, obs, percent)
    steps, wall = 0, 0.0
    while steps < LADDER_MAX_STEPS
        wall += @elapsed measure!(t, obs; steps = LADDER_CHUNK, swap_every = LADDER_SWAP_EVERY, every = 10, executor = SerialEx())
        steps += LADDER_CHUNK
        e = estimate(last(obs)[1])
        e.error < percent / 100 * abs(e.mean) && e.effective_samples >= 200 && return steps, wall
    end
    return error("not converged to $percent % after $steps steps")
end

function run_ladder(w, seed, adapt)
    probe = w.build(w.points[1], Int128(1))
    t = Tempering(w.build, canonical_moves(probe), w.points; seed)
    thermalise_wall = @elapsed thermalise!(t; steps = LADDER_THERMALISE, swap_every = LADDER_SWAP_EVERY, executor = SerialEx(), adapt)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    steps, wall = time_to_target!(t, obs, w.percent)
    return (;
        steps, wall, thermalise_wall, trips = round_trips(t), rate = round_trip_rate(t), barrier = communication_barrier(t),
        spread = (maximum(rejection_rates(t)) - minimum(rejection_rates(t))), ladder = ladder_points(t),
    )
end

function main(seeds)
    for (name, w) in pairs(ladder_workloads())
        run_ladder(w, 0, 0)  # compile
        println("== $name, K = $(length(w.points)), target $(w.percent) % on the last rung, $seeds seeds")
        for (label, adapt) in (("hand-set", 0), ("adapted", 5))
            r = [run_ladder(w, 1000 + s, adapt) for s in 1:seeds]
            mean(f) = sum(f, r) / length(r)
            println(
                rpad(label, 9), "round trips/1e3 rounds ", round(1000 * mean(x -> x.rate); digits = 2), "  barrier ", round(mean(x -> x.barrier); digits = 2),
                "  rate spread ", round(mean(x -> x.spread); digits = 2), "  steps to target ", round(Int, mean(x -> x.steps)),
                "  time to target ", round(mean(x -> x.wall); digits = 2), " s  thermalise ", round(mean(x -> x.thermalise_wall); digits = 2), " s"
            )
            println(" "^9, "last ladder ", round.(r[end].ladder; digits = 3))
        end
    end
    return nothing
end

const COLD_SEEDS = 16
const COLD_THERMALISE = 40_000
const COLD_MEASURE = 400_000    # `cold seeds thermalise measure` overrides the three
const COLD_SWAP_EVERY = 20

function cold_rung_cases()
    waves(x) = StandingWaves([x => [π], 2.0 => [π / 4]])
    depth(x, seed) = System(waves(x); N = 1, M = 32, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed, initial_extent = 0.5)
    beta(x, seed) = System(waves(40.0); N = 1, M = 32, β = x, cell = Box(Periodic(4.0); dim = 1), seed, initial_extent = 0.5)
    return (
        depth_0_40_K8 = (build = depth, hand = collect(range(0.0, 40.0; length = 8)), note = "equal spacing"),
        beta_0p1_1_K6 = (build = beta, hand = collect(range(0.1, 1.0; length = 6)), note = "equal spacing"),
        beta_0p05_2_K10 = (build = beta, hand = collect(range(0.05, 2.0; length = 10)), note = "equal spacing"),
        beta_0p05_2_K10_geometric = (build = beta, hand = 0.05 .* (2.0 / 0.05) .^ range(0.0, 1.0; length = 10), note = "geometric spacing"),
    )
end

function run_cold(w, seed, adapt; thermalise = COLD_THERMALISE, measure = COLD_MEASURE)
    t = Tempering(w.build, canonical_moves(w.build(w.hand[1], Int128(1))), w.hand; seed)
    wall = @elapsed begin
        thermalise!(t; steps = thermalise, swap_every = COLD_SWAP_EVERY, executor = SerialEx(), adapt)
        obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
        measure!(t, obs; steps = measure, swap_every = COLD_SWAP_EVERY, every = 10, executor = SerialEx())
    end
    return (; energy = estimate(last(obs)[1]).mean, wall, trips = round_trips(t), full = count(>(0), replica_round_trips(t)), points = ladder_points(t))
end

function cold_main(seeds, thermalise, measure)
    for (name, w) in pairs(cold_rung_cases())
        run_cold(w, 0, 0; thermalise = 2000, measure = 2000)  # compile
        println("== $name ($(w.note)), K = $(length(w.hand)), $seeds seeds, $thermalise thermalisation and $measure measurement steps")
        costs = Float64[]
        for (label, adapt) in (("hand-set", 0), ("adapted", 5))
            r = [run_cold(w, 1000 + s, adapt; thermalise, measure) for s in 1:seeds]
            m = sum(x -> x.energy, r) / seeds
            σ2 = sum(x -> (x.energy - m)^2, r) / (seeds - 1)
            wall = sum(x -> x.wall, r) / seeds
            push!(costs, σ2 * wall)
            println(
                rpad(label, 9), "energy ", round(m; digits = 4), "  sigma ", round(sqrt(σ2); sigdigits = 3), "  wall ", round(wall; digits = 2),
                " s  sigma^2*wall ", round(σ2 * wall; sigdigits = 3), "  round trips ", sum(x -> x.trips, r) / seeds, "  walkers with a trip ", sum(x -> x.full, r) / seeds
            )
            println(" "^9, "last ladder ", round.(r[end].points; digits = 3))
        end
        println("adapted / hand-set cost ", round(costs[2] / costs[1]; digits = 2))
    end
    return nothing
end

if !isempty(ARGS) && ARGS[1] == "cold"
    n = length(ARGS) > 1 ? parse(Int, ARGS[2]) : COLD_SEEDS
    cold_main(n, length(ARGS) > 2 ? parse(Int, ARGS[3]) : COLD_THERMALISE, length(ARGS) > 3 ? parse(Int, ARGS[4]) : COLD_MEASURE)
else
    main(isempty(ARGS) ? LADDER_SEEDS : parse(Int, ARGS[1]))
end
