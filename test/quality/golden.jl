# A short seeded run reproduces its recorded result. The sampled chain (bead
# positions and move attempts) must be bit-identical, so a pure refactor cannot change what
# is sampled. Estimators may be re-associated, so the energy is compared within 1000 ULP.
# Re-record (delete test/golden/ and run locally) only for an intended change of the physics
# or of the random-draw order, and say so in the commit.
using PathIntegralMonteCarlo, StrictMode, Test
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))

const GOLDEN = joinpath(@__DIR__, "..", "golden")
const STEPS = 2_000
# Runs of STEPS steps after which a chain without two closed samples is declared stuck: ten
# times the worst case of a seed scan of both worm workloads (seeds 1 to 100,000 of
# worm_N4_M16 and 1 to 40,000 of worm_contact_N4_M12), where every seed had its two samples
# within the first run (at least 24).
const MAX_RUNS = 10

# `label` names the recorded files of the run of `build` with `seed`.
function golden_run(label, build; seed)
    s, moves, _ = build(; seed)
    thermalise!(s, moves; steps = STEPS)
    # a chain whose sector weight has not settled continues, deterministically, until it has
    thermalised = 1
    while true
        try
            measure!(s, moves, (); steps = 0)
            break
        catch e
            e isa ArgumentError || rethrow()
            thermalised < MAX_RUNS || error("$label: sector weight not settled in $(thermalised * STEPS) steps")
            thermalise!(s, moves; steps = STEPS)
            thermalised += 1
        end
    end
    energy = ThermodynamicEnergy(s)
    measure!(s, moves, (energy,); steps = STEPS, every = 10)
    # compared after a fixed number of steps, in whichever sector the chain is then
    chain = vcat(vec(positions(s)), map(Float64 ∘ attempts, collect(moves)))
    @test (@golden "$(label)_chain" chain dir = GOLDEN) == chain
    # the energy needs two samples: a chain that was open for the whole run is continued,
    # deterministically, until it has them
    runs = 1
    while sample_count(energy) < 2
        runs < MAX_RUNS || error("$label: fewer than two closed configurations in $(runs * STEPS) steps")
        measure!(s, moves, (energy,); steps = STEPS, every = 10)
        runs += 1
    end
    E = first(estimate(energy))
    @test (@golden "$(label)_energy" E dir = GOLDEN ulps = 1000) == E
    return nothing
end

@testset "golden $name" for (name, build) in pairs(WORKLOADS)
    golden_run(name, build; seed = 42)
end

# A seed whose worm was open for most of a short run (the latest first sample of a seed scan of
# worm_N4_M16 before the sector weight was tuned from the time in each sector), so the chain is
# compared after a run that starts in the G sector.
@testset "golden worm_N4_M16, worm open for most of the run" begin
    golden_run("worm_N4_M16_late", worm_N4_M16; seed = 87135)
end

# The chains of the checkerboard and of the batched tempering are not workloads of a single
# system, so they are recorded here. The boxes of the checkerboard are large enough for its
# worldline pass and its permutation pass to run: the record differs from that of a run without
# the pass. The checkerboard replicas are read through observables, the chains of the batch
# through `chain`; a changed draw moves them by far more than the 1000 ULP of re-association.
using PathIntegralMonteCarlo: HostLoop, chain, nchains

function checkerboard_record(; dim, worldline_sweeps, permute_sweeps)
    ex = CheckerboardEx(HostLoop(); worldline_sweeps, permute_sweeps)
    if dim == 2
        U = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
        s = System(NoPotential(), U; N = 64, M = 8, β = 0.5, cell = Box(Periodic(30.0); dim), seed = 101, cache_pairs = false)
    else
        U = PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.0, ngrid = 16)
        s = System(NoPotential(), U; N = 64, M = 8, β = 0.3, cell = Box(Periodic(16.0); dim), seed = 103, cache_pairs = false)
    end
    moves = permute_sweeps > 0 ? (Displace(0.4), Reshape(2), Permute(2)) : (Displace(0.4), Reshape(2))
    r = Replicas(s, moves; count = 2, executor = ex)
    thermalise!(r; steps = 40, executor = ex)
    observables = (ThermodynamicEnergy(s), PairCorrelation(s; rmax = 4.0, nbins = 20), PermutationCycles(s))
    measure!(r, observables; steps = 40, every = 2, executor = ex)
    return vcat(first(estimate(observables[1])), vec(distribution(observables[2]).mean), vec(distribution(observables[3]).mean), move_size(moves[1]))
end

@testset "golden checkerboard, $(dim)D" for dim in (2, 3)
    record = checkerboard_record(; dim, worldline_sweeps = 1, permute_sweeps = 1)
    @test record != checkerboard_record(; dim, worldline_sweeps = 0, permute_sweeps = 1)
    @test record != checkerboard_record(; dim, worldline_sweeps = 1, permute_sweeps = 0)
    @test (@golden "checkerboard_$(dim)D_chain" record dir = GOLDEN ulps = 1000) == record
end

@testset "golden tempering batch" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 41, initial_extent = 2.0)
    tb = TemperingBatch(s, (Displace(1.0), Reshape(5), Permute(5)), [0.6, 0.9, 1.3, 1.8]; ladders = 4)
    thermalise!(tb; steps = 400, swap_every = 20, executor = KernelEx(HostLoop()))
    record = vcat((vec(positions(chain(tb, c))) for c in 1:nchains(tb))..., swap_rates(tb), Float64(round_trips(tb)))
    @test all(>(0.0), swap_rates(tb))
    @test (@golden "tempering_batch_chain" record dir = GOLDEN ulps = 1000) == record
end
