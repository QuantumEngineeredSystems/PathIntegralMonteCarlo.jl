# A worldline that finds its cell full is not stored, and every query then scans (ADR 0127). A
# chain that spills in the middle of a run must stay exact: an event chain that missed the
# worldlines outside the slots would let hard cores overlap and change the statistics. Hard-core
# bosons with pinned slots (three per cell, against a mean occupancy of 0.8) spill cells all the
# time, and their statistics are compared with a chain that always has room, for the event chain
# and for Displace.
using PathIntegralMonteCarlo, Test
include(joinpath(@__DIR__, "..", "helpers", "replicas.jl"))
using PathIntegralMonteCarlo: cells_ready, prepare_interaction, CellPath, query_paths, reset_query_paths!

const U_HC2 = prepare_interaction(
    PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
    2, 0.25, 0.5,
)

make(seed, cell_slots) = System(NoPotential(), U_HC2; N = 30, M = 4, β = 1.0, cell = Box(Periodic(9.0); dim = 2), seed, cache_pairs = false, cell_slots, cell_path = CellPath.Cells)

# The smallest distance between beads of two worldlines on one slice, on the torus of side L.
function closest_pair(s, L)
    X = positions(s)
    d2 = Inf
    for j in axes(X, 2), q in 2:nparticles(s), p in 1:(q - 1)
        r2 = 0.0
        for d in axes(X, 1)
            δ = X[d, j, p] - X[d, j, q]
            δ -= L * round(δ / L)
            r2 += δ * δ
        end
        d2 = min(d2, r2)
    end
    return sqrt(d2)
end

# `chunks` calls of `steps` steps each after `thermalisation` steps; returns the mean energy and
# pair distance and the closest approach.
function chunked_run(s, moves; chunks, steps, thermalisation = 1_000)
    thermalise!(s, moves; steps = thermalisation)
    reset_query_paths!(s)
    o = (E = ThermodynamicEnergy(s), R = PairDistance(s))
    closest = Inf
    for _ in 1:chunks
        measure!(s, moves, o; steps, every = 10)
        closest = min(closest, closest_pair(s, 9.0))
    end
    return [estimate(o.E).mean, estimate(o.R).mean], closest
end

# The errors come from the scatter of `CHAINS` independent chains, not from blocking: at this length
# the blocked error of the energy is about 30 % too small (issue #364). The energy of the chains
# differs by 15 between hard cores and none, and the difference below has an error of 1.6 (5 errors
# are 53 % of that effect); the pair distance differs by 0.37 with an error of 0.0045 (6 %).
const CHAINS = 8

@testset "Chains that spill worldlines from their cells keep their statistics" begin
    ref_moves = (Displace(0.8; weight = 8), Reshape(2; weight = 2))
    ref = reduce(vcat, [permutedims(first(chunked_run(make(300 + k, 0), ref_moves; chunks = 75, steps = 200))) for k in 1:CHAINS])
    # the event chain costs ten times a Displace sweep: it runs 60 steps per call against 200 of the Displace chain
    for (moves, steps) in (((EventChainDisplace(2.25; weight = 8), Reshape(2; weight = 2)), 60), (ref_moves, 200))
        near_scans = 0
        runs = map(1:CHAINS) do k
            tight = make(400 + k, 3)
            @test cells_ready(tight)
            means, closest = chunked_run(tight, moves; chunks = 75, steps)
            @test closest >= 0.3   # the hard core was never overlapped
            @test PathIntegralMonteCarlo.check_invariants(tight)
            # the pinned cells answered while every worldline fitted, and the scan answered the rest, so the
            # chain spilled; the event chain reads the slabs, Displace the near lists. The near lists of an
            # event chain are read by its Reshape alone, in the few steps between a spill and the refit, so
            # their scans are counted over all chains.
            q = query_paths(tight)
            near_scans += q.near.scan
            @test q.near.cells > 0
            moves[1] isa EventChainDisplace ? (@test q.slab.cells > 0 && q.slab.scan > 0) : (@test q.near.scan > 0)
            return permutedims(means)
        end
        @test near_scans > 0
        @test vanishes(ref .- reduce(vcat, runs); nσ = 3.5)
    end
end
