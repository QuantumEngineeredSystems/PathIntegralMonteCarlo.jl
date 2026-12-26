# A worldline that finds its cell full is not stored, and every query then scans (ADR 0127). A
# chain that spills in the middle of a run must stay exact: an event chain that missed the
# worldlines outside the slots would let hard cores overlap and change the statistics. Hard-core
# bosons with pinned slots (three per cell, against a mean occupancy of 0.8) spill cells all the
# time, and their statistics are compared with a chain that always has room, for the event chain
# and for Displace.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: cells_ready, spilled_worldlines, prepare_interaction, CellPath, query_paths, reset_query_paths!

const U_HC2 = prepare_interaction(
    PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
    2, 0.25, 0.5,
)

make(seed, cell_slots) = System(NoPotential(), U_HC2; dim = 2, N = 30, M = 4, β = 1.0, L = 9.0, seed, cache_pairs = false, cell_slots, cell_path = CellPath.Cells)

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

# `chunks` calls of `steps` steps each; returns the observables and the number of calls that ended
# with spilled worldlines.
function chunked_run(s, moves; chunks, steps = 60)
    thermalise!(s, moves; steps = 3_000)
    reset_query_paths!(s)
    o = (E = ThermodynamicEnergy(s), R = PairDistance(s))
    spilled, closest = 0, Inf
    for _ in 1:chunks
        measure!(s, moves, o; steps, every = 10)
        spilled += spilled_worldlines(s) > 0
        closest = min(closest, closest_pair(s, 9.0))
    end
    return o, spilled, closest
end

@testset "Chains that spill worldlines from their cells keep their statistics" begin
    ref_moves = (Displace(0.8; weight = 8), Reshape(2; weight = 2))
    ref, _, _ = chunked_run(make(301, 0), ref_moves; chunks = 600, steps = 200)
    # the event chain costs ten times a Displace sweep: it runs 36 000 steps against 60 000 of the Displace chain
    for (moves, chunks) in (((EventChainDisplace(2.25; weight = 8), Reshape(2; weight = 2)), 600), (ref_moves, 1_000))
        tight = make(402, 3)
        @test cells_ready(tight)
        got, spilled, closest = chunked_run(tight, moves; chunks)
        @test closest >= 0.3   # the hard core was never overlapped
        @test PathIntegralMonteCarlo.check_invariants(tight)
        @test spilled > 0
        # the pinned cells answered while every worldline fitted, and the scan answered the rest; the event
        # chain reads the slabs, Displace the near lists
        q = query_paths(tight)
        @test q.near.cells > 0 && q.near.scan > 0
        moves[1] isa EventChainDisplace && @test q.slab.cells > 0 && q.slab.scan > 0
        # the energy of the event chain has too few effective samples at this length for a calibrated error
        for k in (moves[1] isa EventChainDisplace ? (:R,) : keys(ref))
            er, eg = estimate(ref[k]), estimate(got[k])
            @test abs(er.mean - eg.mean) / hypot(er.error, eg.error) < 3.5
        end
    end
end
