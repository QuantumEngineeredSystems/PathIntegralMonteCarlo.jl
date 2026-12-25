# A worldline that a step spilled from a full cell is stored again within the call, not at the next
# entry of a run (ADR 0127). Hard-core bosons with pinned slots (three per cell, against a mean occupancy
# of 0.8) spill cells all the time. After every single step of `measure_sweeps!`, which skips the entry
# that fits the cells, the spilled count equals that of a system that reads the same state, whose cells
# are built from the positions: a list that skips the refit keeps a worldline spilled after its cell has room.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: spilled_worldlines, prepare_interaction, CellPath, measure_sweeps!, query_paths, reset_query_paths!

const U_REFIT = prepare_interaction(
    PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
    2, 0.25, 0.5,
)

make(seed) = System(NoPotential(), U_REFIT; dim = 2, N = 30, M = 4, β = 1.0, L = 9.0, seed, cache_pairs = false, cell_slots = 3, cell_path = CellPath.Cells)

function spilled_after_reading(s, reader)
    io = IOBuffer()
    write_state(io, s)
    seekstart(io)
    read_state!(io, reader)
    return spilled_worldlines(reader)
end

@testset "Spilled worldlines are placed again after the step that spilled them" begin
    for moves in ((EventChainDisplace(2.25; weight = 8), Reshape(2; weight = 2)), (Displace(0.8; weight = 8), Reshape(2; weight = 2)))
        s, reader = make(402), make(402)
        thermalise!(s, moves; steps = 3_000)
        reset_query_paths!(s)
        agree = 0
        for _ in 1:600
            measure_sweeps!(s, moves, (), 1, 1)
            n = spilled_worldlines(s)
            agree += n == spilled_after_reading(s, reader)
        end
        # the cells are pinned to the cells path, so a scan answered only while a worldline was spilled
        q = query_paths(s)
        @test q.near.scan + q.partner.scan + q.slab.scan > 0
        @test agree == 600
    end
end
