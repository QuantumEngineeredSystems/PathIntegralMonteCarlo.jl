# A worldline that a step spilled from a full cell is stored again within the call, not at the next
# entry of a run (ADR 0127). Hard-core bosons with pinned slots (three per cell, against a mean occupancy
# of 0.8) spill cells all the time. After every single step of `measure_sweeps!`, which skips the entry
# that fits the cells, the spilled count equals that of a system that reads the same state, whose cells
# are built from the positions: a list that skips the refit keeps a worldline spilled after its cell has room.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: spilled_worldlines, prepare_interaction, CellPath, measure_sweeps!, check_invariants

const U_REFIT = prepare_interaction(
    PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8),
    2, 0.25, 0.5,
)

make(seed) = System(NoPotential(), U_REFIT; N = 30, M = 4, β = 1.0, cell = Box(Periodic(9.0); dim = 2), seed, cache_pairs = false, cell_slots = 3, cell_path = CellPath.Cells)

function spilled_after_reading(s, reader)
    io = IOBuffer()
    write_state(io, s)
    seekstart(io)
    read_state!(io, reader)
    return spilled_worldlines(reader)
end

@testset "Spilled worldlines are placed again after the step that spilled them" begin
    spilled_steps = 0
    for moves in ((EventChainDisplace(2.25; weight = 8), Reshape(2; weight = 2)), (Displace(0.8; weight = 8), Reshape(2; weight = 2)))
        s, reader = make(400), make(400)
        thermalise!(s, moves; steps = 3_000)
        agree = valid = 0
        for _ in 1:600
            measure_sweeps!(s, moves, (), 1, 1)
            n = spilled_worldlines(s)
            spilled_steps += n > 0
            agree += n == spilled_after_reading(s, reader)
            valid += check_invariants(s)
        end
        @test agree == 600
        # the cell bounds, slots and counts after every refit
        @test valid == 600
    end
    # the comparison is not vacuous: some steps end with a worldline that its cell cannot hold
    @test spilled_steps > 0
end
