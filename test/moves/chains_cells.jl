# The workgroup kernel (lanes_per_chain > 1) on the KernelAbstractions CPU backend with cells: the
# partners of Permute within its cutoff and the spill of a full cell against the host loop. These
# testsets share one move kernel and one energy kernel, which PoCL compiles in minutes when the
# tests run with bounds checks (the suite does), so they are a file of their own: a worker
# compiles them next to the workers that run the other files.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: ChainLast, HostLoop, query_paths

# The partners of Permute within its cutoff (docs/derivations.md §6.1) on the workgroup kernel:
# lane 1 collects them and the lanes reduce the sums, so the chain is that of the host loop. A
# contact gas in a box of ten cells per side finds them through the cells; the chain at the
# default cutoff is another one, which shows that the restricted set is in use.
@testset "Permute partners within a cutoff: workgroup kernel equals the host loop" begin
    function energy(executor, cutoff)
        s = System(NoPotential(), ContactInteraction(1.0; rmax = 1.5, ngrid = 16); N = 64, M = 8, β = 1.0, L = 16.0, seed = 209, cache_pairs = false)
        r = Replicas(s, (Displace(0.8), Reshape(3), Permute(2; weight = 4.0, cutoff)); count = 2, executor)
        E = ThermodynamicEnergy(s)
        measure!(r, (E,); steps = 400, every = 10, executor)
        return estimate(E).mean
    end
    host = KernelEx(HostLoop(); layout = ChainLast())
    lanes = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    @test isapprox(energy(host, 1.5), energy(lanes, 1.5); rtol = 1.0e-12)
    @test energy(host, 1.5) != energy(host, 6.0)
end

# A cell that is full spills its worldline, and the queries scan (ADR 0127): the chains of the
# batch cannot grow their cells, so they scan until the loop places the worldlines again after
# a step, on the host loop and on the workgroup kernel alike. A start crowded into few cells spills the replicas, which the batch
# is built without. The two executors make the same chain through the spill and the next call.
@testset "Spilled cells: the workgroup kernel equals the host loop" begin
    function run_replicas(executor, build)
        s = build()
        r = Replicas(s, (Displace(0.8), Reshape(3), Permute(2; weight = 4.0, cutoff = 1.5)); count = 2, executor)
        E = ThermodynamicEnergy(s)
        measure!(r, (E,); steps = 300, every = 10, executor)
        measure!(r, (E,); steps = 300, every = 10, executor)
        return estimate(E).mean, r
    end
    host = KernelEx(HostLoop(); layout = ChainLast())
    lanes = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    pinned() = System(NoPotential(), U; N = 64, M = 8, β = 1.0, L = 16.0, seed = 211, cache_pairs = false, cell_slots = 1, cell_path = PathIntegralMonteCarlo.CellPath.Cells)
    crowded() = System(NoPotential(), U; N = 64, M = 8, β = 1.0, L = 16.0, seed = 212, cache_pairs = false, initial_extent = 2.5, cell_path = PathIntegralMonteCarlo.CellPath.Cells)
    for build in (pinned, crowded)
        Eh, rh = run_replicas(host, build)
        El, rl = run_replicas(lanes, build)
        @test isapprox(Eh, El; rtol = 1.0e-12)
        # the cells are pinned: the queries of the kernels ran on them while every worldline fitted, and
        # on the scan while one was spilled (the batch cannot grow its cells within a call), on both
        for r in (rh, rl), i in 1:length(r)
            q = query_paths(r[i])
            @test q.near.cells + q.near.scan > 0
            @test q.partner.cells + q.partner.scan > 0
        end
    end
    # a start crowded into few cells spills the replicas, which the batch is built without room for: the
    # queries of the first call scan; a start with room reads the cells in the kernels
    roomy() = System(NoPotential(), U; N = 64, M = 8, β = 1.0, L = 16.0, seed = 213, cache_pairs = false, cell_path = PathIntegralMonteCarlo.CellPath.Cells)
    for executor in (host, lanes)
        _, r = run_replicas(executor, roomy)
        for i in 1:length(r)
            q = query_paths(r[i])
            @test q.near.cells > 0 && q.partner.cells > 0
        end
    end
end

# The pinned start of the testset above spills the replicas all the time. After every single step, on the host loop
# and on the workgroup kernel, a chain holds the spilled worldlines that a system built from its state holds: the
# refit after a step stored again every worldline whose cell has room. The energies of the testset above cannot
# see it, since the near lists are sorted and do not depend on the slot order. The moves and the system type are
# those of the testset above, so that the kernels it compiled are reused (an event-chain kernel takes minutes to
# compile on a CI runner).
@testset "Spilled cells: every executor refits after the step" begin
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    build() = System(NoPotential(), U; N = 64, M = 8, β = 1.0, L = 16.0, seed = 211, cache_pairs = false, cell_slots = 1, cell_path = PathIntegralMonteCarlo.CellPath.Cells)
    function spilled_after_reading(chain, reader)
        io = IOBuffer()
        write_state(io, chain)
        seekstart(io)
        read_state!(io, reader)
        return PathIntegralMonteCarlo.spilled_worldlines(reader)
    end
    executors = (
        KernelEx(HostLoop(); layout = ChainLast()),
        KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4),
    )
    for executor in executors
        s, reader = build(), build()
        r = Replicas(s, (Displace(0.8), Reshape(3), Permute(2; weight = 4.0, cutoff = 1.5)); count = 2, executor)
        agree = steps_spilled = 0
        for _ in 1:40
            measure!(r, (); steps = 1, every = 1, executor)
            for i in 1:length(r)
                n = PathIntegralMonteCarlo.spilled_worldlines(r[i])
                steps_spilled += n > 0
                agree += n == spilled_after_reading(r[i], reader)
            end
        end
        @test agree == 40 * length(r)
        @test steps_spilled > 0
    end
end
