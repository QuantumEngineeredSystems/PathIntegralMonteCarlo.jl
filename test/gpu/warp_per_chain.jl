# Workgroup/warp-per-chain execution (`KernelEx(...; lanes_per_chain = W)`):
# verifies argument validation, exact numerical agreement against `HostLoop` and
# 1-thread-per-chain `KernelEx` across cached/uncached pairs, dense/pruned+CellList
# interactions, TakahashiImada forces, and exact finite-M energy.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: ChainFirst, ChainLast, HostLoop, check_invariants
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "lanes_per_chain argument validation" begin
    for bad in (0, -1, 3, 5, 12, 128)
        @test_throws ArgumentError KernelEx(HostLoop(); lanes_per_chain = bad)
        @test_throws ArgumentError KernelEx(KernelAbstractions.CPU(); lanes_per_chain = bad)
        @test_throws ArgumentError KernelEx(KernelAbstractions.CPU(), identity, [1]; lanes_per_chain = bad)
    end
    for good in (1, 2, 4, 8, 16, 32, 64)
        @test KernelEx(HostLoop(); lanes_per_chain = good) isa KernelEx
        @test KernelEx(KernelAbstractions.CPU(); lanes_per_chain = good) isa KernelEx
    end
end

@testset "workgroup-per-chain matches HostLoop and 1-thread-per-chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    ka1_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 1)
    ka4_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    ka8_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 8)

    # 1. Dense Harmonic interaction, both cache_pairs = false (W = 4 and W = 8) and cache_pairs = true (W = 4)
    for (cache_pairs, kaW_ex) in ((false, ka4_ex), (false, ka8_ex), (true, ka4_ex))
        s_h = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, L = 16.0, seed = 71, initial_extent = 2.0, cache_pairs)
        s_1 = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, L = 16.0, seed = 71, initial_extent = 2.0, cache_pairs)
        s_w = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, L = 16.0, seed = 71, initial_extent = 2.0, cache_pairs)
        r_h = Replicas(s_h, canonical_moves(s_h); count = 4, executor = host_ex)
        r_1 = Replicas(s_1, canonical_moves(s_1); count = 4, executor = ka1_ex)
        r_w = Replicas(s_w, canonical_moves(s_w); count = 4, executor = kaW_ex)
        thermalise!(r_h; steps = 100, executor = host_ex)
        thermalise!(r_1; steps = 100, executor = ka1_ex)
        thermalise!(r_w; steps = 100, executor = kaW_ex)
        o_h = (ThermodynamicEnergy(s_h), VirialEnergy(s_h))
        o_1 = (ThermodynamicEnergy(s_1), VirialEnergy(s_1))
        o_w = (ThermodynamicEnergy(s_w), VirialEnergy(s_w))
        measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
        measure!(r_1, o_1; steps = 200, every = 10, executor = ka1_ex)
        measure!(r_w, o_w; steps = 200, every = 10, executor = kaW_ex)
        @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_1[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
        @test check_invariants(r_w)
    end

    # 2. Short-range ContactInteraction with active CellList and cache_pairs = false
    s_h = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, L = 14.0, dim = 2, seed = 72, cache_pairs = false)
    s_w = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, L = 14.0, dim = 2, seed = 72, cache_pairs = false)
    r_h = Replicas(s_h, canonical_moves(s_h); count = 4, executor = host_ex)
    r_w = Replicas(s_w, canonical_moves(s_w); count = 4, executor = ka4_ex)
    thermalise!(r_h; steps = 100, executor = host_ex)
    thermalise!(r_w; steps = 100, executor = ka4_ex)
    o_h = (ThermodynamicEnergy(s_h), PairDistance(s_h; rmax = 5.0))
    o_w = (ThermodynamicEnergy(s_w), PairDistance(s_w; rmax = 5.0))
    measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
    measure!(r_w, o_w; steps = 200, every = 10, executor = ka4_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_h[2]).mean, estimate(o_w[2]).mean; rtol = 1.0e-12)
    @test check_invariants(r_w)
end

@testset "workgroup-per-chain hard-core (-Inf rejection) and TakahashiImada" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    kaW_ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)

    U_hc = PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 16)
    s_h = System(NoPotential(), U_hc; N = 12, M = 6, β = 1.0, L = 10.0, dim = 2, seed = 73, cache_pairs = false)
    s_w = System(NoPotential(), U_hc; N = 12, M = 6, β = 1.0, L = 10.0, dim = 2, seed = 73, cache_pairs = false)
    r_h = Replicas(s_h, canonical_moves(s_h); count = 4, executor = host_ex)
    r_w = Replicas(s_w, canonical_moves(s_w); count = 4, executor = kaW_ex)
    thermalise!(r_h; steps = 100, executor = host_ex)
    thermalise!(r_w; steps = 100, executor = kaW_ex)
    o_h = (ThermodynamicEnergy(s_h),)
    o_w = (ThermodynamicEnergy(s_w),)
    measure!(r_h, o_h; steps = 200, every = 10, executor = host_ex)
    measure!(r_w, o_w; steps = 200, every = 10, executor = kaW_ex)
    @test isapprox(estimate(o_h[1]).mean, estimate(o_w[1]).mean; rtol = 1.0e-12)
    @test check_invariants(r_w)

    # TakahashiImada with Permute dominating (exercises multi-particle cycles in Displace too)
    s_ti_h = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 8, β = 1.0, L = 16.0, action = TakahashiImada(), seed = 74, initial_extent = 2.0, cache_pairs = false)
    s_ti_w = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 8, β = 1.0, L = 16.0, action = TakahashiImada(), seed = 74, initial_extent = 2.0, cache_pairs = false)
    moves_ti = (Displace(1.0), Reshape(4), Permute(4; weight = 6))
    r_ti_h = Replicas(s_ti_h, moves_ti; count = 4, executor = host_ex)
    r_ti_w = Replicas(s_ti_w, moves_ti; count = 4, executor = kaW_ex)
    thermalise!(r_ti_h; steps = 100, executor = host_ex)
    thermalise!(r_ti_w; steps = 100, executor = kaW_ex)
    o_ti_h = (ThermodynamicEnergy(s_ti_h), VirialEnergy(s_ti_h))
    o_ti_w = (ThermodynamicEnergy(s_ti_w), VirialEnergy(s_ti_w))
    measure!(r_ti_h, o_ti_h; steps = 200, every = 10, executor = host_ex)
    measure!(r_ti_w, o_ti_w; steps = 200, every = 10, executor = kaW_ex)
    @test isapprox(estimate(o_ti_h[1]).mean, estimate(o_ti_w[1]).mean; rtol = 1.0e-12)
    @test isapprox(estimate(o_ti_h[2]).mean, estimate(o_ti_w[2]).mean; rtol = 1.0e-12)
    @test check_invariants(r_ti_w)
end

@testset "workgroup-per-chain exact finite-M energy" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, L = 16.0, seed = 75, initial_extent = 2.0, cache_pairs = false)
    ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    r = Replicas(s, (Displace(1.0), Reshape(5), Permute(5)); count = 16, executor = ex)
    thermalise!(r; steps = 2_000, executor = ex)
    o = (ThermodynamicEnergy(s),)
    measure!(r, o; steps = 6_000, every = 10, executor = ex)
    exact = exact_energy_2(1.0, 10, 2; κ = 2.0, bosons = true)
    e = estimate(o[1])
    @test abs(e.mean - exact) < 4 * max(e.error, replica_error(o[1]))
    @test check_invariants(r)
end

# Reshape runs as the one body of the host in the lanes of a workgroup (the lane primitives of
# docs/architecture/decisions/0136-lane-primitives.md), whose sums add in one order for every
# width, one lane being the per-chain kernel on the host context: the chains agree to the bit,
# not only in their energies.
@testset "Reshape: host, one, two and four lanes take the same chain" begin
    host_ex = KernelEx(HostLoop(); layout = ChainLast())
    cases = (
        (
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 8, M = 8, β = 1.0, L = 16.0, seed = 81, initial_extent = 2.0, cache_pairs = true),
            s -> (Displace(0.8), Reshape(4), Permute(4)),
        ),
        (
            () -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 16, M = 8, β = 1.0, L = 14.0, dim = 2, seed = 82, cache_pairs = false),
            canonical_moves,
        ),
        (
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 12, β = 2.0, L = 16.0, seed = 83, initial_extent = 2.0),
            s -> (Displace(1.0), Reshape(4), OpenClose(6; sector_weight = 0.2), AdvanceRecede(3), Swap(4)),
        ),
        (   # windows of up to 10 links: above 4 terms the sum of a window uses 2 and 4 partial sums
            () -> System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 24, M = 12, β = 1.0, L = 20.0, seed = 84, initial_extent = 2.0, cache_pairs = true),
            s -> (Displace(0.8), Reshape(10)),
        ),
    )
    for (build, moves_of) in cases, lanes in (1, 2, 4)
        ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
        s_h, s_w = build(), build()
        r_h = Replicas(s_h, moves_of(s_h); count = 4, executor = host_ex)
        r_w = Replicas(s_w, moves_of(s_w); count = 4, executor = ex)
        thermalise!(r_h; steps = 300, executor = host_ex)
        thermalise!(r_w; steps = 300, executor = ex)
        for c in 1:4
            @test positions(r_h[c]) == positions(r_w[c])
            @test permutation(r_h[c]) == permutation(r_w[c])
        end
        @test check_invariants(r_w)
    end
end
