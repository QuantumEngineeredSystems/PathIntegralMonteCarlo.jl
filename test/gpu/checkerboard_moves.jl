# `CheckerboardEx` on `KernelAbstractions.CPU()` against `HostLoop`, to rounding and with invariants: the fourth-order
# actions, the grand canonical ensemble, the other worldline moves, and rectangular, open and mixed cells. The box is
# data of a system, so the cells are rows on the system types that are compiled here anyway.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo: HostLoop, check_invariants, replica_moves
include(joinpath(@__DIR__, "..", "helpers", "axis_trap.jl"))

# The mean of an estimate, or of the bins of a distribution.
means(o) = estimate(o).mean
means(o::PairCorrelation) = distribution(o).mean
means(o::DensityITCF) = distribution(o).mean

@testset "CheckerboardEx HostLoop matches KernelAbstractions.CPU(): actions, ensembles, moves and boxes" begin
    # 1. Coupled fourth-order actions (TakahashiImada and Chin), on a square and on a rectangular box
    r_tab = collect(range(0.1, 1.5; length = 32))
    U_soft = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.5 .* r_tab)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
    square, rectangular = Box(Periodic(10.5); dim = 2), Box(Periodic(10.0), Periodic(14.0))
    for (act, ws, cell, ncells, seed) in (
            (TakahashiImada(), 0, square, 4, 121), (TakahashiImada(), 1, rectangular, 0, 123),
            (Chin(), 1, square, 4, 122), (Chin(; α = 0.3), 1, rectangular, 0, 124),
        )
        h_4 = CheckerboardEx(HostLoop(); ncells, worldline_sweeps = ws, permute_sweeps = 1, permute_slices = 2)
        k_4 = CheckerboardEx(KernelAbstractions.CPU(); ncells, worldline_sweeps = ws, permute_sweeps = 1, permute_slices = 2)
        s_4h = System(NoPotential(), U_soft; N = 8, M = 6, β = 1.0, cell, action = act, seed, cache_pairs = false)
        s_4k = System(NoPotential(), U_soft; N = 8, M = 6, β = 1.0, cell, action = act, seed, cache_pairs = false)
        r_4h = Replicas(s_4h, (Displace(0.5), Reshape(3), Permute(3)); count = 2, executor = h_4)
        r_4k = Replicas(s_4k, (Displace(0.5), Reshape(3), Permute(3)); count = 2, executor = k_4)
        thermalise!(r_4h; steps = 10, executor = h_4)
        thermalise!(r_4k; steps = 10, executor = k_4)
        if act isa Chin
            o_4h = (ThermodynamicEnergy(s_4h), CentroidVirialEnergy(s_4h), PairCorrelation(s_4h; rmax = 4.0, nbins = 12), WindingNumber(s_4h; axis = 1))
            o_4k = (ThermodynamicEnergy(s_4k), CentroidVirialEnergy(s_4k), PairCorrelation(s_4k; rmax = 4.0, nbins = 12), WindingNumber(s_4k; axis = 1))
            measure!(r_4h, o_4h; steps = 20, every = 2, executor = h_4)
            measure!(r_4k, o_4k; steps = 20, every = 2, executor = k_4)
            @test isapprox(estimate(o_4h[1]).mean, estimate(o_4k[1]).mean; rtol = 1.0e-12)
            @test isapprox(estimate(o_4h[2]).mean, estimate(o_4k[2]).mean; rtol = 1.0e-12)
            @test isapprox(distribution(o_4h[3]).mean, distribution(o_4k[3]).mean; rtol = 1.0e-12)
            @test isapprox(estimate(o_4h[4]).mean, estimate(o_4k[4]).mean; atol = 1.0e-12, rtol = 1.0e-12)
        else
            o_4h = (ThermodynamicEnergy(s_4h), WindingNumber(s_4h; axis = 1))
            o_4k = (ThermodynamicEnergy(s_4k), WindingNumber(s_4k; axis = 1))
            measure!(r_4h, o_4h; steps = 20, every = 2, executor = h_4)
            measure!(r_4k, o_4k; steps = 20, every = 2, executor = k_4)
            @test isapprox(estimate(o_4h[1]).mean, estimate(o_4k[1]).mean; rtol = 1.0e-12)
            @test isapprox(estimate(o_4h[2]).mean, estimate(o_4k[2]).mean; atol = 1.0e-12, rtol = 1.0e-12)
        end
        for i in 1:2
            @test map(attempts, replica_moves(r_4h, i)) == map(attempts, replica_moves(r_4k, i))
            @test map(acceptance_rate, replica_moves(r_4h, i)) == map(acceptance_rate, replica_moves(r_4k, i))
        end
        @test check_invariants(r_4h)
        @test check_invariants(r_4k)
    end

    # 2. GrandCanonical + worm moves + grand-canonical estimators, on a square and on a rectangular box
    for (cell, ncells, seed) in ((Box(Periodic(4.0); dim = 2), 4, 131), (Box(Periodic(4.0), Periodic(6.0)), 0, 132))
        h_gc = CheckerboardEx(HostLoop(); ncells, worldline_sweeps = 1)
        k_gc = CheckerboardEx(KernelAbstractions.CPU(); ncells, worldline_sweeps = 1)
        s_gh = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.5, cell, λ = 0.5, ensemble = GrandCanonical(-0.5; capacity = 16), seed, cache_pairs = false)
        s_gk = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.5, cell, λ = 0.5, ensemble = GrandCanonical(-0.5; capacity = 16), seed, cache_pairs = false)
        mh, mk = worm_moves(s_gh), worm_moves(s_gk)
        r_gh = Replicas(s_gh, mh; count = 2, executor = h_gc)
        r_gk = Replicas(s_gk, mk; count = 2, executor = k_gc)
        thermalise!(r_gh; steps = 15, executor = h_gc)
        thermalise!(r_gk; steps = 15, executor = k_gc)
        o_gh = (ThermodynamicEnergy(s_gh), ParticleNumber(s_gh), Compressibility(s_gh), CondensateFraction(s_gh, mh), GreensFunction(s_gh, mh; nmax = 1), WindingNumber(s_gh; axis = 1))
        o_gk = (ThermodynamicEnergy(s_gk), ParticleNumber(s_gk), Compressibility(s_gk), CondensateFraction(s_gk, mk), GreensFunction(s_gk, mk; nmax = 1), WindingNumber(s_gk; axis = 1))
        measure!(r_gh, o_gh; steps = 40, every = 2, executor = h_gc)
        measure!(r_gk, o_gk; steps = 40, every = 2, executor = k_gc)
        @test isapprox(estimate(o_gh[1]).mean, estimate(o_gk[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_gh[2]).mean, estimate(o_gk[2]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_gh[3]).mean, estimate(o_gk[3]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_gh[4]).mean, estimate(o_gk[4]).mean; rtol = 1.0e-12)
        @test isapprox(distribution(o_gh[5]).mean, distribution(o_gk[5]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_gh[6]).mean, estimate(o_gk[6]).mean; atol = 1.0e-12, rtol = 1.0e-12)
        for i in 1:2
            @test map(attempts, replica_moves(r_gh, i)) == map(attempts, replica_moves(r_gk, i))
            @test all(m -> attempts(m) > 0, replica_moves(r_gk, i))
        end
        @test check_invariants(r_gh)
        @test check_invariants(r_gk)
    end

    # 3. MultiTryDisplace (narrow cell-parallel + wide-worldline fallback), also on a rectangular box
    let
        r_tab = collect(range(0.1, 1.5; length = 32))
        U_mt = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.0 .* r_tab)); rmax = 1.0, cutoff = CutoffMode.ShiftedForce)
        h_mt = CheckerboardEx(HostLoop(); worldline_sweeps = 1)
        k_mt = CheckerboardEx(KernelAbstractions.CPU(); worldline_sweeps = 1)
        narrow, wide = Box(Periodic(12.0); dim = 2), Box(Periodic(5.5); dim = 2)
        for (β, cell, λ, seed) in ((0.5, narrow, 0.5, 141), (1.6, wide, 1.5, 142), (0.5, rectangular, 0.5, 143))
            s_mh = System(HarmonicTrap(1.0), U_mt; N = 6, M = 4, β, cell, λ, seed, initial_extent = 1.0, cache_pairs = false)
            s_mk = System(HarmonicTrap(1.0), U_mt; N = 6, M = 4, β, cell, λ, seed, initial_extent = 1.0, cache_pairs = false)
            r_mh = Replicas(s_mh, (MultiTryDisplace(0.6; trials = 4), Reshape(2)); count = 2, executor = h_mt)
            r_mk = Replicas(s_mk, (MultiTryDisplace(0.6; trials = 4), Reshape(2)); count = 2, executor = k_mt)
            thermalise!(r_mh; steps = 10, executor = h_mt)
            thermalise!(r_mk; steps = 10, executor = k_mt)
            o_mh = (ThermodynamicEnergy(s_mh),)
            o_mk = (ThermodynamicEnergy(s_mk),)
            measure!(r_mh, o_mh; steps = 20, every = 2, executor = h_mt)
            measure!(r_mk, o_mk; steps = 20, every = 2, executor = k_mt)
            @test isapprox(estimate(o_mh[1]).mean, estimate(o_mk[1]).mean; rtol = 1.0e-12)
            for i in 1:2
                @test map(attempts, replica_moves(r_mh, i)) == map(attempts, replica_moves(r_mk, i))
                @test map(acceptance_rate, replica_moves(r_mh, i)) == map(acceptance_rate, replica_moves(r_mk, i))
                @test move_size(replica_moves(r_mh, i)[1]) ≈ move_size(replica_moves(r_mk, i)[1]) rtol = 1.0e-12
                @test attempts(replica_moves(r_mk, i)[1]) == 6 * 30
            end
            @test check_invariants(r_mh)
            @test check_invariants(r_mk)
        end
    end

    # 4. EventChainDisplace (narrow cell-parallel + wide-worldline fallback), also on a rectangular box
    let
        r_tab = collect(range(0.1, 1.5; length = 32))
        U_ec = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.0 .* r_tab)); rmax = 1.0, cutoff = CutoffMode.ShiftedForce)
        h_ec = CheckerboardEx(HostLoop(); worldline_sweeps = 1)
        k_ec = CheckerboardEx(KernelAbstractions.CPU(); worldline_sweeps = 1)
        narrow, wide = Box(Periodic(12.0); dim = 2), Box(Periodic(5.5); dim = 2)
        for (β, cell, λ, seed) in ((0.5, narrow, 0.5, 151), (1.6, wide, 1.5, 152), (0.5, rectangular, 0.5, 153))
            s_eh = System(HarmonicTrap(1.0), U_ec; N = 6, M = 4, β, cell, λ, seed, initial_extent = 1.0, cache_pairs = false)
            s_ek = System(HarmonicTrap(1.0), U_ec; N = 6, M = 4, β, cell, λ, seed, initial_extent = 1.0, cache_pairs = false)
            r_eh = Replicas(s_eh, (EventChainDisplace(0.8), Reshape(2)); count = 2, executor = h_ec)
            r_ek = Replicas(s_ek, (EventChainDisplace(0.8), Reshape(2)); count = 2, executor = k_ec)
            thermalise!(r_eh; steps = 10, executor = h_ec)
            thermalise!(r_ek; steps = 10, executor = k_ec)
            o_eh = (ThermodynamicEnergy(s_eh),)
            o_ek = (ThermodynamicEnergy(s_ek),)
            measure!(r_eh, o_eh; steps = 20, every = 2, executor = h_ec)
            measure!(r_ek, o_ek; steps = 20, every = 2, executor = k_ec)
            @test isapprox(estimate(o_eh[1]).mean, estimate(o_ek[1]).mean; rtol = 1.0e-12)
            for i in 1:2
                @test map(attempts, replica_moves(r_eh, i)) == map(attempts, replica_moves(r_ek, i))
                @test map(acceptance_rate, replica_moves(r_eh, i)) == map(acceptance_rate, replica_moves(r_ek, i))
                @test attempts(replica_moves(r_ek, i)[1]) == 6 * 30
                @test acceptance_rate(replica_moves(r_ek, i)[1]) == 1.0
            end
            @test check_invariants(r_eh)
            @test check_invariants(r_ek)
        end
    end

    # 5. MultiTryDisplace + Permute + TakahashiImada, and EventChainDisplace + GrandCanonical worm moves
    let
        r_tab = collect(range(0.1, 1.5; length = 32))
        U_mt = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.5 .* exp.(-2.0 .* r_tab)); rmax = 1.0, cutoff = CutoffMode.ShiftedForce)
        h_mt = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        k_mt = CheckerboardEx(KernelAbstractions.CPU(); ncells = 4, worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        s_mh = System(NoPotential(), U_mt; N = 6, M = 4, β = 0.6, cell = Box(Periodic(10.0); dim = 2), action = TakahashiImada(), seed = 161, cache_pairs = false)
        s_mk = System(NoPotential(), U_mt; N = 6, M = 4, β = 0.6, cell = Box(Periodic(10.0); dim = 2), action = TakahashiImada(), seed = 161, cache_pairs = false)
        r_mh = Replicas(s_mh, (MultiTryDisplace(0.5; trials = 4), Reshape(2), Permute(2)); count = 2, executor = h_mt)
        r_mk = Replicas(s_mk, (MultiTryDisplace(0.5; trials = 4), Reshape(2), Permute(2)); count = 2, executor = k_mt)
        thermalise!(r_mh; steps = 6, executor = h_mt)
        thermalise!(r_mk; steps = 6, executor = k_mt)
        o_mh = (ThermodynamicEnergy(s_mh),)
        o_mk = (ThermodynamicEnergy(s_mk),)
        measure!(r_mh, o_mh; steps = 10, every = 2, executor = h_mt)
        measure!(r_mk, o_mk; steps = 10, every = 2, executor = k_mt)
        @test isapprox(estimate(o_mh[1]).mean, estimate(o_mk[1]).mean; rtol = 1.0e-12)
        @test check_invariants(r_mh) && check_invariants(r_mk)

        h_ec = CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1)
        k_ec = CheckerboardEx(KernelAbstractions.CPU(); ncells = 4, worldline_sweeps = 1)
        s_eh = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.2, cell = Box(Periodic(6.0); dim = 2), λ = 0.5, ensemble = GrandCanonical(-0.5; capacity = 12), seed = 162, cache_pairs = false)
        s_ek = System(NoPotential(), NoInteraction(); N = 2, M = 6, β = 1.2, cell = Box(Periodic(6.0); dim = 2), λ = 0.5, ensemble = GrandCanonical(-0.5; capacity = 12), seed = 162, cache_pairs = false)
        moves_ec(s) = (EventChainDisplace(0.8), Reshape(2), OpenClose(2; sector_weight = 0.5), AdvanceRecede(2), Swap(2))
        r_eh = Replicas(s_eh, moves_ec(s_eh); count = 2, executor = h_ec)
        r_ek = Replicas(s_ek, moves_ec(s_ek); count = 2, executor = k_ec)
        thermalise!(r_eh; steps = 30, executor = h_ec)
        thermalise!(r_ek; steps = 30, executor = k_ec)
        o_eh = (ThermodynamicEnergy(s_eh), ParticleNumber(s_eh))
        o_ek = (ThermodynamicEnergy(s_ek), ParticleNumber(s_ek))
        measure!(r_eh, o_eh; steps = 40, every = 2, executor = h_ec)
        measure!(r_ek, o_ek; steps = 40, every = 2, executor = k_ec)
        @test isapprox(estimate(o_eh[1]).mean, estimate(o_ek[1]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(o_eh[2]).mean, estimate(o_ek[2]).mean; rtol = 1.0e-12)
        @test check_invariants(r_eh) && check_invariants(r_ek)
    end

    # 6. The canonical moves with Permute, on one system type: all parallel observables on a rectangular box, a trap
    #    in an open cell, and a strip with one open axis
    all_observables(s) = (
        ThermodynamicEnergy(s), CentroidVirialEnergy(s),
        WindingNumber(s), WindingNumber(s; axis = 1), WindingNumber(s; axis = 2),
        WindingSuperfluidFraction(s), WindingSuperfluidFraction(s; axis = 1),
        PairCorrelation(s; rmax = 3.5, nbins = 16), DensityITCF(s; nmax = 1),
    )
    energies(s) = (ThermodynamicEnergy(s), CentroidVirialEnergy(s))
    windings(s) = (ThermodynamicEnergy(s), WindingNumber(s), WindingNumber(s; axis = 1), WindingSuperfluidFraction(s))
    host_ex = CheckerboardEx(HostLoop(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    ka_ex = CheckerboardEx(KernelAbstractions.CPU(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    for (cell, trapped, observables, seed) in (
            (Box(Periodic(8.0), Periodic(12.0)), (false, false), all_observables, 171),
            (Box(Open(); dim = 2), (true, true), energies, 172),
            (Box(Periodic(8.0), Open()), (false, true), windings, 173),
        )
        samples = map((host_ex, ka_ex)) do executor
            s = System(AxisTrap(1.0, trapped), U_soft; N = 6, M = 6, β = 1.0, cell, seed, cache_pairs = false)
            r = Replicas(s, (Displace(0.4), Reshape(2), Permute(2)); count = 2, executor)
            thermalise!(r; steps = 15, executor)
            o = observables(s)
            measure!(r, o; steps = 30, every = 2, executor)
            @test check_invariants(r)
            map(means, o)
        end
        for (host, ka) in zip(samples...)
            @test host ≈ ka atol = 1.0e-11 rtol = 1.0e-11
        end
    end

    # 7. In a trap on an open cell: GrandCanonical + worm moves, and EventChainDisplace with Permute
    event_chain(s) = (EventChainDisplace(0.5), Reshape(2), Permute(2))
    for (U, ensemble, moves, permute_sweeps, seed) in (
            (NoInteraction(), GrandCanonical(0.5; capacity = 12), worm_moves, 0, 181),
            (U_soft, Canonical(), event_chain, 1, 182),
        )
        samples = map((HostLoop(), KernelAbstractions.CPU())) do backend
            executor = CheckerboardEx(backend; permute_sweeps, permute_slices = 2)
            s = System(HarmonicTrap(1.0), U; N = 4, M = 6, β = 1.0, cell = Box(Open(); dim = 2), ensemble, seed, cache_pairs = false)
            r = Replicas(s, moves(s); count = 2, executor)
            thermalise!(r; steps = 15, executor)
            o = energies(s)
            measure!(r, o; steps = 25, every = 2, executor)
            @test check_invariants(r)
            map(means, o)
        end
        for (host, ka) in zip(samples...)
            @test host ≈ ka atol = 1.0e-10 rtol = 1.0e-10
        end
    end
end
