# CentroidVirialEnergy: compatibility, exact finite-M agreement in periodic boxes
# (with permutations and winding), optical lattices, traps with pair interactions,
# Takahashi-Imada fourth-order action, grand-canonical ensemble, variance reduction
# at large M, and replica pooling.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: observe!, AbstractPairPotential, pair_potential, observable_sample_and_derivative, potential_and_gradient!, copy_configuration!
using Random: Random, randn!
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))
include(joinpath(@__DIR__, "..", "helpers", "replicas.jl"))

struct NoGradPairPotential <: AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::NoGradPairPotential, r::Float64) = exp(-r^2)

@testset "CentroidVirialEnergy compatibility and boundary checks" begin
    # Periodic box without confinement works (unlike VirialEnergy).
    free = System(NoPotential(); N = 2, M = 16, β = 1.0, L = 4.0, seed = 1)
    @test CentroidVirialEnergy(free) isa CentroidVirialEnergy

    # Periodic optical lattice works (unlike VirialEnergy).
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    lat = System(V; N = 2, M = 16, β = 1.0, L = 4.0, seed = 1)
    @test CentroidVirialEnergy(lat) isa CentroidVirialEnergy

    # Too-small box where single-link periodic images carry weight throws.
    coarse = System(NoPotential(); N = 2, M = 4, β = 0.5, L = 2.0, dim = 2, seed = 1)
    @test_throws ArgumentError CentroidVirialEnergy(coarse)

    # Interactions without pair_gradient/pair_action_gradients or with a boundary discontinuity at rmax throw.
    contact_cut = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 1.0, ngrid = 16); N = 2, M = 8, β = 1.0, L = 12.0, seed = 1, initial_extent = 2.0)
    @test_throws ArgumentError CentroidVirialEnergy(contact_cut)
    contact_smooth = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 3.0, ngrid = 32); N = 2, M = 8, β = 1.0, L = 14.0, seed = 1, initial_extent = 2.0)
    @test CentroidVirialEnergy(contact_smooth) isa CentroidVirialEnergy
    @test VirialEnergy(contact_smooth) isa VirialEnergy
    aziz_hard = System(NoPotential(), PrimitivePairInteraction(AzizPotential(); rmax = 3.5); N = 2, M = 20, β = 0.5, L = 8.0, dim = 3, λ = 6.0596, seed = 1)
    @test_throws ArgumentError CentroidVirialEnergy(aziz_hard)
    @test_throws ArgumentError VirialEnergy(System(HarmonicTrap(1.0), PrimitivePairInteraction(AzizPotential(); rmax = 3.5); N = 2, M = 20, β = 0.5, L = 24.0, dim = 3, λ = 6.0596, seed = 1, initial_extent = 1.0))

    # Shifted-force PrimitivePairInteraction enables CentroidVirialEnergy, VirialEnergy and TakahashiImada.
    aziz_sf_u = PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.ShiftedForce)
    aziz_sf = System(NoPotential(), aziz_sf_u; N = 2, M = 20, β = 0.5, L = 8.0, dim = 3, λ = 6.0596, seed = 1)
    @test CentroidVirialEnergy(aziz_sf) isa CentroidVirialEnergy
    aziz_sf_ti = System(NoPotential(), aziz_sf_u; N = 2, M = 20, β = 0.5, L = 8.0, dim = 3, λ = 6.0596, action = TakahashiImada(), seed = 1)
    @test CentroidVirialEnergy(aziz_sf_ti) isa CentroidVirialEnergy
    aziz_sf_trap = System(HarmonicTrap(1.0), aziz_sf_u; N = 2, M = 20, β = 0.5, L = 24.0, dim = 3, λ = 6.0596, seed = 1, initial_extent = 1.0)
    @test VirialEnergy(aziz_sf_trap) isa VirialEnergy

    # Shifted-force cutoff rejects pair potentials without pair_potential_derivative.
    @test_throws ArgumentError PrimitivePairInteraction(NoGradPairPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)

    # Mismatched system passed to measure! or observe! is rejected safely.
    ec = CentroidVirialEnergy(free)
    other_M = System(NoPotential(); N = 2, M = 20, β = 1.0, L = 4.0, seed = 1)
    @test_throws ArgumentError measure!(other_M, (Displace(0.5),), (ec,); steps = 10)
    other_N = System(NoPotential(); N = 4, M = 16, β = 1.0, L = 4.0, seed = 1)
    @test_throws BoundsError observe!(ec, other_N)
    @test_throws ArgumentError estimate(CentroidVirialEnergy(free))
end

@testset "CentroidVirialEnergy: free bosons in a periodic box with winding and permutations" begin
    N, M, β, L, λ = 4, 16, 1.0, 4.0, 0.5
    exact, _ = free_bosons(β, L, λ, 2, N)
    for (name, build, seed) in (("canonical", canonical_moves, 41), ("worm", worm_moves, 42))
        s = System(NoPotential(); N, M, β, L, λ, seed)
        Et, Ec = sample!(
            s, build(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
            thermalisation = 15_000, steps = 150_000,
        )
        et, ec = estimate(Et), estimate(Ec)
        @test agrees(et, exact)
        @test agrees(ec, exact)
        # Centroid virial eliminates the O(M) kinetic variance.
        @test ec.error < et.error / 2
    end
end

@testset "CentroidVirialEnergy: single free particle on a winding ring" begin
    M, β, L, λ = 16, 1.0, 2.0, 0.5
    s = System(NoPotential(); N = 1, M, β, L, λ, dim = 1, seed = 43)
    Et, Ec = sample!(
        s, (Displace(0.5), Reshape(12)), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 10_000, steps = 150_000,
    )
    exact, _ = free_bosons(β, L, λ, 1, 1)
    @test agrees(estimate(Et), exact)
    @test agrees(estimate(Ec), exact)
    @test estimate(Ec).error < estimate(Et).error / 2
end

@testset "CentroidVirialEnergy: trapped interacting bosons (Primitive and TakahashiImada)" begin
    # Primitive action with HarmonicTrap + HarmonicInteraction against exact finite-M energy.
    N, M, β, κ = 2, 10, 1.0, 2.0
    exact_prim = exact_energy_2(β, M, 2; κ, bosons = true)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M, β, L = 16.0, seed = 44, initial_extent = 2.0)
    Et, Ev, Ec = sample!(
        s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 15_000, steps = 150_000,
    )
    @test agrees(estimate(Et), exact_prim)
    @test agrees(estimate(Ev), exact_prim)
    @test agrees(estimate(Ec), exact_prim)

    # TakahashiImada with coupled pair forces (HarmonicTrap + HarmonicInteraction).
    s_ti = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 8, β = 2.0, L = 16.0, action = TakahashiImada(), seed = 45, initial_extent = 2.0)
    Et_ti, Ev_ti, Ec_ti = sample!(
        s_ti, (Displace(1.0), Reshape(4), Permute(4)), (ThermodynamicEnergy(s_ti), VirialEnergy(s_ti), CentroidVirialEnergy(s_ti));
        thermalisation = 15_000, steps = 150_000,
    )
    et_ti, ev_ti, ec_ti = estimate(Et_ti), estimate(Ev_ti), estimate(Ec_ti)
    @test abs(ec_ti.mean - ev_ti.mean) < 4 * hypot(ec_ti.error, ev_ti.error)
    @test abs(ec_ti.mean - et_ti.mean) < 4 * hypot(ec_ti.error, et_ti.error)
end

@testset "CentroidVirialEnergy: periodic optical lattice (Primitive and TakahashiImada) and variance reduction" begin
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    # Primitive at M = 64: VirialEnergy is unavailable, CentroidVirialEnergy cuts error dramatically.
    s = System(V; N = 4, M = 64, β = 2.0, L = 4.0, seed = 46)
    @test_throws ArgumentError VirialEnergy(s)
    Et, Ec = sample!(
        s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 10_000, steps = 100_000,
    )
    et, ec = estimate(Et), estimate(Ec)
    @test abs(ec.mean - et.mean) < 4 * hypot(ec.error, et.error)
    @test ec.error < et.error / 3

    # TakahashiImada in a periodic optical lattice.
    s_ti = System(V; N = 4, M = 16, β = 2.0, L = 4.0, action = TakahashiImada(), seed = 47)
    Et_ti, Ec_ti = sample!(
        s_ti, canonical_moves(s_ti), (ThermodynamicEnergy(s_ti), CentroidVirialEnergy(s_ti));
        thermalisation = 10_000, steps = 100_000,
    )
    et_ti, ec_ti = estimate(Et_ti), estimate(Ec_ti)
    @test abs(ec_ti.mean - et_ti.mean) < 4 * hypot(ec_ti.error, et_ti.error)
    @test ec_ti.error < et_ti.error
end

@testset "CentroidVirialEnergy: grand-canonical ensemble including N = 0" begin
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    s = System(V; N = 2, M = 16, β = 2.0, L = 4.0, seed = 48, ensemble = GrandCanonical(0.75; capacity = 8))
    Et, Ec = sample!(
        s, worm_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 15_000, steps = 120_000,
    )
    et_gc, ec_gc = estimate(Et), estimate(Ec)
    @test abs(ec_gc.mean - et_gc.mean) < 4 * hypot(ec_gc.error, et_gc.error)
end

@testset "CentroidVirialEnergy: replicas pooling (SerialEx vs ThreadedEx)" begin
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    s = System(V; N = 4, M = 16, β = 1.0, L = 4.0, seed = 49)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 5_000)
    r_serial = Replicas(s, moves; count = 4, executor = SerialEx())
    r_threaded = Replicas(s, moves; count = 4, executor = ThreadedEx())
    o_serial = (CentroidVirialEnergy(s),)
    o_threaded = (CentroidVirialEnergy(s),)
    measure!(r_serial, o_serial; steps = 5_000)
    measure!(r_threaded, o_threaded; steps = 5_000)
    @test estimate(o_serial[1]) == estimate(o_threaded[1])
    @test sample_count(o_serial[1]) == sample_count(o_threaded[1])
    @test replica_error(o_serial[1]) == replica_error(o_threaded[1])
    @test replica_error(o_serial[1]) > 0
end

@testset "CentroidVirialEnergy: 3D bulk He-4 Aziz shifted-force across M" begin
    # Bulk 4He density n = 0.02198 A^-3, N = 8, L = (N/n)^(1/3) ≈ 7.14 A, rmax = L/2.
    # Hard truncation has ~3.9 K/particle virial bias; C^1 shifted-force eliminates it completely.
    N, n_dens, β, λ = 8, 0.02198, 0.5, 6.0596
    L = (N / n_dens)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = L / 2, cutoff = CutoffMode.ShiftedForce)
    for (idx, M) in enumerate((20, 60))
        s = System(NoPotential(), U; N, M, β, L, dim = 3, λ, seed = 100 + idx)
        Et, Ec = sample!(
            s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
            thermalisation = 10_000, steps = 80_000,
        )
        et, ec = estimate(Et), estimate(Ec)
        @test abs(ec.mean - et.mean) < 4 * hypot(ec.error, et.error)
        # Variance reduction grows with M.
        if M >= 40
            @test ec.error < et.error
        end
    end
end

@testset "CentroidVirialEnergy: 3D bulk He-4 Aziz shifted-force TakahashiImada" begin
    N, n_dens, β, λ = 4, 0.02198, 0.5, 6.0596
    L = (N / n_dens)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = L / 2, cutoff = CutoffMode.ShiftedForce)
    s = System(NoPotential(), U; N, M = 20, β, L, dim = 3, λ, action = TakahashiImada(), seed = 110)
    Et, Ec = sample!(
        s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 10_000, steps = 40_000,
    )
    et, ec = estimate(Et), estimate(Ec)
    @test abs(ec.mean - et.mean) < 4 * hypot(ec.error, et.error)
end

@testset "CentroidVirialEnergy: cache_pairs = true vs false equivalence on bulk He-4" begin
    N, n_dens, β, λ = 8, 0.02198, 0.5, 6.0596
    L = (N / n_dens)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = L / 2, cutoff = CutoffMode.ShiftedForce)
    s_cached = System(NoPotential(), U; N, M = 20, β, L, dim = 3, λ, seed = 120, cache_pairs = true)
    s_sparse = System(NoPotential(), U; N, M = 20, β, L, dim = 3, λ, seed = 120, cache_pairs = false)
    m_cached, m_sparse = canonical_moves(s_cached), canonical_moves(s_sparse)
    thermalise!(s_cached, m_cached; steps = 5_000)
    thermalise!(s_sparse, m_sparse; steps = 5_000)
    e_cached, e_sparse = CentroidVirialEnergy(s_cached), CentroidVirialEnergy(s_sparse)
    measure!(s_cached, m_cached, (e_cached,); steps = 5_000)
    measure!(s_sparse, m_sparse, (e_sparse,); steps = 5_000)
    @test estimate(e_cached).mean ≈ estimate(e_sparse).mean rtol = 1.0e-12
    @test estimate(e_cached).error ≈ estimate(e_sparse).error rtol = 1.0e-12
end

# The centroid virial and the thermodynamic energy are two estimators of one energy at fixed M, so their
# per-sample difference has zero mean (docs/derivations.md §9.1, §34); it is sampled on the same chain, which
# makes its error far smaller than that of either energy. Helium with the cutoff at 2.5 Å, inside the range of
# the potential's minimum, so that the pairs cross it often: the pair term of the estimator is then exercised
# at the cutoff and on both sides of it.
@testset "CentroidVirialEnergy minus ThermodynamicEnergy: paired difference at the cutoff of bulk He-4" begin
    N, n_dens, β, λ, M = 8, 0.02198, 0.5, 6.0596, 10
    L = (N / n_dens)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    s = System(NoPotential(), U; N, M, β, L, dim = 3, λ, seed = 130)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 10_000)
    cycles, et, ec = PermutationCycles(s), ThermodynamicEnergy(s), CentroidVirialEnergy(s)
    sample(o) = first(observable_sample_and_derivative(o, s, Parameter.ChemicalPotential))
    paired = PathIntegralMonteCarlo.BinningAccumulator()
    for _ in 1:500_000
        measure!(s, moves, (cycles,); steps = 10, every = 10)
        push!(paired, sample(ec) - sample(et))
    end
    d = estimate(paired)
    @test d.effective_samples >= 200
    @test abs(d.mean) < 4 * d.error
end

# The centroid virial is the conditional expectation, given the positions on the torus, of its form in the unwrapped
# links (docs/derivations.md §9.1): the images of a link are independent given the positions, the estimator is linear
# in the unwrapped links except for the squared winding, so it takes the mean link and adds the variance of the images to
# the squared winding. Checked by summing over the images n ∈ {-1, 0, 1}^(d M) of the links of a path with links of
# 0.45 L, where the images weigh as much as the link itself.
function unwrapped_energy(V, links, x, L, λ, β, window)
    d, M = size(links)
    τ = β / M
    R = [zeros(d) for _ in 1:(2M + 1)]
    for k in 1:(2M)
        R[k + 1] = R[k] + links[:, (k - 1) % M + 1]
    end
    g = zeros(d)
    if window == 0
        W = sum(links; dims = 2)[:, 1]
        u = [R[k] - R[1] - (k - 1) / M * W for k in 1:M]
        ubar = sum(u) / M
        e = d / (2β) - sum(abs2, W) / (4λ * β^2)
        for j in 1:M
            v = potential_and_gradient!(g, V, x[:, j])
            e += (v + sum((u[j] - ubar) .* g) / 2) / M
        end
        return e
    end
    # window W: d/(2Wτ) - Σ_j (R_{j+W} - R_j)·(R_{j+1} - R_j) / (4λWτ²M)
    e = d / (2 * window * τ)
    for j in 1:M
        e -= sum((R[j + window] - R[j]) .* (R[j + 1] - R[j])) / (4λ * window * τ^2 * M)
    end
    return e
end

@testset "CentroidVirialEnergy: the mean over the images of the links, by enumeration" begin
    M, β, λ, d = 3, 0.75, 0.5, 2
    τ = β / M
    L = 4.0
    @test L ≈ 8 * sqrt(2λ * τ)
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    x = [0.0 1.8 0.9; 0.0 0.3 -0.7]       # the first link is 0.45 L long
    for window in (0, 2)
        s = System(window == 0 ? V : NoPotential(); N = 1, M, β, L, λ, dim = d, seed = 1)
        copy_configuration!(s, reshape(x, d, M, 1), [1])
        sample = first(observable_sample_and_derivative(CentroidVirialEnergy(s; window), s, Parameter.ChemicalPotential))
        W = window == 0 ? V : NoPotential()
        total, norm = 0.0, 0.0
        for n in Iterators.product(ntuple(_ -> -1:1, d * M)...)
            links = zeros(d, M)
            weight = 1.0
            for j in 1:M, a in 1:d
                Δ = x[a, j % M + 1] - x[a, j]
                Δ -= L * round(Δ / L)
                links[a, j] = Δ + n[(j - 1) * d + a] * L
                weight *= exp(-links[a, j]^2 / (4λ * τ))
            end
            total += weight * unwrapped_energy(W, links, x, L, λ, β, window)
            norm += weight
        end
        @test sample ≈ total / norm rtol = 1.0e-10
    end
end

# Free bosons at the smallest box, L = 8√(2λτ), where a link longer than L/2 happens and a minimum-image winding
# is wrong: with the winding of the unwrapped path the energy of a free particle is d/(2β) - |W L|²/(4λβ²) exactly
# at every M. The positions are drawn i.i.d. from the covering space (a winding W with its Gaussian weight, a Brownian
# bridge round it, wrapped), so that the paired difference of the estimator and of that value has no autocorrelation: it
# has zero mean for the estimator that takes the mean over the images, and +1.1·10⁻³ (ten errors of this test) for the
# one that takes the minimum-image winding.
function covering_space_difference(n; M = 10, β = 0.5, λ = 6.0596, d = 3)
    τ = β / M
    σ2 = 2 * λ * τ
    L = 8 * sqrt(σ2)
    rng = Random.Xoshiro(7)
    s = System(NoPotential(); N = 1, M, β, L, λ, dim = d, seed = 1)
    e = CentroidVirialEnergy(s)
    windings = -6:6
    cw = cumsum([exp(-(W * L)^2 / (4λ * β)) for W in windings])
    cw ./= cw[end]
    c = L^2 / (4λ * β^2)
    r, z = parent(positions(s)), zeros(M)   # a free particle has no cache that depends on the positions
    paired = PathIntegralMonteCarlo.BinningAccumulator()
    for _ in 1:n
        w2 = 0.0
        for a in 1:d
            W = windings[searchsortedfirst(cw, rand(rng))]
            w2 += W^2
            randn!(rng, z)
            z .*= sqrt(σ2)
            z .-= sum(z) / M
            pos = rand(rng) * L
            for j in 1:M
                r[a, j, 1] = pos
                pos += W * L / M + z[j]
            end
        end
        push!(paired, first(observable_sample_and_derivative(e, s, Parameter.ChemicalPotential)) - (d / (2β) - c * w2))
    end
    return estimate(paired)
end

@testset "CentroidVirialEnergy: free particle at the smallest box, i.i.d. paths with winding" begin
    est = covering_space_difference(12_000_000)
    @test abs(est.mean) < 4 * est.error
    @test est.error < 1.0e-4
end
