# N-resolved canonical free energies, addition chemical potentials μ(N), and canonical
# projections ⟨O⟩_N from grand-canonical histograms (docs/derivations.md §45, ADR 0168).
# Verified against exact finite-M canonical ladders for ideal and harmonically interacting
# bosons in a harmonic trap, plus replica pooling, state IO, kernel batching, boundary
# refusals, and zero hot-path allocations.
using Adapt, KernelAbstractions, PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: ChainLast, HostLoop, batched, observe!, pool!
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

struct MockDeviceArray{T, N} <: AbstractArray{T, N}
    dims::NTuple{N, Int}
end
Base.size(a::MockDeviceArray) = a.dims
struct MockGPUAdaptor end
Adapt.adapt_storage(::MockGPUAdaptor, a::Array{T, N}) where {T, N} = MockDeviceArray{T, N}(size(a))

"""
Exact finite-M canonical partition functions `Z[N + 1]`, free energies `F[N + 1]`,
addition chemical potentials `μ_add[N]` (for N = 1..capacity), canonical energies `E[N + 1]`,
exchange fractions `exch[N + 1]`, and grand-canonical weights `P[N + 1]` for ideal bosons
in a d-dimensional harmonic trap (primitive action, M beads, λ = 1/2).
"""
function exact_trap_n_resolved(β, M, d, μ, capacity)
    τ = β / M
    z(k) = exp(d * mode_lnz(periodic(k * M), τ, 1.0))
    ε(k) = d * k * mode_energy(periodic(k * M), τ, 1.0, k * M)
    Z, E = ideal_boson_ladder(z, ε, capacity)
    P = grand_canonical_weights(Z, β, μ)
    F = [-log(Z[n + 1]) / β for n in 0:capacity]
    μ_add = [F[n + 1] - F[n] for n in 1:capacity]
    exch = [n == 0 ? 0.0 : 1.0 - z(1) * Z[n] / (n * Z[n + 1]) for n in 0:capacity]
    return (; Z, F, μ_add, E, exch, P)
end

@testset "Ideal bosons in a 1D harmonic trap: exact finite-M F(N), μ(N), and ⟨O⟩_N" begin
    β, M, d, μ, L, capacity = 1.0, 8, 1, 0.35, 14.0, 6
    exact = exact_trap_n_resolved(β, M, d, μ, capacity)
    s = System(
        HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(L); dim = d), seed = 4501,
        initial_extent = 1.5, ensemble = GrandCanonical(μ; capacity),
    )
    moves = (OpenClose(4; sector_weight = 0.3, weight = 4), AdvanceRecede(3), Swap(4), Reshape(4), Displace(1.0))
    r = Replicas(s, moves; count = 8)
    thermalise!(r; steps = 20_000, executor = ThreadedEx())

    fe = CanonicalFreeEnergy(s)
    proj_E = CanonicalProjection(s, ThermodynamicEnergy(s))
    proj_V = CanonicalProjection(s, VirialEnergy(s))
    proj_C = CanonicalProjection(s, PermutationCycles(s))
    measure!(r, (fe, proj_E, proj_V, proj_C); steps = 200_000, every = 5, executor = ThreadedEx())

    @test sample_count(fe) == sample_count(proj_E) == sample_count(proj_V) == sample_count(proj_C)
    @test sample_count(fe) > 100_000

    # P_μ(N) distribution
    dist_P = distribution(fe)
    @test dist_P.axis == 0:capacity
    @test dist_P.plateau
    for n in 0:capacity
        @test agrees((dist_P.mean[n + 1], dist_P.error[n + 1]), exact.P[n + 1])
    end

    # Absolute canonical free energies F(N) = F(N) - F(0)
    F_vec = free_energy(fe)
    @test F_vec.axis == collect(0:capacity)
    @test F_vec.mean[1] == 0.0 && F_vec.error[1] == 0.0
    for n in 1:capacity
        @test agrees((F_vec.mean[n + 1], F_vec.error[n + 1]), exact.F[n + 1])
        f_n = free_energy(fe, n)
        @test isapprox(f_n.mean, F_vec.mean[n + 1]; atol = 1.0e-12, rtol = 1.0e-12)
        @test isapprox(f_n.error, F_vec.error[n + 1]; atol = 1.0e-12, rtol = 1.0e-12)
        @test agrees(f_n, exact.F[n + 1])
    end

    # Relative free energies F(N) - F(N_0) with nonzero reference N_0 = 3
    F_rel = free_energy(fe; reference = 3)
    @test F_rel.axis == collect(0:capacity)
    @test F_rel.mean[4] == 0.0 && F_rel.error[4] == 0.0
    for n in 0:capacity
        n == 3 && continue
        @test agrees((F_rel.mean[n + 1], F_rel.error[n + 1]), exact.F[n + 1] - exact.F[4])
    end
    @test agrees(free_energy(fe, 5; reference = 2), exact.F[6] - exact.F[3])

    # Addition chemical potentials μ(N) = F(N) - F(N - 1)
    mu_vec = chemical_potential(fe)
    @test mu_vec.axis == collect(1:capacity)
    for n in 1:capacity
        @test agrees((mu_vec.mean[n], mu_vec.error[n]), exact.μ_add[n])
        mu_n = chemical_potential(fe, n)
        @test isapprox(mu_n.mean, mu_vec.mean[n]; atol = 1.0e-12, rtol = 1.0e-12)
        @test isapprox(mu_n.error, mu_vec.error[n]; atol = 1.0e-12, rtol = 1.0e-12)
        @test agrees(mu_n, exact.μ_add[n])
    end

    # Canonical projected energies ⟨E⟩_N (both thermodynamic and virial)
    dE, dV = distribution(proj_E), distribution(proj_V)
    @test dE.axis == 0:capacity && dV.axis == 0:capacity
    @test dE.mean[1] == 0.0 && dE.error[1] == 0.0
    @test dV.mean[1] == 0.0 && dV.error[1] == 0.0
    for n in 1:capacity
        @test agrees((dE.mean[n + 1], dE.error[n + 1]), exact.E[n + 1])
        @test agrees((dV.mean[n + 1], dV.error[n + 1]), exact.E[n + 1])
        @test agrees(estimate(proj_E, n), exact.E[n + 1])
        @test agrees(estimate(proj_V, n), exact.E[n + 1])
    end
    # N = 0 exact zero energy
    e0 = estimate(proj_E, 0)
    @test e0.mean == 0.0 && e0.error == 0.0

    # Canonical projected ratio observable: exchange fraction ⟨f_ex⟩_N
    dC = distribution(proj_C)
    @test dC.axis == 0:capacity
    @test dC.mean[1] == 0.0 && dC.error[1] == 0.0
    @test_throws ArgumentError estimate(proj_C, 0) # B(0) = 0
    @test dC.mean[2] == 0.0 && dC.error[2] == 0.0  # N = 1 has no exchanges
    for n in 2:capacity
        @test agrees((dC.mean[n + 1], dC.error[n + 1]), exact.exch[n + 1])
        @test agrees(estimate(proj_C, n), exact.exch[n + 1])
    end

    # Covariance matrices are symmetric and positive semi-definite
    C_fe = covariance(fe; points = 1:(capacity + 1))
    C_E = covariance(proj_E; points = 2:(capacity + 1))
    @test size(C_fe) == (capacity + 1, capacity + 1)
    @test isapprox(C_fe, C_fe'; atol = 1.0e-15)
    @test all(i -> C_fe[i, i] >= 0.0, 1:(capacity + 1))
    @test size(C_E) == (capacity, capacity)
    @test isapprox(C_E, C_E'; atol = 1.0e-15)
    @test all(i -> C_E[i, i] >= 0.0, 1:capacity)
end

@testset "Interacting harmonic-pair bosons: CentroidVirialEnergy and PairDistance projections" begin
    β, M, d, μ, κ, L, capacity = 1.0, 8, 1, 1.4, 0.5, 14.0, 3
    Z, E = pair_ladder(β, M, d, capacity; κ)
    F = [-log(Z[n + 1]) / β for n in 0:capacity]
    r2_2 = exact_pair_r2(β, M, d; κ, bosons = true)
    _, r2_3, _ = pair_bosons(β, M, d, 3; κ)

    s = System(
        HarmonicTrap(1.0), HarmonicInteraction(κ); N = 1, M, β, cell = Box(Periodic(L); dim = d), seed = 4502,
        initial_extent = 1.5, ensemble = GrandCanonical(μ; capacity),
    )
    moves = (OpenClose(4; sector_weight = 0.3, weight = 4), AdvanceRecede(3), Swap(4), Reshape(4), Displace(1.0))
    r = Replicas(s, moves; count = 8)
    thermalise!(r; steps = 20_000, executor = ThreadedEx())

    # Measure CentroidVirialEnergy alongside CanonicalProjection(s, CentroidVirialEnergy(s)) to verify no aliasing.
    cv = CentroidVirialEnergy(s)
    fe = CanonicalFreeEnergy(s)
    proj_cv = CanonicalProjection(s, cv)
    proj_r2 = CanonicalProjection(s, PairDistance(s))
    measure!(r, (cv, fe, proj_cv, proj_r2); steps = 200_000, every = 5, executor = ThreadedEx())

    P = grand_canonical_weights(Z, β, μ)
    @test agrees(estimate(cv), sum(P .* E))
    for n in 1:capacity
        @test agrees(free_energy(fe, n), F[n + 1])
        @test agrees(chemical_potential(fe, n), F[n + 1] - F[n])
        @test agrees(estimate(proj_cv, n), E[n + 1])
    end
    @test_throws ArgumentError estimate(proj_r2, 0)
    @test_throws ArgumentError estimate(proj_r2, 1)
    @test agrees(estimate(proj_r2, 2), r2_2)
    @test agrees(estimate(proj_r2, 3), r2_3)
end

@testset "Replica pooling, KernelEx equivalence, and state IO round-trip" begin
    β, M, d, μ, L, capacity = 1.0, 6, 1, 0.35, 14.0, 4
    make_sys(seed) = System(
        HarmonicTrap(1.0); N = 1, M, β, cell = Box(Periodic(L); dim = d), seed,
        initial_extent = 1.5, ensemble = GrandCanonical(μ; capacity),
    )
    moves = (OpenClose(3; sector_weight = 0.3, weight = 3), AdvanceRecede(2), Swap(3), Reshape(3), Displace(1.0))

    # Manual pool! of two independent chains
    s1, s2 = make_sys(4511), make_sys(4512)
    m1, m2 = deepcopy(moves), deepcopy(moves)
    thermalise!(s1, m1; steps = 2_000)
    thermalise!(s2, m2; steps = 2_000)
    fe1, fe2 = CanonicalFreeEnergy(s1), CanonicalFreeEnergy(s2)
    pe1, pe2 = CanonicalProjection(s1, ThermodynamicEnergy(s1)), CanonicalProjection(s2, ThermodynamicEnergy(s2))
    pc1, pc2 = CanonicalProjection(s1, CentroidVirialEnergy(s1)), CanonicalProjection(s2, CentroidVirialEnergy(s2))
    measure!(s1, m1, (fe1, pe1, pc1); steps = 4_000, every = 5)
    measure!(s2, m2, (fe2, pe2, pc2); steps = 4_000, every = 5)
    n1, n2 = sample_count(fe1), sample_count(fe2)
    pool!(fe1, fe2)
    pool!(pe1, pe2)
    pool!(pc1, pc2)
    @test sample_count(fe1) == n1 + n2
    @test sample_count(pe1) == n1 + n2
    @test sample_count(pc1) == n1 + n2
    # Duplicate stream / self pooling is refused
    @test_throws ArgumentError pool!(fe1, fe1)
    @test_throws ArgumentError pool!(fe1, fe2)
    @test_throws ArgumentError pool!(pe1, pe2)

    # Mismatched (β, μ) and mismatched wrapped observable kind are refused by pool!
    s_other_mu = System(
        HarmonicTrap(1.0); N = 1, M, β, cell = Box(Periodic(L); dim = d), seed = 4513,
        initial_extent = 1.5, ensemble = GrandCanonical(μ + 0.5; capacity),
    )
    fe_other = CanonicalFreeEnergy(s_other_mu)
    @test_throws ArgumentError pool!(fe1, fe_other)
    pe_virial = CanonicalProjection(s_other_mu, VirialEnergy(s_other_mu))
    @test_throws ArgumentError pool!(pe1, pe_virial)
    pc_win = CanonicalProjection(s_other_mu, CentroidVirialEnergy(s_other_mu; window = 2))
    @test_throws ArgumentError pool!(pc1, pc_win)
    pf_pot = CanonicalProjection(s1, FreeEnergyDerivative(s1; parameter = Parameter.Potential))
    pf_mu = CanonicalProjection(s2, FreeEnergyDerivative(s2; parameter = Parameter.ChemicalPotential))
    @test_throws ArgumentError pool!(pf_pot, pf_mu)

    # SerialEx vs ThreadedEx bit-identical agreement, plus KernelEx(HostLoop()) execution
    s_base = make_sys(4520)
    r_serial = Replicas(s_base, moves; count = 2, executor = SerialEx())
    r_threaded = Replicas(s_base, moves; count = 2, executor = ThreadedEx())
    thermalise!(r_serial; steps = 1_000, executor = SerialEx())
    thermalise!(r_threaded; steps = 1_000, executor = ThreadedEx())
    obs_serial = (CanonicalFreeEnergy(s_base), CanonicalProjection(s_base, ThermodynamicEnergy(s_base)), CanonicalProjection(s_base, CentroidVirialEnergy(s_base)))
    obs_threaded = (CanonicalFreeEnergy(s_base), CanonicalProjection(s_base, ThermodynamicEnergy(s_base)), CanonicalProjection(s_base, CentroidVirialEnergy(s_base)))
    measure!(r_serial, obs_serial; steps = 2_000, every = 5, executor = SerialEx())
    measure!(r_threaded, obs_threaded; steps = 2_000, every = 5, executor = ThreadedEx())
    @test sample_count(obs_serial[1]) == sample_count(obs_threaded[1])
    @test distribution(obs_serial[1]).mean == distribution(obs_threaded[1]).mean
    @test distribution(obs_serial[2]).mean == distribution(obs_threaded[2]).mean
    @test distribution(obs_serial[3]).mean == distribution(obs_threaded[3]).mean

    r_ker = Replicas(s_base, moves; count = 2, executor = KernelEx(HostLoop()))
    thermalise!(r_ker; steps = 1_000, executor = KernelEx(HostLoop()))
    obs_ker = (
        CanonicalFreeEnergy(s_base),
        CanonicalProjection(s_base, ThermodynamicEnergy(s_base)),
        CanonicalProjection(s_base, CentroidVirialEnergy(s_base)),
        CanonicalProjection(s_base, FreeEnergyDerivative(s_base; parameter = Parameter.ChemicalPotential)),
        ParameterDerivative(s_base, ParticleNumber(s_base); parameter = Parameter.ChemicalPotential),
    )
    measure!(r_ker, obs_ker; steps = 2_000, every = 5, executor = KernelEx(HostLoop()))
    @test sample_count(obs_ker[1]) > 0
    @test isapprox(sum(distribution(obs_ker[1]).mean), 1.0; atol = 1.0e-12)
    @test all(isfinite, distribution(obs_ker[2]).mean)
    @test all(isfinite, distribution(obs_ker[3]).mean)
    @test all(isfinite, distribution(obs_ker[4]).mean)
    @test sample_count(obs_ker[5]) == sample_count(obs_ker[1])

    # Multi-rung TemperingBatch μ-ladder: verifies same_batched_observable across differing rung μ
    # and that store_chains! preserves each rung's own μ parameter.
    build_mu(μ_rung, seed) = System(
        HarmonicTrap(1.0); N = 1, M, β, cell = Box(Periodic(L); dim = d), seed,
        initial_extent = 1.5, ensemble = GrandCanonical(μ_rung; capacity),
    )
    tb_mu = TemperingBatch(build_mu, moves, [0.2, 0.7]; ladders = 2, seed = 4525)
    ex_k = KernelEx(HostLoop())
    thermalise!(tb_mu; steps = 2_000, swap_every = 10, executor = ex_k)
    obs_mu = [
        (
            CanonicalFreeEnergy(PathIntegralMonteCarlo.chain(tb_mu, k)),
            CanonicalProjection(PathIntegralMonteCarlo.chain(tb_mu, k), ThermodynamicEnergy(PathIntegralMonteCarlo.chain(tb_mu, k))),
        ) for k in 1:2
    ]
    measure!(tb_mu, obs_mu; steps = 10_000, every = 5, swap_every = 10, executor = ex_k)
    exact_tb = exact_trap_n_resolved(β, M, d, 0.2, capacity)
    for k in 1:2
        fe_k, pe_k = obs_mu[k]
        @test sample_count(fe_k) > 0
        @test isapprox(sum(distribution(fe_k).mean), 1.0; atol = 1.0e-12)
        @test all(isfinite, distribution(pe_k).mean)
        # Each rung must have kept its own μ so both rungs estimate the same canonical F(1).
        @test agrees(free_energy(fe_k, 1; reference = 0), exact_tb.F[2])
    end

    # State IO round-trip (write_state / read_state! / pool_state!)
    buf = IOBuffer()
    write_state(buf, s1, m1, (fe1, pe1, pc1))
    s_rt = make_sys(4511)
    m_rt = deepcopy(moves)
    fe_rt = CanonicalFreeEnergy(s_rt)
    pe_rt = CanonicalProjection(s_rt, ThermodynamicEnergy(s_rt))
    pc_rt = CanonicalProjection(s_rt, CentroidVirialEnergy(s_rt))
    read_state!(seekstart(buf), s_rt, m_rt, (fe_rt, pe_rt, pc_rt))
    @test sample_count(fe_rt) == sample_count(fe1)
    @test distribution(fe_rt).mean == distribution(fe1).mean
    @test free_energy(fe_rt).mean == free_energy(fe1).mean
    @test chemical_potential(fe_rt).mean == chemical_potential(fe1).mean
    @test distribution(pe_rt).mean == distribution(pe1).mean
    @test distribution(pc_rt).mean == distribution(pc1).mean

    fe_pool = CanonicalFreeEnergy(s_rt)
    pe_pool = CanonicalProjection(s_rt, ThermodynamicEnergy(s_rt))
    pc_pool = CanonicalProjection(s_rt, CentroidVirialEnergy(s_rt))
    pool_state!((fe_pool, pe_pool, pc_pool), seekstart(buf))
    @test sample_count(fe_pool) == sample_count(fe1)
    @test distribution(fe_pool).mean == distribution(fe1).mean
    @test distribution(pe_pool).mean == distribution(pe1).mean
end

@testset "Boundary refusals and zero allocations in observe!" begin
    can = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 1), seed = 1)
    gc = System(HarmonicTrap(1.0); N = 1, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 1), seed = 2, ensemble = GrandCanonical(0.35; capacity = 4))
    gc_mu2 = System(HarmonicTrap(1.0); N = 1, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 1), seed = 3, ensemble = GrandCanonical(0.9; capacity = 4))
    gc_cap = System(HarmonicTrap(1.0); N = 1, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 1), seed = 4, ensemble = GrandCanonical(0.35; capacity = 6))

    # Canonical ensemble refusal
    @test_throws ArgumentError CanonicalFreeEnergy(can)
    @test_throws ArgumentError CanonicalProjection(can, ThermodynamicEnergy(can))
    @test_throws ArgumentError CanonicalProjection(can, PermutationCycles(can))

    # Unsupported wrapped observables
    @test_throws ArgumentError CanonicalProjection(gc, Density(gc; nbins = 8))
    @test_throws ArgumentError CanonicalProjection(gc, Compressibility(gc))

    # Mismatched μ or capacity in measure!
    fe = CanonicalFreeEnergy(gc)
    pe = CanonicalProjection(gc, ThermodynamicEnergy(gc))
    @test_throws ArgumentError measure!(gc_mu2, (Displace(0.5),), (fe,); steps = 10, every = 1)
    @test_throws ArgumentError measure!(gc_cap, (Displace(0.5),), (fe,); steps = 10, every = 1)
    @test_throws ArgumentError measure!(gc_cap, (Displace(0.5),), (pe,); steps = 10, every = 1)

    # Insufficient blocks, out-of-range N, and unvisited N refusals
    @test_throws ArgumentError free_energy(fe)
    @test_throws ArgumentError free_energy(fe, 1)
    @test_throws ArgumentError chemical_potential(fe)
    @test_throws ArgumentError chemical_potential(fe, 1)
    @test_throws ArgumentError estimate(pe, 1)

    # Populate only N = 1 (without OpenClose): N = 1 is visited, N = 0 and N = 2 are not
    measure!(gc, (Displace(0.5),), (fe, pe); steps = 20, every = 1)
    @test_throws ArgumentError free_energy(fe, -1)
    @test_throws ArgumentError free_energy(fe, 5)
    @test_throws ArgumentError free_energy(fe, 1; reference = 0)  # N = 0 unvisited
    @test_throws ArgumentError chemical_potential(fe, 0)
    @test_throws ArgumentError chemical_potential(fe, 5)
    @test_throws ArgumentError chemical_potential(fe)             # no adjacent pair supported
    @test_throws ArgumentError estimate(pe, -1)
    @test_throws ArgumentError estimate(pe, 5)
    @test_throws ArgumentError estimate(pe, 2)                    # N = 2 unvisited
    @test free_energy(fe, 1; reference = 1).mean == 0.0
    @test isfinite(estimate(pe, 1).mean)

    # Zero allocations in observe! after warm-up
    obs = (
        CanonicalFreeEnergy(gc),
        CanonicalProjection(gc, ThermodynamicEnergy(gc)),
        CanonicalProjection(gc, PermutationCycles(gc)),
        CanonicalProjection(gc, CentroidVirialEnergy(gc)),
    )
    for o in obs
        observe!(o, gc)
        @test (@allocated observe!(o, gc)) == 0
    end
end

@testset "GPU isbits adaptation of batched CanonicalFreeEnergy and CanonicalProjection" begin
    s_trap = System(
        HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 2), seed = 4530,
        initial_extent = 1.5, ensemble = GrandCanonical(0.5; capacity = 4),
    )
    s_free = System(
        NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 4531,
        ensemble = GrandCanonical(0.5; capacity = 4),
    )
    for o in (
            CanonicalFreeEnergy(s_trap),
            CanonicalProjection(s_trap, ThermodynamicEnergy(s_trap)),
            CanonicalProjection(s_trap, VirialEnergy(s_trap)),
            CanonicalProjection(s_trap, CentroidVirialEnergy(s_trap)),
            CanonicalProjection(s_trap, ParticleNumber(s_trap)),
            CanonicalProjection(s_trap, PairDistance(s_trap)),
            CanonicalProjection(s_trap, PermutationCycles(s_trap)),
            CanonicalProjection(s_trap, WindingNumber(s_trap)),
            CanonicalProjection(s_trap, RotationalSuperfluidFraction(s_trap)),
            CanonicalProjection(s_trap, FreeEnergyDerivative(s_trap; parameter = Parameter.ChemicalPotential)),
            ParameterDerivative(s_trap, ParticleNumber(s_trap); parameter = Parameter.ChemicalPotential),
        )
        adapted = Adapt.adapt(MockGPUAdaptor(), batched(o, ChainLast(), 2))
        @test isbitstype(typeof(adapted))
    end
    adapted_global = Adapt.adapt(MockGPUAdaptor(), batched(CanonicalProjection(s_free, WindingSuperfluidFraction(s_free)), ChainLast(), 2))
    adapted_local = Adapt.adapt(MockGPUAdaptor(), batched(CanonicalProjection(s_free, WindingSuperfluidFraction(s_free, Cells(4))), ChainLast(), 2))
    adapted_pd_local = Adapt.adapt(
        MockGPUAdaptor(),
        batched(ParameterDerivative(s_free, WindingSuperfluidFraction(s_free, Cells(4)); parameter = Parameter.ChemicalPotential), ChainLast(), 2),
    )
    @test isbitstype(typeof(adapted_global))
    @test isbitstype(typeof(adapted_local))
    @test isbitstype(typeof(adapted_pd_local))
    # Stateless wrapped tokens strip LocalWinding and unused histograms on the device.
    @test typeof(adapted_local) === typeof(adapted_global)

    # End-to-end KernelEx(HostLoop()) run with wrapped LocalWinding observable
    moves_free = worm_moves(s_free)
    r_free = Replicas(s_free, moves_free; count = 2, executor = KernelEx(HostLoop()))
    thermalise!(r_free; steps = 200, executor = KernelEx(HostLoop()))
    o_free = (
        CanonicalProjection(s_free, WindingSuperfluidFraction(s_free, Cells(4))),
        ParameterDerivative(s_free, WindingSuperfluidFraction(s_free, Cells(4)); parameter = Parameter.ChemicalPotential),
    )
    measure!(r_free, o_free; steps = 400, every = 5, executor = KernelEx(HostLoop()))
    @test sample_count(o_free[1]) > 0
    @test sample_count(o_free[2]) == sample_count(o_free[1])
end

struct StatefulScratchRadius
    scratch::Vector{Float64}
end
StatefulScratchRadius() = StatefulScratchRadius(zeros(1))
PathIntegralMonteCarlo.has_observable_sample(::StatefulScratchRadius) = true
function PathIntegralMonteCarlo.observable_sample(o::StatefulScratchRadius, s::System)
    n = nparticles(s)
    r = positions(s)
    acc = 0.0
    for p in 1:n, j in 1:nslices(s), a in axes(r, 1)
        acc += r[a, j, p]^2
    end
    o.scratch[1] = acc / nslices(s)
    return (o.scratch[1], 1.0)
end

@testset "Stateful user-defined observable isolation under ThreadedEx replicas" begin
    s = System(
        HarmonicTrap(1.0); N = 1, M = 6, β = 1.0, cell = Box(Periodic(14.0); dim = 1), seed = 4550,
        initial_extent = 1.5, ensemble = GrandCanonical(0.35; capacity = 4),
    )
    moves = (OpenClose(3; sector_weight = 0.3, weight = 3), AdvanceRecede(2), Swap(3), Reshape(3), Displace(1.0))
    r_serial = Replicas(s, moves; count = 4, executor = SerialEx())
    r_threaded = Replicas(s, moves; count = 4, executor = ThreadedEx())
    thermalise!(r_serial; steps = 500, executor = SerialEx())
    thermalise!(r_threaded; steps = 500, executor = ThreadedEx())
    user_obs = StatefulScratchRadius()
    p_serial = CanonicalProjection(s, user_obs)
    p_threaded = CanonicalProjection(s, user_obs)
    measure!(r_serial, (p_serial,); steps = 2_000, every = 5, executor = SerialEx())
    measure!(r_threaded, (p_threaded,); steps = 2_000, every = 5, executor = ThreadedEx())
    @test user_obs.scratch[1] == 0.0
    @test distribution(p_serial).mean == distribution(p_threaded).mean
end

@testset "Single-chain floating-point denominator support refusal across R >= 4 pooled chains" begin
    # Chain 2 alone visits N = 2 for hundreds of samples with non-dyadic floating-point denominators,
    # while chains 1, 3, 4 remain at N = 1. Tree-merged block totals and sequential per-chain sums
    # can differ by O(ULP), which must NOT pass jackknife_denom_supported as a second active chain.
    for (build_sys, build_obs) in (
            (
                (N, seed) -> System(
                    HarmonicTrap(1.0); N, M = 6, β = 0.7, cell = Box(Periodic(18.0); dim = 2), λ = 0.3, seed,
                    initial_extent = 1.0, ensemble = GrandCanonical(0.2; capacity = 3),
                ),
                s -> CanonicalProjection(s, RotationalSuperfluidFraction(s)),
            ),
            (
                (N, seed) -> System(
                    NoPotential(); N, M = 6, β = 0.7, cell = Box(Periodic(6.0); dim = 2), λ = 0.3, seed,
                    ensemble = GrandCanonical(0.2; capacity = 3),
                ),
                s -> CanonicalProjection(s, WindingSuperfluidFraction(s)),
            ),
        )
        chains = map((1, 2, 1, 1), 4541:4544) do N, seed
            s = build_sys(N, seed)
            o = build_obs(s)
            measure!(s, (Displace(0.3),), (o,); steps = 300, every = 1)
            o
        end
        pooled = chains[1]
        for c in 2:4
            pool!(pooled, chains[c])
        end
        @test isfinite(estimate(pooled, 1).mean)
        @test_throws ArgumentError estimate(pooled, 2)
    end
end
