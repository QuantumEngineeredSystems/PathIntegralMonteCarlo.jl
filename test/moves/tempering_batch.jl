# compile-bound
# Batched non-reversible parallel tempering (DEO, ADR 0092) on HostLoop: exact finite-M
# energies at every temperature of a 4-temperature ladder, positive swap rates and round trips,
# configuration invariants across Primitive, TakahashiImada, and CellList systems, and boundary
# ArgumentError checks. (KernelAbstractions.CPU() backend parity is in test/gpu/tempering.jl.)
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: AbstractMove, ChainFirst, HostLoop, adapt_ladder!, chain, nchains, check_invariants, BinningAccumulator
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "effective_interaction.jl"))

@testset "4-temperature harmonic-pair ladder matches exact finite-M energies" begin
    M = 10
    κ = 2.0
    betas = [0.6, 0.9, 1.3, 1.8]
    L = 16
    s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 41, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(5), Permute(5))
    ex = KernelEx(HostLoop(); layout = ChainFirst())
    tb = TemperingBatch(s, moves, betas; ladders = L)
    @test length(tb) == L * length(betas)
    @test nchains(tb) == L * length(betas)

    thermalise!(tb; steps = 5_000, swap_every = 20, executor = ex)
    obs = [(ThermodynamicEnergy(s), VirialEnergy(s)) for _ in eachindex(betas)]
    measure!(tb, obs; steps = 20_000, every = 10, swap_every = 20, executor = ex)

    rates = swap_rates(tb)
    @test length(rates) == length(betas) - 1
    @test all(r -> 0.05 < r < 1.0, rates)
    @test round_trips(tb) > 0

    for (k, β) in enumerate(betas)
        exact = exact_energy_2(β, M, 2; κ, bosons = true)
        e_th = estimate(obs[k][1])
        e_vi = estimate(obs[k][2])
        @test sample_count(obs[k][1]) == L * 2_000
        @test abs(e_th.mean - exact) < 4 * max(e_th.error, replica_error(obs[k][1]))
        @test abs(e_vi.mean - exact) < 4 * max(e_vi.error, replica_error(obs[k][2]))
    end

    for c in 1:nchains(tb)
        @test check_invariants(chain(tb, c))
    end
end

@testset "TakahashiImada invariants (coupled and uncoupled forces)" begin
    betas = [0.8, 1.2, 1.6]
    ex = KernelEx(HostLoop(); layout = ChainFirst())
    for U in (NoInteraction(), HarmonicInteraction(0.5))
        s = System(HarmonicTrap(1.0), U; N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 43, initial_extent = 2.0)
        moves = canonical_moves(s)
        tb = TemperingBatch(s, moves, betas; ladders = 2)
        thermalise!(tb; steps = 200, swap_every = 10, executor = ex)
        obs = [(ThermodynamicEnergy(s),) for _ in eachindex(betas)]
        measure!(tb, obs; steps = 200, every = 10, swap_every = 10, executor = ex)
        for c in 1:nchains(tb)
            @test check_invariants(chain(tb, c))
        end
    end
end

# An observable of the user's own that holds the inverse temperature it is made for: a chain measures the copy made from
# the observable of its own temperature.
struct BetaOffset{A}
    β::Float64
    acc::A
end
PathIntegralMonteCarlo.observe!(o::BetaOffset, s::System) = (push!(o.acc, o.β - nslices(s) * timestep(s)); nothing)
PathIntegralMonteCarlo.estimate(o::BetaOffset) = estimate(o.acc)
PathIntegralMonteCarlo.sample_count(o::BetaOffset) = length(o.acc)
struct NoObservation end

@testset "an observable of the user's own at each temperature" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 44, initial_extent = 2.0)
    ex = KernelEx(HostLoop())
    tb = TemperingBatch(s, canonical_moves(s), [1.0, 2.0]; ladders = 2)
    thermalise!(tb; steps = 100, executor = ex)
    obs = [(BetaOffset(β, BinningAccumulator()),) for β in (1.0, 2.0)]
    measure!(tb, obs; steps = 100, every = 5, executor = ex)
    for k in 1:2
        @test sample_count(obs[k][1]) == 2 * 20
        @test estimate(obs[k][1]).mean == 0
    end
    @test_throws ArgumentError measure!(tb, [(NoObservation(),), (NoObservation(),)]; steps = 10, executor = ex)
end

@testset "DensityITCF at each temperature is what SerialEx observes on its rung" begin
    # the kernel observable of a batch takes its setup from the first temperature; its samples do not read the time
    # step, which the observable of each temperature applies when it is read. The configurations stay fixed (a
    # displacement too small to change a coordinate, no swap), so SerialEx observes the same ones on each rung.
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 44, initial_extent = 2.0)
    frozen = (Displace(1.0e-300),)
    tb = TemperingBatch(s, frozen, [1.0, 2.0])
    obs = [(DensityITCF(chain(tb, k); nmax = 1),) for k in 1:2]
    measure!(tb, obs; steps = 4, every = 2, swap_every = 1000, executor = KernelEx(HostLoop()))
    for k in 1:2
        h = DensityITCF(chain(tb, k); nmax = 1)
        measure!(chain(tb, k), frozen, (h,); steps = 2, every = 1)
        a, b = distribution(only(obs[k])), distribution(h)
        @test sample_count(only(obs[k])) == sample_count(h) == 2
        @test a.axis[2] == b.axis[2] == range(0.0; step = k / 8, length = 5) && isapprox(a.mean, b.mean; rtol = 1.0e-12)
    end
end

struct NonBatchableMove <: AbstractMove
    weight::Float64
end

@testset "boundary ArgumentError checks" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 44, initial_extent = 2.0)
    moves = canonical_moves(s)
    ex = KernelEx(HostLoop())

    # fewer than 2 temperatures
    @test_throws ArgumentError TemperingBatch(s, moves, Float64[])
    @test_throws ArgumentError TemperingBatch(s, moves, [1.0])
    # non-positive or non-finite betas
    @test_throws ArgumentError TemperingBatch(s, moves, [0.0, 1.0])
    @test_throws ArgumentError TemperingBatch(s, moves, [-0.5, 1.0])
    @test_throws ArgumentError TemperingBatch(s, moves, [1.0, Inf])
    # ladders < 1
    @test_throws ArgumentError TemperingBatch(s, moves, [0.5, 1.0]; ladders = 0)
    @test_throws ArgumentError TemperingBatch(s, moves, [0.5, 1.0]; ladders = -2)
    # grand-canonical system without OpenClose in moves
    g = System(HarmonicTrap(1.0); N = 1, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(0.0; capacity = 3), seed = 45)
    @test_throws ArgumentError TemperingBatch(g, (Displace(1.0),), [0.5, 1.0])
    # non-batchable move
    @test_throws ArgumentError TemperingBatch(s, (NonBatchableMove(1.0),), [0.5, 1.0])
    # tabulated propagator tied to a single τ in template form (use rung constructor instead)
    sc = System(NoPotential(), ContactInteraction(0.5; rmax = 1.0, ngrid = 16); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 46)
    @test_throws ArgumentError TemperingBatch(sc, canonical_moves(sc), [0.8, 1.2])

    # rung-constructor boundary checks
    good_build(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    @test_throws ArgumentError TemperingBatch(good_build, moves, [1.0]; seed = 1)
    @test_throws ArgumentError TemperingBatch(good_build, moves, [1.0, 2.0, 1.5]; seed = 1)
    @test_throws ArgumentError TemperingBatch(good_build, moves, [1.0, NaN]; seed = 1)
    @test_throws ArgumentError TemperingBatch(good_build, moves, [0.8, 1.2]; ladders = 0, seed = 1)
    @test_throws ArgumentError TemperingBatch(good_build, (NonBatchableMove(1.0),), [0.8, 1.2]; seed = 1)
    @test_throws ArgumentError TemperingBatch((x, seed) -> 1.0, moves, [0.8, 1.2]; seed = 1)
    # mismatched types across rungs
    mixed_build(x, seed) = x < 1.0 ? good_build(x, seed) : System(NoPotential(), HarmonicInteraction(1.0); N = 2, M = 8, β = x, cell = Box(Periodic(16.0); dim = 2), seed)
    @test_throws ArgumentError TemperingBatch(mixed_build, moves, [0.8, 1.2]; seed = 1)
    # mismatched dim, M, L, λ, capacity, cache_pairs
    @test_throws ArgumentError TemperingBatch((x, seed) -> System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = x < 1.0 ? 1 : 2), seed), moves, [0.5, 1.5]; seed = 1)
    @test_throws ArgumentError TemperingBatch((x, seed) -> System(HarmonicTrap(1.0); N = 2, M = x < 1.0 ? 6 : 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed), moves, [0.5, 1.5]; seed = 1)
    @test_throws ArgumentError TemperingBatch((x, seed) -> System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(x < 1.0 ? 12.0 : 16.0); dim = 2), seed), moves, [0.5, 1.5]; seed = 1)
    @test_throws ArgumentError TemperingBatch((x, seed) -> System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), λ = x < 1.0 ? 0.5 : 1.0, seed), moves, [0.5, 1.5]; seed = 1)
    @test_throws ArgumentError TemperingBatch((x, seed) -> System(HarmonicTrap(1.0); N = x < 1.0 ? 2 : 3, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed), moves, [0.5, 1.5]; seed = 1)
    @test_throws ArgumentError TemperingBatch((x, seed) -> System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), cache_pairs = x < 1.0, seed), moves, [0.5, 1.5]; seed = 1)
    # mismatched table array sizes across rungs
    @test_throws ArgumentError TemperingBatch(
        (x, seed) -> System(NoPotential(), ContactInteraction(0.5; rmax = 1.0, ngrid = x < 1.0 ? 8 : 12); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed),
        canonical_moves(sc), [0.5, 1.5]; seed = 1,
    )

    # invalid thermalise! / measure! arguments and unsupported executors
    tb = TemperingBatch(s, moves, [0.8, 1.2]; ladders = 2)
    @test_throws ArgumentError thermalise!(tb; steps = -1, executor = ex)
    @test_throws ArgumentError thermalise!(tb; steps = 10, swap_every = 0, executor = ex)
    for bad_ex in (SerialEx(), ThreadedEx(), KernelEx(HostLoop(), identity, [1, 2]), KernelEx(Val(:fake_backend)))
        @test_throws ArgumentError thermalise!(tb; steps = 10, executor = bad_ex)
        @test_throws ArgumentError measure!(tb, [(ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)]; steps = 10, executor = bad_ex)
        @test_throws ArgumentError measure!(tb, [(E = ThermodynamicEnergy(s),), (E = ThermodynamicEnergy(s),)]; steps = 10, executor = bad_ex)
    end
    @test_throws ArgumentError measure!(tb, [(ThermodynamicEnergy(s),)]; steps = 10, executor = ex)
    @test_throws ArgumentError measure!(tb, [(ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)]; steps = 10, every = 0, executor = ex)
    @test_throws ArgumentError measure!(tb, [(ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)]; steps = 10, swap_every = 0, executor = ex)
end

@testset "CellList invariants preserved after swaps" begin
    s = System(NoPotential(), HardRodInteraction(0.1); N = 8, M = 4, β = 0.5, cell = Box(Periodic(16.0); dim = 1), seed = 48)
    moves = (Displace(0.5), Reshape(2))
    ex = KernelEx(HostLoop())
    tb = TemperingBatch(s, moves, [0.4, 0.6, 0.9]; ladders = 2)
    thermalise!(tb; steps = 200, swap_every = 10, executor = ex)
    for c in 1:nchains(tb)
        @test check_invariants(chain(tb, c))
    end
    @test all(>(0.0), swap_rates(tb))
end

# Under Chin a swap of β between two chains changes τ, and with it the parity-dependent
# potential term of every slice, so each rung is compared with the exact Chin energy
# (docs/derivations.md §23), which lies 0.02 to 0.13 above the primitive one on this ladder.
@testset "Chin action ladder matches exact finite-M energies" begin
    M, κ, α = 6, 2.0, 0.3
    betas = [0.6, 0.9, 1.3, 1.8]
    L = 16
    s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α), seed = 49, initial_extent = 2.0)
    ex = KernelEx(HostLoop())
    tb = TemperingBatch(s, canonical_moves(s), betas; ladders = L)
    thermalise!(tb; steps = 5_000, swap_every = 10, executor = ex)
    obs = [(ThermodynamicEnergy(s), VirialEnergy(s)) for _ in eachindex(betas)]
    measure!(tb, obs; steps = 20_000, every = 10, swap_every = 10, executor = ex)
    @test all(r -> 0.05 < r < 1.0, swap_rates(tb))
    @test round_trips(tb) > 0
    for (k, β) in enumerate(betas)
        exact = chin_energy_2(β, M, 2, α; κ, bosons = true)
        e_th, e_vi = estimate(obs[k][1]), estimate(obs[k][2])
        @info "TemperingBatch Chin, β = $β" exact e_th e_vi
        @test abs(e_th.mean - exact) < 4 * max(e_th.error, replica_error(obs[k][1]))
        @test abs(e_vi.mean - exact) < 4 * max(e_vi.error, replica_error(obs[k][2]))
    end
    for c in 1:nchains(tb)
        @test check_invariants(chain(tb, c))
    end
end

# An interaction that depends on the time step it is prepared for: a table of several time steps and a system built for
# every rung give each rung its own, and a ladder in β of one system refuses what it cannot tell from a shared one.
@testset "each rung holds the interaction of its time step" begin
    betas, ex = [0.5, 1.0], KernelEx(HostLoop())
    moves = (Displace(0.5), Reshape(3))
    table = PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.6, ngrid = 8, nangle = 4, nsquare = 4, tau_factors = (1.0, 2.0))
    build(β, seed) = System(HarmonicTrap(1.0), EffectiveAnisotropic(1.0, 1.0); N = 3, M = 6, β, cell = Box(Periodic(16.0); dim = 3), seed)
    of_tables = System(NoPotential(), table; N = 3, M = 6, β = 0.5, cell = Box(Periodic(8.0); dim = 3), seed = 54)
    for tb in (TemperingBatch(of_tables, moves, betas), TemperingBatch(build, moves, betas; seed = 55))
        thermalise!(tb; steps = 60, swap_every = 20, executor = ex)
        @test all(c -> check_invariants(chain(tb, c)), 1:nchains(tb))
    end
    @test_throws "build each rung" TemperingBatch(build(0.5, 56), moves, betas)
end

# General-coordinate TemperingBatch (ADR 0156, #376): one coordinate family of each kind
# compared against host Tempering (SerialEx) and exact finite-M values where available.
@testset "β ladder with per-τ prepared ContactInteraction" begin
    M, dim = 6, 2
    betas = [0.6, 1.0, 1.5]
    build_contact(β, seed) = System(
        NoPotential(), ContactInteraction(1.0; rmax = 3.0, ngrid = 16);
        N = 2, M, β, cell = Box(Periodic(8.0); dim), seed,
    )
    moves = canonical_moves(build_contact(1.0, Int128(1)))
    ex = KernelEx(HostLoop())

    tb = TemperingBatch(build_contact, moves, betas; ladders = 4, seed = 51)
    thermalise!(tb; steps = 2_000, swap_every = 20, executor = ex)
    obs_b = [
        (; E = ThermodynamicEnergy(chain(tb, k)), C = SpecificHeat(chain(tb, k)), P = Pressure(chain(tb, k)))
            for k in eachindex(betas)
    ]
    measure!(tb, obs_b; steps = 5_000, every = 10, swap_every = 20, executor = ex)

    t = Tempering(build_contact, moves, betas; seed = 52)
    thermalise!(t; steps = 3_000, swap_every = 20, executor = SerialEx())
    obs_h = [
        (; E = ThermodynamicEnergy(t[k]), C = SpecificHeat(t[k]), P = Pressure(t[k]))
            for k in eachindex(betas)
    ]
    measure!(t, obs_h; steps = 8_000, every = 10, swap_every = 20, executor = SerialEx())

    @test all(>(0.05), swap_rates(tb))
    @test round_trips(tb) > 0
    for k in eachindex(betas)
        for (ob, oh) in zip(obs_b[k], obs_h[k])
            eb, eh = estimate(ob), estimate(oh)
            σ = hypot(max(eb.error, replica_error(ob)), eh.error)
            @test abs(eb.mean - eh.mean) < 4 * σ
        end
    end
    @test all(c -> check_invariants(chain(tb, c)), 1:nchains(tb))
end

@testset "Interaction-strength ladder: HarmonicInteraction" begin
    β, M, dim = 1.0, 8, 2
    κs = [0.0, 1.0, 2.5]
    build_k(κ, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim), seed, initial_extent = 2.0)
    moves = canonical_moves(build_k(1.0, Int128(1)))
    ex = KernelEx(HostLoop())

    tb = TemperingBatch(build_k, moves, κs; ladders = 4, seed = 61)
    thermalise!(tb; steps = 1_500, swap_every = 20, executor = ex)
    obs_b = [(ThermodynamicEnergy(chain(tb, k)),) for k in eachindex(κs)]
    measure!(tb, obs_b; steps = 5_000, every = 10, swap_every = 20, executor = ex)

    t = Tempering(build_k, moves, κs; seed = 62)
    thermalise!(t; steps = 2_500, swap_every = 20, executor = SerialEx())
    obs_h = [(ThermodynamicEnergy(t[k]),) for k in eachindex(κs)]
    measure!(t, obs_h; steps = 8_000, every = 10, swap_every = 20, executor = SerialEx())

    @test all(>(0.1), swap_rates(tb))
    @test round_trips(tb) > 0
    for (k, κ) in enumerate(κs)
        exact = exact_energy_2(β, M, dim; κ, bosons = true)
        eb, eh = estimate(obs_b[k][1]), estimate(obs_h[k][1])
        @test abs(eb.mean - exact) < 4 * max(eb.error, replica_error(obs_b[k][1]))
        @test abs(eb.mean - eh.mean) < 4 * hypot(max(eb.error, replica_error(obs_b[k][1])), eh.error)
    end
    @test all(c -> check_invariants(chain(tb, c)), 1:nchains(tb))
end

@testset "External-potential-depth ladder: OpticalLattice in a trap" begin
    β, M, dim = 1.0, 6, 2
    ex = KernelEx(HostLoop())
    angles = lattice_angles(1)
    depths = [0.0, 2.0, 4.0]
    build_lat(V0, seed) = System(PotentialSum(HarmonicTrap(0.2, 0.0), OpticalLattice(V0, angles; scale = 0.5)), HarmonicInteraction(0.5); N = 2, M, β, cell = Box(Periodic(8.0); dim), seed)
    moves_lat = canonical_moves(build_lat(2.0, Int128(1)))

    tb_l = TemperingBatch(build_lat, moves_lat, depths; ladders = 4, seed = 72)
    thermalise!(tb_l; steps = 1_500, swap_every = 20, executor = ex)
    obs_lb = [(ThermodynamicEnergy(chain(tb_l, i)),) for i in eachindex(depths)]
    measure!(tb_l, obs_lb; steps = 5_000, every = 10, swap_every = 20, executor = ex)

    t_l = Tempering(build_lat, moves_lat, depths; seed = 73)
    thermalise!(t_l; steps = 2_500, swap_every = 20, executor = SerialEx())
    obs_lh = [(ThermodynamicEnergy(t_l[i]),) for i in eachindex(depths)]
    measure!(t_l, obs_lh; steps = 8_000, every = 10, swap_every = 20, executor = SerialEx())

    @test all(>(0.05), swap_rates(tb_l))
    @test round_trips(tb_l) > 0
    for i in eachindex(depths)
        eb, eh = estimate(obs_lb[i][1]), estimate(obs_lh[i][1])
        @test abs(eb.mean - eh.mean) < 4 * hypot(max(eb.error, replica_error(obs_lb[i][1])), eh.error)
    end
    @test all(c -> check_invariants(chain(tb_l, c)), 1:nchains(tb_l))
end

@testset "Grand-canonical μ ladder matches exact finite-M and host Tempering (Z and G sectors)" begin
    β, M, L, dim, cap = 2.0, 6, 4.0, 2, 6
    μs = [-1.5, -0.7, -0.15]
    build_mu(μ, seed) = System(NoPotential(); N = 2, M, β, cell = Box(Periodic(L); dim), ensemble = GrandCanonical(μ; capacity = cap), seed)
    # Without smoothing the grid that each chain learns keeps the noise of its few counts, a pattern of its own: a rung
    # that read the grid of another would sample the wrong N.
    tail = AdaptiveTail(dim; nbins = 32, floor = 0.3, smoothing = 0.0)
    moves = worm_moves(build_mu(-0.7, Int128(1)); tail)
    ex = KernelEx(HostLoop())

    tb = TemperingBatch(build_mu, moves, μs; ladders = 4, seed = 81)
    thermalise!(tb; steps = 4_000, swap_every = 2, executor = ex)
    obs_b = [
        (; E = ThermodynamicEnergy(chain(tb, i)), N = ParticleNumber(chain(tb, i)), cf = CondensateFraction(chain(tb, i), moves))
            for i in eachindex(μs)
    ]
    measure!(tb, obs_b; steps = 10_000, every = 5, swap_every = 2, executor = ex)

    moves_h = [worm_moves(build_mu(μ, Int128(1)); tail) for μ in μs]
    t = Tempering(build_mu, moves_h, μs; seed = 82)
    thermalise!(t; steps = 5_000, swap_every = 2, executor = SerialEx())
    obs_h = [
        (; E = ThermodynamicEnergy(t[i]), N = ParticleNumber(t[i]), cf = CondensateFraction(t[i], moves_h[i]))
            for i in eachindex(μs)
    ]
    measure!(t, obs_h; steps = 15_000, every = 5, swap_every = 2, executor = SerialEx())

    Z, E_canon = ideal_boson_ladder(
        k -> free_cycle(k, β, L, 0.5).z^dim,
        k -> dim * free_cycle(k, β, L, 0.5).energy,
        cap,
    )
    @test all(>(0.02), swap_rates(tb))
    @test round_trips(tb) > 0
    for (i, μ) in enumerate(μs)
        exact = grand_canonical_moments(Z, E_canon, β, μ; V = L^dim)
        Ξ = sum(exp(β * μ * n) * Z[n + 1] for n in 0:cap)
        exact_cf = sum(exp(β * μ * n) * sum(Z[n - k + 1] for k in 1:n) for n in 1:cap) / (Ξ * exact.N)
        eb, nb, cfb = estimate(obs_b[i].E), estimate(obs_b[i].N), estimate(obs_b[i].cf)
        eh, nh, cfh = estimate(obs_h[i].E), estimate(obs_h[i].N), estimate(obs_h[i].cf)
        @test abs(eb.mean - exact.energy) < 4 * max(eb.error, replica_error(obs_b[i].E))
        @test abs(nb.mean - exact.N) < 4 * max(nb.error, replica_error(obs_b[i].N))
        @test abs(cfb.mean - exact_cf) < 4 * max(cfb.error, replica_error(obs_b[i].cf))
        @test abs(eb.mean - eh.mean) < 4 * hypot(max(eb.error, replica_error(obs_b[i].E)), eh.error)
        @test abs(nb.mean - nh.mean) < 4 * hypot(max(nb.error, replica_error(obs_b[i].N)), nh.error)
        @test abs(cfb.mean - cfh.mean) < 4 * hypot(max(cfb.error, replica_error(obs_b[i].cf)), cfh.error)
    end
    @test all(c -> check_invariants(chain(tb, c)), 1:nchains(tb))
end

@testset "Adaptive non-β TemperingBatch and rollback on build failure" begin
    ex = KernelEx(HostLoop())
    β, M, dim = 1.0, 8, 2
    pts = [0.2, 0.3, 3.0, 7.0]
    build_k(k, seed) = System(HarmonicTrap(k), HarmonicInteraction(0.0); N = 2, M, β, cell = Box(Periodic(16.0); dim), seed, initial_extent = 2.0)
    moves = canonical_moves(build_k(1.0, Int128(1)))
    tb = TemperingBatch(build_k, moves, pts; ladders = 4, seed = 91)
    thermalise!(tb; steps = 2_800, swap_every = 10, executor = ex, adapt = 2)
    adapted = ladder_points(tb)
    @test adapted[[1, end]] == pts[[1, end]]
    @test issorted(adapted) && adapted != pts
    @test all(c -> check_invariants(chain(tb, c)), 1:nchains(tb))
    obs = [(ThermodynamicEnergy(chain(tb, k)),) for k in eachindex(pts)]
    measure!(tb, obs; steps = 4_000, every = 10, swap_every = 10, executor = ex)
    @test ladder_points(tb) == adapted
    for (i, k) in enumerate(adapted)
        τ, ω = β / M, sqrt(k)
        _, E_canon = ideal_boson_ladder(
            m -> exp(dim * mode_lnz(periodic(m * M), τ, ω)),
            m -> dim * m * mode_energy(periodic(m * M), τ, ω, m * M),
            2,
        )
        eb = estimate(obs[i][1])
        @test abs(eb.mean - E_canon[3]) < 4 * max(eb.error, replica_error(obs[i][1]))
    end
    @test_throws ArgumentError adapt_ladder!(tb)
    @test_throws ArgumentError thermalise!(tb; steps = 2_800, swap_every = 10, executor = ex, adapt = 1)

    # adapt_ladder! rolls back cleanly when build returns a wrong type on an interior rung
    calls, fail_at = Ref(0), Ref(0)
    flaky(k, seed) = (calls[] += 1; calls[] == fail_at[] ? System(NoPotential(); N = 2, M, β, cell = Box(Periodic(16.0); dim), seed) : build_k(k, seed))
    tb2 = TemperingBatch(flaky, moves, pts; ladders = 2, seed = 92)
    thermalise!(tb2; steps = 200, swap_every = 10, executor = ex)
    before = [chain(tb2, c) for c in 1:nchains(tb2)]
    fail_at[] = calls[] + 2
    @test_throws ArgumentError adapt_ladder!(tb2)
    @test ladder_points(tb2) == pts
    @test all(chain(tb2, c) === before[c] for c in 1:nchains(tb2))
end
