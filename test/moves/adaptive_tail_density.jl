# Exact finite-M validation, acceptance-rate gain, detailed-balance log_weight check,
# freezing invariance, state I/O, and multi-executor coverage for AdaptiveTail in OpenClose
# (docs/derivations.md §43). Uses only the public API.
using PathIntegralMonteCarlo, Test
using LinearAlgebra: Symmetric, diag, eigen
using PathIntegralMonteCarlo: AbstractPotential, ChainFirst, ChainLast, HostLoop, Solo,
    accept!, check_invariants, is_possible, log_acceptance, log_ratios, log_weight, propose!,
    reject!, replica_moves, tail_density
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "transfer_matrix.jl"))

# Custom user-defined periodic potential (1D asymmetric double-well / two-harmonic lattice)
# to verify AdaptiveTail works for arbitrary user AbstractPotential subtypes.
struct CustomPeriodicWell <: AbstractPotential
    depth::Float64
    period::Float64
end
PathIntegralMonteCarlo.potential(V::CustomPeriodicWell, x::AbstractVector{Float64}) =
    V.depth * (cos(2π * x[1] / V.period) + 0.5 * cos(4π * x[1] / V.period) + 1.5)
PathIntegralMonteCarlo.virial(V::CustomPeriodicWell, x::AbstractVector{Float64}) =
    -V.depth * (2π * x[1] / V.period) * (sin(2π * x[1] / V.period) + sin(4π * x[1] / V.period))
PathIntegralMonteCarlo.periods(V::CustomPeriodicWell) = [V.period]

# Exact finite-M grand-canonical moments of ideal bosons in a 1D periodic potential V from
# the single-particle transfer matrix T on `n` grid points:
#   z_k = Tr(T^(k M)),  ε_k = -k Tr(T^(k M - 1) ∂_τ T) / z_k.
function exact_1d_grand_canonical(V, L, λ, β, M, μ, capacity; n = 80, action = Primitive())
    τ = β / M
    _, T, dT, _ = transfer_operators(x -> bead_terms(action, V, x, τ, λ), L, λ, τ, M; n, dim = 1)
    F = eigen(Symmetric(T))
    vals = F.values
    dT_diag = diag(F.vectors' * dT * F.vectors)
    z(k) = sum(v^(k * M) for v in vals)
    ε(k) = -k * sum(vals[a]^(k * M - 1) * dT_diag[a] for a in eachindex(vals)) / z(k)
    Z, E = ideal_boson_ladder(z, ε, capacity)
    return grand_canonical_moments(Z, E, β, μ; V = L)
end

# The same in a rectangular cell of `sides` for a potential Σ_a V_a(x_a): z_k and ε_k are the product and the sum of
# those of the axes.
function exact_separable_grand_canonical(potentials, sides, λ, β, M, μ, capacity; n = 80)
    τ = β / M
    axes = map(potentials, sides) do V, L
        _, T, dT, _ = transfer_operators(x -> bead_terms(Primitive(), V, x, τ, λ), L, λ, τ, M; n, dim = 1)
        F = eigen(Symmetric(T))
        (F.values, diag(F.vectors' * dT * F.vectors))
    end
    z(vals, k) = sum(v -> v^(k * M), vals)
    ε(vals, slopes, k) = -k * sum(vals .^ (k * M - 1) .* slopes) / z(vals, k)
    Z, E = ideal_boson_ladder(k -> prod(z(vals, k) for (vals, _) in axes), k -> sum(ε(vals, slopes, k) for (vals, slopes) in axes), capacity)
    return grand_canonical_moments(Z, E, β, μ; V = prod(sides))
end

@testset "AdaptiveTail construction and boundary validation" begin
    @test_throws ArgumentError AdaptiveTail(0)
    @test_throws ArgumentError AdaptiveTail(4)
    @test_throws ArgumentError AdaptiveTail(1; nbins = 0)
    @test_throws ArgumentError AdaptiveTail(2; nbins = 300)
    @test_throws ArgumentError AdaptiveTail(3; nbins = 50)
    @test_throws ArgumentError AdaptiveTail(1; floor = 0.0)
    @test_throws ArgumentError AdaptiveTail(1; floor = -0.1)
    @test_throws ArgumentError AdaptiveTail(1; floor = 1.1)
    @test_throws ArgumentError AdaptiveTail(1; floor = NaN)
    # a cell probability that the rounding of the cumulative sum would swallow
    @test_throws ArgumentError AdaptiveTail(2; nbins = 256, floor = 1.0e-13)
    @test_throws ArgumentError AdaptiveTail(1; smoothing = -0.1)
    @test_throws ArgumentError AdaptiveTail(1; smoothing = 1.1)
    @test_throws ArgumentError AdaptiveTail(1; smoothing = Inf)

    s1 = System(NoPotential(); N = 1, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 1, ensemble = GrandCanonical(0.0; capacity = 4))
    m_wrong_dim = (OpenClose(3; tail = AdaptiveTail(2; nbins = 8)),)
    @test_throws ArgumentError thermalise!(s1, m_wrong_dim; steps = 10)
    @test_throws ArgumentError measure!(s1, m_wrong_dim, (); steps = 10)
    @test_throws ArgumentError tail_density(m_wrong_dim[1], s1, [0.0])
    # propose! does not check the move against the system: a grid of more axes throws, it does not read past the position
    @test_throws BoundsError for _ in 1:100
        propose!(OpenClose(3; tail = AdaptiveTail(3; nbins = 8)), s1, Solo(s1))
    end
    @test_throws ArgumentError tail_density(OpenClose(3; tail = AdaptiveTail(s1)), s1, [0.0, 0.0])

    # A grid needs a finite cell: an open axis is refused where the moves enter.
    s_mixed = System(HarmonicTrap(1.0); N = 1, M = 6, β = 1.0, cell = Box(Periodic(12.0), Open()), seed = 2, ensemble = GrandCanonical(0.0; capacity = 4))
    m_mixed = (OpenClose(3; tail = AdaptiveTail(s_mixed; nbins = 8)),)
    @test_throws ArgumentError thermalise!(s_mixed, m_mixed; steps = 10)
    @test_throws ArgumentError measure!(s_mixed, m_mixed, (); steps = 10)
    @test_throws ArgumentError tail_density(m_mixed[1], s_mixed, [0.0, 0.0])

    # Before thermalisation, AdaptiveTail is exact uniform 1 / volume(cell).
    oc = OpenClose(3; tail = AdaptiveTail(s1; nbins = 16))
    @test tail_density(oc, s1, [-1.5]) ≈ 0.25 atol = 1.0e-14
    @test tail_density(oc, s1, [0.7]) ≈ 0.25 atol = 1.0e-14
end

@testset "Grid normalisation, strict positivity, adaptivity, and freezing invariance" begin
    λ = 1 / π^2
    L = 4.0
    V = StandingWaves([10.0 => [π]])
    s = System(V; N = 2, M = 8, β = 1.5, cell = Box(Periodic(L); dim = 1), λ, seed = 11, ensemble = GrandCanonical(2.1; capacity = 10))
    nbins = 32
    fl = 0.05
    oc = OpenClose(4; weight = 4, tail = AdaptiveTail(s; nbins, floor = fl, smoothing = 0.25))
    moves = (oc, AdvanceRecede(3), Swap(4), Reshape(4), Displace(0.5))
    thermalise!(s, moves; steps = 20_000)

    # Cell centres cover [-L/2, L/2) uniformly with spacing h = L / nbins.
    h = L / nbins
    centres = [-L / 2 + (k - 0.5) * h for k in 1:nbins]
    dens_before = [tail_density(oc, s, [x]) for x in centres]

    # Exact normalisation: sum_k q(x_k) * h == 1.
    @test sum(dens_before) * h ≈ 1.0 atol = 1.0e-12
    # Strict positivity everywhere: q(x) >= floor / volume(cell) > 0.
    @test all(q -> q >= fl / L - 1.0e-15, dens_before)
    # Adaptivity: density at potential minimum (x = 0.5, V = 0) far exceeds density at barrier (x = 0.0, V = 10).
    q_min = tail_density(oc, s, [0.5])
    q_max = tail_density(oc, s, [0.0])
    @test q_min > 3.0 * q_max

    # Freezing: measure! leaves q(x) bit-identical at every grid cell.
    n_obs = ParticleNumber(s)
    measure!(s, moves, (n_obs,); steps = 10_000, every = 10)
    dens_after = [tail_density(oc, s, [x]) for x in centres]
    @test dens_after == dens_before

    # Split thermalise! (400 + 600 steps) is bit-identical to one 1000-step call.
    s_one = System(V; N = 2, M = 8, β = 1.5, cell = Box(Periodic(L); dim = 1), λ, seed = 21, ensemble = GrandCanonical(2.1; capacity = 10))
    s_two = System(V; N = 2, M = 8, β = 1.5, cell = Box(Periodic(L); dim = 1), λ, seed = 21, ensemble = GrandCanonical(2.1; capacity = 10))
    m_one = (OpenClose(4; weight = 4, tail = AdaptiveTail(s_one; nbins = 16)), AdvanceRecede(3), Reshape(4), Displace(0.5))
    m_two = (OpenClose(4; weight = 4, tail = AdaptiveTail(s_two; nbins = 16)), AdvanceRecede(3), Reshape(4), Displace(0.5))
    thermalise!(s_one, m_one; steps = 1_000)
    thermalise!(s_two, m_two; steps = 400)
    thermalise!(s_two, m_two; steps = 600)
    @test positions(s_one) == positions(s_two)
    @test [tail_density(m_one[1], s_one, [x]) for x in centres] == [tail_density(m_two[1], s_two, [x]) for x in centres]
end

@testset "Exact detailed-balance log_weight ratio across potentials and actions" begin
    λ = 1 / π^2
    cases = (
        ("NoPotential 1D", System(NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 31, ensemble = GrandCanonical(0.0; capacity = 6)), 16),
        ("HarmonicTrap 2D", System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 32, ensemble = GrandCanonical(0.5; capacity = 6)), 8),
        ("StandingWaves 1D", System(StandingWaves([10.0 => [π]]); N = 2, M = 8, β = 1.5, cell = Box(Periodic(4.0); dim = 1), λ, seed = 33, ensemble = GrandCanonical(2.1; capacity = 8)), 32),
        ("StandingWaves 1D Chin", System(StandingWaves([6.0 => [π]]); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 1), λ, action = Chin(; α = 0.3), seed = 34, ensemble = GrandCanonical(1.5; capacity = 6)), 16),
        ("OpticalLattice 2D", System(OpticalLattice(8.0, lattice_angles(1); scale = 0.5); N = 2, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 2), seed = 35, ensemble = GrandCanonical(1.0; capacity = 6)), 12),
        ("CustomPeriodicWell 1D", System(CustomPeriodicWell(4.0, 2.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(4.0); dim = 1), seed = 36, ensemble = GrandCanonical(2.0; capacity = 6)), 16),
    )
    for (label, s, nbins) in cases
        oc = OpenClose(3; sector_weight = 0.5, weight = 4, tail = AdaptiveTail(s; nbins, floor = 0.05, smoothing = 0.25))
        mix = (oc, AdvanceRecede(2), Swap(2), Reshape(3), Displace(0.5))
        thermalise!(s, mix; steps = 6_000)
        w = sector_weight(oc)
        checked = 0
        for target in (Sector.Z, Sector.G)
            for _ in 1:40
                measure!(s, mix, (); steps = 5)
                to_sector!(s, mix, target)
                s_copy = deepcopy(s)
                plan = propose!(oc, s_copy, Solo(s_copy))
                is_possible(plan) || continue
                ratios = log_ratios(oc, s_copy, plan)
                @test ratios.target + ratios.proposal ≈ log_acceptance(plan) atol = 1.0e-10
                if isfinite(ratios.target)
                    lw0 = log_weight(s_copy; sector_weight = w)
                    accept!(oc, s_copy, plan)
                    lw1 = log_weight(s_copy; sector_weight = w)
                    @test ratios.target ≈ lw1 - lw0 atol = 1.0e-9 * max(1.0, abs(lw0)) rtol = 1.0e-9
                    @test check_invariants(s_copy)
                    checked += 1
                else
                    reject!(oc, s_copy, plan)
                end
            end
        end
        @test checked >= 30
    end
end

# Measure the mean Insert acceptance probability E[min(1, exp(log_acceptance))] in Sector.Z
# using only the public move protocol (Insert is identified by nparticles increasing by 1).
function mean_insert_acceptance(oc, s, mix; nsamples = 3_000)
    total, count = 0.0, 0
    for _ in 1:(4 * nsamples)
        measure!(s, mix, (); steps = 5)
        to_sector!(s, mix, Sector.Z)
        n0 = nparticles(s)
        s_copy = deepcopy(s)
        plan = propose!(oc, s_copy, Solo(s_copy))
        is_possible(plan) || continue
        la = log_acceptance(plan)
        accept!(oc, s_copy, plan)
        if nparticles(s_copy) == n0 + 1
            total += min(1.0, exp(la))
            count += 1
            count == nsamples && break
        end
    end
    return total / count
end

@testset "Exact finite-M grand-canonical 1D standing-wave optical lattice" begin
    # Two-period standing-wave optical lattice V(x) = 16 cos^2(π x / 4) on L = 8:
    # deep minima at x = ±2 (V = 0) separated by wide barriers of height β V_0 = 24 at x = 0, ±4.
    λ = 0.5
    L = 8.0
    β = 1.5
    M = 8
    capacity = 10
    V = StandingWaves([16.0 => [π / 4]])
    μ = 1.6
    exact = exact_1d_grand_canonical(V, L, λ, β, M, μ, capacity; n = 80)

    # OpenClose dominates the chain, 20 of 24 attempts, with AdaptiveTail learned during thermalisation.
    s_adapt = System(V; N = 2, M, β, cell = Box(Periodic(L); dim = 1), λ, seed = 101, ensemble = GrandCanonical(μ; capacity))
    oc_adapt = OpenClose(M ÷ 2; weight = 20, tail = AdaptiveTail(s_adapt; nbins = 32, floor = 0.05, smoothing = 0.25))
    moves_adapt = (oc_adapt, AdvanceRecede(3), Swap(4), Reshape(4), Displace(0.5))
    thermalise!(s_adapt, moves_adapt; steps = 30_000)
    obs = (ParticleNumber(s_adapt), Compressibility(s_adapt), ThermodynamicEnergy(s_adapt))
    att0 = attempts(oc_adapt)
    acc0 = round(Int, acceptance_rate(oc_adapt) * att0)
    measure!(s_adapt, moves_adapt, obs; steps = 500_000, every = 10)
    att_adapt = attempts(oc_adapt) - att0
    acc_adapt = round(Int, acceptance_rate(oc_adapt) * attempts(oc_adapt)) - acc0
    rate_adapt = acc_adapt / att_adapt
    ins_adapt = mean_insert_acceptance(oc_adapt, s_adapt, moves_adapt)

    n_est, κ_est, E_est = estimate.(obs)
    @info "1D standing-wave lattice (AdaptiveTail)" exact_N = exact.N measured_N = n_est exact_E = exact.energy measured_E = E_est exact_κ = exact.compressibility measured_κ = κ_est rate_adapt ins_adapt
    @test agrees(n_est, exact.N)
    @test agrees(κ_est, exact.compressibility)
    @test agrees(E_est, exact.energy)

    # Compare acceptance rate against AnalyticTail (uniform in StandingWaves) on the same system.
    s_unif = System(V; N = 2, M, β, cell = Box(Periodic(L); dim = 1), λ, seed = 101, ensemble = GrandCanonical(μ; capacity))
    oc_unif = OpenClose(M ÷ 2; weight = 20, tail = AnalyticTail())
    moves_unif = (oc_unif, AdvanceRecede(3), Swap(4), Reshape(4), Displace(0.5))
    thermalise!(s_unif, moves_unif; steps = 30_000)
    u_att0 = attempts(oc_unif)
    u_acc0 = round(Int, acceptance_rate(oc_unif) * u_att0)
    measure!(s_unif, moves_unif, (ParticleNumber(s_unif),); steps = 100_000, every = 10)
    rate_unif = (round(Int, acceptance_rate(oc_unif) * attempts(oc_unif)) - u_acc0) / (attempts(oc_unif) - u_att0)
    ins_unif = mean_insert_acceptance(oc_unif, s_unif, moves_unif)
    @info "1D standing-wave acceptance comparison" rate_adapt rate_unif ratio = rate_adapt / rate_unif ins_adapt ins_unif ins_ratio = ins_adapt / ins_unif
    @test rate_adapt > 1.1 * rate_unif
    @test ins_adapt > 1.3 * ins_unif
end

@testset "Exact finite-M grand-canonical rectangular lattice without x-y symmetry" begin
    # Two narrow wells along x and one wide well along y in a 4 × 6 cell, so a grid read with its axes exchanged
    # draws the tail from another density than the acceptance divides by.
    λ, β, M, capacity, μ = 0.5, 1.0, 8, 8, 3.5
    sides, depths, wavenumbers = (4.0, 6.0), (12.0, 3.0), (π / 2, π / 6)
    exact = exact_separable_grand_canonical([StandingWaves([v => [k]]) for (v, k) in zip(depths, wavenumbers)], sides, λ, β, M, μ, capacity)
    V = StandingWaves([depths[1] => [wavenumbers[1], 0.0], depths[2] => [0.0, wavenumbers[2]]])
    s = System(V; N = 2, M, β, cell = Box(Periodic(sides[1]), Periodic(sides[2])), λ, seed = 151, ensemble = GrandCanonical(μ; capacity))
    # OpenClose dominates the chain, 20 of 24 attempts
    moves = (OpenClose(M ÷ 2; weight = 20, tail = AdaptiveTail(s; nbins = 16)), AdvanceRecede(3), Swap(4), Reshape(4), Displace(0.5))
    thermalise!(s, moves; steps = 30_000)
    obs = (ParticleNumber(s), Compressibility(s), ThermodynamicEnergy(s))
    measure!(s, moves, obs; steps = 2_000_000, every = 10)
    n_est, κ_est, E_est = estimate.(obs)
    @info "rectangular lattice" exact_N = exact.N measured_N = n_est.mean error_N = n_est.error exact_E = exact.energy measured_E = E_est.mean error_E = E_est.error
    @test agrees(n_est, exact.N)
    @test agrees(κ_est, exact.compressibility)
    @test agrees(E_est, exact.energy)
end

@testset "2D red-detuned OpticalLattice acceptance-rate improvement" begin
    # Negative depth at scale = 0.25 on L = 4 creates two deep isolated 2D wells (at (0, 0) and
    # (±2, ±2)) occupying ~12% of the cell, with an ~88% high-potential background (β ΔV = 16).
    λ = 0.5
    V = OpticalLattice(-16.0, lattice_angles(1); scale = 0.25)
    L = 4.0
    β = 1.0
    M = 8
    μ = -10.8
    capacity = 10
    s_adapt = System(V; N = 2, M, β, cell = Box(Periodic(L); dim = 2), λ, seed = 201, ensemble = GrandCanonical(μ; capacity))
    oc_adapt = OpenClose(M ÷ 2; weight = 4, tail = AdaptiveTail(s_adapt; nbins = 16, floor = 0.05, smoothing = 0.25))
    moves_adapt = (oc_adapt, AdvanceRecede(3), Swap(4), Reshape(4), Displace(0.5))
    thermalise!(s_adapt, moves_adapt; steps = 30_000)
    a0 = attempts(oc_adapt)
    ac0 = round(Int, acceptance_rate(oc_adapt) * a0)
    measure!(s_adapt, moves_adapt, (ParticleNumber(s_adapt),); steps = 60_000, every = 10)
    rate_adapt = (round(Int, acceptance_rate(oc_adapt) * attempts(oc_adapt)) - ac0) / (attempts(oc_adapt) - a0)
    ins_adapt = mean_insert_acceptance(oc_adapt, s_adapt, moves_adapt)

    s_unif = System(V; N = 2, M, β, cell = Box(Periodic(L); dim = 2), λ, seed = 201, ensemble = GrandCanonical(μ; capacity))
    oc_unif = OpenClose(M ÷ 2; weight = 4, tail = AnalyticTail())
    moves_unif = (oc_unif, AdvanceRecede(3), Swap(4), Reshape(4), Displace(0.5))
    thermalise!(s_unif, moves_unif; steps = 30_000)
    u0 = attempts(oc_unif)
    uc0 = round(Int, acceptance_rate(oc_unif) * u0)
    measure!(s_unif, moves_unif, (ParticleNumber(s_unif),); steps = 60_000, every = 10)
    rate_unif = (round(Int, acceptance_rate(oc_unif) * attempts(oc_unif)) - uc0) / (attempts(oc_unif) - u0)
    ins_unif = mean_insert_acceptance(oc_unif, s_unif, moves_unif)

    @info "2D red-detuned optical lattice acceptance comparison" rate_adapt rate_unif ratio = rate_adapt / rate_unif ins_adapt ins_unif ins_ratio = ins_adapt / ins_unif
    @test rate_adapt > 1.15 * rate_unif
    @test ins_adapt > 1.6 * ins_unif
end

@testset "State I/O round-trip and multi-executor compatibility" begin
    λ = 1 / π^2
    V = StandingWaves([8.0 => [π]])
    s = System(V; N = 2, M = 6, β = 1.2, cell = Box(Periodic(4.0); dim = 1), λ, seed = 301, ensemble = GrandCanonical(1.8; capacity = 8))
    moves = worm_moves(s; tail = AdaptiveTail(s; nbins = 16))
    obs = (ParticleNumber(s), ThermodynamicEnergy(s))
    thermalise!(s, moves; steps = 6_000)
    measure!(s, moves, obs; steps = 1_000, every = 10)

    # Bit-identical state I/O resume.
    buf = IOBuffer()
    write_state(buf, s, moves, obs)
    s2 = System(V; N = 2, M = 6, β = 1.2, cell = Box(Periodic(4.0); dim = 1), λ, seed = 301, ensemble = GrandCanonical(1.8; capacity = 8))
    moves2 = worm_moves(s2; tail = AdaptiveTail(s2; nbins = 16))
    obs2 = (ParticleNumber(s2), ThermodynamicEnergy(s2))
    read_state!(seekstart(buf), s2, moves2, obs2)
    centres = [-2.0 + (k - 0.5) * (4.0 / 16) for k in 1:16]
    @test [tail_density(moves[3], s, [x]) for x in centres] == [tail_density(moves2[3], s2, [x]) for x in centres]
    measure!(s, moves, obs; steps = 500, every = 10)
    measure!(s2, moves2, obs2; steps = 500, every = 10)
    @test positions(s) == positions(s2)
    @test estimate(obs[1]) == estimate(obs2[1])

    # Mismatched tail type or nbins fails cleanly on read_state!.
    moves_wrong_nbins = worm_moves(s2; tail = AdaptiveTail(s2; nbins = 8))
    @test_throws ArgumentError read_state!(seekstart(buf), s2, moves_wrong_nbins, obs2)
    moves_analytic = worm_moves(s2; tail = AnalyticTail())
    @test_throws ArgumentError read_state!(seekstart(buf), s2, moves_analytic, obs2)

    # Replicas on SerialEx, ThreadedEx, KernelEx(HostLoop()) (both layouts), and CheckerboardEx(HostLoop()).
    for ex in (
            SerialEx(),
            ThreadedEx(),
            KernelEx(HostLoop(); layout = ChainLast()),
            KernelEx(HostLoop(); layout = ChainFirst()),
            CheckerboardEx(HostLoop(); ncells = 4, worldline_sweeps = 1),
        )
        sb = System(V; N = 2, M = 6, β = 1.2, cell = Box(Periodic(4.0); dim = 1), λ, seed = 310, ensemble = GrandCanonical(1.8; capacity = 8))
        mb = worm_moves(sb; tail = AdaptiveTail(sb; nbins = 16))
        r = Replicas(sb, mb; count = 2, executor = ex)
        t_steps = ex isa CheckerboardEx ? 200 : 6_000
        m_steps = ex isa CheckerboardEx ? 50 : 1_000
        thermalise!(r; steps = t_steps, executor = ex)
        ro = (ParticleNumber(sb),)
        measure!(r, ro; steps = m_steps, every = 5, executor = ex)
        @test check_invariants(r)
        @test sample_count(ro[1]) > 0
        # Adaptive tail was learned on every replica.
        for i in 1:length(r)
            oc_i = replica_moves(r, i)[3]
            @test tail_density(oc_i, r[i], [0.5]) > tail_density(oc_i, r[i], [0.0])
        end
    end
end
