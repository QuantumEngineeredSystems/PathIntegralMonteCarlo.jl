using PathIntegralMonteCarlo, Test
using Random: Xoshiro, randn
import PathIntegralMonteCarlo: pair_action, pair_action_derivative, interaction_range, is_exact_propagator, core_radius

include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

struct UnprunedWrapper{I <: PathIntegralMonteCarlo.AbstractInteraction} <: PathIntegralMonteCarlo.AbstractInteraction
    U::I
end
pair_action(w::UnprunedWrapper, rr, rr′, dd, τ, λ) = pair_action(w.U, rr, rr′, dd, τ, λ)
pair_action_derivative(w::UnprunedWrapper, rr, rr′, dd, τ, λ) = pair_action_derivative(w.U, rr, rr′, dd, τ, λ)
is_exact_propagator(w::UnprunedWrapper) = is_exact_propagator(w.U)
core_radius(w::UnprunedWrapper) = core_radius(w.U)

@testset "PairCorrelation validation and basic API" begin
    s1 = System(NoPotential(); N = 1, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 1)
    s2 = System(NoPotential(); N = 4, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 2)
    s3 = System(NoPotential(); N = 4, M = 4, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 3)

    @test_throws ArgumentError PairCorrelation(s1)
    @test_throws ArgumentError PairCorrelation(s2; nbins = 0)
    @test_throws ArgumentError PairCorrelation(s2; rmax = 0.0)
    @test_throws ArgumentError PairCorrelation(s2; rmax = -1.0)
    @test_throws ArgumentError PairCorrelation(s2; rmax = 5.1)

    g = PairCorrelation(s2; nbins = 10, rmax = 4.0)
    @test sample_count(g) == 0
    @test_throws ArgumentError measure!(s3, (Displace(0.5),), (g,); steps = 10, every = 5)
    @test_throws ArgumentError distribution(g)

    measure!(s2, (Displace(0.5),), (g,); steps = 40, every = 5)
    @test sample_count(g) == 8
    d = distribution(g)
    @test length(d.axis) == 10
    @test length(d.mean) == 10
    @test length(d.error) == 10
    @test all(isfinite, d.mean)
    cov = covariance(g; points = [1, 2])
    @test size(cov) == (2, 2)
end

@testset "PairCorrelation CellList O(N) is bit-identical to O(N^2) in 1D, 2D, and 3D" begin
    cases = (
        (1, 32, 10, 1.0, 40.0, 4.0, PathIntegralMonteCarlo.prepare_interaction(PairPotentialInteraction(HardCorePotential(0.15); rmax = 0.8, ngrid = 24), 1, 0.1, 0.5)),
        (2, 64, 10, 1.0, 32.0, 3.5, PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(2.0; rmax = 1.0, ngrid = 24), 2, 0.1, 0.5)),
        (3, 128, 8, 0.5, 24.0, 2.5, PathIntegralMonteCarlo.prepare_interaction(PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 24), 3, 0.5 / 8, 0.5)),
    )
    for (dim, N, M, β, L, rmax, U) in cases
        s_cell = System(NoPotential(), U; N, M, β, cell = Box(Periodic(L); dim), λ = 0.5, seed = 910 + dim, cache_pairs = false)
        s_brute = System(NoPotential(), UnprunedWrapper(U); N, M, β, cell = Box(Periodic(L); dim), λ = 0.5, seed = 910 + dim, cache_pairs = false)
        g_cell = PairCorrelation(s_cell; nbins = 25, rmax)
        g_brute = PairCorrelation(s_brute; nbins = 25, rmax)
        for _ in 1:3
            PathIntegralMonteCarlo.observe!(g_cell, s_cell)
            PathIntegralMonteCarlo.observe!(g_brute, s_brute)
        end
        d_cell = distribution(g_cell)
        d_brute = distribution(g_brute)
        @test d_cell.axis == d_brute.axis
        @test d_cell.mean === d_brute.mean || all(d_cell.mean .=== d_brute.mean)
        @test all(d_cell.error .=== d_brute.error)
    end
end

# Counts of the bead pairs per distance bin and the sum of their squared minimum-image
# distances over all pairs, from the positions alone.
function brute_pair_histogram(s, L, rmax, nbins)
    r = positions(s)
    counts, total = zeros(Int, nbins), 0.0
    Δ = rmax / nbins
    for j in 1:nslices(s), p in 1:(nparticles(s) - 1), q in (p + 1):nparticles(s)
        rr = 0.0
        for d in axes(r, 1)
            dx = r[d, j, p] - r[d, j, q]
            dx -= L * round(dx / L)
            rr += dx^2
        end
        total += rr
        i = floor(Int, sqrt(rr) / Δ) + 1
        i <= nbins && (counts[i] += 1)
    end
    return counts, total
end

# Volume of the radial shell of bin i and width Δ in `dim` dimensions.
shell_volume(dim, Δ, i) = dim == 1 ? 2Δ : dim == 2 ? π * Δ^2 * (2i - 1) : 4π / 3 * Δ^3 * (3i^2 - 3i + 1)

# Both histogram observables on `s`, against the plain loop over all pairs. `PairCorrelation`
# is normalised by a fixed pair count, so its g(r) fixes the absolute count of every bin (a
# pair counted twice, or missed, changes it); `PairDistance` is normalised by its own count of
# pairs in range, so its density fixes the shape, and the count is the one of the loop.
function check_pair_histograms(s, L, rmax, nbins)
    N, M, dim = nparticles(s), nslices(s), size(positions(s), 1)
    gd, gc = PairDistance(s; nbins, rmax), PairCorrelation(s; nbins, rmax)
    for _ in 1:3
        PathIntegralMonteCarlo.observe!(gd, s)
        PathIntegralMonteCarlo.observe!(gc, s)
    end
    counts, total = brute_pair_histogram(s, L, rmax, nbins)
    Δ = rmax / nbins
    @test distribution(gd).mean .* Δ .* sum(counts) ≈ counts rtol = 1.0e-12
    expected = [2 * L^dim * counts[i] / (shell_volume(dim, Δ, i) * M * N * (N - 1)) for i in 1:nbins]
    @test distribution(gc).mean ≈ expected rtol = 1.0e-12
    @test estimate(gd).mean ≈ total / (M * N * (N - 1) / 2) rtol = 1.0e-10
    return nothing
end

@testset "PairDistance and PairCorrelation histograms through the CellList equal the scan over all pairs in 1D, 2D, and 3D" begin
    # The cell path serves the first and second cases of 1D and 2D and the first of 3D; the
    # cases with rmax close to L / 2, where the neighbourhood covers the grid, run the scan.
    hc1 = PathIntegralMonteCarlo.prepare_interaction(PairPotentialInteraction(HardCorePotential(0.15); rmax = 0.8, ngrid = 24), 1, 0.1, 0.5)
    contact = PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(2.0; rmax = 1.0, ngrid = 24), 2, 0.1, 0.5)
    contact8 = PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(2.0; rmax = 1.0, ngrid = 24), 2, 0.125, 0.5)
    hc3 = PathIntegralMonteCarlo.prepare_interaction(PairPotentialInteraction(HardCorePotential(0.2); rmax = 0.8, ngrid = 24), 3, 0.5 / 8, 0.5)
    aziz = PairPotentialInteraction(AzizPotential(); rmax = 5.0, ngrid = 24)
    cases = (
        (System(NoPotential(), hc1; N = 64, M = 10, β = 1.0, cell = Box(Periodic(40.0); dim = 1), λ = 0.5, seed = 951, cache_pairs = false), 40.0, 4.0),
        (System(NoPotential(), hc1; N = 64, M = 10, β = 1.0, cell = Box(Periodic(40.0); dim = 1), λ = 0.5, seed = 951, cache_pairs = false), 40.0, 19.9),
        (System(NoPotential(), aziz; N = 64, M = 8, β = 1 / 2.17, cell = Box(Periodic(230.0); dim = 1), λ = 6.0596, seed = 961, cache_pairs = false), 230.0, 10.0),
        (System(NoPotential(), aziz; N = 64, M = 8, β = 1 / 2.17, cell = Box(Periodic(230.0); dim = 1), λ = 6.0596, seed = 961, cache_pairs = false), 230.0, 30.0),
        (System(NoPotential(), aziz; N = 64, M = 8, β = 1 / 2.17, cell = Box(Periodic(230.0); dim = 1), λ = 6.0596, seed = 961, cache_pairs = false), 230.0, 114.0),
        (System(NoPotential(), contact8; N = 256, M = 8, β = 1.0, cell = Box(Periodic(64.0); dim = 2), λ = 0.5, seed = 952, cache_pairs = false), 64.0, 10.0),
        (System(NoPotential(), contact; N = 64, M = 10, β = 1.0, cell = Box(Periodic(32.0); dim = 2), λ = 0.5, seed = 952, cache_pairs = false), 32.0, 3.5),
        (System(NoPotential(), contact; N = 64, M = 10, β = 1.0, cell = Box(Periodic(32.0); dim = 2), λ = 0.5, seed = 952, cache_pairs = false), 32.0, 15.9),
        (System(NoPotential(), hc3; N = 128, M = 8, β = 0.5, cell = Box(Periodic(24.0); dim = 3), λ = 0.5, seed = 953, cache_pairs = false), 24.0, 2.5),
        (System(NoPotential(), hc3; N = 128, M = 8, β = 0.5, cell = Box(Periodic(24.0); dim = 3), λ = 0.5, seed = 953, cache_pairs = false), 24.0, 11.9),
    )
    for (s, L, rmax) in cases
        dim = size(positions(s), 1)
        thermalise!(s, (Displace(dim == 1 && L > 100 ? 2.0 : 1.0), Reshape(4)); steps = 2_000)
        check_pair_histograms(s, L, rmax, 25)
    end
end

# The coordinates of a cloud far from the origin or on the seam of the box: the sums of
# running squares must not cancel.
@testset "Sum of the pair squared distances of an offset cloud" begin
    function reference(x, L)
        total = 0.0
        for p in 1:(size(x, 2) - 1), q in (p + 1):size(x, 2), d in axes(x, 1)
            dx = x[d, p] - x[d, q]
            total += (dx - L * round(dx / L))^2
        end
        return total
    end
    rng = Xoshiro(970)
    n = 200
    for (L, centre, spread) in ((1.0, 0.25, 1.0e-3), (1.0e6, 1.0e3, 1.0), (1.0, 0.5, 1.0e-3), (1.0, -3.2, 0.3))
        x = centre .+ spread .* randn(rng, 2, n)
        got = PathIntegralMonteCarlo.sum_pair_squared_distances!(zeros(n), x, n, Box(Periodic(L); dim = 2))
        @test got ≈ reference(x, L) rtol = 1.0e-12
    end
end

@testset "PairCorrelation g(r) = 1 for uniform uncorrelated gas in 1D, 2D, and 3D" begin
    # Free distinguishable particles (no Permute) in a periodic box have uniform uncorrelated
    # pair distances, so g(r) = 1 identically in every bin r < L / 2.
    for (dim, N, L, rmax) in ((1, 20, 20.0, 6.0), (2, 24, 14.0, 5.0), (3, 24, 10.0, 4.0))
        s = System(NoPotential(); N, M = 4, β = 0.2, cell = Box(Periodic(L); dim), λ = 0.5, seed = 920 + dim)
        moves = (Displace(L / 4), Reshape(2))
        thermalise!(s, moves; steps = 4_000)
        g = PairCorrelation(s; nbins = 8, rmax)
        measure!(s, moves, (g,); steps = 60_000, every = 60)
        d = distribution(g)
        # Skip the innermost bin where very small shell volume in 3D can have few counts.
        for i in 2:length(d.mean)
            @test abs(d.mean[i] - 1.0) <= 3.5 * d.error[i]
        end
    end
end

@testset "PairDistance zero allocations under CellList and on the scan" begin
    U = PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(1.5; rmax = 1.0, ngrid = 24), 2, 0.1, 0.5)
    s = System(NoPotential(), U; N = 64, M = 10, β = 1.0, cell = Box(Periodic(32.0); dim = 2), λ = 0.5, seed = 931, cache_pairs = false)
    for rmax in (3.0, 16.0)
        g = PairDistance(s; nbins = 40, rmax)
        PathIntegralMonteCarlo.observe!(g, s)
        @test (@allocated PathIntegralMonteCarlo.observe!(g, s)) == 0
    end
end

@testset "PairCorrelation zero allocations under CellList" begin
    U = PathIntegralMonteCarlo.prepare_interaction(ContactInteraction(1.5; rmax = 1.0, ngrid = 24), 2, 0.1, 0.5)
    s = System(NoPotential(), U; N = 64, M = 10, β = 1.0, cell = Box(Periodic(32.0); dim = 2), λ = 0.5, seed = 930, cache_pairs = false)
    g = PairCorrelation(s; nbins = 40, rmax = 3.0)
    PathIntegralMonteCarlo.observe!(g, s)
    @test (@allocated PathIntegralMonteCarlo.observe!(g, s)) == 0
end

@testset "Adaptive Reshape staging length tuning, freeze, and exact detailed balance" begin
    @test_throws ArgumentError Reshape(4; target = (0.0, 0.5))
    @test_throws ArgumentError Reshape(4; target = (0.6, 0.4))
    @test_throws ArgumentError Reshape(4; target = (0.5, 1.0))
    @test_throws ArgumentError Reshape(4; scale = 0.9)
    @test_throws ArgumentError Reshape(4; scale = Inf)

    # Large-M stiff trapped system: geometric scaling converges rapidly from both too-small (2)
    # and too-large (120) initial staging lengths into an interior optimum for [0.3, 0.5],
    # and freezes strictly during measure!.
    M = 128
    s_lo = System(HarmonicTrap(16.0); N = 4, M, β = 8.0, cell = Box(Periodic(24.0); dim = 2), λ = 0.5, seed = 940)
    r_lo = Reshape(2; target = (0.3, 0.5), scale = 1.25)
    thermalise!(s_lo, (r_lo,); steps = 6_000)
    m_lo = move_size(r_lo)
    @test 10 < m_lo < 100

    s_hi = System(HarmonicTrap(16.0); N = 4, M, β = 8.0, cell = Box(Periodic(24.0); dim = 2), λ = 0.5, seed = 941)
    r_hi = Reshape(120; target = (0.3, 0.5), scale = 1.25)
    thermalise!(s_hi, (r_hi,); steps = 6_000)
    m_hi = move_size(r_hi)
    @test 10 < m_hi < 100
    # Both initialisations converge to a comparable staging length.
    @test 0.5 * m_hi <= m_lo <= 2.0 * m_hi

    # Frozen during measure! with zero allocations.
    e = ThermodynamicEnergy(s_lo)
    measure!(s_lo, (r_lo,), (e,); steps = 200, every = 10)
    @test move_size(r_lo) == m_lo
    @test (@allocated measure!(s_lo, (r_lo,), (e,); steps = 200, every = 10)) == 0
    @test move_size(r_lo) == m_lo

    # Exact finite-M stationarity with adaptive Reshape dominating the chain.
    s_stat = System(HarmonicTrap(1.0); N = 2, M = 32, β = 2.0, cell = Box(Periodic(20.0); dim = 2), λ = 0.5, seed = 942)
    moves = (Displace(0.5; weight = 1.0), Reshape(2; weight = 10.0, target = (0.3, 0.5), scale = 1.25))
    thermalise!(s_stat, moves; steps = 20_000)
    frozen_m = move_size(moves[2])
    energy = ThermodynamicEnergy(s_stat)
    measure!(s_stat, moves, (energy,); steps = 150_000, every = 10)
    @test move_size(moves[2]) == frozen_m
    E_exact, _ = trapped_bosons(2.0, 32, 2, 1) # distinguishable (no Permute): 2 * single-particle E
    E_est = estimate(energy)
    @test abs(E_est.mean - 2 * E_exact) <= 3.5 * E_est.error
end
