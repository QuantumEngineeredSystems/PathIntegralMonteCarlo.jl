# One-body density matrix between cells (RegionDensityMatrix with `Cells`, docs/derivations.md
# §12.7): the matrix ρ_kl/⟨N⟩ in the basis of normalised indicator functions of the cells, and
# the Penrose-Onsager condensate fraction, its largest eigenvalue (natural_orbital), against
# their exact finite-M values for ideal bosons (test/helpers/worm_references.jl), in the
# canonical and the grand-canonical ensemble.
#
# The systems are those of test/observables/greens_function.jl, on which Close is bounded
# (§12.5), so the spread of independent replicas is an error bar. Each replica also states the
# jackknife error of its fraction, whose calibration is tested against the exact value.
#
# One-body density matrix between shells (RegionDensityMatrix with `Shell`, docs/derivations.md
# §12.7) against its exact finite-M value for ideal bosons, the contract of the estimator, and
# its jackknife.
#
# The system is one of test/observables/greens_function.jl, on which Close is bounded (§12.5),
# so the spread of independent replicas is an error bar.
#
# Projection of the finite-M one-body density matrix onto smooth oscillator states in a 3D
# trap, including the finite-box overlap in the generalized eigenproblem.
using PathIntegralMonteCarlo, Test
using LinearAlgebra: I, Symmetric, dot, eigvals, norm, tr
using PathIntegralMonteCarlo: observe!
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "worm_references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "region_matrix.jl"))

# Steps per replica. The Penrose-Onsager fraction of every system below lies 0.026 to 0.080 from
# the nearest wrong value, its quotient by the trace of the matrix (0.026 to 0.049) or G(τ)/N
# (0.046 to 0.080): at this length the replica error of the fraction is 0.0034 to 0.0043 in
# the trap and 0.0019 to 0.0043 elsewhere, which puts the wrong values 9 to 20 errors away.
const steps = 500_000

cells(L, nbins) = (x, dx) -> region_projector(cell_member(L, nbins), x, dx, nbins)
worm_set(mbar) = s -> (OpenClose(mbar; sector_weight = 0.2), AdvanceRecede(2), Swap(3), Reshape(3), Displace(0.5))

# In the trap the condensate is not the uniform mode: on this torus the Penrose-Onsager
# fraction lies 0.03 to 0.08 above G(τ)/N, many errors. Three bosons hold cycles of two and
# of three, so the matrix carries the exchange; the G-sector normalisation of one particle
# alone is tested in test/moves/worm_ring_trap.jl and test/moves/worm_ring_trap.jl.
@testset "Cells: $N bosons in a trap on a torus in $d dimensions" for (N, d, nbins, base) in
    ((3, 1, 6, 52_000), (3, 2, 4, 53_000))
    β, M, L, λ = 3.0, 6, 3.0, 0.5
    build(seed) = System(HarmonicTrap(1.0); N, M, β, cell = Box(Periodic(L); dim = d), λ, seed)
    exact = region_matrix_reference(y -> y^2 / 2, β, M, L, λ, N, d, cells(L, nbins))
    # the reference projected on the uniform mode is the Green's function of that mode
    w = fill(sqrt((L / nbins)^d / L^d), nbins^d)
    @test dot(w, exact * w) ≈ ring_trap_greens_function(β, M, L, d, N; mbar = 1)[1] / N
    @test largest_eigenvalue(exact) - dot(w, exact * w) > 0.03
    x = region_replicas(build, worm_set(5), (s, mv) -> (RegionDensityMatrix(s, mv, Cells(nbins)),), seeds(base); steps)
    compare_matrix("trap on a torus, d = $d, N = $N", x, exact)
end

# On a torus without a potential ρ depends on x - x′ only, the natural orbitals are plane
# waves, and the cells hold the uniform one exactly: the Penrose-Onsager fraction is the
# occupation of the zero-momentum mode, which CondensateFraction measures in the same chain.
@testset "Cells: $N free bosons on a torus in $d dimensions, against CondensateFraction" for (N, d, nbins, base) in
    ((3, 1, 5, 54_000), (3, 2, 4, 55_000))
    β, M, L, λ = 1.0, 4, 2.5, 0.5
    build(seed) = System(NoPotential(); N, M, β, cell = Box(Periodic(L); dim = d), λ, seed)
    moves(s) = (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
    K = nbins^d
    uniform = fill(1 / sqrt(K), K)
    observables(s, mv) = (RegionDensityMatrix(s, mv, Cells(nbins)), CondensateFraction(s, mv))
    extra(o) = [estimate(o[2]).mean, abs(dot(natural_orbital(o[1]).orbital, uniform))]
    x = region_replicas(build, moves, observables, seeds(base); extra, steps)
    exact = region_matrix_reference(y -> 0.0, β, M, L, λ, N, d, cells(L, nbins))
    n₀ = free_greens_function(β, M, L, λ, d, N; mbar = 1)[1] / N
    @test largest_eigenvalue(exact) ≈ n₀
    compare_matrix("free torus, d = $d, N = $N", x[:, 1:(end - 2)], exact)
    P = length(upper(exact))
    # the two estimators of n₀/N agree chain by chain, and the natural orbital is uniform
    @test vanishes(reshape(x[:, P + 1] .- x[:, end - 1], :, 1))
    @test minimum(x[:, end]) > 0.99
end

# In the grand-canonical ensemble the matrix per particle is the ratio Σₙ P(n) ρₙ / Σₙ P(n) n
# of ensemble averages (docs/derivations.md §12.8), with ρₙ = n (ρₙ/n) of the canonical
# reference and P(n) ∝ e^{βμn} Zₙ up to the capacity.
@testset "Cells: free bosons on a ring, grand-canonical, μ = $μ" for (μ, base) in ((0.0, 58_000), (-1.0, 59_000))
    β, M, L, λ, capacity, nbins = 1.0, 4, 2.5, 0.5, 4, 5
    build(seed) = System(NoPotential(); N = 1, M, β, cell = Box(Periodic(L); dim = 1), λ, seed, ensemble = GrandCanonical(μ; capacity))
    moves(s) = (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
    x = region_replicas(build, moves, (s, mv) -> (RegionDensityMatrix(s, mv, Cells(nbins)),), seeds(base); steps)
    Z = canonical_partition_functions(k -> free_cycle(k, β, L, λ).z, capacity)
    P = grand_canonical_weights(Z, β, μ)
    N = sum(P[n + 1] * n for n in 0:capacity)
    exact = sum(P[n + 1] * n .* region_matrix_reference(y -> 0.0, β, M, L, λ, n, 1, cells(L, nbins)) for n in 1:capacity) ./ N
    compare_matrix("free ring, grand-canonical, μ = $μ", x, exact)
end

# The fraction is the largest eigenvalue of the one-step matrix G_M/N, not a bound of the
# Penrose-Onsager fraction at finite τ: in the trap it lies above the τ → 0 value and above
# one at τ = 0.5, and it grows as the cells shrink, towards the eigenvalue of G_M/N itself.
# Dividing it by the trace of the matrix bounds it by one and is closer in the trap, but on a
# free torus, where the eigenvalue is the occupation of the zero-momentum mode at every τ,
# the trace is above one at order τ and the quotient is biased instead (ADR 0044).
@testset "The fraction at finite τ, exact" begin
    β, L, λ = 3.0, 3.0, 0.5
    trap(M, nbins) = region_matrix_reference(y -> y^2 / 2, β, M, L, λ, 1, 1, cells(L, nbins))
    λ₀ = [largest_eigenvalue(trap(M, 6)) for M in (6, 12, 24, 48)]
    @test λ₀ ≈ [1.0267, 1.0083, 1.0014, 0.9985] atol = 1.0e-4
    @test issorted(λ₀; rev = true) && λ₀[1] > 1
    @test largest_eigenvalue(trap(6, 6)) < largest_eigenvalue(trap(6, 12)) < largest_eigenvalue(trap(6, 24))
    traced = [largest_eigenvalue(A) / sum(A[k, k] for k in axes(A, 1)) for A in trap.((6, 12, 24, 48), 6)]
    @test traced ≈ [0.9937, 0.9963, 0.9972, 0.9975] atol = 1.0e-4
    free(M) = region_matrix_reference(y -> 0.0, 1.0, M, 2.5, λ, 3, 1, cells(2.5, 5))
    for M in (4, 8, 16)
        A = free(M)
        n₀ = free_greens_function(1.0, M, 2.5, λ, 1, 3; mbar = 1)[1] / 3
        @test largest_eigenvalue(A) ≈ n₀ rtol = 1.0e-10
        @test largest_eigenvalue(A) / sum(A[k, k] for k in axes(A, 1)) < n₀ - 1.0e-3
    end
end

"""V(x) = -depth cos²(2πx/L): two wells, at 0 and L/2, on the ring of side L."""
struct DoubleWellRing <: PathIntegralMonteCarlo.AbstractPotential
    depth::Float64
    L::Float64
end
PathIntegralMonteCarlo.potential(V::DoubleWellRing, x::AbstractVector{Float64}) = -V.depth * cospi(2 * x[1] / V.L)^2
PathIntegralMonteCarlo.virial(V::DoubleWellRing, x::AbstractVector{Float64}) = x[1] * 2π * V.depth / V.L * sinpi(4 * x[1] / V.L)
PathIntegralMonteCarlo.check_dimension(::DoubleWellRing, dim::Int) = dim == 1 ? nothing : throw(ArgumentError("DoubleWellRing is one-dimensional"))

# The coherence between the two wells of a periodic potential, the analogue of two rings of a
# lattice, and a third region that is a shell around the first well: the off-diagonal elements
# take half the weight of each worm that joins two regions. The grid of the reference, 250
# midpoints, puts the boundaries of the regions between midpoints.
@testset "Shells: coherence between the wells of a periodic potential, N = $N" for (N, base) in ((1, 56_000), (3, 57_000))
    β, M, L, λ, depth = 1.0, 4, 2.5, 0.5, 2.0
    @test close_ratio_bound(; L, λ, τ = β / M, d = 1, sector_weight = 0.3, mbar = M - 1, vmax = depth) < 100
    # (centre, rmin, rmax) of each shell
    bounds = ((0.0, 0.0, 0.4), (L / 2, 0.0, 0.4), (0.0, 0.5, 0.6))
    shells = [Shell([c]; rmin, rmax) for (c, rmin, rmax) in bounds]
    function member(xi, a)
        c, rmin, rmax = bounds[a]
        return rmin <= abs(xi - L * round((xi - c) / L) - c) < rmax
    end
    build(seed) = System(DoubleWellRing(depth, L); N, M, β, cell = Box(Periodic(L); dim = 1), λ, seed)
    moves(s) = (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
    x = region_replicas(build, moves, (s, mv) -> (RegionDensityMatrix(s, mv, shells),), seeds(base); steps = 1_000_000)
    exact = region_matrix_reference(
        y -> -depth * cospi(2y / L)^2, β, M, L, λ, N, 1, (y, dy) -> region_projector(member, y, dy, 3); n = 250
    )
    @info "coherence between the wells" exact = exact[1, 2] / sqrt(exact[1, 1] * exact[2, 2])
    compare_matrix("double well, N = $N", x, exact)
end

@testset "Contract of RegionDensityMatrix" begin
    s = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(3.0); dim = 2), seed = 1)
    moves = (OpenClose(4; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
    other = (OpenClose(4; sector_weight = 0.3), Reshape(2), Displace(1.0))
    @test_throws ArgumentError Cells(0)
    @test_throws ArgumentError Shell(Float64[]; rmax = 1.0)
    @test_throws ArgumentError Shell([0.0, 0.0]; rmin = 1.0, rmax = 1.0)
    @test_throws ArgumentError Shell([0.0, 0.0]; rmin = -0.1, rmax = 1.0)
    @test_throws ArgumentError Shell([NaN, 0.0]; rmax = 1.0)
    @test_throws ArgumentError Shell([Inf, 0.0]; rmax = 1.0)
    # a matrix holds at most 10⁶ points, and the grid is counted before its size overflows
    @test_throws ArgumentError RegionDensityMatrix(s, moves, Cells(38))
    @test_throws ArgumentError RegionDensityMatrix(s, moves, Cells(1371))
    @test_throws ArgumentError RegionDensityMatrix(s, moves, Cells(typemax(Int) ÷ 2))
    @test_throws ArgumentError RegionDensityMatrix(s, moves, Cells(2); regrowths = -1)
    # shells of the wrong dimension, beyond the minimum-image cell, or overlapping
    @test_throws ArgumentError RegionDensityMatrix(s, moves, [Shell([0.0]; rmax = 1.0)])
    @test_throws ArgumentError RegionDensityMatrix(s, moves, [Shell([0.0, 0.0]; rmax = 1.6)])
    @test_throws ArgumentError RegionDensityMatrix(s, moves, [Shell([0.0, 0.0]; rmax = 0.5), Shell([0.9, 0.0]; rmax = 0.5)])
    @test_throws ArgumentError RegionDensityMatrix(s, moves, [Shell([0.0, 0.0]; rmax = 0.5), Shell([0.0, 0.0]; rmin = 0.4, rmax = 0.8)])
    @test_throws ArgumentError RegionDensityMatrix(s, moves, Shell[])
    @test_throws ArgumentError RegionDensityMatrix(s, (Displace(1.0), Reshape(2)))
    # apart across the boundary of the box, and nested in the hole of another
    apart = [Shell([1.4, 0.0]; rmax = 0.5), Shell([-0.4, 0.0]; rmax = 0.5), Shell([1.4, 0.0]; rmin = 0.6, rmax = 0.7)]
    ρ, regions = RegionDensityMatrix(s, moves), RegionDensityMatrix(s, moves, apart)
    @test_throws ArgumentError distribution(ρ)
    @test_throws ArgumentError natural_orbital(ρ)
    @test_throws ArgumentError measure!(s, other, (ρ,); steps = 10)
    measure!(s, moves, (ρ, regions); steps = 20_000, every = 1)
    # the default grid holds at most 10⁴ points: 11 cells per axis in two dimensions
    d = distribution(ρ)
    @test keys(d) == (:axis, :mean, :error, :slow_excess, :chains, :plateau, :overlap, :axes)
    axis, mean, error = d
    @test axis == d.axis && mean == d.mean && error == d.error
    @test size(d.mean) == size(d.error) == (121, 121) && d.mean == d.mean' && length(d.axis) == 11
    @test d.axis ≈ range(-1.5 + 1.5 / 11; step = 3 / 11, length = 11)
    r = distribution(regions)
    @test keys(r) == (:axis, :mean, :error, :slow_excess, :chains, :plateau, :overlap, :axes)
    @test r.axis == apart && size(r.mean) == (3, 3)
    # the axis is a copy: changing it changes neither the estimator nor a later reading
    empty!(r.axis)
    @test distribution(regions).axis == apart
    o = natural_orbital(regions)
    @test length(o.orbital) == 3 && sum(abs2, o.orbital) ≈ 1 && sum(o.orbital) > 0
    @test o.fraction > 0 && o.error > 0
    line = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(3.0); dim = 1), seed = 1)
    one = RegionDensityMatrix(line, moves)
    measure!(line, moves, (one,); steps = 2_000, every = 1)
    @test size(distribution(one).mean) == (140, 140)
    two = RegionDensityMatrix(line, moves, Cells(2))
    measure!(line, moves, (two,); steps = 20_000, every = 1)
    spectrum = occupations(two)
    leading = natural_orbital(two)
    @test length(spectrum.mean) == length(spectrum.error) == 2
    @test spectrum.mean ≈ sort(spectrum.mean; rev = true)
    @test spectrum.mean[1] ≈ leading.fraction && spectrum.error[1] ≈ leading.error
    # the eigenvalues sum to the jackknife of the trace, which differs from the trace of the
    # matrix of all samples by its bias correction, a fraction of the error
    @test sum(spectrum.mean) ≈ tr(distribution(two).mean) atol = minimum(spectrum.error)
    @test all(isfinite, spectrum.error) && all(>=(0), spectrum.error)
    c = coherence(two, 1, 2)
    @test isfinite(c.mean) && isfinite(c.error) && c.error >= 0
    @test coherence(two, 1, 1) == (; mean = 1.0, error = 0.0, slow_excess = 0.0, chains = 0, plateau = true)
    @test_throws ArgumentError coherence(two, 0, 1)
end

# When every closed sample with particles lies in one block, leaving that block out leaves no
# normalisation: the jackknife of the fraction throws instead of returning a number.
@testset "natural_orbital with the normalisation in one block" begin
    s = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(3.0); dim = 1), seed = 1, ensemble = GrandCanonical(0.0; capacity = 4))
    vacuum = System(NoPotential(); N = 0, M = 8, β = 1.0, cell = Box(Periodic(3.0); dim = 1), seed = 1, ensemble = GrandCanonical(0.0; capacity = 4))
    moves = (OpenClose(4; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
    ρ = RegionDensityMatrix(s, moves, Cells(3))
    observe!(ρ, s)
    foreach(_ -> observe!(ρ, vacuum), 1:9)
    @test size(distribution(ρ).mean) == (3, 3)
    @test_throws ArgumentError natural_orbital(ρ)
end

function oscillator_values(x, a, nmax)
    values = Matrix{Float64}(undef, length(x), nmax + 1)
    for (i, coordinate) in enumerate(x)
        z = coordinate / a
        h0, h1 = 1.0, 2z
        values[i, 1] = exp(-z^2 / 2) / sqrt(sqrt(π) * a)
        nmax == 0 && continue
        values[i, 2] = h1 * values[i, 1] / sqrt(2)
        for n in 2:nmax
            h0, h1 = h1, 2z * h1 - 2(n - 1) * h0
            values[i, n + 1] = h1 * values[i, 1] / sqrt(2.0^n * factorial(n))
        end
    end
    return values
end

@testset "Oscillator basis in a 3D trap" begin
    β, M, L, λ, a, nmax = 1.0, 4, 3.0, 0.5, 1.0, 1
    basis = OscillatorBasis(; length = a, nmax)
    @test_throws ArgumentError OscillatorBasis(; length = 0.0, nmax)
    @test_throws ArgumentError OscillatorBasis(; length = Inf, nmax)
    @test_throws ArgumentError OscillatorBasis(; length = a, nmax = 11)
    s2 = System(NoPotential(); N = 1, M, β, cell = Box(Periodic(L); dim = 2), λ, seed = 1)
    moves2 = (OpenClose(M - 1), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
    @test_throws ArgumentError RegionDensityMatrix(s2, moves2, basis)

    x = range(-L / 2 + L / 960; step = L / 480, length = 480)
    U = oscillator_values(x, a, nmax)
    S1 = (L / 480) .* (U' * U)
    S = reduce(kron, fill(S1, 3))
    exact = region_matrix_reference(y -> y^2 / 2, β, M, L, λ, 1, 3, (y, _) -> oscillator_values(y, a, nmax); n = 240)
    fraction = last(eigvals(Symmetric(exact), Symmetric(S)))
    @test minimum(eigvals(Symmetric(S))) > 0
    @test norm(S - Matrix{Float64}(I, size(S)...)) > 1.0e-5

    build(seed) = System(HarmonicTrap(1.0); N = 1, M, β, cell = Box(Periodic(L); dim = 3), λ, seed)
    moves(s) = (OpenClose(M - 1; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(1.0))
    rows = region_replicas(build, moves, (s, mv) -> (RegionDensityMatrix(s, mv, basis),), 67_000 .+ (1:24); steps = 500_000)
    K = size(exact, 1)
    P = length(upper(exact))
    μ, σ = replica_estimates(rows[:, 1:(P + 1)])
    @test vanishes(rows[:, 1:P], upper(exact))
    @test agrees((μ[end], σ[end]), fraction)
    χ² = sum(abs2, (rows[:, P + 1] .- fraction) ./ rows[:, P + 2]) / size(rows, 1)
    @test 0.25 < χ² < 2.5

    s = build(67_100)
    mv = moves(s)
    observable = RegionDensityMatrix(s, mv, basis)
    measure!(s, mv, (observable,); steps = 20_000, every = 1)
    result = distribution(observable)
    @test keys(result) == (:axis, :mean, :error, :slow_excess, :chains, :plateau, :overlap, :axes)
    (; axis, mean, error, overlap) = result
    @test axis == result.axis && mean == result.mean && error == result.error && overlap == result.overlap
    orbital = natural_orbital(observable)
    @test result.overlap ≈ S atol = 2.0e-5
    @test size(result.mean) == (K, K)
    @test dot(orbital.orbital, result.overlap * orbital.orbital) ≈ 1
end
