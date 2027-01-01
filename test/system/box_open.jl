# Open axes, mixed periodic/open cells (strips, slabs, tubes), and clamped open-axis CellList
# (ADR 0164, ADR 0170).
# Self-contained, public-API-only verification of exact finite-M harmonic traps on open cells,
# exact finite-M mixed strip/slab/tube thermodynamics and winding superfluid fractions,
# bit-identity against a large periodic box, clamped CellList vs Scan parity including far
# outliers, move balance and derivative oracles, v9 state-file round-trip, and refusals.
using PathIntegralMonteCarlo, Test
using Random: Xoshiro
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
using PathIntegralMonteCarlo:
    CellPath, Centre, HostLoop, LinkImages, QueryKind, Solo,
    accept!, box_length, cell_window, cells_ready, check_invariants, cloud_size,
    copy_configuration!, force_event_distance, image_link, is_all_periodic, is_confining,
    is_cubic, is_periodic, is_possible, log_acceptance, log_ratios, log_weight,
    near_worldlines, observe!, partner_candidates, propose!, query_paths, reject!,
    reset_query_paths!, slab_candidates, system_facts, volume

# confines the second axis without telling its cloud size
struct UnsizedConfinement <: PathIntegralMonteCarlo.AbstractPotential end
PathIntegralMonteCarlo.potential(::UnsizedConfinement, x::AbstractVector{Float64}) = x[2]^4
PathIntegralMonteCarlo.is_confining(::UnsizedConfinement, d::Integer) = d == 2

struct OpenSoftPair <: PathIntegralMonteCarlo.AbstractPairPotential
    V0::Float64
    σ::Float64
end
PathIntegralMonteCarlo.pair_potential(V::OpenSoftPair, r::Float64) = V.V0 * exp(-r^2 / (2 * V.σ^2))
PathIntegralMonteCarlo.pair_potential_derivative(V::OpenSoftPair, r::Float64) = -(r / V.σ^2) * V.V0 * exp(-r^2 / (2 * V.σ^2))
PathIntegralMonteCarlo.pair_potential_second_derivative(V::OpenSoftPair, r::Float64) = ((r^2 / V.σ^2) - 1.0) / V.σ^2 * V.V0 * exp(-r^2 / (2 * V.σ^2))
PathIntegralMonteCarlo.has_gradient(::OpenSoftPair) = true
PathIntegralMonteCarlo.has_hessian(::OpenSoftPair) = true

# Exact 1D single-cycle trace Z_1(l), its β-derivative at fixed M, and its winding second moment
# A_1(l) on a periodic ring of length L (free particle) or an open harmonic axis of stiffness k.
function exact_free_ring_1d(l::Int, L::Float64, β::Float64, λ::Float64)
    nmax = max(20, ceil(Int, sqrt(80.0 / (l * β * λ)) * L / (2π)) + 5)
    z, dz = 0.0, 0.0
    for n in -nmax:nmax
        k2 = (2π * n / L)^2
        e = exp(-l * β * λ * k2)
        z += e
        dz -= l * λ * k2 * e
    end
    wmax = max(20, ceil(Int, sqrt(80.0 * 4 * λ * l * β) / L) + 5)
    pref = L / sqrt(4π * λ * l * β)
    aw = 0.0
    for w in -wmax:wmax
        aw += (w * w) * exp(-(w * L)^2 / (4 * λ * l * β))
    end
    return z, dz, pref * aw
end

function exact_harmonic_1d_finite_M(l::Int, k::Float64, M::Int, β::Float64, λ::Float64, action::PathIntegralMonteCarlo.AbstractAction)
    τ = β / M
    ω = sqrt(2 * λ * k)
    P = l * M
    if action isa Chin
        φs = chin_cell_angles(P, true)
        z = exp(chin_mode_lnz(φs, τ, ω, action))
        return z, -z * chin_mode_energy(φs, τ, ω, M, action)
    end
    a0 = 0.5 * τ * ω
    if action isa Primitive
        α = a0
        dα_da0 = 1.0
    elseif action isa TakahashiImada
        fac = sqrt(1.0 + a0^2 / 3.0)
        α = a0 * fac
        dα_da0 = (1.0 + 2.0 * a0^2 / 3.0) / fac
    else
        error("exact_harmonic_1d_finite_M supports Primitive, TakahashiImada and Chin")
    end
    θ = P * asinh(α)
    z = 1.0 / (2.0 * sinh(θ))
    dθ_dβ = 0.5 * l * ω * dα_da0 / sqrt(1.0 + α^2)
    dz = -z * coth(θ) * dθ_dβ
    return z, dz
end

# Exact finite-M canonical Landsberg recursion for N ideal bosons in a separable cell
# (each axis either periodic free or open harmonic).
function exact_separable_canonical(N::Int, cell::Box, k::Float64, M::Int, β::Float64, λ::Float64, action = Primitive())
    D = ndims(cell)
    Z = zeros(N + 1)
    dZ = zeros(N + 1)
    W = [zeros(N + 1) for _ in 1:D]
    Z[1] = 1.0
    for m in 1:N
        sZ, sdZ = 0.0, 0.0
        sW = zeros(D)
        for l in 1:m
            z1 = zeros(D)
            dz1 = zeros(D)
            aw1 = zeros(D)
            for d in 1:D
                if is_periodic(cell, d)
                    z1[d], dz1[d], aw1[d] = exact_free_ring_1d(l, box_length(cell, d), β, λ)
                else
                    z1[d], dz1[d] = exact_harmonic_1d_finite_M(l, k, M, β, λ, action)
                end
            end
            zc = prod(z1)
            dzc = sum(dz1[d] * (zc / z1[d]) for d in 1:D)
            idx = m - l + 1
            sZ += zc * Z[idx]
            sdZ += dzc * Z[idx] + zc * dZ[idx]
            for d in 1:D
                if is_periodic(cell, d)
                    sW[d] += (aw1[d] * (zc / z1[d])) * Z[idx] + zc * W[d][idx]
                end
            end
        end
        Z[m + 1] = sZ / m
        dZ[m + 1] = sdZ / m
        for d in 1:D
            W[d][m + 1] = sW[d] / m
        end
    end
    E = -dZ[N + 1] / Z[N + 1]
    w2 = [is_periodic(cell, d) ? W[d][N + 1] / Z[N + 1] : 0.0 for d in 1:D]
    ρs_axis = [is_periodic(cell, d) ? box_length(cell, d)^2 * w2[d] / (2 * λ * β * N) : 0.0 for d in 1:D]
    nper = count(d -> is_periodic(cell, d), 1:D)
    ρs = nper > 0 ? sum(ρs_axis) / nper : 0.0
    return (; E, w2, w2_total = sum(w2), ρs_axis, ρs)
end

# The density matrices of a cycle of `l` particles along one axis, for l = 1..N, as matrices on a grid of `points` midpoints
# over `side`: the l M-th powers of the matrix of one link, on a ring of that length or in a harmonic well of stiffness `k`.
function axis_cycles(N::Int, M::Int, τ::Float64, λ::Float64, side::Float64, points::Int; k::Float64 = 0.0)
    Δ = side / points
    x = range(-side / 2 + Δ / 2; step = Δ, length = points)
    images = k > 0 ? (0:0) : (-8:8)
    link = [sum(exp(-(a - b + w * side)^2 / (4λ * τ)) for w in images) * exp(-τ * k * (a^2 + b^2) / 4) * Δ / sqrt(4π * λ * τ) for a in x, b in x]
    return (; x, Δ, cycles = accumulate(*, fill(link^M, N)))
end
trace(A) = sum(A[i, i] for i in axes(A, 1))

# Z_{N-l}/Z_N for the cycles l = 1..N of N ideal bosons, from the traces `z1[l]` of one cycle
function cycle_weights(z1::Vector{Float64})
    N, Z = length(z1), [1.0]
    for m in 1:N
        push!(Z, sum(z1[l] * Z[m - l + 1] for l in 1:m) / m)
    end
    return [Z[N - l + 1] / Z[N + 1] for l in 1:N]
end

# Exact finite-M grand-canonical ⟨N⟩, ⟨δN²⟩ and ⟨E⟩ for ideal bosons in a separable cell.
function exact_separable_grand_canonical(cell::Box, k::Float64, μ::Float64, M::Int, β::Float64, λ::Float64, action = Primitive())
    D = ndims(cell)
    N_mean = 0.0
    N_variance = 0.0
    E_mean = 0.0
    for l in 1:200
        z1 = zeros(D)
        dz1 = zeros(D)
        for d in 1:D
            if is_periodic(cell, d)
                z1[d], dz1[d], _ = exact_free_ring_1d(l, box_length(cell, d), β, λ)
            else
                z1[d], dz1[d] = exact_harmonic_1d_finite_M(l, k, M, β, λ, action)
            end
        end
        zc = prod(z1)
        dzc = sum(dz1[d] * (zc / z1[d]) for d in 1:D)
        fug = exp(l * β * μ)
        termN = fug * zc
        termE = -fug * dzc / l
        N_mean += termN
        N_variance += l * termN
        E_mean += termE
        abs(termN) < 1.0e-15 * max(1.0, N_mean) && abs(termE) < 1.0e-15 * max(1.0, abs(E_mean)) && break
    end
    return (; N = N_mean, variance = N_variance, E = E_mean)
end

@testset "Box(Open()) follows the trajectory of a large periodic Box" begin
    # On a trapped system where periodic images vanish (L = 50 >> 6σ, with 1e-3 * L/2 < step < L/2),
    # Box(Open()) and Box(Periodic(50.0)) take the same decisions: the trajectories agree
    # up to the rounding of the image shift, which the open axis does not have.
    for (dim, act) in ((2, Primitive()), (2, TakahashiImada()), (3, Chin()))
        s_open = System(HarmonicTrap(1.0); N = 3, M = 6, β = 1.0, cell = Box(Open(); dim), action = act, seed = 42)
        s_huge = System(HarmonicTrap(1.0); N = 3, M = 6, β = 1.0, cell = Box(Periodic(50.0); dim), action = act, seed = 42)
        @test positions(s_open) ≈ positions(s_huge) atol = 1.0e-12
        @test permutation(s_open) == permutation(s_huge)

        m_open = canonical_moves(s_open)
        m_huge = canonical_moves(s_huge)
        thermalise!(s_open, m_open; steps = 500)
        thermalise!(s_huge, m_huge; steps = 500)
        @test positions(s_open) ≈ positions(s_huge) atol = 1.0e-12
        @test permutation(s_open) == permutation(s_huge)

        e_open = (ThermodynamicEnergy(s_open), VirialEnergy(s_open), CentroidVirialEnergy(s_open))
        e_huge = (ThermodynamicEnergy(s_huge), VirialEnergy(s_huge), CentroidVirialEnergy(s_huge))
        measure!(s_open, m_open, e_open; steps = 500, every = 10)
        measure!(s_huge, m_huge, e_huge; steps = 500, every = 10)
        @test positions(s_open) ≈ positions(s_huge) atol = 1.0e-12
        @test estimate(e_open[1]).mean ≈ estimate(e_huge[1]).mean rtol = 1.0e-10
        @test estimate(e_open[2]).mean ≈ estimate(e_huge[2]).mean rtol = 1.0e-10
        @test estimate(e_open[3]).mean ≈ estimate(e_huge[3]).mean rtol = 1.0e-10
        @test check_invariants(s_open)
    end
end

@testset "Exact finite-M harmonic trap on open 2D and 3D cells" begin
    # 2D canonical Primitive + TakahashiImada + EventChainDisplace + MultiTryDisplace
    for (act, extra_moves) in (
            (Primitive(), ()),
            (TakahashiImada(), (EventChainDisplace(1.0),)),
            (Primitive(), (MultiTryDisplace(0.8; trials = 4),)),
        )
        cell2 = Box(Open(); dim = 2)
        s = System(HarmonicTrap(1.0); N = 3, M = 8, β = 1.5, cell = cell2, action = act, seed = 101)
        moves = (canonical_moves(s)..., extra_moves...)
        thermalise!(s, moves; steps = 40_000)
        obs = (
            ThermodynamicEnergy(s),
            VirialEnergy(s),
            CentroidVirialEnergy(s),
            SpecificHeat(s),
            PairDistance(s; nbins = 20),
            RotationalSuperfluidFraction(s; nbins = 20),
        )
        measure!(s, moves, obs; steps = 200_000, every = 20)
        ex = exact_separable_canonical(3, cell2, 1.0, 8, 1.5, 0.5, act)
        for o in obs[1:3]
            r = estimate(o)
            @test abs(r.mean - ex.E) <= 4.0 * r.error
        end
        @test isfinite(estimate(obs[4]).mean)
        @test isfinite(estimate(obs[5]).mean)
        @test isfinite(estimate(obs[6]).mean)
        @test check_invariants(s)
    end

    # 3D grand-canonical harmonic trap on Box(Open(); dim = 3) with worm_moves and G-sector observables
    cell3 = Box(Open(); dim = 3)
    μ = 0.2
    s_gc = System(
        HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = cell3,
        ensemble = GrandCanonical(μ; capacity = 16), seed = 202,
    )
    m_gc = worm_moves(s_gc)
    thermalise!(s_gc, m_gc; steps = 60_000)
    obs_gc = (
        ThermodynamicEnergy(s_gc),
        VirialEnergy(s_gc),
        CentroidVirialEnergy(s_gc),
        ParticleNumber(s_gc),
        OneBodyDensityMatrix(s_gc, m_gc; nbins = 12),
        RegionDensityMatrix(s_gc, m_gc, [Shell([0.0, 0.0, 0.0]; rmax = 1.5), Shell([0.0, 0.0, 0.0]; rmin = 1.5, rmax = 3.0)]),
        RegionDensityMatrix(s_gc, m_gc, OscillatorBasis(; length = 1.0, nmax = 1)),
        Compressibility(s_gc),
    )
    measure!(s_gc, m_gc, obs_gc; steps = 300_000, every = 20)
    ex_gc = exact_separable_grand_canonical(cell3, 1.0, μ, 6, 1.0, 0.5, Primitive())
    rE = estimate(obs_gc[1])
    rV = estimate(obs_gc[2])
    rCV = estimate(obs_gc[3])
    rN = estimate(obs_gc[4])
    @test abs(rE.mean - ex_gc.E) <= 4.0 * rE.error
    @test abs(rV.mean - ex_gc.E) <= 4.0 * rV.error
    @test abs(rCV.mean - ex_gc.E) <= 4.0 * rCV.error
    @test abs(rN.mean - ex_gc.N) <= 4.0 * rN.error
    @test all(isfinite, distribution(obs_gc[5]).mean)
    @test all(isfinite, distribution(obs_gc[6]).mean)
    @test all(isfinite, distribution(obs_gc[7]).mean)
    κ = estimate(obs_gc[8]) # no periodic side: V = 1
    @test abs(κ.mean - ex_gc.variance / ex_gc.N^2) <= 4.0 * κ.error
    @test check_invariants(s_gc)
end

@testset "Exact finite-M mixed cells: 2D strip, 3D slab, and 3D tube" begin
    # 2D strip: Periodic(L) along x, Open() with harmonic confinement along y
    strip = Box(Periodic(3.5), Open())
    V_strip = HarmonicTrap(0.0, 1.0)
    @test !is_confining(V_strip, 1) && is_confining(V_strip, 2)
    s_strip = System(V_strip; N = 3, M = 6, β = 1.5, cell = strip, seed = 301)
    m_strip = (canonical_moves(s_strip)..., Wind())
    thermalise!(s_strip, m_strip; steps = 50_000)
    obs_strip = (
        ThermodynamicEnergy(s_strip),
        CentroidVirialEnergy(s_strip),
        WindingNumber(s_strip),
        WindingNumber(s_strip; axis = 1),
        WindingSuperfluidFraction(s_strip),
        WindingSuperfluidFraction(s_strip; axis = 1),
        Density(s_strip; nbins = 6, window = 3.0),
        WindingSuperfluidFraction(s_strip, Cells(6); window = 3.0),
    )
    measure!(s_strip, m_strip, obs_strip; steps = 250_000, every = 20)
    ex_strip = exact_separable_canonical(3, strip, 1.0, 6, 1.5, 0.5, Primitive())
    @test abs(estimate(obs_strip[1]).mean - ex_strip.E) <= 4.0 * estimate(obs_strip[1]).error
    @test abs(estimate(obs_strip[2]).mean - ex_strip.E) <= 4.0 * estimate(obs_strip[2]).error
    @test estimate(obs_strip[3]).mean === estimate(obs_strip[4]).mean
    @test abs(estimate(obs_strip[3]).mean - ex_strip.w2[1]) <= 4.0 * estimate(obs_strip[3]).error
    @test estimate(obs_strip[5]).mean === estimate(obs_strip[6]).mean
    @test abs(estimate(obs_strip[5]).mean - ex_strip.ρs_axis[1]) <= 4.0 * estimate(obs_strip[5]).error
    # along the open axis, over a window that leaves beads out: the density and the winding of the cycles that pass there
    well = axis_cycles(3, 6, 0.25, 0.5, 12.0, 480; k = 1.0)
    ring = [exact_free_ring_1d(l, 3.5, 1.5, 0.5) for l in 1:3]
    weights = cycle_weights([ring[l][1] * trace(well.cycles[l]) for l in 1:3])
    in_row(l, i) = sum(well.cycles[l][a, a] for a in eachindex(well.x) if -1.5 + (i - 1) / 2 < well.x[a] < -1.5 + i / 2)
    exact_n = [sum(weights[l] * ring[l][1] * in_row(l, i) for l in 1:3) for i in 1:6]
    exact_w = [3.5^2 / (2 * 0.5 * 1.5) * sum(weights[l] / l * ring[l][3] * in_row(l, i) for l in 1:3) for i in 1:6]
    dn, dw = distribution(obs_strip[7]), distribution(obs_strip[8])
    @test last.(dn.axes) ≈ [3.5, 3.0] .* (5 / 12)
    rows = [(6 * (i - 1) + 1):(6i) for i in 1:6]
    for i in 1:6
        @test abs(sum(dn.mean[rows[i]]) * (3.5 * 3.0 / 36) - exact_n[i]) <= 4.5 * (3.5 * 3.0 / 36) * sqrt(6) * maximum(dn.error[rows[i]])
        @test abs(sum(dw.mean[rows[i]]) / 6 - exact_w[i] / exact_n[i]) <= 4.5 * maximum(dw.error[rows[i]])
    end
    for o in (obs_strip[7], obs_strip[8])
        outside = outside_fraction(o)
        @test abs(outside.mean - (1 - sum(exact_n) / 3)) <= 4.0 * outside.error
        @test occursin("3.5 × 3.0", repr(o)) && occursin("of the beads outside", repr(o))
    end
    @test sum(dn.mean) * (3.5 * 3.0 / 36) ≈ 3 * (1 - outside_fraction(obs_strip[7]).mean) rtol = 1.0e-12
    @test estimate(obs_strip[8]).mean === estimate(obs_strip[5]).mean
    @test check_invariants(s_strip)

    # 3D slab: Periodic(Lx), Periodic(Ly), Open() with harmonic confinement along z
    slab = Box(Periodic(3.0), Periodic(4.5), Open())
    V_slab = HarmonicTrap(0.0, 0.0, 1.0)
    for (act, seed) in ((Primitive(), 302), (Chin(), 304))
        s_slab = System(V_slab; N = 2, M = 6, β = 1.5, cell = slab, action = act, seed)
        m_slab = (canonical_moves(s_slab)..., Wind(), EventChainDisplace(1.0))
        thermalise!(s_slab, m_slab; steps = 50_000)
        obs_slab = (
            ThermodynamicEnergy(s_slab),
            CentroidVirialEnergy(s_slab),
            WindingSuperfluidFraction(s_slab),
            WindingSuperfluidFraction(s_slab; axis = 1),
            WindingSuperfluidFraction(s_slab; axis = 2),
        )
        measure!(s_slab, m_slab, obs_slab; steps = 250_000, every = 20)
        ex_slab = exact_separable_canonical(2, slab, 1.0, 6, 1.5, 0.5, act)
        @test abs(estimate(obs_slab[1]).mean - ex_slab.E) <= 4.0 * estimate(obs_slab[1]).error
        @test abs(estimate(obs_slab[2]).mean - ex_slab.E) <= 4.0 * estimate(obs_slab[2]).error
        @test abs(estimate(obs_slab[3]).mean - ex_slab.ρs) <= 4.0 * estimate(obs_slab[3]).error
        @test abs(estimate(obs_slab[4]).mean - ex_slab.ρs_axis[1]) <= 4.0 * estimate(obs_slab[4]).error
        @test abs(estimate(obs_slab[5]).mean - ex_slab.ρs_axis[2]) <= 4.0 * estimate(obs_slab[5]).error
        @test check_invariants(s_slab)
    end

    # 3D tube in GrandCanonical (the inserted tail is Gaussian on the open axes and uniform on the periodic one)
    tube = Box(Open(), Open(), Periodic(3.5))
    V_tube = HarmonicTrap(1.0, 1.0, 0.0)
    μ_tube = -0.3
    s_tube = System(
        V_tube; N = 2, M = 6, β = 1.0, cell = tube,
        ensemble = GrandCanonical(μ_tube; capacity = 16), seed = 303,
    )
    m_tube = worm_moves(s_tube)
    thermalise!(s_tube, m_tube; steps = 60_000)
    obs_tube = (
        ThermodynamicEnergy(s_tube),
        ParticleNumber(s_tube),
        WindingSuperfluidFraction(s_tube),
        WindingSuperfluidFraction(s_tube; axis = 3),
        CanonicalProjection(s_tube, WindingSuperfluidFraction(s_tube)),
        CanonicalProjection(s_tube, WindingSuperfluidFraction(s_tube; axis = 3)),
        Compressibility(s_tube),
    )
    measure!(s_tube, m_tube, obs_tube; steps = 300_000, every = 20)
    ex_tube = exact_separable_grand_canonical(tube, 1.0, μ_tube, 6, 1.0, 0.5, Primitive())
    @test abs(estimate(obs_tube[1]).mean - ex_tube.E) <= 4.0 * estimate(obs_tube[1]).error
    @test abs(estimate(obs_tube[2]).mean - ex_tube.N) <= 4.0 * estimate(obs_tube[2]).error
    @test estimate(obs_tube[3]).mean === estimate(obs_tube[4]).mean
    @test isequal(distribution(obs_tube[5]).mean, distribution(obs_tube[6]).mean)
    κ = estimate(obs_tube[7]) # per length of the tube
    @test abs(κ.mean - 3.5 * ex_tube.variance / ex_tube.N^2) <= 4.0 * κ.error
    @test check_invariants(s_tube)
end

@testset "Exact finite-M density matrix in cells over a window" begin
    # two bosons on a strip, in 4 × 4 cells over a window that leaves beads out
    s = System(HarmonicTrap(0.0, 1.0); N = 2, M = 6, β = 1.5, cell = Box(Periodic(3.0), Open()), seed = 305)
    m = worm_moves(s)
    ρ = RegionDensityMatrix(s, m, Cells(4); window = (4.0,))
    thermalise!(s, m; steps = 60_000)
    measure!(s, m, (ρ,); steps = 1_500_000, every = 10)
    ring = axis_cycles(2, 6, 0.25, 0.5, 3.0, 120)
    well = axis_cycles(2, 6, 0.25, 0.5, 12.0, 480; k = 1.0)
    weights = cycle_weights([trace(ring.cycles[l]) * trace(well.cycles[l]) for l in 1:2])
    # ∫∫ over two cells of one axis, over the square root of their sizes
    element(axis, l, width, a, b) = sum(
        axis.cycles[l][i, j] * axis.Δ / width for i in eachindex(axis.x), j in eachindex(axis.x)
            if 0 < axis.x[i] + 2width - (a - 1) * width < width && 0 < axis.x[j] + 2width - (b - 1) * width < width
    )
    along_ring = [element(ring, l, 0.75, a, b) for a in 1:4, b in 1:4, l in 1:2]
    along_well = [element(well, l, 1.0, a, b) for a in 1:4, b in 1:4, l in 1:2]
    exact = [sum(weights[l] * along_ring[a, b, l] * along_well[c, d, l] for l in 1:2) / 2 for a in 1:4, c in 1:4, b in 1:4, d in 1:4]
    exact = reshape(exact, 16, 16)
    measured = distribution(ρ)
    z = [(measured.mean[k, l] - exact[k, l]) / measured.error[k, l] for l in 1:16 for k in 1:l]
    @test maximum(abs, z) <= 5.0
    @test sum(abs2, z) / length(z) <= 2.0
    outside = outside_fraction(ρ)
    held = sum(weights[l] * trace(ring.cycles[l]) * sum(well.cycles[l][i, i] for i in eachindex(well.x) if abs(well.x[i]) < 2) for l in 1:2) / 2
    @test abs(outside.mean - (1 - held)) <= 4.0 * outside.error
end

@testset "EventChainDisplace on open 1D/2D/3D interactions and coupled forces" begin
    # 1D open trap with HardRodInteraction and LiebLinigerInteraction (tests 1D open min_image_axis)
    for U1 in (HardRodInteraction(0.25), LiebLinigerInteraction(2.0))
        s1 = System(HarmonicTrap(1.0), U1; N = 3, M = 6, β = 1.0, cell = Box(Open()), seed = 401)
        m1 = (EventChainDisplace(1.0), Reshape(3))
        thermalise!(s1, m1; steps = 1_000)
        @test check_invariants(s1)
    end

    # 2D open trap with ContactInteraction (tabulated propagator) and InverseSquareInteraction
    for U2 in (ContactInteraction(1.0; rmax = 2.0, ngrid = 20), InverseSquareInteraction(0.5))
        s2 = System(HarmonicTrap(1.0), U2; N = 3, M = 6, β = 1.0, cell = Box(Open(); dim = 2), seed = 402)
        m2 = (EventChainDisplace(1.5), Reshape(3), Permute(3))
        thermalise!(s2, m2; steps = 1_000)
        @test check_invariants(s2)
    end

    # 2D open trap with TabulatedPairPotential + TakahashiImada (coupled fourth-order forces!)
    rs = collect(range(0.0, 3.0; length = 61))
    vs = [1.5 * exp(-r^2 / (2 * 0.8^2)) for r in rs]
    U_prim = PrimitivePairInteraction(TabulatedPairPotential(rs, vs); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
    s_ti = System(HarmonicTrap(1.0), U_prim; N = 3, M = 6, β = 1.0, cell = Box(Open(); dim = 2), action = TakahashiImada(), seed = 403)
    s_ref = System(HarmonicTrap(1.0), U_prim; N = 3, M = 6, β = 1.0, cell = Box(Open(); dim = 2), action = TakahashiImada(), seed = 404)
    m_ec = (EventChainDisplace(1.2), Reshape(3), Permute(3))
    m_ref = canonical_moves(s_ref)
    thermalise!(s_ti, m_ec; steps = 20_000)
    thermalise!(s_ref, m_ref; steps = 20_000)
    e_ec = ThermodynamicEnergy(s_ti)
    e_ref = ThermodynamicEnergy(s_ref)
    measure!(s_ti, m_ec, (e_ec,); steps = 80_000, every = 20)
    measure!(s_ref, m_ref, (e_ref,); steps = 80_000, every = 20)
    r1, r2 = estimate(e_ec), estimate(e_ref)
    @test abs(r1.mean - r2.mean) <= 4.0 * hypot(r1.error, r2.error)
    @test check_invariants(s_ti)

    # Open-axis coupled-force horizon independence (including s_hor = Inf)
    rng_h = Xoshiro(405)
    found = same = 0
    smax = 12.0
    for p in 1:nparticles(s_ti), α in 1:2, dir in (-1.0, 1.0)
        for _ in 1:10
            key = rand(rng_h, UInt64)
            d = force_event_distance(s_ti, p, α, dir, smax, key)
            d < smax || continue
            found += 1
            same += all(
                h -> force_event_distance(s_ti, p, α, dir, h, key) === d,
                (d + 1.0e-5, d + 1.0e-3, 0.5 * (d + smax), Inf),
            )
        end
    end
    @test found > 8
    @test same == found
end

@testset "Clamped open-axis CellList vs Scan parity (including far outliers)" begin
    U_cut = PairPotentialInteraction(OpenSoftPair(1.5, 0.5); rmax = 1.4, ngrid = 20, nangle = 6, nsquare = 6)
    geoms = (
        ("open 2D trap", HarmonicTrap(0.05), Box(Open(); dim = 2)),
        ("mixed 2D strip with HarmonicTrap", HarmonicTrap(0.05), Box(Periodic(14.0), Open())),
        ("2D strip", HarmonicTrap(0.0, 0.05), Box(Periodic(14.0), Open())),
        ("3D slab", HarmonicTrap(0.0, 0.0, 0.05), Box(Periodic(12.0), Periodic(14.0), Open())),
        ("3D tube", HarmonicTrap(0.05, 0.05, 0.0), Box(Open(), Open(), Periodic(14.0))),
    )
    for (_, V, b) in geoms
        # Build matching systems with CellPath.Cells and CellPath.Scan
        s_cells = System(V, U_cut; N = 20, M = 6, β = 0.8, cell = b, cell_slots = 20, cell_path = CellPath.Cells, seed = 501)
        s_scan = System(V, U_cut; N = 20, M = 6, β = 0.8, cell = b, cell_slots = 20, cell_path = CellPath.Scan, seed = 501)
        @test cells_ready(s_cells)
        @test positions(s_cells) == positions(s_scan)

        # Verify bit-identical trajectories across canonical moves and EventChainDisplace
        m_cells = (canonical_moves(s_cells)..., EventChainDisplace(2.0))
        m_scan = (canonical_moves(s_scan)..., EventChainDisplace(2.0))
        reset_query_paths!(s_cells)
        thermalise!(s_cells, m_cells; steps = 800)
        thermalise!(s_scan, m_scan; steps = 800)
        @test positions(s_cells) == positions(s_scan)
        @test permutation(s_cells) == permutation(s_scan)
        qp = query_paths(s_cells)
        @test qp.near.cells > 0
        @test qp.slab.cells > 0
        @test check_invariants(s_cells)

        dim = ndims(b)
        for p in (1, 2, 3)
            c_pt = vec(positions(s_cells)[:, 1, p])
            @test near_worldlines(s_cells, c_pt; radius = 1.5) == near_worldlines(s_scan, c_pt; radius = 1.5)
            pc_c = partner_candidates(s_cells, c_pt; slice = 2, time = 0.4, radius = 2.0)
            pc_s = partner_candidates(s_scan, c_pt; slice = 2, time = 0.4, radius = 2.0)
            @test pc_c.labels == pc_s.labels
            @test pc_c.logweights == pc_s.logweights
            for α in 1:dim, dir in (-1.0, 1.0)
                h = is_periodic(b, α) ? 0.25 * box_length(b, α) : 4.0
                sc_c = slab_candidates(s_cells, p; axis = α, direction = dir, horizon = h)
                sc_s = slab_candidates(s_scan, p; axis = α, direction = dir, horizon = h)
                @test issubset(sc_s, sc_c)
            end
        end
    end

    # Tempering across different β on an open cell with active CellList (tests different cells.half
    # across rungs during configuration swaps).
    s_t1 = System(HarmonicTrap(0.05), U_cut; N = 16, M = 6, β = 0.5, cell = Box(Open(); dim = 2), cell_path = CellPath.Cells, seed = 561)
    s_t2 = System(HarmonicTrap(0.05), U_cut; N = 16, M = 6, β = 1.5, cell = Box(Open(); dim = 2), cell_path = CellPath.Cells, seed = 562)
    t_open = Tempering([s_t1, s_t2], [canonical_moves(s_t1), canonical_moves(s_t2)]; seed = 563)
    thermalise!(t_open; steps = 200, swap_every = 20, executor = SerialEx())
    @test check_invariants(s_t1)
    @test check_invariants(s_t2)

    # Explicit far-outlier parity test on an open 2D cell using initial_extent = 20 * σ
    # (guaranteed to populate both clamped edge bins 0 and ncells - 1 far beyond ±6σ!).
    V_out = HarmonicTrap(1.0)
    b_out = Box(Open(); dim = 2)
    σ_out = cloud_size(V_out, 0.5, 1.0)
    ext_far = 20.0 * σ_out
    s_oc = System(V_out, U_cut; N = 24, M = 6, β = 1.0, cell = b_out, initial_extent = ext_far, cell_slots = 24, cell_path = CellPath.Cells, seed = 555)
    s_os = System(V_out, U_cut; N = 24, M = 6, β = 1.0, cell = b_out, initial_extent = ext_far, cell_slots = 24, cell_path = CellPath.Scan, seed = 555)
    @test cells_ready(s_oc)
    @test maximum(abs, positions(s_oc)) > 8.0 * σ_out
    reset_query_paths!(s_oc)
    for p in 1:24
        pt = vec(positions(s_oc)[:, 1, p])
        @test near_worldlines(s_oc, pt; radius = 2.5) == near_worldlines(s_os, pt; radius = 2.5)
        pc_c = partner_candidates(s_oc, pt; slice = 2, time = 0.5, radius = 3.0)
        pc_s = partner_candidates(s_os, pt; slice = 2, time = 0.5, radius = 3.0)
        @test pc_c.labels == pc_s.labels
        @test pc_c.logweights == pc_s.logweights
        for α in 1:2, dir in (-1.0, 1.0)
            sc_c = slab_candidates(s_oc, p; axis = α, direction = dir, horizon = 6.0)
            sc_s = slab_candidates(s_os, p; axis = α, direction = dir, horizon = 6.0)
            @test issubset(sc_s, sc_c)
        end
    end
    qp_out = query_paths(s_oc)
    @test qp_out.near.cells == 24 && qp_out.near.scan == 0
    @test qp_out.partner.cells == 24 && qp_out.partner.scan == 0
    @test qp_out.slab.cells == 96 && qp_out.slab.scan == 0
    # Evolve the outlier configuration with Displace, Reshape, Permute, and EventChainDisplace
    m_oc = (Displace(2.0), Reshape(3), Permute(3), EventChainDisplace(4.0))
    m_os = (Displace(2.0), Reshape(3), Permute(3), EventChainDisplace(4.0))
    thermalise!(s_oc, m_oc; steps = 600)
    thermalise!(s_os, m_os; steps = 600)
    @test positions(s_oc) == positions(s_os)
    @test permutation(s_oc) == permutation(s_os)
    @test check_invariants(s_oc)
end

@testset "Detailed balance (log_ratios), log_weight derivatives, and state I/O on open/mixed cells" begin
    # 1. log_ratios exact check for all moves on open and mixed cells (including the inserted tail in GC)
    s_mix_gc = System(
        HarmonicTrap(0.0, 1.0),
        PrimitivePairInteraction(OpenSoftPair(0.8, 0.7); rmax = 2.5, cutoff = CutoffMode.ShiftedForce);
        N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0), Open()),
        ensemble = GrandCanonical(0.2; capacity = 8), seed = 601,
    )
    wm_mix = worm_moves(s_mix_gc)
    thermalise!(s_mix_gc, wm_mix; steps = 500)
    oc = first(filter(m -> m isa OpenClose, wm_mix))
    ar = first(filter(m -> m isa AdvanceRecede, wm_mix))
    sw = first(filter(m -> m isa Swap, wm_mix))
    sw_val = sector_weight(oc)
    for mv in (Displace(0.4), MultiTryDisplace(0.4; trials = 4), Reshape(3), Permute(3), Wind())
        # attempts until 30 possible proposals: an exchange partner is rarely in reach
        checked = attempts = 0
        while checked < 30 && attempts < 3_000
            attempts += 1
            # through the G sector to another configuration: in a single one an exchange may have no partner in reach
            to_sector!(s_mix_gc, wm_mix, Sector.G)
            to_sector!(s_mix_gc, wm_mix, Sector.Z)
            plan = propose!(mv, s_mix_gc, Solo(s_mix_gc))
            if is_possible(plan)
                r = log_ratios(mv, s_mix_gc, plan)
                @test isapprox(r.target + r.proposal, log_acceptance(plan); atol = 1.0e-10, rtol = 1.0e-10)
                if isfinite(r.target)
                    lw0 = log_weight(s_mix_gc; sector_weight = sw_val)
                    accept!(mv, s_mix_gc, plan)
                    lw1 = log_weight(s_mix_gc; sector_weight = sw_val)
                    @test isapprox(r.target, lw1 - lw0; atol = 1.0e-9 * max(1.0, abs(lw0)), rtol = 1.0e-9)
                    checked += 1
                else
                    reject!(mv, s_mix_gc, plan)
                end
            end
        end
        @test checked == 30
        @test check_invariants(s_mix_gc)
    end
    # OpenClose (Z -> G and G -> Z, including Insert and Remove), AdvanceRecede, Swap
    inserted = removed = 0
    for (target_sector, mv) in ((Sector.Z, oc), (Sector.G, oc), (Sector.G, ar), (Sector.G, sw))
        checked = 0
        for _ in 1:80
            sector(s_mix_gc) == target_sector || to_sector!(s_mix_gc, wm_mix, target_sector)
            plan = propose!(mv, s_mix_gc, Solo(s_mix_gc))
            if is_possible(plan)
                r = log_ratios(mv, s_mix_gc, plan)
                @test isapprox(r.target + r.proposal, log_acceptance(plan); atol = 1.0e-10, rtol = 1.0e-10)
                if isfinite(r.target)
                    n0 = nparticles(s_mix_gc)
                    lw0 = log_weight(s_mix_gc; sector_weight = sw_val)
                    accept!(mv, s_mix_gc, plan)
                    n1 = nparticles(s_mix_gc)
                    lw1 = log_weight(s_mix_gc; sector_weight = sw_val)
                    @test isapprox(r.target, lw1 - lw0; atol = 1.0e-9 * max(1.0, abs(lw0)), rtol = 1.0e-9)
                    n1 > n0 && (inserted += 1)
                    n1 < n0 && (removed += 1)
                    checked += 1
                else
                    reject!(mv, s_mix_gc, plan)
                end
            else   # to another configuration: in a single one a Swap may have no partner in reach
                to_sector!(s_mix_gc, wm_mix, target_sector == Sector.Z ? Sector.G : Sector.Z)
            end
        end
        @test checked >= 20
        @test check_invariants(s_mix_gc)
    end
    @test inserted > 0
    @test removed > 0

    # 2. Central-difference log_weight vs ThermodynamicEnergy / VirialEnergy / CentroidVirialEnergy
    U_soft = PrimitivePairInteraction(OpenSoftPair(1.0, 0.8); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
    for act in (Primitive(), TakahashiImada(), Chin())
        s = System(HarmonicTrap(1.0), U_soft; N = 3, M = 6, β = 1.2, cell = Box(Open(); dim = 2), action = act, seed = 602)
        thermalise!(s, canonical_moves(s); steps = 200)
        τ = timestep(s)
        h = 1.0e-6 * τ
        e_fd = -(log_weight(s; τ = τ + h) - log_weight(s; τ = τ - h)) / (2 * h * nslices(s))
        # ThermodynamicEnergy single sample via observe!
        te = ThermodynamicEnergy(s)
        ve = VirialEnergy(s)
        cve = CentroidVirialEnergy(s)
        observe!(te, s); observe!(te, s)
        observe!(ve, s); observe!(ve, s)
        observe!(cve, s); observe!(cve, s)
        @test isapprox(estimate(te).mean, e_fd; rtol = 1.0e-6, atol = 1.0e-6)
        # VirialEnergy: coordinate scaling x -> (β'/β)^(1/2) x about Centre.Origin
        hs = 1.0e-6
        dlogw_orig = (log_weight(s; scale = 1.0 + hs, about = Centre.Origin) - log_weight(s; scale = 1.0 - hs, about = Centre.Origin)) / (2 * hs)
        v_fd = e_fd - (ndims(cell(s)) * nparticles(s) * nslices(s) + dlogw_orig) / (2 * 1.2)
        @test isapprox(estimate(ve).mean, v_fd; rtol = 1.0e-6, atol = 1.0e-6)
        # CentroidVirialEnergy: coordinate scaling about Centre.Centroids (K cycles)
        perm = permutation(s)
        seen = falses(length(perm))
        K = 0
        for p in eachindex(perm)
            seen[p] && continue
            K += 1
            q = p
            while !seen[q]
                seen[q] = true
                q = perm[q]
            end
        end
        dlogw_cen = (log_weight(s; scale = 1.0 + hs, about = Centre.Centroids) - log_weight(s; scale = 1.0 - hs, about = Centre.Centroids)) / (2 * hs)
        cv_fd = e_fd - (ndims(cell(s)) * (nparticles(s) * nslices(s) - K) + dlogw_cen) / (2 * 1.2)
        @test isapprox(estimate(cve).mean, cv_fd; rtol = 1.0e-6, atol = 1.0e-6)
    end

    # 3. LinkImages on open axis returns exact (Δ, 0.0) without NaN
    g_open = LinkImages(Inf, 2.5)
    @test image_link(g_open, 1.25) === (1.25, 0.0)
    @test image_link(g_open, -3.5) === (-3.5, 0.0)

    # 4. State-file v9 round-trip with Open() and mixed cells
    for b in (Box(Open(); dim = 2), Box(Periodic(14.0), Open()))
        V = HarmonicTrap(1.0)
        s1 = System(V; N = 3, M = 6, β = 1.0, cell = b, seed = 603)
        m1 = canonical_moves(s1)
        o1 = (ThermodynamicEnergy(s1), VirialEnergy(s1))
        thermalise!(s1, m1; steps = 200)
        measure!(s1, m1, o1; steps = 100, every = 10)
        buf = IOBuffer()
        write_state(buf, s1, m1, o1)
        seekstart(buf)
        s2 = System(V; N = 3, M = 6, β = 1.0, cell = b, seed = 603)
        m2 = canonical_moves(s2)
        o2 = (ThermodynamicEnergy(s2), VirialEnergy(s2))
        read_state!(buf, s2, m2, o2)
        @test positions(s2) == positions(s1)
        @test permutation(s2) == permutation(s1)
        @test cell(s2) === cell(s1)
        @test check_invariants(s2)
        # Continuing both gives bit-identical evolution
        measure!(s1, m1, o1; steps = 100, every = 10)
        measure!(s2, m2, o2; steps = 100, every = 10)
        @test positions(s2) == positions(s1)
        @test estimate(o2[1]).mean === estimate(o1[1]).mean
    end
end

@testset "Boundary refusals on open and mixed cells" begin
    # Non-confining potentials on open axes
    for b in (Box(Open()), Box(Open(); dim = 2), Box(Periodic(8.0), Open()))
        @test_throws ArgumentError System(NoPotential(); N = 2, M = 6, β = 1.0, cell = b, seed = 1)
        @test_throws ArgumentError system_facts(NoPotential(); N = 2, M = 6, β = 1.0, cell = b, seed = 1)
        @test_throws ArgumentError System(HarmonicTrap(0.0); N = 2, M = 6, β = 1.0, cell = b, seed = 1)
    end
    @test_throws ArgumentError System(StandingWaves([1.0 => [2π / 4.0]]); N = 2, M = 6, β = 1.0, cell = Box(Open()), seed = 1)
    @test_throws ArgumentError System(OpticalLattice(1.0, [0.0, π / 2]); N = 2, M = 6, β = 1.0, cell = Box(Open(); dim = 2), seed = 1)
    @test_throws ArgumentError System(HarmonicTrap(1.0, 0.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(8.0), Open()), seed = 1)
    @test_throws ArgumentError System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Open(); dim = 2), initial_extent = Inf, seed = 1)
    # every open axis needs its own cloud size, also where another axis has one
    V_unsized = PotentialSum(HarmonicTrap(1.0, 0.0), UnsizedConfinement())
    @test cloud_size(V_unsized, 0.5, 1.0) == Inf
    @test_throws "open axis 2 requires a positive finite cloud_size" System(V_unsized; N = 2, M = 6, β = 1.0, cell = Box(Open(); dim = 2), initial_extent = 1.0, seed = 1)

    # An attractive harmonic pair needs k + Nκ > 0 on an open axis, up to the capacity
    trapped(κ, N; kwargs...) = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M = 6, β = 1.0, seed = 1, kwargs...)
    @test_throws ArgumentError trapped(-1.0, 2; cell = Box(Open()))
    @test_throws ArgumentError trapped(-1.0, 2; cell = Box(Periodic(12.0), Open()))
    @test_throws ArgumentError trapped(-0.3, 2; cell = Box(Open()), ensemble = GrandCanonical(0.0; capacity = 4))
    @test_throws ArgumentError system_facts(HarmonicTrap(1.0), HarmonicInteraction(-1.0); N = 2, M = 6, β = 1.0, cell = Box(Open()), seed = 1)
    @test trapped(-0.3, 2; cell = Box(Open())) isa System
    @test trapped(-1.0, 2; cell = Box(Periodic(12.0))) isa System

    # All-open cell: moves and observables that require periodic axes or finite box volume
    s_open = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Open(); dim = 2), seed = 701)
    s_open_gc = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Open(); dim = 2), ensemble = GrandCanonical(0.0; capacity = 6), seed = 702)
    m_open_gc = worm_moves(s_open_gc)
    @test_throws ArgumentError thermalise!(s_open, (canonical_moves(s_open)..., Wind()); steps = 10)
    @test_throws ArgumentError WindingNumber(s_open)
    @test_throws ArgumentError WindingNumber(s_open; axis = 1)
    @test_throws ArgumentError WindingSuperfluidFraction(s_open)
    @test_throws ArgumentError PairCorrelation(s_open)
    @test_throws ArgumentError StructureFactor(s_open)
    @test_throws ArgumentError DensityITCF(s_open)
    @test_throws ArgumentError GreensFunction(s_open_gc, m_open_gc)
    @test_throws ArgumentError CondensateFraction(s_open_gc, m_open_gc)
    @test_throws ArgumentError Pressure(s_open)
    @test_throws "at least one periodic axis" WindingSuperfluidFraction(s_open, Cells(4))
    # a window is one positive length for all open axes, or one for each; by default 12 cloud sizes of each axis
    for window in (0.0, Inf, (1.0,), (1.0, 2.0, 3.0), (1.0, -2.0))
        @test_throws ArgumentError Density(s_open; window)
    end
    s_aniso = System(HarmonicTrap(1.0, 4.0); N = 2, M = 6, β = 1.0, cell = Box(Open(); dim = 2), seed = 706)
    d_aniso = Density(s_aniso; nbins = 10)
    measure!(s_aniso, canonical_moves(s_aniso), (d_aniso,); steps = 100)
    @test last.(distribution(d_aniso).axes) ≈ [0.9 * 6 * cloud_size(HarmonicTrap(k), 0.5, 1.0) for k in (1.0, 4.0)]
    @test_throws ArgumentError PairDistance(s_open; rmax = Inf)
    @test_throws ArgumentError RotationalSuperfluidFraction(s_open; rmax = Inf)
    @test_throws ArgumentError OneBodyDensityMatrix(s_open_gc, m_open_gc; rmax = Inf)
    @test_throws ArgumentError Shell([0.0, 0.0]; rmax = Inf)

    # Mixed cell: open-axis winding refused, periodic-only observables refused, VirialEnergy refused for a strip
    s_strip = System(HarmonicTrap(0.0, 1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0), Open()), seed = 703)
    s_strip_gc = System(HarmonicTrap(0.0, 1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0), Open()), ensemble = GrandCanonical(0.0; capacity = 6), seed = 704)
    m_strip_gc = worm_moves(s_strip_gc)
    @test_throws ArgumentError WindingNumber(s_strip; axis = 2)
    @test_throws ArgumentError WindingSuperfluidFraction(s_strip; axis = 2)
    @test_throws ArgumentError VirialEnergy(s_strip)
    @test_throws ArgumentError Density(System(NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0)), seed = 1); window = 3.0)
    @test_throws ArgumentError PairCorrelation(s_strip)
    @test_throws ArgumentError StructureFactor(s_strip)
    @test_throws ArgumentError DensityITCF(s_strip)
    @test_throws ArgumentError GreensFunction(s_strip_gc, m_strip_gc)
    @test_throws ArgumentError CondensateFraction(s_strip_gc, m_strip_gc)
    @test_throws ArgumentError Pressure(s_strip)

    # a trap along one axis of a periodic box leaves no zero-momentum mode
    s_half_gc = System(HarmonicTrap(0.0, 1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = GrandCanonical(0.0; capacity = 6), seed = 705)
    @test_throws "zero-momentum mode" CondensateFraction(s_half_gc, worm_moves(s_half_gc))

    # Ewald interactions require 3D all-periodic or 2D+1D slab cells and refuse all-open and 1D-tube cells
    @test_throws ArgumentError System(HarmonicTrap(1.0), EwaldCoulombInteraction(1.0); N = 2, M = 6, β = 1.0, cell = Box(Open(); dim = 3), seed = 1)
    @test_throws ArgumentError System(HarmonicTrap(1.0), EwaldDipolarInteraction(1.0; rcore = 0.2); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0), Open(), Open()), seed = 1)
end
