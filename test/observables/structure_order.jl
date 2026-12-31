# Exact crystal values, rotational invariance, finite-M PIMC statistics, ensemble and executor
# consistency, checkpoint I/O, and zero hot-path allocations for `BondOrientationalOrder` (2D)
# and `SteinhardtOrder` (3D) (docs/derivations.md §48, ADR 0173). Public API only.
using LinearAlgebra: SymTridiagonal, dot, inv
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: HostLoop, copy_configuration!, observe!, pool!, slice_weights
include(joinpath(@__DIR__, "..", "helpers", "calibration.jl"))

function build_configuration(coords::AbstractMatrix{Float64}, M::Int)
    dim, N = size(coords)
    r = Array{Float64, 3}(undef, dim, M, N)
    for p in 1:N, j in 1:M, d in 1:dim
        r[d, j, p] = coords[d, p]
    end
    return r, collect(1:N)
end

function observe_static!(o, s, coords::AbstractMatrix{Float64}; nsamples::Int = 4)
    r, perm = build_configuration(coords, nslices(s))
    copy_configuration!(s, r, perm)
    for _ in 1:nsamples
        observe!(o, s)
    end
    return o
end

# 3D rotation matrix R = Rz(γ) * Ry(β) * Rx(α) ∈ SO(3).
function rotation_3d(α::Float64, β::Float64, γ::Float64)
    ca, sa = cos(α), sin(α)
    cb, sb = cos(β), sin(β)
    cg, sg = cos(γ), sin(γ)
    Rx = [1.0 0.0 0.0; 0.0 ca -sa; 0.0 sa ca]
    Ry = [cb 0.0 sb; 0.0 1.0 0.0; -sb 0.0 cb]
    Rz = [cg -sg 0.0; sg cg 0.0; 0.0 0.0 1.0]
    return Rz * Ry * Rx
end

@testset "Boundary validation" begin
    s1 = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 1)
    s2 = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 2)
    s2_one = System(NoPotential(); N = 1, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 3)
    s3 = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 4)
    s3_one = System(NoPotential(); N = 1, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 5)

    @test_throws ArgumentError BondOrientationalOrder(s1; rmax = 1.0)
    @test_throws ArgumentError BondOrientationalOrder(s3; rmax = 1.0)
    @test_throws ArgumentError BondOrientationalOrder(s2_one; rmax = 1.0)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = 0.0)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = -1.0)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = 3.1)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = NaN)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = 1.0, order = 0)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = 1.0, order = -4)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = 1.0, nbins = 0)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = 1.0, rmax_corr = 0.0)
    @test_throws ArgumentError BondOrientationalOrder(s2; rmax = 1.0, rmax_corr = 3.1)

    @test_throws ArgumentError SteinhardtOrder(s1; rmax = 1.0)
    @test_throws ArgumentError SteinhardtOrder(s2; rmax = 1.0)
    @test_throws ArgumentError SteinhardtOrder(s3_one; rmax = 1.0)
    @test_throws ArgumentError SteinhardtOrder(s3; rmax = 0.0)
    @test_throws ArgumentError SteinhardtOrder(s3; rmax = -1.0)
    @test_throws ArgumentError SteinhardtOrder(s3; rmax = 3.1)
    @test_throws ArgumentError SteinhardtOrder(s3; rmax = NaN)
    @test_throws ArgumentError SteinhardtOrder(s3; rmax = 1.0, l = 2)
    @test_throws ArgumentError SteinhardtOrder(s3; rmax = 1.0, l = 5)
    @test_throws ArgumentError SteinhardtOrder(s3; rmax = 1.0, l = 8)

    # Mismatched box or capacity refused by measure!
    s2_big = System(NoPotential(); N = 3, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed = 6)
    o2 = BondOrientationalOrder(s2; rmax = 1.5)
    @test_throws ArgumentError measure!(s2_big, canonical_moves(s2_big), (o2,); steps = 4, every = 2)

    s3_big = System(NoPotential(); N = 3, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 3), seed = 7)
    o3 = SteinhardtOrder(s3; rmax = 1.5)
    @test_throws ArgumentError measure!(s3_big, canonical_moves(s3_big), (o3,); steps = 4, every = 2)
end

@testset "2D BondOrientationalOrder exact crystal values and rotational invariance" begin
    # 2D square lattice: 4x4 periodic grid in L = 4.0, lattice spacing a = 1.0.
    coords_sq = Matrix{Float64}(undef, 2, 16)
    idx = 0
    for b in 0:3, a in 0:3
        idx += 1
        coords_sq[1, idx] = -2.0 + (a + 0.5)
        coords_sq[2, idx] = -2.0 + (b + 0.5)
    end
    s_sq = System(NoPotential(); N = 16, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 11)
    o4 = observe_static!(BondOrientationalOrder(s_sq; rmax = 1.2, order = 4, nbins = 20, rmax_corr = 2.0), s_sq, coords_sq)
    e4 = estimate(o4)
    @test e4.mean ≈ 1.0 atol = 1.0e-14
    @test e4.squared ≈ 1.0 atol = 1.0e-14
    @test e4.local_mean ≈ 1.0 atol = 1.0e-14
    @test e4.error == 0.0
    d4 = distribution(o4)
    occupied4 = findall(!isnan, d4.mean)
    @test !isempty(occupied4)
    @test all(i -> isapprox(d4.mean[i], 1.0; atol = 1.0e-14), occupied4)

    o6_sq = observe_static!(BondOrientationalOrder(s_sq; rmax = 1.2, order = 6, nbins = 20, rmax_corr = 2.0), s_sq, coords_sq)
    e6_sq = estimate(o6_sq)
    @test e6_sq.mean ≈ 0.0 atol = 1.0e-14
    @test e6_sq.squared ≈ 0.0 atol = 1.0e-14
    @test e6_sq.local_mean ≈ 0.0 atol = 1.0e-14
    @test all(v -> abs(v) < 1.0e-14, filter(!isnan, distribution(o6_sq).mean))

    # 2D triangular lattice: 19-particle hexagonal cluster (centre + 2 shells) in L = 20.0,
    # both unrotated and rotated by an arbitrary angle, plus a 7-particle cluster straddling
    # both periodic boundaries at (-L/2, -L/2).
    a1 = (1.0, 0.0)
    a2 = (0.5, sqrt(3.0) / 2.0)
    pts = NTuple{2, Float64}[]
    for i in -2:2, j in -2:2
        abs(i + j) <= 2 || continue
        push!(pts, (i * a1[1] + j * a2[1], i * a1[2] + j * a2[2]))
    end
    @test length(pts) == 19
    for angle in (0.0, 0.37)
        ca, sa = cos(angle), sin(angle)
        coords_tri = Matrix{Float64}(undef, 2, 19)
        for (k, (px, py)) in enumerate(pts)
            coords_tri[1, k] = ca * px - sa * py
            coords_tri[2, k] = sa * px + ca * py
        end
        s_tri = System(NoPotential(); N = 19, M = 4, β = 1.0, cell = Box(Periodic(20.0); dim = 2), seed = 12)
        o6 = observe_static!(BondOrientationalOrder(s_tri; rmax = 1.2, order = 6, nbins = 30, rmax_corr = 4.5), s_tri, coords_tri)
        e6 = estimate(o6)
        @test e6.mean ≈ 1.0 atol = 1.0e-14
        @test e6.squared ≈ 1.0 atol = 1.0e-14
        @test e6.local_mean ≈ 1.0 atol = 1.0e-14
        d6 = distribution(o6)
        occupied6 = findall(!isnan, d6.mean)
        @test length(occupied6) >= 5
        @test all(i -> isapprox(d6.mean[i], 1.0; atol = 1.0e-14), occupied6)
    end

    # Periodic boundary wrapping test: 7-particle triangular star centred near (-L/2, -L/2).
    Lwrap = 10.0
    wrap_coord(x) = mod(x + Lwrap / 2, Lwrap) - Lwrap / 2
    coords_wrap = Matrix{Float64}(undef, 2, 7)
    coords_wrap[:, 1] .= (-4.9, -4.8)
    for k in 0:5
        θ = k * π / 3 + 0.15
        coords_wrap[1, k + 2] = wrap_coord(-4.9 + cos(θ))
        coords_wrap[2, k + 2] = wrap_coord(-4.8 + sin(θ))
    end
    s_wrap = System(NoPotential(); N = 7, M = 4, β = 1.0, cell = Box(Periodic(Lwrap); dim = 2), seed = 13)
    o_wrap = observe_static!(BondOrientationalOrder(s_wrap; rmax = 1.2, order = 6, nbins = 10, rmax_corr = 2.5), s_wrap, coords_wrap)
    @test estimate(o_wrap).mean ≈ 1.0 atol = 1.0e-14
    @test estimate(o_wrap).local_mean ≈ 1.0 atol = 1.0e-14
end

@testset "3D SteinhardtOrder exact SC, BCC, FCC values and SO(3) invariance" begin
    # Exact analytical Steinhardt order parameters for first neighbour shells:
    q4_sc, q6_sc = sqrt(7.0 / 12.0), sqrt(1.0 / 8.0)
    q4_bcc, q6_bcc = sqrt(21.0) / 9.0, 4.0 * sqrt(2.0) / 9.0
    q4_fcc, q6_fcc = sqrt(21.0) / 24.0, 13.0 * sqrt(2.0) / 32.0

    # Simple Cubic (SC): 3x3x3 periodic lattice in L = 3.0, a = 1.0, d1 = 1.0, d2 = √2.
    coords_sc = Matrix{Float64}(undef, 3, 27)
    idx = 0
    for c in 0:2, b in 0:2, a in 0:2
        idx += 1
        coords_sc[1, idx] = -1.5 + (a + 0.5)
        coords_sc[2, idx] = -1.5 + (b + 0.5)
        coords_sc[3, idx] = -1.5 + (c + 0.5)
    end
    s_sc = System(NoPotential(); N = 27, M = 4, β = 1.0, cell = Box(Periodic(3.0); dim = 3), seed = 21)
    for (l, exact) in ((4, q4_sc), (6, q6_sc))
        o = observe_static!(SteinhardtOrder(s_sc; rmax = 1.2, l), s_sc, coords_sc)
        e = estimate(o)
        @test e.mean ≈ exact atol = 1.0e-14
        @test e.local_mean ≈ exact atol = 1.0e-14
        @test e.error == 0.0
    end

    # BCC: 3x3x3 conventional cells (54 atoms) in L = 3.0, a = 1.0, d1 = √3/2 ≈ 0.866, d2 = 1.0.
    coords_bcc = Matrix{Float64}(undef, 3, 54)
    idx = 0
    for c in 0:2, b in 0:2, a in 0:2, (bx, by, bz) in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
        idx += 1
        coords_bcc[1, idx] = -1.5 + a + bx + 0.25
        coords_bcc[2, idx] = -1.5 + b + by + 0.25
        coords_bcc[3, idx] = -1.5 + c + bz + 0.25
    end
    s_bcc = System(NoPotential(); N = 54, M = 4, β = 1.0, cell = Box(Periodic(3.0); dim = 3), seed = 22)
    for (l, exact) in ((4, q4_bcc), (6, q6_bcc))
        o = observe_static!(SteinhardtOrder(s_bcc; rmax = 0.93, l), s_bcc, coords_bcc)
        e = estimate(o)
        @test e.mean ≈ exact atol = 1.0e-14
        @test e.local_mean ≈ exact atol = 1.0e-14
    end

    # FCC: 2x2x2 conventional cells (32 atoms) in L = 2.0, a = 1.0, d1 = 1/√2 ≈ 0.707, d2 = 1.0.
    fcc_basis = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5))
    coords_fcc = Matrix{Float64}(undef, 3, 32)
    idx = 0
    for c in 0:1, b in 0:1, a in 0:1, (bx, by, bz) in fcc_basis
        idx += 1
        coords_fcc[1, idx] = -1.0 + a + bx + 0.1
        coords_fcc[2, idx] = -1.0 + b + by + 0.1
        coords_fcc[3, idx] = -1.0 + c + bz + 0.1
    end
    s_fcc = System(NoPotential(); N = 32, M = 4, β = 1.0, cell = Box(Periodic(2.0); dim = 3), seed = 23)
    for (l, exact) in ((4, q4_fcc), (6, q6_fcc))
        o = observe_static!(SteinhardtOrder(s_fcc; rmax = 0.85, l), s_fcc, coords_fcc)
        e = estimate(o)
        @test e.mean ≈ exact atol = 1.0e-14
        @test e.local_mean ≈ exact atol = 1.0e-14
    end

    # SO(3) rotational invariance on rotated SC (7-atom) and BCC (9-atom) first-shell clusters
    # inside a large periodic box: tests every nonzero m = 0..l spherical harmonic term.
    R = rotation_3d(0.7, 1.1, 0.4)
    sc_cluster = [
        0.0  1.0 -1.0  0.0  0.0  0.0  0.0
        0.0  0.0  0.0  1.0 -1.0  0.0  0.0
        0.0  0.0  0.0  0.0  0.0  1.0 -1.0
    ]
    s_rot_sc = System(NoPotential(); N = 7, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 3), seed = 24)
    for (l, exact) in ((4, q4_sc), (6, q6_sc))
        o = observe_static!(SteinhardtOrder(s_rot_sc; rmax = 1.2, l), s_rot_sc, R * sc_cluster)
        @test estimate(o).mean ≈ exact atol = 1.0e-14
    end

    inv_s3 = 1.0 / sqrt(3.0)
    bcc_cluster = hcat(
        [0.0, 0.0, 0.0],
        [[sx * inv_s3, sy * inv_s3, sz * inv_s3] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]...,
    )
    s_rot_bcc = System(NoPotential(); N = 9, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 3), seed = 25)
    for (l, exact) in ((4, q4_bcc), (6, q6_bcc))
        o = observe_static!(SteinhardtOrder(s_rot_bcc; rmax = 1.08, l), s_rot_bcc, R * bcc_cluster)
        @test estimate(o).mean ≈ exact atol = 1.0e-14
    end
end

@testset "Exact finite-M PIMC statistical checks (2D and 3D distinguishable free particles)" begin
    # Two distinguishable non-interacting particles in a 2D periodic box of side L:
    # P(r12 <= rmax) = π rmax² / L² exactly at any M. For even m = 6, |Ψ_6| = |Ψ_6|² = |ψ_6| = 1
    # whenever r12 <= rmax and 0 otherwise, and g_6(r) = +1 for r <= rmax. For odd m = 3,
    # |Ψ_3| = 0 identically and g_3(r) = -1 for r <= rmax.
    L2, rmax2 = 4.0, 1.0
    exact2 = π * rmax2^2 / L2^2
    s2 = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(L2); dim = 2), seed = 31)
    moves2 = (Displace(1.0), Reshape(2))
    o6 = BondOrientationalOrder(s2; rmax = rmax2, order = 6, nbins = 8, rmax_corr = 2.0)
    o3 = BondOrientationalOrder(s2; rmax = rmax2, order = 3, nbins = 8, rmax_corr = 2.0)
    thermalise!(s2, moves2; steps = 10_000)
    measure!(s2, moves2, (o6, o3); steps = 400_000, every = 5)
    e6 = estimate(o6)
    @test agrees(e6, exact2)
    @test agrees((e6.squared, e6.squared_error), exact2)
    @test agrees((e6.local_mean, e6.local_error), exact2)
    d6 = distribution(o6)
    d3 = distribution(o3)
    # Bins strictly inside rmax2 = 1.0 are bins 1..4 (bin width 0.25).
    for i in 1:4
        @test d6.mean[i] ≈ 1.0 atol = 1.0e-12
        @test d3.mean[i] ≈ -1.0 atol = 1.0e-12
    end
    # a pair further apart than rmax2 has ψ = 0 on both particles and still counts
    for i in 5:8
        @test d6.mean[i] == 0.0
        @test d3.mean[i] == 0.0
    end
    # a bin no pair reached has no value
    pair = BondOrientationalOrder(s2; rmax = rmax2, nbins = 4, rmax_corr = 2.0)
    observe_static!(pair, s2, [0.0 0.6; 0.0 0.0])
    @test distribution(pair).mean[2] ≈ 1.0 atol = 1.0e-14
    @test isequal(distribution(pair).mean[[1, 3, 4]], fill(NaN, 3))
    @test isequal(distribution(pair).error[[1, 3, 4]], fill(NaN, 3))
    @test isequal(isnan.(covariance(pair; points = 1:2)), [true true; true false])
    @test estimate(o3).mean ≈ 0.0 atol = 1.0e-14
    @test agrees((estimate(o3).local_mean, estimate(o3).local_error), exact2)

    # Two distinguishable non-interacting particles in a 3D periodic box of side L:
    # P(r12 <= rmax) = (4π / 3) rmax³ / L³ exactly at any M. Since l = 4, 6 is even and
    # Σ_m |Ỹ_{lm}(r̂)|² = 1 identically, Q_l = q_l = 1 whenever r12 <= rmax and 0 otherwise.
    L3, rmax3 = 3.0, 1.0
    exact3 = (4.0 * π / 3.0) * rmax3^3 / L3^3
    s3 = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(L3); dim = 3), seed = 32)
    moves3 = (Displace(0.8), Reshape(2))
    oq4 = SteinhardtOrder(s3; rmax = rmax3, l = 4)
    oq6 = SteinhardtOrder(s3; rmax = rmax3, l = 6)
    thermalise!(s3, moves3; steps = 10_000)
    measure!(s3, moves3, (oq4, oq6); steps = 400_000, every = 5)
    for o in (oq4, oq6)
        e = estimate(o)
        @test agrees(e, exact3)
        @test agrees((e.local_mean, e.local_error), exact3)
    end
end

@testset "Replicas, executors, state I/O, and zero allocations" begin
    # Replicas, SerialEx vs ThreadedEx bit-identity, KernelEx(HostLoop()), pool!, and state I/O
    for (dim, make_obs) in (
            (2, s -> BondOrientationalOrder(s; rmax = 2.0, order = 6, nbins = 10, rmax_corr = 2.5)),
            (3, s -> SteinhardtOrder(s; rmax = 2.0, l = 4)),
        )
        s = System(NoPotential(), HarmonicInteraction(0.2); N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim), seed = 50 + dim)
        m = canonical_moves(s)

        r_serial = Replicas(s, m; count = 4, executor = SerialEx())
        r_threaded = Replicas(s, m; count = 4, executor = ThreadedEx())
        thermalise!(r_serial; steps = 500, executor = SerialEx())
        thermalise!(r_threaded; steps = 500, executor = ThreadedEx())

        o_serial = make_obs(s)
        o_threaded = make_obs(s)
        measure!(r_serial, (o_serial,); steps = 1_000, every = 5, executor = SerialEx())
        measure!(r_threaded, (o_threaded,); steps = 1_000, every = 5, executor = ThreadedEx())

        @test sample_count(o_serial) == sample_count(o_threaded) == 4 * 200
        @test estimate(o_serial) === estimate(o_threaded)
        @test replica_error(o_serial) === replica_error(o_threaded)
        dim == 2 && @test isequal(distribution(o_serial).mean, distribution(o_threaded).mean)

        # KernelEx: one sample per call and chain, against the host evaluation of the same configurations
        r_kernel = Replicas(s, m; count = 4, executor = KernelEx(HostLoop()))
        thermalise!(r_kernel; steps = 500, executor = KernelEx(HostLoop()))
        o_kernel, o_host = make_obs(s), make_obs(s)
        for _ in 1:20
            measure!(r_kernel, (o_kernel,); steps = 5, every = 5, executor = KernelEx(HostLoop()))
            foreach(i -> observe!(o_host, r_kernel[i]), 1:length(r_kernel))
        end
        @test sample_count(o_kernel) == sample_count(o_host) == 80
        @test 0.0 < estimate(o_host).mean < 1.0
        @test estimate(o_kernel).mean ≈ estimate(o_host).mean atol = 1.0e-12
        @test estimate(o_kernel).local_mean ≈ estimate(o_host).local_mean atol = 1.0e-12
        dim == 2 && @test isapprox(distribution(o_kernel).mean, distribution(o_host).mean; atol = 1.0e-12, nans = true)

        # Manual pool! of two independent systems
        sa = System(NoPotential(); N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim), seed = 60 + dim)
        sb = System(NoPotential(); N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim), seed = 70 + dim)
        ma, mb = canonical_moves(sa), canonical_moves(sb)
        oa, ob = make_obs(sa), make_obs(sb)
        measure!(sa, ma, (oa,); steps = 500, every = 5)
        measure!(sb, mb, (ob,); steps = 500, every = 5)
        mean_a, mean_b = estimate(oa).mean, estimate(ob).mean
        pool!(oa, ob)
        @test sample_count(oa) == 200
        @test estimate(oa).mean ≈ 0.5 * (mean_a + mean_b) atol = 1.0e-14

        # State I/O round-trip and pool_state!
        buf = IOBuffer()
        write_state(buf, sa, ma, (oa,))
        seekstart(buf)
        sa2 = System(NoPotential(); N = 4, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim), seed = 60 + dim)
        ma2 = canonical_moves(sa2)
        oa2 = make_obs(sa2)
        read_state!(buf, sa2, ma2, (oa2,))
        @test sample_count(oa2) == sample_count(oa)
        @test estimate(oa2) === estimate(oa)
        dim == 2 && @test isequal(distribution(oa2).mean, distribution(oa).mean)

        seekstart(buf)
        oa_pool = make_obs(sa2)
        pool_state!((oa_pool,), buf)
        @test sample_count(oa_pool) == sample_count(oa)
        @test estimate(oa_pool) === estimate(oa)

        # Zero hot-path allocations in observe!
        o_alloc = make_obs(sa)
        observe!(o_alloc, sa)
        @test (@allocated observe!(o_alloc, sa)) == 0
    end
end

# The definitions of docs/derivations.md §48 as direct sums over the bond vectors `bonds[p]` of every particle p.
# With the addition theorem Q_l² is the mean of P_l(u ⋅ u') over all ordered pairs of bond directions u, u'.
legendre_4(z) = (35z^4 - 30z^2 + 3) / 8
legendre_6(z) = (231z^6 - 315z^4 + 105z^2 - 5) / 16
separation(x, p, q, sides) = [isfinite(L) ? d - L * round(d / L) : d for (d, L) in zip(x[:, q] - x[:, p], sides)]
neighbour_bonds(x, sides, rmax) =
    [[separation(x, p, q, sides) for q in axes(x, 2) if q != p && hypot(separation(x, p, q, sides)...) <= rmax] for p in axes(x, 2)]
local_psi(bonds, order) = isempty(bonds) ? 0.0im : sum(cis(order * atan(b[2], b[1])) for b in bonds) / length(bonds)
function rotational_order(bonds, legendre)
    isempty(bonds) && return 0.0
    square = sum(legendre(dot(a, b) / (hypot(a...) * hypot(b...))) for a in bonds, b in bonds)
    return sqrt(max(0.0, square)) / length(bonds)
end
average(v) = sum(v) / length(v)

@testset "Rectangular, mixed and open cells against a direct sum over bonds" begin
    N, rmax, rmax_corr, nbins = 9, 1.9, 1.95, 6
    fractions = [mod(0.37 * p * d + 0.21 * d^2 + 0.113 * p^2, 1.0) - 0.5 for d in 1:3, p in 1:N]
    trap = HarmonicTrap(1.0)
    isolated, intermediate = 0, 0
    for sides in ((4.0, 5.0, 6.5), (4.0, 5.0, Inf), (Inf, Inf, Inf)), dim in 2:3
        extent = [isfinite(L) ? L : 4.0 for L in sides[1:dim]]
        coords = extent .* fractions[1:dim, :]
        # the last particle lies far from the others where the last axis is open
        isfinite(sides[dim]) || (coords[dim, N] = 9.0)
        cell = Box(Tuple(isfinite(L) ? Periodic(L) : Open() for L in sides[1:dim])...)
        s = System(trap; N, M = 4, β = 1.0, cell, initial_extent = 1.0, seed = 80)
        bonds = neighbour_bonds(coords, sides[1:dim], rmax)
        isolated += count(isempty, bonds)
        if dim == 2
            for order in (5, 6)
                o = observe_static!(BondOrientationalOrder(s; rmax, order, rmax_corr, nbins), s, coords)
                e, g = estimate(o), distribution(o).mean
                psi = local_psi.(bonds, order)
                @test e.mean ≈ abs(average(psi)) atol = 1.0e-12
                @test e.squared ≈ abs2(average(psi)) atol = 1.0e-12
                @test e.local_mean ≈ average(abs.(psi)) atol = 1.0e-12
                sums, pairs = zeros(nbins), zeros(nbins)
                for p in 1:(N - 1), q in (p + 1):N
                    i = floor(Int, hypot(separation(coords, p, q, sides[1:2])...) * nbins / rmax_corr) + 1
                    i <= nbins || continue
                    sums[i] += real(conj(psi[p]) * psi[q])
                    pairs[i] += 1
                end
                @test isapprox(g, sums ./ pairs; atol = 1.0e-12, nans = true)
                intermediate += count(v -> 0.05 < abs(v) < 0.95, g)
            end
        else
            for (l, legendre) in ((4, legendre_4), (6, legendre_6))
                e = estimate(observe_static!(SteinhardtOrder(s; rmax, l), s, coords))
                @test e.mean ≈ rotational_order(reduce(vcat, bonds), legendre) atol = 1.0e-12
                @test e.local_mean ≈ average(rotational_order.(bonds, legendre)) atol = 1.0e-12
            end
        end
    end
    @test isolated >= 1
    @test intermediate >= 1
end

@testset "Fourth-order actions against a direct sum over the observed slices" begin
    # The observed positions are x + shift ∇V(x), with the total force of the trap k and the springs κ on the bead,
    # shift = τ²λ/6 for TakahashiImada and (2 d_j / c_j) τ²λ for Chin, whose slices carry the weights c_j.
    N, M, β, λ, k, κ, L, rmax = 5, 6, 3.0, 0.5, 1.0, 0.5, 14.0, 1.5
    τ = β / M
    for action in (TakahashiImada(), Chin(; α = 0.3)), dim in 2:3
        s = System(HarmonicTrap(k), HarmonicInteraction(κ); N, M, β, λ, cell = Box(Periodic(L); dim), action, seed = 41, initial_extent = 1.5)
        thermalise!(s, canonical_moves(s); steps = 1_000)
        o = dim == 2 ? BondOrientationalOrder(s; rmax, order = 6) : SteinhardtOrder(s; rmax, l = 6)
        foreach(_ -> observe!(o, s), 1:2)
        exact, exact_local, unshifted = 0.0, 0.0, 0.0
        for j in 1:M
            c, d = action isa Chin ? slice_weights(action, j) : (1.0, 1 / 12)
            x = positions(s)[:, j, :]
            force = k * x - κ * [sum(separation(x, p, q, fill(L, dim))[a] for q in 1:N) for a in 1:dim, p in 1:N]
            order_of(y) = (
                bonds = neighbour_bonds(y, fill(L, dim), rmax);
                dim == 2 ? (abs(average(local_psi.(bonds, 6))), average(abs.(local_psi.(bonds, 6)))) :
                    (rotational_order(reduce(vcat, bonds), legendre_6), average(rotational_order.(bonds, legendre_6)))
            )
            shifted = order_of(x + (2d / c) * τ^2 * λ * force)
            exact += c * shifted[1] / M
            exact_local += c * shifted[2] / M
            unshifted += order_of(x)[1] / M
        end
        @test estimate(o).mean ≈ exact atol = 1.0e-12
        @test estimate(o).local_mean ≈ exact_local atol = 1.0e-12
        @test abs(exact - unshifted) > 1.0e-6
    end
end

@testset "Ideal bosons in the grand-canonical ensemble" begin
    # At most two ideal bosons: the magnitudes are 1 when both are present within rmax of each other and 0 otherwise.
    # With the one-particle density matrix ρ(r) at β, the two-boson weight at separation r is (ρ(0)² + ρ(r)²) / 2.
    β, λ, L, μ, rmax = 1.0, 0.5, 4.0, -0.3, 1.2
    wavenumbers = 2π / L .* (-40:40)
    ρ(x, β) = sum(cos(q * x) * exp(-β * λ * q^2) for q in wavenumbers) / L
    midpoints(a, b, n) = a .+ ((1:n) .- 0.5) .* ((b - a) / n)
    n = 60
    radii, angles, heights = midpoints(0, rmax, n), midpoints(0, 2π, n), midpoints(-1, 1, n)
    for dim in 2:3
        V, ρ0 = L^dim, ρ(0.0, β)^dim
        within = if dim == 2
            sum(r * (ρ0^2 + (ρ(r * cos(φ), β) * ρ(r * sin(φ), β))^2) for r in radii, φ in angles) * (rmax / n) * (2π / n)
        else
            sum(
                r^2 * (ρ0^2 + (ρ(r * sqrt(1 - u^2) * cos(φ), β) * ρ(r * sqrt(1 - u^2) * sin(φ), β) * ρ(r * u, β))^2)
                    for r in radii, φ in angles, u in heights
            ) * (rmax / n) * (2π / n) * (2 / n)
        end
        z1, z2 = V * ρ0, (V^2 * ρ0^2 + V * ρ(0.0, 2β)^dim) / 2
        fugacity = exp(β * μ)
        exact = fugacity^2 * V * within / 2 / (1 + fugacity * z1 + fugacity^2 * z2)
        s = System(NoPotential(); N = 1, M = 4, β, λ, cell = Box(Periodic(L); dim), ensemble = GrandCanonical(μ; capacity = 2), seed = 43 + dim)
        moves = worm_moves(s)
        o = dim == 2 ? BondOrientationalOrder(s; rmax) : SteinhardtOrder(s; rmax)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (o,); steps = 1_000_000, every = 10)
        e = estimate(o)
        @info "ideal bosons" dim exact e.mean e.error
        @test agrees(e, exact)
        @test agrees((e.local_mean, e.local_error), exact)
    end
end

@testset "OpenTime samples the middle slice" begin
    # Two free particles in a trap: the coordinates of one worldline are Gaussian with the tridiagonal precision
    # matrix below, so a component of r12 on the middle slice has the variance v = 2 Σ[3, 3].
    M, β, λ, k, α, rmax = 5, 1.0, 0.5, 1.0, 2.0, 1.0
    τ = β / (M - 1)
    ends = [j == 1 || j == M for j in 1:M]
    precision = SymTridiagonal([(e ? 1 : 2) / (2λ * τ) + τ * k * (e ? 0.5 : 1.0) + (e ? 2α : 0.0) for e in ends], fill(-1 / (2λ * τ), M - 1))
    v = 2 * inv(Matrix(precision))[3, 3]
    # P(r12 <= rmax), by the midpoint rule over the radial density in three dimensions
    exact2 = 1 - exp(-rmax^2 / (2v))
    radii = ((1:20_000) .- 0.5) .* (rmax / 20_000)
    exact3 = sum(r -> sqrt(2 / π) * r^2 * exp(-r^2 / (2v)) / v^1.5, radii) * (rmax / 20_000)
    for (dim, exact) in ((2, exact2), (3, exact3))
        s = System(HarmonicTrap(k); N = 2, M, β, λ, cell = Box(Periodic(16.0); dim), time = OpenTime(GaussianTrial(α)), seed = 90 + dim, initial_extent = 1.0)
        moves = canonical_moves(s)
        o = dim == 2 ? BondOrientationalOrder(s; rmax) : SteinhardtOrder(s; rmax)
        thermalise!(s, moves; steps = 10_000)
        measure!(s, moves, (o,); steps = 400_000, every = 5)
        @test agrees(estimate(o), exact)
    end
end

@testset "Observables of different definitions do not pool" begin
    s2 = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 95)
    bond = BondOrientationalOrder(s2; rmax = 1.5, order = 6)
    @test_throws ArgumentError pool!(bond, BondOrientationalOrder(s2; rmax = 1.5, order = 4))
    @test_throws ArgumentError pool!(bond, BondOrientationalOrder(s2; rmax = 2.0, order = 6))
    @test_throws ArgumentError pool!(bond, BondOrientationalOrder(s2; rmax = 1.5, order = 6, rmax_corr = 2.0))
    s3 = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 96)
    @test_throws ArgumentError pool!(SteinhardtOrder(s3; rmax = 1.5), SteinhardtOrder(s3; rmax = 2.0))
end
