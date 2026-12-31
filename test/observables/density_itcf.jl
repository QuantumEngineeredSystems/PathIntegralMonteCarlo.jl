# Density imaginary-time correlation function F(q, kτ) (DensityITCF, ADR 0113, ADR 0155,
# docs/derivations.md §31): contract, zero-allocation observe!, exact finite-M validation
# against analytical formulas for 1D/2D/3D free Boltzmannons, canonical ideal bosons,
# grand-canonical ideal bosons (MomentumShells and MomentumGrid), f-sum rule, state I/O,
# and HostLoop vs ThreadedEx agreement on interacting 2D ContactInteraction bosons.
using PathIntegralMonteCarlo, Test
using LinearAlgebra: Diagonal, I, Symmetric, diag, eigen
include(joinpath(@__DIR__, "..", "helpers", "density_itcf.jl"))

# Shell-averaged exact value for MomentumShells up to nmax in D dimensions.
function exact_shells_matrix(f_vec, D::Int, nmax::Int, times)
    side = 2nmax + 1
    vecs = NTuple{D, Int}[]
    norm2s = Int[]
    for idx in 0:(side^D - 1)
        v = ntuple(a -> mod(div(idx, side^(a - 1)), side) - nmax, D)
        n2 = sum(abs2, v)
        if n2 <= nmax^2
            push!(vecs, v)
            push!(norm2s, n2)
        end
    end
    shells = sort!(unique(norm2s))
    out = zeros(Float64, length(shells), length(times))
    for (si, n2) in enumerate(shells)
        members = [v for (v, m2) in zip(vecs, norm2s) if m2 == n2]
        for (ti, t) in enumerate(times)
            out[si, ti] = sum(f_vec(v, t) for v in members) / length(members)
        end
    end
    return out
end

function exact_grid_matrix(f_vec, D::Int, nmax::Int, times)
    side = 2nmax + 1
    V = side^D
    out = zeros(Float64, V, length(times))
    for idx in 0:(V - 1)
        v = ntuple(a -> mod(div(idx, side^(a - 1)), side) - nmax, D)
        for (ti, t) in enumerate(times)
            out[idx + 1, ti] = f_vec(v, t)
        end
    end
    return out
end

@testset "DensityITCF contract, validation, zero allocations, and state I/O" begin
    s = System(NoPotential(); N = 3, M = 8, β = 1.0, cell = Box(Periodic(3.0); dim = 2), seed = 101)
    F_shells = DensityITCF(s; nmax = 2)
    F_grid = DensityITCF(s, MomentumGrid(); nmax = 1)
    F_zero = DensityITCF(s; nmax = 0)

    @test sample_count(F_shells) == 0
    @test_throws ArgumentError distribution(F_shells)
    @test_throws ArgumentError DensityITCF(s; nmax = -1)
    @test_throws ArgumentError DensityITCF(s; nmax = 50) # > largest_nmax(2) = 49
    s_chin = System(StandingWaves([2.0 => [2π / 3.0, 0.0]]); N = 3, M = 8, β = 1.0, cell = Box(Periodic(3.0); dim = 2), action = Chin(; α = 0.3), seed = 101)
    F_chin = DensityITCF(s_chin; nmax = 1)
    PathIntegralMonteCarlo.observe!(F_chin, s_chin)
    @test (@allocated PathIntegralMonteCarlo.observe!(F_chin, s_chin)) == 0

    # Mismatched system throws in measure! and observe!
    s_other_M = System(NoPotential(); N = 3, M = 6, β = 1.0, cell = Box(Periodic(3.0); dim = 2), seed = 102)
    s_other_L = System(NoPotential(); N = 3, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 103)
    s_other_d = System(NoPotential(); N = 3, M = 8, β = 1.0, cell = Box(Periodic(3.0); dim = 3), seed = 104)
    moves = (Displace(0.5), Reshape(3))
    @test_throws ArgumentError measure!(s_other_M, moves, (F_shells,); steps = 10)
    @test_throws ArgumentError measure!(s_other_L, moves, (F_shells,); steps = 10)
    @test_throws ArgumentError measure!(s_other_d, moves, (F_shells,); steps = 10)
    @test_throws ArgumentError PathIntegralMonteCarlo.observe!(F_shells, s_other_M)
    @test_throws ArgumentError PathIntegralMonteCarlo.observe!(F_shells, s_other_d)

    # Zero-allocation observe! after warm-up
    PathIntegralMonteCarlo.observe!(F_shells, s)
    PathIntegralMonteCarlo.observe!(F_grid, s)
    PathIntegralMonteCarlo.observe!(F_zero, s)
    @test (@allocated PathIntegralMonteCarlo.observe!(F_shells, s)) == 0
    @test (@allocated PathIntegralMonteCarlo.observe!(F_grid, s)) == 0
    @test (@allocated PathIntegralMonteCarlo.observe!(F_zero, s)) == 0

    # Measure and inspect distribution shape, axes, covariance, and state I/O
    measure!(s, moves, (F_shells, F_grid, F_zero); steps = 500, every = 5)
    @test sample_count(F_shells) == 102 # 2 direct observe! + 100 from measure!
    d_shells = distribution(F_shells)
    q, t = d_shells.axis
    @test q ≈ [0.0, 2π / 3.0, 2π * sqrt(2) / 3.0, 4π / 3.0]
    @test collect(t) ≈ [0.0, 0.125, 0.25, 0.375, 0.5]
    @test size(d_shells.mean) == (4, 5)
    @test size(d_shells.error) == (4, 5)
    # q = 0 row is identically N = 3 in Canonical
    @test all(≈(3.0; atol = 1.0e-12), d_shells.mean[1, :])

    d_grid = distribution(F_grid)
    qg, tg = d_grid.axis
    @test qg ≈ [-2π / 3.0, 0.0, 2π / 3.0]
    @test size(d_grid.mean) == (9, 5)
    @test length(tg) == 5

    # Covariance API works
    cov = covariance(F_shells; points = [1, 2, 5])
    @test size(cov) == (3, 3)

    # State I/O round-trip preserves exact samples
    mktempdir() do dir
        path = joinpath(dir, "itcf_state.pimc")
        save_state(path, s, moves, (F_shells,))
        F_loaded = DensityITCF(s; nmax = 2)
        pool_state!((F_loaded,), path)
        @test sample_count(F_loaded) == sample_count(F_shells)
        @test distribution(F_loaded).mean == d_shells.mean
        @test distribution(F_loaded).error == d_shells.error
    end
end

@testset "Exact finite-M free Boltzmannons in $d dimensions" for (d, L, M, β, seed) in
    ((1, 2.5, 8, 1.0, 1001), (2, 2.5, 8, 1.0, 1002))
    λ = 0.5
    N = 2
    nmax = 1
    s0 = System(NoPotential(); N, M, β, cell = Box(Periodic(L); dim = d), λ, seed)
    moves = (Displace(0.8), Reshape(max(2, M ÷ 2)))
    R = 8
    r = Replicas(s0, moves; count = R)
    thermalise!(r; steps = 3_000)
    F = DensityITCF(s0; nmax)
    measure!(r, (F,); steps = 20_000, every = 10)
    res = distribution(F)
    q_axis, t_axis = res.axis

    exact = exact_shells_matrix(
        (v, t) -> all(iszero, v) ? Float64(N) : exact_free_d_F(v, t, β, L, λ),
        d, nmax, t_axis,
    )
    # q = 0 row is exactly N
    @test all(≈(Float64(N); atol = 1.0e-12), res.mean[1, :])
    # q != 0, t = 0 is static structure factor S(q) = 1 for distinguishable free particles
    @test exact[2, 1] ≈ 1.0
    # Statistical match within 3.5 sigma across all nonzero-q points
    max_z = maximum(abs(res.mean[i, j] - exact[i, j]) / res.error[i, j] for i in 2:size(exact, 1), j in axes(exact, 2))
    @test max_z < 3.5

    # f-sum rule check: finite-difference slope -(F(q, τ) - F(q, 0)) / τ approaches λ q^2
    # Check against the exact finite-M slope from exact[2, :] (exact agreement within error)
    q1 = q_axis[2]
    τ = β / M
    mc_slope = -(res.mean[2, 2] - res.mean[2, 1]) / τ
    exact_slope = -(exact[2, 2] - exact[2, 1]) / τ
    @test exact_slope < λ * q1^2 # convexity of F(q, t) means finite-τ chord < continuum slope
    @test abs(mc_slope - exact_slope) < 4.0 * hypot(res.error[2, 2], res.error[2, 1]) / τ
end

@testset "Exact finite-M canonical ideal bosons in $d dimensions" for (d, N, M, β, L, seed) in
    ((1, 4, 8, 1.5, 4.0, 2001), (2, 4, 6, 1.5, 4.0, 2002), (3, 4, 6, 1.5, 3.5, 2003))
    λ = 0.5
    nmax = 1
    s0 = System(NoPotential(); N, M, β, cell = Box(Periodic(L); dim = d), λ, seed)
    moves = (Displace(0.8), Reshape(max(2, M ÷ 2)), Permute(max(2, M ÷ 2)))
    R = 8
    r = Replicas(s0, moves; count = R)
    thermalise!(r; steps = 5_000)
    F_shells = DensityITCF(s0; nmax)
    F_grid = DensityITCF(s0, MomentumGrid(); nmax)
    measure!(r, (F_shells, F_grid); steps = 25_000, every = 10)

    res_s = distribution(F_shells)
    exact_s = exact_shells_matrix(
        (v, t) -> exact_canonical_boson_F(v, t, N, β, L, λ),
        d, nmax, res_s.axis[2],
    )
    # Bosonic bunching: F(q != 0, 0) = S(q) > 1
    @test exact_s[2, 1] > 1.05
    @test res_s.mean[2, 1] > 1.0
    max_z_s = maximum(abs(res_s.mean[i, j] - exact_s[i, j]) / res_s.error[i, j] for i in 2:size(exact_s, 1), j in axes(exact_s, 2))
    @test max_z_s < 3.5

    # MomentumGrid matches exact vector-by-vector values
    res_g = distribution(F_grid)
    exact_g = exact_grid_matrix(
        (v, t) -> exact_canonical_boson_F(v, t, N, β, L, λ),
        d, nmax, res_g.axis[2],
    )
    zero_row = (size(exact_g, 1) + 1) ÷ 2
    max_z_g = maximum(
        abs(res_g.mean[i, j] - exact_g[i, j]) / res_g.error[i, j]
            for i in axes(exact_g, 1), j in axes(exact_g, 2) if i != zero_row
    )
    @test max_z_g < 3.5
end

@testset "Exact finite-M GrandCanonical worm ideal bosons" begin
    d, M, β, L, λ = 2, 6, 1.0, 2.5, 0.5
    μ = -0.3
    cap = 8
    nmax = 1
    s0 = System(NoPotential(); N = 2, M, β, cell = Box(Periodic(L); dim = d), λ, ensemble = GrandCanonical(μ; capacity = cap), seed = 3001)
    moves = (OpenClose(M - 1; sector_weight = 0.25), AdvanceRecede(2), Swap(2), Reshape(2), Displace(0.8))
    R = 8
    r = Replicas(s0, moves; count = R)
    thermalise!(r; steps = 8_000)
    F = DensityITCF(s0; nmax)
    measure!(r, (F,); steps = 40_000, every = 10)
    res = distribution(F)
    exact = exact_shells_matrix(
        (v, t) -> exact_grand_canonical_boson_F(v, t, μ, cap, β, L, λ),
        d, nmax, res.axis[2],
    )
    # Check both q = 0 (⟨N^2⟩/⟨N⟩) and q != 0 against exact truncated grand-canonical formula
    max_z = maximum(abs(res.mean[i, j] - exact[i, j]) / res.error[i, j] for i in axes(exact, 1), j in axes(exact, 2))
    @test max_z < 3.5
end

@testset "Interacting 2D ContactInteraction bosons: HostLoop vs ThreadedEx" begin
    d, N, M, β, L, λ = 2, 4, 6, 1.0, 4.0, 0.5
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
    R = 8

    s_host = System(NoPotential(), U; N, M, β, cell = Box(Periodic(L); dim = d), λ, seed = 4002)
    r_host = Replicas(s_host, (Displace(0.6), Reshape(3), Permute(3)); count = R)
    thermalise!(r_host; steps = 2_000, executor = KernelEx(PathIntegralMonteCarlo.HostLoop()))
    F_host = DensityITCF(s_host; nmax = 1)
    measure!(r_host, (F_host,); steps = 10_000, every = 10, executor = KernelEx(PathIntegralMonteCarlo.HostLoop()))

    s_threaded = System(NoPotential(), U; N, M, β, cell = Box(Periodic(L); dim = d), λ, seed = 4003)
    r_threaded = Replicas(s_threaded, (Displace(0.6), Reshape(3), Permute(3)); count = R)
    thermalise!(r_threaded; steps = 2_000, executor = ThreadedEx())
    F_threaded = DensityITCF(s_threaded; nmax = 1)
    measure!(r_threaded, (F_threaded,); steps = 10_000, every = 10, executor = ThreadedEx())

    d_host = distribution(F_host)
    d_threaded = distribution(F_threaded)
    @test sample_count(F_host) == sample_count(F_threaded)
    @test all(≈(Float64(N); atol = 1.0e-12), d_host.mean[1, :])
    max_z = maximum(
        abs(d_host.mean[i, j] - d_threaded.mean[i, j]) / hypot(d_host.error[i, j], d_threaded.error[i, j])
            for i in 2:size(d_host.mean, 1), j in axes(d_host.mean, 2)
    )
    @test max_z < 3.5
end

# Exact finite-M Chin transfer-matrix DensityITCF for 1 particle on a 1D ring in a periodic
# potential V(x) (docs/derivations.md §23, §31, ADR 0155), returning F(q = 2πm/L, kτ) for
# k = 0..M÷2 with odd slices unshifted and even slices shifted by (τ²λ/3)∇V(x).
function chin_1d_itcf_exact(V, L::Float64, λ::Float64, β::Float64, M::Int, α::Float64, nmax::Int; n::Int = 32)
    τ = β / M
    x = [((i - 0.5) / n - 0.5) * L for i in 1:n]
    h = L / n
    reach = ceil(Int, 0.5 + sqrt(2800 * λ * τ) / L)
    K = zeros(n, n)
    for j in 1:n, i in 1:n, img in (-reach):reach
        Δ = x[j] - x[i] + img * L
        K[i, j] += exp(-Δ^2 / (4λ * τ)) / sqrt(4π * λ * τ) * h
    end
    g = zeros(1)
    v = zeros(n)
    dv = zeros(n)
    for i in 1:n
        v[i] = PathIntegralMonteCarlo.potential_and_gradient!(g, V, [x[i]])
        dv[i] = g[1]
    end
    c_o, d_o = PathIntegralMonteCarlo.slice_weights(Chin(; α), 1)
    c_e, d_e = PathIntegralMonteCarlo.slice_weights(Chin(; α), 2)
    T_o = exp.(-τ .* (c_o .* v .+ d_o * τ^2 * λ .* dv .^ 2)) .* K
    T_e = exp.(-τ .* (c_e .* v .+ d_e * τ^2 * λ .* dv .^ 2)) .* K
    G = T_o * T_e
    Z = sum(diag(G^(M ÷ 2)))
    steps = [isodd(j) ? T_o : T_e for j in 1:M]
    x_e = x .+ (τ^2 * λ / 3) .* dv
    lags = M ÷ 2 + 1
    out = zeros(nmax + 1, lags)
    for m in 0:nmax
        q = 2π * m / L
        r_o = cis.(-q .* x)
        r_e = cis.(-q .* x_e)
        rhos = [isodd(j) ? r_o : r_e for j in 1:M]
        for k in 0:(M ÷ 2)
            acc = 0.0
            for j in 1:2
                P1 = Matrix{Float64}(I, n, n)
                for s in 0:(k - 1)
                    P1 = P1 * steps[mod1(j + s, M)]
                end
                P2 = Matrix{Float64}(I, n, n)
                for s in 0:(M - k - 1)
                    P2 = P2 * steps[mod1(j + k + s, M)]
                end
                A = rhos[j] .* P1
                B = conj.(rhos[mod1(j + k, M)]) .* P2
                acc += 0.5 * real(sum(A[a, b] * B[b, a] for a in 1:n, b in 1:n)) / Z
            end
            out[m + 1, k + 1] = acc
        end
    end
    return out
end

@testset "Chin DensityITCF: exact finite-M at even and odd lags and O(τ⁴) convergence" begin
    L, λ = 3.0, 0.5
    V = StandingWaves([2.0 => [π / L], 1.1 => [2π / L]])

    # 1. Exact single-configuration and finite-M MC check at α = 0.8 (interior α where
    # source-derivative shift fails at odd lags and parity swap fails on odd/even slices)
    M, β, α, nmax = 6, 2.0, 0.8, 2
    s0 = System(V; N = 1, M, β, cell = Box(Periodic(L); dim = 1), λ, action = Chin(; α), seed = 5001)
    moves = (Displace(0.8), Reshape(4))
    thermalise!(s0, moves; steps = 2_000)
    F_one = DensityITCF(s0; nmax)
    PathIntegralMonteCarlo.observe!(F_one, s0)
    PathIntegralMonteCarlo.observe!(F_one, s0)
    R = positions(s0)
    τ = timestep(s0)
    shift = τ^2 * λ / 3
    g_one = zeros(1)
    x_obs = Vector{Float64}(undef, M)
    for j in 1:M
        xj = R[1, j, 1]
        if isodd(j)
            x_obs[j] = xj
        else
            PathIntegralMonteCarlo.potential_and_gradient!(g_one, V, [xj])
            x_obs[j] = xj + shift * g_one[1]
        end
    end
    F_expected = zeros(nmax + 1, M ÷ 2 + 1)
    for m in 0:nmax
        q = 2π * m / L
        rho = cis.(-q .* x_obs)
        for k in 0:(M ÷ 2)
            acc = 0.0
            for j in 1:M
                acc += real(rho[j] * conj(rho[mod1(j + k, M)]))
            end
            F_expected[m + 1, k + 1] = acc / M
        end
    end
    @test distribution(F_one).mean ≈ F_expected atol = 1.0e-12

    r = Replicas(s0, moves; count = 8)
    thermalise!(r; steps = 4_000)
    F = DensityITCF(s0; nmax)
    measure!(r, (F,); steps = 25_000, every = 10)
    res = distribution(F)
    exact = chin_1d_itcf_exact(V, L, λ, β, M, α, nmax; n = 32)
    # q = 0 is identically 1 and lag 0 is identically 1 for N = 1 (zero variance);
    # check all nonzero shells across all nonzero lags (odd: 1, 3; even: 2).
    @test all(≈(1.0; atol = 1.0e-12), res.mean[1, :])
    @test all(≈(1.0; atol = 1.0e-12), res.mean[:, 1])
    max_z = maximum(abs(res.mean[i, j] - exact[i, j]) / res.error[i, j] for i in 2:size(exact, 1), j in 2:size(exact, 2))
    @test max_z < 3.5

    # 2. Exact single-configuration and finite-M MC check with coupled pair forces
    # (2 bosons on a 1D ring with smooth finite-range pair potential)
    r_tab = collect(range(0.0, 1.5; length = 40))
    U_tab = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 3.5 .* exp.(-2.0 .* r_tab .^ 2)); rmax = 1.4, cutoff = CutoffMode.ShiftedForce)
    M2, β2, α2 = 6, 1.5, 0.4
    τ2 = β2 / M2
    Up = PathIntegralMonteCarlo.prepare_interaction(U_tab, 1, τ2, λ, Box(Periodic(L); dim = 1))
    s2 = System(NoPotential(), U_tab; N = 2, M = M2, β = β2, cell = Box(Periodic(L); dim = 1), λ, action = Chin(; α = α2), seed = 5002)
    moves2 = (Displace(0.8), Reshape(3), Permute(3))
    thermalise!(s2, moves2; steps = 2_000)
    F2_one = DensityITCF(s2; nmax = 1)
    PathIntegralMonteCarlo.observe!(F2_one, s2)
    PathIntegralMonteCarlo.observe!(F2_one, s2)
    R2 = positions(s2)
    q1 = 2π / L
    sh2 = τ2^2 * λ / 3
    rho2_one = Vector{ComplexF64}(undef, M2)
    for j in 1:M2
        x1, x2 = R2[1, j, 1], R2[1, j, 2]
        if isodd(j)
            rho2_one[j] = cis(-q1 * x1) + cis(-q1 * x2)
        else
            Δ = x1 - x2
            Δ -= L * round(Δ / L)
            g = PathIntegralMonteCarlo.pair_gradient(Up, Δ^2)
            rho2_one[j] = cis(-q1 * (x1 + sh2 * g * Δ)) + cis(-q1 * (x2 - sh2 * g * Δ))
        end
    end
    F2_expected = [sum(real(rho2_one[j] * conj(rho2_one[mod1(j + k, M2)])) for j in 1:M2) / (2 * M2) for k in 0:(M2 ÷ 2)]
    @test distribution(F2_one).mean[2, :] ≈ F2_expected atol = 1.0e-12

    r2 = Replicas(s2, moves2; count = 8)
    thermalise!(r2; steps = 3_000)
    F2 = DensityITCF(s2; nmax = 1)
    measure!(r2, (F2,); steps = 20_000, every = 10)
    res2 = distribution(F2)
    # Exact 2-boson Chin transfer matrix on n = 16 grid (with coupled forces)
    n2 = 16
    x2 = [((i - 0.5) / n2 - 0.5) * L for i in 1:n2]
    h2 = L / n2
    reach2 = ceil(Int, 0.5 + sqrt(2800 * λ * τ2) / L)
    K1 = zeros(n2, n2)
    for j in 1:n2, i in 1:n2, img in (-reach2):reach2
        Δ = x2[j] - x2[i] + img * L
        K1[i, j] += exp(-Δ^2 / (4λ * τ2)) / sqrt(4π * λ * τ2) * h2
    end
    K2 = kron(K1, K1)
    V2 = zeros(n2^2)
    F1_2 = zeros(n2^2)
    F2_2 = zeros(n2^2)
    x1v = zeros(n2^2)
    x2v = zeros(n2^2)
    for i2 in 1:n2, i1 in 1:n2
        idx = i1 + (i2 - 1) * n2
        x1v[idx], x2v[idx] = x2[i1], x2[i2]
        Δ = x2[i1] - x2[i2]
        Δ -= L * round(Δ / L)
        rr = Δ^2
        V2[idx] = -PathIntegralMonteCarlo.pair_action(Up, rr, rr, 0.0, τ2, λ) / τ2
        g = PathIntegralMonteCarlo.pair_gradient(Up, rr)
        F1_2[idx] = g * Δ
        F2_2[idx] = -g * Δ
    end
    F2sq = F1_2 .^ 2 .+ F2_2 .^ 2
    c_o, d_o = PathIntegralMonteCarlo.slice_weights(Chin(; α = α2), 1)
    c_e, d_e = PathIntegralMonteCarlo.slice_weights(Chin(; α = α2), 2)
    T_o2 = exp.(-τ2 .* (c_o .* V2 .+ d_o * τ2^2 * λ .* F2sq)) .* K2
    T_e2 = exp.(-τ2 .* (c_e .* V2 .+ d_e * τ2^2 * λ .* F2sq)) .* K2
    steps2 = [isodd(j) ? T_o2 : T_e2 for j in 1:M2]
    swap2 = [i2 + (i1 - 1) * n2 for i2 in 1:n2 for i1 in 1:n2]
    G2 = (T_o2 * T_e2)^(M2 ÷ 2)
    Z2 = sum(diag(G2)) + sum(G2[swap2[p], p] for p in 1:(n2^2))
    ro2 = cis.(-q1 .* x1v) .+ cis.(-q1 .* x2v)
    re2 = cis.(-q1 .* (x1v .+ sh2 .* F1_2)) .+ cis.(-q1 .* (x2v .+ sh2 .* F2_2))
    rhos2 = [isodd(j) ? ro2 : re2 for j in 1:M2]
    exact2 = zeros(M2 ÷ 2 + 1)
    for k in 0:(M2 ÷ 2)
        acc = 0.0
        for j in 1:2
            P1 = Matrix{Float64}(I, n2^2, n2^2)
            for s in 0:(k - 1)
                P1 = P1 * steps2[mod1(j + s, M2)]
            end
            P2 = Matrix{Float64}(I, n2^2, n2^2)
            for s in 0:(M2 - k - 1)
                P2 = P2 * steps2[mod1(j + k + s, M2)]
            end
            A = rhos2[j] .* P1
            B = conj.(rhos2[mod1(j + k, M2)]) .* P2
            dir = sum(A[a, b] * B[b, a] for a in 1:(n2^2), b in 1:(n2^2))
            exc = sum(A[a, b] * B[b, swap2[a]] for a in 1:(n2^2), b in 1:(n2^2))
            acc += 0.5 * real(dir + exc) / (2.0 * Z2)
        end
        exact2[k + 1] = acc
    end
    @test all(≈(2.0; atol = 1.0e-12), res2.mean[1, :])
    max_z2 = maximum(abs(res2.mean[2, k] - exact2[k]) / res2.error[2, k] for k in eachindex(exact2))
    @test max_z2 < 3.5

    # 3. Deterministic O(τ⁴) convergence to the continuum ITCF across α ∈ {0, 0.3, 1} at both
    # even and odd lags (fixed t = β_c/6: even k = 2 at M = 12, odd k = 3 at M = 18, even k = 6 at M = 36)
    β_c = 1.0
    n_spec = 32
    xs = [((i - 0.5) / n_spec - 0.5) * L for i in 1:n_spec]
    ks = [2π * (i <= n_spec ÷ 2 ? i - 1 : i - 1 - n_spec) / L for i in 1:n_spec]
    Fmat = [cis(ks[b] * xs[a]) / sqrt(n_spec) for a in 1:n_spec, b in 1:n_spec]
    Tmat = real.(Fmat * Diagonal(λ .* ks .^ 2) * Fmat')
    Vdiag = [PathIntegralMonteCarlo.potential(V, [xi]) for xi in xs]
    ev, Ueig = eigen(Symmetric(Tmat + Diagonal(Vdiag)))
    sym_exp(t) = Ueig * Diagonal(exp.(t .* ev)) * Ueig'
    Z_cont = sum(exp.(-β_c .* ev))
    rq = cis.(-(2π / L) .* xs)
    A_cont = sym_exp(-(β_c - β_c / 6)) * Diagonal(rq)
    B_cont = sym_exp(-(β_c / 6)) * Diagonal(conj.(rq))
    F_cont = real(sum(A_cont[a, b] * B_cont[b, a] for a in 1:n_spec, b in 1:n_spec)) / Z_cont
    for α_test in (0.0, 0.3, 1.0)
        e12 = abs(chin_1d_itcf_exact(V, L, λ, β_c, 12, α_test, 1; n = n_spec)[2, 3] - F_cont) # k = 2 (even)
        e18 = abs(chin_1d_itcf_exact(V, L, λ, β_c, 18, α_test, 1; n = n_spec)[2, 4] - F_cont) # k = 3 (odd)
        e36 = abs(chin_1d_itcf_exact(V, L, λ, β_c, 36, α_test, 1; n = n_spec)[2, 7] - F_cont) # k = 6 (even)
        # Ratio e12/e18 ~ (3/2)^4 = 5.0625 and e18/e36 ~ 2^4 = 16 (O(τ²) would be 2.25 and 4)
        @test e12 / e18 > 4.2
        @test e18 / e36 > 13.5
    end
end
