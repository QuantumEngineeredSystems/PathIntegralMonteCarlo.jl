# Diagonal-operator imaginary-time correlator (`OperatorITCF`), frequency moments
# (`frequency_moments`), `ParameterOperator`, and exact finite-M quantum fidelity
# susceptibility (`FidelitySusceptibility`): ADR 0169, docs/derivations.md §46.
using PathIntegralMonteCarlo, Test
using LinearAlgebra: det, inv, logdet, tr
using PathIntegralMonteCarlo:
    action_parameter_derivative, observe!, pool!, prepare_interaction, slice_weights,
    HostLoop, pair_action, link_geometry
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

# Zero-size callable slice operator: sum of first coordinates on slice j.
struct SumX1 end
function (::SumX1)(s::System, j::Int)
    r = positions(s)
    acc = 0.0
    for p in 1:nparticles(s)
        acc += r[1, j, p]
    end
    return acc
end

struct SumX2 end
function (::SumX2)(s::System, j::Int)
    r = positions(s)
    acc = 0.0
    for p in 1:nparticles(s)
        acc += r[1, j, p]^2
    end
    return acc
end

# Exact finite-M normal-mode correlator C_xx(m * τ) for 1D harmonic oscillator (λ = 0.5, k, Primitive).
function exact_ho_cxx(m::Int, M::Int, β::Float64, k::Float64)
    τ = β / M
    acc = 0.0
    for q in 0:(M - 1)
        θ = 2π * q / M
        acc += τ * cos(m * θ) / (2.0 - 2.0 * cos(θ) + τ^2 * k)
    end
    return acc / M
end

# Exact finite-M precision matrix P(k) of a 1D ring polymer (λ = 0.5, mass = 1) in HarmonicTrap(k)
# for Primitive, TakahashiImada, or Chin(; α), with optional antiperiodic boundary sign.
function ho_precision_matrix(M::Int, τ::Float64, k::Float64, action; antiperiodic::Bool = false)
    P = zeros(M, M)
    for j in 1:M
        c, d = if action isa Primitive
            (1.0, 0.0)
        elseif action isa TakahashiImada
            (1.0, 1.0 / 12.0)
        else
            slice_weights(action, j)
        end
        kj = c * k + d * τ^2 * k^2
        P[j, j] = 2.0 / τ + τ * kj
        jp = j == M ? 1 : j + 1
        sgn = (antiperiodic && j == M) ? -1.0 : 1.0
        P[j, jp] -= sgn / τ
        P[jp, j] -= sgn / τ
    end
    return P
end

# Half-ring slice weights (a_1..a_M) matching FidelitySusceptibility's exact discrete-M split.
function half_ring_slice_weights(M::Int, action)
    H = M ÷ 2
    a = zeros(M)
    if action isa Chin
        a[1] = 0.5
        for j in 2:H
            a[j] = 1.0
        end
        a[H + 1] = 0.5
    elseif iseven(M)
        for j in 1:H
            a[j] = 1.0
        end
    else
        for j in 1:H
            a[j] = 1.0
        end
        a[H + 1] = 0.5
    end
    return a
end

# Exact mixed-parameter precision matrix P_mix(k, k') for 1D ring polymer under the half-ring split.
function ho_mixed_precision_matrix(M::Int, τ::Float64, k::Float64, k′::Float64, action; antiperiodic::Bool = false)
    a = half_ring_slice_weights(M, action)
    P = zeros(M, M)
    for j in 1:M
        c, d = if action isa Primitive
            (1.0, 0.0)
        elseif action isa TakahashiImada
            (1.0, 1.0 / 12.0)
        else
            slice_weights(action, j)
        end
        kj = c * k + d * τ^2 * k^2
        kj′ = c * k′ + d * τ^2 * k′^2
        P[j, j] = 2.0 / τ + τ * (a[j] * kj + (1.0 - a[j]) * kj′)
        jp = j == M ? 1 : j + 1
        sgn = (antiperiodic && j == M) ? -1.0 : 1.0
        P[j, jp] -= sgn / τ
        P[jp, j] -= sgn / τ
    end
    return P
end

# Exact finite-M fidelity susceptibility and OperatorITCF(Parameter.Potential) for 1 particle in
# d-dimensional HarmonicTrap(k) (λ = 0.5) under Primitive, TakahashiImada, or Chin.
function exact_ho_potential_correlators(M::Int, β::Float64, d::Int, k::Float64, action)
    τ = β / M
    P = ho_precision_matrix(M, τ, k, action)
    G = inv(P)
    dk = zeros(M)
    for j in 1:M
        c, dw = if action isa Primitive
            (1.0, 0.0)
        elseif action isa TakahashiImada
            (1.0, 1.0 / 12.0)
        else
            slice_weights(action, j)
        end
        dk[j] = c + 2.0 * dw * τ^2 * k
    end
    # Connected covariance Cov(O_i, O_j) = (d/2) * dk[i] * dk[j] * G[i, j]^2
    # Mean <O_j> = (d/2) * dk[j] * G[j, j]
    lags = M ÷ 2 + 1
    raw = zeros(lags)
    conn = zeros(lags)
    for lag in 0:(lags - 1)
        r_acc, c_acc = 0.0, 0.0
        for j in 1:M
            j2 = mod1(j + lag, M)
            cov_ij = 0.5 * d * dk[j] * dk[j2] * G[j, j2]^2
            mean_ij = 0.25 * d^2 * dk[j] * dk[j2] * G[j, j] * G[j2, j2]
            c_acc += cov_ij
            r_acc += cov_ij + mean_ij
        end
        raw[lag + 1] = r_acc / M
        conn[lag + 1] = c_acc / M
    end
    χ = 0.0
    for i in 1:M, j in 1:M
        χ += 0.5 * d * dk[i] * dk[j] * G[i, j]^2
    end
    χ *= τ / M
    # Exact Wick fidelity susceptibility χ_F = (1/2) Σ_{i,j} a_i (1 - a_j) Cov(D_i, D_j)
    a = half_ring_slice_weights(M, action)
    χ_F_wick = 0.0
    for i in 1:M, j in 1:M
        χ_F_wick += 0.5 * a[i] * (1.0 - a[j]) * (0.5 * d * τ^2 * dk[i] * dk[j] * G[i, j]^2)
    end
    # Independent check from exact Gaussian determinant of F_M(k, k + δ) via 5-point stencil
    h = 1.0e-3
    lnF(δ) = -0.25 * d * logdet(ho_mixed_precision_matrix(M, τ, k, k + δ, action)) +
        0.125 * d * logdet(ho_precision_matrix(M, τ, k, action)) +
        0.125 * d * logdet(ho_precision_matrix(M, τ, k + δ, action))
    χ_F_det = -(-lnF(2h) + 16.0 * lnF(h) - 30.0 * lnF(0.0) + 16.0 * lnF(-h) - lnF(-2h)) / (12.0 * h^2)
    return (; raw, conn, susceptibility = χ, χ_F = χ_F_wick, χ_F_det)
end

# Exact finite-M fidelity susceptibility wrt κ for N=2 bosons in d-dimensional
# HarmonicTrap(k) + HarmonicInteraction(κ) under Primitive (λ = 0.5).
function exact_two_boson_kappa_fidelity(M::Int, β::Float64, d::Int, k::Float64, κ::Float64)
    τ = β / M
    function Z_rel_mix(κ1, κ2)
        ω1_sq = k + 2.0 * κ1
        ω2_sq = k + 2.0 * κ2
        zp = exp(-0.5 * d * logdet(ho_mixed_precision_matrix(M, τ, ω1_sq, ω2_sq, Primitive(); antiperiodic = false)))
        za = exp(-0.5 * d * logdet(ho_mixed_precision_matrix(M, τ, ω1_sq, ω2_sq, Primitive(); antiperiodic = true)))
        return 0.5 * (zp + za)
    end
    h = 1.0e-4
    lnF(δ) = 0.5 * log(Z_rel_mix(κ, κ + δ)) - 0.25 * log(Z_rel_mix(κ, κ)) - 0.25 * log(Z_rel_mix(κ + δ, κ + δ))
    return -(lnF(h) - 2.0 * lnF(0.0) + lnF(-h)) / h^2
end

# Exact finite-M ln Z for N=2 bosons in HarmonicTrap(k) + HarmonicInteraction(κ) under Primitive.
function exact_two_boson_lnZ(M::Int, β::Float64, d::Int, k::Float64, κ::Float64)
    τ = β / M
    cm = d * mode_lnz(periodic(M), τ, sqrt(k))
    z1 = exp(d * mode_lnz(periodic(M), τ, sqrt(k + 2.0 * κ)))
    z2 = exp(d * mode_lnz(antiperiodic(M), τ, sqrt(k + 2.0 * κ)))
    return cm + log(0.5 * (z1 + z2))
end

# Exact finite-M fidelity susceptibility for 2 distinguishable 1D Lieb-Liniger particles on a ring
# of length L via relative-coordinate quadrature transfer matrix K(g).
function exact_ll_ring_fidelity(M::Int, β::Float64, L::Float64, g::Float64; λ::Float64 = 0.5, n::Int = 80)
    τ = β / M
    H = M ÷ 2
    h_grid = L / n
    r_grid = [((i - 0.5) / n - 0.5) * L for i in 1:n]
    σ = 4.0 * λ * τ # relative coordinate has μ = m/2 so 2λ_rel = 4λ
    reach = ceil(Int, 0.5 + sqrt(2800.0 * 2.0 * λ * τ) / L)
    function transfer_matrix(gv)
        U = LiebLinigerInteraction(gv)
        K = zeros(n, n)
        for j in 1:n, i in 1:n
            r1 = r_grid[i]
            r2 = r_grid[j]
            # Free relative propagator on the torus (sum over periodic images)
            rho0 = 0.0
            for img in (-reach):reach
                Δ = r2 - r1 + img * L
                rho0 += exp(-Δ^2 / (2.0 * σ)) / sqrt(2π * σ)
            end
            # Link geometry for 1D pair on torus: r1 = x_p - x_q, r2 = x'_p - x'_q
            rr, rr′, dd = link_geometry(U, [r1], [r2], [0.0], [0.0], [0.0], L)
            u = pair_action(U, rr, rr′, dd, τ, λ)
            K[i, j] = h_grid * rho0 * exp(u)
        end
        return K
    end
    δ = 1.0e-3
    K0 = transfer_matrix(g)
    Kp = transfer_matrix(g + δ)
    Km = transfer_matrix(g - δ)
    K0H = K0^H
    KpH = Kp^H
    KmH = Km^H
    Z0 = tr(K0H * K0H)
    Zp = tr(KpH * KpH)
    Zm = tr(KmH * KmH)
    lnFp = 0.5 * log(tr(K0H * KpH)) - 0.25 * log(Z0) - 0.25 * log(Zp)
    lnFm = 0.5 * log(tr(K0H * KmH)) - 0.25 * log(Z0) - 0.25 * log(Zm)
    return -(lnFp + lnFm) / δ^2
end

@testset "Contract, validation, invariants, zero allocations, pooling, and state I/O" begin
    s_free = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 11)
    @test_throws ArgumentError FidelitySusceptibility(s_free; parameter = Parameter.Interaction)
    @test_throws ArgumentError FidelitySusceptibility(s_free; parameter = Parameter.Potential)
    @test_throws ArgumentError FidelitySusceptibility(s_free; parameter = Parameter.ChemicalPotential)
    @test_throws ArgumentError OperatorITCF(s_free, ParameterOperator(Parameter.Interaction))
    @test_throws ArgumentError OperatorITCF(s_free, ParameterOperator(Parameter.Potential))
    @test_throws ArgumentError OperatorITCF(s_free, SumX1(), ParameterOperator(Parameter.Interaction))
    @test ParameterOperator() == ParameterOperator(Parameter.Interaction)

    # HardRodInteraction rod-length derivative has infinite second-order correlator variance
    # (refused directly and as an InteractionSum term), while InteractionSum common-strength
    # scaling and non-rod terms remain valid.
    s_rod = System(HarmonicTrap(1.0), HardRodInteraction(0.3); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 1), seed = 13, initial_extent = 1.5)
    @test_throws ArgumentError FidelitySusceptibility(s_rod; parameter = Parameter.Interaction)
    @test_throws ArgumentError OperatorITCF(s_rod, ParameterOperator(Parameter.Interaction))
    @test_throws ArgumentError OperatorITCF(s_rod, ParameterOperator(Parameter.Interaction), ParameterOperator(Parameter.Potential))
    @test sample_count(FidelitySusceptibility(s_rod; parameter = Parameter.Potential)) == 0
    s_rod_sum = System(
        HarmonicTrap(1.0), InteractionSum(HardRodInteraction(0.3), HarmonicInteraction(0.5));
        N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 1), seed = 14, initial_extent = 1.5,
    )
    @test_throws ArgumentError FidelitySusceptibility(s_rod_sum; parameter = Parameter.InteractionTerm(1))
    @test_throws ArgumentError OperatorITCF(s_rod_sum, ParameterOperator(Parameter.InteractionTerm(1)))
    f_rod_sum = FidelitySusceptibility(s_rod_sum; parameter = Parameter.Interaction)
    c_rod_sum = OperatorITCF(s_rod_sum, ParameterOperator(Parameter.Interaction))
    observe!(f_rod_sum, s_rod_sum)
    observe!(c_rod_sum, s_rod_sum)
    @test (@allocated observe!(f_rod_sum, s_rod_sum)) == 0
    @test (@allocated observe!(c_rod_sum, s_rod_sum)) == 0
    @test sample_count(FidelitySusceptibility(s_rod_sum; parameter = Parameter.InteractionTerm(2))) == 0

    # Mismatched systems throw on observe! and measure!
    s_trap = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 12, initial_extent = 2.0)
    s_other_M = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 12, initial_extent = 2.0)
    s_chin = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.25), seed = 12, initial_extent = 2.0)
    moves = canonical_moves(s_trap)

    f_int = FidelitySusceptibility(s_trap; parameter = Parameter.Interaction)
    f_pot = FidelitySusceptibility(s_trap; parameter = Parameter.Potential)
    itcf_x = OperatorITCF(s_trap, SumX1())
    itcf_cross = OperatorITCF(s_trap, ParameterOperator(Parameter.Interaction), ParameterOperator(Parameter.Potential))

    @test sample_count(f_int) == 0
    @test sample_count(itcf_x) == 0
    @test_throws ArgumentError estimate(f_int)
    @test_throws ArgumentError estimate(itcf_x)
    @test_throws ArgumentError distribution(itcf_x)
    @test_throws ArgumentError frequency_moments(itcf_x)

    @test_throws ArgumentError observe!(f_int, s_other_M)
    @test_throws ArgumentError observe!(f_int, s_chin)
    @test_throws ArgumentError observe!(itcf_x, s_other_M)
    @test_throws ArgumentError observe!(itcf_x, s_chin)
    @test_throws ArgumentError measure!(s_other_M, canonical_moves(s_other_M), (f_int,); steps = 10)
    @test_throws ArgumentError measure!(s_chin, canonical_moves(s_chin), (itcf_cross,); steps = 10)

    # Pooling incompatible observables throws ArgumentError
    @test_throws ArgumentError pool!(f_int, f_pot)
    @test_throws ArgumentError pool!(f_int, FidelitySusceptibility(s_other_M; parameter = Parameter.Interaction))
    @test_throws ArgumentError pool!(itcf_x, OperatorITCF(s_trap, SumX2()))
    @test_throws ArgumentError pool!(itcf_x, itcf_cross)

    # Covariance points bounds check
    measure!(s_trap, moves, (itcf_x, itcf_cross, f_int, f_pot); steps = 600, every = 5)
    @test size(covariance(itcf_x; points = 1:3)) == (3, 3)
    @test_throws ArgumentError covariance(itcf_x; points = 1:6) # lags = 5

    # Zero-allocation observe! after warm-up (including ScaledInteraction wrapping Ewald)
    observe!(f_int, s_trap)
    observe!(itcf_x, s_trap)
    observe!(itcf_cross, s_trap)
    @test (@allocated observe!(f_int, s_trap)) == 0
    @test (@allocated observe!(itcf_x, s_trap)) == 0
    @test (@allocated observe!(itcf_cross, s_trap)) == 0

    s_scaled_ewald = System(
        NoPotential(), ScaledInteraction(EwaldCoulombInteraction(1.0; tol = 1.0e-5), 0.5);
        N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 28,
    )
    f_se = FidelitySusceptibility(s_scaled_ewald; parameter = Parameter.Interaction)
    c_se = OperatorITCF(s_scaled_ewald, ParameterOperator(Parameter.Interaction))
    observe!(f_se, s_scaled_ewald)
    observe!(c_se, s_scaled_ewald)
    @test (@allocated observe!(f_se, s_scaled_ewald)) == 0
    @test (@allocated observe!(c_se, s_scaled_ewald)) == 0

    # Chin odd/even slice weight c_j on Ewald Madelung self-energy in ParameterOperator and OperatorITCF
    s_ewald_chin_1 = System(
        NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5);
        N = 1, M = 6, β = 1.2, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.2), seed = 29,
    )
    op_int = ParameterOperator(Parameter.Interaction)
    self_avg = action_parameter_derivative(s_ewald_chin_1, Parameter.Interaction) / (nslices(s_ewald_chin_1) * timestep(s_ewald_chin_1))
    for j in 1:nslices(s_ewald_chin_1)
        c_j, _ = slice_weights(Chin(; α = 0.2), j)
        @test op_int(s_ewald_chin_1, j) ≈ c_j * self_avg rtol = 1.0e-12
    end
    @test op_int(s_ewald_chin_1, 2) / op_int(s_ewald_chin_1, 1) ≈ 2.0 rtol = 1.0e-12
    c_ec1 = OperatorITCF(s_ewald_chin_1, op_int)
    for _ in 1:4
        observe!(c_ec1, s_ewald_chin_1)
    end
    d_ec1 = distribution(c_ec1)
    @test d_ec1.mean[1] ≈ (10.0 / 9.0) * self_avg^2 rtol = 1.0e-12
    @test d_ec1.mean[2] ≈ (8.0 / 9.0) * self_avg^2 rtol = 1.0e-12
    @test all(abs.(d_ec1.connected) .< 1.0e-12)
    # Chin-weighted ParameterOperator refuses frequency_moments, while unweighted user operators
    # and pure exact-propagator ParameterOperator under Chin allow frequency_moments.
    @test_throws ArgumentError frequency_moments(c_ec1)
    c_chin_x = OperatorITCF(s_chin, SumX1())
    for _ in 1:4
        observe!(c_chin_x, s_chin)
    end
    @test isfinite(frequency_moments(c_chin_x).m1)
    s_ll_chin = System(NoPotential(), LiebLinigerInteraction(2.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 1), action = Chin(; α = 0.2), seed = 30)
    c_ll_chin = OperatorITCF(s_ll_chin, ParameterOperator(Parameter.Interaction))
    for _ in 1:4
        observe!(c_ll_chin, s_ll_chin)
    end
    @test isfinite(frequency_moments(c_ll_chin).m1)

    # Half-step-offset link-vs-slice cross-correlator uses -(conn[3] - conn[2]) / τ for m1
    s_ll_trap = System(HarmonicTrap(1.0), LiebLinigerInteraction(2.0); N = 2, M = 6, β = 1.2, cell = Box(Periodic(16.0); dim = 1), seed = 32, initial_extent = 1.5)
    mv_ll_trap = (Displace(0.6), Reshape(3))
    c_ls = OperatorITCF(s_ll_trap, ParameterOperator(Parameter.Interaction), ParameterOperator(Parameter.Potential))
    measure!(s_ll_trap, mv_ll_trap, (c_ls,); steps = 200, every = 2)
    d_ls = distribution(c_ls)
    fm_ls = frequency_moments(c_ls)
    @test fm_ls.m1 ≈ -(d_ls.connected[3] - d_ls.connected[2]) / timestep(s_ll_trap) rtol = 1.0e-12

    # Mixed InteractionSum (exact propagator + pair potential) under Primitive uses Hermitian Strang
    # boundary split in FidelitySusceptibility (matching Tr(T_Strang(θ)^H T_Strang(θ')^H)).
    s_mix = System(
        HarmonicTrap(1.0), InteractionSum(LiebLinigerInteraction(2.0), HarmonicInteraction(0.5));
        N = 2, M = 6, β = 1.2, cell = Box(Periodic(16.0); dim = 1), seed = 33, initial_extent = 1.5,
    )
    f_mix = FidelitySusceptibility(s_mix; parameter = Parameter.Interaction)
    measure!(s_mix, (Displace(0.6), Reshape(3)), (f_mix,); steps = 200, every = 2)
    @test estimate(f_mix).mean >= 0.0
    @test (@allocated observe!(f_mix, s_mix)) == 0

    # State I/O round-trip preserves estimates bit-for-bit
    mktempdir() do dir
        path = joinpath(dir, "correlators.pimc")
        save_state(path, s_trap, moves, (f_int, itcf_x, itcf_cross))
        f2 = FidelitySusceptibility(s_trap; parameter = Parameter.Interaction)
        i2 = OperatorITCF(s_trap, SumX1())
        c2 = OperatorITCF(s_trap, ParameterOperator(Parameter.Interaction), ParameterOperator(Parameter.Potential))
        pool_state!((f2, i2, c2), path)
        @test sample_count(f2) == sample_count(f_int)
        @test estimate(f2).mean == estimate(f_int).mean
        @test distribution(i2).connected == distribution(itcf_x).connected
        @test frequency_moments(c2).matsubara == frequency_moments(itcf_cross).matsubara
    end

    # Sum invariant: sum_{j=1}^M ParameterOperator(p)(s, j) * τ == action_parameter_derivative(s, p)
    # across Primitive, TakahashiImada, Chin, potentials, interactions, InteractionSum, Ewald, and GrandCanonical
    r_tab = collect(range(0.4, 3.0; length = 40))
    U_tab = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 2.0 .* exp.(-3.0 .* r_tab)); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    test_systems = (
        (System(HarmonicTrap(1.2), HarmonicInteraction(0.7); N = 3, M = 8, β = 1.2, cell = Box(Periodic(16.0); dim = 2), seed = 21, initial_extent = 1.5), (Parameter.Potential, Parameter.Interaction)),
        (System(HarmonicTrap(1.2), HarmonicInteraction(0.7); N = 3, M = 7, β = 1.2, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 22, initial_extent = 1.5), (Parameter.Potential, Parameter.Interaction)),
        (System(HarmonicTrap(1.2), HarmonicInteraction(0.7); N = 3, M = 8, β = 1.2, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.35), seed = 23, initial_extent = 1.5), (Parameter.Potential, Parameter.Interaction)),
        (System(HarmonicTrap(1.2), InteractionSum(ContactInteraction(1.0; rmax = 2.5, ngrid = 16), U_tab); N = 3, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 24, initial_extent = 1.5), (Parameter.Interaction, Parameter.InteractionTerm(1), Parameter.InteractionTerm(2), Parameter.Potential)),
        (System(NoPotential(), LiebLinigerInteraction(2.5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 25), (Parameter.Interaction,)),
        (System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-5); N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.2), seed = 26), (Parameter.Interaction,)),
        (System(HarmonicTrap(1.0), ScaledInteraction(HarmonicInteraction(0.5), 0.4); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(0.8; capacity = 6), seed = 27, initial_extent = 1.5), (Parameter.ChemicalPotential, Parameter.Interaction, Parameter.Potential)),
    )
    for (sys, params) in test_systems
        mv = Parameter.ChemicalPotential in params ? worm_moves(sys) : (Displace(0.5), Reshape(2))
        thermalise!(sys, mv; steps = 50)
        Parameter.ChemicalPotential in params && to_sector!(sys, mv, Sector.Z)
        for p in params
            op = ParameterOperator(p)
            ref = action_parameter_derivative(sys, p)
            per_slice = sum(op(sys, j) * timestep(sys) for j in 1:nslices(sys))
            @test per_slice ≈ ref rtol = 1.0e-12 atol = 1.0e-12
            # Verify OperatorITCF bulk path matches single-slice callable bit-for-bit on a single sample
            o_bulk = OperatorITCF(sys, op)
            o_call = OperatorITCF(sys, (s0, j) -> op(s0, j))
            for _ in 1:4
                observe!(o_bulk, sys)
                observe!(o_call, sys)
            end
            @test distribution(o_bulk).mean ≈ distribution(o_call).mean rtol = 1.0e-12 atol = 1.0e-12
        end
    end

    # Executor consistency: SerialEx and ThreadedEx are bit-identical; KernelEx(HostLoop())
    # matches host observe! on the exact same post-step configurations (and matrix_observables_executors
    # checks all executors).
    s_ex = System(HarmonicTrap(1.0), HarmonicInteraction(0.6); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 31, initial_extent = 1.5)
    mv_ex = canonical_moves(s_ex)
    vals = map((SerialEx(), ThreadedEx())) do ex
        r = Replicas(s_ex, mv_ex; count = 4, executor = ex)
        thermalise!(r; steps = 200, executor = ex)
        f = FidelitySusceptibility(s_ex; parameter = Parameter.Interaction)
        c = OperatorITCF(s_ex, ParameterOperator(Parameter.Potential))
        measure!(r, (f, c); steps = 400, every = 4, executor = ex)
        (estimate(f).mean, estimate(c).mean, distribution(c).connected)
    end
    @test vals[1][1] ≈ vals[2][1] rtol = 1.0e-12
    @test vals[1][2] ≈ vals[2][2] rtol = 1.0e-12
    @test vals[1][3] ≈ vals[2][3] rtol = 1.0e-12

    ex_hl = KernelEx(HostLoop())
    r_hl = Replicas(s_ex, mv_ex; count = 2, executor = ex_hl)
    f_hl = FidelitySusceptibility(s_ex; parameter = Parameter.Interaction)
    c_hl = OperatorITCF(s_ex, ParameterOperator(Parameter.Potential))
    f_host = [FidelitySusceptibility(r_hl[i]; parameter = Parameter.Interaction) for i in 1:2]
    c_host = [OperatorITCF(r_hl[i], ParameterOperator(Parameter.Potential)) for i in 1:2]
    for _ in 1:8
        measure!(r_hl, (f_hl, c_hl); steps = 2, every = 2, executor = ex_hl)
        for i in 1:2
            measure!(r_hl[i], (Displace(1.0e-300),), (f_host[i], c_host[i]); steps = 1, every = 1)
        end
    end
    pool!(f_host[1], f_host[2])
    pool!(c_host[1], c_host[2])
    @test estimate(f_hl).mean ≈ estimate(f_host[1]).mean rtol = 1.0e-12
    @test estimate(c_hl).mean ≈ estimate(c_host[1]).mean rtol = 1.0e-12
    @test distribution(c_hl).connected ≈ distribution(c_host[1]).connected rtol = 1.0e-12
end

@testset "Exact finite-M 1D harmonic oscillator: OperatorITCF(x) and frequency moments" begin
    k, β, M = 1.44, 2.0, 8 # ω = 1.2
    τ = β / M
    s0 = System(HarmonicTrap(k); N = 1, M, β, cell = Box(Periodic(16.0); dim = 1), λ = 0.5, seed = 501, initial_extent = 1.0)
    moves = (Displace(0.8), Reshape(4))
    r = Replicas(s0, moves; count = 8)
    thermalise!(r; steps = 5_000)
    itcf = OperatorITCF(s0, SumX1())
    measure!(r, (itcf,); steps = 40_000, every = 10)

    d = distribution(itcf)
    est = estimate(itcf)
    fm = frequency_moments(itcf)

    lags = M ÷ 2 + 1
    exact_cxx = [exact_ho_cxx(m, M, β, k) for m in 0:(lags - 1)]
    @test collect(d.axis) ≈ [m * τ for m in 0:(lags - 1)]
    @test maximum(abs(d.connected[i] - exact_cxx[i]) / d.connected_error[i] for i in 1:lags) < 3.5

    # Exact static susceptibility χ_xx = 1/k (exact for every finite M!)
    exact_chi = 1.0 / k
    @test abs(est.mean - exact_chi) < 3.5 * est.error
    @test fm.susceptibility ≈ est.mean rtol = 1.0e-12

    # Exact finite-M moments: m0 = C_xx(0), m1 = (1/2)(1 - τ k C_xx(0)), Matsubara C̃(iω_m)
    exact_m0 = exact_cxx[1]
    exact_m1 = 0.5 * (1.0 - τ * k * exact_cxx[1])
    @test exact_m1 ≈ -(exact_cxx[2] - exact_cxx[1]) / τ rtol = 1.0e-12
    @test abs(fm.m0 - exact_m0) < 3.5 * fm.m0_error
    @test abs(fm.m1 - exact_m1) < 3.5 * fm.m1_error

    exact_matsubara = [τ^2 / (2.0 - 2.0 * cos(2π * m / M) + τ^2 * k) for m in 0:(lags - 1)]
    @test collect(fm.frequencies) ≈ [2π * m / β for m in 0:(lags - 1)]
    @test maximum(abs(fm.matsubara[i] - exact_matsubara[i]) / fm.matsubara_error[i] for i in 1:lags) < 3.5

    # Exact finite-M fidelity integral for displaced oscillator V(x) = k x^2 / 2 - θ x
    H = M ÷ 2
    exact_fid = τ^2 * (sum(m * exact_cxx[m + 1] for m in 1:(H - 1)) + 0.5 * H * exact_cxx[H + 1])
    @test abs(fm.fidelity_integral - exact_fid) < 3.5 * fm.fidelity_integral_error
end

@testset "Exact finite-M FidelitySusceptibility & OperatorITCF across Primitive, TakahashiImada, and Chin" begin
    # Covers even M and odd M for Primitive, TakahashiImada, and both M = 4L (8) and M = 4L + 2 (6) for Chin.
    cases = (
        ("Primitive M=8", Primitive(), 8, 2.0, 1, 1.0, 601),
        ("Primitive M=7 (odd)", Primitive(), 7, 1.75, 1, 1.0, 602),
        ("TakahashiImada M=8", TakahashiImada(), 8, 2.0, 1, 1.0, 603),
        ("Chin α=0.3 M=8 (4L)", Chin(; α = 0.3), 8, 2.0, 1, 1.0, 604),
        ("Chin α=0.3 M=6 (4L+2)", Chin(; α = 0.3), 6, 1.5, 1, 1.0, 605),
    )
    for (label, act, M, β, dim, k, seed) in cases
        ex = exact_ho_potential_correlators(M, β, dim, k, act)
        # First verify Wick formula equals independent exact Gaussian-determinant fidelity susceptibility
        @test ex.χ_F ≈ ex.χ_F_det rtol = 1.0e-7

        s0 = System(HarmonicTrap(k); N = 1, M, β, cell = Box(Periodic(16.0); dim), λ = 0.5, action = act, seed, initial_extent = 1.0)
        moves = (Displace(0.8), Reshape(max(2, M ÷ 2)))
        r = Replicas(s0, moves; count = 8)
        thermalise!(r; steps = 5_000)
        fid = FidelitySusceptibility(s0; parameter = Parameter.Potential)
        itcf = OperatorITCF(s0, ParameterOperator(Parameter.Potential))
        measure!(r, (fid, itcf); steps = 40_000, every = 10)

        f_est = estimate(fid)
        c_est = estimate(itcf)
        c_dist = distribution(itcf)

        @test abs(f_est.mean - ex.χ_F) < 3.5 * f_est.error
        @test abs(c_est.mean - ex.susceptibility) < 3.5 * c_est.error
        @test maximum(abs(c_dist.connected[i] - ex.conn[i]) / c_dist.connected_error[i] for i in eachindex(ex.conn)) < 3.5
        if act isa Chin
            @test_throws ArgumentError frequency_moments(itcf)
        else
            # For Primitive and TakahashiImada, OperatorITCF(ParameterOperator).fidelity_integral equals FidelitySusceptibility identically
            fm = frequency_moments(itcf)
            @test fm.fidelity_integral ≈ f_est.mean rtol = 1.0e-12
        end
    end
end

@testset "Exact finite-M interacting 2-boson fidelity susceptibility and cross-correlator" begin
    M, β, d, k, κ = 8, 1.6, 2, 1.0, 0.8
    s0 = System(HarmonicTrap(k), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim = d), λ = 0.5, seed = 701, initial_extent = 1.5)
    moves = canonical_moves(s0)
    r = Replicas(s0, moves; count = 8)
    thermalise!(r; steps = 8_000)
    fid_κ = FidelitySusceptibility(s0; parameter = Parameter.Interaction)
    cross = OperatorITCF(s0, ParameterOperator(Parameter.Interaction), ParameterOperator(Parameter.Potential))
    measure!(r, (fid_κ, cross); steps = 40_000, every = 10)

    exact_χF_κ = exact_two_boson_kappa_fidelity(M, β, d, k, κ)
    f_est = estimate(fid_κ)
    @test abs(f_est.mean - exact_χF_κ) < 3.5 * f_est.error

    # Exact mixed susceptibility χ_{κ, k} = -∂²F_M / (∂κ ∂k) = (1/β) ∂² ln Z_M / (∂κ ∂k)
    h = 1.0e-4
    exact_χ_cross = (
        exact_two_boson_lnZ(M, β, d, k + h, κ + h) - exact_two_boson_lnZ(M, β, d, k + h, κ - h) -
            exact_two_boson_lnZ(M, β, d, k - h, κ + h) + exact_two_boson_lnZ(M, β, d, k - h, κ - h)
    ) / (4.0 * h^2 * β)
    c_est = estimate(cross)
    @test abs(c_est.mean - exact_χ_cross) < 3.5 * c_est.error
end

@testset "Exact finite-M GrandCanonical chemical-potential fidelity susceptibility" begin
    β, M, d, κ, μ, cap = 1.0, 8, 2, 0.5, 1.0, 6
    s0 = System(
        HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(14.0); dim = d),
        seed = 801, initial_extent = 2.0, ensemble = GrandCanonical(μ; capacity = cap),
    )
    moves = worm_moves(s0)
    r = Replicas(s0, moves; count = 8)
    thermalise!(r; steps = 10_000)
    fid_μ = FidelitySusceptibility(s0; parameter = Parameter.ChemicalPotential)
    measure!(r, (fid_μ,); steps = 40_000, every = 10)

    Z, E = pair_ladder(β, M, d, cap; κ)
    gc = grand_canonical_moments(Z, E, β, μ; V = 1.0)
    exact_χF_μ = β^2 * gc.variance / 8.0
    f_est = estimate(fid_μ)
    @test abs(f_est.mean - exact_χF_μ) < 3.5 * f_est.error
end

@testset "Exact finite-M 1D Lieb-Liniger exact-propagator fidelity susceptibility" begin
    M, β, L, g = 6, 1.2, 6.0, 2.0
    s0 = System(NoPotential(), LiebLinigerInteraction(g); N = 2, M, β, cell = Box(Periodic(L); dim = 1), λ = 0.5, seed = 901)
    # Distinguishable particles (no Permute) decouple centre-of-mass and relative coordinates exactly on the ring.
    moves = (Displace(0.8), Reshape(3))
    r = Replicas(s0, moves; count = 8)
    thermalise!(r; steps = 5_000)
    fid_g = FidelitySusceptibility(s0; parameter = Parameter.Interaction)
    itcf_g = OperatorITCF(s0, ParameterOperator(Parameter.Interaction))
    measure!(r, (fid_g, itcf_g); steps = 40_000, every = 10)

    exact_χF_g = exact_ll_ring_fidelity(M, β, L, g)
    f_est = estimate(fid_g)
    @test abs(f_est.mean - exact_χF_g) < 3.5 * f_est.error
    @test frequency_moments(itcf_g).fidelity_integral ≈ f_est.mean rtol = 1.0e-12
end
