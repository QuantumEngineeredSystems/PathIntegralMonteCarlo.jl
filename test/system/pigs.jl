# compile-bound
# pocl-kernels
using KernelAbstractions: CPU
using LinearAlgebra: Symmetric, cholesky, inv, logdet, tr
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: Solo, propose!, accept!, reject!, is_possible, log_ratios, log_acceptance,
    log_weight, check_invariants, log_trial, trial_gradient, trial_gradient!, trial_laplacian, local_energy,
    AbstractTrialWavefunction, HostLoop, box_length, slice_weights, observe!, prepare_interaction, copy_configuration!,
    action_parameter_derivative, observable_sample_and_derivative

struct SumX end
(::SumX)(s::System, j::Int) = sum(view(positions(s), 1, j, 1:nparticles(s)))

# Exact finite-M 1D single-coordinate Gaussian precision matrix A(k, α) for HarmonicTrap(k)
# on OpenTime with GaussianTrial(α) (α = 0 for ConstantTrial), under Primitive, TakahashiImada
# or Chin (odd M).
function exact_open_ho_matrices(M::Int, τ::Real, λ::Float64, k::Real, α::Float64, action)
    A = zeros(typeof(τ), M, M)
    dAdτ = zeros(typeof(τ), M, M)
    inv_2λτ = 1.0 / (2.0 * λ * τ)
    inv_2λτ2 = 1.0 / (2.0 * λ * τ * τ)
    for j in 1:(M - 1)
        A[j, j] += inv_2λτ
        A[j + 1, j + 1] += inv_2λτ
        A[j, j + 1] -= inv_2λτ
        A[j + 1, j] -= inv_2λτ
        dAdτ[j, j] -= inv_2λτ2
        dAdτ[j + 1, j + 1] -= inv_2λτ2
        dAdτ[j, j + 1] += inv_2λτ2
        dAdτ[j + 1, j] += inv_2λτ2
    end
    for j in 1:M
        η = (j == 1 || j == M) ? 0.5 : 1.0
        c0, d0 = if action isa Primitive
            (1.0, 0.0)
        elseif action isa TakahashiImada
            (1.0, 1.0 / 12.0)
        else
            slice_weights(action, j)
        end
        c, d = η * c0, η * d0
        A[j, j] += τ * (c * k + 2.0 * d * τ^2 * λ * k^2)
        dAdτ[j, j] += c * k + 6.0 * d * τ^2 * λ * k^2
    end
    A[1, 1] += 2.0 * α
    A[M, M] += 2.0 * α
    return A, dAdτ
end

function exact_open_ho(N::Int, dim::Int, M::Int, β::Float64, λ::Float64, k::Float64, α::Float64, action)
    τ = β / (M - 1)
    A, dAdτ = exact_open_ho_matrices(M, τ, λ, k, α, action)
    Σ = inv(Symmetric(A))
    j_mid = cld(M, 2)
    shift_mid = if action isa Primitive
        1.0
    elseif action isa TakahashiImada
        1.0 + τ^2 * λ * k / 6.0
    else
        isodd(j_mid) ? 1.0 : 1.0 + τ^2 * λ * k / 3.0
    end
    x2_end = 0.5 * (Σ[1, 1] + Σ[M, M])
    x2_mid = shift_mid^2 * Σ[j_mid, j_mid]
    E_mixed = N * dim * (2.0 * λ * α + (0.5 * k - 4.0 * λ * α^2) * x2_end)
    E_therm = 0.5 * N * dim * (1.0 / τ + tr(Σ * dAdτ) / (M - 1))
    V_mid = 0.5 * N * dim * k * x2_mid
    return (; E_mixed, E_therm, V_mid, x2_end, x2_mid)
end

# -∂²_δ ln F at δ = 0 of the fidelity F = Z(k, k + δ) / √(Z(k) Z(k + δ)) per coordinate, from the determinants of the path
# whose left half (and half of its middle slice) has the stiffness k and whose right half has k + δ.
function exact_open_fidelity(M::Int, β::Float64, λ::Float64, k::Float64, α::Float64, action)
    m = cld(M, 2)
    function log_overlap(left, right)
        A, B = (exact_open_ho_matrices(M, big(β) / (M - 1), λ, x, α, action)[1] for x in (left, right))
        for j in m:M
            A[j, j] = j == m ? (A[j, j] + B[j, j]) / 2 : B[j, j]
        end
        return -logdet(A) / 2
    end
    θ, δ = big(k), big"1e-12"
    log_fidelity(θ′) = log_overlap(θ, θ′) - (log_overlap(θ, θ) + log_overlap(θ′, θ′)) / 2
    return Float64(-(log_fidelity(θ + δ) + log_fidelity(θ - δ)) / δ^2)
end

# The correlators of x and of O_j = ∂_k S_j / τ = g_j x_j² / 2 for one coordinate at every lag, over the pairs of slices
# nearest the middle, and the connected one of O, which subtracts the means of the slices nearest the middle, for each
# parity under Chin.
function exact_open_correlators(M::Int, β::Float64, λ::Float64, k::Float64, α::Float64, action)
    τ = β / (M - 1)
    Σ = inv(Symmetric(exact_open_ho_matrices(M, τ, λ, k, α, action)[1]))
    δ = 1.0e-3 # the matrix is a quadratic polynomial in k
    dA = (exact_open_ho_matrices(M, τ, λ, k + δ, α, action)[1] - exact_open_ho_matrices(M, τ, λ, k - δ, α, action)[1]) / (2δ)
    g = [dA[j, j] / τ for j in 1:M]
    O = [g[j] * Σ[j, j] / 2 for j in 1:M]
    central(k) = [(j, j + k) for j in 1:(M - k) if abs(2j + k - M - 1) <= 1]
    average(f, k) = sum(f(i, j) for (i, j) in central(k)) / length(central(k))
    nearest(parity) = (near = filter(j -> j % 2 == parity, 1:M); filter(j -> abs(2j - M - 1) == minimum(abs.(2 .* near .- (M + 1))), near))
    middle(j) = action isa Chin ? sum(O[nearest(j % 2)]) / length(nearest(j % 2)) : average((i, _) -> O[i], 0)
    lags = 0:(M ÷ 2)
    OO = [average((i, j) -> g[i] * g[j] * (Σ[i, i] * Σ[j, j] + 2 * Σ[i, j]^2) / 4, k) for k in lags]
    return (; x = [average((i, j) -> Σ[i, j], k) for k in lags], O = OO, connected = [OO[k + 1] - average((i, j) -> middle(i) * middle(j), k) for k in lags])
end

# The average of `f` over the Gaussian paths with covariance Σ by three Gauss-Hermite nodes per slice, exact for
# polynomials up to the fifth degree.
function path_average(f, source::System, Σ)
    L = cholesky(Symmetric(Σ)).L
    work = deepcopy(source)
    return sum(Iterators.product(ntuple(_ -> (-sqrt(3.0), 0.0, sqrt(3.0)), nslices(source))...)) do z
        parent(positions(source))[1, :, 1] .= L * collect(z)
        copy_configuration!(work, source)
        prod(iszero(node) ? 2 / 3 : 1 / 6 for node in z) .* f(work)
    end
end

# `o` after the two samples that its jackknife needs, both of the configuration of `s`.
function sampled(o, s)
    observe!(o, s)
    observe!(o, s)
    return o
end

@testset "Correlators and fidelity susceptibility of an open path without sampling: $(nameof(typeof(act))), M = $M" for (act, M) in (
        (Primitive(), 5), (Primitive(), 6), (TakahashiImada(), 5), (Chin(; α = 0.3), 5),
    )
    λ, k, α, β = 0.5, 1.0, 0.25, 1.6
    s = System(HarmonicTrap(k); N = 1, M, β, cell = Box(Periodic(16.0); dim = 1), λ, action = act, time = OpenTime(GaussianTrial(α)), seed = 1)
    Σ = inv(Symmetric(exact_open_ho_matrices(M, timestep(s), λ, k, α, act)[1]))
    op = ParameterOperator(Parameter.Potential)
    ref = exact_open_correlators(M, β, λ, k, α, act)
    raw = path_average(t -> [distribution(sampled(OperatorITCF(t, SumX()), t)).mean; distribution(sampled(OperatorITCF(t, op), t)).mean], s, Σ)
    @test raw ≈ [ref.x; ref.O] rtol = 1.0e-12
    if isodd(M)
        # the estimate at one configuration is S_L S_R - D²/4
        product, D, D2 = path_average(s, Σ) do t
            dS = action_parameter_derivative(t, Parameter.Potential)
            [estimate(sampled(FidelitySusceptibility(t; parameter = Parameter.Potential), t)).mean, dS, dS^2]
        end
        @test product + (D2 - D^2) / 4 ≈ exact_open_fidelity(M, β, λ, k, α, act) rtol = 1.0e-10
    end
end

@testset "Parameter derivatives of an open path are those of its weight: $label" for (label, interaction, θ, act) in (
        ("Primitive", HarmonicInteraction, 0.6, Primitive()),
        ("TakahashiImada", HarmonicInteraction, 0.6, TakahashiImada()),
        ("Chin", HarmonicInteraction, 0.6, Chin(; α = 0.3)),
        ("exact propagator", LiebLinigerInteraction, 2.0, Primitive()),
    )
    system(k, θ) = System(
        HarmonicTrap(k), interaction(θ); N = 3, M = 5, β = 1.6, cell = Box(Periodic(16.0); dim = 1),
        action = act, time = OpenTime(GaussianTrial(0.25)), seed = 12, initial_extent = 1.5,
    )
    s = system(1.0, θ)
    rough = deepcopy(s)
    parent(positions(rough)) .+= 0.3 .* sin.(LinearIndices(parent(positions(rough))))
    copy_configuration!(s, rough)
    δ = 1.0e-4
    for (parameter, at) in ((Parameter.Potential, δ -> system(1.0 + δ, θ)), (Parameter.Interaction, δ -> system(1.0, θ + δ)))
        slope(f) = (f(copy_configuration!(at(δ), s)) - f(copy_configuration!(at(-δ), s))) / (2δ)
        dS = action_parameter_derivative(s, parameter)
        @test dS ≈ -slope(log_weight) rtol = 1.0e-6
        @test timestep(s) * sum(ParameterOperator(parameter)(s, j) for j in 1:nslices(s)) ≈ dS rtol = 1.0e-12
        _, weight, dE, _ = observable_sample_and_derivative(ThermodynamicEnergy(s), s, parameter)
        @test dE / weight ≈ slope(t -> estimate(sampled(ThermodynamicEnergy(t), t)).mean) rtol = 1.0e-6
    end
end

# Exact finite-M 1D transfer matrix for two bosons in HarmonicTrap(k) with a smooth repulsive
# pair potential U_pair(r) and factorisable trial wavefunction ψ_T(x1, x2) = ψ_cm(R) ψ_rel(r).
function exact_two_boson_transfer_matrix(
        M::Int, β::Float64, λ::Float64, k::Float64, U_pair, ψ_rel, EL_rel, α_cm::Float64;
        rmax::Float64 = 7.0, ngrid::Int = 241,
    )
    τ = β / (M - 1)
    # Center-of-mass mode R = (x1 + x2)/2 has λ_cm = λ/2, V_cm(R) = k R^2 (stiffness 2k),
    # trial exp(-2 α_cm R^2) -> equivalent 1D oscillator in u = √2 R with (λ, k, α_cm).
    cm = exact_open_ho(1, 1, M, β, λ, k, α_cm, Primitive())

    # Relative mode r = x1 - x2 has λ_rel = 2λ, V_rel(r) = (k/4) r^2 + U_pair(|r|).
    λ_rel = 2.0 * λ
    rs = collect(range(-rmax, rmax; length = ngrid))
    dr = rs[2] - rs[1]
    V_rel = [0.25 * k * r^2 + U_pair(abs(r)) for r in rs]
    half_v = exp.(-0.5 * τ .* V_rel)
    pref = dr / sqrt(4.0 * π * λ_rel * τ)
    G = Matrix{Float64}(undef, ngrid, ngrid)
    for j in 1:ngrid, i in 1:ngrid
        d = rs[i] - rs[j]
        G[i, j] = pref * half_v[i] * exp(-d * d / (4.0 * λ_rel * τ)) * half_v[j]
    end
    psi = [ψ_rel(r) for r in rs]
    el = [EL_rel(r, V_rel[i]) for (i, r) in enumerate(rs)]
    # Propagate M - 1 links for total overlap and (M - 1) ÷ 2 links for middle slice (odd M).
    v_full = copy(psi)
    for _ in 1:(M - 1)
        v_full = G * v_full
    end
    half_steps = (M - 1) ÷ 2
    v_mid = copy(psi)
    for _ in 1:half_steps
        v_mid = G * v_mid
    end
    Z_rel = sum(psi .* v_full)
    E_mixed_rel = sum((el .* psi) .* v_full) / Z_rel
    mid_weights = v_mid .^ 2
    Z_mid = sum(mid_weights)
    r2_mid = sum((rs .^ 2) .* mid_weights) / Z_mid
    V_mid_rel = sum(V_rel .* mid_weights) / Z_mid
    return (;
        E_mixed = cm.E_mixed + E_mixed_rel,
        V_mid = cm.V_mid + V_mid_rel,
        r2_mid,
    )
end

# Custom user-defined trial wavefunction testing the public extension interface:
# ψ_T(R) = exp(-α Σ_p |r_p|² - γ Σ_{p < q} |r_p - r_q|²).
struct HarmonicJastrowTrial <: AbstractTrialWavefunction
    α::Float64
    γ::Float64
end

@inline wrap_diff(dx::Float64, L::Float64) = isfinite(L) ? dx - L * round(dx / L) : dx

function PathIntegralMonteCarlo.log_trial(ψ::HarmonicJastrowTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim, n = ndims(cell), size(R, 2)
    s1 = 0.0
    for p in 1:n, d in 1:dim
        s1 += R[d, p]^2
    end
    s2 = 0.0
    for p in 1:(n - 1), q in (p + 1):n
        for d in 1:dim
            Δ = wrap_diff(R[d, p] - R[d, q], box_length(cell, d))
            s2 += Δ * Δ
        end
    end
    return -ψ.α * s1 - ψ.γ * s2
end

function PathIntegralMonteCarlo.trial_gradient!(g::AbstractMatrix{Float64}, ψ::HarmonicJastrowTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim, n = ndims(cell), size(R, 2)
    for p in 1:n, d in 1:dim
        g[d, p] = -2.0 * ψ.α * R[d, p]
    end
    for p in 1:(n - 1), q in (p + 1):n, d in 1:dim
        Δ = wrap_diff(R[d, p] - R[d, q], box_length(cell, d))
        g[d, p] -= 2.0 * ψ.γ * Δ
        g[d, q] += 2.0 * ψ.γ * Δ
    end
    return g
end

function PathIntegralMonteCarlo.trial_laplacian(ψ::HarmonicJastrowTrial, R::AbstractMatrix{Float64}, cell::Box)
    dim, n = ndims(cell), size(R, 2)
    return -2.0 * dim * (ψ.α * n + ψ.γ * n * (n - 1))
end

@testset "Trial wavefunction gradient and Laplacian match finite differences" begin
    h_grad = 1.0e-6
    h_lap = 1.0e-4
    for dim in (1, 2, 3)
        cell = Box(Periodic(12.0); dim)
        R = [0.15 * d + 0.37 * p - 0.5 for d in 1:dim, p in 1:3]
        for ψ in (
                ConstantTrial(), GaussianTrial(0.7),
                JastrowTrial(0.4; power = 5.0), JastrowTrial(0.3; power = 3.0),
                JastrowTrial(0.4; power = 5.0, rcut = 3.5), JastrowTrial(0.3; power = 3.0, rcut = 4.0),
                HarmonicJastrowTrial(0.4, 0.25),
            )
            g = trial_gradient(ψ, R, cell)
            g_buf = zeros(size(R))
            trial_gradient!(g_buf, ψ, R, cell)
            @test g == g_buf
            lap = trial_laplacian(ψ, R, cell)
            f0 = log_trial(ψ, R, cell)
            lap_fd = 0.0
            for p in 1:size(R, 2), d in 1:dim
                Rp = copy(R)
                Rm = copy(R)
                Rp[d, p] += h_grad
                Rm[d, p] -= h_grad
                @test g[d, p] ≈ (log_trial(ψ, Rp, cell) - log_trial(ψ, Rm, cell)) / (2 * h_grad) atol = 1.0e-6 rtol = 1.0e-6
                Rp[d, p] = R[d, p] + h_lap
                Rm[d, p] = R[d, p] - h_lap
                lap_fd += (log_trial(ψ, Rp, cell) - 2 * f0 + log_trial(ψ, Rm, cell)) / (h_lap * h_lap)
            end
            @test lap ≈ lap_fd atol = 1.0e-5 rtol = 1.0e-5
        end
    end
    # Coinciding particles give -Inf for JastrowTrial; N = 1 and pairs beyond rcut give zero.
    cell2 = Box(Periodic(8.0); dim = 2)
    @test log_trial(JastrowTrial(0.5; power = 5.0), [0.1 0.1; 0.2 0.2], cell2) == -Inf
    @test log_trial(JastrowTrial(0.5; power = 5.0), reshape([0.3, -0.2], 2, 1), cell2) == 0.0
    @test trial_laplacian(JastrowTrial(0.5; power = 5.0), reshape([0.3, -0.2], 2, 1), cell2) == 0.0
    ψ_cut = JastrowTrial(0.5; power = 5.0, rcut = 1.5)
    R_far = [0.0 2.0; 0.0 0.0]
    @test log_trial(ψ_cut, R_far, cell2) == 0.0
    @test trial_gradient(ψ_cut, R_far, cell2) == zeros(2, 2)
    @test trial_laplacian(ψ_cut, R_far, cell2) == 0.0
    @test_throws ArgumentError GaussianTrial(0.0)
    @test_throws ArgumentError GaussianTrial(-1.0)
    @test_throws ArgumentError JastrowTrial(0.0; power = 5.0)
    @test_throws ArgumentError JastrowTrial(0.5; power = 0.0)
    @test_throws ArgumentError JastrowTrial(0.5; rcut = 0.0)
    @test_throws ArgumentError JastrowTrial(0.5; rcut = -1.0)
    @test_throws ArgumentError JastrowTrial(0.5; rcut = NaN)
end

@testset "OpenTime log_weight oracle matches every move log_ratios to 1e-12" begin
    r_tab = collect(range(0.0, 5.0; length = 65))
    U_gauss = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 1.5 .* exp.(-0.8 .* r_tab .^ 2)); rmax = 4.0)
    cases = (
        ("Primitive + ConstantTrial + NoInteraction", HarmonicTrap(1.0), NoInteraction(), Primitive(), ConstantTrial(), 5),
        ("Primitive + GaussianTrial + HarmonicInteraction", HarmonicTrap(1.0), HarmonicInteraction(0.6), Primitive(), GaussianTrial(0.4), 7),
        ("Primitive + JastrowTrial + Tabulated", HarmonicTrap(1.0), U_gauss, Primitive(), JastrowTrial(0.25; power = 4.0, rcut = 6.0), 5),
        ("Primitive + CustomTrial + HarmonicInteraction", HarmonicTrap(1.0), HarmonicInteraction(0.6), Primitive(), HarmonicJastrowTrial(0.3, 0.2), 5),
        ("TakahashiImada + GaussianTrial + NoInteraction", HarmonicTrap(1.0), NoInteraction(), TakahashiImada(), GaussianTrial(0.4), 5),
        ("TakahashiImada + GaussianTrial + HarmonicInteraction", HarmonicTrap(1.0), HarmonicInteraction(0.6), TakahashiImada(), GaussianTrial(0.4), 5),
        ("Chin + GaussianTrial + NoInteraction", HarmonicTrap(1.0), NoInteraction(), Chin(; α = 0.3), GaussianTrial(0.4), 5),
        ("Chin + JastrowTrial + HarmonicInteraction", HarmonicTrap(1.0), HarmonicInteraction(0.6), Chin(; α = 0.4), JastrowTrial(0.2; power = 5.0, rcut = 6.0), 5),
    )
    for (label, V, U, act, ψ, M) in cases
        @testset "$label" begin
            for cache_pairs in (true, false)
                s = System(
                    V, U; N = 3, M, β = 1.6, cell = Box(Periodic(16.0); dim = 2),
                    action = act, time = OpenTime(ψ), seed = 11, initial_extent = 1.5, cache_pairs,
                )
                @test timestep(s) ≈ 1.6 / (M - 1)
                @test check_invariants(s)
                moves = (Displace(0.8), MultiTryDisplace(0.6; trials = 3), Reshape(3), EndReshape(3))
                thermalise!(s, moves; steps = 80)
                @test check_invariants(s)
                for move in moves
                    checked = 0
                    for _ in 1:40
                        s_copy = deepcopy(s)
                        plan = propose!(move, s_copy, Solo(s_copy))
                        is_possible(plan) || continue
                        ratios = log_ratios(move, s_copy, plan)
                        @test ratios.target + ratios.proposal ≈ log_acceptance(plan) atol = 1.0e-12
                        if isfinite(ratios.target)
                            lw0 = log_weight(s_copy)
                            accept!(move, s_copy, plan)
                            lw1 = log_weight(s_copy)
                            @test ratios.target ≈ lw1 - lw0 atol = 1.0e-11 * max(1.0, abs(lw0)) rtol = 1.0e-11
                            @test check_invariants(s_copy)
                            checked += 1
                            checked == 8 && break
                        else
                            reject!(move, s_copy, plan)
                        end
                    end
                    @test checked >= 5
                end
                # Verify ThermodynamicEnergy matches -∂ log_weight / ∂β by central finite difference in τ.
                e_obs = ThermodynamicEnergy(s)
                observe!(e_obs, s)
                τ0 = timestep(s)
                dτ = 1.0e-6 * τ0
                e_fd = -(log_weight(s; τ = τ0 + dτ) - log_weight(s; τ = τ0 - dτ)) / (2.0 * dτ * (M - 1))
                # Read the single sample directly via a 2-sample copy.
                observe!(e_obs, s)
                @test estimate(e_obs).mean ≈ e_fd atol = 1.0e-6 rtol = 1.0e-6
            end
        end
    end
end

@testset "Exact finite-M harmonic oscillator on OpenTime" begin
    λ, k = 0.5, 1.0
    ω = sqrt(2.0 * λ * k)
    α_exact = ω / (4.0 * λ)

    @testset "Exact GaussianTrial has zero variance at finite M = $M, dim = $dim" for (M, dim) in ((5, 1), (9, 2), (5, 3))
        N = 2
        β = 1.6
        s = System(
            HarmonicTrap(k); N, M, β, cell = Box(Periodic(16.0); dim), λ,
            time = OpenTime(GaussianTrial(α_exact)), seed = 20 + M + dim, initial_extent = 1.5,
        )
        moves = canonical_moves(s)
        e_mix = MixedEnergy(s)
        v_mid = PotentialEnergy(s)
        thermalise!(s, moves; steps = 5_000)
        measure!(s, moves, (e_mix, v_mid); steps = 20_000, every = 5)
        E0 = 0.5 * N * dim * ω
        est = estimate(e_mix)
        @test est.mean ≈ E0 atol = 1.0e-13
        @test est.error < 1.0e-13
        ref = exact_open_ho(N, dim, M, β, λ, k, α_exact, Primitive())
        @test ref.E_mixed ≈ E0 atol = 1.0e-13
        v_est = estimate(v_mid)
        @test abs(v_est.mean - ref.V_mid) <= 4.0 * v_est.error
    end

    @testset "Non-exact GaussianTrial and ConstantTrial match exact finite-M formula" begin
        for (label, M, β, ψ, α, act) in (
                ("M=5, α=0.15, Primitive", 5, 1.2, GaussianTrial(0.15), 0.15, Primitive()),
                ("M=9, α=0.90, Primitive", 9, 2.0, GaussianTrial(0.9), 0.9, Primitive()),
                ("M=5, ConstantTrial, Primitive", 5, 1.6, ConstantTrial(), 0.0, Primitive()),
                ("M=5, α=0.25, TakahashiImada", 5, 1.6, GaussianTrial(0.25), 0.25, TakahashiImada()),
                ("M=5, α=0.25, Chin(0.3)", 5, 1.6, GaussianTrial(0.25), 0.25, Chin(; α = 0.3)),
                ("M=7, α=0.25, Chin(0.3)", 7, 2.4, GaussianTrial(0.25), 0.25, Chin(; α = 0.3)),
            )
            @testset "$label" begin
                s = System(
                    HarmonicTrap(k); N = 1, M, β, cell = Box(Periodic(16.0); dim = 1), λ,
                    action = act, time = OpenTime(ψ), seed = 101, initial_extent = 1.5,
                )
                moves = canonical_moves(s)
                e_mix = MixedEnergy(s)
                e_th = ThermodynamicEnergy(s)
                v_mid = PotentialEnergy(s)
                dens = Density(s; nbins = 32)
                x_itcf, v_itcf = OperatorITCF(s, SumX()), OperatorITCF(s, ParameterOperator(Parameter.Potential))
                dE = ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Potential)
                thermalise!(s, moves; steps = 15_000)
                measure!(s, moves, (e_mix, e_th, v_mid, dens, x_itcf, v_itcf, dE); steps = 120_000, every = 4)
                ref = exact_open_ho(1, 1, M, β, λ, k, α, act)
                em, et, vm = estimate(e_mix), estimate(e_th), estimate(v_mid)
                @test abs(em.mean - ref.E_mixed) <= 4.0 * em.error
                @test abs(et.mean - ref.E_therm) <= 4.0 * et.error
                @test abs(vm.mean - ref.V_mid) <= 4.0 * vm.error
                exact_dE = (exact_open_ho(1, 1, M, β, λ, k + 1.0e-4, α, act).E_therm - exact_open_ho(1, 1, M, β, λ, k - 1.0e-4, α, act).E_therm) / 2.0e-4
                @test abs(estimate(dE).mean - exact_dE) <= 4.0 * estimate(dE).error
                itcf = exact_open_correlators(M, β, λ, k, α, act)
                xx, vv = distribution(x_itcf), distribution(v_itcf)
                @test all(abs.(xx.connected .- itcf.x) .<= 4.0 .* xx.connected_error)
                @test all(abs.(vv.connected .- itcf.connected) .<= 4.0 .* vv.connected_error)
                trapezoid = β / (M - 1) * (2.0 * sum(itcf.connected) - itcf.connected[1] - itcf.connected[end])
                @test abs(estimate(v_itcf).mean - trapezoid) <= 4.0 * estimate(v_itcf).error
                # Density integral equals N = 1 and middle-slice ⟨x²⟩ from density matches exact x2_mid.
                d_dist = distribution(dens)
                dx = d_dist.axis[2] - d_dist.axis[1]
                @test sum(d_dist.mean) * dx ≈ 1.0 atol = 1.0e-12
                x2_from_dens = sum((d_dist.axis .^ 2) .* d_dist.mean) * dx
                @test abs(x2_from_dens - ref.x2_mid) < 0.08
            end
        end
    end

    @testset "Chin middle-slice single-slice shift is α-independent to O(τ⁴)" begin
        # Exact ground state |ψ_T⟩ = |0⟩ has exact continuum V_mid = ω / 4 = 0.25.
        # Under Chin(; α), the §31 single-slice shift (0 for odd j_mid, τ²λ/3 for even j_mid)
        # gives O(τ⁴) convergence to V_0 and O(τ⁴) independence of α for both odd and even j_mid.
        V0 = 0.25 * ω
        for (M, β) in ((5, 1.0), (7, 1.5))
            v_vals = [exact_open_ho(1, 1, M, β, λ, k, α_exact, Chin(; α)).V_mid for α in (0.0, 0.3, 0.7)]
            @test maximum(abs.(v_vals .- V0)) < 1.0e-4
            @test maximum(v_vals) - minimum(v_vals) < 1.0e-4
            # Verify scaling with τ -> τ / 2 reduces the error by roughly 2⁴ = 16.
            err_coarse = abs(exact_open_ho(1, 1, M, β, λ, k, α_exact, Chin(; α = 0.3)).V_mid - V0)
            err_fine = abs(exact_open_ho(1, 1, 2 * M - 1, β, λ, k, α_exact, Chin(; α = 0.3)).V_mid - V0)
            @test err_fine < err_coarse / 12.0
        end
    end
end

@testset "Exact finite-M 2-body interacting PIGS systems" begin
    λ, k = 0.5, 1.0

    @testset "Two bosons in HarmonicTrap + HarmonicInteraction (exact normal modes)" begin
        κ = 0.75
        M, β = 5, 1.2
        ω_cm = sqrt(2.0 * λ * k)
        ω_rel = sqrt(2.0 * λ * (k + 2.0 * κ))
        # Exact ground-state trial wavefunction via custom HarmonicJastrowTrial: zero variance!
        ψ_exact = HarmonicJastrowTrial(ω_cm / (4.0 * λ), (ω_rel - ω_cm) / (8.0 * λ))
        s_ex = System(
            HarmonicTrap(k), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim = 1), λ,
            time = OpenTime(ψ_exact), seed = 201, initial_extent = 1.5,
        )
        m_ex = canonical_moves(s_ex)
        e_ex = MixedEnergy(s_ex)
        thermalise!(s_ex, m_ex; steps = 2_000)
        measure!(s_ex, m_ex, (e_ex,); steps = 5_000, every = 5)
        @test estimate(e_ex).mean ≈ 0.5 * (ω_cm + ω_rel) atol = 1.0e-12
        @test estimate(e_ex).error < 1.0e-12

        # Non-exact GaussianTrial(0.35): check MixedEnergy, ThermodynamicEnergy, PotentialEnergy, PairDistance!
        α = 0.35
        s = System(
            HarmonicTrap(k), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim = 1), λ,
            time = OpenTime(GaussianTrial(α)), seed = 202, initial_extent = 1.5,
        )
        moves = canonical_moves(s)
        e_mix, e_th, v_mid = MixedEnergy(s), ThermodynamicEnergy(s), PotentialEnergy(s)
        pd = PairDistance(s; rmax = 6.0, nbins = 24)
        pc = PairCorrelation(s; rmax = 6.0, nbins = 24)
        χF = FidelitySusceptibility(s; parameter = Parameter.Interaction)
        thermalise!(s, moves; steps = 15_000)
        measure!(s, moves, (e_mix, e_th, v_mid, pd, pc, χF); steps = 120_000, every = 4)
        # the stiffness k + 2κ of the relative coordinate has the slope 2
        @test abs(estimate(χF).mean - 4.0 * exact_open_fidelity(M, β, λ, k + 2.0 * κ, α, Primitive())) <= 4.0 * estimate(χF).error

        ref_cm = exact_open_ho(1, 1, M, β, λ, k, α, Primitive())
        ref_rel = exact_open_ho(1, 1, M, β, λ, k + 2.0 * κ, α, Primitive())
        em, et, vm, pde = estimate(e_mix), estimate(e_th), estimate(v_mid), estimate(pd)
        @test abs(em.mean - (ref_cm.E_mixed + ref_rel.E_mixed)) <= 4.0 * em.error
        @test abs(et.mean - (ref_cm.E_therm + ref_rel.E_therm)) <= 4.0 * et.error
        @test abs(vm.mean - (ref_cm.V_mid + ref_rel.V_mid)) <= 4.0 * vm.error
        @test abs(pde.mean - 2.0 * ref_rel.x2_mid) <= 4.0 * pde.error
        # Quantitative 1D PairCorrelation normalization on OpenTime: (2/L) ∫_0^rmax g(r) dr ≈ 1
        pc_dist = distribution(pc)
        @test all(isfinite, pc_dist.mean)
        Δr = pc_dist.axis[2] - pc_dist.axis[1]
        @test sum(pc_dist.mean) * (2.0 * Δr / 16.0) ≈ 1.0 atol = 0.02

        # Coupled-force TakahashiImada and Chin statistical checks against exact finite-M normal modes
        for (act_label, act, M_act, seed_act) in (
                ("TakahashiImada coupled-force", TakahashiImada(), 5, 203),
                ("Chin(0.3) coupled-force", Chin(; α = 0.3), 5, 204),
                ("Chin(0.3) coupled-force M=7", Chin(; α = 0.3), 7, 205),
            )
            @testset "$act_label" begin
                sa = System(
                    HarmonicTrap(k), HarmonicInteraction(κ); N = 2, M = M_act, β, cell = Box(Periodic(16.0); dim = 1), λ,
                    action = act, time = OpenTime(GaussianTrial(α)), seed = seed_act, initial_extent = 1.5,
                )
                ma = canonical_moves(sa)
                ema, eta, vma = MixedEnergy(sa), ThermodynamicEnergy(sa), PotentialEnergy(sa)
                pda = PairDistance(sa; rmax = 6.0, nbins = 24)
                dEa = ParameterDerivative(sa, ThermodynamicEnergy(sa); parameter = Parameter.Interaction)
                thermalise!(sa, ma; steps = 15_000)
                measure!(sa, ma, (ema, eta, vma, pda, dEa); steps = 120_000, every = 4)
                E_rel(κ) = exact_open_ho(1, 1, M_act, β, λ, k + 2.0 * κ, α, act).E_therm
                @test abs(estimate(dEa).mean - (E_rel(κ + 1.0e-4) - E_rel(κ - 1.0e-4)) / 2.0e-4) <= 4.0 * estimate(dEa).error
                rcm = exact_open_ho(1, 1, M_act, β, λ, k, α, act)
                rrel = exact_open_ho(1, 1, M_act, β, λ, k + 2.0 * κ, α, act)
                @test abs(estimate(ema).mean - (rcm.E_mixed + rrel.E_mixed)) <= 4.0 * estimate(ema).error
                @test abs(estimate(eta).mean - (rcm.E_therm + rrel.E_therm)) <= 4.0 * estimate(eta).error
                @test abs(estimate(vma).mean - (rcm.V_mid + rrel.V_mid)) <= 4.0 * estimate(vma).error
                @test abs(estimate(pda).mean - 2.0 * rrel.x2_mid) <= 4.0 * estimate(pda).error
            end
        end
    end

    @testset "Two bosons in HarmonicTrap + repulsive Gaussian potential vs exact transfer matrix" begin
        A0, γ_int = 2.0, 0.5
        U_func(r) = A0 * exp(-γ_int * r * r)
        r_tab = collect(range(0.0, 7.0; length = 141))
        U_int = PrimitivePairInteraction(TabulatedPairPotential(r_tab, U_func.(r_tab)); rmax = 6.0)
        M, β = 5, 1.2
        α = 0.4
        s = System(
            HarmonicTrap(k), U_int; N = 2, M, β, cell = Box(Periodic(16.0); dim = 1), λ,
            time = OpenTime(GaussianTrial(α)), seed = 301, initial_extent = 1.5,
        )
        moves = canonical_moves(s)
        e_mix, v_mid, pd = MixedEnergy(s), PotentialEnergy(s), PairDistance(s; rmax = 6.0, nbins = 24)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (e_mix, v_mid, pd); steps = 160_000, every = 4)

        # For GaussianTrial(α), ψ_rel(r) = exp(-α r² / 2), -λ_rel ψ_rel''/ψ_rel = 2λ (α - α² r²).
        ref = exact_two_boson_transfer_matrix(
            M, β, λ, k,
            r -> r >= 6.0 ? 0.0 : U_func(r),
            r -> exp(-0.5 * α * r * r),
            (r, Vrel) -> 2.0 * λ * (α - α * α * r * r) + Vrel,
            α,
        )
        em, vm, pde = estimate(e_mix), estimate(v_mid), estimate(pd)
        @test abs(em.mean - ref.E_mixed) <= 4.0 * em.error
        @test abs(vm.mean - ref.V_mid) <= 4.0 * vm.error
        @test abs(pde.mean - ref.r2_mid) <= 4.0 * pde.error
    end

    @testset "Two bosons in HarmonicTrap + JastrowTrial vs exact transfer matrix" begin
        M, β = 5, 1.2
        b, m, rcut = 0.4, 4.0, 7.0
        s = System(
            HarmonicTrap(k), HarmonicInteraction(0.5); N = 2, M, β, cell = Box(Periodic(16.0); dim = 1), λ,
            time = OpenTime(JastrowTrial(b; power = m, rcut)), seed = 305, initial_extent = 1.5,
        )
        moves = canonical_moves(s)
        e_mix, v_mid, pd = MixedEnergy(s), PotentialEnergy(s), PairDistance(s; rmax = 6.0, nbins = 24)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (e_mix, v_mid, pd); steps = 160_000, every = 4)

        # Shifted-force relative trial ψ_rel(r) = exp(u(|r|)) for |r| < rcut, 1 for |r| >= rcut.
        u_cut = -(b / rcut)^m
        du_cut = m * (b / rcut)^m / rcut
        function ψ_rel(r)
            ar = abs(r)
            ar < 1.0e-12 && return 0.0
            ar >= rcut && return 1.0
            return exp(-(b / ar)^m - u_cut - (ar - rcut) * du_cut)
        end
        function EL_rel(r, Vrel)
            ar = abs(r)
            (ar < 1.0e-12 || ar >= rcut) && return Vrel
            bm = (b / ar)^m
            u1 = m * bm / ar - du_cut
            u2 = -m * (m + 1.0) * bm / (ar * ar)
            return -2.0 * λ * (u2 + u1 * u1) + Vrel
        end
        ref = exact_two_boson_transfer_matrix(
            M, β, λ, k, r -> 0.5 * 0.5 * r * r, ψ_rel, EL_rel, 0.0; rmax = 7.0, ngrid = 241,
        )
        em, vm, pde = estimate(e_mix), estimate(v_mid), estimate(pd)
        @test abs(em.mean - ref.E_mixed) <= 4.0 * em.error
        @test abs(vm.mean - ref.V_mid) <= 4.0 * vm.error
        @test abs(pde.mean - ref.r2_mid) <= 4.0 * pde.error
    end

    @testset "Periodic NoPotential() MixedEnergy and PairCorrelation on OpenTime" begin
        # Two free bosons in a periodic 1D box (L = 4.0, E_0 = 0): shifted-force JastrowTrial
        # with rcut = L / 2 = 2.0 is C^1-periodic across |Δ| = L / 2, so MixedEnergy is unbiased
        # (E_1 = 2 λ (2π/L)^2 = π^2/4 ≈ 2.47, exp(-β E_1) < 1e-6 at β = 6.0).
        s_free_j = System(
            NoPotential(); N = 2, M = 7, β = 6.0, cell = Box(Periodic(4.0); dim = 1), λ = 0.5,
            time = OpenTime(JastrowTrial(0.8; power = 5.0, rcut = 2.0)), seed = 311,
        )
        m_free_j = canonical_moves(s_free_j)
        e_free_j = MixedEnergy(s_free_j)
        thermalise!(s_free_j, m_free_j; steps = 15_000)
        measure!(s_free_j, m_free_j, (e_free_j,); steps = 120_000, every = 4)
        est_fj = estimate(e_free_j)
        @test abs(est_fj.mean) <= 4.0 * est_fj.error

        # Uniform free gas with ConstantTrial: g(r) = 1 identically on the middle slice.
        s_uni = System(
            NoPotential(); N = 3, M = 5, β = 1.6, cell = Box(Periodic(6.0); dim = 2), λ = 0.5,
            time = OpenTime(ConstantTrial()), seed = 312,
        )
        m_uni = canonical_moves(s_uni)
        pc_uni = PairCorrelation(s_uni; nbins = 12, rmax = 3.0)
        thermalise!(s_uni, m_uni; steps = 10_000)
        measure!(s_uni, m_uni, (pc_uni,); steps = 80_000, every = 4)
        d_uni = distribution(pc_uni)
        @test all(i -> abs(d_uni.mean[i] - 1.0) <= 4.0 * d_uni.error[i], eachindex(d_uni.mean))
    end
end

@testset "OpenTime Tempering and TemperingBatch on SerialEx and KernelEx(HostLoop())" begin
    λ, k, M = 0.5, 1.0, 5
    cell1 = Box(Periodic(16.0); dim = 1)

    # 1. Tempering varying β on SerialEx and KernelEx(HostLoop()) (exercises same_static_move(::EndReshape, ::EndReshape))
    betas = [1.0, 1.8]
    α_fixed = 0.35
    for (ex_label, ex) in (("SerialEx", SerialEx()), ("KernelEx(HostLoop)", KernelEx(HostLoop())))
        @testset "Beta Tempering ($ex_label)" begin
            rungs = [
                System(HarmonicTrap(k); N = 1, M, β = b, cell = cell1, λ, time = OpenTime(GaussianTrial(α_fixed)), seed = 600 + i, initial_extent = 1.5)
                    for (i, b) in enumerate(betas)
            ]
            t = Tempering(rungs, canonical_moves(rungs[1]))
            obs = [(MixedEnergy(t[i]),) for i in eachindex(t)]
            thermalise!(t; steps = 10_000, swap_every = 10, executor = ex)
            measure!(t, obs; steps = 60_000, every = 4, swap_every = 10, executor = ex)
            @test all(r -> r > 0.0, swap_rates(t))
            for (i, b) in enumerate(betas)
                ref = exact_open_ho(1, 1, M, b, λ, k, α_fixed, Primitive())
                est = estimate(obs[i][1])
                @test abs(est.mean - ref.E_mixed) <= 4.0 * est.error
            end
        end
    end

    # 2. Tempering varying OpenTime(GaussianTrial(α)) on SerialEx and KernelEx(HostLoop())
    # Verifies deo_swap_pair! routes RungSlot time through log_weight_ratio (including Δ ln ψ_T).
    alphas = [0.2, 0.5, 0.9]
    β_fix = 1.6
    for (ex_label, ex) in (("SerialEx", SerialEx()), ("KernelEx(HostLoop)", KernelEx(HostLoop())))
        @testset "Trial Tempering ($ex_label)" begin
            rungs = [
                System(HarmonicTrap(k); N = 1, M, β = β_fix, cell = cell1, λ, time = OpenTime(GaussianTrial(a)), seed = 620 + i, initial_extent = 1.5)
                    for (i, a) in enumerate(alphas)
            ]
            t = Tempering(rungs, canonical_moves(rungs[1]))
            obs = [(MixedEnergy(t[i]),) for i in eachindex(t)]
            thermalise!(t; steps = 10_000, swap_every = 10, executor = ex)
            measure!(t, obs; steps = 80_000, every = 4, swap_every = 10, executor = ex)
            @test all(r -> r > 0.0, swap_rates(t))
            for (i, a) in enumerate(alphas)
                ref = exact_open_ho(1, 1, M, β_fix, λ, k, a, Primitive())
                est = estimate(obs[i][1])
                @test abs(est.mean - ref.E_mixed) <= 4.0 * est.error
            end
        end
    end

    # 3. TemperingBatch: BetaRungs and BuiltRungs (varying trial) on KernelEx(HostLoop())
    @testset "TemperingBatch BetaRungs and BuiltRungs" begin
        ex = KernelEx(HostLoop())
        s_base = System(HarmonicTrap(k); N = 1, M, β = betas[1], cell = cell1, λ, time = OpenTime(GaussianTrial(α_fixed)), seed = 640, initial_extent = 1.5)
        tb_beta = TemperingBatch(s_base, canonical_moves(s_base), betas; ladders = 2)
        obs_beta = [(MixedEnergy(s_base),) for _ in betas]
        thermalise!(tb_beta; steps = 8_000, swap_every = 10, executor = ex)
        measure!(tb_beta, obs_beta; steps = 40_000, every = 4, swap_every = 10, executor = ex)
        @test all(r -> r > 0.0, swap_rates(tb_beta))
        for (i, b) in enumerate(betas)
            ref = exact_open_ho(1, 1, M, b, λ, k, α_fixed, Primitive())
            est = estimate(obs_beta[i][1])
            @test abs(est.mean - ref.E_mixed) <= 4.0 * est.error
        end

        build_trial(a, seed) = System(
            HarmonicTrap(k); N = 1, M, β = β_fix, cell = cell1, λ,
            time = OpenTime(GaussianTrial(a)), seed, initial_extent = 1.5,
        )
        tb_trial = TemperingBatch(build_trial, canonical_moves(s_base), alphas; ladders = 2, seed = 650)
        obs_trial = [(MixedEnergy(build_trial(a, 660 + i)),) for (i, a) in enumerate(alphas)]
        thermalise!(tb_trial; steps = 8_000, swap_every = 10, executor = ex)
        measure!(tb_trial, obs_trial; steps = 40_000, every = 4, swap_every = 10, executor = ex)
        @test all(r -> r > 0.0, swap_rates(tb_trial))
        for (i, a) in enumerate(alphas)
            ref = exact_open_ho(1, 1, M, β_fix, λ, k, a, Primitive())
            est = estimate(obs_trial[i][1])
            @test abs(est.mean - ref.E_mixed) <= 4.0 * est.error
        end
    end
end

@testset "projection_convergence helper" begin
    # Unconverged short β (0.4 -> 0.8) vs converged large β (4.0 -> 6.0) with non-exact α = 0.15.
    λ, k, τ = 0.5, 1.0, 0.2
    function run_at(β, seed; steps = 30_000)
        s = System(
            HarmonicTrap(k); N = 1, β, τ, cell = Box(Periodic(24.0); dim = 1), λ,
            time = OpenTime(GaussianTrial(0.15)), seed, initial_extent = 1.5,
        )
        moves = canonical_moves(s)
        e = MixedEnergy(s)
        thermalise!(s, moves; steps = min(5_000, steps))
        measure!(s, moves, (e,); steps, every = 4)
        return e
    end
    e_short = [run_at(0.4, 401), run_at(0.8, 402)]
    c_short = projection_convergence([0.4, 0.8], e_short; sigma = 2.0)
    @test !c_short.converged
    @test c_short.difference < 0.0
    @test abs(c_short.pull) > 2.0

    e_long = [run_at(4.0, 403), run_at(6.0, 404)]
    c_long = projection_convergence([4.0, 6.0], e_long; sigma = 3.0)
    @test c_long.converged
    @test c_long.plateau
    @test c_long.betas == [4.0, 6.0]
    @test length(c_long.means) == 2 && length(c_long.errors) == 2

    # Hardening: under-sampled (non-plateau) runs do not report converged = true
    e_tiny = [run_at(4.0, 405; steps = 20), run_at(6.0, 406; steps = 20)]
    c_tiny = projection_convergence([4.0, 6.0], e_tiny; sigma = 100.0)
    @test !c_tiny.plateau
    @test !c_tiny.converged

    # Hardening: zero-error degenerate estimates (ConstantTrial on free gas, E_L === 0) do not report converged = true
    e_zero = map((1.0, 2.0)) do β
        s = System(NoPotential(); N = 1, M = 5, β, cell = Box(Periodic(6.0); dim = 1), λ, time = OpenTime(ConstantTrial()), seed = 407)
        m = canonical_moves(s)
        e = MixedEnergy(s)
        measure!(s, m, (e,); steps = 200, every = 4)
        e
    end
    c_zero = projection_convergence([1.0, 2.0], e_zero; sigma = 2.0)
    @test c_zero.error == 0.0
    @test !c_zero.converged

    @test_throws ArgumentError projection_convergence([1.0], [e_long[1]])
    @test_throws ArgumentError projection_convergence([2.0, 1.0], e_long)
    @test_throws ArgumentError projection_convergence([1.0, 2.0], [e_long[1]])
    @test_throws ArgumentError projection_convergence([1.0, 2.0], e_long; sigma = 0.0)
end

@testset "Boundary refusals and state IO round-trip on OpenTime" begin
    cell2 = Box(Periodic(16.0); dim = 2)
    # Ensemble refusal
    @test_throws ArgumentError System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.0, cell = cell2, ensemble = GrandCanonical(0.0; capacity = 4), time = OpenTime(ConstantTrial()))
    # Chin parity: even M refused on OpenTime, odd M accepted
    @test_throws ArgumentError System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = cell2, action = Chin(), time = OpenTime(ConstantTrial()))
    s_open = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2, time = OpenTime(GaussianTrial(0.5)), seed = 501, initial_extent = 1.5)
    s_per = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = cell2, time = PeriodicTime(), seed = 502, initial_extent = 1.5)

    # Incompatible moves and to_sector! on OpenTime
    @test_throws ArgumentError worm_moves(s_open)
    @test_throws ArgumentError to_sector!(s_open, (Displace(0.5), OpenClose(2)), Sector.G)
    for bad_move in (Permute(2), Wind(), OpenClose(2), AdvanceRecede(2), Swap(2), EventChainDisplace(1.0), DelayedAcceptance(Displace(1.0), CoarseSliceScreen(2)))
        @test_throws ArgumentError thermalise!(s_open, (Displace(0.5), bad_move); steps = 1)
    end
    # EndReshape refused on PeriodicTime
    @test_throws ArgumentError thermalise!(s_per, (Displace(0.5), EndReshape(2)); steps = 1)

    # Periodic boundary refusals for MixedEnergy: GaussianTrial on small periodic NoPotential box,
    # and JastrowTrial with rcut > L/2 or rcut = Inf on periodic box.
    s_gauss_small = System(NoPotential(); N = 2, M = 5, β = 1.0, cell = Box(Periodic(4.0); dim = 1), time = OpenTime(GaussianTrial(0.5)), seed = 506)
    @test_throws ArgumentError MixedEnergy(s_gauss_small)
    @test ThermodynamicEnergy(s_gauss_small) isa ThermodynamicEnergy
    s_gauss_large = System(NoPotential(); N = 2, M = 5, β = 1.0, cell = Box(Periodic(12.0); dim = 1), time = OpenTime(GaussianTrial(0.5)), seed = 507)
    @test MixedEnergy(s_gauss_large) isa MixedEnergy
    s_jastrow_inf = System(NoPotential(); N = 2, M = 5, β = 1.0, cell = Box(Periodic(4.0); dim = 1), time = OpenTime(JastrowTrial(0.5; power = 5.0)), seed = 508)
    @test_throws ArgumentError MixedEnergy(s_jastrow_inf)
    s_jastrow_bigcut = System(NoPotential(); N = 2, M = 5, β = 1.0, cell = Box(Periodic(4.0); dim = 1), time = OpenTime(JastrowTrial(0.5; power = 5.0, rcut = 2.5)), seed = 509)
    @test_throws ArgumentError MixedEnergy(s_jastrow_bigcut)

    # Incompatible observables on OpenTime
    @test_throws ArgumentError MixedEnergy(s_per)
    @test_throws ArgumentError local_energy(s_per, 1)
    for obs_fn in (
            VirialEnergy, CentroidVirialEnergy, PermutationCycles, WindingNumber,
            RotationalSuperfluidFraction, ParticleNumber, Compressibility,
            DensityITCF, StructureFactor, SpecificHeat,
            s -> ParameterDerivative(s, PairDistance(s; rmax = 4.0)),
            ControlVariateEnergy,
        )
        @test_throws ArgumentError obs_fn(s_open)
    end
    @test_throws "average ParameterOperator(parameter)(s, j)" FreeEnergyDerivative(s_open; parameter = Parameter.Potential)
    @test_throws "Matsubara" frequency_moments(sampled(OperatorITCF(s_open, SumX()), s_open))
    open_path(M, action) = System(HarmonicTrap(1.0); N = 2, M, β = 1.0, cell = cell2, action, time = OpenTime(ConstantTrial()), initial_extent = 1.5)
    @test_throws "at least 5 beads" OperatorITCF(open_path(4, Primitive()), SumX())
    @test_throws "odd bead count" FidelitySusceptibility(open_path(6, Primitive()); parameter = Parameter.Potential)
    @test_throws "M = 4k + 1 under Chin" FidelitySusceptibility(open_path(7, Chin()); parameter = Parameter.Potential)

    # A time series streams the energy of an open path and its weights in open targets, and refuses the pair distance
    # (its sample averages over every slice) and a target of the other time boundary.
    measure_series(s, series) = measure!(s, canonical_moves(s), (series,); steps = 10, every = 5)
    buf_series = IOBuffer()
    measure_series(s_open, TimeSeries(buf_series, (ThermodynamicEnergy(s_open),); targets = [s_open]))
    @test all(abs.(read_series(seekstart(buf_series)).log_weights) .< 1.0e-10)
    @test_throws ArgumentError measure_series(s_open, TimeSeries(IOBuffer(), (PairDistance(s_open; rmax = 4.0),)))
    s_per_same = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2, seed = 510, initial_extent = 1.5)
    @test_throws "time boundary" measure_series(s_open, TimeSeries(IOBuffer(), (ThermodynamicEnergy(s_open),); targets = [s_per_same]))
    s_open_free = System(NoPotential(); N = 2, M = 5, β = 1.0, cell = Box(Periodic(6.0); dim = 2), time = OpenTime(ConstantTrial()), seed = 503)
    @test_throws ArgumentError WindingSuperfluidFraction(s_open_free)
    @test_throws ArgumentError Pressure(s_open_free)

    # Exact pair propagator and impenetrable core refused by MixedEnergy, PotentialEnergy, and local_energy
    U_contact = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    s_contact = System(HarmonicTrap(1.0), U_contact; N = 2, M = 5, β = 1.0, cell = cell2, time = OpenTime(ConstantTrial()), seed = 504, initial_extent = 1.5)
    @test_throws ArgumentError MixedEnergy(s_contact)
    @test_throws ArgumentError PotentialEnergy(s_contact)
    @test_throws ArgumentError local_energy(s_contact, 1)
    @test_throws ArgumentError local_energy(ConstantTrial(), HarmonicTrap(1.0), prepare_interaction(U_contact, 2, 0.25, 0.5, Box(Periodic(16.0); dim = 2)), zeros(2, 2), cell2, 0.5)
    @test_throws ArgumentError local_energy(ConstantTrial(), NoPotential(), HardRodInteraction(0.0), zeros(1, 2), Box(Periodic(6.0); dim = 1), 0.5)
    U_dip_core = prepare_interaction(EwaldDipolarInteraction(0.5; rcore = 0.2, tol = 1.0e-4), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    @test_throws ArgumentError local_energy(ConstantTrial(), NoPotential(), U_dip_core, zeros(3, 2), Box(Periodic(6.0); dim = 3), 0.5)
    # ThermodynamicEnergy still works on exact pair propagator with OpenTime!
    @test ThermodynamicEnergy(s_contact) isa ThermodynamicEnergy

    # CheckerboardEx, population annealing, mixed-time Tempering, and multi-lane KernelEx refuse OpenTime
    r_open = Replicas(s_open, canonical_moves(s_open); count = 2)
    @test_throws ArgumentError thermalise!(r_open; steps = 10, executor = CheckerboardEx(HostLoop()))
    @test_throws ArgumentError anneal!(r_open, [1.0, 1.5]; steps_per_stage = 10, thermalise_initial = 10)
    s_per_m5 = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2, time = PeriodicTime(), seed = 505, initial_extent = 1.5)
    @test_throws ArgumentError Tempering([s_open, s_per_m5], (Displace(0.5), Reshape(2)))
    @test_throws ArgumentError thermalise!(r_open; steps = 10, executor = KernelEx(CPU(); lanes_per_chain = 4))
    @test_throws ArgumentError thermalise!(r_open; steps = 10, executor = KernelEx(HostLoop(); lanes_per_chain = 4))

    # KernelEx(CPU(); lanes_per_chain = 1) runs OpenTime with GaussianTrial and JastrowTrial
    ex_cpu = KernelEx(CPU(); lanes_per_chain = 1)
    for (label_cpu, s_cpu) in (
            ("GaussianTrial", s_open),
            (
                "JastrowTrial",
                System(
                    HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2,
                    time = OpenTime(JastrowTrial(0.3; power = 5.0, rcut = 6.0)), seed = 510, initial_extent = 1.5,
                ),
            ),
        )
        @testset "KernelEx(CPU) OpenTime $label_cpu" begin
            r_cpu = Replicas(s_cpu, canonical_moves(s_cpu); count = 2, executor = ex_cpu)
            obs_cpu = (
                MixedEnergy(s_cpu), PotentialEnergy(s_cpu), ThermodynamicEnergy(s_cpu), OperatorITCF(s_cpu, SumX()),
                FidelitySusceptibility(s_cpu), ParameterDerivative(s_cpu, ThermodynamicEnergy(s_cpu)),
            )
            thermalise!(r_cpu; steps = 20, executor = ex_cpu)
            measure!(r_cpu, obs_cpu; steps = 40, every = 5, executor = ex_cpu)
            @test sample_count(obs_cpu[1]) == 16
            @test sample_count(obs_cpu[2]) == 16
            @test isfinite(estimate(obs_cpu[1]).mean)
            @test isfinite(estimate(obs_cpu[2]).mean)
        end
    end

    # Standalone local_energy refuses anisotropic interaction with dim != 3 and bad λ/shape
    U_ewald = prepare_interaction(EwaldCoulombInteraction(1.0; tol = 1.0e-4), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    @test_throws ArgumentError local_energy(ConstantTrial(), NoPotential(), U_ewald, zeros(2, 2), Box(Periodic(6.0); dim = 2), 0.5)
    @test_throws ArgumentError local_energy(ConstantTrial(), NoPotential(), NoInteraction(), zeros(2, 2), cell2, 0.0)
    @test_throws ArgumentError local_energy(ConstantTrial(), NoPotential(), NoInteraction(), zeros(3, 2), cell2, 0.5)

    # State IO round-trip with OpenTime (GaussianTrial and JastrowTrial) + EndReshape + MixedEnergy + PotentialEnergy
    moves = canonical_moves(s_open)
    obs = (MixedEnergy(s_open), PotentialEnergy(s_open), ThermodynamicEnergy(s_open))
    thermalise!(s_open, moves; steps = 100)
    measure!(s_open, moves, obs; steps = 100, every = 5)
    buf = IOBuffer()
    write_state(buf, s_open, moves, obs)
    s_reload = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2, time = OpenTime(GaussianTrial(0.5)), seed = 501, initial_extent = 1.5)
    moves_reload = canonical_moves(s_reload)
    obs_reload = (MixedEnergy(s_reload), PotentialEnergy(s_reload), ThermodynamicEnergy(s_reload))
    seekstart(buf)
    read_state!(buf, s_reload, moves_reload, obs_reload)
    @test positions(s_reload) == positions(s_open)
    @test estimate(obs_reload[1]).mean == estimate(obs[1]).mean
    @test estimate(obs_reload[2]).mean == estimate(obs[2]).mean
    @test move_size(moves_reload[3]) == move_size(moves[3])
    # Different trial wavefunction fails hamiltonian_hash check
    s_wrong_trial = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2, time = OpenTime(GaussianTrial(0.9)), seed = 501, initial_extent = 1.5)
    seekstart(buf)
    @test_throws ArgumentError read_state!(buf, s_wrong_trial)

    # JastrowTrial state IO round-trip + different rcut hash mismatch + corrupted OpenTime stream refusals
    s_jas = System(
        HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2,
        time = OpenTime(JastrowTrial(0.3; power = 5.0, rcut = 6.0)), seed = 511, initial_extent = 1.5,
    )
    m_jas = canonical_moves(s_jas)
    o_jas = (MixedEnergy(s_jas), PotentialEnergy(s_jas))
    thermalise!(s_jas, m_jas; steps = 80)
    measure!(s_jas, m_jas, o_jas; steps = 80, every = 4)
    buf_j = IOBuffer()
    write_state(buf_j, s_jas, m_jas, o_jas)
    bytes_j = take!(buf_j)
    s_jas_reload = System(
        HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2,
        time = OpenTime(JastrowTrial(0.3; power = 5.0, rcut = 6.0)), seed = 511, initial_extent = 1.5,
    )
    m_jas_reload = canonical_moves(s_jas_reload)
    o_jas_reload = (MixedEnergy(s_jas_reload), PotentialEnergy(s_jas_reload))
    read_state!(IOBuffer(bytes_j), s_jas_reload, m_jas_reload, o_jas_reload)
    @test positions(s_jas_reload) == positions(s_jas)
    @test estimate(o_jas_reload[1]).mean == estimate(o_jas[1]).mean
    s_jas_wrong_rcut = System(
        HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 5, β = 1.0, cell = cell2,
        time = OpenTime(JastrowTrial(0.3; power = 5.0, rcut = 5.0)), seed = 511, initial_extent = 1.5,
    )
    @test_throws ArgumentError read_state!(IOBuffer(bytes_j), s_jas_wrong_rcut)

    # Corrupted OpenTime state streams: gap > 0, non-identity next, and coinciding endpoint beads (log_trial == -Inf)
    sys_only_j = let b = IOBuffer()
        write_state(b, s_jas)
        take!(b)
    end
    # Offset in write_state(b, s): 16-byte header + 12-byte section header = 28 bytes;
    # system payload before worm fields (head, slice, gap, limit) is 129 bytes -> 1-based index 158.
    corrupt_worm = copy(sys_only_j)
    corrupt_worm[158:189] .= reinterpret(UInt8, Int64[1, 1, 1, 2])
    @test_throws ArgumentError read_state!(IOBuffer(corrupt_worm), s_jas_reload)
    # next[1:N] starts after worm (32 bytes) + observed (8 bytes) -> 1-based index 198.
    corrupt_perm = copy(sys_only_j)
    corrupt_perm[198:213] .= reinterpret(UInt8, Int64[2, 1])
    @test_throws ArgumentError read_state!(IOBuffer(corrupt_perm), s_jas_reload)
    # r_buf (dim=2, M=5, N=2) starts at 1-based index 214; set bead (:, 1, 2) == bead (:, 1, 1) so log_trial == -Inf.
    corrupt_trial = copy(sys_only_j)
    p1_slice1 = corrupt_trial[214:(214 + 15)]
    p2_slice1_start = 214 + 2 * 5 * 8
    corrupt_trial[p2_slice1_start:(p2_slice1_start + 15)] .= p1_slice1
    @test_throws ArgumentError read_state!(IOBuffer(corrupt_trial), s_jas_reload)
end
