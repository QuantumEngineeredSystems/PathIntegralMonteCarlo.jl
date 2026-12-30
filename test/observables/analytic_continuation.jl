# Covariance-aware analytic continuation (MaxEnt, SpectralResult, analytic_continue) and
# plain-text ITCF export/import (write_itcf, read_itcf) (ADR 0178, docs/derivations.md §53):
# boundary validation, synthetic single-peak and double-peak bosonic spectra with full
# correlated covariance, full-covariance vs diagonal-only comparison, rank-deficient
# covariance truncation/flooring, symmetric and asymmetric bosonic kernels, end-to-end
# finite-M PIMC 1D harmonic oscillator and DensityITCF reconstruction, and IO round-trip.
using PathIntegralMonteCarlo, Test
using LinearAlgebra: Diagonal, Symmetric, cholesky, diag, dot
using Random: Xoshiro

# Forward bosonic symmetric transform F(τ) = ∫ (e^{-τω} + e^{-(β-τ)ω}) S(ω) dω on a dense grid.
function forward_symmetric(S_fn, τ::Vector{Float64}, β::Float64; ω_max::Float64 = 20.0, n_quad::Int = 4001)
    ω = collect(range(0.0, ω_max; length = n_quad))
    dω = fill(ω[2] - ω[1], n_quad)
    dω[1] *= 0.5
    dω[end] *= 0.5
    S = Float64[S_fn(w) for w in ω]
    F = zeros(Float64, length(τ))
    for i in eachindex(τ)
        ti = τ[i]
        acc = 0.0
        for j in eachindex(ω)
            acc += (exp(-ti * ω[j]) + exp(-(β - ti) * ω[j])) * S[j] * dω[j]
        end
        F[i] = acc
    end
    m0 = sum((1.0 + exp(-β * ω[j])) * S[j] * dω[j] for j in eachindex(ω))
    m1 = sum(ω[j] * (1.0 - exp(-β * ω[j])) * S[j] * dω[j] for j in eachindex(ω))
    m2 = sum(ω[j]^2 * (1.0 + exp(-β * ω[j])) * S[j] * dω[j] for j in eachindex(ω))
    return F, (m0, m1, m2)
end

function gaussian_peak(ω::Float64, center::Float64, width::Float64, area::Float64)
    return (area / (sqrt(2π) * width)) * exp(-0.5 * ((ω - center) / width)^2)
end

function local_maxima_positions(ω::Vector{Float64}, S::Vector{Float64}; threshold_frac::Float64 = 0.1)
    smax = maximum(S)
    peaks = Float64[]
    for j in 2:(length(S) - 1)
        if S[j] > S[j - 1] && S[j] >= S[j + 1] && S[j] >= threshold_frac * smax
            push!(peaks, ω[j])
        end
    end
    return peaks
end

@testset "MaxEnt contract and boundary validation" begin
    @test_throws ArgumentError MaxEnt(; covariance_cutoff = -0.1)
    @test_throws ArgumentError MaxEnt(; covariance_cutoff = 1.0)
    @test_throws ArgumentError MaxEnt(; svd_cutoff = -1.0e-5)
    @test_throws ArgumentError MaxEnt(; svd_cutoff = 1.0)
    @test_throws ArgumentError MaxEnt(; alpha_min = 0.0)
    @test_throws ArgumentError MaxEnt(; alpha_min = 10.0, alpha_max = 1.0)
    @test_throws ArgumentError MaxEnt(; n_alpha = 1)
    @test_throws ArgumentError MaxEnt(; tol = 0.0)
    @test_throws ArgumentError MaxEnt(; tol = 1.0)
    @test_throws ArgumentError MaxEnt(; max_iter = 0)

    m = MaxEnt(; n_alpha = 16)
    τ = [0.0, 0.25, 0.5, 0.75, 1.0]
    F = [exp(-2.0 * t) + exp(-2.0 * (2.0 - t)) for t in τ]
    C = Matrix(Diagonal(fill(1.0e-6, 5)))
    @test_throws ArgumentError analytic_continue(m, τ, F, C; β = 0.0)
    @test_throws ArgumentError analytic_continue(m, τ, F[1:4], C; β = 2.0)
    @test_throws ArgumentError analytic_continue(m, τ, F, zeros(4, 5); β = 2.0)
    @test_throws ArgumentError analytic_continue(m, [-0.1, 0.2, 0.5, 0.7, 1.0], F, C; β = 2.0)
    @test_throws ArgumentError analytic_continue(m, [0.0, 0.5, 1.0, 1.5, 2.5], F, C; β = 2.0)
    @test_throws ArgumentError analytic_continue(m, τ, F, C; β = 2.0, ω = [0.0, 2.0, 1.0])
    @test_throws ArgumentError analytic_continue(m, τ, F, C; β = 2.0, ω = [-1.0, 0.0, 1.0])
    @test_throws ArgumentError analytic_continue(m, τ, F, C; β = 2.0, ω = [0.0, 1.0, 2.0], default_model = [1.0, 0.0, 1.0])
    @test_throws ArgumentError analytic_continue(m, τ, F, zeros(5, 5); β = 2.0)
    C_asym = copy(C)
    C_asym[1, 2] = 1.0e-2
    @test_throws ArgumentError analytic_continue(m, τ, F, C_asym; β = 2.0)
    C_neg = copy(C)
    C_neg[1, 1] = -1.0e-2
    @test_throws ArgumentError analytic_continue(m, τ, F, C_neg; β = 2.0)
    @test_throws ArgumentError analytic_continue(m, τ, ones(5, 1); β = 2.0)
    @test_throws ArgumentError analytic_continue(m, τ, ones(4, 3); β = 2.0)

    # Malformed ITCF streams
    @test_throws ArgumentError read_itcf(IOBuffer("not an itcf stream\n"))
    @test_throws ArgumentError read_itcf(IOBuffer("# PIMC ITCF v1\n# beta -1.0\n# q 0.0\n# n_tau 1\n# columns: tau F sigma\n"))
    @test_throws ArgumentError read_itcf(IOBuffer("# PIMC ITCF v1\n# beta 1.0\n# q 0.0\n# n_tau 2\n# columns: tau F sigma\n0.0 1.0 0.1\n"))
    @test_throws ArgumentError read_itcf(IOBuffer("# PIMC ITCF v1\n# beta 1.0\n# q 0.0\n# n_tau 1\n# columns: tau F sigma\n0.0 1.0 -0.1\n# covariance 1 1\n0.01\n"))

    # Small-scale covariance (σ ~ 1e-6, C ~ 1e-12): scale-invariant symmetry and PSD checks
    C_small = Matrix(Diagonal(fill(1.0e-12, 5)))
    res_small = analytic_continue(m, τ, F, C_small; β = 2.0)
    @test all(isfinite, res_small.spectrum)
    C_small_asym = copy(C_small)
    C_small_asym[1, 2] = 1.0e-11
    @test_throws ArgumentError analytic_continue(m, τ, F, C_small_asym; β = 2.0)
    C_small_indef = copy(C_small)
    C_small_indef[1, 1] = -1.0e-13
    @test_throws ArgumentError analytic_continue(m, τ, F, C_small_indef; β = 2.0)

    # Overflowing Asymmetric AutoDefaultModel on a negative-only subnormal grid throws ArgumentError
    m_asym = MaxEnt(; kernel = SpectralKernel.Asymmetric, n_alpha = 16)
    τ_full = [0.0, 0.5, 1.0, 1.5, 2.0]
    F_full = [exp(-2.0 * t) + exp(-2.0 * (2.0 - t)) for t in τ_full]
    @test_throws ArgumentError analytic_continue(
        m_asym, τ_full, F_full, C; β = 2.0, ω = collect(range(-365.0, -356.0; length = 10)),
    )
    # Flat user default_model overflowing χ² at u = 0 throws ArgumentError instead of returning NaN
    ω_extreme = collect(range(-100.0, 100.0; length = 201))
    @test_throws ArgumentError analytic_continue(
        m_asym, τ_full .* 2.0, F_full, C; β = 4.0, ω = ω_extreme, default_model = fill(0.1, 201),
    )

    # High-SNR chi2_perp cancellation check: chi2_curve matches direct res.chi2 cleanly
    C_tiny = Matrix(Diagonal(fill(1.0e-16, 5)))
    res_tiny = analytic_continue(MaxEnt(; alpha_selection = AlphaSelection.Classic, n_alpha = 16), τ, F, C_tiny; β = 2.0)
    idx_c = findfirst(==(res_tiny.alpha_classic), res_tiny.alphas)
    @test isapprox(res_tiny.chi2_curve[idx_c], res_tiny.chi2; rtol = 1.0e-6, atol = 1.0e-6)
end

@testset "Synthetic single-peak bosonic spectrum with correlated covariance" begin
    β = 4.0
    nt = 25
    τ = collect(range(0.0, β / 2; length = nt))
    ω0 = 2.5
    width = 0.25
    F_exact, exact_moms = forward_symmetric(w -> gaussian_peak(w, ω0, width, 1.0), τ, β)

    σ = 1.0e-3
    ρ = 0.85
    C = [σ^2 * ρ^abs(i - j) + (i == j ? 1.0e-10 : 0.0) for i in 1:nt, j in 1:nt]
    L = cholesky(Symmetric(C)).L
    rng = Xoshiro(1001)
    F_obs = F_exact .+ L * randn(rng, nt)

    ω = collect(range(0.0, 12.0; length = 241))
    res = analytic_continue(MaxEnt(; n_alpha = 80), τ, F_obs, C; β, ω)
    @test res isa SpectralResult
    @test res.retained_modes == nt
    @test 1 <= res.svd_rank <= nt
    @test all(>(0.0), res.spectrum)
    @test isapprox(sum(res.posterior_weights), 1.0; atol = 1.0e-12)

    # Exact full-covariance chi2 consistency with C^-1
    r = res.reconstructed .- F_obs
    chi2_direct = dot(r, C \ r)
    @test isapprox(res.chi2, chi2_direct; rtol = 1.0e-9)
    @test 0.15 < res.chi2 / res.retained_modes < 2.5

    # Peak location and physical moments M₀ = F(0) and M₁ = -F'(0⁺)
    ω_peak = res.ω[argmax(res.spectrum)]
    @test abs(ω_peak - ω0) < 0.15
    @test isapprox(res.moments[1], exact_moms[1]; rtol = 0.02)
    @test isapprox(res.moments[2], exact_moms[2]; rtol = 0.06)

    # All four alpha-selection criteria produce consistent reconstructions and diagnostics
    for sel in (AlphaSelection.Classic, AlphaSelection.Chi2Kink, AlphaSelection.Historic)
        rs = analytic_continue(MaxEnt(; alpha_selection = sel, n_alpha = 80), τ, F_obs, C; β, ω)
        @test abs(rs.ω[argmax(rs.spectrum)] - ω0) < 0.25
        @test isapprox(rs.moments[1], exact_moms[1]; rtol = 0.03)
        @test rs.alpha_classic == res.alpha_classic
        @test rs.alpha_chi2_kink == res.alpha_chi2_kink
        @test rs.alpha_historic == res.alpha_historic
        if sel == AlphaSelection.Classic
            @test rs.spectrum ≈ res.classic_spectrum atol = 1.0e-12
            @test rs.alpha == res.alpha_classic
        elseif sel == AlphaSelection.Chi2Kink
            @test rs.alpha == res.alpha_chi2_kink
        else
            @test rs.alpha == res.alpha_historic
        end
    end
end

@testset "Synthetic double-peak bosonic spectrum with correlated covariance" begin
    β = 4.0
    nt = 33
    τ = collect(range(0.0, β / 2; length = nt))
    ω1, w1, a1 = 1.5, 0.2, 0.6
    ω2, w2, a2 = 5.5, 0.35, 0.4
    S_true(w) = gaussian_peak(w, ω1, w1, a1) + gaussian_peak(w, ω2, w2, a2)
    F_exact, exact_moms = forward_symmetric(S_true, τ, β)

    σ = 2.0e-4
    ρ = 0.7
    C = [σ^2 * ρ^abs(i - j) + (i == j ? 1.0e-11 : 0.0) for i in 1:nt, j in 1:nt]
    L = cholesky(Symmetric(C)).L
    rng = Xoshiro(2002)
    F_obs = F_exact .+ L * randn(rng, nt)

    ω = collect(range(0.0, 12.0; length = 241))
    res = analytic_continue(MaxEnt(; n_alpha = 80), τ, F_obs, C; β, ω)
    peaks = local_maxima_positions(res.ω, res.spectrum; threshold_frac = 0.08)
    @test length(peaks) >= 2
    @test minimum(abs.(peaks .- ω1)) < 0.25
    @test minimum(abs.(peaks .- ω2)) < 0.6
    @test isapprox(res.moments[1], exact_moms[1]; rtol = 0.01)
    @test isapprox(res.moments[2], exact_moms[2]; rtol = 0.05)
    @test 0.15 < res.chi2 / res.retained_modes < 2.5
end

@testset "Full covariance whitening vs diagonal-only covariance" begin
    β = 4.0
    nt = 25
    τ = collect(range(0.0, β / 2; length = nt))
    ω0 = 2.5
    F_exact, exact_moms = forward_symmetric(w -> gaussian_peak(w, ω0, 0.25, 1.0), τ, β)

    # Strong common-mode correlation: C = σ_d² I + σ_c² 1 1ᵀ. A +1σ common-mode shift adds
    # a constant offset across all τ while preserving τ-differences to accuracy σ_d.
    σ_d = 3.0e-4
    σ_c = 0.08
    C_full = [σ_c^2 + (i == j ? σ_d^2 : 0.0) for i in 1:nt, j in 1:nt]
    C_diag = Matrix(Diagonal(diag(C_full)))

    rng = Xoshiro(3003)
    F_obs = F_exact .+ σ_c .+ σ_d .* randn(rng, nt)

    ω = collect(range(0.0, 10.0; length = 201))
    res_full = analytic_continue(MaxEnt(; n_alpha = 80), τ, F_obs, C_full; β, ω)
    res_diag = analytic_continue(MaxEnt(; n_alpha = 80), τ, F_obs, C_diag; β, ω)

    peak_full = res_full.ω[argmax(res_full.spectrum)]
    peak_diag = res_diag.ω[argmax(res_diag.spectrum)]

    # Full-covariance whitening cleanly rejects the correlated constant offset and recovers
    # both the excitation frequency ω0 and the first frequency moment M₁, whereas diagonal-only
    # MaxEnt mistakes the correlated shift for huge uncorrelated noise and degrades badly.
    @test abs(peak_full - ω0) < 0.2
    @test isapprox(res_full.moments[2], exact_moms[2]; rtol = 0.05)
    @test abs(peak_full - ω0) < abs(peak_diag - ω0)
    @test abs(res_full.moments[2] - exact_moms[2]) < 0.25 * abs(res_diag.moments[2] - exact_moms[2])
end

@testset "Rank-deficient sample covariance and Truncate vs Floor modes" begin
    β = 3.0
    nt = 17
    τ = collect(range(0.0, β / 2; length = nt))
    ω0 = 2.0
    F_exact, exact_moms = forward_symmetric(w -> gaussian_peak(w, ω0, 0.25, 1.0), τ, β)

    # B = 10 < nt = 17 blocks -> sample covariance has rank at most B - 1 = 9
    nb = 10
    rng = Xoshiro(4004)
    σ = 2.0e-3
    ρ = 0.6
    C_gen = [σ^2 * ρ^abs(i - j) + (i == j ? 1.0e-10 : 0.0) for i in 1:nt, j in 1:nt]
    L = cholesky(Symmetric(C_gen)).L
    samples = Matrix{Float64}(undef, nt, nb)
    for b in 1:nb
        samples[:, b] = F_exact .+ sqrt(nb) .* (L * randn(rng, nt))
    end
    ω = collect(range(0.0, 10.0; length = 201))
    res_samp = analytic_continue(MaxEnt(; covariance_mode = CovarianceMode.Truncate, n_alpha = 64), τ, samples; β, ω)
    @test res_samp.retained_modes == nb - 1
    @test abs(res_samp.ω[argmax(res_samp.spectrum)] - ω0) < 0.35
    @test isapprox(res_samp.moments[1], exact_moms[1]; rtol = 0.05)

    # Zero-variance exact point at τ = 0 (as in N = 1 Canonical DensityITCF where F(q, 0) ≡ 1)
    C_zero = copy(C_gen)
    C_zero[1, :] .= 0.0
    C_zero[:, 1] .= 0.0
    res_trunc = analytic_continue(MaxEnt(; covariance_mode = CovarianceMode.Truncate, n_alpha = 64), τ, F_exact, C_zero; β, ω)
    res_floor = analytic_continue(MaxEnt(; covariance_mode = CovarianceMode.Floor, covariance_cutoff = 1.0e-8, n_alpha = 64), τ, F_exact, C_zero; β, ω)
    @test res_trunc.retained_modes == nt - 1
    @test res_floor.retained_modes == nt
    @test abs(res_floor.reconstructed[1] - F_exact[1]) < 1.0e-3
    @test abs(res_floor.ω[argmax(res_floor.spectrum)] - ω0) < 0.2
    # Default covariance_cutoff = 1e-12 on a zero-variance point must not inject cancellation error in chi2_perp
    res_floor_def = analytic_continue(MaxEnt(; covariance_mode = CovarianceMode.Floor, alpha_selection = AlphaSelection.Classic, n_alpha = 32), τ, F_exact, C_zero; β, ω)
    idx_fd = findfirst(==(res_floor_def.alpha_classic), res_floor_def.alphas)
    @test isapprox(res_floor_def.chi2_curve[idx_fd], res_floor_def.chi2; rtol = 1.0e-6, atol = 1.0e-6)
end

@testset "Asymmetric two-sided bosonic kernel and detailed balance" begin
    β = 2.0
    nt = 25
    τ = collect(range(0.0, β; length = nt))
    ω_sym = collect(range(0.0, 10.0; length = 101))
    ω_full = collect(range(-10.0, 10.0; length = 201))

    # 1. Symmetric data F(β - τ) = F(τ) on [0, β]: two-sided kernel preserves exact detailed
    # balance S(-ω) = exp(-β ω) S(ω) and agrees with Symmetric kernel moments.
    ω0 = 2.0
    F_sym, moms_sym = forward_symmetric(w -> gaussian_peak(w, ω0, 0.3, 1.0), τ, β)
    C_sym = Matrix(Diagonal(fill(1.0e-6, nt)))
    res_s = analytic_continue(MaxEnt(; kernel = SpectralKernel.Symmetric, n_alpha = 64), τ, F_sym, C_sym; β, ω = ω_sym)
    res_a = analytic_continue(MaxEnt(; kernel = SpectralKernel.Asymmetric, n_alpha = 64), τ, F_sym, C_sym; β, ω = ω_full)
    @test isapprox(res_a.moments[1], moms_sym[1]; rtol = 0.02)
    @test isapprox(res_a.moments[2], moms_sym[2]; rtol = 0.05)
    @test isapprox(res_a.moments[1], res_s.moments[1]; rtol = 0.02)
    # Check detailed balance S(-ω) == exp(-β ω) S(ω) at symmetric grid pairs
    mid = 101
    for k in 1:60
        wpos = ω_full[mid + k]
        s_pos = res_a.spectrum[mid + k]
        s_neg = res_a.spectrum[mid - k]
        @test isapprox(s_neg, exp(-β * wpos) * s_pos; rtol = 1.0e-4, atol = 1.0e-12)
    end

    # 2. Genuinely asymmetric two-sided spectrum violating S(-ω) = exp(-β ω) S(ω)
    ω_plus, a_plus = 2.5, 0.7
    ω_minus, a_minus = -1.5, 0.3
    ω_dense = collect(range(-10.0, 10.0; length = 4001))
    dw_d = ω_dense[2] - ω_dense[1]
    S_d = Float64[gaussian_peak(w, ω_plus, 0.25, a_plus) + gaussian_peak(w, ω_minus, 0.25, a_minus) for w in ω_dense]
    F_asym = Float64[sum(exp(-t * ω_dense[j]) * S_d[j] for j in eachindex(ω_dense)) * dw_d for t in τ]
    C_asym = Matrix(Diagonal(fill(1.0e-7, nt)))
    res_two = analytic_continue(MaxEnt(; kernel = SpectralKernel.Asymmetric, n_alpha = 64), τ, F_asym, C_asym; β, ω = ω_full)
    pos_idx = findall(>(0.0), ω_full)
    neg_idx = findall(<(0.0), ω_full)
    peak_pos = ω_full[pos_idx[argmax(res_two.spectrum[pos_idx])]]
    peak_neg = ω_full[neg_idx[argmax(res_two.spectrum[neg_idx])]]
    @test abs(peak_pos - ω_plus) < 0.25
    @test abs(peak_neg - ω_minus) < 0.25
    @test isapprox(res_two.moments[1], a_plus + a_minus; rtol = 0.02)
    @test isapprox(res_two.moments[2], a_plus * ω_plus + a_minus * ω_minus; rtol = 0.05)

    # 3. Large β * |ω_min| > 750 regression: M = 256 with default ω and default_model
    β_large = 4.0
    M_large = 256
    τ_large = collect(range(0.0, β_large; length = M_large + 1))
    ω0_large = 2.5
    F_large = Float64[exp(-t * ω0_large) + exp(-(β_large - t) * ω0_large) for t in τ_large]
    C_large = Matrix(Diagonal(fill(1.0e-6, length(τ_large))))
    res_large = analytic_continue(MaxEnt(; kernel = SpectralKernel.Asymmetric, n_alpha = 32), τ_large, F_large, C_large; β = β_large)
    @test β_large * abs(first(res_large.ω)) > 750.0
    @test all(isfinite, res_large.spectrum)
    @test all(>=(0.0), res_large.spectrum)
    @test isapprox(res_large.moments[1], 1.0 + exp(-β_large * ω0_large); rtol = 0.05)

    # User-supplied subnormal default_model at -745 < β * ω < -709 does not spuriously overflow
    ω_sub = collect(range(-720.0 / β, 10.0; length = 101))
    D_sub = Float64[w >= 0.0 ? 0.1 : max(0.1 * exp(β * w), nextfloat(0.0)) for w in ω_sub]
    res_sub = analytic_continue(MaxEnt(; kernel = SpectralKernel.Asymmetric, n_alpha = 16), τ, F_sym, C_sym; β, ω = ω_sub, default_model = D_sub)
    @test all(isfinite, res_sub.spectrum)
    @test isapprox(res_sub.moments[1], moms_sym[1]; rtol = 0.05)
end

@testset "End-to-end PIMC finite-M 1D harmonic oscillator and DensityITCF" begin
    # 1. Finite-M 1D harmonic oscillator position correlator F_xx(kτ) = ⟨x(kτ) x(0)⟩ from PIMC.
    # Exact finite-M spectrum is a single peak at ω̃₀ = (2/τ) asinh(τ ω₀ / 2) with exact
    # moments M₀ = coth(β ω̃₀ / 2) / (2 ω₀ cosh(τ ω̃₀ / 2)) and
    # M₁ = ω̃₀ / (2 ω₀ cosh(τ ω̃₀ / 2)).
    ω0 = 1.5
    M = 32
    β = 4.0
    τ_step = β / M
    ω_tilde = (2.0 / τ_step) * asinh(0.5 * τ_step * ω0)
    exact_m0 = coth(0.5 * β * ω_tilde) / (2.0 * ω0 * cosh(0.5 * τ_step * ω_tilde))
    exact_m1 = ω_tilde / (2.0 * ω0 * cosh(0.5 * τ_step * ω_tilde))

    s = System(HarmonicTrap(ω0^2); N = 1, M, β, cell = Box(Periodic(16.0); dim = 1), λ = 0.5, seed = 5005, initial_extent = 1.0)
    moves = (Displace(0.8), Reshape(8))
    thermalise!(s, moves; steps = 4_000)

    lags = M ÷ 2 + 1
    nblocks = 40
    samples_per_block = 400
    samples_xx = zeros(Float64, lags, nblocks)
    for b in 1:nblocks
        for _ in 1:samples_per_block
            measure!(s, moves, (); steps = 5)
            pos = positions(s)
            for k in 0:(lags - 1)
                acc = 0.0
                for j in 1:M
                    j2 = mod1(j + k, M)
                    acc += pos[1, j, 1] * pos[1, j2, 1]
                end
                samples_xx[k + 1, b] += acc / M
            end
        end
        samples_xx[:, b] ./= samples_per_block
    end

    τ_grid = collect(range(0.0; step = τ_step, length = lags))
    ω_grid = collect(range(0.0, 8.0; length = 161))
    res_ho = analytic_continue(MaxEnt(; n_alpha = 64), τ_grid, samples_xx; β, ω = ω_grid)
    peak_ho = res_ho.ω[argmax(res_ho.spectrum)]
    @test abs(peak_ho - ω_tilde) < 0.25
    @test isapprox(res_ho.moments[1], exact_m0; rtol = 0.06)
    @test isapprox(res_ho.moments[2], exact_m1; rtol = 0.12)
    @test 0.15 < res_ho.chi2 / res_ho.retained_modes < 3.0

    # 2. End-to-end DensityITCF -> analytic_continue on 1D free bosons (recoil peak at λ q²
    # and exact f-sum rule M₁ = λ q²) plus write_itcf / read_itcf IOBuffer round-trip.
    λ = 0.5
    L = 4.0
    M_f = 24
    β_f = 4.0
    s_free = System(NoPotential(); N = 2, M = M_f, β = β_f, cell = Box(Periodic(L); dim = 1), λ, seed = 6006)
    moves_f = (Displace(0.8), Reshape(6), Permute(6))
    r_free = Replicas(s_free, moves_f; count = 8)
    thermalise!(r_free; steps = 3_000)
    F_itcf = DensityITCF(s_free; nmax = 1)
    measure!(r_free, (F_itcf,); steps = 25_000, every = 10)

    q1 = 2π / L
    ω_recoil = λ * q1^2
    dist_f = distribution(F_itcf)
    ω_f = collect(range(0.0, 8.0; length = 161))
    res_itcf = analytic_continue(MaxEnt(; n_alpha = 64), F_itcf; momentum = 2, ω = ω_f)
    @test_throws ArgumentError analytic_continue(MaxEnt(; kernel = SpectralKernel.Asymmetric, n_alpha = 16), F_itcf; momentum = 2)
    peak_f = res_itcf.ω[argmax(res_itcf.spectrum)]
    @test abs(peak_f - ω_recoil) < 0.35
    @test isapprox(res_itcf.moments[1], dist_f.mean[2, 1]; rtol = 0.03)
    @test isapprox(res_itcf.moments[2], ω_recoil; rtol = 0.12)

    # Export and round-trip via IOBuffer
    buf = IOBuffer()
    write_itcf(buf, F_itcf; momentum = 2)
    seekstart(buf)
    loaded = read_itcf(buf)
    @test loaded.β == β_f
    @test isapprox(loaded.q, q1; rtol = 1.0e-12)
    @test loaded.τ == collect(dist_f.axis[2])
    @test loaded.F == vec(dist_f.mean[2, :])
    @test size(loaded.covariance) == (M_f ÷ 2 + 1, M_f ÷ 2 + 1)
    @test loaded.error ≈ sqrt.(max.(diag(loaded.covariance), 0.0)) atol = 1.0e-15

    res_roundtrip = analytic_continue(MaxEnt(; n_alpha = 64), loaded.τ, loaded.F, loaded.covariance; β = loaded.β, ω = ω_f)
    @test res_roundtrip.spectrum == res_itcf.spectrum
    @test res_roundtrip.chi2 == res_itcf.chi2
    @test res_roundtrip.moments == res_itcf.moments

    # Also verify MomentumGrid slice extraction and export
    F_grid = DensityITCF(s_free, MomentumGrid(); nmax = 1)
    measure!(r_free, (F_grid,); steps = 2_000, every = 10)
    truncate(buf, 0)
    write_itcf(buf, F_grid; momentum = 1) # q = -2π/L, |q| = 2π/L
    seekstart(buf)
    loaded_g = read_itcf(buf)
    @test isapprox(loaded_g.q, q1; rtol = 1.0e-12)
    res_g = analytic_continue(MaxEnt(; n_alpha = 32), F_grid; momentum = 1, ω = ω_f)
    @test all(>(0.0), res_g.spectrum)
end
