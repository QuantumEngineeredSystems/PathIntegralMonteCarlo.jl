# Covariance-aware analytic continuation of bosonic imaginary-time correlation functions
# via Bryan's Maximum Entropy Method (MaxEnt) in SVD singular space, plus self-describing
# plain-text ITCF export/import to a caller-supplied IO stream (ADR 0178,
# docs/derivations.md §53). Pure Base + LinearAlgebra, zero Union types, trim-safe under
# `juliac --trim=safe`.

"""
    SpectralKernel

Bosonic imaginary-time kernel relating a spectral density `S(ω)` to the imaginary-time
correlation function `F(τ)` at inverse temperature `β`:

- `SpectralKernel.Symmetric`: folded kernel `K(τ, ω) = exp(-τ ω) + exp(-(β - τ) ω)` on
  non-negative frequencies `ω ≥ 0`, encoding bosonic detailed balance
  `S(-ω) = exp(-β ω) S(ω)` identically. Default for [`DensityITCF`](@ref).
- `SpectralKernel.Asymmetric`: two-sided kernel `K(τ, ω) = exp(-τ ω)` on general real
  frequencies `ω ∈ (-∞, ∞)`. Internally conditioned by factoring out
  `b(ω) = exp(-β max(0, -ω))` so every effective kernel entry lies in `(0, 1]` without
  overflow. When the `τ`-grid, data `F(β - τ) = F(τ)`, covariance
  `C(β - τᵢ, β - τⱼ) = C(τᵢ, τⱼ)`, `ω`-grid, and reduced default model `D̃(-ω) = D̃(ω)` are
  all symmetric, the maximiser reproduces `S(-ω) = exp(-β ω) S(ω)` identically.
"""
@enumx SpectralKernel Symmetric Asymmetric

"""
    CovarianceMode

Treatment of singular or near-singular eigenmodes of the data covariance matrix `C`
(with eigenvalues `λ₁ ≥ … ≥ λ_Nτ`) below `cutoff * λ₁` during whitening:

- `CovarianceMode.Truncate`: project out eigenmodes with `λ_k ≤ cutoff * λ₁`
  (pseudo-inverse whitening). Safe for rank-deficient sample covariances and strongly
  collinear time lags; reduces the effective data count `retained_modes ≤ N_τ`.
- `CovarianceMode.Floor`: clamp eigenvalues to `max(λ_k, cutoff * λ₁)`, retaining all
  `N_τ` data points (useful when an exact zero-variance boundary point such as
  `F(q, 0) = 1` for `N = 1` must remain constrained). Note that flooring an exact zero
  eigenvalue inflates the largest whitened singular value `σ₁` by
  `1 / sqrt(covariance_cutoff)`, which consumes `log10(1 / sqrt(covariance_cutoff))`
  orders of magnitude of the relative `svd_cutoff` window; when flooring exact
  zero-variance points, choose `covariance_cutoff` (for example `1e-8`) and `svd_cutoff`
  so physical Laplace modes of the remaining `τ > 0` points stay above `svd_cutoff * σ₁`.
"""
@enumx CovarianceMode Truncate Floor

"""
    AlphaSelection

Criterion used by [`MaxEnt`](@ref) to select or average over the regularisation parameter
`α` in `Q(A; α) = α S_ent(A, m) - χ²(A) / 2`:

- `AlphaSelection.Bryan`: posterior-weighted average over the `α` grid with Jeffreys prior
  `P(α) ∝ 1 / α` (Bryan 1990). Default.
- `AlphaSelection.Classic`: single `α` maximising the log Bayesian evidence `ℓ(α)`
  (Gull 1989).
- `AlphaSelection.Chi2Kink`: single `α` at the knee of `log₁₀ χ²(α)` versus `log₁₀ α`
  between the noise-fitting plateau and the default-model rise (Bergeron and Tremblay 2016).
- `AlphaSelection.Historic`: single `α` where `χ²(α)` is closest to the effective number
  of independent data modes `retained_modes` (Gull and Daniell 1978).
"""
@enumx AlphaSelection Bryan Classic Chi2Kink Historic

"""
    MaxEnt(;
        kernel = SpectralKernel.Symmetric,
        covariance_mode = CovarianceMode.Truncate,
        alpha_selection = AlphaSelection.Bryan,
        covariance_cutoff = 1.0e-12,
        svd_cutoff = 1.0e-12,
        alpha_min = 1.0e-4,
        alpha_max = 1.0e8,
        n_alpha = 80,
        tol = 1.0e-10,
        max_iter = 200,
    )

Configuration for covariance-aware Maximum Entropy analytic continuation in Bryan's
singular-value space (docs/derivations.md §53, ADR 0178).

Keyword arguments:
- `kernel::SpectralKernel.T`: bosonic kernel (`Symmetric` or `Asymmetric`).
- `covariance_mode::CovarianceMode.T`: treatment of covariance eigenmodes below
  `covariance_cutoff * λ_max` (`Truncate` or `Floor`).
- `alpha_selection::AlphaSelection.T`: rule selecting the primary `spectrum` in
  [`SpectralResult`](@ref) (`Bryan`, `Classic`, `Chi2Kink`, or `Historic`).
- `covariance_cutoff`: relative eigenvalue threshold in `[0, 1)` for covariance whitening.
- `svd_cutoff`: relative singular-value threshold in `[0, 1)` for the whitened kernel SVD.
- `alpha_min`, `alpha_max`: positive bounds (`alpha_min < alpha_max`) of the log-spaced
  regularisation scan.
- `n_alpha`: number of grid points in the `α` scan (`n_alpha ≥ 2`).
- `tol`: dimensionless Bryan convergence tolerance in `(0, 1)` for the singular-space
  Levenberg-Marquardt solver.
- `max_iter`: maximum Levenberg-Marquardt iterations per `α` value (`max_iter ≥ 1`).

Throws an `ArgumentError` if any parameter is out of range or non-finite.
"""
struct MaxEnt
    kernel::SpectralKernel.T
    covariance_mode::CovarianceMode.T
    alpha_selection::AlphaSelection.T
    covariance_cutoff::Float64
    svd_cutoff::Float64
    alpha_min::Float64
    alpha_max::Float64
    n_alpha::Int
    tol::Float64
    max_iter::Int

    function MaxEnt(;
            kernel::SpectralKernel.T = SpectralKernel.Symmetric,
            covariance_mode::CovarianceMode.T = CovarianceMode.Truncate,
            alpha_selection::AlphaSelection.T = AlphaSelection.Bryan,
            covariance_cutoff::Real = 1.0e-12,
            svd_cutoff::Real = 1.0e-12,
            alpha_min::Real = 1.0e-4,
            alpha_max::Real = 1.0e8,
            n_alpha::Integer = 80,
            tol::Real = 1.0e-10,
            max_iter::Integer = 200,
        )
        cc = Float64(covariance_cutoff)
        sc = Float64(svd_cutoff)
        amin = Float64(alpha_min)
        amax = Float64(alpha_max)
        na = Int(n_alpha)
        t = Float64(tol)
        mi = Int(max_iter)
        isfinite(cc) && 0.0 <= cc < 1.0 ||
            throw(ArgumentError("covariance_cutoff must lie in [0, 1), got $cc"))
        isfinite(sc) && 0.0 <= sc < 1.0 ||
            throw(ArgumentError("svd_cutoff must lie in [0, 1), got $sc"))
        isfinite(amin) && isfinite(amax) && 0.0 < amin < amax ||
            throw(ArgumentError("alpha_min and alpha_max must be finite with 0 < alpha_min < alpha_max, got ($amin, $amax)"))
        na >= 2 || throw(ArgumentError("n_alpha must be at least 2, got $na"))
        isfinite(t) && 0.0 < t < 1.0 ||
            throw(ArgumentError("tol must lie in (0, 1), got $t"))
        mi >= 1 || throw(ArgumentError("max_iter must be at least 1, got $mi"))
        return new(kernel, covariance_mode, alpha_selection, cc, sc, amin, amax, na, t, mi)
    end
end

"""
    SpectralResult

Output of [`analytic_continue`](@ref) with [`MaxEnt`](@ref).

Fields:
- `ω::Vector{Float64}`: sorted frequency grid `ω₁ < … < ω_Nω`.
- `dω::Vector{Float64}`: positive trapezoidal quadrature weights for `ω`.
- `spectrum::Vector{Float64}`: reconstructed physical spectral density `S(ω)` selected by
  `method.alpha_selection`.
- `classic_spectrum::Vector{Float64}`: physical spectral density at `alpha_classic`.
- `bryan_spectrum::Vector{Float64}`: posterior-averaged physical spectral density.
- `default_model::Vector{Float64}`: physical default model `D(ω)` used in the entropy.
- `reconstructed::Vector{Float64}`: forward-transformed correlator `F_rec(τ)` of `spectrum`.
- `chi2::Float64`: full-covariance whitened misfit `χ² = (K S - F)ᵀ C⁺ (K S - F)` of
  `spectrum`.
- `alpha::Float64`: selected regularisation parameter (posterior geometric mean for
  `AlphaSelection.Bryan`).
- `alpha_classic::Float64`: `α` maximising the Bayesian evidence `ℓ(α)`.
- `alpha_chi2_kink::Float64`: `α` at the `log₁₀ χ²` versus `log₁₀ α` kink.
- `alpha_historic::Float64`: `α` where `χ²(α)` is closest to `retained_modes`.
- `entropy::Float64`: Shannon-Jaynes entropy `S_ent(A, m)` of `spectrum`.
- `good_measurements::Float64`: Gull-Skilling effective number of good measurements `N_g`.
- `retained_modes::Int`: number of retained covariance eigenmodes `r ≤ N_τ`.
- `svd_rank::Int`: singular-space dimension `s ≤ min(r, N_ω)` of the whitened kernel.
- `moments::NTuple{3, Float64}`: physical frequency moments `(M₀, M₁, M₂)` over `(-∞, ∞)`
  accounting for detailed balance under `SpectralKernel.Symmetric`, namely
  `M₀ = ∫ S(ω) dω` (`F(0)` / static structure factor `S(q)`),
  `M₁ = ∫ ω S(ω) dω` (`-F'(0⁺)` / `f`-sum rule), and `M₂ = ∫ ω² S(ω) dω`.
- `alphas::Vector{Float64}`: scanned `α` grid in descending order.
- `chi2_curve::Vector{Float64}`: `χ²(α)` along `alphas`.
- `entropy_curve::Vector{Float64}`: `S_ent(α)` along `alphas`.
- `log_posterior::Vector{Float64}`: shifted log posterior `ℓ(α) - max ℓ` along `alphas`.
- `posterior_weights::Vector{Float64}`: normalised Bryan integration weights summing to `1`.
"""
struct SpectralResult
    ω::Vector{Float64}
    dω::Vector{Float64}
    spectrum::Vector{Float64}
    classic_spectrum::Vector{Float64}
    bryan_spectrum::Vector{Float64}
    default_model::Vector{Float64}
    reconstructed::Vector{Float64}
    chi2::Float64
    alpha::Float64
    alpha_classic::Float64
    alpha_chi2_kink::Float64
    alpha_historic::Float64
    entropy::Float64
    good_measurements::Float64
    retained_modes::Int
    svd_rank::Int
    moments::NTuple{3, Float64}
    alphas::Vector{Float64}
    chi2_curve::Vector{Float64}
    entropy_curve::Vector{Float64}
    log_posterior::Vector{Float64}
    posterior_weights::Vector{Float64}
end

# ---------------------------------------------------------------------------------------------
# Quadrature, default grids, default models, and kernels

function trapezoidal_weights(ω::Vector{Float64})
    n = length(ω)
    n >= 2 || throw(ArgumentError("frequency grid ω must have at least 2 points, got $n"))
    for j in 1:n
        isfinite(ω[j]) || throw(ArgumentError("frequency grid ω must be finite"))
    end
    for j in 1:(n - 1)
        ω[j + 1] > ω[j] || throw(ArgumentError("frequency grid ω must be strictly increasing"))
    end
    dω = Vector{Float64}(undef, n)
    dω[1] = 0.5 * (ω[2] - ω[1])
    dω[n] = 0.5 * (ω[n] - ω[n - 1])
    for j in 2:(n - 1)
        dω[j] = 0.5 * (ω[j + 1] - ω[j - 1])
    end
    return dω
end

function default_frequency_grid(kernel::SpectralKernel.T, β::Float64, τ::AbstractVector{<:Real})
    isfinite(β) && β > 0.0 || throw(ArgumentError("β must be positive and finite, got $β"))
    nt = length(τ)
    nt >= 1 || throw(ArgumentError("imaginary-time grid τ must be non-empty"))
    min_dt = Inf
    for i in 1:(nt - 1)
        dt = abs(Float64(τ[i + 1]) - Float64(τ[i]))
        if dt > 0.0 && dt < min_dt
            min_dt = dt
        end
    end
    if !isfinite(min_dt)
        min_dt = β / max(2, nt)
    end
    ω_max = max(12.0 / β, 3.0 / min_dt)
    if kernel == SpectralKernel.Symmetric
        return collect(range(0.0, ω_max; length = 201))
    else
        return collect(range(-ω_max, ω_max; length = 201))
    end
end

function estimate_total_weight(
        kernel::SpectralKernel.T, τ::AbstractVector{<:Real}, F::AbstractVector{<:Real}, β::Float64,
    )
    nt = length(τ)
    nt == length(F) && nt >= 1 || throw(ArgumentError("τ and F must be non-empty with equal length"))
    t1 = Float64(τ[1])
    best_idx = 1
    best_dist = kernel == SpectralKernel.Symmetric ? min(abs(t1), abs(β - t1)) : abs(t1)
    for i in 2:nt
        ti = Float64(τ[i])
        d = kernel == SpectralKernel.Symmetric ? min(abs(ti), abs(β - ti)) : abs(ti)
        if d < best_dist
            best_dist = d
            best_idx = i
        end
    end
    f0 = Float64(F[best_idx])
    if isfinite(f0) && f0 > 0.0
        return f0
    end
    fmax = maximum(Float64, F)
    return (isfinite(fmax) && fmax > 0.0) ? fmax : 1.0
end

# Zero-byte internal sentinel selecting the automatic flat default model without Union types.
struct AutoDefaultModel end

function prepare_default_model(
        kernel::SpectralKernel.T,
        ::AutoDefaultModel,
        ω::Vector{Float64},
        dω::Vector{Float64},
        β::Float64,
        total_weight::Float64,
    )
    n = length(ω)
    w = max(total_weight, 1.0e-12)
    D = Vector{Float64}(undef, n)
    m = Vector{Float64}(undef, n)
    if kernel == SpectralKernel.Symmetric
        norm_factor = 0.0
        for j in 1:n
            norm_factor += (1.0 + exp(-β * ω[j])) * dω[j]
        end
        isfinite(norm_factor) && norm_factor > 0.0 ||
            throw(ArgumentError("cannot normalise automatic default model: invalid frequency grid integral $norm_factor"))
        c = w / norm_factor
        isfinite(c) && c > 0.0 ||
            throw(ArgumentError("cannot normalise automatic default model: scale factor $c is not positive and finite"))
        m_sum = 0.0
        for j in 1:n
            mj = c * dω[j]
            isfinite(mj) && mj > 0.0 ||
                throw(ArgumentError("automatic default model weight overflows or underflows at index $j"))
            D[j] = c
            m[j] = mj
            m_sum += mj
        end
        isfinite(m_sum) && m_sum > 0.0 ||
            throw(ArgumentError("automatic default model total weight overflows"))
    else
        norm_factor = 0.0
        for j in 1:n
            b = ω[j] >= 0.0 ? 1.0 : exp(β * ω[j])
            norm_factor += b * dω[j]
        end
        isfinite(norm_factor) && norm_factor > 0.0 ||
            throw(ArgumentError("cannot normalise automatic default model: all β * ω underflow exp(β * ω)"))
        c = w / norm_factor
        isfinite(c) && c > 0.0 ||
            throw(ArgumentError("cannot normalise automatic default model: scale factor overflows for negative β * ω"))
        m_sum = 0.0
        for j in 1:n
            dj = ω[j] >= 0.0 ? c : c * exp(β * ω[j])
            mj = c * dω[j]
            isfinite(dj) && isfinite(mj) && mj > 0.0 ||
                throw(ArgumentError("automatic default model overflows or underflows at index $j"))
            D[j] = dj
            m[j] = mj
            m_sum += mj
        end
        isfinite(m_sum) && m_sum > 0.0 ||
            throw(ArgumentError("automatic default model total weight overflows"))
    end
    return D, m
end

function prepare_default_model(
        kernel::SpectralKernel.T,
        default_model::AbstractVector{<:Real},
        ω::Vector{Float64},
        dω::Vector{Float64},
        β::Float64,
        ::Float64,
    )
    nw = length(ω)
    length(default_model) == nw ||
        throw(ArgumentError("default_model length $(length(default_model)) must match ω length $nw"))
    D = Vector{Float64}(undef, nw)
    m = Vector{Float64}(undef, nw)
    m_sum = 0.0
    for j in 1:nw
        dj = Float64(default_model[j])
        isfinite(dj) && dj > 0.0 ||
            throw(ArgumentError("default_model must be strictly positive and finite at every frequency, got $dj at index $j"))
        D[j] = dj
        val = if kernel == SpectralKernel.Symmetric || ω[j] >= 0.0
            dj * dω[j]
        else
            exp(log(dj) + log(dω[j]) - β * ω[j])
        end
        isfinite(val) && val > 0.0 ||
            throw(ArgumentError("default_model weight at frequency ω[$j] = $(ω[j]) overflows or underflows"))
        m[j] = val
        m_sum += val
    end
    isfinite(m_sum) && m_sum > 0.0 ||
        throw(ArgumentError("default_model total reduced weight overflows"))
    return D, m
end

# Effective kernel K_eff (N_τ × N_ω) acting on quadrature-weighted reduced amplitudes
# A_j = S̃_j dω_j, where S_j = b_j S̃_j. Every entry of K_eff is bounded and overflow-free.
function build_effective_kernel(kernel::SpectralKernel.T, τ::Vector{Float64}, ω::Vector{Float64}, β::Float64)
    nt = length(τ)
    nw = length(ω)
    K = Matrix{Float64}(undef, nt, nw)
    if kernel == SpectralKernel.Symmetric
        for j in 1:nw
            wj = ω[j]
            for i in 1:nt
                ti = τ[i]
                K[i, j] = exp(-ti * wj) + exp(-(β - ti) * wj)
            end
        end
    else
        for j in 1:nw
            wj = ω[j]
            if wj >= 0.0
                for i in 1:nt
                    K[i, j] = exp(-τ[i] * wj)
                end
            else
                for i in 1:nt
                    K[i, j] = exp((β - τ[i]) * wj)
                end
            end
        end
    end
    return K
end

function physical_spectrum_from_weights!(
        S::Vector{Float64}, kernel::SpectralKernel.T, A::Vector{Float64}, ω::Vector{Float64}, dω::Vector{Float64}, β::Float64,
    )
    nw = length(ω)
    if kernel == SpectralKernel.Symmetric
        for j in 1:nw
            S[j] = A[j] / dω[j]
        end
    else
        for j in 1:nw
            if ω[j] >= 0.0
                S[j] = A[j] / dω[j]
            else
                aj = A[j]
                S[j] = aj > 0.0 ? exp(β * ω[j] + log(aj) - log(dω[j])) : 0.0
            end
        end
    end
    return S
end

# Exact physical moments (M₀, M₁, M₂) over (-∞, ∞) of the physical spectrum S(ω).
function spectral_moments(kernel::SpectralKernel.T, S::Vector{Float64}, ω::Vector{Float64}, dω::Vector{Float64}, β::Float64)
    m0 = 0.0
    m1 = 0.0
    m2 = 0.0
    if kernel == SpectralKernel.Symmetric
        for j in eachindex(ω)
            wj = ω[j]
            e = exp(-β * wj)
            sdw = S[j] * dω[j]
            plus = (1.0 + e) * sdw
            minus = -expm1(-β * wj) * sdw
            m0 += plus
            m1 += wj * minus
            m2 += wj * wj * plus
        end
    else
        for j in eachindex(ω)
            wj = ω[j]
            sdw = S[j] * dω[j]
            m0 += sdw
            m1 += wj * sdw
            m2 += wj * wj * sdw
        end
    end
    return (m0, m1, m2)
end

# ---------------------------------------------------------------------------------------------
# Covariance whitening

function whiten_covariance(
        C_in::AbstractMatrix{<:Real}, mode::CovarianceMode.T, cutoff::Float64,
    )
    nt = size(C_in, 1)
    size(C_in, 2) == nt || throw(ArgumentError("covariance matrix must be square, got $(size(C_in))"))
    nt >= 1 || throw(ArgumentError("covariance matrix must be non-empty"))
    Csym = Matrix{Float64}(undef, nt, nt)
    max_abs = 0.0
    max_asym = 0.0
    for j in 1:nt
        cjj = Float64(C_in[j, j])
        isfinite(cjj) || throw(ArgumentError("covariance matrix must be finite"))
        max_abs = max(max_abs, abs(cjj))
        Csym[j, j] = cjj
        for i in 1:(j - 1)
            cij = Float64(C_in[i, j])
            cji = Float64(C_in[j, i])
            (isfinite(cij) && isfinite(cji)) || throw(ArgumentError("covariance matrix must be finite"))
            max_abs = max(max_abs, abs(cij), abs(cji))
            max_asym = max(max_asym, abs(cij - cji))
            v = 0.5 * (cij + cji)
            Csym[i, j] = v
            Csym[j, i] = v
        end
    end
    max_abs > 0.0 ||
        throw(ArgumentError("covariance matrix must have at least one positive eigenvalue, got all zeros"))
    max_asym <= 1.0e-8 * max_abs ||
        throw(ArgumentError("covariance matrix is not symmetric (max asymmetry $max_asym vs scale $max_abs)"))

    eig = eigen(Symmetric(Csym))
    vals = eig.values
    vecs = eig.vectors
    λ_max = vals[nt]
    λ_max > 0.0 || throw(ArgumentError("covariance matrix must have at least one positive eigenvalue, got λ_max = $λ_max"))
    neg_tol = 1.0e-10 * λ_max
    vals[1] >= -neg_tol ||
        throw(ArgumentError("covariance matrix is not positive semidefinite (minimum eigenvalue $(vals[1]) < -$neg_tol)"))

    λ_cut = max(cutoff * λ_max, eps(Float64) * λ_max)
    if mode == CovarianceMode.Truncate
        first_kept = nt + 1
        for k in nt:-1:1
            if vals[k] > λ_cut
                first_kept = k
            else
                break
            end
        end
        r = nt - first_kept + 1
        r >= 1 || throw(ArgumentError("no covariance eigenmodes survived cutoff $cutoff"))
        W = Matrix{Float64}(undef, r, nt)
        for row in 1:r
            k = nt - row + 1
            inv_s = 1.0 / sqrt(vals[k])
            for j in 1:nt
                W[row, j] = inv_s * vecs[j, k]
            end
        end
        return W, r
    else
        W = Matrix{Float64}(undef, nt, nt)
        for row in 1:nt
            k = nt - row + 1
            inv_s = 1.0 / sqrt(max(vals[k], λ_cut))
            for j in 1:nt
                W[row, j] = inv_s * vecs[j, k]
            end
        end
        return W, nt
    end
end

# ---------------------------------------------------------------------------------------------
# Bryan singular-space Levenberg-Marquardt solver

struct BryanWorkspace
    V::Matrix{Float64}       # N_ω × s
    σ::Vector{Float64}       # s
    σ2::Vector{Float64}      # s
    d_hat::Vector{Float64}   # s: U_s' * F_tilde
    chi2_perp::Float64       # ||F_tilde - U_s * d_hat||²
    m::Vector{Float64}       # N_ω: reduced default weights
    m_sum::Float64
    u::Vector{Float64}       # s
    u_trial::Vector{Float64} # s
    δu::Vector{Float64}      # s
    ln_ratio::Vector{Float64} # N_ω: V * u
    ln_trial::Vector{Float64} # N_ω: V * u_trial
    A::Vector{Float64}       # N_ω: m .* exp.(V * u)
    A_trial::Vector{Float64} # N_ω
    VtA::Vector{Float64}     # s: V' * A
    g::Vector{Float64}       # s: σ .* (σ .* (V' * A) .- d_hat)
    f::Vector{Float64}       # s: α * u + g
    T::Matrix{Float64}       # s × s: V' * Diag(A) * V
    A_lm::Matrix{Float64}    # s × s: row-equilibrated LM matrix
    rhs::Vector{Float64}     # s
    B::Matrix{Float64}       # s × N_ω: σ_k * V[j, k] * sqrt(A[j]) for exact evidence svdvals
    work_s::Vector{Float64}  # s scratch
end

function build_bryan_workspace(
        K_tilde::Matrix{Float64}, F_tilde::Vector{Float64}, m::Vector{Float64}, svd_cutoff::Float64,
    )
    F_svd = svd(K_tilde)
    S_all = F_svd.S
    isempty(S_all) && throw(ArgumentError("whitened kernel has empty SVD"))
    σ_max = S_all[1]
    σ_max > 0.0 || throw(ArgumentError("whitened kernel is identically zero"))
    σ_cut = max(svd_cutoff * σ_max, eps(Float64) * σ_max)
    s = 1
    for k in 2:length(S_all)
        if S_all[k] > σ_cut
            s = k
        else
            break
        end
    end
    nw = size(K_tilde, 2)
    U_s = Matrix{Float64}(F_svd.U[:, 1:s])
    V_s = Matrix{Float64}(F_svd.V[:, 1:s])
    σ = Vector{Float64}(S_all[1:s])
    σ2 = Float64[x * x for x in σ]
    d_hat = U_s' * F_tilde
    chi2_perp = if s == size(K_tilde, 1)
        0.0
    else
        r_perp = F_tilde - U_s * d_hat
        dot(r_perp, r_perp)
    end
    m_sum = sum(m)
    return BryanWorkspace(
        V_s, σ, σ2, d_hat, chi2_perp, m, m_sum,
        zeros(Float64, s), zeros(Float64, s), zeros(Float64, s),
        zeros(Float64, nw), zeros(Float64, nw),
        copy(m), copy(m),
        zeros(Float64, s), zeros(Float64, s), zeros(Float64, s),
        zeros(Float64, s, s), zeros(Float64, s, s), zeros(Float64, s),
        zeros(Float64, s, nw), zeros(Float64, s),
    )
end

# Evaluate A = m .* exp.(V * u), entropy, chi2, and Q = α * S_ent - 0.5 * chi2.
# Returns (ok::Bool, S_ent::Float64, chi2::Float64, Q::Float64).
function eval_bryan_state!(
        ws::BryanWorkspace, u::Vector{Float64}, ln_buf::Vector{Float64}, A_buf::Vector{Float64}, α::Float64,
    )
    mul!(ln_buf, ws.V, u)
    s_ent = 0.0
    m = ws.m
    for j in eachindex(A_buf)
        lr = ln_buf[j]
        isfinite(lr) || return false, -Inf, Inf, -Inf
        aj = lr <= 700.0 ? m[j] * exp(lr) : exp(log(m[j]) + lr)
        isfinite(aj) || return false, -Inf, Inf, -Inf
        A_buf[j] = aj
        s_ent += aj * (1.0 - lr) - m[j]
    end
    mul!(ws.VtA, transpose(ws.V), A_buf)
    chi2_proj = 0.0
    for k in eachindex(ws.σ)
        r = ws.σ[k] * ws.VtA[k] - ws.d_hat[k]
        chi2_proj += r * r
    end
    chi2 = chi2_proj + ws.chi2_perp
    Q = α * s_ent - 0.5 * chi2
    return (isfinite(s_ent) && isfinite(chi2) && isfinite(Q)), s_ent, chi2, Q
end

# Update gradient g, residual f = α u + g, and symmetric metric T = V' Diag(A) V.
function update_bryan_derivatives!(ws::BryanWorkspace, α::Float64)
    mul!(ws.VtA, transpose(ws.V), ws.A)
    s = length(ws.σ)
    for k in 1:s
        gk = ws.σ[k] * (ws.σ[k] * ws.VtA[k] - ws.d_hat[k])
        ws.g[k] = gk
        ws.f[k] = α * ws.u[k] + gk
    end
    V = ws.V
    A = ws.A
    T = ws.T
    nw = length(A)
    for b in 1:s, a in 1:b
        acc = 0.0
        for j in 1:nw
            acc += V[j, a] * A[j] * V[j, b]
        end
        T[a, b] = acc
        T[b, a] = acc
    end
    return nothing
end

# Compute quadratic form x' * T * x (clamped >= 0 against roundoff).
function t_norm2(ws::BryanWorkspace, x::Vector{Float64})
    mul!(ws.work_s, ws.T, x)
    return max(0.0, dot(x, ws.work_s))
end

# Solve row-equilibrated [(α + μ) I + Σ² T] δu = -f. Returns true on success.
function solve_lm_step!(ws::BryanWorkspace, α::Float64, μ::Float64)
    s = length(ws.σ)
    diag_shift = α + μ
    A_lm = ws.A_lm
    T = ws.T
    σ2 = ws.σ2
    f = ws.f
    rhs = ws.rhs
    for a in 1:s
        σ2a = σ2[a]
        row_scale = 0.0
        for b in 1:s
            v = σ2a * T[a, b] + (a == b ? diag_shift : 0.0)
            A_lm[a, b] = v
            row_scale = max(row_scale, abs(v))
        end
        row_scale > 0.0 || return false
        inv_r = 1.0 / row_scale
        for b in 1:s
            A_lm[a, b] *= inv_r
        end
        rhs[a] = -f[a] * inv_r
    end
    F_lu = lu!(A_lm; check = false)
    issuccess(F_lu) || return false
    ldiv!(ws.δu, F_lu, rhs)
    for k in 1:s
        isfinite(ws.δu[k]) || return false
    end
    return true
end

# Solve for the unique maximiser u*(α) warm-started from ws.u.
# Returns (S_ent, chi2, Q, log_evidence, ng).
function solve_bryan_alpha!(ws::BryanWorkspace, α::Float64, tol::Float64, max_iter::Int)
    ok, s_ent, chi2, Q = eval_bryan_state!(ws, ws.u, ws.ln_ratio, ws.A, α)
    if !ok
        fill!(ws.u, 0.0)
        ok, s_ent, chi2, Q = eval_bryan_state!(ws, ws.u, ws.ln_ratio, ws.A, α)
        ok || throw(ArgumentError("MaxEnt objective is non-finite at the default model for α = $α"))
    end
    μ = 0.0
    tol_div_sqrt2 = tol / sqrt(2.0)
    for _ in 1:max_iter
        update_bryan_derivatives!(ws, α)
        f_n = sqrt(t_norm2(ws, ws.f))
        u_n = sqrt(t_norm2(ws, ws.u))
        g_n = sqrt(t_norm2(ws, ws.g))
        denom = α * u_n + g_n
        if denom == 0.0 || (isfinite(denom) && f_n <= tol_div_sqrt2 * denom)
            break
        end

        weight_scale = max(ws.m_sum, sum(ws.A))
        step_cap = 2.0 * weight_scale
        accepted = false
        μ_try = μ
        for _ in 1:48
            if solve_lm_step!(ws, α, μ_try)
                step_n2 = t_norm2(ws, ws.δu)
                if step_n2 <= step_cap
                    for k in eachindex(ws.u)
                        ws.u_trial[k] = ws.u[k] + ws.δu[k]
                    end
                    ok_t, s_t, c_t, Q_t = eval_bryan_state!(ws, ws.u_trial, ws.ln_trial, ws.A_trial, α)
                    max_dln = 0.0
                    for j in eachindex(ws.ln_trial)
                        max_dln = max(max_dln, abs(ws.ln_trial[j] - ws.ln_ratio[j]))
                    end
                    if ok_t && max_dln <= 15.0 && Q_t >= Q - 1.0e-12 * (1.0 + abs(Q))
                        copyto!(ws.u, ws.u_trial)
                        copyto!(ws.ln_ratio, ws.ln_trial)
                        copyto!(ws.A, ws.A_trial)
                        s_ent, chi2, Q = s_t, c_t, Q_t
                        μ = μ_try > 1.0e-12 * α ? 0.25 * μ_try : 0.0
                        accepted = true
                        if μ_try == 0.0 && step_n2 <= (tol * tol) * weight_scale && max_dln <= tol
                            # Converged within undamped Newton step tolerance
                            μ_try = -1.0
                        end
                        break
                    end
                end
            end
            if μ_try == 0.0
                # Estimate scale from diagonal of Σ² T
                scale = α
                for k in eachindex(ws.σ2)
                    scale = max(scale, ws.σ2[k] * ws.T[k, k])
                end
                μ_try = max(1.0e-6 * α, 1.0e-6 * scale)
            else
                μ_try *= 10.0
            end
            if !isfinite(μ_try)
                break
            end
        end
        (!accepted || μ_try < 0.0) && break
    end

    # Compute exact eigenvalues γ_k = sv_k² of H_sym = B B' via svdvals!(B) without squaring
    # the condition number, where B[k, j] = σ[k] * V[j, k] * sqrt(A[j]).
    B = ws.B
    V = ws.V
    σ = ws.σ
    A = ws.A
    s = length(σ)
    nw = length(A)
    for j in 1:nw
        sa = sqrt(max(A[j], 0.0))
        for k in 1:s
            B[k, j] = σ[k] * V[j, k] * sa
        end
    end
    sv = svdvals!(B)
    inv_sqrt_α = 1.0 / sqrt(α)
    occam = 0.0
    ng = 0.0
    for k in eachindex(sv)
        r = sv[k] * inv_sqrt_α
        if r <= 1.0
            r2 = r * r
            occam += -0.5 * log1p(r2)
            ng += r2 / (1.0 + r2)
        else
            ir = 1.0 / r
            ir2 = ir * ir
            occam += -(log(r) + 0.5 * log1p(ir2))
            ng += 1.0 / (1.0 + ir2)
        end
    end
    log_ev = Q + occam
    return s_ent, chi2, Q, log_ev, ng
end

# ---------------------------------------------------------------------------------------------
# Alpha selection rules (Bryan, Classic, Chi2Kink, Historic)

# Locate the knee/kink of log10(chi2) vs log10(alpha) by fitting a continuous two-piece
# hinge function c₁ + c₂ min(x - x_k, 0) + c₃ max(x - x_k, 0) on the convex ramp prefix
# up to the steepest-slope inflection point (Bergeron and Tremblay 2016).
# Input `alphas` is descending; returns an index in 1:length(alphas).
function find_chi2_kink_index(alphas::Vector{Float64}, chi2_curve::Vector{Float64})
    n = length(alphas)
    n <= 2 && return 1
    # Work in ascending log10(alpha) order
    x = Vector{Float64}(undef, n)
    y = Vector{Float64}(undef, n)
    for i in 1:n
        src = n + 1 - i
        x[i] = log10(alphas[src])
        y[i] = log10(max(chi2_curve[src], 1.0e-300))
    end
    # Find steepest positive slope to exclude the upper saturation plateau
    best_slope = -Inf
    k_max = 1
    for i in 1:(n - 1)
        slope = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
        if slope > best_slope
            best_slope = slope
            k_max = i
        end
    end
    k_end = min(n, max(k_max + 1, min(n, 4)))
    best_rss = Inf
    best_k = 2
    found_convex = false
    G = zeros(Float64, 3, 3)
    b = zeros(Float64, 3)
    c = zeros(Float64, 3)
    for k in 2:(k_end - 1)
        xk = x[k]
        fill!(G, 0.0)
        fill!(b, 0.0)
        for j in 1:k_end
            dx = x[j] - xk
            ϕ1 = 1.0
            ϕ2 = dx < 0.0 ? dx : 0.0
            ϕ3 = dx > 0.0 ? dx : 0.0
            yj = y[j]
            G[1, 1] += ϕ1 * ϕ1
            G[1, 2] += ϕ1 * ϕ2
            G[1, 3] += ϕ1 * ϕ3
            G[2, 2] += ϕ2 * ϕ2
            G[2, 3] += ϕ2 * ϕ3
            G[3, 3] += ϕ3 * ϕ3
            b[1] += ϕ1 * yj
            b[2] += ϕ2 * yj
            b[3] += ϕ3 * yj
        end
        G[2, 1] = G[1, 2]
        G[3, 1] = G[1, 3]
        G[3, 2] = G[2, 3]
        for a in 1:3
            G[a, a] += 1.0e-14
        end
        F_lu = lu!(G; check = false)
        issuccess(F_lu) || continue
        ldiv!(c, F_lu, b)
        is_convex = c[3] > c[2]
        rss = 0.0
        for j in 1:k_end
            dx = x[j] - xk
            pred = c[1] + c[2] * (dx < 0.0 ? dx : 0.0) + c[3] * (dx > 0.0 ? dx : 0.0)
            d = y[j] - pred
            rss += d * d
        end
        if is_convex
            if !found_convex || rss < best_rss
                found_convex = true
                best_rss = rss
                best_k = k
            end
        elseif !found_convex && rss < best_rss
            best_rss = rss
            best_k = k
        end
    end
    return n + 1 - best_k
end

function find_historic_index(chi2_curve::Vector{Float64}, target::Float64)
    best_idx = 1
    best_diff = abs(chi2_curve[1] - target)
    for i in 2:length(chi2_curve)
        d = abs(chi2_curve[i] - target)
        if d < best_diff
            best_diff = d
            best_idx = i
        end
    end
    return best_idx
end

function compute_bryan_weights(alphas::Vector{Float64}, log_ev::Vector{Float64})
    n = length(alphas)
    lmax = maximum(log_ev)
    isfinite(lmax) ||
        throw(ArgumentError("MaxEnt Bayesian evidence is non-finite across the entire α grid"))
    log_post = Float64[log_ev[i] - lmax for i in 1:n]
    w = Vector{Float64}(undef, n)
    t = Float64[log(a) for a in alphas] # descending
    total = 0.0
    for i in 1:n
        dt = if i == 1
            0.5 * abs(t[1] - t[2])
        elseif i == n
            0.5 * abs(t[n - 1] - t[n])
        else
            0.5 * abs(t[i - 1] - t[i + 1])
        end
        wi = exp(log_post[i]) * dt
        w[i] = wi
        total += wi
    end
    isfinite(total) && total > 0.0 ||
        throw(ArgumentError("MaxEnt posterior normalisation failed (total weight = $total)"))
    inv_tot = 1.0 / total
    for i in 1:n
        w[i] *= inv_tot
    end
    return log_post, w
end

function entropy_from_weights(A::Vector{Float64}, m::Vector{Float64})
    s = 0.0
    for j in eachindex(A)
        aj = A[j]
        mj = m[j]
        if aj > 0.0
            r = aj / mj
            lnr = (isfinite(r) && r > 0.0) ? log(r) : (log(aj) - log(mj))
            s += aj - mj - aj * lnr
        else
            s -= mj
        end
    end
    return s
end

# ---------------------------------------------------------------------------------------------
# Public API: analytic_continue

"""
    analytic_continue(
        method::MaxEnt,
        τ::AbstractVector{<:Real},
        F::AbstractVector{<:Real},
        C::AbstractMatrix{<:Real};
        β::Real,
        ω = ...,
        default_model = ...,
    ) -> SpectralResult

Reconstruct the bosonic spectral density `S(ω)` from imaginary-time correlation data
`F(τ)` with full covariance matrix `C` at inverse temperature `β`, using Bryan's Maximum
Entropy Method in SVD singular space (docs/derivations.md §53, ADR 0178).

When `ω` is omitted, a uniform frequency grid covering `[0, ω_max]` (for
`SpectralKernel.Symmetric`) or `[-ω_max, ω_max]` (for `SpectralKernel.Asymmetric`) is
constructed from `β` and the spacing of `τ`. When `default_model` is omitted, a flat
detailed-balance default model normalised to `F(0)` is built directly in reduced weights
without overflowing at large `β |ω|`.

Whitens the data and kernel by eigendecomposing `C` (`χ² = (K S - F)ᵀ C⁺ (K S - F)`),
solves the strictly concave MaxEnt objective `Q(A; α) = α S_ent(A, m) - χ²(A) / 2` in
the singular space of the whitened kernel across a log-spaced `α` grid, and returns a
[`SpectralResult`](@ref) with Bryan posterior-averaged, Classic, `χ²`-kink, and historic
diagnostics plus exact physical moments `(M₀, M₁, M₂)`.

Throws an `ArgumentError` on invalid `β`, mismatched dimensions, out-of-range `τ`,
unsorted `ω`, negative frequencies under `SpectralKernel.Symmetric`, non-positive
`default_model`, or a non-symmetric / non-positive-semidefinite / zero covariance matrix.
"""
function analytic_continue(
        method::MaxEnt,
        τ_in::AbstractVector{<:Real},
        F_in::AbstractVector{<:Real},
        C_in::AbstractMatrix{<:Real};
        β::Real,
        ω::AbstractVector{<:Real} = default_frequency_grid(method.kernel, Float64(β), τ_in),
        default_model = AutoDefaultModel(),
    )
    βf = Float64(β)
    isfinite(βf) && βf > 0.0 || throw(ArgumentError("β must be positive and finite, got $βf"))
    nt = length(τ_in)
    nt >= 1 || throw(ArgumentError("imaginary-time grid τ must be non-empty"))
    length(F_in) == nt || throw(ArgumentError("F length $(length(F_in)) must match τ length $nt"))
    size(C_in) == (nt, nt) || throw(ArgumentError("covariance matrix size $(size(C_in)) must be ($nt, $nt)"))

    τ = Vector{Float64}(undef, nt)
    F = Vector{Float64}(undef, nt)
    τ_tol = 1.0e-12 * βf
    for i in 1:nt
        ti = Float64(τ_in[i])
        fi = Float64(F_in[i])
        isfinite(ti) || throw(ArgumentError("τ must be finite"))
        isfinite(fi) || throw(ArgumentError("F must be finite"))
        -τ_tol <= ti <= βf + τ_tol ||
            throw(ArgumentError("imaginary time τ[$i] = $ti must lie in [0, β] with β = $βf"))
        τ[i] = clamp(ti, 0.0, βf)
        F[i] = fi
    end

    ω_vec = Float64[Float64(x) for x in ω]
    dω = trapezoidal_weights(ω_vec)
    nw = length(ω_vec)
    if method.kernel == SpectralKernel.Symmetric
        ω_vec[1] >= 0.0 ||
            throw(ArgumentError("SpectralKernel.Symmetric requires non-negative frequencies ω ≥ 0, got ω[1] = $(ω_vec[1])"))
    end

    total_weight = estimate_total_weight(method.kernel, τ, F, βf)
    D_vec, m = prepare_default_model(method.kernel, default_model, ω_vec, dω, βf, total_weight)

    W, retained_modes = whiten_covariance(C_in, method.covariance_mode, method.covariance_cutoff)
    K_eff = build_effective_kernel(method.kernel, τ, ω_vec, βf)
    K_tilde = W * K_eff
    F_tilde = W * F
    all(isfinite, K_tilde) && all(isfinite, F_tilde) ||
        throw(ArgumentError("whitened kernel or data overflowed Float64 (check covariance scale)"))

    ws = build_bryan_workspace(K_tilde, F_tilde, m, method.svd_cutoff)
    isfinite(ws.m_sum) && ws.m_sum > 0.0 && isfinite(ws.chi2_perp) ||
        throw(ArgumentError("MaxEnt workspace overflowed Float64 (check covariance and default_model scale)"))
    ok0, _, _, _ = eval_bryan_state!(ws, ws.u, ws.ln_ratio, ws.A, method.alpha_max)
    ok0 || throw(
        ArgumentError(
            "MaxEnt objective overflows at the default model (check scale of default_model, covariance, and negative β * ω)",
        ),
    )
    svd_rank = length(ws.σ)

    n_alpha = method.n_alpha
    log_amax = log(method.alpha_max)
    log_amin = log(method.alpha_min)
    alphas = Vector{Float64}(undef, n_alpha)
    alphas[1] = method.alpha_max
    alphas[n_alpha] = method.alpha_min
    for k in 2:(n_alpha - 1)
        frac = (k - 1) / (n_alpha - 1)
        alphas[k] = exp(log_amax + frac * (log_amin - log_amax))
    end

    A_grid = Matrix{Float64}(undef, nw, n_alpha)
    chi2_curve = Vector{Float64}(undef, n_alpha)
    entropy_curve = Vector{Float64}(undef, n_alpha)
    log_ev = Vector{Float64}(undef, n_alpha)
    ng_curve = Vector{Float64}(undef, n_alpha)

    for k in 1:n_alpha
        s_ent, c2, _, lev, ng = solve_bryan_alpha!(ws, alphas[k], method.tol, method.max_iter)
        entropy_curve[k] = s_ent
        chi2_curve[k] = c2
        log_ev[k] = lev
        ng_curve[k] = ng
        for j in 1:nw
            A_grid[j, k] = ws.A[j]
        end
    end

    log_post, post_w = compute_bryan_weights(alphas, log_ev)

    idx_classic = argmax(log_ev)
    idx_kink = find_chi2_kink_index(alphas, chi2_curve)
    idx_hist = find_historic_index(chi2_curve, Float64(retained_modes))

    A_classic = Vector{Float64}(view(A_grid, :, idx_classic))
    A_bryan = zeros(Float64, nw)
    log_alpha_bryan = 0.0
    ng_bryan = 0.0
    for k in 1:n_alpha
        wk = post_w[k]
        log_alpha_bryan += wk * log(alphas[k])
        ng_bryan += wk * ng_curve[k]
        for j in 1:nw
            A_bryan[j] += wk * A_grid[j, k]
        end
    end
    alpha_bryan = exp(log_alpha_bryan)

    classic_spectrum = Vector{Float64}(undef, nw)
    bryan_spectrum = Vector{Float64}(undef, nw)
    physical_spectrum_from_weights!(classic_spectrum, method.kernel, A_classic, ω_vec, dω, βf)
    physical_spectrum_from_weights!(bryan_spectrum, method.kernel, A_bryan, ω_vec, dω, βf)

    if method.alpha_selection == AlphaSelection.Bryan
        A_sel = A_bryan
        spectrum = copy(bryan_spectrum)
        sel_alpha = alpha_bryan
        sel_ng = ng_bryan
    elseif method.alpha_selection == AlphaSelection.Classic
        A_sel = A_classic
        spectrum = copy(classic_spectrum)
        sel_alpha = alphas[idx_classic]
        sel_ng = ng_curve[idx_classic]
    elseif method.alpha_selection == AlphaSelection.Chi2Kink
        A_sel = Vector{Float64}(view(A_grid, :, idx_kink))
        spectrum = Vector{Float64}(undef, nw)
        physical_spectrum_from_weights!(spectrum, method.kernel, A_sel, ω_vec, dω, βf)
        sel_alpha = alphas[idx_kink]
        sel_ng = ng_curve[idx_kink]
    else
        A_sel = Vector{Float64}(view(A_grid, :, idx_hist))
        spectrum = Vector{Float64}(undef, nw)
        physical_spectrum_from_weights!(spectrum, method.kernel, A_sel, ω_vec, dω, βf)
        sel_alpha = alphas[idx_hist]
        sel_ng = ng_curve[idx_hist]
    end

    reconstructed = K_eff * A_sel
    diff_white = K_tilde * A_sel - F_tilde
    chi2_sel = dot(diff_white, diff_white)
    ent_sel = entropy_from_weights(A_sel, m)
    moms = spectral_moments(method.kernel, spectrum, ω_vec, dω, βf)

    return SpectralResult(
        ω_vec, dω, spectrum, classic_spectrum, bryan_spectrum, D_vec, reconstructed,
        chi2_sel, sel_alpha, alphas[idx_classic], alphas[idx_kink], alphas[idx_hist],
        ent_sel, sel_ng, retained_modes, svd_rank, moms,
        alphas, chi2_curve, entropy_curve, log_post, post_w,
    )
end

function sample_mean_and_covariance(samples::AbstractMatrix{<:Real})
    nt, nb = size(samples)
    nt >= 1 || throw(ArgumentError("sample matrix must have at least one time point"))
    nb >= 2 || throw(ArgumentError("need at least 2 sample blocks to estimate covariance, got $nb"))
    mean_F = zeros(Float64, nt)
    for b in 1:nb, i in 1:nt
        x = Float64(samples[i, b])
        isfinite(x) || throw(ArgumentError("sample matrix must contain only finite values"))
        mean_F[i] += x
    end
    inv_nb = 1.0 / nb
    for i in 1:nt
        mean_F[i] *= inv_nb
    end
    C = zeros(Float64, nt, nt)
    scale = 1.0 / (nb * (nb - 1))
    for b in 1:nb
        for j in 1:nt
            dj = Float64(samples[j, b]) - mean_F[j]
            for i in 1:j
                di = Float64(samples[i, b]) - mean_F[i]
                C[i, j] += di * dj
            end
        end
    end
    for j in 1:nt, i in 1:j
        v = C[i, j] * scale
        C[i, j] = v
        C[j, i] = v
    end
    return mean_F, C
end

"""
    analytic_continue(
        method::MaxEnt,
        τ::AbstractVector{<:Real},
        samples::AbstractMatrix{<:Real};
        β::Real,
        ω = ...,
        default_model = ...,
    ) -> SpectralResult

Convenience overload accepting an `N_τ × B` matrix `samples` of `B ≥ 2` independent or
blocked correlator estimates (columns are blocks, rows are imaginary times `τ`). Computes
the sample mean `F` and the full covariance of the mean `C`, then runs
`analytic_continue(method, τ, F, C; β, ω, default_model)`.
"""
function analytic_continue(
        method::MaxEnt,
        τ::AbstractVector{<:Real},
        samples::AbstractMatrix{<:Real};
        β::Real,
        ω::AbstractVector{<:Real} = default_frequency_grid(method.kernel, Float64(β), τ),
        default_model = AutoDefaultModel(),
    )
    size(samples, 1) == length(τ) ||
        throw(ArgumentError("sample matrix row count $(size(samples, 1)) must match τ length $(length(τ))"))
    mean_F, C = sample_mean_and_covariance(samples)
    return analytic_continue(method, τ, mean_F, C; β, ω, default_model)
end

itcf_momentum_magnitude(itcf::DensityITCF{MomentumShells}, row::Int) = itcf.q[row]

function itcf_momentum_magnitude(itcf::DensityITCF{MomentumGrid}, row::Int)
    L = box_side(itcf.cell)
    n2 = 0
    for a in axes(itcf.vectors, 1)
        n2 += itcf.vectors[a, row]^2
    end
    return (2π / L) * sqrt(Float64(n2))
end

function extract_itcf_slice(itcf::DensityITCF, momentum::Integer)
    rows = length(itcf.multiplicity)
    m = Int(momentum)
    1 <= m <= rows || throw(ArgumentError("momentum index must lie in 1..$rows, got $m"))
    lags = itcf.M ÷ 2 + 1
    dist = distribution(itcf)
    τ = collect(dist.axis[2])
    F = Vector{Float64}(view(dist.mean, m, :))
    points = Int[k * rows + m for k in 0:(lags - 1)]
    C = covariance(itcf; points)
    β = itcf.M * itcf.τ
    q = itcf_momentum_magnitude(itcf, m)
    return (; τ, F, C, β, q)
end

"""
    analytic_continue(
        method::MaxEnt,
        itcf::DensityITCF;
        momentum::Integer,
        ω = ...,
        default_model = ...,
    ) -> SpectralResult

Extract the mean correlator `F(q, τ)` and full batch-means imaginary-time covariance `C`
for row `momentum` of a measured [`DensityITCF`](@ref) (with `β = M τ`), and perform
covariance-aware [`MaxEnt`](@ref) analytic continuation. Requires
`method.kernel == SpectralKernel.Symmetric` because `DensityITCF` stores folded lags on
`[0, β/2]`; throws an `ArgumentError` otherwise.
"""
function analytic_continue(
        method::MaxEnt,
        itcf::DensityITCF;
        momentum::Integer,
        ω::AbstractVector{<:Real} = default_frequency_grid(
            method.kernel, itcf.M * itcf.τ, range(0.0; step = itcf.τ, length = itcf.M ÷ 2 + 1),
        ),
        default_model = AutoDefaultModel(),
    )
    method.kernel == SpectralKernel.Symmetric || throw(
        ArgumentError(
            "DensityITCF stores folded lags in [0, β/2] and requires SpectralKernel.Symmetric",
        ),
    )
    sl = extract_itcf_slice(itcf, momentum)
    return analytic_continue(method, sl.τ, sl.F, sl.C; β = sl.β, ω, default_model)
end

# ---------------------------------------------------------------------------------------------
# Plain-text ITCF export and import (caller-supplied IO only, trim-safe)

const ITCF_FORMAT_HEADER = "# PIMC ITCF v1"

"""
    write_itcf(io::IO, τ, F, C; β, q = 0.0)
    write_itcf(io::IO, itcf::DensityITCF; momentum)

Write imaginary-time correlation data `F(τ)` and its full covariance matrix `C` at inverse
temperature `β` (and wavevector magnitude `q`) to the caller-supplied stream `io` in a
self-describing plain-text format readable by external analytic-continuation tools and by
[`read_itcf`](@ref). Writes only to `io`, never to global streams.
"""
function write_itcf(
        io::IO,
        τ::AbstractVector{<:Real},
        F::AbstractVector{<:Real},
        C::AbstractMatrix{<:Real};
        β::Real,
        q::Real = 0.0,
    )
    βf = Float64(β)
    qf = Float64(q)
    isfinite(βf) && βf > 0.0 || throw(ArgumentError("β must be positive and finite, got $βf"))
    isfinite(qf) || throw(ArgumentError("q must be finite, got $qf"))
    nt = length(τ)
    nt >= 1 || throw(ArgumentError("τ must be non-empty"))
    length(F) == nt || throw(ArgumentError("F length $(length(F)) must match τ length $nt"))
    size(C) == (nt, nt) || throw(ArgumentError("covariance size $(size(C)) must be ($nt, $nt)"))
    for i in 1:nt
        isfinite(Float64(τ[i])) || throw(ArgumentError("τ must be finite"))
        isfinite(Float64(F[i])) || throw(ArgumentError("F must be finite"))
        for j in 1:nt
            isfinite(Float64(C[i, j])) || throw(ArgumentError("covariance matrix must be finite"))
        end
    end

    println(io, ITCF_FORMAT_HEADER)
    print(io, "# beta ")
    println(io, βf)
    print(io, "# q ")
    println(io, qf)
    print(io, "# n_tau ")
    println(io, nt)
    println(io, "# columns: tau F sigma")
    for i in 1:nt
        σ = sqrt(max(Float64(C[i, i]), 0.0))
        print(io, Float64(τ[i]))
        print(io, ' ')
        print(io, Float64(F[i]))
        print(io, ' ')
        println(io, σ)
    end
    print(io, "# covariance ")
    print(io, nt)
    print(io, ' ')
    println(io, nt)
    for i in 1:nt
        for j in 1:nt
            j > 1 && print(io, ' ')
            print(io, Float64(C[i, j]))
        end
        println(io)
    end
    return nothing
end

function write_itcf(io::IO, itcf::DensityITCF; momentum::Integer)
    sl = extract_itcf_slice(itcf, momentum)
    return write_itcf(io, sl.τ, sl.F, sl.C; β = sl.β, q = sl.q)
end

function next_nonempty_line(io::IO)
    while !eof(io)
        line = strip(readline(io))
        isempty(line) || return true, String(line)
    end
    return false, ""
end

function parse_itcf_float(tok::AbstractString, label::String)
    val = tryparse(Float64, tok)
    val === nothing && throw(ArgumentError("invalid $label \"$tok\" in ITCF stream"))
    isfinite(val) || throw(ArgumentError("non-finite $label \"$tok\" in ITCF stream"))
    return val
end

function parse_itcf_int(tok::AbstractString, label::String)
    val = tryparse(Int, tok)
    val === nothing && throw(ArgumentError("invalid $label \"$tok\" in ITCF stream"))
    return val
end

"""
    read_itcf(io::IO) -> (; β, q, τ, F, error, covariance)

Read an imaginary-time correlation function and its full covariance matrix written by
[`write_itcf`](@ref) from `io`. Returns a named tuple with fields `β::Float64`,
`q::Float64`, `τ::Vector{Float64}`, `F::Vector{Float64}`, `error::Vector{Float64}`, and
`covariance::Matrix{Float64}`. Throws an `ArgumentError` if the stream is malformed or
truncated.
"""
function read_itcf(io::IO)
    ok, header = next_nonempty_line(io)
    ok && header == ITCF_FORMAT_HEADER ||
        throw(ArgumentError("not a PIMC ITCF v1 stream: expected \"$ITCF_FORMAT_HEADER\""))

    has_beta = false
    has_q = false
    has_ntau = false
    β = 0.0
    q = 0.0
    nt = 0

    while true
        ok, line = next_nonempty_line(io)
        ok || throw(ArgumentError("unexpected end of ITCF stream while reading header"))
        if line == "# columns: tau F sigma"
            break
        end
        toks = split(line)
        length(toks) == 3 && toks[1] == "#" ||
            throw(ArgumentError("unexpected header line \"$line\" in ITCF stream"))
        if toks[2] == "beta"
            β = parse_itcf_float(toks[3], "beta")
            β > 0.0 || throw(ArgumentError("beta must be positive in ITCF stream, got $β"))
            has_beta = true
        elseif toks[2] == "q"
            q = parse_itcf_float(toks[3], "q")
            has_q = true
        elseif toks[2] == "n_tau"
            nt = parse_itcf_int(toks[3], "n_tau")
            nt >= 1 || throw(ArgumentError("n_tau must be positive in ITCF stream, got $nt"))
            has_ntau = true
        else
            throw(ArgumentError("unknown metadata key \"$(toks[2])\" in ITCF stream"))
        end
    end
    has_beta && has_q && has_ntau ||
        throw(ArgumentError("incomplete header in ITCF stream: require beta, q, and n_tau"))

    τ = Vector{Float64}(undef, nt)
    F = Vector{Float64}(undef, nt)
    err = Vector{Float64}(undef, nt)
    for i in 1:nt
        ok, line = next_nonempty_line(io)
        ok || throw(ArgumentError("unexpected end of ITCF stream reading row $i of $nt"))
        toks = split(line)
        length(toks) == 3 ||
            throw(ArgumentError("expected 3 columns (tau F sigma) on row $i, got $(length(toks))"))
        τ[i] = parse_itcf_float(toks[1], "tau")
        F[i] = parse_itcf_float(toks[2], "F")
        σ = parse_itcf_float(toks[3], "sigma")
        σ >= 0.0 || throw(ArgumentError("sigma must be non-negative in ITCF stream, got $σ on row $i"))
        err[i] = σ
    end

    ok, cov_hdr = next_nonempty_line(io)
    ok || throw(ArgumentError("missing covariance header in ITCF stream"))
    ctoks = split(cov_hdr)
    length(ctoks) == 4 && ctoks[1] == "#" && ctoks[2] == "covariance" ||
        throw(ArgumentError("expected \"# covariance <n> <n>\", got \"$cov_hdr\""))
    nr = parse_itcf_int(ctoks[3], "covariance rows")
    nc = parse_itcf_int(ctoks[4], "covariance columns")
    nr == nt && nc == nt ||
        throw(ArgumentError("covariance header dimensions ($nr, $nc) do not match n_tau = $nt"))

    C = Matrix{Float64}(undef, nt, nt)
    for i in 1:nt
        ok, line = next_nonempty_line(io)
        ok || throw(ArgumentError("unexpected end of ITCF stream reading covariance row $i of $nt"))
        toks = split(line)
        length(toks) == nt ||
            throw(ArgumentError("expected $nt entries in covariance row $i, got $(length(toks))"))
        for j in 1:nt
            C[i, j] = parse_itcf_float(toks[j], "covariance entry")
        end
    end

    return (; β, q, τ, F, error = err, covariance = C)
end
