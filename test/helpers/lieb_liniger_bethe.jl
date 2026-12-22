# Exact finite-N references for the Lieb-Liniger gas on a ring from the Bethe ansatz, in the
# units of `System` and `LiebLinigerInteraction(g)`: H = -λ Σ ∂² + g Σ_{i<j} δ(xᵢ - xⱼ).
#
# Mapping to the textbook form H_LL = -Σ ∂² + 2c Σ_{i<j} δ (ħ²/2m = 1, Lieb and Liniger 1963):
# H = λ H_LL for c = g/(2λ), so every energy is λ times its Lieb-Liniger value and
# γ = c/ρ = g/(2λρ) with ρ = N/L. At weak coupling the first-order energy is
# ⟨H⟩ = g N(N - 1)/(2L), which fixes the factor 2 independently of the Bethe equations.
#
# The eigenstates of N bosons on a ring of length L are labelled by N distinct quantum
# numbers Iⱼ, integers for odd N and half-odd integers for even N, and have rapidities kⱼ
# from the Bethe equations
#     L kⱼ + Σₗ 2 atan((kⱼ - kₗ)/c) = 2π Iⱼ,
# total momentum Σ kⱼ = 2π Σ Iⱼ/L and energy Σ kⱼ² (H_LL). The ground state is
# Iⱼ = -(N - 1)/2, …, (N - 1)/2. The equations are the stationarity conditions of the convex
# Yang-Yang function, so damped Newton from the free-fermion rapidities converges. At c = Inf
# the phases vanish: kⱼ = 2π Iⱼ/L, the Tonks-Girardeau gas, free fermions whose momenta are
# periodic for odd N and antiperiodic for even N.
using LinearAlgebra: Symmetric, norm

"""
    bethe_rapidities(I, L, c) -> Vector{Float64}

Rapidities kⱼ of the Lieb-Liniger state with quantum numbers `I` (distinct, spaced by integers) on a ring of
length `L` at coupling `c` (H_LL = -Σ∂² + 2c Σδ), by damped Newton iteration on the Yang-Yang
function until the Bethe equations hold to 10⁻¹³ (relative to 2π max|Iⱼ|).
"""
function bethe_rapidities(I::AbstractVector{<:Real}, L, c)
    k = 2π .* collect(Float64, I) ./ L
    isinf(c) && return k
    N = length(k)
    pairs(k) = sum(Φ(k[j] - k[l], c) for j in 1:N for l in (j + 1):N; init = 0.0)
    action(k) = L * sum(abs2, k) / 2 - 2π * sum(I[j] * k[j] for j in 1:N) + pairs(k)
    scale = max(1.0, 2π * maximum(abs, I))
    for _ in 1:200
        F = [L * k[j] + sum(2atan((k[j] - k[l]) / c) for l in 1:N) - 2π * I[j] for j in 1:N]
        norm(F, Inf) < 1.0e-13 * scale && return k
        J = zeros(N, N)
        for j in 1:N, l in 1:N
            l == j && continue
            w = 2c / (c^2 + (k[j] - k[l])^2)
            J[j, l] = -w
            J[j, j] += w
        end
        for j in 1:N
            J[j, j] += L
        end
        step = -(Symmetric(J) \ F)
        S0, slope = action(k), sum(F .* step)
        t = 1.0
        # the tolerance is the rounding of the action, which would stall the last steps
        while action(k .+ t .* step) > S0 + 1.0e-4 * t * slope + 1.0e-13 * abs(S0) && t > 1.0e-10
            t /= 2
        end
        k .+= t .* step
    end
    error("Bethe equations did not converge for I = $I, L = $L, c = $c")
end

# Antiderivative of 2 atan(d/c): the pair term of the Yang-Yang function.
Φ(d, c) = 2d * atan(d / c) - c * log(c^2 + d^2)

"""
    bethe_energy(I, L, c) -> Float64

Σ kⱼ², the energy of the state `I` in the units of H_LL = -Σ∂² + 2c Σδ.
"""
bethe_energy(I, L, c) = sum(abs2, bethe_rapidities(I, L, c))

ground_quantum_numbers(N) = collect(range(-(N - 1) / 2, (N - 1) / 2; length = N))

"""
    ring_gas_ground_energy(N, L, g; λ = 0.5) -> Float64

Exact ground-state energy of `N` bosons on a ring of length `L` with H = -λ Σ ∂² + g Σ δ,
the units of `System` with `LiebLinigerInteraction(g)`; `g = Inf` is the hard core.
"""
ring_gas_ground_energy(N, L, g; λ = 0.5) = λ * bethe_energy(ground_quantum_numbers(N), L, g / (2λ))

"""
    ring_gas_levels(N, L, g, Emax; λ = 0.5) -> Vector{NamedTuple}

Every state of the gas with energy at most `Emax` (in the units of H), as `(; E, momentum, I)`.
No state is missed: the rapidity of Bethe state j lies within (N - 1)/2 of 2πIⱼ/L in units of 2π/L
(each of the N - 1 phases shifts it by less than π), so E ≥ (2π/L)² Σ max(0, |Iⱼ| - (N - 1)/2)²
λ, and the quantum numbers are enumerated while that bound is below `Emax`.
"""
function ring_gas_levels(N, L, g, Emax; λ = 0.5)
    c = g / (2λ)
    half = (N - 1) / 2
    offset = iseven(N) ? 0.5 : 0.0
    cut = sqrt(Emax / λ) * L / (2π)          # bound on the excess |Iⱼ| - half
    reach = floor(Int, half + cut + 1)
    levels = @NamedTuple{E::Float64, momentum::Float64, I::Vector{Float64}}[]
    current = zeros(N)
    excess(I) = max(0.0, abs(I) - half)^2
    function extend(j, first, spent)
        if j > N
            E = λ * bethe_energy(current, L, c)
            E <= Emax && push!(levels, (; E, momentum = 2π * sum(current) / L, I = copy(current)))
            return
        end
        for n in first:reach
            I = n + offset
            s = spent + excess(I)
            # λ (2π/L)² s is a lower bound on the energy of every completion
            λ * (2π / L)^2 * s > Emax && I > 0 && break
            λ * (2π / L)^2 * s > Emax && continue
            current[j] = I
            extend(j + 1, n + 1, s)
        end
        return
    end
    extend(1, -reach, 0.0)
    return levels
end

"""
    ring_gas(N, β, L, g; λ = 0.5, window = 40) -> (; Z, energy, ground, gap, states)

Canonical partition function Z = Σ e^{-βE}, mean energy, ground-state energy and first gap
of `N` bosons on a ring, over every Bethe state with E ≤ E₀ + window/β. A state above the
window has weight below e^{-window} relative to the ground state, which bounds the relative
error of Z by e^{-window} times the number of states above the window per unit weight; the
default `window = 40` is converged to far below 10⁻¹² (test/scenarios/lieb_liniger_reference.jl).
"""
function ring_gas(N, β, L, g; λ = 0.5, window = 40.0)
    E0 = ring_gas_ground_energy(N, L, g; λ)
    levels = ring_gas_levels(N, L, g, E0 + window / β; λ)
    Es = sort!([l.E for l in levels])
    w = exp.(-β .* (Es .- E0))
    Z = sum(w)
    energy = E0 + sum(w .* (Es .- E0)) / Z
    return (; Z = Z * exp(-β * E0), energy, ground = E0, gap = length(Es) > 1 ? Es[2] - E0 : Inf, states = length(Es))
end

"""
    tonks_gas_energy(N, β, L; λ = 0.5) -> Float64

Canonical energy of `N` free fermions on a ring, the Tonks-Girardeau gas, independently of
the Bethe equations: the single-particle levels λ(2π(n + s)/L)² with s = 1/2 for even `N`
(antiperiodic) and 0 for odd `N`, the recursion Z_n = (1/n) Σⱼ (-1)ʲ⁺¹ z(jβ) Z_{n-j}, and
E = -∂_β ln Z by a central difference. The alternating sum cancels to 10⁻³ of its terms at
N = 8, so it is evaluated in 256-bit arithmetic.
"""
function tonks_gas_energy(N, β, L; λ = 0.5)
    return setprecision(BigFloat, 256) do
        s = iseven(N) ? big"0.5" : big"0.0"
        function lnZ(b)
            z(t) = sum(exp(-t * big(λ) * (2 * big(π) * (n + s) / big(L))^2) for n in -300:300)
            Z = zeros(BigFloat, N + 1)
            Z[1] = 1
            for n in 1:N
                Z[n + 1] = sum((-1)^(j + 1) * z(j * b) * Z[n - j + 1] for j in 1:n) / n
            end
            return log(Z[N + 1])
        end
        h = big"1e-8"
        Float64(-(lnZ(big(β) + h) - lnZ(big(β) - h)) / (2h))
    end
end
