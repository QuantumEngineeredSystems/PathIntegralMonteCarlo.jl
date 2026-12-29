# One particle in a one-dimensional trap V = kx²/2 with M = 3 beads and the primitive action is a
# three-dimensional Gaussian exp(-rᵀ A r / 2), with A circulant: the kinetic links plus τk. Its Fourier
# eigenvalues are μ_m = (2 - 2 cos(2πm/M)) / (2λτ) + τk. A tempering ladder in k at fixed τ, or in
# β = Mτ at fixed k, is then a ladder of Gaussians whose swap rejection rate, local barrier and round
# trip rate are one-dimensional integrals (docs/derivations.md §21, "A model with a known barrier").
const GAUSSIAN_M, GAUSSIAN_λ = 3, 0.5

abstract type GaussianLadder end
struct StiffnessLadder <: GaussianLadder    # k varies at fixed β
    beta::Float64
end
struct BetaLadder <: GaussianLadder         # β varies at fixed k
    stiffness::Float64
end

stiffness_and_beta(g::StiffnessLadder, x) = (x, g.beta)
stiffness_and_beta(g::BetaLadder, x) = (g.stiffness, x)

spectrum(g::GaussianLadder, x) = begin
    k, β = stiffness_and_beta(g, x)
    τ = β / GAUSSIAN_M
    return [(2 - 2cos(2π * m / GAUSSIAN_M)) / (2GAUSSIAN_λ * τ) + τ * k for m in 0:(GAUSSIAN_M - 1)]
end

# The system of the ladder at coordinate x.
function gaussian_system(g::GaussianLadder, x, seed)
    k, β = stiffness_and_beta(g, x)
    return System(HarmonicTrap(k); N = 1, M = GAUSSIAN_M, β, cell = Box(Periodic(40.0); dim = 1), seed, initial_extent = 0.5)
end

# The exact finite-M thermodynamic energy -∂_β ln Z_M of the model at β (k fixed): Z_M = (4πλτ)^(-M/2) (2π)^(M/2) Π_m μ_m^(-1/2).
function exact_energy(g::BetaLadder, β)
    lnZ(b) = (τ = b / GAUSSIAN_M; -(GAUSSIAN_M / 2) * log(4π * GAUSSIAN_λ * τ) + (GAUSSIAN_M / 2) * log(2π) - sum(log, spectrum(g, b)) / 2)
    h = 1.0e-5 * β
    return -(lnZ(β + h) - lnZ(β - h)) / (2h)
end

# ∫_0^T f(t) dt by composite Simpson with n (even) panels.
function simpson(f, T, n)
    h = T / n
    s = f(0.0) + f(T)
    for i in 1:(n - 1)
        s += (isodd(i) ? 4 : 2) * f(i * h)
    end
    return s * h / 3
end

# The exact rejection rate 1 - 2 P(Δ > 0) of the swap between rungs a and b (Gil-Pelaez).
function exact_rejection(g::GaussianLadder, xa, xb)
    μa, μb = spectrum(g, xa), spectrum(g, xb)
    D = μa .- μb
    φ(t) = prod(m -> (1 - im * t * D[m] / μa[m])^(-0.5) * (1 + im * t * D[m] / μb[m])^(-0.5), eachindex(D))
    T = 4000 / maximum(abs, D ./ μa)
    integral = simpson(t -> t == 0 ? imag(φ(1.0e-8)) / 1.0e-8 : imag(φ(t)) / t, T, 400_000)
    return 1 - 2 * (0.5 + integral / π)
end

exact_rejection_rates(g::GaussianLadder, ladder) = [exact_rejection(g, ladder[i], ladder[i + 1]) for i in 1:(length(ladder) - 1)]

# The local barrier λ(x) = E|f(X) - f(X')| / 2, f = ∂ ln w / ∂x, from the characteristic function of
# the difference of two quadratic forms: E|Z| = (2/π) ∫_0^∞ (1 - Re φ_Z(t)) / t² dt.
function local_barrier(g::GaussianLadder, x)
    δ = 1.0e-6 * x
    μ, μ′ = spectrum(g, x), (spectrum(g, x + δ) .- spectrum(g, x - δ)) ./ (2δ)
    c = μ′ ./ μ
    φ(t) = prod(ci -> (1 + (ci * t)^2)^(-0.5), c)
    T = 2000 / maximum(abs, c)
    integrand(t) = t == 0 ? sum(abs2, c) / 2 : (1 - φ(t)) / t^2
    return 0.5 * (2 / π) * simpson(integrand, T, 200_000)
end

# The global barrier ∫ λ(x) dx from a to b, by Simpson in ln x (the model's natural coordinate).
function global_barrier(g::GaussianLadder, a, b; n = 50)
    u(s) = exp(s) * local_barrier(g, exp(s))
    h = (log(b) - log(a)) / n
    return sum(i -> (i == 0 || i == n ? 1 : isodd(i) ? 4 : 2) * u(log(a) + i * h), 0:n) * h / 3
end

# The DEO round trip rate of a ladder of rejection rates r.
deo_rate(r) = 1 / (2 + 2 * sum(ri / (1 - ri) for ri in r))
