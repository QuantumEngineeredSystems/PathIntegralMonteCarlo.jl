# Pair potentials defined through the public extension interface, and the finite-difference
# reference for the s-wave levels of hard cores, which does not evaluate the package's squaring.
# The references use `richardson` of references.jl, which the including file loads. The
# references that do evaluate a pair action are in pair_reference.jl.
using PathIntegralMonteCarlo, LinearAlgebra
using SpecialFunctions: besselix

"""Harmonic pair potential κr²/2, whose relative propagator is the Mehler kernel."""
struct HarmonicPairPotential <: PathIntegralMonteCarlo.AbstractPairPotential
    κ::Float64
end
PathIntegralMonteCarlo.pair_potential(V::HarmonicPairPotential, r::Float64) = V.κ * r^2 / 2

"""Soft Gaussian repulsion g exp(-r²/(2s²))."""
struct GaussianPairPotential <: PathIntegralMonteCarlo.AbstractPairPotential
    g::Float64
    s::Float64
end
PathIntegralMonteCarlo.pair_potential(V::GaussianPairPotential, r::Float64) = V.g * exp(-r^2 / (2V.s^2))

"""Inverse-square repulsion g/r², which diverges at the origin without a declared core (`Inf` at r = 0)."""
struct InverseSquarePotential <: PathIntegralMonteCarlo.AbstractPairPotential
    g::Float64
end
PathIntegralMonteCarlo.pair_potential(V::InverseSquarePotential, r::Float64) = V.g / r^2

"""Lennard-Jones potential 4(r⁻¹² - r⁻⁶) as commonly written, `NaN` at r = 0."""
struct LennardJonesPotential <: PathIntegralMonteCarlo.AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::LennardJonesPotential, r::Float64) = 4 * ((1 / r)^12 - (1 / r)^6)

"""`V` cut off at `rc`: V(r) for r ≤ rc and 0 beyond."""
struct CutPairPotential{P <: PathIntegralMonteCarlo.AbstractPairPotential} <: PathIntegralMonteCarlo.AbstractPairPotential
    V::P
    rc::Float64
end
PathIntegralMonteCarlo.pair_potential(C::CutPairPotential, r::Float64) = r <= C.rc ? PathIntegralMonteCarlo.pair_potential(C.V, r) : 0.0

"""
    harmonic_pair_action(κ, λ, τ, dim, rr, rr′, dd) -> Float64

ln(ρ/ρ₀) of the relative coordinate for H = -2λ∇² + κr²/2 in `dim` dimensions, from the
Mehler kernel with mass μ = 1/(4λ) and frequency ω = √(4λκ), over the free propagator of
diffusion constant 2λ.
"""
function harmonic_pair_action(κ, λ, τ, dim, rr, rr′, dd)
    μ, ω = 1 / (4λ), sqrt(4λ * κ)
    x = ω * τ
    rdot = (rr + rr′ - dd) / 2
    return dim / 2 * log(x / sinh(x)) - μ * ω * ((rr + rr′) * cosh(x) - 2rdot) / (2sinh(x)) + μ * dd / (2τ)
end

"""
    inverse_square_pair_action(g, λ, τ, dim, rr, rr′, dd) -> Float64

ln(ρ/ρ₀) of the relative coordinate for H = -2λ∇² + g/r² in `dim` dimensions, a link on one
side of contact in one. Each partial wave is the free radial propagator of the order
ν = √((n + (dim - 2)/2)² + g/(2λ)), so with z = r r′/(2σ), σ = 2λτ,
ρ/ρ₀ = (4πσ)^(dim/2) (r r′)^(-(dim-1)/2) √(r r′)/(2σ) e^{z(1 - cos θ)} Σₙ wₙ(θ) e⁻ᶻ I_ν(z),
with wₙ the angular weights of a partial-wave sum (1 in one dimension).
"""
function inverse_square_pair_action(g, λ, τ, dim, rr, rr′, dd)
    σ = 2λ * τ
    r, r′ = sqrt(rr), sqrt(rr′)
    z = r * r′ / (2σ)
    x = dim == 1 ? 1.0 : clamp((rr + rr′ - dd) / (2r * r′), -1.0, 1.0)
    total = 0.0
    p0, p1 = 1.0, x   # Legendre polynomials of order n - 1 and n
    for n in 0:(dim == 1 ? 0 : 10_000)
        if n >= 2
            p0, p1 = p1, ((2n - 1) * x * p1 - (n - 1) * p0) / n
        end
        weight = dim == 1 ? 1.0 : dim == 2 ? (n == 0 ? 1.0 : 2cos(n * acos(x))) / (2π) : (2n + 1) * (n == 0 ? 1.0 : p1) / (4π)
        term = weight * besselix(sqrt((n + (dim - 2) / 2)^2 + g / (2λ)), z)
        total += term
        n > 2z + 20 && abs(term) < 1.0e-20 && break
    end
    return log((4π * σ)^(dim / 2) / (r * r′)^((dim - 1) / 2) * sqrt(r * r′) / (2σ) * exp(z * (1 - x)) * total)
end

"""
    hard_core_trap_levels(a; dim, n, R = 12.0) -> Vector{Float64}

The s-wave levels of the relative coordinate of two particles in `HarmonicTrap(1.0)` with
λ = 1/2 and a hard core of radius `a` in `dim` = 2 or 3 dimensions: for u = r^((dim-1)/2) R,
-u″ + (r²/4 + (dim - 1)(dim - 3)/(4r²)) u = E u on (a, R) with u(a) = u(R) = 0, by
second-order finite differences on n and 2n interior points extrapolated in h².
"""
function hard_core_trap_levels(a; dim, n, R = 12.0)
    function levels(m)
        h = (R - a) / (m + 1)
        r = [a + i * h for i in 1:m]
        return eigvals(SymTridiagonal(2 / h^2 .+ r .^ 2 ./ 4 .+ (dim - 1) * (dim - 3) ./ (4 .* r .^ 2), fill(-1 / h^2, m - 1)))[1:4]
    end
    return richardson(levels(2n + 1), levels(n))   # h halves exactly
end
