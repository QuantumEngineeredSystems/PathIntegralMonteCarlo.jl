# Pair potentials shared by the test files of the anisotropic propagators and of the tail correction.
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: AbstractAnisotropicPairPotential, AbstractPairPotential

# Smooth anisotropic Gaussian pair potential (positive, fast decay)
struct AnisoGaussianPair <: AbstractAnisotropicPairPotential
    v0::Float64
    ax::Float64
    ay::Float64
    az::Float64
end
PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisoGaussianPair, rx::Float64, ry::Float64, rz::Float64) =
    V.v0 * exp(-(V.ax * rx * rx + V.ay * ry * ry + V.az * rz * rz))

# Pure inverse-power radial potential V(r) = -C / r^p (for exact closed-form tail checks)
struct InversePowerTailPotential <: AbstractPairPotential
    C::Float64
    p::Int
    core::Float64
end
PathIntegralMonteCarlo.pair_potential(V::InversePowerTailPotential, r::Float64) = -V.C / r^V.p
PathIntegralMonteCarlo.pair_potential_derivative(V::InversePowerTailPotential, r::Float64) = V.p * V.C / r^(V.p + 1)
PathIntegralMonteCarlo.pair_potential_second_derivative(V::InversePowerTailPotential, r::Float64) = -V.p * (V.p + 1) * V.C / r^(V.p + 2)
PathIntegralMonteCarlo.core_radius(V::InversePowerTailPotential) = V.core
