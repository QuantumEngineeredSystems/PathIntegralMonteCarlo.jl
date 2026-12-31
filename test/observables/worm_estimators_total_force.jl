# The end regrowth of the one-body density matrix under the Takahashi-Imada action with a
# pair potential (docs/derivations.md §17). A candidate end is a bead of its slice, so its
# weight carries the squared forces of that slice, with the force it exerts on the other
# particle. The regrown estimate is unbiased for every conditional weight, so it agrees with
# the histogram of the stored ends, which carries no weights: a candidate weighed without the
# force term, or on the wrong slice, moves it away. Two particles on a short ring with a
# cosine well and a cosine pair potential make worms of gap one common, and the time step is
# large, so that the force term is of the order of the potential term.
using PathIntegralMonteCarlo, Test
include(joinpath(@__DIR__, "..", "helpers", "replicas.jl"))

struct CosineWell <: PathIntegralMonteCarlo.AbstractPotential
    depth::Float64
    k::Float64
end
PathIntegralMonteCarlo.potential(V::CosineWell, x::AbstractVector{Float64}) = -V.depth * sum(a -> cos(V.k * a), x)
PathIntegralMonteCarlo.has_gradient(::CosineWell) = true
function PathIntegralMonteCarlo.potential_and_gradient!(g::AbstractVector{Float64}, V::CosineWell, x::AbstractVector{Float64})
    g .= V.depth .* V.k .* sin.(V.k .* x)
    return PathIntegralMonteCarlo.potential(V, x)
end

# U(r) = u (1 - cos(k r)) in the primitive approximation, with U′(r)/r for the total force.
struct CosinePair <: PathIntegralMonteCarlo.AbstractInteraction
    u::Float64
    k::Float64
end
pair_potential(U::CosinePair, rr) = U.u * (1 - cos(U.k * sqrt(rr)))
PathIntegralMonteCarlo.pair_action(U::CosinePair, rr, rr′, dd, τ, λ) = -τ / 2 * (pair_potential(U, rr) + pair_potential(U, rr′))
PathIntegralMonteCarlo.pair_action_derivative(U::CosinePair, rr, rr′, dd, τ, λ) = -(pair_potential(U, rr) + pair_potential(U, rr′)) / 2
PathIntegralMonteCarlo.has_gradient(::CosinePair) = true
PathIntegralMonteCarlo.pair_gradient(U::CosinePair, rr) = rr > 1.0e-16 ? U.u * U.k * sin(U.k * sqrt(rr)) / sqrt(rr) : U.u * U.k^2

@testset "End regrowth of the one-body density matrix, total force" begin
    L = 3.0
    function difference(seed)
        s = System(CosineWell(1.5, 2π / L), CosinePair(2.0, 2π / L); N = 2, M = 4, β = 4.0, cell = Box(Periodic(L); dim = 1), λ = 0.5, action = TakahashiImada(), seed)
        moves = (OpenClose(2; sector_weight = 0.5), AdvanceRecede(1), Swap(2), Reshape(2), Displace(0.5))
        stored, regrown = OneBodyDensityMatrix(s, moves; nbins = 6, regrowths = 0), OneBodyDensityMatrix(s, moves; nbins = 6, regrowths = 8)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (stored, regrown); steps = 300_000, every = 2)
        return distribution(stored).mean .- distribution(regrown).mean
    end
    x = replicas(difference, 1:16)
    @info "stored minus regrown n(r), in standard errors" pulls = repr(round.(first(replica_estimates(x)) ./ last(replica_estimates(x)); digits = 2))
    @test vanishes(x)
end

# Aligned dipoles without a core: a candidate end next to another particle on the dipole axis has a
# vanishing weight, and the link that closes the worm from it a diverging one. Their product
# vanishes, so the regrown density matrix agrees with that of the stored ends.
@testset "End regrowth of the one-body density matrix, attractive core" begin
    rows = replicas(61_000 .+ (1:16)) do seed
        s = System(
            NoPotential(), EwaldDipolarInteraction(1.0; tol = 1.0e-3);
            N = 4, M = 4, β = 0.4, cell = Box(Periodic(2.5); dim = 3), λ = 0.5, action = TakahashiImada(), seed,
        )
        moves = (OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(2), Reshape(2), Displace(0.4))
        stored, regrown = OneBodyDensityMatrix(s, moves; nbins = 4, regrowths = 0), OneBodyDensityMatrix(s, moves; nbins = 4, regrowths = 8)
        thermalise!(s, moves; steps = 5_000)
        measure!(s, moves, (stored, regrown); steps = 60_000, every = 2)
        distribution(regrown).mean .- distribution(stored).mean
    end
    @test vanishes(rows)
end
