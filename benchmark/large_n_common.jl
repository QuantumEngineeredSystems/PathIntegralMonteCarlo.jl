# Workloads and helpers shared by benchmark/large_n.jl and benchmark/large_n_profile.jl.
using PathIntegralMonteCarlo

const BETA_HE = 1 / 2.17

# A soft Gaussian pair potential V0 exp(-r²/2σ²), the pair propagator of a PairPotentialInteraction
# (matrix squaring) in a harmonic trap inside a periodic box: the one workload of this file with a
# non-uniform density and a soft interaction (peak density 0.57, mean 0.019 at N = 4096).
struct GaussianPairPotential <: PathIntegralMonteCarlo.AbstractPairPotential
    V0::Float64
    σ::Float64
end
PathIntegralMonteCarlo.pair_potential(V::GaussianPairPotential, r::Float64) = V.V0 * exp(-r^2 / (2V.σ^2))

function gauss_trap(N::Integer; rmax::Float64 = 2.4)
    U = PairPotentialInteraction(GaussianPairPotential(2.0, 0.6); rmax, ngrid = 60, nangle = 16, nsquare = 8)
    return System(HarmonicTrap(0.05), U; N, M = 24, β = 0.3, cell = Box(Periodic(60.0); dim = 3), λ = 0.5, seed = 1234)
end

function build(workload::AbstractString, N::Integer; rmax::Float64 = 5.0, cutoff = CutoffMode.ShiftedForce)
    if workload == "contact"
        U = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
        return System(NoPotential(), U; N, M = 20, β = 2.0, cell = Box(Periodic(2.0 * sqrt(N)); dim = 2), seed = 1234)
    elseif workload == "helium"
        U = PairPotentialInteraction(AzizPotential(); rmax, ngrid = 60, nangle = 16, nsquare = 8, cutoff)
        L = cbrt(N / 0.02198)
        return System(NoPotential(), U; N, M = 64, β = BETA_HE, cell = Box(Periodic(L); dim = 3), λ = 6.0596, seed = 1234)
    elseif workload == "gauss_trap"
        return gauss_trap(N)
    end
    throw(ArgumentError("workload must be contact, helium or gauss_trap, got $workload"))
end

sweep_steps(s) = round(Int, nparticles(s) * (1 + 2 * max(1.0, nslices(s) / 2)))

emit(workload, N, key, value) = (println("result\t", workload, "\t", N, "\t", key, "\t", value); flush(stdout))

median(x) = (y = sort(x); n = length(y); isodd(n) ? y[(n + 1) ÷ 2] : (y[n ÷ 2] + y[n ÷ 2 + 1]) / 2)

timed(f) = (t = time_ns(); f(); (time_ns() - t) / 1.0e9)
