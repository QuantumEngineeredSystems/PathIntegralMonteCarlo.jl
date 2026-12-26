# Workloads and helpers shared by benchmark/large_n.jl and benchmark/large_n_profile.jl.
using PathIntegralMonteCarlo

const BETA_HE = 1 / 2.17

function build(workload::AbstractString, N::Integer; rmax::Float64 = 5.0, cutoff = CutoffMode.ShiftedForce)
    if workload == "contact"
        U = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
        return System(NoPotential(), U; N, M = 20, β = 2.0, L = 2.0 * sqrt(N), seed = 1234)
    elseif workload == "helium"
        U = PairPotentialInteraction(AzizPotential(); rmax, ngrid = 60, nangle = 16, nsquare = 8, cutoff)
        L = cbrt(N / 0.02198)
        return System(NoPotential(), U; N, M = 64, β = BETA_HE, L, dim = 3, λ = 6.0596, seed = 1234)
    end
    throw(ArgumentError("workload must be contact or helium, got $workload"))
end

sweep_steps(s) = round(Int, nparticles(s) * (1 + 2 * max(1.0, nslices(s) / 2)))

emit(workload, N, key, value) = (println("result\t", workload, "\t", N, "\t", key, "\t", value); flush(stdout))

median(x) = (y = sort(x); n = length(y); isodd(n) ? y[(n + 1) ÷ 2] : (y[n ÷ 2] + y[n ÷ 2 + 1]) / 2)

timed(f) = (t = time_ns(); f(); (time_ns() - t) / 1.0e9)
