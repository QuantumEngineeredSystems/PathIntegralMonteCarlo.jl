# The adapted tempering schedule against a model whose swap statistics are known exactly: one particle in a
# one-dimensional trap with M = 3 beads is a Gaussian, so the rejection rate of every pair, the barrier and the DEO
# round trip rate are one-dimensional integrals (test/helpers/gaussian_ladder.jl, docs/derivations.md §21). Equal
# rejection rates after the adaptation, the measured rates and barrier against the exact ones, and round trips
# against the DEO prediction. The interface is in adaptive_tempering_api.jl, the device ladder in
# adaptive_tempering_batch.jl.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants, predicted_round_trip_rate
include(joinpath(@__DIR__, "..", "helpers", "gaussian_ladder.jl"))

const STIFFNESS = StiffnessLadder(3.0)
const STIFFNESS_ENDS = [0.05, 0.2, 0.8, 3.2, 12.8, 51.2]    # geometric: unequal rejection rates (0.41 to 0.68)

function adapted_stiffness_ladder(seed; adapt = 5, measure_steps = 400_000, executor = SerialEx())
    build(x, s) = gaussian_system(STIFFNESS, x, s)
    t = Tempering(build, canonical_moves(build(1.0, Int128(1))), STIFFNESS_ENDS; seed)
    thermalise!(t; steps = 200_000, swap_every = 100, executor, adapt)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    measure!(t, obs; steps = measure_steps, swap_every = 100, every = 10, executor)
    return t
end

# Eight independent adaptations of the same hand-set geometric ladder. A rejection rate is the mean of an
# acceptance probability over about 2500 attempts of a slowly varying state, and a run scatters by about 0.012
# around the exact rate of its own ladder; the bounds below are several times that (40 runs of this test's
# ladder gave: spread of exact rates 0.06 ± 0.03, rate error up to 0.026, barrier error up to 0.055, round trip
# ratio 0.99 ± 0.03 per run).
@testset "the adaptation equalises the rejection rates, and the barrier and round trips follow" begin
    ladders = [adapted_stiffness_ladder(seed) for seed in 21:28]
    initial = exact_rejection_rates(STIFFNESS, STIFFNESS_ENDS)
    @test maximum(initial) - minimum(initial) > 0.25                                    # the hand-set ladder is unequal
    spreads = Float64[]
    observed, predicted = 0.0, 0.0
    for t in ladders
        x = ladder_points(t)
        @test x[[1, end]] == [STIFFNESS_ENDS[1], STIFFNESS_ENDS[end]] && issorted(x)
        exact = exact_rejection_rates(STIFFNESS, x)
        @test maximum(exact) - minimum(exact) < 0.20                                     # equal up to the noise of the adaptation (mean 0.06, sd 0.03)
        push!(spreads, maximum(exact) - minimum(exact))
        @test all(abs.(rejection_rates(t) .- exact) .< 0.06)                             # measured against exact rates
        @test abs(communication_barrier(t) - sum(exact)) < 0.15
        @test abs(predicted_round_trip_rate(t) - deo_rate(exact)) < 0.01
        observed += round_trip_rate(t)
        predicted += deo_rate(exact)
    end
    @test sum(spreads) / length(spreads) < 0.10                                          # against 0.27 before
    # exact barrier of the model, ∫ λ dk over the end points, against the sum over a 6-rung ladder of exact rates
    Λ = global_barrier(STIFFNESS, STIFFNESS_ENDS[1], STIFFNESS_ENDS[end])
    mean_barrier = sum(t -> sum(exact_rejection_rates(STIFFNESS, ladder_points(t))), ladders) / length(ladders)
    # r(x, x + δ) = λ(x) δ + o(δ), so Σ r_i tends to Λ as the rungs multiply; at 6 rungs the exact sums average within 20 %
    @test abs(mean_barrier / Λ - 1) < 0.20
    # round trips against the DEO prediction of the exact rates: the exploration decorrelates between swap rounds
    @test abs(observed / predicted - 1) < 0.10
end
