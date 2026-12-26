# The adapted schedule of the host ladder and of the device ladder (`TemperingBatch` on the host loop) on the
# Gaussian model of test/helpers/gaussian_ladder.jl, a ladder in β: both reach a ladder of equal exact rejection
# rates, agree with each other, and make round trips at the DEO rate of their own rates.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: check_invariants, nchains, chain, predicted_round_trip_rate
include(joinpath(@__DIR__, "..", "helpers", "gaussian_ladder.jl"))

@testset "a ladder in β is adapted by the host and the device ladder to the same exact ladder" begin
    BETA = BetaLadder(1.0)
    ends = [0.3, 0.33, 0.4, 0.6, 2.0, 9.6]      # rejection rates 0.06 to 0.62
    build(x, s) = gaussian_system(BETA, x, s)
    moves = (Displace(1.0), Reshape(2))
    t = Tempering(build, moves, ends; seed = 3)
    thermalise!(t; steps = 200_000, swap_every = 100, executor = SerialEx(), adapt = 5)
    tb = TemperingBatch(build(1.0, Int128(1)), moves, ends; ladders = 16)
    thermalise!(tb; steps = 100_000, swap_every = 100, adapt = 5)
    obs = [(ThermodynamicEnergy(t[i]),) for i in eachindex(t)]
    measure!(t, obs; steps = 200_000, swap_every = 100, every = 10, executor = SerialEx())
    measure!(tb, [(ThermodynamicEnergy(build(1.0, Int128(1))),) for _ in 1:6]; steps = 100_000, every = 10, swap_every = 100)

    initial = exact_rejection_rates(BETA, ends)
    @test maximum(initial) - minimum(initial) > 0.4
    for x in (ladder_points(t), ladder_points(tb))
        @test x[[1, end]] == [ends[1], ends[end]] && issorted(x)
        exact = exact_rejection_rates(BETA, x)
        @test maximum(exact) - minimum(exact) < 0.20
    end
    @test all(abs.(log.(ladder_points(t)) .- log.(ladder_points(tb))) .< 0.35)                       # the two ladders agree
    @test abs(communication_barrier(t) - communication_barrier(tb)) < 0.15
    for ladder_ in (t, tb)
        @test abs(round_trip_rate(ladder_) / predicted_round_trip_rate(ladder_) - 1) < 0.15
        @test sum(replica_round_trips(ladder_)) == round_trips(ladder_)
    end
    @test_throws ArgumentError thermalise!(tb; steps = 100_000, swap_every = 100, adapt = 5)   # frozen by measure!
    for c in 1:nchains(tb)
        @test check_invariants(chain(tb, c))
    end
end
