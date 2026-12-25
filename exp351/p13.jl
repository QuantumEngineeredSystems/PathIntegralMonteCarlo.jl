include(joinpath(@__DIR__, "cases1d.jl"))
const P = PathIntegralMonteCarlo
c = build_case(ARGS[1])
s = c.mk(1)
moves = (EventChainDisplace(2.0; weight = 10.0), Reshape(3; weight = 1.0))
thermalise!(s, moves; steps = 20000)
measure!(s, moves, (PairDistance(s),); steps = parse(Int, ARGS[2]), every = 10)
println("thinning draws ", P.DIAG_TOTAL[], "  violations λ > M_local: ", P.DIAG_VIOL[], "  max ratio ", P.DIAG_MAXRATIO[])
