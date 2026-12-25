include(joinpath(@__DIR__, "ref2dp.jl"))
U = PrimitivePairInteraction(AzizPotential(); rmax = 5.0, cutoff = CutoffMode.ShiftedForce)
for n in (48, 64, 96, 128)
    t = @elapsed r = relative_ref_2dp(U, 10.5, 6.0596, 0.25, 4; n)
    println(n, " ", r, " ", t)
end
