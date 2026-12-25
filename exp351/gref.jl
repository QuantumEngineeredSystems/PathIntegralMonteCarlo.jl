include(joinpath(@__DIR__, "cases1d.jl"))
for case in ARGS
    c = build_case(case)
    open(joinpath(@__DIR__, "gref_$case.txt"), "w") do io
        println(io, join(exact_gbins(c), " "))
    end
end
