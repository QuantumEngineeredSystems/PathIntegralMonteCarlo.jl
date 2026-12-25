include(joinpath(@__DIR__, "cases1d.jl"))
function main(name, n)
    c = build_case(name)
    a = 0.4
    s = c.mk(3)
    moves = (EventChainDisplace(2.0; weight = 10.0), Reshape(3; weight = 1.0))
    thermalise!(s, moves; steps = 20000)
    R = PairDistance(s)
    inside = 0; nearcore = 0; tot = 0; minr = Inf
    for it in 1:n
        measure!(s, moves, (R,); steps = 10, every = 10)
        X = positions(s)
        for j in 1:c.M
            d = X[:, j, 1] .- X[:, j, 2]; d .-= c.L .* round.(d ./ c.L)
            r = sqrt(sum(abs2, d))
            tot += 1
            r < a && (inside += 1)
            abs(r - a) < 1e-9 && (nearcore += 1)
            minr = min(minr, r)
        end
    end
    println(name, " beads ", tot, "  inside core (r<a): ", inside, "  within 1e-9 of a: ", nearcore, "  min r - a = ", minr - a)
end
main(ARGS[1], parse(Int, ARGS[2]))
