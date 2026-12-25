using Statistics
f = ARGS[1]; case = ARGS[2]
lines = readlines(f)
g = filter(l -> startswith(l, "# gexact"), lines)
gex = parse.(Float64, split(g[1])[3:end])
rf = joinpath(@__DIR__, "ref2d_$case.ref")
isfile(rf) && (gex = parse.(Float64, split(readlines(rf)[2])))
D = reduce(hcat, [parse.(Float64, split(l)[3:end]) for l in lines if startswith(l, "seed")])'
for b in eachindex(gex)
    col = D[:, 4 + b]
    gex[b] < 1e-3 && continue
    println(b, "  exact=", round(gex[b], sigdigits = 5), "  mean=", round(mean(col), sigdigits = 5), " ±", round(std(col) / sqrt(length(col)), sigdigits = 2), "  rel=", round((mean(col) - gex[b]) / gex[b], sigdigits = 2), " pull=", round((mean(col) - gex[b]) / (std(col) / sqrt(length(col))), digits = 1))
end
