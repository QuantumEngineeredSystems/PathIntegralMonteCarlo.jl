using Statistics
f = ARGS[1]
lines = readlines(f)
gex = parse.(Float64, split(first(filter(l -> startswith(l, "# gexact"), lines)))[3:end])
D = reduce(hcat, [parse.(Float64, split(l)[3:end]) for l in lines if startswith(l, "seed")])'
for b in eachindex(gex)
    col = D[:, 4 + b]
    println(b, "  exact=", round(gex[b], sigdigits = 5), "  mean=", round(mean(col), sigdigits = 5), "  ±", round(std(col) / sqrt(length(col)), sigdigits = 2))
end
