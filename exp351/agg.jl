# usage: julia agg.jl log1 [log2 ...]  -> pulls per quantity from seed scatter
using Statistics
for f in filter(isfile, ARGS)
    lines = readlines(f)
    hdr = filter(l -> startswith(l, "# case"), lines)
    isempty(hdr) && continue
    g = filter(l -> startswith(l, "# gexact"), lines)
    gex = parse.(Float64, split(g[1])[3:end])
    cname = match(r"case=(\S+)", hdr[1])[1]
    gf = joinpath(@__DIR__, "gref_$cname.txt")
    (isfile(gf) && !(cname in ("contact2", "hc2", "aziz2"))) && (gex = parse.(Float64, split(readline(gf))))
    m = match(r"r2=(\S+) E=(\S+)", hdr[1])
    r2x, Ex = parse(Float64, m[1]), parse(Float64, m[2])
    if cname in ("contact2", "hc2", "aziz2")
        rl = readlines(joinpath(@__DIR__, "ref2d_$cname.ref"))
        r2x, Ex = parse.(Float64, split(rl[1])); gex = parse.(Float64, split(rl[2]))
    end
    rows = [parse.(Float64, split(l)[3:end]) for l in lines if startswith(l, "seed")]
    isempty(rows) && (println("# no seeds in ", f); continue)
    D = reduce(hcat, rows)'                  # seeds × quantities
    n = size(D, 1)
    println(hdr[1], "  seeds=$n")
    function show(name, col, ex)
        μ = mean(col); se = std(col) / sqrt(length(col))
        println("  ", rpad(name, 6), " mean=", round(μ, sigdigits = 7), " ±", round(se, sigdigits = 2), "  exact=", round(ex, sigdigits = 7), "  pull=", round((μ - ex) / se, digits = 2), "  rel.dev=", round((μ - ex) / ex, sigdigits = 2))
    end
    show("r2", D[:, 1], r2x)
    show("E", D[:, 3], Ex)
    # package error vs scatter
    println("  pkg err / scatter: r2 ", round(mean(D[:, 2]) / std(D[:, 1]), digits = 2), "  E ", round(mean(D[:, 4]) / std(D[:, 3]), digits = 2))
    gp = Float64[]
    for b in eachindex(gex)
        col = D[:, 4 + b]
        gex[b] < 1e-3 && continue
        push!(gp, (mean(col) - gex[b]) / (std(col) / sqrt(n)))
    end
    println("  g(r) bin pulls: ", join(round.(gp, digits = 1), " "), "   sum pull^2 = ", round(sum(abs2, gp), digits = 1), " (", length(gp), " bins, correlated)")
end
