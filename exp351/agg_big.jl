# usage: julia agg_big.jl ref.log cfg1.log cfg2.log ...
using Statistics
function load(f)
    rows = [parse.(Float64, split(l)[3:end]) for l in readlines(f) if startswith(l, "seed")]
    return reduce(hcat, rows)'
end
logs = Dict(f => load(f) for f in ARGS)
function stat(D, col)
    x = D[:, col]; return mean(x), std(x) / sqrt(length(x))
end
ref = load(ARGS[1])
names = ("E", "R")
for (o, off) in ((1, 0), (2, 8))
    println("== ", names[o])
    μr, sr = stat(ref, off + 1)
    for f in ARGS
        D = logs[f]; μ, s = stat(D, off + 1)
        z = f == ARGS[1] ? NaN : (μ - μr) / hypot(s, sr)
        sc = std(D[:, off + 1])
        rms(c) = sqrt(mean(D[:, off + c] .^ 2))
        println(rpad(basename(f), 18), " seeds=", size(D, 1), " mean=", round(μ, sigdigits = 8), " ±", round(s, sigdigits = 3), "  diff vs ref z=", round(z, digits = 2),
            "  | err/scatter: pkg ", round(rms(2) / sc, digits = 2), " naive ", round(rms(4) / sc, digits = 2), " ownmax ", round(rms(5) / sc, digits = 2),
            " lvl8 ", round(rms(6) / sc, digits = 2), " sokal ", round(rms(7) / sc, digits = 2), "  | tau_int ", round(mean(D[:, off + 8]), digits = 1), " n_eff ", round(mean(D[:, off + 3]), digits = 0))
    end
end
