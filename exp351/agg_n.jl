# usage: julia agg_n.jl ec.log disp.log  -> EC minus Displace per observable
using Statistics
load(f) = reduce(hcat, [parse.(Float64, split(l)[3:end]) for l in readlines(f) if startswith(l, "seed")])'
A, B = load(ARGS[1]), load(ARGS[2])
names = ["E", "errE", "r2", "errR", "W", "errW"]; nc = size(A, 2) - 6
println("seeds ", size(A, 1), " ", size(B, 1))
function cmp(name, a, b)
    μa, μb = mean(a), mean(b)
    sa, sb = std(a) / sqrt(length(a)), std(b) / sqrt(length(b))
    println(rpad(name, 6), " EC=", round(μa, sigdigits = 6), " ±", round(sa, sigdigits = 2), "  Disp=", round(μb, sigdigits = 6), " ±", round(sb, sigdigits = 2), "  diff=", round(μa - μb, sigdigits = 3), "  z=", round((μa - μb) / hypot(sa, sb), digits = 2), "  rel=", round((μa - μb) / μb, sigdigits = 2))
end
cmp("E", A[:, 1], B[:, 1]); cmp("r2", A[:, 3], B[:, 3]); cmp("W", A[:, 5], B[:, 5])
for c in 1:nc
    cmp("C$c", A[:, 6 + c], B[:, 6 + c])
end
println("pkg err / scatter  EC: E ", round(mean(A[:, 2]) / std(A[:, 1]), digits = 2), " r2 ", round(mean(A[:, 4]) / std(A[:, 3]), digits = 2), "  Disp: E ", round(mean(B[:, 2]) / std(B[:, 1]), digits = 2), " r2 ", round(mean(B[:, 4]) / std(B[:, 3]), digits = 2))
