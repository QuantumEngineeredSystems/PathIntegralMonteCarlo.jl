# independent check: Metropolis of the relative-coordinate ring polymer (2D, M beads) with the package pair_action
using PathIntegralMonteCarlo, Random, Statistics
import PathIntegralMonteCarlo: prepare_interaction, pair_action
L, λ, β, M = 8.0, 0.5, 1.0, 4
τ = β / M; D = 2λ
name = ARGS[1]
spec = name == "hc2" ? PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nangle = 16, nsquare = 8) : ContactInteraction(2.0; rmax = 0.8, ngrid = 24)
U = prepare_interaction(spec, 2, τ, λ)
minimg(x) = x - L * round(x / L)
function logw(ρ)
    s = 0.0
    for j in 1:M
        k = j == M ? 1 : j + 1
        a = ρ[j]; b = ρ[k]
        dx, dy = b[1] - a[1], b[2] - a[2]
        dd = dx^2 + dy^2                      # no images: L large vs link width
        s += -dd / (4D * τ)
        rr = minimg(a[1])^2 + minimg(a[2])^2; rr′ = minimg(b[1])^2 + minimg(b[2])^2
        u = pair_action(U, rr, rr′, dd, τ, λ)
        s += u
    end
    return s
end
function run(seed, nsteps)
    rng = Xoshiro(seed)
    ρ = [[0.5 + 0.1 * j, 0.5] for j in 1:M]
    lw = logw(ρ)
    nb, rm = 12, 3.0
    h = zeros(nb); r2s = 0.0; n = 0
    δ = 0.5
    for step in 1:nsteps
        j = rand(rng, 1:M)
        old = ρ[j]
        ρ[j] = [old[1] + δ * (2rand(rng) - 1), old[2] + δ * (2rand(rng) - 1)]
        lw2 = logw(ρ)
        if log(rand(rng)) < lw2 - lw
            lw = lw2
        else
            ρ[j] = old
        end
        if step % 4 == 0
            for b in 1:M
                x, y = minimg(ρ[b][1]), minimg(ρ[b][2])
                r = hypot(x, y)
                r2s += r^2; n += 1
                r < rm && (h[floor(Int, r / (rm / nb)) + 1] += 1)
            end
        end
    end
    return h, r2s / n, n
end
nth = Threads.nthreads()
res = Vector{Any}(undef, nth)
Threads.@threads for t in 1:nth
    res[t] = run(100 + t, parse(Int, ARGS[2]))
end
h = sum(r[1] for r in res); n = sum(r[3] for r in res)
shell(q) = π * ((q * 3.0 / 12)^2 - ((q - 1) * 3.0 / 12)^2)
println(name, " r2 = ", mean(r[2] for r in res), " ± ", std(r[2] for r in res) / sqrt(nth))
println(" g = ", round.([h[q] / n / shell(q) * L^2 for q in 1:12], digits = 4))
