# The original #351 system (rev9/ec_stat.jl) with raw series: per seed the package error and blocking analyses of
# the same series. usage: julia -t T ec_big.jl config nseeds therm steps seed0 [ecl] [every]
using PathIntegralMonteCarlo, Printf, Statistics
using PathIntegralMonteCarlo: CellPath, prepare_interaction
config = ARGS[1]                 # ref | Scan0 | Auto0 | Cells0 | Scan3 ...
nseeds, therm, steps, seed0 = parse.(Int, ARGS[2:5])
ecl = length(ARGS) >= 6 ? parse(Float64, ARGS[6]) : 2.25
every = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 10

const Uec = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8), 2, 2.0 / 8, 0.5)
make(seed; kw...) = System(NoPotential(), Uec; dim = 2, N = 24, M = 8, β = 2.0, L = 7.5, seed, cache_pairs = false, kw...)

# error of the mean of a series by blocking: pairs of neighbours are averaged level by level
function blocking(x)
    errs = Float64[]; counts = Int[]
    y = copy(x)
    while length(y) >= 4
        push!(errs, sqrt(var(y) / length(y))); push!(counts, length(y))
        n2 = length(y) ÷ 2
        y = [(y[2i - 1] + y[2i]) / 2 for i in 1:n2]
    end
    return errs, counts
end
# Sokal windowed integrated autocorrelation time (c = 6) by FFT-free direct sum up to the window
function tau_int(x; c = 6.0, maxlag = 20000)
    n = length(x); μ = mean(x); d = x .- μ; v = sum(abs2, d) / n
    τ = 0.5
    for t in 1:min(maxlag, n - 1)
        τ += sum(@view(d[1:(n - t)]) .* @view(d[(1 + t):n])) / (n - t) / v
        t >= c * τ && break
    end
    return τ
end

function run_one(seed)
    if config == "ref"
        s = make(seed)
        m = (Displace(0.8; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
    else
        path = getfield(CellPath, Symbol(config[1:(end - 1)]))
        slots = parse(Int, config[end:end])
        s = make(seed; cell_slots = slots, cell_path = path)
        m = (EventChainDisplace(ecl; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
    end
    thermalise!(s, m; steps = therm)
    E, R = ThermodynamicEnergy(s), PairDistance(s)
    ns = steps ÷ every
    xe = zeros(ns); xr = zeros(ns)
    measure!(s, m, (E, R); steps = 2every, every)     # two samples
    Se, Sr = 2 * estimate(E).mean, 2 * estimate(R).mean
    for k in 3:ns
        measure!(s, m, (E, R); steps = every, every)
        Se2, Sr2 = k * estimate(E).mean, k * estimate(R).mean
        xe[k] = Se2 - Se; xr[k] = Sr2 - Sr
        Se, Sr = Se2, Sr2
    end
    pe, pr = estimate(E), estimate(R)
    out = Float64[]
    for (x, p) in ((xe[3:end], pe), (xr[3:end], pr))
        errs, counts = blocking(x)
        pkg_like = maximum(errs[i] for i in eachindex(errs) if counts[i] >= 32; init = errs[1])
        τ = tau_int(x)
        append!(out, (mean(x), p.error, p.effective_samples, errs[1], pkg_like, errs[min(length(errs), 8)], sqrt(2τ * var(x) / length(x)), τ))
    end
    return out
end

seeds = seed0 .+ (1:nseeds) .+ (config == "ref" ? 0 : 100_000)
res = Vector{Vector{Float64}}(undef, nseeds)
t0 = time()
Threads.@threads for i in 1:nseeds
    res[i] = run_one(seeds[i])
end
# columns per observable: mean, pkg error, pkg n_eff, naive error, own blocking max (levels with ≥ 32 blocks), own blocking at level 8, Sokal error, τ_int
println("# config=$config ecl=$ecl every=$every steps=$steps")
for (i, r) in enumerate(res)
    println("seed ", seeds[i], " ", join(r, " "))
end
println("# time ", time() - t0)
