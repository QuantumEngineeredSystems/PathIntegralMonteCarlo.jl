# Direct test of the event-distance sampler: for a fixed configuration the first-event distance of
# pair_event_distance must have the survival S(s) = exp(-Σ_j V_j(s)), V_j the positive variation of
# E_j(s) = -pair_action along the ray (jumps included). usage: julia rates.jl case nsnap ndraw
include(joinpath(@__DIR__, "cases1d.jl"))
using Random
const P = PathIntegralMonteCarlo
import PathIntegralMonteCarlo: pair_action, min_image

function exact_survival(s, U, α, dir, svals; npts = 40000)
    M, L, τ, λ, dim = s.M, s.L, s.τ, s.λ, s.dim
    X = positions(s)
    perm = P.successor
    V = zeros(length(svals))              # Σ_j positive variation up to svals[k]
    smax = svals[end]
    grid = range(0.0, smax; length = npts + 1)
    for j in 1:M
        p′, j′ = perm(s, 1, j); q′, _ = perm(s, 2, j)
        # relative link displacement (invariant under the shift of p's cycle)
        D = [min_image(X[d, j′, p′] - X[d, j, 1], L) - min_image(X[d, j′, q′] - X[d, j, 2], L) for d in 1:dim]
        dd = sum(abs2, D)
        function E(t)
            a = [X[d, j, 1] - X[d, j, 2] + (d == α ? dir * t : 0.0) for d in 1:dim]
            b = [X[d, j′, p′] - X[d, j′, q′] + (d == α ? dir * t : 0.0) for d in 1:dim]
            rr = sum(min_image(a[d], L)^2 for d in 1:dim); rr′ = sum(min_image(b[d], L)^2 for d in 1:dim)
            return -pair_action(U, rr, rr′, dd, τ, λ)
        end
        Ev = [E(t) for t in grid]
        acc = 0.0; k = 1
        for i in 1:npts
            d = Ev[i + 1] - Ev[i]
            if isnan(d) || isinf(d)       # entering/leaving the hard core: infinite
                acc = Inf
            elseif d > 0
                acc += d
            end
            while k <= length(svals) && svals[k] <= grid[i + 1] + 1e-12
                V[k] += acc; k += 1
            end
        end
        while k <= length(svals); V[k] += acc; k += 1; end
    end
    return exp.(-V)
end

const DUMP = parse(Int, get(ENV, "DUMP", "0"))
using LinearAlgebra
function main(name, nsnap, ndraw)
    c = build_case(name)
    s = c.mk(11)
    mv = (Displace(0.8; weight = 10.0), Reshape(3; weight = 1.0))
    thermalise!(s, mv; steps = 20000)
    smax = 2.0
    svals = [0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0]
    ctx = P.ec_context(s.interaction)
    rng = s.rng
    tz = Float64[]
    worst = (0.0, 0)
    for snap in 1:nsnap
        S = ones(length(svals)); α = 1; dir = 1.0
        while true
            measure!(s, mv, (); steps = 40, every = 40)
            best = ones(length(svals))
            α, dir = 1, 1.0
            for a in 1:s.dim, d in (-1.0, 1.0)
                Sa = exact_survival(s, s.interaction, a, d, svals; npts = 4000)
                if Sa[end] < best[end]
                    best = Sa; α, dir = a, d
                end
            end
            # an informative ray: the event probability within smax is between 0.05 and 0.95 (or the hard core is reached)
            best[end] < 0.9 && break
        end
        S = exact_survival(s, s.interaction, α, dir, svals)
        if snap == DUMP
            X = positions(s)
            println("DUMP snap ", snap, " α=", α, " dir=", dir)
            println("R = ", repr(copy(s.r[:, :, 1:2])))
            println("perm ", s.next[1:2])
            for j in 1:s.M
                j′ = j == s.M ? 1 : j + 1
                a0 = [min_image(X[d, j, 1] - X[d, j, 2], s.L) for d in 1:s.dim]; a1 = [min_image(X[d, j′, 1] - X[d, j′, 2], s.L) for d in 1:s.dim]
                println("  link ", j, " ρ_j=", round.(a0, digits = 4), " |ρ_j|=", round(norm(a0), digits = 4), "  ρ_j+1=", round.(a1, digits = 4), " |ρ_j+1|=", round(norm(a1), digits = 4))
            end
        end
        cnt = zeros(Int, length(svals))
        for _ in 1:ndraw
            ev = P.pair_event_distance(s.interaction, s, 1, 2, α, dir, smax, rng, 1.0, ctx)
            for (k, sv) in enumerate(svals)
                ev >= sv && (cnt[k] += 1)           # survived beyond sv
            end
        end
        for k in eachindex(svals)
            pe = S[k]; σ = sqrt(max(pe * (1 - pe), 1e-12) / ndraw)
            z = (cnt[k] / ndraw - pe) / σ
            (pe > 1e-4 && pe < 1 - 1e-4) && push!(tz, z)
            abs(z) > abs(worst[1]) && (worst = (z, snap))
        end
        if snap <= 3 || abs(maximum(abs, tz[max(1, end - length(svals) + 1):end])) > 4
            println("snap ", snap, " α=", α, " dir=", dir, "  S exact ", round.(S, digits = 4), "\n          S samp  ", round.(cnt ./ ndraw, digits = 4))
        end
    end
    println(name, ": ", length(tz), " comparisons, mean z = ", round(sum(tz) / length(tz), digits = 2), ", rms z = ", round(sqrt(sum(abs2, tz) / length(tz)), digits = 2), ", worst z = ", round(worst[1], digits = 1), " at snap ", worst[2])
end
main(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]))
