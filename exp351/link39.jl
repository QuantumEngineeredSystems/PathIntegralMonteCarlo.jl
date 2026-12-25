include(joinpath(@__DIR__, "cases1d.jl"))
using Random
const P = PathIntegralMonteCarlo
import PathIntegralMonteCarlo: pair_action
c = build_case("hc2"); U = c.U; τ, λ = c.β / c.M, c.λ
rng = Xoshiro(1)
a = 0.4; R = 1.6
# link data from the dump (α = 1, dir = +1): ρ_j, ρ_j+1 as (x, y) vectors, relative coordinate of p w.r.t. q
links = Dict(1 => ([-0.796, -0.088], [-1.5285, -0.4049]), 4 => ([-1.6047, 0.2807], [-0.796, -0.088]), 2 => ([-1.5285, -0.4049], [-1.78, -0.1831]))
function exact_V(ρ0, ρ1, svals; npts = 200000)
    dd = sum(abs2, ρ1 .- ρ0)
    E(t) = -pair_action(U, (ρ0[1] + t)^2 + ρ0[2]^2, (ρ1[1] + t)^2 + ρ1[2]^2, dd, τ, λ)
    grid = range(0.0, maximum(svals); length = npts + 1)
    out = zeros(length(svals)); acc = 0.0; k = 1; prev = E(0.0)
    for i in 1:npts
        e = E(grid[i + 1]); d = e - prev; prev = e
        (isinf(d) || isnan(d)) ? (acc = Inf) : (d > 0 && (acc += d))
        while k <= length(svals) && svals[k] <= grid[i + 1] + 1e-12
            out[k] = acc; k += 1
        end
    end
    return out
end
function sample_link(ρ0, ρ1, smax, n)
    x0, x1 = ρ0[1], ρ1[1]; r0, r1 = ρ0[2]^2, ρ1[2]^2
    dd = sum(abs2, ρ1 .- ρ0)
    ev = Float64[]
    for _ in 1:n
        s_best = smax
        # core events (as in tabulated_propagator_event_distance)
        sc0 = r0 < a^2 ? -sqrt(a^2 - r0) - x0 : Inf
        sc1 = r1 < a^2 ? -sqrt(a^2 - r1) - x1 : Inf
        s_core = min(sc0 >= 0 ? sc0 : Inf, sc1 >= 0 ? sc1 : Inf)
        s_enter, s_exit, sc = P.active_link_interval(x0, x1, r0, r1, a, R, s_best)
        if sc < s_best; s_exit = min(s_exit, sc); end
        sev = Inf
        if s_enter < s_exit
            entered = s_enter > 0.0
            exits = s_exit < s_best && s_exit < sc
            sev = P.propagator_interval_event(U, r0, r1, x0 + s_enter, x1 + s_enter, dd, s_enter, s_exit, 1.0, rng, entered, exits)
        end
        push!(ev, min(sev, sc, s_best))
    end
    return ev
end
svals = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
for (j, (ρ0, ρ1)) in sort(collect(links))
    V = exact_V(ρ0, ρ1, svals)
    ev = sample_link(ρ0, ρ1, 0.45, 200000)
    println("link ", j, "  exact S ", round.(exp.(-V), digits = 4), "\n        samp  S ", round.([count(>=(s), ev) / length(ev) for s in svals], digits = 4))
end
