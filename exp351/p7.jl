include(joinpath(@__DIR__, "cases1d.jl"))
spec, L, λ, β, M = SPECS["aziz"]
U = prepare_interaction(spec, 1, β / M, λ)
Δ = 3.0 / 12
for n in (1600, 3200, 6400)
    rf = relative_ref(U, L, λ, β, M; n)
    vals = map(10:12) do i
        v = [rf.density[k] for (k, x) in enumerate(rf.ρ) if (i - 1) * Δ <= abs(ring_sep(x, L)) < i * Δ]
        L * sum(v) / length(v)
    end
    println(n, " ", vals, " r2=", rf.r2, " E=", rf.energy)
end
