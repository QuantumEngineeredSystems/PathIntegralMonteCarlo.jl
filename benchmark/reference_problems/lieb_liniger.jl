# Reference problem: the Lieb-Liniger gas on a ring (1D bosons, H = -λ Σ ∂² + g Σ δ), whose
# canonical energy at inverse temperature β is exact from the Bethe ansatz (`ring_gas` in
# test/helpers/lieb_liniger_bethe.jl, docs/architecture/decisions/0125-reference-problems.md).
#
# One case is one chain of `LiebLinigerInteraction(g)` with `worm_moves` (`moves=canonical`
# for `canonical_moves`, which cannot change the winding number of a ring in one dimension
# with a repulsive core, from N = 3 on, ADR 0125) and `CentroidVirialEnergy`, at density ρ = N/L = 1 and λ = 1/2, so that γ = g/(2λρ) = g. The
# pair-product action is exact for N = 2 and has a three-body error of order τ² for N > 2, so
# a case of N > 2 is run at a ladder of M and `mode=summary` fits E(τ) = E∞ + a τ² to it.
#
# Output, one TSV line per case:
#   N γ g L β M steps seed energy error n_eff exact ground pull moves w2 w2_error w2_exact
# with `exact` the canonical energy at β, `ground` the ground-state energy of the ring,
# pull = (energy - exact)/error, and ⟨W²⟩ of the winding number with its error and, in
# `mode=winding` only, its exact value from the twisted Bethe equations (NaN otherwise). `mode=summary file=...` reads such lines, pools the chains of
# one (N, γ, β, M), and prints the pull of each M and the fit over the ladder.
#
# Usage (from the repository root, with the test environment for the standard libraries):
#   julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=table
#   julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=table case=9 seed=9 steps=64000000 out=table.tsv
#   julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=trotter case=3 seed=1 steps=64000000 moves=canonical out=trotter.tsv
#   julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=winding case=3 moves=canonical out=winding.tsv
#   julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=single N=4 gamma=1 beta=2 M=32 steps=4000000 seed=1
#   julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=summary file=table.tsv
#   julia --project=test benchmark/reference_problems/lieb_liniger.jl mode=exact
# `case=k` runs the k-th entry of the list of `mode`, so that an array job runs one each, and
# `steps=` overrides the measured steps; a tenth of them thermalises first.
using PathIntegralMonteCarlo
using LinearAlgebra: qr
include(joinpath(@__DIR__, "..", "..", "test", "helpers", "lieb_liniger_bethe.jl"))

const DENSITY, KINETIC = 1.0, 0.5

# (N, γ, β, M, steps), β = 2. N = 2 is exact at any M, and M = 32 (τ = 1/16) is the largest
# step at which its box L = 2 = 8√(2λτ) is admitted. For N > 2 the ladder is M = 32, 64, 128.
const TABLE = [
    (N, γ, 2.0, M, N == 2 ? 8_000_000 : N == 4 ? 64_000_000 : 128_000_000) for N in (2, 4, 8) for γ in (0.1, 1.0, 10.0, 100.0) for M in (N == 2 ? (32,) : (32, 64, 128))
]

# The winding sectors: N = 3 to 8 at γ = 100, M = 32, with both move sets (`moves=canonical`
# stays in W = 0, ADR 0125). The exact ⟨W²⟩ and sector energies come from `ring_gas_sectors`.
const WINDING = [(N, 100.0, 2.0, 32, 2_000_000) for N in (3, 4, 6, 8)]

# The τ ladder of the strongest three-body effect measured, N = 4, γ = 10, β = 2.
const TROTTER = [(4, 10.0, 2.0, M, 8_000_000) for M in (8, 12, 16, 24, 32, 48, 64)]

function run_case(N, γ, β, M, steps, seed, worm::Bool, sectors::Bool)
    L = N / DENSITY
    g = γ * 2KINETIC * DENSITY
    s = System(NoPotential(), LiebLinigerInteraction(g); N, M, β, cell = Box(Periodic(L); dim = 1), λ = KINETIC, seed)
    moves = worm ? worm_moves(s) : canonical_moves(s)
    E, W = CentroidVirialEnergy(s), WindingNumber(s)
    thermalise!(s, moves; steps = steps ÷ 10)
    measure!(s, moves, (E, W); steps)
    e, w = estimate(E), estimate(W)
    ref = ring_gas(N, β, L, g; λ = KINETIC)
    return (;
        N, γ, g, L, β, M, steps, seed, worm, energy = e.mean, error = e.error, n_eff = e.effective_samples,
        exact = ref.energy, ground = ref.ground, w2 = w.mean, w2_error = w.error, w2_exact = sectors ? ring_gas_sectors(N, β, L, g; λ = KINETIC).w2 : NaN, pull = (e.mean - ref.energy) / e.error,
    )
end

format(r) = join((r.N, r.γ, r.g, r.L, r.β, r.M, r.steps, r.seed, round(r.energy; digits = 6), round(r.error; sigdigits = 3), round(Int, r.n_eff), round(r.exact; digits = 8), round(r.ground; digits = 8), round(r.pull; digits = 2), r.worm ? "worm" : "canonical", round(r.w2; digits = 5), round(r.w2_error; sigdigits = 3), round(r.w2_exact; digits = 5)), '\t')

# Inverse-variance pool of the chains of one (N, γ, β, M), then the least-squares fit of
# E = E∞ + a τ² over the ladder, with its χ² and the pull of E∞ against the exact value.
function summarise(file)
    rows = [split(l, '\t') for l in eachline(file) if !isempty(l) && !startswith(l, '#')]
    pooled = Dict{NTuple{4, Float64}, Vector{NTuple{3, Float64}}}()
    for r in rows
        N, γ, β, M, E, err, exact = parse.(Float64, r[[1, 2, 5, 6, 9, 10, 12]])
        push!(get!(pooled, (N, γ, β, M), NTuple{3, Float64}[]), (E, err, exact))
    end
    for (N, γ, β) in sort!(unique([k[1:3] for k in keys(pooled)]))
        Ms = sort!([k[4] for k in keys(pooled) if k[1:3] == (N, γ, β)])
        τs, Es, errs, exact = Float64[], Float64[], Float64[], 0.0
        for M in Ms
            chains = pooled[(N, γ, β, M)]
            w = [1 / c[2]^2 for c in chains]
            push!(Es, sum(w .* first.(chains)) / sum(w))
            push!(errs, 1 / sqrt(sum(w)))
            push!(τs, β / M)
            exact = chains[1][3]
            println("N=$(Int(N)) γ=$γ β=$β M=$(Int(M)): E = $(round(Es[end]; digits = 5)) ± $(round(errs[end]; sigdigits = 2)), exact $(round(exact; digits = 5)), pull $(round((Es[end] - exact) / errs[end]; digits = 2))")
        end
        length(Ms) >= 3 || continue
        A = [ones(length(τs)) τs .^ 2] ./ errs
        F = qr(A)
        c = F \ (Es ./ errs)
        cov = inv(A' * A)
        χ² = sum(abs2, (A * c) .- Es ./ errs)
        println("  fit E∞ + a τ²: E∞ = $(round(c[1]; digits = 5)) ± $(round(sqrt(cov[1, 1]); sigdigits = 2)) (pull $(round((c[1] - exact) / sqrt(cov[1, 1]); digits = 2))), a = $(round(c[2]; digits = 3)), χ²/dof = $(round(χ²; digits = 2))/$(length(τs) - 2)")
    end
    return nothing
end

# The exact values of the table, no chains: N γ β ground gap exact states, `gap` the first excitation.
function print_exact()
    println("# N\tgamma\tbeta\tground\tgap\texact\tstates")
    for (N, γ, β) in unique((N, γ, β) for (N, γ, β, _, _) in TABLE)
        r = ring_gas(N, β, N / DENSITY, γ * 2KINETIC * DENSITY; λ = KINETIC)
        println(join((N, γ, β, round(r.ground; digits = 8), round(r.gap; digits = 6), round(r.energy; digits = 8), r.states), '\t'))
    end
    return nothing
end

function main(args)
    kv = Dict(first(p) => last(p) for p in split.(args, '='; limit = 2))
    mode = get(kv, "mode", "table")
    mode == "exact" && return print_exact()
    mode == "summary" && return summarise(kv["file"])
    list = mode == "table" ? TABLE : mode == "trotter" ? TROTTER : mode == "winding" ? WINDING :
        mode == "single" ? [(parse(Int, kv["N"]), parse(Float64, kv["gamma"]), parse(Float64, kv["beta"]), parse(Int, kv["M"]), 4_000_000)] :
        throw(ArgumentError("mode must be table, trotter, winding, single, summary or exact, got $mode"))
    picked = haskey(kv, "case") ? [parse(Int, kv["case"])] : eachindex(list)
    for k in picked
        N, γ, β, M, steps = list[k]
        steps = parse(Int, get(kv, "steps", string(steps)))
        seed = parse(Int, get(kv, "seed", string(k)))
        line = format(run_case(N, γ, β, M, steps, seed, get(kv, "moves", "worm") == "worm", mode == "winding"))
        println(line)
        out = get(kv, "out", "")
        isempty(out) || open(io -> println(io, line), out, "a")
    end
    return nothing
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    main(ARGS)
end
