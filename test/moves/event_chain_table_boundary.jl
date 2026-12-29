# The event chain at the jumps of a pair action that ends at its support: PairPotentialPropagator and
# ContactPropagator hold the action inside r ≤ rmax and 0 beyond, and `AzizPotential` with `CutoffMode.Hard`
# steps from τ V(rmax) to 0 at rmax. A link energy that jumps there is read as the limit from inside the
# support at both ends of the chord (docs/derivations.md §27); rounding of r⊥² + x² puts an end beyond rmax in
# about 9 % of the reads in 2D and in 0.01 to 1.5 % in 1D, where the read would return 0 and lose the jump.
#
# (i) First-event survival of `pair_event_distance` for a fixed configuration and a ray against the exact
# survival exp(-Σ_j V_j(s)), V_j the positive variation of the link energy E_j(s) on [0, s] with the jumps
# included, on a fine grid. Entry and exit, barrier and well, both ends in one chord, ranges beyond L/4, the
# thinning of a smooth table, harmonic links, the contact table and the hard-cut Aziz primitive action each
# have a case; every mismatch of order one in the budget of a jump shows as a z score of the sampled survival
# in the tens.
# (ii) One sampled case: an attractive well in 2D against the exact finite-M mean square separation from the
# angular-momentum decomposition of the transfer operator (test/helpers/partial_waves.jl).
using PathIntegralMonteCarlo, Test, Random
import PathIntegralMonteCarlo: pair_action, bead_term, prepare_interaction, pair_event_distance, link_geometry, thinning_step, thinning_rate, interaction_range, core_radius
include(joinpath(@__DIR__, "..", "helpers", "calibration.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))
include(joinpath(@__DIR__, "..", "helpers", "partial_waves.jl"))

struct SquareWell <: PathIntegralMonteCarlo.AbstractPairPotential
    V0::Float64
end
PathIntegralMonteCarlo.pair_potential(V::SquareWell, r::Float64) = V.V0

# A repulsive bump V₀ (1 - r²/r_c²)³, zero with its first two derivatives at r_c: a smooth table whose events
# come from the thinning alone.
struct CompactBump <: PathIntegralMonteCarlo.AbstractPairPotential
    V0::Float64
    rc::Float64
end
PathIntegralMonteCarlo.pair_potential(V::CompactBump, r::Float64) = r < V.rc ? V.V0 * (1 - (r / V.rc)^2)^3 : 0.0

# A core of height 3 inside r1 and an attractive shell of depth 3 out to the end of the table.
struct StepShell <: PathIntegralMonteCarlo.AbstractPairPotential
    r1::Float64
end
PathIntegralMonteCarlo.pair_potential(V::StepShell, r::Float64) = r < V.r1 ? 3.0 : -3.0

# Link energy E_j = -pair_action of the tabulated propagators, τ bead_term of the primitive action.
table_energy(U, τ, λ) = (rr, rr′, dd) -> -pair_action(U, rr, rr′, dd, τ, λ)
primitive_energy(U, τ, λ) = (rr, rr′, dd) -> τ * bead_term(U, rr)

# Survival exp(-Σ_j V_j(s)) at `svals` along the ray (α, dir) of particle 1, on a grid of `npts` steps, with each link
# read as the action reads it (`link_geometry`: jointly for a propagator, at the minimum images for a potential).
# A value is flagged when E_j rises by more than `jump_tol` within the grid interval that contains it: a jump (or a
# steep rise) inside that interval is not resolved there, so the exact survival is not trusted at that point.
function exact_survival(X, L, U, energy, α, dir, svals; npts = 1500, jump_tol = 0.005)
    dim, M = size(X, 1), size(X, 2)
    V = zeros(length(svals))
    unresolved = falses(length(svals))
    grid = range(0.0, svals[end]; length = npts + 1)
    for j in 1:M
        j′ = j == M ? 1 : j + 1
        a, a′, b, b′, δ = X[:, j, 1], X[:, j′, 1], X[:, j, 2], X[:, j′, 2], zeros(dim)
        a0, a0′ = a[α], a′[α]
        function E(t)
            a[α], a′[α] = a0 + dir * t, a0′ + dir * t
            return energy(link_geometry(U, a, a′, b, b′, δ, L)...)
        end
        previous, accumulated, k = E(0.0), 0.0, 1
        for i in 1:npts
            e = E(grid[i + 1])
            step = e - previous
            previous = e
            while k <= length(svals) && svals[k] <= grid[i + 1] + 1.0e-12
                V[k] += accumulated
                step > jump_tol && (unresolved[k] = true)
                k += 1
            end
            accumulated += isfinite(step) ? max(step, 0.0) : Inf  # a link inside the core never survives
        end
        while k <= length(svals)
            V[k] += accumulated
            k += 1
        end
    end
    return exp.(-V), unresolved
end

# z scores of the sampled survival of `pair_event_distance` against the exact one, over `nsnap` configurations
# of two particles in `dim` dimensions drawn by `Displace` and kept when their closest beads are within `crit`.
function survival_scores(spec, energy_of; L, β, λ, M = 4, dim = 2, nsnap, crit, smax, ndraw = 3000, seed = 1, fractions = [0.075, 0.15, 0.3, 0.5, 1.0])
    τ = β / M
    U = prepare_interaction(spec, dim, τ, λ)
    s = System(NoPotential(), U; N = 2, M, β, cell = Box(Periodic(L); dim), λ, seed, cache_pairs = false)
    moves = (Displace(1.0; weight = 10), Reshape(3))
    thermalise!(s, moves; steps = 2000)
    rng = Xoshiro(seed + 1)
    energy = energy_of(U, τ, λ)
    ring(x) = x - L * round(x / L)
    svals = smax .* fractions
    z = Float64[]
    snapshots = 0
    while snapshots < nsnap
        measure!(s, moves, (); steps = 30, every = 30)
        X = copy(positions(s))
        closest = minimum(sqrt(sum(d -> ring(X[d, j, 1] - X[d, j, 2])^2, 1:dim)) for j in 1:M)
        closest < crit || continue
        snapshots += 1
        for α in 1:dim, dir in (-1.0, 1.0)
            survival, unresolved = exact_survival(X, L, U, energy, α, dir, svals)
            alive = zeros(Int, length(svals))
            for _ in 1:ndraw
                distance = pair_event_distance(U, s, 1, 2, α, dir, smax, rand(rng, UInt64), 1.0)
                alive .+= distance .>= svals
            end
            for k in eachindex(svals)
                p = survival[k]
                (unresolved[k] || p < 1.0e-3 || p > 1 - 1.0e-3) && continue
                push!(z, (alive[k] / ndraw - p) / sqrt(p * (1 - p) / ndraw))
            end
        end
    end
    return z
end

# The scores are N(0, 1) when the sampler is exact; a lost or doubled jump moves the rms to 5 or more. The five
# scores of one ray share their draws and are correlated, which widens the distribution of the rms but not its
# mean. The seeds are fixed, so the outcome is deterministic: the rms on the fixed code is 0.64 to 1.18 over the
# twelve cases against the threshold 1.3, and every mutant of the clips of the jumps gives an rms of 5 or more or a
# largest score of 16 or more.
function survives(z; minimum_count)
    return length(z) >= minimum_count && sqrt(sum(abs2, z) / length(z)) < 1.3 && maximum(abs, z) < 5.5
end

@testset "first-event survival at the jumps of the action" begin
    well(V0) = PairPotentialInteraction(SquareWell(V0); rmax = 1.5, ngrid = 31, nangle = 16, nsquare = 8)
    common = (; L = 6.0, β = 1.0, λ = 0.5, smax = 2.0)
    # repulsion: entry jump at rmax, E(in) = V(rmax)-sized positive step
    @test survives(survival_scores(well(3.0), table_energy; common..., nsnap = 20, crit = 1.8); minimum_count = 50)
    # attraction: exit jump, and both ends of one chord on the table within a single move
    @test survives(survival_scores(well(-3.0), table_energy; common..., nsnap = 20, crit = 1.8); minimum_count = 50)
    # a range beyond L/4 (derivations §27, "Images of a link"): in 2D at R/L = 0.3 and 0.45 the minimum images of
    # the two ends of a link lie inside the range on opposite sides of the box while the link passes the antipode,
    # where the action is zero (read at the two minimum images instead, the rms at R/L = 0.45 is 5.0 and the
    # largest score 29); in 1D at R/L = 0.45 a core inside an attractive shell gives the link events on both images
    # along one ray, each with its own budget (one budget shared by the two gives a largest score of 7.1)
    small = (; β = 1.0, λ = 0.25, crit = 1.5, fractions = [0.3, 0.5, 0.7, 0.85, 1.0])
    for L in (5.0, 10 / 3)
        @test survives(survival_scores(well(3.0), table_energy; small..., L, smax = L / 2 - 1.0e-3, nsnap = 20); minimum_count = 50)
    end
    shell = PairPotentialInteraction(StepShell(1.0); rmax = 2.25, ngrid = 31, nangle = 16, nsquare = 8)
    z = survival_scores(shell, table_energy; L = 5.0, β = 1.0, λ = 0.5, dim = 1, smax = 2.499, nsnap = 30, crit = 2.25, fractions = [0.5, 0.65, 0.8, 0.9, 1.0])
    @test survives(z; minimum_count = 50)
    # the thinning of a smooth table in 1D: a rate accepted at 0.9 of its value gives an rms of 3.6 to 3.8 and a
    # largest score of 6.5 to 7.3 over three seeds, an event placed 0.05 beyond its point an rms of 5.0 to 5.7
    bump = PairPotentialInteraction(CompactBump(6.0, 0.5); rmax = 1.5, ngrid = 60, nangle = 16, nsquare = 8)
    z = survival_scores(bump, table_energy; L = 6.0, β = 1.0, λ = 0.5, dim = 1, smax = 2.0, nsnap = 15, crit = 1.0)
    @test survives(z; minimum_count = 50)
    # the harmonic links, whose energy (τκ/2) r² per bead rises from contact onwards and wraps at L/2: a link drawn
    # only where it can rise (a budget skipped for a link that starts behind contact and crosses it) is caught
    harmonic_energy(U, τ, λ) = (rr, rr′, dd) -> τ * 0.5 * rr
    z = survival_scores(HarmonicInteraction(1.0), harmonic_energy; L = 6.0, β = 1.0, λ = 0.5, dim = 1, smax = 2.999, nsnap = 6, crit = 3.0)
    @test survives(z; minimum_count = 30)
    # zero-range table of `ContactInteraction`
    contact = ContactInteraction(2.0; rmax = 0.3, ngrid = 24)
    @test survives(survival_scores(contact, table_energy; common..., nsnap = 60, crit = 0.36); minimum_count = 50)
    # Aziz primitive action with the hard cut: step jump at rmax, exit for rmax > r_min and entry for rmax < r_min
    for (rmax, crit, count) in ((3.5, 4.2, 150), (2.9, 3.5, 50), (2.5, 3.5, 50))
        spec = PrimitivePairInteraction(AzizPotential(); rmax, cutoff = CutoffMode.Hard)
        z = survival_scores(spec, primitive_energy; L = 10.5, β = 0.25, λ = 6.0596, smax = 2.5, nsnap = 300, crit)
        @test survives(z; minimum_count = count)
    end
    # rays of length 5 in a box of side 10.5 with rmax = 5: a link that leaves the attractive tail of one image and
    # meets the wall of the next has an event on both pieces of the wrap, with the budget the first piece left over
    wrap = (; L = 10.5, β = 0.25, λ = 6.0596, smax = 5.0, fractions = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    z = survival_scores(PrimitivePairInteraction(AzizPotential(); rmax = 5.0, cutoff = CutoffMode.Hard), primitive_energy; wrap..., crit = 5.0, nsnap = 60)
    @test survives(z; minimum_count = 100)
end

@testset "EventChainDisplace on a 2D well that ends at a nonzero action" begin
    par = (; rmax = 1.5, ngrid = 31, nangle = 16, L = 13.0, β = 1.0, M = 4, λ = 0.5)
    spec = PairPotentialInteraction(SquareWell(-3.0); rmax = par.rmax, ngrid = par.ngrid, nangle = par.nangle, nsquare = 8)
    U = prepare_interaction(spec, 2, par.β / par.M, par.λ)
    exact = mean_square_separation(U; par...)
    s = System(NoPotential(), U; N = 2, M = par.M, β = par.β, cell = Box(Periodic(par.L); dim = 2), λ = par.λ, seed = 81, cache_pairs = false)
    moves = (EventChainDisplace(3.0; weight = 10), Reshape(3))
    R, = sample!(s, moves, (PairDistance(s),); steps = 120_000, every = 5)
    @test agrees(estimate(R), exact)
end

# Walk every thinning step of every active link along every coordinate ray over a short fixed-seed chain and
# evaluate `thinning_rate` at `nsub` sub-steps of each step returned by `thinning_step`. Returns
# `(max_ratio, max_zero_rate, steps, positive_steps)` with `max_ratio = max(rate / bound)` over steps with
# `bound > 0`, and `max_zero_rate = max(rate)` over steps with `bound == 0`.
function scan_thinning_bounds(spec; dim, N, M, β, L, λ, chain_length, snapshots = 6, steps_between = 40, nsub = 8, seed = 41)
    U = prepare_interaction(spec, dim, β / M, λ)
    s = System(NoPotential(), U; N, M, β, cell = Box(Periodic(L); dim), λ, seed, cache_pairs = false)
    moves = (EventChainDisplace(chain_length; weight = 6), Reshape(max(2, M ÷ 2)))
    thermalise!(s, moves; steps = 200)
    R = interaction_range(U)
    R2 = R * R
    a = core_radius(U)
    a2 = a * a
    D_gate = 0.999 * (L - 2 * R)
    s_max = 0.5 * L
    ring(x) = x - L * round(x / L)
    max_ratio = 0.0
    max_zero_rate = 0.0
    total_steps = 0
    positive_steps = 0
    for _ in 1:snapshots
        measure!(s, moves, (); steps = steps_between, every = steps_between)
        X = positions(s)
        perm = permutation(s)
        for p in 1:N, q in 1:N
            p == q && continue
            for j in 1:M
                p′, j′ = j == M ? (perm[p], 1) : (p, j + 1)
                q′, _ = j == M ? (perm[q], 1) : (q, j + 1)
                for α in 1:dim, dir in (-1.0, 1.0)
                    rperp0_2 = 0.0
                    rperp1_2 = 0.0
                    x0_min = 0.0
                    for d in 1:dim
                        dx0 = ring(X[d, j, p] - X[d, j, q])
                        dx1 = ring(X[d, j′, p′] - X[d, j′, q′])
                        if d == α
                            x0_min = dir * dx0
                        else
                            rperp0_2 += dx0 * dx0
                            rperp1_2 += dx1 * dx1
                        end
                    end
                    (rperp0_2 >= R2 || rperp1_2 >= R2) && continue
                    dd = 0.0
                    D_α = 0.0
                    antipodal = false
                    for d in 1:dim
                        da = ring(X[d, j′, p′] - X[d, j, p])
                        db = ring(X[d, j′, q′] - X[d, j, q])
                        Dd = da - db
                        dd += Dd * Dd
                        if d == α
                            D_α = dir * Dd
                        elseif abs(Dd) >= D_gate
                            rd = ring(X[d, j, p] - X[d, j, q])
                            rd′ = ring(X[d, j′, p′] - X[d, j′, q′])
                            antipodal |= abs(Dd - (rd′ - rd)) > 0.5 * L
                        end
                    end
                    antipodal && continue
                    for shift in (0.0, -L)
                        x0 = x0_min + shift
                        x1 = x0 + D_α
                        h0 = sqrt(R2 - rperp0_2)
                        h1 = sqrt(R2 - rperp1_2)
                        s_enter = max(0.0, -h0 - x0, -h1 - x1)
                        s_table = min(h0 - x0, h1 - x1)
                        s_core = Inf
                        if a > 0.0
                            if rperp0_2 < a2
                                sc0 = -sqrt(a2 - rperp0_2) - x0
                                sc0 >= 0.0 && (s_core = min(s_core, sc0))
                            end
                            if rperp1_2 < a2
                                sc1 = -sqrt(a2 - rperp1_2) - x1
                                sc1 >= 0.0 && (s_core = min(s_core, sc1))
                            end
                        end
                        s_exit = min(s_table, s_core)
                        s_end = min(s_exit, s_max)
                        s_enter < s_end || continue
                        t_step = s_enter
                        while t_step < s_end
                            x_s = x0 + t_step
                            x′_s = x1 + t_step
                            Δs, bound = thinning_step(U, rperp0_2, rperp1_2, x_s, x′_s, dd, s_exit - t_step, 1.0)
                            Δs == 0.0 && break
                            total_steps += 1
                            bound > 0.0 && (positive_steps += 1)
                            for k in 0:nsub
                                dt = (k / nsub) * Δs
                                rate = thinning_rate(U, rperp0_2, rperp1_2, x_s + dt, x′_s + dt, dd, 1.0)
                                if bound == 0.0
                                    rate > max_zero_rate && (max_zero_rate = rate)
                                else
                                    ratio = rate / bound
                                    ratio > max_ratio && (max_ratio = ratio)
                                end
                            end
                            t_step += Δs
                        end
                    end
                end
            end
        end
    end
    return max_ratio, max_zero_rate, total_steps, positive_steps
end

@testset "thinning bound and rate of the tables" begin
    # Every thinning step bounds the true event rate max(0, ∂_s E) over its whole sub-interval (max_ratio ≤ 1.0,
    # and zero-bound steps stay at rounding level on the clamped Aziz core), while staying tight enough that a
    # doubled bound drops below the lower threshold.
    cases = (
        (
            "He-4 3D",
            PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 40, nangle = 16, nsquare = 8),
            (; dim = 3, N = 4, M = 6, β = 0.15, L = 7.2, λ = 6.0596, chain_length = 2.5),
            0.4,
        ),
        (
            "compact bump 1D",
            PairPotentialInteraction(CompactBump(6.0, 0.5); rmax = 1.5, ngrid = 60, nangle = 16, nsquare = 8),
            (; dim = 1, N = 3, M = 4, β = 1.0, L = 6.0, λ = 0.5, chain_length = 2.0),
            0.4,
        ),
        (
            "compact bump 2D",
            PairPotentialInteraction(CompactBump(6.0, 0.5); rmax = 1.5, ngrid = 40, nangle = 12, nsquare = 6),
            (; dim = 2, N = 4, M = 4, β = 1.0, L = 5.0, λ = 0.5, chain_length = 2.0),
            0.4,
        ),
        (
            "hard disc 2D",
            PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 24, nangle = 8, nsquare = 6),
            (; dim = 2, N = 4, M = 4, β = 1.0, L = 4.5, λ = 0.5, chain_length = 2.0),
            0.6,
        ),
    )
    for (name, spec, kw, min_ratio) in cases
        @testset "$name" begin
            max_ratio, max_zero_rate, total_steps, positive_steps = scan_thinning_bounds(spec; kw...)
            @test total_steps >= 100
            @test positive_steps >= 50
            @test max_zero_rate <= 1.0e-10
            @test max_ratio <= 1.0
            @test max_ratio >= min_ratio
        end
    end
end
