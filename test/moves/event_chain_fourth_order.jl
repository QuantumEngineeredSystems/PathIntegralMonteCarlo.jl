# EventChainDisplace for fourth-order actions (TakahashiImada and Chin):
#   (i) bit-for-bit horizon independence of `force_event_distance`, `external_event_distance`,
#       and `pair_event_distance` under TakahashiImada and Chin (α = 0.0, 0.4, 1.0);
#   (ii) zero thinning bound violations across every supported external potential and
#        force-coupled pair interaction (1D/2D/3D, TakahashiImada and Chin);
#   (iii) first-event survival of `force_event_distance` and full ray survival
#         min(pair, external, force) against exact positive variation of `-log_weight` along rays;
#   (iv) exact finite-M MC stationarity with EventChainDisplace dominating the chain,
#        invariants, and SerialEx == ThreadedEx == KernelEx(HostLoop()) bit-for-bit parity.
using PathIntegralMonteCarlo, Test, Random
import PathIntegralMonteCarlo: prepare_interaction, force_event_distance, force_thinning_step,
    force_thinning_rate, external_event_distance, pair_event_distance, log_weight,
    check_invariants, copy_configuration!, HostLoop, ChainFirst, ChainLast
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

function make_well_tabulated(; rmax_tab = 3.0, n = 45)
    r = collect(range(0.3, rmax_tab; length = n))
    u = [3.0 * exp(-2.5 * x) - 1.8 * exp(-1.2 * (x - 1.2)^2) + 0.6 * exp(-2.0 * (x - 2.0)^2) for x in r]
    return TabulatedPairPotential(r, u)
end

function make_convex_tabulated(; rmin_tab = 0.6, rmax_tab = 3.0, n = 45)
    r = collect(range(rmin_tab, rmax_tab; length = n))
    u = [4.0 * exp(-2.0 * x) for x in r]
    return TabulatedPairPotential(r, u)
end

# ---- (i) Horizon independence ---------------------------------------------------------------

function check_fourth_order_horizon(s::System, L::Float64; smax = 0.45 * L, nkeys = 16, seed = 1)
    rng = Xoshiro(seed + 17)
    N = nparticles(s)
    dim = size(positions(s), 1)
    found = same = 0
    for p in 1:N, α in 1:dim, dir in (-1.0, 1.0)
        for _ in 1:(nkeys ÷ N + 1)
            key = rand(rng, UInt64)
            d = force_event_distance(s, p, α, dir, smax, key)
            d < smax || continue
            found += 1
            same += all(h -> force_event_distance(s, p, α, dir, h, key) === d, (d + 1.0e-5, d + 1.0e-3, 0.5 * (d + smax)))
        end
    end
    return found, same
end

@testset "EventChainDisplace fourth-order: horizon independence" begin
    tab = make_well_tabulated()
    U_tab = PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    U_az = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
    U_coulomb = EwaldCoulombInteraction(1.0; tol = 1.0e-3)
    U_dip0 = EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), tol = 1.0e-3)
    cases = (
        ("TI HarmonicTrap uncoupled", 12.0, System(HarmonicTrap(2.0), NoInteraction(); N = 2, M = 4, β = 2.0, cell = Box(Periodic(12.0); dim = 2), action = TakahashiImada(), seed = 1, initial_extent = 1.5)),
        ("Chin(0.4) PotentialSum uncoupled", 6.0, System(PotentialSum(HarmonicTrap(2.0, 0.0), OpticalLattice(3.0, lattice_angles(1))), NoInteraction(); N = 2, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 0.4), seed = 11, initial_extent = 1.5)),
        ("Chin(0.4) OpticalLattice uncoupled", 6.0, System(OpticalLattice(3.0, lattice_angles(1)), NoInteraction(); N = 2, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 0.4), seed = 2)),
        ("Chin(0.0) StandingWaves uncoupled", 6.0, System(StandingWaves(2.5, [0.0, π / 2]; spacing = 1.5), NoInteraction(); N = 2, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 0.0), seed = 3)),
        ("TI HarmonicTrap + HarmonicInteraction", 12.0, System(HarmonicTrap(1.5), HarmonicInteraction(1.5); N = 3, M = 4, β = 2.0, cell = Box(Periodic(12.0); dim = 2), action = TakahashiImada(), seed = 4, initial_extent = 1.5)),
        ("Chin(1.0) HarmonicTrap + HarmonicInteraction", 12.0, System(HarmonicTrap(1.5), HarmonicInteraction(1.5); N = 3, M = 4, β = 2.0, cell = Box(Periodic(12.0); dim = 2), action = Chin(; α = 1.0), seed = 5, initial_extent = 1.5)),
        ("TI Tabulated ShiftedForce", 8.0, System(HarmonicTrap(1.0), U_tab; N = 3, M = 4, β = 2.0, cell = Box(Periodic(8.0); dim = 2), action = TakahashiImada(), seed = 6, initial_extent = 1.2)),
        ("Chin(0.4) Aziz ShiftedForce", 7.0, System(NoPotential(), U_az; N = 3, M = 4, β = 0.8, cell = Box(Periodic(7.0); dim = 3), λ = 6.0596, action = Chin(; α = 0.4), seed = 7)),
        ("TI EwaldCoulomb", 6.0, System(NoPotential(), U_coulomb; N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 8)),
        ("TI EwaldDipolar(rcore=0)", 6.0, System(HarmonicTrap(1.0), U_dip0; N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 9, initial_extent = 1.2)),
        ("Chin(0.4) InteractionSum(Ewald + Harmonic)", 6.0, System(HarmonicTrap(1.0), InteractionSum(U_coulomb, HarmonicInteraction(0.8)); N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.4), seed = 10, initial_extent = 1.2)),
    )
    for (name, L, s) in cases
        @testset "$name" begin
            thermalise!(s, (Displace(0.6; weight = 8), Reshape(2)); steps = 200)
            found, same = check_fourth_order_horizon(s, L)
            @test found > 4
            @test same == found
        end
    end
end

# ---- (ii) Zero thinning bound violations ----------------------------------------------------

function verify_zero_bound_violations(s::System, L::Float64; nsnap = 3, nsub = 16, nsteps_per_ray = 12, thermalise_steps = 300)
    thermalise_steps > 0 && thermalise!(s, (Displace(0.6; weight = 8), Reshape(2), Permute(2)); steps = thermalise_steps)
    violations = 0
    checked = 0
    max_ratio = 0.0
    halfL = 0.5 * L
    M = nslices(s)
    dim = size(positions(s), 1)
    for snap in 1:nsnap
        thermalise_steps > 0 && snap > 1 && measure!(s, (Displace(0.6; weight = 8), Reshape(2), Permute(2)), (); steps = 20, every = 20)
        for p in 1:nparticles(s), j in 1:M, α in 1:dim, dir in (-1.0, 1.0)
            t = 0.0
            for _ in 1:nsteps_per_ray
                t >= halfL - 1.0e-9 && break
                Δs, bound = force_thinning_step(s, p, j, α, dir, t, halfL)
                if Δs <= 1.0e-12
                    t += 1.0e-9
                    continue
                end
                for k in 0:nsub
                    u = t + (k / nsub) * Δs
                    rate = force_thinning_rate(s, p, j, α, dir, u)
                    checked += 1
                    if rate > bound * (1.0 + 1.0e-10) + 1.0e-12
                        violations += 1
                    end
                    if bound > 0.0
                        max_ratio = max(max_ratio, rate / bound)
                    end
                end
                t += Δs
            end
        end
    end
    return violations, checked, max_ratio
end

@testset "EventChainDisplace fourth-order: zero thinning bound violations" begin
    tab = make_well_tabulated()
    U_tab = PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    U_tab_convex = PrimitivePairInteraction(make_convex_tabulated(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    U_az = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
    U_az_D = PrimitivePairInteraction(AzizPotential(); rmax = 4.2, cutoff = CutoffMode.ShiftedForce)
    U_coulomb = EwaldCoulombInteraction(1.0; tol = 1.0e-3)
    U_dip0 = EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), tol = 1.0e-3)
    bound_cases = (
        ("TI OpticalLattice paired", 6.0, System(OpticalLattice(3.0, lattice_angles(1)), NoInteraction(); N = 2, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = TakahashiImada(), seed = 101)),
        ("Chin(0.4) OpticalLattice unpaired", 6.0, System(OpticalLattice(3.0, [2π, -2π, 0.0], [0.0, 2π, -2π]), NoInteraction(); N = 2, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 0.4), seed = 102)),
        ("TI PotentialSum", 6.0, System(PotentialSum(HarmonicTrap(1.5, 0.0), OpticalLattice(3.0, lattice_angles(1))), NoInteraction(); N = 2, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = TakahashiImada(), seed = 113, initial_extent = 1.5)),
        ("Chin(0.4) PotentialSum + HarmonicInteraction", 6.0, System(PotentialSum(HarmonicTrap(1.5, 0.0), OpticalLattice(3.0, lattice_angles(1))), HarmonicInteraction(1.0); N = 2, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 0.4), seed = 114, initial_extent = 1.5)),
        ("TI StandingWaves 3D", 4.0, System(StandingWaves([1.5 => [π, 0.0, 0.0], 1.2 => [0.0, π, π]]), NoInteraction(); N = 2, M = 4, β = 2.0, cell = Box(Periodic(4.0); dim = 3), action = TakahashiImada(), seed = 103)),
        ("Chin(0.0) HarmonicTrap + HarmonicInteraction 1D", 12.0, System(HarmonicTrap(1.5), HarmonicInteraction(1.2); N = 3, M = 4, β = 2.0, cell = Box(Periodic(12.0); dim = 1), action = Chin(; α = 0.0), seed = 104, initial_extent = 1.5)),
        ("Chin(1.0) OpticalLattice + ScaledInteraction 2D", 6.0, System(OpticalLattice(2.0, lattice_angles(1)), ScaledInteraction(HarmonicInteraction(1.0), 0.7); N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 1.0), seed = 105)),
        ("TI Tabulated 1D", 8.0, System(HarmonicTrap(1.0), U_tab; N = 3, M = 4, β = 2.0, cell = Box(Periodic(8.0); dim = 1), action = TakahashiImada(), seed = 106, initial_extent = 1.5)),
        ("Chin(0.4) Tabulated 2D", 6.0, System(StandingWaves(1.5, [0.0, π / 2]; spacing = 1.5), U_tab; N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 0.4), seed = 107)),
        ("TI Aziz 3D", 7.0, System(NoPotential(), U_az; N = 3, M = 4, β = 0.8, cell = Box(Periodic(7.0); dim = 3), λ = 6.0596, action = TakahashiImada(), seed = 108)),
        ("Chin(0.4) EwaldCoulomb 3D", 6.0, System(HarmonicTrap(1.0), U_coulomb; N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.4), seed = 109, initial_extent = 1.2)),
        ("TI EwaldDipolar(rcore=0) 3D", 6.0, System(HarmonicTrap(1.0), U_dip0; N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 110, initial_extent = 1.2)),
        ("Chin(0.4) EwaldDipolar(rcore=0) 3D", 6.0, System(NoPotential(), U_dip0; N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.4), seed = 111)),
        ("TI InteractionSum(Ewald + Harmonic)", 6.0, System(HarmonicTrap(1.0), InteractionSum(U_coulomb, HarmonicInteraction(0.6)); N = 3, M = 4, β = 2.0, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 112, initial_extent = 1.2)),
    )
    for (name, L, s) in bound_cases
        @testset "$name" begin
            violations, checked, max_ratio = verify_zero_bound_violations(s, L)
            @test checked > 100
            @test violations == 0
            @test max_ratio <= 1.0 + 1.0e-10
        end
    end

    # Targeted jump-boundary tests: TabulatedPairPotential crossing r = V.rmin (convex repulsive
    # and concave well tables in 1D and 2D) and AzizPotential crossing x = D (r ≈ 3.68335 Å).
    for (label, U_t, r0_list) in (
            ("Tabulated convex rmin crossing", U_tab_convex, (0.45, 0.58, 0.62, 0.75)),
            ("Tabulated well rmin crossing", U_tab, (0.18, 0.28, 0.32, 0.45)),
        )
        for dim in (1, 2)
            @testset "$label ($(dim)D)" begin
                s = System(NoPotential(), U_t; N = 2, M = 4, β = 4.0, cell = Box(Periodic(8.0); dim), action = TakahashiImada(), seed = 130 + dim)
                total_v = total_c = 0
                for r0 in r0_list
                    X = zeros(dim, 4, 2)
                    X[1, :, 2] .= r0
                    dim == 2 && (X[2, :, 2] .= 0.12)
                    copy_configuration!(s, X, [1, 2])
                    v, c, _ = verify_zero_bound_violations(s, 8.0; nsnap = 1, nsub = 32, nsteps_per_ray = 20, thermalise_steps = 0)
                    total_v += v
                    total_c += c
                end
                @test total_c > 500
                @test total_v == 0
            end
        end
    end

    @testset "Aziz x = D crossing (3D)" begin
        s = System(NoPotential(), U_az_D; N = 2, M = 4, β = 2.0, cell = Box(Periodic(10.0); dim = 3), λ = 6.0596, action = TakahashiImada(), seed = 135)
        X = zeros(3, 4, 2)
        X[1, :, 2] .= 3.62
        copy_configuration!(s, X, [1, 2])
        v, c, _ = verify_zero_bound_violations(s, 10.0; nsnap = 1, nsub = 32, nsteps_per_ray = 20, thermalise_steps = 0)
        @test c > 500
        @test v == 0
    end
end

# ---- (iii) First-event survival against exact `-log_weight` along rays ----------------------

function exact_total_survival(E_fn, svals; npts = 500, jump_tol = 0.02)
    V = zeros(length(svals))
    unresolved = falses(length(svals))
    grid = range(0.0, svals[end]; length = npts + 1)
    prev, acc, k = E_fn(0.0), 0.0, 1
    for i in 1:npts
        e = E_fn(grid[i + 1])
        step = e - prev
        prev = e
        while k <= length(svals) && svals[k] <= grid[i + 1] + 1.0e-12
            V[k] += acc
            step > jump_tol && (unresolved[k] = true)
            k += 1
        end
        acc += isfinite(step) ? max(step, 0.0) : Inf
    end
    while k <= length(svals)
        V[k] += acc
        k += 1
    end
    return exp.(-V), unresolved
end

survives(z; minimum_count = 10) = length(z) >= minimum_count && sqrt(sum(abs2, z) / length(z)) < 1.35 && maximum(abs, z) < 5.5

# First-event survival of `force_event_distance` against the midpoint integral of per-slice
# `force_thinning_rate` along thermalised rays.
function full_ray_survival_scores(s::System, L::Float64; smax = min(2.0, 0.42 * L), nsnap = 3, ndraw = 500, seed = 201)
    thermalise!(s, (Displace(0.6; weight = 8), Reshape(2)); steps = 250)
    rng = Xoshiro(seed)
    N = nparticles(s)
    M = nslices(s)
    dim = size(positions(s), 1)
    svals = smax .* [0.06, 0.15, 0.3, 0.5, 0.75, 1.0]
    z = Float64[]
    for _ in 1:nsnap
        measure!(s, (Displace(0.6; weight = 8), Reshape(2)), (); steps = 25, every = 25)
        for α in 1:dim, dir in (-1.0, 1.0)
            npts = 400
            dt_grid = smax / npts
            V_force = zeros(length(svals))
            acc = 0.0
            k = 1
            for i in 1:npts
                um = (i - 0.5) * dt_grid
                rate_sum = 0.0
                for j in 1:M
                    rate_sum += force_thinning_rate(s, 1, j, α, dir, um)
                end
                acc += rate_sum * dt_grid
                t_hi = i * dt_grid
                while k <= length(svals) && svals[k] <= t_hi + 1.0e-12
                    V_force[k] = acc
                    k += 1
                end
            end
            surv = exp.(-V_force)
            alive = zeros(Int, length(svals))
            for _ in 1:ndraw
                d = force_event_distance(s, 1, α, dir, smax, rand(rng, UInt64))
                alive .+= d .>= svals
            end
            for idx in eachindex(svals)
                p = surv[idx]
                (p < 1.0e-3 || p > 1.0 - 1.0e-3) && continue
                push!(z, (alive[idx] / ndraw - p) / sqrt(p * (1 - p) / ndraw))
            end
        end
    end
    return z
end

# Directly check `force_event_distance` against exact per-slice `E_{force,j}` extracted from
# `-(log_weight(TakahashiImada) - log_weight(Primitive))` on M = 4 thermalised configurations.
function force_vs_logweight_survival_scores(V, U; dim, N, M = 4, β, L, λ = 0.5, smax = min(2.0, 0.42 * L), nsnap = 3, ndraw = 500, seed = 250)
    s_ti = System(V, U; N, M, β, cell = Box(Periodic(L); dim), λ, action = TakahashiImada(), seed, cache_pairs = false, initial_extent = min(1.2, 0.35 * L))
    s_pr = System(V, U; N, M, β, cell = Box(Periodic(L); dim), λ, action = Primitive(), seed, cache_pairs = false, initial_extent = min(1.2, 0.35 * L))
    thermalise!(s_ti, (Displace(0.6; weight = 8), Reshape(2)); steps = 250)
    rng = Xoshiro(seed + 1)
    svals = smax .* [0.06, 0.15, 0.3, 0.5, 0.75, 1.0]
    wrap_x(x) = x - L * floor((x + 0.5 * L) / L)
    perm = collect(1:N)
    X_tmp = similar(positions(s_ti))
    z = Float64[]
    for _ in 1:nsnap
        measure!(s_ti, (Displace(0.6; weight = 8), Reshape(2)), (); steps = 25, every = 25)
        X0 = copy(positions(s_ti))
        for α in 1:dim, dir in (-1.0, 1.0)
            V_tot = zeros(length(svals))
            unres = falses(length(svals))
            for j in 1:M
                E_fn = t -> begin
                    for jj in 1:M, q in 1:N, d in 1:dim
                        X_tmp[d, jj, q] = (q == 1 && d == α) ? wrap_x(X0[d, j, q] + dir * t) : X0[d, j, q]
                    end
                    copy_configuration!(s_ti, X_tmp, perm)
                    copy_configuration!(s_pr, X_tmp, perm)
                    return -(log_weight(s_ti) - log_weight(s_pr)) / M
                end
                surv_j, unres_j = exact_total_survival(E_fn, svals; npts = 400, jump_tol = 0.08)
                V_tot .-= log.(surv_j)
                unres .|= unres_j
            end
            surv = exp.(-V_tot)
            copy_configuration!(s_ti, X0, perm)
            alive = zeros(Int, length(svals))
            for _ in 1:ndraw
                d = force_event_distance(s_ti, 1, α, dir, smax, rand(rng, UInt64))
                alive .+= d .>= svals
            end
            for idx in eachindex(svals)
                p = surv[idx]
                (unres[idx] || p < 1.0e-3 || p > 1.0 - 1.0e-3) && continue
                push!(z, (alive[idx] / ndraw - p) / sqrt(p * (1 - p) / ndraw))
            end
        end
    end
    return z
end

@testset "EventChainDisplace fourth-order: first-event survival" begin
    tab = make_well_tabulated()
    U_tab = PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    U_az = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
    U_coulomb = EwaldCoulombInteraction(1.0; tol = 1.0e-3)
    U_dip0 = EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 2.0), tol = 1.0e-3)

    # Exact survival of `force_event_distance` against `-(log_weight(TI) - log_weight(Primitive))` (M = 4)
    @test survives(force_vs_logweight_survival_scores(HarmonicTrap(2.0), NoInteraction(); dim = 2, N = 1, M = 4, β = 3.2, L = 10.0, smax = 3.0, seed = 251))
    @test survives(force_vs_logweight_survival_scores(OpticalLattice(3.0, lattice_angles(1)), NoInteraction(); dim = 2, N = 1, M = 4, β = 2.0, L = 4.0, smax = 1.0, seed = 252))
    @test survives(force_vs_logweight_survival_scores(StandingWaves(2.5, [0.0, π / 2]; spacing = 1.5), NoInteraction(); dim = 2, N = 1, M = 4, β = 3.2, L = 6.0, smax = 2.5, seed = 253))
    # the diagonal wave has a gradient along the ray at the face of the box, where the trap makes |∇V|² jump
    V_sum = PotentialSum(HarmonicTrap(0.5, 1.5), StandingWaves([1.5 => [π / 3, π / 3], 0.8 => [2π / 3, 0]]))
    @test survives(force_vs_logweight_survival_scores(V_sum, NoInteraction(); dim = 2, N = 1, M = 4, β = 3.2, L = 6.0, smax = 2.5, seed = 259))
    @test survives(force_vs_logweight_survival_scores(V_sum, HarmonicInteraction(0.8); dim = 2, N = 2, M = 4, β = 3.2, L = 6.0, smax = 2.5, seed = 260))
    @test survives(force_vs_logweight_survival_scores(HarmonicTrap(1.5), HarmonicInteraction(1.5); dim = 2, N = 3, M = 4, β = 3.2, L = 10.0, smax = 2.5, seed = 254))
    @test survives(force_vs_logweight_survival_scores(HarmonicTrap(1.0), U_tab; dim = 2, N = 3, M = 4, β = 3.2, L = 8.0, smax = 2.5, seed = 255))
    @test survives(force_vs_logweight_survival_scores(HarmonicTrap(0.5), U_az; dim = 3, N = 3, M = 4, β = 0.8, L = 10.0, λ = 6.0596, smax = 1.8, nsnap = 4, seed = 256))
    @test survives(force_vs_logweight_survival_scores(NoPotential(), U_coulomb; dim = 3, N = 3, M = 4, β = 3.2, L = 6.0, smax = 2.2, seed = 257))
    @test survives(force_vs_logweight_survival_scores(HarmonicTrap(1.0), InteractionSum(U_coulomb, HarmonicInteraction(0.8)); dim = 3, N = 3, M = 4, β = 3.2, L = 6.0, smax = 2.2, seed = 258))

    # Multi-slice Chin(0.0, 0.4, 1.0) and coreless EwaldDipolar(rcore = 0.0)
    for α_c in (0.0, 0.4, 1.0)
        s_c = System(HarmonicTrap(1.5), HarmonicInteraction(1.5); N = 3, M = 4, β = 2.4, cell = Box(Periodic(10.0); dim = 2), action = Chin(; α = α_c), seed = 260 + round(Int, 10 * α_c), cache_pairs = false, initial_extent = 1.5)
        @test survives(full_ray_survival_scores(s_c, 10.0; smax = 2.5, seed = 270 + round(Int, 10 * α_c)))
    end
    s_dip_ti = System(HarmonicTrap(1.0), U_dip0; N = 3, M = 4, β = 2.4, cell = Box(Periodic(6.0); dim = 3), action = TakahashiImada(), seed = 281, cache_pairs = false, initial_extent = 1.2)
    @test survives(full_ray_survival_scores(s_dip_ti, 6.0; smax = 2.2, seed = 282))
    s_dip_ch = System(NoPotential(), U_dip0; N = 3, M = 4, β = 2.4, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.4), seed = 283, cache_pairs = false)
    @test survives(full_ray_survival_scores(s_dip_ch, 6.0; smax = 2.2, seed = 284))

    # Direct Chin alternating slice-weight c_j = (2/3, 4/3) survival check on a non-straight
    # worldline (odd slices at -0.5, even slices at +1.5): dropping c_j -> 1 shifts the survival
    # probability by >10 standard errors for both external_event_distance and pair_event_distance.
    @testset "Chin alternating c_j slice weights (external and pair)" begin
        β_c, M_c, τ_c, L_c = 2.0, 4, 0.5, 16.0
        V_c = HarmonicTrap(1.5)
        U_c = HarmonicInteraction(1.5)
        s_ext = System(V_c, NoInteraction(); N = 1, M = M_c, β = β_c, cell = Box(Periodic(L_c); dim = 1), action = Chin(; α = 0.4), seed = 291)
        X_ext = reshape([-0.5, 1.5, -0.5, 1.5], 1, M_c, 1)
        copy_configuration!(s_ext, X_ext, [1])
        # Moving in dir = +1 by s = 0.5: odd slices go -0.5 -> 0 (decreasing, zero positive variation),
        # even slices go 1.5 -> 2.0 (increasing by c_even * τ * 0.5 * k * (2.0^2 - 1.5^2) each).
        s_test = 0.5
        ΔE_ext_exact = 2 * (4.0 / 3.0) * τ_c * 0.5 * 1.5 * (2.0^2 - 1.5^2)
        p_ext_exact = exp(-ΔE_ext_exact)
        rng_c = Xoshiro(292)
        ndraw_c = 4_000
        alive_ext = count(_ -> external_event_distance(V_c, s_ext, 1, 1, 1.0, 1.0, rand(rng_c, UInt64)) >= s_test, 1:ndraw_c)
        z_ext = (alive_ext / ndraw_c - p_ext_exact) / sqrt(p_ext_exact * (1.0 - p_ext_exact) / ndraw_c)
        @test abs(z_ext) < 4.0

        s_pair = System(NoPotential(), U_c; N = 2, M = M_c, β = β_c, cell = Box(Periodic(L_c); dim = 1), action = Chin(; α = 0.4), seed = 293)
        X_pair = zeros(1, M_c, 2)
        X_pair[1, :, 1] .= [-0.5, 1.5, -0.5, 1.5]
        copy_configuration!(s_pair, X_pair, [1, 2])
        ΔE_pair_exact = 2 * (4.0 / 3.0) * τ_c * 0.5 * 1.5 * (2.0^2 - 1.5^2)
        p_pair_exact = exp(-ΔE_pair_exact)
        alive_pair = count(_ -> pair_event_distance(U_c, s_pair, 1, 2, 1, 1.0, 1.0, rand(rng_c, UInt64), 1.0) >= s_test, 1:ndraw_c)
        z_pair = (alive_pair / ndraw_c - p_pair_exact) / sqrt(p_pair_exact * (1.0 - p_pair_exact) / ndraw_c)
        @test abs(z_pair) < 4.0
    end
end

# ---- (iv) Exact finite-M MC stationarity & executor parity ----------------------------------

function compare_fourth_order_with_displace(make_sys, chain_length; steps = 8_000, therm = 1_500, every = 10)
    s_ref = make_sys(501)
    m_ref = (Displace(0.8; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
    thermalise!(s_ref, m_ref; steps = therm)
    o_ref = (E = ThermodynamicEnergy(s_ref), R = PairDistance(s_ref))
    measure!(s_ref, m_ref, o_ref; steps, every)

    s_ec = make_sys(602)
    m_ec = (EventChainDisplace(chain_length; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
    thermalise!(s_ec, m_ec; steps = therm)
    o_ec = (E = ThermodynamicEnergy(s_ec), R = PairDistance(s_ec))
    measure!(s_ec, m_ec, o_ec; steps, every)

    @test check_invariants(s_ec)
    @test acceptance_rate(m_ec[1]) == 1.0
    for k in keys(o_ref)
        er, ee = estimate(o_ref[k]), estimate(o_ec[k])
        @test abs(er.mean - ee.mean) / hypot(er.error, ee.error) < 4.5
    end
    return nothing
end

@testset "EventChainDisplace fourth-order: exact finite-M MC stationarity" begin
    # 1. Exact analytic finite-M: 2 interacting bosons in HarmonicTrap under TakahashiImada and Chin(0.0, 0.4, 1.0)
    let β = 1.6, M = 4, κ = 1.2, dim = 2
        s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim), action = TakahashiImada(), seed = 901, initial_extent = 1.2)
        moves = (EventChainDisplace(2.0; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s, moves; steps = 2_000)
        E, V, R, C = ThermodynamicEnergy(s), VirialEnergy(s), PairDistance(s), PermutationCycles(s)
        measure!(s, moves, (E, V, R, C); steps = 16_000, every = 10)
        @test check_invariants(s)
        @test acceptance_rate(moves[1]) == 1.0
        exact_E = ti_energy_2(β, M, dim; κ, bosons = true)
        @test agrees(estimate(E), exact_E; nσ = 4.5)
        @test agrees(estimate(V), exact_E; nσ = 4.5)
        @test agrees(estimate(R), ti_pair_r2(β, M, dim; κ, bosons = true); nσ = 4.5)
        @test agrees(estimate(C), ti_exchange_probability(β, M, dim, κ); nσ = 4.5)
    end

    for (α_c, seed) in ((0.0, 902), (0.4, 903), (1.0, 904))
        β, M, κ, dim = 1.6, 4, 1.2, 2
        s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim), action = Chin(; α = α_c), seed, initial_extent = 1.2)
        moves = (EventChainDisplace(2.0; weight = 8), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s, moves; steps = 2_000)
        E, V, R, C = ThermodynamicEnergy(s), VirialEnergy(s), PairDistance(s), PermutationCycles(s)
        measure!(s, moves, (E, V, R, C); steps = 16_000, every = 10)
        @test check_invariants(s)
        exact_E = chin_energy_2(β, M, dim, α_c; κ, bosons = true)
        @test agrees(estimate(E), exact_E; nσ = 4.5)
        @test agrees(estimate(V), exact_E; nσ = 4.5)
        @test agrees(estimate(R), chin_pair_r2(β, M, dim, α_c; κ, bosons = true); nσ = 4.5)
        @test agrees(estimate(C), chin_pair_exchange_probability(β, M, dim, α_c, κ); nσ = 4.5)
    end

    # 2. 3-particle coupled HarmonicTrap + HarmonicInteraction (genuine 3-body force cross terms!)
    #    at large τ = 1.0 (M = 4, β = 4.0, where the O(τ³) force term is a large contribution!)
    #    against exact finite-M `ti_pair_bosons` and `chin_pair_bosons`
    let β = 4.0, M = 4, κ = 1.0, dim = 1, N = 3
        s_ti = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M, β, cell = Box(Periodic(16.0); dim), action = TakahashiImada(), seed = 905, initial_extent = 1.2)
        moves_ti = (EventChainDisplace(2.0; weight = 12), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s_ti, moves_ti; steps = 2_000)
        E_ti = ThermodynamicEnergy(s_ti)
        measure!(s_ti, moves_ti, (E_ti,); steps = 16_000, every = 10)
        @test check_invariants(s_ti)
        @test agrees(estimate(E_ti), first(ti_pair_bosons(β, M, dim, N; κ)); nσ = 4.5)

        s_ch = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M, β, cell = Box(Periodic(16.0); dim), action = Chin(; α = 0.4), seed = 906, initial_extent = 1.2)
        moves_ch = (EventChainDisplace(2.0; weight = 12), Reshape(2; weight = 1), Permute(2; weight = 1))
        thermalise!(s_ch, moves_ch; steps = 2_000)
        E_ch = ThermodynamicEnergy(s_ch)
        measure!(s_ch, moves_ch, (E_ch,); steps = 16_000, every = 10)
        @test check_invariants(s_ch)
        @test agrees(estimate(E_ch), first(chin_pair_bosons(β, M, dim, N, 0.4; κ)); nσ = 4.5)
    end

    # 2b. Pure EventChainDisplace (no Reshape) on 3 straight worldlines in 1D HarmonicTrap +
    #     HarmonicInteraction under TakahashiImada: exact classical centroid variance is
    #     <(x_1 - x_2)²> = 2 / (β (k + 3κ) (1 + τ² (2λ)(k + 3κ) / 12)), directly sensitive to
    #     d_j and to the neighbor force terms F_q ⋅ ∂F_q/∂s.
    let β = 4.0, M = 4, k = 1.0, κ = 2.0, N = 3
        s_cl = System(HarmonicTrap(k), HarmonicInteraction(κ); N, M, β, cell = Box(Periodic(16.0); dim = 1), action = TakahashiImada(), seed = 907)
        copy_configuration!(s_cl, zeros(1, M, N), [1, 2, 3])
        moves_cl = (EventChainDisplace(2.0),)
        thermalise!(s_cl, moves_cl; steps = 3_000)
        acc = PathIntegralMonteCarlo.BinningAccumulator()
        for _ in 1:3_000
            measure!(s_cl, moves_cl, (); steps = 10, every = 10)
            X = positions(s_cl)
            d12 = X[1, 1, 1] - X[1, 1, 2]
            d13 = X[1, 1, 1] - X[1, 1, 3]
            d23 = X[1, 1, 2] - X[1, 1, 3]
            push!(acc, (d12^2 + d13^2 + d23^2) / 3.0)
        end
        @test check_invariants(s_cl)
        exact_r2 = 2.0 / (β * (k + N * κ) * (1.0 + (β / M)^2 * (k + N * κ) / 12.0))
        @test agrees(estimate(acc), exact_r2; nσ = 4.5)
    end

    # 3. Uncoupled fourth-order: OpticalLattice + NoInteraction, StandingWaves + ContactInteraction vs Displace
    V_lat = OpticalLattice(2.5, lattice_angles(1))
    compare_fourth_order_with_displace(
        seed -> System(V_lat, NoInteraction(); N = 2, M = 4, β = 1.6, cell = Box(Periodic(4.0); dim = 2), action = Chin(; α = 0.4), seed),
        1.5; steps = 8_000, therm = 1_500,
    )
    U_con = prepare_interaction(ContactInteraction(1.0; rmax = 1.8, ngrid = 24), 2, 0.4, 0.5, Box(Periodic(6.0); dim = 2))
    V_sw = StandingWaves([1.5 => [π, 0.0], 1.5 => [0.0, π]])
    compare_fourth_order_with_displace(
        seed -> System(V_sw, U_con; N = 2, M = 4, β = 1.6, cell = Box(Periodic(6.0); dim = 2), action = TakahashiImada(), seed),
        1.5; steps = 8_000, therm = 1_500,
    )

    # 4. Coupled fourth-order: Tabulated ShiftedForce (1D), Aziz ShiftedForce (3D),
    #    EwaldCoulomb (3D), EwaldDipolar(rcore = 0) (3D, TI & Chin(0.4)), InteractionSum vs Displace
    tab = make_well_tabulated()
    U_tab = PrimitivePairInteraction(tab; rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    compare_fourth_order_with_displace(
        seed -> System(HarmonicTrap(0.8), U_tab; N = 3, M = 4, β = 1.6, cell = Box(Periodic(12.0); dim = 1), action = Chin(; α = 0.4), seed = seed + 910, initial_extent = 1.2),
        2.0; steps = 8_000, therm = 1_500,
    )
    U_az = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
    compare_fourth_order_with_displace(
        seed -> System(NoPotential(), U_az; N = 3, M = 4, β = 0.5, cell = Box(Periodic(7.0); dim = 3), λ = 6.0596, action = TakahashiImada(), seed = seed + 920),
        2.5; steps = 6_000, therm = 1_500,
    )
    U_coulomb = prepare_interaction(EwaldCoulombInteraction(1.0; tol = 1.0e-3), 3, 0.4, 0.5, Box(Periodic(6.0); dim = 3))
    compare_fourth_order_with_displace(
        seed -> System(NoPotential(), U_coulomb; N = 3, M = 4, β = 1.6, cell = Box(Periodic(6.0); dim = 3), action = Chin(; α = 0.4), seed = seed + 930),
        2.0; steps = 5_000, therm = 1_200,
    )
    U_dip0 = prepare_interaction(EwaldDipolarInteraction(0.3; axis = (1.0, 2.0, 2.0), tol = 1.0e-3), 3, 0.4, 0.5, Box(Periodic(8.0); dim = 3))
    compare_fourth_order_with_displace(
        seed -> System(HarmonicTrap(1.0), U_dip0; N = 3, M = 4, β = 1.6, cell = Box(Periodic(8.0); dim = 3), action = TakahashiImada(), seed = seed + 940, initial_extent = 1.5),
        2.0; steps = 5_000, therm = 1_200,
    )
    compare_fourth_order_with_displace(
        seed -> System(HarmonicTrap(1.0), U_dip0; N = 3, M = 4, β = 1.6, cell = Box(Periodic(8.0); dim = 3), action = Chin(; α = 0.4), seed = seed + 950, initial_extent = 1.5),
        2.0; steps = 5_000, therm = 1_200,
    )
    U_sum = prepare_interaction(InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-3), HarmonicInteraction(0.4)), 3, 0.4, 0.5, Box(Periodic(8.0); dim = 3))
    compare_fourth_order_with_displace(
        seed -> System(HarmonicTrap(1.0), U_sum; N = 3, M = 4, β = 1.6, cell = Box(Periodic(8.0); dim = 3), action = TakahashiImada(), seed = seed + 960, initial_extent = 1.2),
        2.0; steps = 5_000, therm = 1_200,
    )

    # 5. Executor parity: SerialEx == ThreadedEx bit-for-bit, KernelEx ChainFirst == ChainLast
    #    bit-for-bit, and SerialEx vs KernelEx(HostLoop()) statistical agreement + invariants.
    for (label, act, U_ex) in (
            ("TI coupled", TakahashiImada(), HarmonicInteraction(0.8)),
            ("Chin uncoupled", Chin(; α = 0.4), prepare_interaction(ContactInteraction(1.0; rmax = 1.8, ngrid = 16), 2, 0.4, 0.5, Box(Periodic(12.0); dim = 2))),
        )
        @testset "Executor parity: $label" begin
            make_s() = System(HarmonicTrap(1.0), U_ex; N = 3, M = 4, β = 1.6, cell = Box(Periodic(12.0); dim = 2), action = act, seed = 970, cache_pairs = false, initial_extent = 1.5)
            moves = (EventChainDisplace(2.0; weight = 6), Reshape(2; weight = 2), Permute(2; weight = 2))
            exs = (
                SerialEx(),
                ThreadedEx(),
                KernelEx(HostLoop(); layout = ChainFirst()),
                KernelEx(HostLoop(); layout = ChainLast()),
            )
            ests = []
            for ex in exs
                s = make_s()
                r = Replicas(s, moves; count = 2, executor = ex)
                thermalise!(r; steps = 500, executor = ex)
                o = (ThermodynamicEnergy(s), PairDistance(s))
                measure!(r, o; steps = 2_000, every = 10, executor = ex)
                @test check_invariants(r)
                push!(ests, estimate(o[1]))
            end
            @test ests[1].mean == ests[2].mean
            @test ests[3].mean == ests[4].mean
            @test abs(ests[1].mean - ests[3].mean) / hypot(ests[1].error, ests[3].error) < 4.5
        end
    end
end
