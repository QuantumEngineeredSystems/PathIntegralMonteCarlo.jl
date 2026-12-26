# CentroidVirialEnergy: compatibility, exact finite-M agreement in periodic boxes
# (with permutations and winding), optical lattices, traps with pair interactions,
# Takahashi-Imada fourth-order action, grand-canonical ensemble, variance reduction
# at large M, and replica pooling.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: observe!, AbstractPairPotential, pair_potential, observable_sample_and_derivative, potential_and_gradient!, hessian!, copy_configuration!, LinkImages, image_link
using Random: Random, randn!
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))
include(joinpath(@__DIR__, "..", "helpers", "replicas.jl"))

struct NoGradPairPotential <: AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::NoGradPairPotential, r::Float64) = exp(-r^2)

@testset "CentroidVirialEnergy compatibility and boundary checks" begin
    # Periodic box without confinement works (unlike VirialEnergy).
    free = System(NoPotential(); N = 2, M = 16, β = 1.0, L = 4.0, seed = 1)
    @test CentroidVirialEnergy(free) isa CentroidVirialEnergy

    # Periodic optical lattice works (unlike VirialEnergy).
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    lat = System(V; N = 2, M = 16, β = 1.0, L = 4.0, seed = 1)
    @test CentroidVirialEnergy(lat) isa CentroidVirialEnergy

    # A box of a few link widths is admitted: the estimator takes the mean over the images of the links.
    coarse = System(NoPotential(); N = 2, M = 4, β = 0.5, L = 2.0, dim = 2, seed = 1)
    @test CentroidVirialEnergy(coarse) isa CentroidVirialEnergy

    # Coupled pair forces need the pair potential to vanish before L/2, or a box of eight link widths: the squared force
    # jumps where a pair separation crosses half the box (docs/derivations.md §9.1).
    harmonic(L; action) = System(NoPotential(), HarmonicInteraction(1.0); N = 3, M = 3, β = 2.0, L, dim = 2, action, seed = 1)
    @test CentroidVirialEnergy(harmonic(4.0; action = Primitive())) isa CentroidVirialEnergy
    @test CentroidVirialEnergy(harmonic(8 * sqrt(2 * 0.5 * 2.0 / 3) * (1 + 1.0e-9); action = TakahashiImada())) isa CentroidVirialEnergy
    err = try
        CentroidVirialEnergy(harmonic(4.0; action = TakahashiImada()))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("the squared force jumps where a pair separation crosses half the box", err.msg)
    @test occursin("needs L ≥ 8√(2λτ)", err.msg)
    short = PrimitivePairInteraction(AzizPotential(); rmax = 2.9, cutoff = CutoffMode.ShiftedForce)
    λ_he, τ_he = 6.0596, 0.5 / 6
    @test CentroidVirialEnergy(System(NoPotential(), short; N = 2, M = 6, β = 0.5, L = 6 * sqrt(2 * λ_he * τ_he), dim = 3, λ = λ_he, action = TakahashiImada(), seed = 1)) isa CentroidVirialEnergy
    @test_throws ArgumentError CentroidVirialEnergy(System(NoPotential(), short; N = 2, M = 6, β = 0.5, L = 5.0, dim = 3, λ = λ_he, action = TakahashiImada(), seed = 1))

    # Interactions without pair_gradient/pair_action_gradients or with a boundary discontinuity at rmax throw.
    contact_cut = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 1.0, ngrid = 16); N = 2, M = 8, β = 1.0, L = 12.0, seed = 1, initial_extent = 2.0)
    @test_throws ArgumentError CentroidVirialEnergy(contact_cut)
    contact_smooth = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 3.0, ngrid = 32); N = 2, M = 8, β = 1.0, L = 14.0, seed = 1, initial_extent = 2.0)
    @test CentroidVirialEnergy(contact_smooth) isa CentroidVirialEnergy
    @test VirialEnergy(contact_smooth) isa VirialEnergy
    aziz_hard = System(NoPotential(), PrimitivePairInteraction(AzizPotential(); rmax = 3.5); N = 2, M = 20, β = 0.5, L = 8.0, dim = 3, λ = 6.0596, seed = 1)
    @test_throws ArgumentError CentroidVirialEnergy(aziz_hard)
    @test_throws ArgumentError VirialEnergy(System(HarmonicTrap(1.0), PrimitivePairInteraction(AzizPotential(); rmax = 3.5); N = 2, M = 20, β = 0.5, L = 24.0, dim = 3, λ = 6.0596, seed = 1, initial_extent = 1.0))

    # Shifted-force PrimitivePairInteraction enables CentroidVirialEnergy, VirialEnergy and TakahashiImada.
    aziz_sf_u = PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.ShiftedForce)
    aziz_sf = System(NoPotential(), aziz_sf_u; N = 2, M = 20, β = 0.5, L = 8.0, dim = 3, λ = 6.0596, seed = 1)
    @test CentroidVirialEnergy(aziz_sf) isa CentroidVirialEnergy
    aziz_sf_ti = System(NoPotential(), aziz_sf_u; N = 2, M = 20, β = 0.5, L = 8.0, dim = 3, λ = 6.0596, action = TakahashiImada(), seed = 1)
    @test CentroidVirialEnergy(aziz_sf_ti) isa CentroidVirialEnergy
    aziz_sf_trap = System(HarmonicTrap(1.0), aziz_sf_u; N = 2, M = 20, β = 0.5, L = 24.0, dim = 3, λ = 6.0596, seed = 1, initial_extent = 1.0)
    @test VirialEnergy(aziz_sf_trap) isa VirialEnergy

    # Shifted-force cutoff rejects pair potentials without pair_potential_derivative.
    @test_throws ArgumentError PrimitivePairInteraction(NoGradPairPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)

    # Mismatched system passed to measure! or observe! is rejected safely.
    ec = CentroidVirialEnergy(free)
    other_M = System(NoPotential(); N = 2, M = 20, β = 1.0, L = 4.0, seed = 1)
    @test_throws ArgumentError measure!(other_M, (Displace(0.5),), (ec,); steps = 10)
    other_N = System(NoPotential(); N = 4, M = 16, β = 1.0, L = 4.0, seed = 1)
    @test_throws BoundsError observe!(ec, other_N)
    @test_throws ArgumentError estimate(CentroidVirialEnergy(free))
end

@testset "CentroidVirialEnergy: free bosons in a periodic box with winding and permutations" begin
    N, M, β, L, λ = 4, 16, 1.0, 4.0, 0.5
    exact, _ = free_bosons(β, L, λ, 2, N)
    for (name, build, seed) in (("canonical", canonical_moves, 41), ("worm", worm_moves, 42))
        s = System(NoPotential(); N, M, β, L, λ, seed)
        Et, Ec = sample!(
            s, build(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
            thermalisation = 15_000, steps = 150_000,
        )
        et, ec = estimate(Et), estimate(Ec)
        @test agrees(et, exact)
        @test agrees(ec, exact)
        # Centroid virial eliminates the O(M) kinetic variance.
        @test ec.error < et.error / 2
    end
end

@testset "CentroidVirialEnergy: single free particle on a winding ring" begin
    M, β, L, λ = 16, 1.0, 2.0, 0.5
    s = System(NoPotential(); N = 1, M, β, L, λ, dim = 1, seed = 43)
    Et, Ec = sample!(
        s, (Displace(0.5), Reshape(12)), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 10_000, steps = 150_000,
    )
    exact, _ = free_bosons(β, L, λ, 1, 1)
    @test agrees(estimate(Et), exact)
    @test agrees(estimate(Ec), exact)
    @test estimate(Ec).error < estimate(Et).error / 2
end

@testset "CentroidVirialEnergy: trapped interacting bosons (Primitive and TakahashiImada)" begin
    # Primitive action with HarmonicTrap + HarmonicInteraction against exact finite-M energy.
    N, M, β, κ = 2, 10, 1.0, 2.0
    exact_prim = exact_energy_2(β, M, 2; κ, bosons = true)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M, β, L = 16.0, seed = 44, initial_extent = 2.0)
    Et, Ev, Ec = sample!(
        s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 15_000, steps = 150_000,
    )
    @test agrees(estimate(Et), exact_prim)
    @test agrees(estimate(Ev), exact_prim)
    @test agrees(estimate(Ec), exact_prim)

    # TakahashiImada with coupled pair forces (HarmonicTrap + HarmonicInteraction).
    s_ti = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 8, β = 2.0, L = 16.0, action = TakahashiImada(), seed = 45, initial_extent = 2.0)
    Et_ti, Ev_ti, Ec_ti = sample!(
        s_ti, (Displace(1.0), Reshape(4), Permute(4)), (ThermodynamicEnergy(s_ti), VirialEnergy(s_ti), CentroidVirialEnergy(s_ti));
        thermalisation = 15_000, steps = 150_000,
    )
    et_ti, ev_ti, ec_ti = estimate(Et_ti), estimate(Ev_ti), estimate(Ec_ti)
    @test abs(ec_ti.mean - ev_ti.mean) < 4 * hypot(ec_ti.error, ev_ti.error)
    @test abs(ec_ti.mean - et_ti.mean) < 4 * hypot(ec_ti.error, et_ti.error)
end

@testset "CentroidVirialEnergy under Chin: two weight sets of one formula, α = $α" for α in (0.0, 0.3)
    # Two bosons with HarmonicInteraction (coupled pair forces) against the exact finite-M energy of the Chin action
    β, M, κ = 3.0, 6, 1.5
    s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, L = 40.0, dim = 2, action = Chin(; α), seed = 2391, initial_extent = 2.0)
    Et, Ec = sample!(s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s)); thermalisation = 30_000, steps = 800_000)
    exact = chin_energy_2(β, M, 2, α; κ, bosons = true)
    @info "Chin centroid virial, pair in a trap" α exact Et = estimate(Et) Ec = estimate(Ec)
    @test agrees(estimate(Et), exact)
    @test agrees(estimate(Ec), exact)
    # Two ideal bosons in the trap (the bead term alone, no coupled forces)
    s0 = System(HarmonicTrap(1.0); N = 2, M, β, L = 40.0, dim = 2, action = Chin(; α), seed = 2392, initial_extent = 2.0)
    E0, = sample!(s0, canonical_moves(s0), (CentroidVirialEnergy(s0),); thermalisation = 30_000, steps = 600_000)
    @test agrees(estimate(E0), chin_energy_2bosons(β, M, 2, α))
end

@testset "CentroidVirialEnergy: periodic optical lattice (Primitive and TakahashiImada) and variance reduction" begin
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    # Primitive at M = 64: VirialEnergy is unavailable, CentroidVirialEnergy cuts error dramatically.
    s = System(V; N = 4, M = 64, β = 2.0, L = 4.0, seed = 46)
    @test_throws ArgumentError VirialEnergy(s)
    Et, Ec = sample!(
        s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 10_000, steps = 100_000,
    )
    et, ec = estimate(Et), estimate(Ec)
    @test abs(ec.mean - et.mean) < 4 * hypot(ec.error, et.error)
    @test ec.error < et.error / 3

    # TakahashiImada in a periodic optical lattice.
    s_ti = System(V; N = 4, M = 16, β = 2.0, L = 4.0, action = TakahashiImada(), seed = 47)
    Et_ti, Ec_ti = sample!(
        s_ti, canonical_moves(s_ti), (ThermodynamicEnergy(s_ti), CentroidVirialEnergy(s_ti));
        thermalisation = 10_000, steps = 100_000,
    )
    et_ti, ec_ti = estimate(Et_ti), estimate(Ec_ti)
    @test abs(ec_ti.mean - et_ti.mean) < 4 * hypot(ec_ti.error, et_ti.error)
    @test ec_ti.error < et_ti.error
end

@testset "CentroidVirialEnergy: grand-canonical ensemble including N = 0" begin
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    s = System(V; N = 2, M = 16, β = 2.0, L = 4.0, seed = 48, ensemble = GrandCanonical(0.75; capacity = 8))
    Et, Ec = sample!(
        s, worm_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 15_000, steps = 120_000,
    )
    et_gc, ec_gc = estimate(Et), estimate(Ec)
    @test abs(ec_gc.mean - et_gc.mean) < 4 * hypot(ec_gc.error, et_gc.error)
end

@testset "CentroidVirialEnergy: replicas pooling (SerialEx vs ThreadedEx)" begin
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    s = System(V; N = 4, M = 16, β = 1.0, L = 4.0, seed = 49)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 5_000)
    r_serial = Replicas(s, moves; count = 4, executor = SerialEx())
    r_threaded = Replicas(s, moves; count = 4, executor = ThreadedEx())
    o_serial = (CentroidVirialEnergy(s),)
    o_threaded = (CentroidVirialEnergy(s),)
    measure!(r_serial, o_serial; steps = 5_000)
    measure!(r_threaded, o_threaded; steps = 5_000)
    @test estimate(o_serial[1]) == estimate(o_threaded[1])
    @test sample_count(o_serial[1]) == sample_count(o_threaded[1])
    @test replica_error(o_serial[1]) == replica_error(o_threaded[1])
    @test replica_error(o_serial[1]) > 0
end

@testset "CentroidVirialEnergy: 3D bulk He-4 Aziz shifted-force across M" begin
    # Bulk 4He density n = 0.02198 A^-3, N = 8, L = (N/n)^(1/3) ≈ 7.14 A, rmax = L/2.
    # Hard truncation has ~3.9 K/particle virial bias; C^1 shifted-force eliminates it completely.
    N, n_dens, β, λ = 8, 0.02198, 0.5, 6.0596
    L = (N / n_dens)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = L / 2, cutoff = CutoffMode.ShiftedForce)
    for (idx, M) in enumerate((20, 60))
        s = System(NoPotential(), U; N, M, β, L, dim = 3, λ, seed = 100 + idx)
        Et, Ec = sample!(
            s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
            thermalisation = 10_000, steps = 80_000,
        )
        et, ec = estimate(Et), estimate(Ec)
        @test abs(ec.mean - et.mean) < 4 * hypot(ec.error, et.error)
        # Variance reduction grows with M.
        if M >= 40
            @test ec.error < et.error
        end
    end
end

@testset "CentroidVirialEnergy: 3D bulk He-4 Aziz shifted-force TakahashiImada" begin
    N, n_dens, β, λ = 4, 0.02198, 0.5, 6.0596
    L = (N / n_dens)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = L / 2, cutoff = CutoffMode.ShiftedForce)
    s = System(NoPotential(), U; N, M = 20, β, L, dim = 3, λ, action = TakahashiImada(), seed = 110)
    Et, Ec = sample!(
        s, canonical_moves(s), (ThermodynamicEnergy(s), CentroidVirialEnergy(s));
        thermalisation = 10_000, steps = 40_000,
    )
    et, ec = estimate(Et), estimate(Ec)
    @test abs(ec.mean - et.mean) < 4 * hypot(ec.error, et.error)
end

@testset "CentroidVirialEnergy: cache_pairs = true vs false equivalence on bulk He-4" begin
    N, n_dens, β, λ = 8, 0.02198, 0.5, 6.0596
    L = (N / n_dens)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = L / 2, cutoff = CutoffMode.ShiftedForce)
    s_cached = System(NoPotential(), U; N, M = 20, β, L, dim = 3, λ, seed = 120, cache_pairs = true)
    s_sparse = System(NoPotential(), U; N, M = 20, β, L, dim = 3, λ, seed = 120, cache_pairs = false)
    m_cached, m_sparse = canonical_moves(s_cached), canonical_moves(s_sparse)
    thermalise!(s_cached, m_cached; steps = 5_000)
    thermalise!(s_sparse, m_sparse; steps = 5_000)
    e_cached, e_sparse = CentroidVirialEnergy(s_cached), CentroidVirialEnergy(s_sparse)
    measure!(s_cached, m_cached, (e_cached,); steps = 5_000)
    measure!(s_sparse, m_sparse, (e_sparse,); steps = 5_000)
    @test estimate(e_cached).mean ≈ estimate(e_sparse).mean rtol = 1.0e-12
    @test estimate(e_cached).error ≈ estimate(e_sparse).error rtol = 1.0e-12
end

# The centroid virial and the thermodynamic energy are two estimators of one energy at fixed M, so their
# per-sample difference has zero mean (docs/derivations.md §9.1, §34); it is sampled on the same chain, which
# makes its error far smaller than that of either energy. Helium with the cutoff at 2.5 Å, inside the range of
# the potential's minimum, so that the pairs cross it often: the pair term of the estimator is then exercised
# at the cutoff and on both sides of it. 10⁵ samples give an error of 0.8 to 1.5 K, against 27 K when the pair
# potential is not shifted and 45 K when its force is not (30 errors each).
@testset "CentroidVirialEnergy minus ThermodynamicEnergy: paired difference at the cutoff of bulk He-4" begin
    N, n_dens, β, λ, M = 8, 0.02198, 0.5, 6.0596, 10
    L = (N / n_dens)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    s = System(NoPotential(), U; N, M, β, L, dim = 3, λ, seed = 130)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 10_000)
    cycles, et, ec = PermutationCycles(s), ThermodynamicEnergy(s), CentroidVirialEnergy(s)
    sample(o) = first(observable_sample_and_derivative(o, s, Parameter.ChemicalPotential))
    paired = PathIntegralMonteCarlo.BinningAccumulator()
    for _ in 1:100_000
        measure!(s, moves, (cycles,); steps = 10, every = 10)
        push!(paired, sample(ec) - sample(et))
    end
    d = estimate(paired)
    @test d.effective_samples >= 200
    @test abs(d.mean) < 4 * d.error
end

# The centroid virial is the conditional expectation, given the positions on the torus, of its form in the unwrapped
# links (docs/derivations.md §9.1): the images of a link are independent given the positions, the estimator is linear
# in the unwrapped links except for the squared winding, so it takes the mean link and adds the variance of the images
# to the squared winding. Checked against the sum over the images n ∈ {-1, 0, 1} of every link coordinate whose images
# weigh (more than e⁻²⁷·⁶ of the link) of the estimator written from the derivation in the unwrapped links, with the
# weight of the links as the only weight of the images, for paths with links of 0.45 L and 0.475 L.
mi(x, L) = x - L * round(x / L)

# the beads of the cycle of `p0` in the order of its links
function cycle_beads(next, M, p0)
    beads, p = Tuple{Int, Int}[], p0
    while true
        append!(beads, ((p, j) for j in 1:M))
        p = next[p]
        p == p0 && break
    end
    return beads
end

# f(y) of the derivation for the links `links[c][a, k]` of the cycles `cycles[c]`, window 0 (the full cycle) or W
function unwrapped_energy(s_data, cycles, links, window)
    (; x, V, κ, action, L, λ, β) = s_data
    d, M, N = size(x)
    τ = β / M
    δR = zeros(d, M, N)
    e = 0.0
    for (c, beads) in enumerate(cycles)
        LC = length(beads)
        R = zeros(d, 2LC + 1)
        for k in 1:(2LC), a in 1:d
            R[a, k + 1] = R[a, k] + links[c][a, (k - 1) % LC + 1]
        end
        if window == 0
            WL = R[:, LC + 1]
            e += d / (2β) - sum(abs2, WL) / (4λ * β^2 * (LC ÷ M))
            u = [R[a, k] - (k - 1) / LC * WL[a] for a in 1:d, k in 1:LC]
            u .-= sum(u; dims = 2) ./ LC
            for k in 1:LC
                δR[:, beads[k][2], beads[k][1]] = u[:, k]
            end
        else
            e += d * (LC ÷ M) / (2 * window * τ)
            for k in 1:LC
                e -= sum((R[:, k + window] .- R[:, k]) .* (R[:, k + 1] .- R[:, k])) / (4λ * window * τ^2 * M)
                δR[:, beads[k][2], beads[k][1]] = R[:, k] .- sum(R[:, k + m] for m in 0:(window - 1)) ./ window
            end
        end
    end
    g, H = zeros(d), zeros(d, d)
    pot = 0.0
    for p in 1:N, j in 1:M
        v = potential_and_gradient!(g, V, x[:, j, p])
        pot += v + sum(δR[:, j, p] .* g) / 2
        if action isa TakahashiImada
            hessian!(H, V, x[:, j, p])
            pot += τ^2 * λ / 4 * sum(abs2, g) + τ^2 * λ / 12 * sum(δR[:, j, p] .* (H * g))
        end
    end
    if κ != 0
        for p in 1:N, q in (p + 1):N, j in 1:M
            r = [mi(x[a, j, p] - x[a, j, q], L) for a in 1:d]
            pot += κ * sum(abs2, r) / 2 + κ * sum((δR[:, j, p] .- δR[:, j, q]) .* r) / 2
        end
    end
    return e + pot / M
end

# The weighted mean of `unwrapped_energy` over the images of the links
function enumerated_energy(x, next; V, κ, action, L, λ, β, window)
    d, M, N = size(x)
    s_data = (; x, V, κ, action, L, λ, β)
    c = 1 / (4λ * β / M)
    cycles, seen = Vector{Vector{Tuple{Int, Int}}}(), falses(N)
    for p0 in 1:N
        seen[p0] && continue
        beads = cycle_beads(next, M, p0)
        seen[first.(beads)] .= true
        push!(cycles, beads)
    end
    minimum_links = [zeros(d, length(b)) for b in cycles]
    for (cy, beads) in enumerate(cycles), k in eachindex(beads), a in 1:d
        (p, j), (q, i) = beads[k], beads[k % length(beads) + 1]
        minimum_links[cy][a, k] = mi(x[a, i, q] - x[a, j, p], L)
    end
    active = [(cy, a, k) for cy in eachindex(cycles) for k in eachindex(cycles[cy]) for a in 1:d if c * L * (L - 2abs(minimum_links[cy][a, k])) < 27.6]
    n = fill(-1, length(active))
    total, norm = 0.0, 0.0
    while true
        links = [copy(l) for l in minimum_links]
        for (i, (cy, a, k)) in enumerate(active)
            links[cy][a, k] += n[i] * L
        end
        w = exp(-c * sum(l -> sum(abs2, l), links))
        total += w * unwrapped_energy(s_data, cycles, links, window)
        norm += w
        i = 1
        while i <= length(active) && n[i] == 1
            n[i] = -1
            i += 1
        end
        i > length(active) && break
        n[i] += 1
    end
    return total / norm, length(active)
end

@testset "CentroidVirialEnergy: the mean over the images of the links, by enumeration" begin
    λ, β, M = 0.5, 0.75, 3
    L = 8 * sqrt(2λ * β / M)
    lattice = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    # d = 2: two particles in an exchange cycle, links of 0.45 L (x of bead 2 of particle 1) and 0.475 L (y of the exchange link)
    x2 = zeros(2, M, 2)
    x2[:, 1, 1] = [0.1, 0.2]; x2[:, 2, 1] = [1.9, 0.5]; x2[:, 3, 1] = [1.6, -0.1]
    x2[:, 1, 2] = [1.2, 0.3]; x2[:, 2, 2] = [0.6, -0.6]; x2[:, 3, 2] = [0.4, -1.7]
    @test mi(x2[2, 1, 1] - x2[2, 3, 2], L) ≈ 1.9
    # d = 1: a cycle of three particles
    x3 = zeros(1, M, 3)
    x3[1, :, 1] = [0.0, 1.9, 1.2]; x3[1, :, 2] = [0.8, -0.5, 1.4]; x3[1, :, 3] = [-1.7, 0.3, 0.9]
    cases = (
        ("exchange, lattice", x2, [2, 1], lattice, 0.0, Primitive(), 0),
        ("exchange, lattice and pair", x2, [2, 1], lattice, 0.7, Primitive(), 0),
        ("exchange, pair", x2, [2, 1], NoPotential(), 0.7, Primitive(), 0),
        ("two cycles, lattice and pair", x2, [1, 2], lattice, 0.7, Primitive(), 0),
        ("exchange, lattice, TakahashiImada", x2, [2, 1], lattice, 0.0, TakahashiImada(), 0),
        ("exchange, lattice and pair, window 1", x2, [2, 1], lattice, 0.7, Primitive(), 1),
        ("exchange, lattice and pair, window 2", x2, [2, 1], lattice, 0.7, Primitive(), 2),
        ("exchange, lattice and pair, window 3", x2, [2, 1], lattice, 0.7, Primitive(), 3),
        ("3-cycle, pair", x3, [2, 3, 1], NoPotential(), 0.7, Primitive(), 0),
        ("3-cycle, pair, window 2", x3, [2, 3, 1], NoPotential(), 0.7, Primitive(), 2),
    )
    for (name, x, next, V, κ, action, window) in cases
        d, _, N = size(x)
        s = System(V, κ == 0 ? NoInteraction() : HarmonicInteraction(κ); N, M, β, L, λ, dim = d, action, seed = 1)
        copy_configuration!(s, x, next)
        sample = first(observable_sample_and_derivative(CentroidVirialEnergy(s; window), s, Parameter.ChemicalPotential))
        reference, weighing = enumerated_energy(x, next; V, κ, action, L, λ, β, window)
        @testset "$name" begin
            @test weighing >= 8
            @test sample ≈ reference rtol = 1.0e-9 atol = 1.0e-9
        end
    end
end

# Mean and variance of the unwrapped link over the images, against the sum over |n| ≤ 30 in 400 bits, where the weights of
# the images underflow in double precision for c L² beyond 745 and the two nearest ones for a link near L/2; a variance below
# 10⁻²⁰⁰ is a weight in the subnormal range and is taken as zero.
@testset "image_link: mean and variance of a link over its images, c L² from 1 to 2000" begin
    function image_sum(Δ, L, c)
        setprecision(BigFloat, 400) do
            X = [BigFloat(Δ) + n * BigFloat(L) for n in -30:30]
            w = [exp(-BigFloat(c) * x^2) for x in X]
            m = sum(w .* X) / sum(w)
            return Float64(m), Float64(sum(w .* (X .- m) .^ 2) / sum(w))
        end
    end
    L = 1.7
    for cL² in (1.0, 2.0, 5.0, 10.0, 19.0, 19.99, 20.0, 21.0, 40.0, 100.0, 380.0, 400.0, 745.0, 1000.0, 2000.0), f in -0.5:0.01:0.5
        c, Δ = cL² / L^2, f * L
        m, v = image_link(LinkImages(L, c), Δ)
        mean, variance = image_sum(Δ, L, c)
        @test isfinite(m) && isfinite(v)
        @test m ≈ mean rtol = 1.0e-11 atol = 1.0e-13 * L
        @test v ≈ variance rtol = 1.0e-8 atol = 1.0e-200
    end
end

# A box of 20 link widths: the pass that takes every link at its minimum image runs first (the radius of the links that
# have no other image is 0.4 L), and it is kept for links of 0.38 L and dropped for a link of 0.47 L, whose second image
# weighs exp(-c L² 0.06) = 6·10⁻⁶ of the first.
@testset "CentroidVirialEnergy: minimum-image pass and its fallback in a box of 20 link widths, $name" for (name, f) in (("links at 0.38 L", 0.38), ("a link at 0.47 L", 0.47))
    λ, β, M = 0.5, 0.75, 3
    L = 20 * sqrt(2λ * β / M)
    lattice = OpticalLattice(L, lattice_angles(1); scale = 0.5)
    x1 = zeros(2, M, 1) # one particle: links f L, f L, then the rest of the loop
    x1[1, :, 1] = [0.1, 0.1 + f * L, 0.1 + 2f * L]; x1[2, :, 1] = [0.2, -0.3, 0.4]
    x2 = zeros(2, M, 2) # two particles, an exchange cycle of six links and two cycles of three
    x2[1, :, 1] = [0.3, 0.3 + f * L, 0.3 + 2f * L]; x2[2, :, 1] = [0.2, 0.5, -0.1]
    x2[1, :, 2] = [-1.1, 0.4, 1.9]; x2[2, :, 2] = [0.6, f * L - 0.3, -0.7]
    cases = (
        ("one particle", x1, [1], lattice, 0.0),
        ("exchange, lattice and pair", x2, [2, 1], lattice, 0.7),
        ("two cycles, lattice and pair", x2, [1, 2], lattice, 0.7),
    )
    for (case, x, next, V, κ) in cases, window in (0, 1, 3, M)
        d, _, N = size(x)
        s = System(V, κ == 0 ? NoInteraction() : HarmonicInteraction(κ); N, M, β, L, λ, dim = d, action = Primitive(), seed = 1)
        copy_configuration!(s, x, next)
        sample = first(observable_sample_and_derivative(CentroidVirialEnergy(s; window), s, Parameter.ChemicalPotential))
        reference, _ = enumerated_energy(x, next; V, κ, action = Primitive(), L, λ, β, window)
        @test sample ≈ reference rtol = 1.0e-9 atol = 1.0e-9
    end
end

# Free particle, i.i.d. paths of the covering space: a winding W per coordinate with the weight exp(-W²L²/4λβ) and a Brownian
# bridge round it. With the true winding the energy of a free particle is d/(2β) - |W L|²/(4λβ²) at every M, so the paired
# difference of the estimator and of that value has no autocorrelation and zero mean for the estimator that takes the mean
# over the images; with the minimum-image winding it is +0.9·10⁻³ at a box of eight link widths √(2λτ), seven errors of
# the first test below (4·10⁶ paths), and +0.12 and +1.06 at five and three widths, 34 and 196 errors of the other two
# (2·10⁵ paths). The estimator without the variance of the images or without their mean differs by the same amounts or more.
function covering_space_difference(n, width; M = 10, β = 0.5, λ = 6.0596, d = 3)
    τ = β / M
    σ2 = 2 * λ * τ
    L = width * sqrt(σ2)
    rng = Random.Xoshiro(7)
    s = System(NoPotential(); N = 1, M, β, L, λ, dim = d, seed = 1)
    e = CentroidVirialEnergy(s)
    windings = -12:12
    cw = cumsum([exp(-(W * L)^2 / (4λ * β)) for W in windings])
    cw ./= cw[end]
    c = L^2 / (4λ * β^2)
    r, z, next = zeros(d, M, 1), zeros(M), [1]
    paired = PathIntegralMonteCarlo.BinningAccumulator()
    for _ in 1:n
        w2 = 0.0
        for a in 1:d
            W = windings[searchsortedfirst(cw, rand(rng))]
            w2 += W^2
            randn!(rng, z)
            z .*= sqrt(σ2)
            z .-= sum(z) / M
            pos = rand(rng) * L
            for j in 1:M
                r[a, j, 1] = pos
                pos += W * L / M + z[j]
            end
        end
        copy_configuration!(s, r, next)
        push!(paired, first(observable_sample_and_derivative(e, s, Parameter.ChemicalPotential)) - (d / (2β) - c * w2))
    end
    return estimate(paired)
end

@testset "CentroidVirialEnergy: free particle in a box of $width link widths, i.i.d. paths with winding" for (width, n, error) in ((8.0, 4_000_000, 1.6e-4), (5.0, 200_000, 5.0e-3), (3.0, 200_000, 8.0e-3))
    est = covering_space_difference(n, width)
    @test abs(est.mean) < 4 * est.error
    @test est.error < error
end
