# Rectangular all-periodic cells and per-axis observables (ADR 0164).
# Self-contained, public-API-only verification of exact finite-M thermodynamics and winding
# tensors on orthorhombic tori, derivative oracles, move detailed/global balance, per-axis
# cell-list parity, reciprocal-space observables, state I/O, and refusals.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo:
    CellPath, HostLoop, Solo,
    accept!, box_length, cells_ready, check_invariants, is_all_periodic, is_cubic, is_periodic,
    is_possible, log_acceptance, log_ratios, log_weight, near_worldlines, observe!,
    interaction_tail_energy, pair_action_derivative_vec,
    partner_candidates, prepare_interaction, propose!, reject!, slab_candidates, system_facts,
    volume

struct RectSoftPair <: PathIntegralMonteCarlo.AbstractPairPotential
    V0::Float64
    σ::Float64
end
PathIntegralMonteCarlo.pair_potential(V::RectSoftPair, r::Float64) = V.V0 * exp(-r^2 / (2 * V.σ^2))
PathIntegralMonteCarlo.pair_potential_derivative(V::RectSoftPair, r::Float64) = -(r / V.σ^2) * V.V0 * exp(-r^2 / (2 * V.σ^2))
PathIntegralMonteCarlo.pair_potential_second_derivative(V::RectSoftPair, r::Float64) = ((r^2 / V.σ^2) - 1.0) / V.σ^2 * V.V0 * exp(-r^2 / (2 * V.σ^2))
PathIntegralMonteCarlo.has_gradient(::RectSoftPair) = true
PathIntegralMonteCarlo.has_hessian(::RectSoftPair) = true

# Exact finite-M (= exact continuum for free bosons) partition function, energy, per-axis
# mean square winding ⟨W_d²⟩, and per-axis superfluid fraction on a rectangular 2D torus
# with sides (Lx, Ly) by the exact Landsberg cycle recursion.
function exact_free_bosons_rect2d(N::Int, Lx::Float64, Ly::Float64, β::Float64, λ::Float64)
    # 1D single-cycle trace Z_1(l; L), its β-derivative, and its winding second moment A_1(l; L)
    function trace_1d(l::Int, L::Float64)
        nmax = max(20, ceil(Int, sqrt(80.0 / (l * β * λ)) * L / (2π)) + 5)
        z, dz = 0.0, 0.0
        for n in -nmax:nmax
            k2 = (2π * n / L)^2
            e = exp(-l * β * λ * k2)
            z += e
            dz -= l * λ * k2 * e
        end
        wmax = max(20, ceil(Int, sqrt(80.0 * 4 * λ * l * β) / L) + 5)
        pref = L / sqrt(4π * λ * l * β)
        aw = 0.0
        for w in -wmax:wmax
            aw += (w * w) * exp(-(w * L)^2 / (4 * λ * l * β))
        end
        return z, dz, pref * aw
    end

    Z = zeros(N + 1)
    dZ = zeros(N + 1)
    Wx = zeros(N + 1)
    Wy = zeros(N + 1)
    Z[1] = 1.0
    for m in 1:N
        sZ, sdZ, sWx, sWy = 0.0, 0.0, 0.0, 0.0
        for l in 1:m
            zx, dzx, awx = trace_1d(l, Lx)
            zy, dzy, awy = trace_1d(l, Ly)
            zc = zx * zy
            dzc = dzx * zy + zx * dzy
            idx = m - l + 1
            sZ += zc * Z[idx]
            sdZ += dzc * Z[idx] + zc * dZ[idx]
            sWx += (awx * zy) * Z[idx] + zc * Wx[idx]
            sWy += (zx * awy) * Z[idx] + zc * Wy[idx]
        end
        Z[m + 1] = sZ / m
        dZ[m + 1] = sdZ / m
        Wx[m + 1] = sWx / m
        Wy[m + 1] = sWy / m
    end
    E = -dZ[N + 1] / Z[N + 1]
    w2x = Wx[N + 1] / Z[N + 1]
    w2y = Wy[N + 1] / Z[N + 1]
    ρsx = Lx^2 * w2x / (2 * λ * β * N)
    ρsy = Ly^2 * w2y / (2 * λ * β * N)
    return (; E, w2x, w2y, w2 = w2x + w2y, ρsx, ρsy, ρs = 0.5 * (ρsx + ρsy))
end

# Exact 1D finite-M transfer matrix on a ring of length L for a smooth periodic potential V1(x).
function exact_1d_transfer_matrix(V1, L::Float64, M::Int, β::Float64, λ::Float64; ngrid::Int = 64)
    τ = β / M
    Δx = L / ngrid
    xs = [-L / 2 + (i - 0.5) * Δx for i in 1:ngrid]
    function logZ_and_diag(β_val::Float64; twist::Float64 = 0.0)
        t = β_val / M
        T = Matrix{ComplexF64}(undef, ngrid, ngrid)
        for j in 1:ngrid
            vj = exp(-t * V1(xs[j]))
            for i in 1:ngrid
                dx = xs[i] - xs[j]
                dx -= L * round(dx / L)
                # complex Peierls phase exp(i * twist * d_img / L) multiplies across M links to exp(i * twist * W)
                c = 1.0 / (4 * λ * t)
                nmax = max(6, ceil(Int, sqrt(60.0 / (c * L^2))) + 2)
                s = zero(ComplexF64)
                for n in -nmax:nmax
                    d_img = dx + n * L
                    s += exp(-c * d_img^2) * cis(twist * d_img / L)
                end
                T[i, j] = Δx * (s / sqrt(4π * λ * t)) * vj
            end
        end
        TM = T^M
        tr = real(sum(TM[i, i] for i in 1:ngrid))
        return log(tr), [real(TM[i, i]) / (Δx * tr) for i in 1:ngrid]
    end
    hβ = 1.0e-5
    lp, _ = logZ_and_diag(β + hβ)
    lm, _ = logZ_and_diag(β - hβ)
    l0, dens = logZ_and_diag(β)
    E = -(lp - lm) / (2 * hβ)
    hθ = 1.0e-3
    lt, _ = logZ_and_diag(β; twist = hθ)
    w2 = -2 * (lt - l0) / hθ^2
    ρs = L^2 * w2 / (2 * λ * β)
    return (; E, w2, ρs, xs, dens, Δx)
end

@testset "Exact finite-M ideal bosons on a 2D rectangular torus" begin
    Lx, Ly, M, β, λ = 2.0, 3.0, 4, 1.0, 0.5
    rect = Box(Periodic(Lx), Periodic(Ly))

    # N = 2 with canonical moves + Wind
    ex2 = exact_free_bosons_rect2d(2, Lx, Ly, β, λ)
    @test abs(ex2.w2x - ex2.w2y) > 0.25
    @test abs(ex2.ρsx - ex2.ρsy) > 0.05

    s2 = System(NoPotential(); N = 2, M, β, cell = rect, λ, seed = 101)
    m2 = (canonical_moves(s2)..., Wind(; weight = 2.0))
    obs2 = (
        E = ThermodynamicEnergy(s2),
        W = WindingNumber(s2),
        Wx = WindingNumber(s2; axis = 1),
        Wy = WindingNumber(s2; axis = 2),
        ρs = WindingSuperfluidFraction(s2),
        ρsx = WindingSuperfluidFraction(s2; axis = 1),
        ρsy = WindingSuperfluidFraction(s2; axis = 2),
        ρs_loc = WindingSuperfluidFraction(s2, Cells(4)),
        ρsx_loc = WindingSuperfluidFraction(s2, Cells(4); axis = 1),
        n = Density(s2; nbins = 4),
    )
    thermalise!(s2, m2; steps = 20_000)
    measure!(s2, m2, obs2; steps = 200_000, every = 5)
    check_invariants(s2)

    @test abs(estimate(obs2.E).mean - ex2.E) < 3.5 * estimate(obs2.E).error
    @test abs(estimate(obs2.W).mean - ex2.w2) < 3.5 * estimate(obs2.W).error
    @test abs(estimate(obs2.Wx).mean - ex2.w2x) < 3.5 * estimate(obs2.Wx).error
    @test abs(estimate(obs2.Wy).mean - ex2.w2y) < 3.5 * estimate(obs2.Wy).error
    @test abs(estimate(obs2.ρs).mean - ex2.ρs) < 3.5 * estimate(obs2.ρs).error
    @test abs(estimate(obs2.ρsx).mean - ex2.ρsx) < 3.5 * estimate(obs2.ρsx).error
    @test abs(estimate(obs2.ρsy).mean - ex2.ρsy) < 3.5 * estimate(obs2.ρsy).error
    # Exact sample-by-sample algebraic identities across the same chain
    @test estimate(obs2.W).mean ≈ estimate(obs2.Wx).mean + estimate(obs2.Wy).mean rtol = 1.0e-12
    @test estimate(obs2.ρs).mean ≈ 0.5 * (estimate(obs2.ρsx).mean + estimate(obs2.ρsy).mean) rtol = 1.0e-12
    @test estimate(obs2.ρs_loc).mean ≈ estimate(obs2.ρs).mean rtol = 1.0e-12
    @test estimate(obs2.ρsx_loc).mean ≈ estimate(obs2.ρsx).mean rtol = 1.0e-12
    # Local superfluid profile weighted by density integrates exactly to N * estimate(f)
    dn = distribution(obs2.n)
    dloc = distribution(obs2.ρs_loc)
    dlocx = distribution(obs2.ρsx_loc)
    @test length(dn.axes) == 2 && length(dloc.axes) == 2
    @test dn.axes == dloc.axes
    @test step(dn.axes[1]) ≈ Lx / 4 && step(dn.axes[2]) ≈ Ly / 4
    cell_vol = (Lx / 4) * (Ly / 4)
    @test sum(dn.mean) * cell_vol ≈ 2.0 rtol = 1.0e-12
    @test sum(dloc.mean .* dn.mean) * cell_vol ≈ 2.0 * estimate(obs2.ρs_loc).mean rtol = 1.0e-10
    @test sum(dlocx.mean .* dn.mean) * cell_vol ≈ 2.0 * estimate(obs2.ρsx_loc).mean rtol = 1.0e-10

    # N = 3 with worm moves
    ex3 = exact_free_bosons_rect2d(3, Lx, Ly, β, λ)
    s3 = System(NoPotential(); N = 3, M, β, cell = rect, λ, seed = 202)
    m3 = worm_moves(s3)
    obs3 = (
        E = ThermodynamicEnergy(s3),
        W = WindingNumber(s3),
        Wx = WindingNumber(s3; axis = 1),
        Wy = WindingNumber(s3; axis = 2),
        ρs = WindingSuperfluidFraction(s3),
        ρsx = WindingSuperfluidFraction(s3; axis = 1),
        ρsy = WindingSuperfluidFraction(s3; axis = 2),
    )
    thermalise!(s3, m3; steps = 30_000)
    measure!(s3, m3, obs3; steps = 250_000, every = 5)
    check_invariants(s3)

    @test abs(estimate(obs3.E).mean - ex3.E) < 3.5 * estimate(obs3.E).error
    @test abs(estimate(obs3.W).mean - ex3.w2) < 3.5 * estimate(obs3.W).error
    @test abs(estimate(obs3.Wx).mean - ex3.w2x) < 3.5 * estimate(obs3.Wx).error
    @test abs(estimate(obs3.Wy).mean - ex3.w2y) < 3.5 * estimate(obs3.Wy).error
    @test abs(estimate(obs3.ρs).mean - ex3.ρs) < 3.5 * estimate(obs3.ρs).error
    @test abs(estimate(obs3.ρsx).mean - ex3.ρsx) < 3.5 * estimate(obs3.ρsx).error
    @test abs(estimate(obs3.ρsy).mean - ex3.ρsy) < 3.5 * estimate(obs3.ρsy).error

    # Axis validation and pooling refusal across distinct axes
    @test_throws ArgumentError WindingNumber(s2; axis = -1)
    @test_throws ArgumentError WindingNumber(s2; axis = 3)
    @test_throws ArgumentError WindingSuperfluidFraction(s2; axis = -1)
    @test_throws ArgumentError WindingSuperfluidFraction(s2; axis = 3)
    @test_throws ArgumentError WindingSuperfluidFraction(s2, Cells(4); axis = 3)
    @test_throws ArgumentError PathIntegralMonteCarlo.pool!(WindingNumber(s2; axis = 1), WindingNumber(s2; axis = 2))
    @test_throws ArgumentError PathIntegralMonteCarlo.pool!(WindingSuperfluidFraction(s2; axis = 1), WindingSuperfluidFraction(s2; axis = 2))
end

@testset "Exact finite-M 2D standing-wave lattice on a rectangular torus" begin
    Lx, Ly, M, β, λ = 3.0, 4.0, 4, 1.0, 0.5
    Ax, Ay = 2.0, 1.5
    # V(x, y) = Ax cos²(π x / Lx) + Ay cos²(π y / Ly) has exact periods (Lx, Ly)
    V = StandingWaves([Ax => [π / Lx, 0.0], Ay => [0.0, π / Ly]])
    tx = exact_1d_transfer_matrix(x -> Ax * cos(π * x / Lx)^2, Lx, M, β, λ)
    ty = exact_1d_transfer_matrix(y -> Ay * cos(π * y / Ly)^2, Ly, M, β, λ)
    E_exact = tx.E + ty.E

    s = System(V; N = 1, M, β, cell = Box(Periodic(Lx), Periodic(Ly)), λ, seed = 303)
    moves = (Displace(0.8), Reshape(2), Wind(; weight = 1.5))
    nbins = 4
    obs = (
        E = ThermodynamicEnergy(s),
        n = Density(s; nbins),
        ρsx = WindingSuperfluidFraction(s; axis = 1),
        ρsy = WindingSuperfluidFraction(s; axis = 2),
    )
    thermalise!(s, moves; steps = 20_000)
    measure!(s, moves, obs; steps = 200_000, every = 5)
    check_invariants(s)

    @test abs(estimate(obs.E).mean - E_exact) < 3.5 * estimate(obs.E).error
    @test abs(estimate(obs.ρsx).mean - tx.ρs) < 3.5 * estimate(obs.ρsx).error
    @test abs(estimate(obs.ρsy).mean - ty.ρs) < 3.5 * estimate(obs.ρsy).error

    # Exact bin-averaged 2D density against outer product of 1D transfer-matrix densities
    dn = distribution(obs.n)
    @test step(dn.axes[1]) ≈ Lx / nbins && step(dn.axes[2]) ≈ Ly / nbins
    bx = [
        let lo = -Lx / 2 + (b - 1) * (Lx / nbins), hi = lo + Lx / nbins
            idx = findall(x -> lo <= x < hi, tx.xs)
            sum(tx.dens[idx]) / length(idx)
        end for b in 1:nbins
    ]
    by = [
        let lo = -Ly / 2 + (b - 1) * (Ly / nbins), hi = lo + Ly / nbins
            idx = findall(y -> lo <= y < hi, ty.xs)
            sum(ty.dens[idx]) / length(idx)
        end for b in 1:nbins
    ]
    mean_2d = reshape(dn.mean, nbins, nbins)
    err_2d = reshape(dn.error, nbins, nbins)
    exact_2d = [bx[i] * by[j] for i in 1:nbins, j in 1:nbins]
    zscores = [abs(mean_2d[i, j] - exact_2d[i, j]) / err_2d[i, j] for i in 1:nbins, j in 1:nbins]
    @test maximum(zscores) < 4.0
    @test count(>(3.0), zscores) <= 1
end

@testset "Exact derivative oracle on 2D and 3D rectangular cells across actions" begin
    # Helper: single-configuration observable reading (two identical samples -> exact mean)
    function sample_once(o, s)
        observe!(o, s)
        observe!(o, s)
        return estimate(o).mean
    end

    U_prim = PrimitivePairInteraction(RectSoftPair(1.5, 0.8); rmax = 2.4, cutoff = CutoffMode.ShiftedForce)
    for (cell, seed) in (
                (Box(Periodic(6.0), Periodic(9.0)), 401),
                (Box(Periodic(6.0), Periodic(8.0), Periodic(10.0)), 402),
            ), action in (Primitive(), TakahashiImada(), Chin())
        M, β, λ = 6, 1.2, 0.5
        s = System(NoPotential(), U_prim; N = 3, M, β, cell, λ, action, seed)
        thermalise!(s, canonical_moves(s); steps = 500)
        check_invariants(s)

        # 1. ThermodynamicEnergy = -∂(log_weight)/∂β (at fixed M, τ = β/M)
        hτ = 1.0e-6
        τ0 = timestep(s)
        dlogw_dβ = (log_weight(s; τ = τ0 + hτ) - log_weight(s; τ = τ0 - hτ)) / (2 * hτ * M)
        E_est = sample_once(ThermodynamicEnergy(s), s)
        @test isapprox(E_est, -dlogw_dβ; rtol = 1.0e-7, atol = 1.0e-7)

        # 2. Pressure = (1 / (d β V)) * (d/ds log_weight(scale = s, scale_cell = true))|_{s=1}
        # Note: isotropic scaling L_a -> s L_a scales V(s) = s^d V, so dV/ds|_{s=1} = d * V.
        hs = 1.0e-6
        dlogw_ds = (log_weight(s; scale = 1.0 + hs, scale_cell = true) - log_weight(s; scale = 1.0 - hs, scale_cell = true)) / (2 * hs)
        # Include the Jacobian d*N*M*ln(s) from scaling all d*N*M bead coordinates x -> s x
        P_fd = (ndims(cell) * nparticles(s) * M + dlogw_ds) / (ndims(cell) * β * volume(cell))
        P_est = sample_once(Pressure(s), s)
        @test isapprox(P_est, P_fd; rtol = 1.0e-7, atol = 1.0e-7)

        # 3. SpecificHeat curvature term: for a single fixed configuration, ⟨ε²⟩ - ⟨ε⟩² = 0 so
        #    C_single = -β² ∂ε/∂β = β² ∂²(log_weight)/∂β²!
        hτ2 = 5.0e-4
        d2logw_dβ2 = (
            -log_weight(s; τ = τ0 + 2 * hτ2) + 16 * log_weight(s; τ = τ0 + hτ2) -
                30 * log_weight(s; τ = τ0) + 16 * log_weight(s; τ = τ0 - hτ2) -
                log_weight(s; τ = τ0 - 2 * hτ2)
        ) / (12 * (hτ2 * M)^2)
        C_est = sample_once(SpecificHeat(s), s)
        @test isapprox(C_est, β^2 * d2logw_dβ2; rtol = 1.0e-7, atol = 1.0e-7)

        # 4. CentroidVirialEnergy builds and returns finite exact-M values (and agrees with
        #    ThermodynamicEnergy statistically in a short run)
        E_cv = sample_once(CentroidVirialEnergy(s), s)
        @test isfinite(E_cv)
    end

    # VirialEnergy checks min_periodic_half(cell): 12.0/2 = 6.0 < 6 * cloud_size is refused even though Ly = 16.0
    s_small = System(HarmonicTrap(1.0), HarmonicInteraction(0.4); N = 2, M = 6, β = 1.0, cell = Box(Periodic(12.0), Periodic(16.0)), seed = 409, initial_extent = 1.5)
    @test_throws ArgumentError VirialEnergy(s_small)

    # VirialEnergy, CentroidVirialEnergy, and ParameterDerivative on a rectangular 2D trap + harmonic pair
    for action in (Primitive(), TakahashiImada(), Chin())
        cell = Box(Periodic(14.0), Periodic(18.0))
        s = System(HarmonicTrap(1.0), HarmonicInteraction(0.4); N = 2, M = 6, β = 1.0, cell, action, seed = 410, initial_extent = 1.5)
        thermalise!(s, canonical_moves(s); steps = 5_000)
        obs = (
            E = ThermodynamicEnergy(s),
            Ev = VirialEnergy(s),
            Ec = CentroidVirialEnergy(s),
            dE = ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Potential),
            dEc = ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Interaction),
        )
        measure!(s, canonical_moves(s), obs; steps = 30_000, every = 5)
        @test abs(estimate(obs.Ev).mean - estimate(obs.E).mean) < 4.0 * hypot(estimate(obs.Ev).error, estimate(obs.E).error)
        @test abs(estimate(obs.Ec).mean - estimate(obs.E).mean) < 4.0 * hypot(estimate(obs.Ec).error, estimate(obs.E).error)
        @test isfinite(estimate(obs.dE).mean) && isfinite(estimate(obs.dEc).mean)
    end
end

@testset "Moves log_ratios, EventChainDisplace, and CellList parity on rectangular boxes" begin
    cell = Box(Periodic(6.0), Periodic(9.0))
    U = prepare_interaction(PairPotentialInteraction(RectSoftPair(1.5, 0.5); rmax = 1.4, ngrid = 24, nangle = 8, nsquare = 6), 2, 1.0 / 6, 0.5)

    # 1. Exact log_ratios == log_acceptance for every canonical and grand-canonical Metropolis move
    s_can = System(NoPotential(), U; N = 4, M = 6, β = 1.0, cell, seed = 501)
    can_moves = (Displace(0.8), MultiTryDisplace(0.8; trials = 4), Reshape(3), Permute(3), Wind())
    thermalise!(s_can, (Displace(0.8), Reshape(3), Permute(3), Wind()); steps = 1_000)
    for move in can_moves
        checked = 0
        for _ in 1:40
            plan = propose!(move, s_can, Solo())
            is_possible(plan) || continue
            r = log_ratios(move, s_can, plan)
            acc = log_acceptance(plan)
            if isfinite(acc)
                @test isapprox(r.target + r.proposal, acc; atol = 1.0e-11, rtol = 1.0e-11)
                checked += 1
                checked == 1 ? accept!(move, s_can, plan) : reject!(move, s_can, plan)
            else
                reject!(move, s_can, plan)
            end
        end
        @test checked >= 5
    end
    check_invariants(s_can)

    s_gc = System(NoPotential(), U; N = 3, M = 6, β = 1.0, cell, ensemble = GrandCanonical(0.5; capacity = 8), seed = 502)
    gc_moves = worm_moves(s_gc)
    thermalise!(s_gc, gc_moves; steps = 2_000)
    for move in gc_moves
        # Run until move is applicable in the current sector
        if !PathIntegralMonteCarlo.is_applicable(move, sector(s_gc))
            PathIntegralMonteCarlo.to_sector!(s_gc, gc_moves, sector(s_gc) == Sector.Z ? Sector.G : Sector.Z)
        end
        checked = 0
        for _ in 1:60
            plan = propose!(move, s_gc, Solo())
            is_possible(plan) || continue
            r = log_ratios(move, s_gc, plan)
            acc = log_acceptance(plan)
            if isfinite(acc)
                @test isapprox(r.target + r.proposal, acc; atol = 1.0e-11, rtol = 1.0e-11)
                checked += 1
            end
            reject!(move, s_gc, plan)
        end
        @test checked >= 3
    end
    check_invariants(s_gc)

    # 2. CellPath.Cells vs CellPath.Scan exact parity (positions, permutation, queries, EventChain)
    s_cells = System(NoPotential(), U; N = 40, M = 6, β = 1.0, cell, seed = 503, cache_pairs = false, cell_path = CellPath.Cells)
    s_scan = System(NoPotential(), U; N = 40, M = 6, β = 1.0, cell, seed = 503, cache_pairs = false, cell_path = CellPath.Scan)
    @test cells_ready(s_cells)
    m_ec_c = (EventChainDisplace(2.5), Reshape(3), Permute(3))
    m_ec_s = (EventChainDisplace(2.5), Reshape(3), Permute(3))
    thermalise!(s_cells, m_ec_c; steps = 400)
    thermalise!(s_scan, m_ec_s; steps = 400)
    @test positions(s_cells) == positions(s_scan)
    @test permutation(s_cells) == permutation(s_scan)
    check_invariants(s_cells)
    check_invariants(s_scan)

    X = positions(s_cells)
    jc = (size(X, 2) + 1) ÷ 2
    for p in (1, 10, 25, 40)
        x = X[:, jc, p]
        @test near_worldlines(s_cells, x; radius = 0.9) == near_worldlines(s_scan, x; radius = 0.9)
        pc_c = partner_candidates(s_cells, x; slice = 1, time = 0.2, radius = 1.2)
        pc_s = partner_candidates(s_scan, x; slice = 1, time = 0.2, radius = 1.2)
        @test pc_c.labels == pc_s.labels && pc_c.logweights == pc_s.logweights
        for ax in 1:2, dir in (-1, 1)
            hmax = box_length(cell, ax) / 2
            sc = slab_candidates(s_cells, p; axis = ax, direction = dir, horizon = hmax)
            ss = slab_candidates(s_scan, p; axis = ax, direction = dir, horizon = hmax)
            @test issubset(ss, sc)
        end
    end
    # slab_candidates validates per-axis horizon against L_axis / 2
    @test_throws ArgumentError slab_candidates(s_cells, 1; axis = 1, direction = 1, horizon = 3.5)
    @test !isempty(slab_candidates(s_cells, 1; axis = 2, direction = 1, horizon = 4.0))

    # 3. EventChainDisplace stationarity against exact finite-M 2D rectangular standing wave
    Lx, Ly = 3.0, 4.0
    V_ec = StandingWaves([2.0 => [π / Lx, 0.0], 1.5 => [0.0, π / Ly]])
    tx = exact_1d_transfer_matrix(x -> 2.0 * cos(π * x / Lx)^2, Lx, 4, 1.0, 0.5)
    ty = exact_1d_transfer_matrix(y -> 1.5 * cos(π * y / Ly)^2, Ly, 4, 1.0, 0.5)
    s_ec = System(V_ec; N = 1, M = 4, β = 1.0, cell = Box(Periodic(Lx), Periodic(Ly)), λ = 0.5, seed = 504)
    m_ec = (EventChainDisplace(2.0; weight = 3.0), Reshape(2; weight = 1.0))
    E_ec = ThermodynamicEnergy(s_ec)
    thermalise!(s_ec, m_ec; steps = 10_000)
    measure!(s_ec, m_ec, (E_ec,); steps = 120_000, every = 4)
    @test abs(estimate(E_ec).mean - (tx.E + ty.E)) < 3.5 * estimate(E_ec).error
end

@testset "StructureFactor, DensityITCF, and State I/O on rectangular boxes" begin
    # 1. MomentumShells separates (1,0) and (0,1) on Box(4, 6), and merges (1,0) & (0,2) on Box(2, 4)
    s_46 = System(NoPotential(); N = 3, M = 4, β = 1.0, cell = Box(Periodic(4.0), Periodic(6.0)), seed = 601)
    thermalise!(s_46, canonical_moves(s_46); steps = 100)
    S_sh = StructureFactor(s_46, MomentumShells(); nmax = 2)
    F_sh = DensityITCF(s_46, MomentumShells(); nmax = 2)
    S_gr = StructureFactor(s_46, MomentumGrid(); nmax = 1)
    F_gr = DensityITCF(s_46, MomentumGrid(); nmax = 1)
    for _ in 1:64
        observe!(S_sh, s_46)
        observe!(F_sh, s_46)
        observe!(S_gr, s_46)
        observe!(F_gr, s_46)
    end
    dS_sh = distribution(S_sh)
    dF_sh = distribution(F_sh)
    # The shells of the ball |k| ≤ 2 (2π/6) on (4, 6): (0,0), (0,±1), (±1,0), (±1,±1), (0,±2)
    k_sh = [0.0, 2π / 6, 2π / 4, hypot(2π / 4, 2π / 6), 4π / 6]
    @test dS_sh.axis ≈ k_sh rtol = 1.0e-12
    @test dF_sh.axis[1] ≈ k_sh rtol = 1.0e-12
    # each shell is whole, so a larger cut-off does not change its value
    S_4 = StructureFactor(s_46, MomentumShells(); nmax = 4)
    foreach(_ -> observe!(S_4, s_46), 1:64)
    d4 = distribution(S_4)
    for (k, S) in zip(dS_sh.axis, dS_sh.mean)
        @test S ≈ d4.mean[only(findall(q -> isapprox(q, k; rtol = 1.0e-12, atol = 1.0e-12), d4.axis))] rtol = 1.0e-12
    end
    @test dS_sh.mean ≈ dF_sh.mean[:, 1] rtol = 1.0e-12

    # Direct verification of rectangular k_a = 2π n_a / L_a on MomentumGrid
    X = positions(s_46)
    M, N = nslices(s_46), nparticles(s_46)
    dS_gr = distribution(S_gr)
    dF_gr = distribution(F_gr)
    @test dS_gr.mean ≈ dF_gr.mean[:, 1] rtol = 1.0e-12
    S_grid = reshape(dS_gr.mean, 3, 3)
    for (jx, nx) in enumerate(-1:1), (jy, ny) in enumerate(-1:1)
        kx, ky = 2π * nx / 4.0, 2π * ny / 6.0
        @test dS_gr.axes[1][jx] ≈ kx && dS_gr.axes[2][jy] ≈ ky
        @test dF_gr.axes[1][jx] ≈ kx && dF_gr.axes[2][jy] ≈ ky
        exact_S = sum(1:M) do j
            ρ = sum(p -> cis(kx * X[1, j, p] + ky * X[2, j, p]), 1:N)
            abs2(ρ)
        end / (M * N)
        @test S_grid[jx, jy] ≈ exact_S rtol = 1.0e-12
    end

    m_46 = worm_moves(s_46)
    G_gr = GreensFunction(s_46, m_46, MomentumGrid(); nmax = 1)
    ρ_gr = RegionDensityMatrix(s_46, m_46, Cells(2))
    measure!(s_46, m_46, (G_gr, ρ_gr); steps = 2_000)
    @test distribution(G_gr).axes ≈ [[-1, 0, 1] .* (2π / 4), [-1, 0, 1] .* (2π / 6)]
    @test collect.(distribution(ρ_gr).axes) ≈ [[-1.0, 1.0], [-1.5, 1.5]]

    # Accidental degeneracy merging: on Box(2, 4) with nmax = 2, (±1, 0) and (0, ±2) both have |k| = π
    s_24 = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(2.0), Periodic(4.0)), seed = 602)
    F_deg = DensityITCF(s_24, MomentumShells(); nmax = 2)
    observe!(F_deg, s_24)
    observe!(F_deg, s_24)
    q_deg = distribution(F_deg).axis[1]
    @test count(q -> isapprox(q, π; rtol = 1.0e-12), q_deg) == 1

    # 2. save_state / load_state! v9 round-trip and axis-order mismatch rejection
    s_a = System(NoPotential(); N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0), Periodic(8.0)), seed = 603)
    m_a = canonical_moves(s_a)
    thermalise!(s_a, m_a; steps = 500)
    s_b = System(NoPotential(); N = 3, M = 6, β = 1.0, cell = Box(Periodic(6.0), Periodic(8.0)), seed = 603)
    m_b = canonical_moves(s_b)
    s_swap = System(NoPotential(); N = 3, M = 6, β = 1.0, cell = Box(Periodic(8.0), Periodic(6.0)), seed = 603)
    m_swap = canonical_moves(s_swap)
    mktempdir() do dir
        path = joinpath(dir, "rect.bin")
        save_state(path, s_a, m_a)
        load_state!(path, s_b, m_b)
        @test positions(s_b) == positions(s_a)
        @test permutation(s_b) == permutation(s_a)
        @test cell(s_b) === cell(s_a)
        @test_throws ArgumentError load_state!(path, s_swap, m_swap)
    end
end

# An exact link propagator whose potential is not the same along the two axes.
struct RectAnisoPair <: PathIntegralMonteCarlo.AbstractAnisotropicPairPotential
    V0::Float64
    σx::Float64
    σy::Float64
end
PathIntegralMonteCarlo.anisotropic_pair_potential(V::RectAnisoPair, x::Float64, y::Float64, ::Float64) =
    V.V0 * exp(-(x / V.σx)^2 / 2 - (y / V.σy)^2 / 2)

struct RectInversePower6 <: PathIntegralMonteCarlo.AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::RectInversePower6, r::Float64) = r^-6
PathIntegralMonteCarlo.pair_potential_derivative(::RectInversePower6, r::Float64) = -6 * r^-7
PathIntegralMonteCarlo.has_gradient(::RectInversePower6) = true

@testset "Tail correction, anisotropic propagator, screens and open paths on rectangular boxes" begin
    # The tail energy per pair is I/V, the same integral I in every cell
    V6 = RectInversePower6()
    U6 = PrimitivePairInteraction(V6; rmax = 2.0, cutoff = CutoffMode.TailCorrected)
    rect, cubic = Box(Periodic(5.0), Periodic(6.0), Periodic(8.0)), Box(Periodic(6.0); dim = 3)
    I_tail = 4π / (3 * 2.0^3)
    for c in (rect, cubic)
        Up = prepare_interaction(U6, 3, 0.1, 0.5, c)
        @test interaction_tail_energy(Up) ≈ I_tail / volume(c) rtol = 1.0e-6
        @test prepare_interaction(Up, 3, 0.1, 0.5, c) === Up
    end
    @test_throws ArgumentError prepare_interaction(U6, 3, 0.1, 0.5, Box(Periodic(3.9), Periodic(9.0), Periodic(9.0)))
    table = prepare_interaction(PairPotentialInteraction(V6; rmax = 2.0, ngrid = 12, nangle = 6, nsquare = 2, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, rect)
    @test interaction_tail_energy(table) ≈ I_tail / volume(rect) rtol = 1.0e-6
    @test_throws ArgumentError prepare_interaction(table, 3, 0.1, 0.5, cubic)

    # Thermodynamic energy of an anisotropic exact propagator against the direct sum over its links
    M, β, λ, sides = 6, 1.0, 0.5, (5.0, 9.0)
    cell_r = Box(Periodic(sides[1]), Periodic(sides[2]))
    τ = β / M
    U = prepare_interaction(AnisotropicPairInteraction(RectAnisoPair(1.5, 0.7, 0.4); rmax = 2.2, ngrid = 24, cutoff = CutoffMode.ShiftedForce), 2, τ, λ, cell_r)
    s = System(NoPotential(), U; N = 4, M, β, cell = cell_r, λ, seed = 701)
    image(Δ, a) = Δ - sides[a] * round(Δ / sides[a])
    crossed = 0
    for _ in 1:20
        thermalise!(s, canonical_moves(s); steps = 200)
        check_invariants(s)
        X, next, N = positions(s), permutation(s), nparticles(s)
        ε = 2 * N / (2τ)
        for j in 1:M
            after(p) = j < M ? (j + 1, p) : (1, next[p])
            link(p, a) = image(X[a, after(p)...] - X[a, j, p], a)
            ε -= sum(link(p, a)^2 for p in 1:N, a in 1:2) / (4λ * τ^2 * M)
            for q in 2:N, p in 1:(q - 1)
                r = ntuple(a -> image(X[a, j, p] - X[a, j, q], a), 2)
                r′ = ntuple(a -> image(X[a, after(p)...] - X[a, after(q)...], a), 2)
                crossed += abs(X[1, j, p] - X[1, j, q]) > sides[1] / 2 && hypot(r...) < 2.2
                ε -= pair_action_derivative_vec(U, r..., 0.0, r′..., 0.0, τ, λ) / M
            end
        end
        E = ThermodynamicEnergy(s)
        observe!(E, s)
        observe!(E, s)
        @test estimate(E).mean ≈ ε rtol = 1.0e-9
    end
    @test crossed > 0   # pairs in range across the short side were read

    # Event chains and Metropolis moves sample one distribution
    runs = map((canonical_moves(s), (EventChainDisplace(1.2), Reshape(3), Permute(3)))) do moves
        E = ThermodynamicEnergy(s)
        thermalise!(s, moves; steps = 5_000)
        measure!(s, moves, (E,); steps = 150_000, every = 5)
        check_invariants(s)
        estimate(E)
    end
    @test abs(runs[1].mean - runs[2].mean) < 4 * hypot(runs[1].error, runs[2].error)

    # Two-stage moves: the ratio of the two stages is that of the weights
    W = PrimitivePairInteraction(RectSoftPair(1.5, 0.8); rmax = 2.4, cutoff = CutoffMode.ShiftedForce)
    s_da = System(NoPotential(), W; N = 4, M, β, cell = cell_r, λ, seed = 702)
    thermalise!(s_da, canonical_moves(s_da); steps = 500)
    for move in (
            DelayedAcceptance(Displace(0.8), CoarseSliceScreen(2)),
            DelayedAcceptance(Reshape(4), CoarseInteractionScreen(s_da, W; stride = 2)),
        )
        checked = 0
        for _ in 1:80
            plan = propose!(move, s_da, Solo())
            is_possible(plan) || continue
            before = log_weight(s_da)
            r = log_ratios(move, s_da, plan)
            if isfinite(r.target)
                accept!(move, s_da, plan)
                @test log_weight(s_da) - before ≈ r.target atol = 1.0e-9
                checked += 1
            else
                reject!(move, s_da, plan)
            end
        end
        @test checked > 5
        check_invariants(s_da)
    end

    # Density of open paths integrates to N
    s_open = System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.0, cell = Box(Periodic(12.0), Periodic(16.0)), λ, time = OpenTime(GaussianTrial(0.5)), seed = 703, initial_extent = 1.0)
    n = Density(s_open; nbins = 8)
    thermalise!(s_open, canonical_moves(s_open); steps = 200)
    measure!(s_open, canonical_moves(s_open), (n,); steps = 1_000)
    @test sum(distribution(n).mean) * volume(cell(s_open)) / 8^2 ≈ 2.0
end

@testset "Boundary refusals on rectangular boxes" begin
    rect3 = Box(Periodic(6.0), Periodic(8.0), Periodic(10.0))
    # Ewald interactions (and InteractionSum containing them) refused identically by System & system_facts
    ewald_interactions = (
        EwaldCoulombInteraction(1.0),
        EwaldDipolarInteraction(1.0),
        InteractionSum(EwaldCoulombInteraction(1.0), HarmonicInteraction(0.1)),
    )
    for U in ewald_interactions
        err_sys = try
            System(NoPotential(), U; N = 2, M = 4, β = 1.0, cell = rect3, seed = 1)
            nothing
        catch e
            e
        end
        err_facts = try
            system_facts(NoPotential(), U; N = 2, M = 4, β = 1.0, cell = rect3, seed = 1)
            nothing
        catch e
            e
        end
        @test err_sys isa ArgumentError
        @test err_facts isa ArgumentError
        @test sprint(showerror, err_sys) == sprint(showerror, err_facts)
    end

    # CheckerboardEx refused on rectangular cells
    s_cb = System(NoPotential(), PrimitivePairInteraction(RectSoftPair(1.0, 0.5); rmax = 1.2); N = 4, M = 4, β = 1.0, cell = Box(Periodic(6.0), Periodic(9.0)), seed = 1)
    r_cb = Replicas(s_cb, canonical_moves(s_cb); count = 1)
    @test_throws ArgumentError thermalise!(r_cb; steps = 10, executor = CheckerboardEx(HostLoop()))

    # PairCorrelation and OneBodyDensityMatrix enforce rmax <= min_periodic_half(cell)
    s_r = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0), Periodic(9.0)), seed = 1)
    m_w = worm_moves(s_r)
    @test_throws ArgumentError PairCorrelation(s_r; rmax = 3.5)
    @test_throws ArgumentError OneBodyDensityMatrix(s_r, m_w; rmax = 3.5)
    @test PairCorrelation(s_r; rmax = 3.0) isa PairCorrelation
    @test OneBodyDensityMatrix(s_r, m_w; rmax = 3.0) isa OneBodyDensityMatrix
end
