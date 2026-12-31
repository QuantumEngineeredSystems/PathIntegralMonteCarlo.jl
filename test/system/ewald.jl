# Exact physics and finite-M PIMC verification of 3D Coulomb and Dipolar Ewald interactions
# (ADR 0115; docs/derivations.md §30). Public API only.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: prepare_interaction, bead_term_vec, pair_value_and_gradient_vec,
    interaction_self_energy, check_invariants, has_vector_gradient, is_anisotropic, pair_hessian_vec, has_vector_hessian, system_facts

# Simple-cubic Wigner lattice Madelung constant ξ_SC and NaCl (rocksalt) Madelung constant.
const XI_SC = -2.8372974794806194
const MADELUNG_NACL = 1.7475645946331822

@testset "EwaldCoulomb: Madelung constants, α-invariance and symmetries" begin
    L = 4.0
    g = 2.3
    τ, λ = 0.1, 0.5
    U = prepare_interaction(EwaldCoulombInteraction(g), 3, τ, λ, Box(Periodic(L); dim = 3))
    @test is_anisotropic(U)
    @test has_vector_gradient(U)
    @test prepare_interaction(U, 3, τ, λ, Box(Periodic(L); dim = 3)) === U
    @test prepare_interaction(U, 3, 2τ, λ, Box(Periodic(L); dim = 3)) === U

    # Exact simple-cubic Wigner crystal self-energy: v_self = (g/2) ξ_SC / L.
    @test interaction_self_energy(U) ≈ 0.5 * g * XI_SC / L atol = 1.0e-12 rtol = 1.0e-12

    # 2×2×2 simple-cubic crystal (N = 8, spacing a = L/2): energy per particle = (g/2) ξ_SC / a.
    a = L / 2
    pts = [(nx * a, ny * a, nz * a) for nx in 0:1 for ny in 0:1 for nz in 0:1]
    e_sc = length(pts) * interaction_self_energy(U)
    for p in 1:(length(pts) - 1), q in (p + 1):length(pts)
        dx = rem(pts[p][1] - pts[q][1], L, RoundNearest)
        dy = rem(pts[p][2] - pts[q][2], L, RoundNearest)
        dz = rem(pts[p][3] - pts[q][3], L, RoundNearest)
        e_sc += bead_term_vec(U, dx, dy, dz)
    end
    @test e_sc / length(pts) ≈ 0.5 * g * XI_SC / a atol = 1.0e-11 rtol = 1.0e-11

    # NaCl (rocksalt) Madelung constant on 8-ion conventional cell of side L = 2a.
    charges = [isodd(nx + ny + nz) ? -1.0 : 1.0 for nx in 0:1 for ny in 0:1 for nz in 0:1]
    e_nacl = sum(q^2 for q in charges) * interaction_self_energy(U)
    for p in 1:(length(pts) - 1), q in (p + 1):length(pts)
        dx = rem(pts[p][1] - pts[q][1], L, RoundNearest)
        dy = rem(pts[p][2] - pts[q][2], L, RoundNearest)
        dz = rem(pts[p][3] - pts[q][3], L, RoundNearest)
        e_nacl += charges[p] * charges[q] * bead_term_vec(U, dx, dy, dz)
    end
    @test e_nacl / length(pts) ≈ -0.5 * g * MADELUNG_NACL / a atol = 1.0e-11 rtol = 1.0e-11

    # Splitting parameter α-invariance across αL ∈ {1.5, 2.0, 2.5, 3.5, 4.5}.
    r_test = (0.73, -1.12, 1.45)
    v_ref, gx_ref, gy_ref, gz_ref = pair_value_and_gradient_vec(U, r_test...)
    vs_ref = interaction_self_energy(U)
    for αL in (1.5, 2.0, 2.5, 3.5, 4.5)
        Uα = prepare_interaction(EwaldCoulombInteraction(g; α = αL / L), 3, τ, λ, Box(Periodic(L); dim = 3))
        v, gx, gy, gz = pair_value_and_gradient_vec(Uα, r_test...)
        @test v ≈ v_ref atol = 1.0e-11 rtol = 1.0e-11
        @test gx ≈ gx_ref atol = 1.0e-11 rtol = 1.0e-11
        @test gy ≈ gy_ref atol = 1.0e-11 rtol = 1.0e-11
        @test gz ≈ gz_ref atol = 1.0e-11 rtol = 1.0e-11
        @test interaction_self_energy(Uα) ≈ vs_ref atol = 1.0e-11 rtol = 1.0e-11
    end

    # Cubic symmetry and gradient check against central finite differences.
    @test bead_term_vec(U, 0.7, -1.1, 1.4) ≈ bead_term_vec(U, -1.1, 1.4, 0.7) atol = 1.0e-13
    @test bead_term_vec(U, 0.7, -1.1, 1.4) ≈ bead_term_vec(U, -0.7, 1.1, -1.4) atol = 1.0e-13
    h = 1.0e-6
    @test gx_ref ≈ (bead_term_vec(U, r_test[1] + h, r_test[2], r_test[3]) - bead_term_vec(U, r_test[1] - h, r_test[2], r_test[3])) / 2h atol = 1.0e-7 rtol = 1.0e-7
    @test gy_ref ≈ (bead_term_vec(U, r_test[1], r_test[2] + h, r_test[3]) - bead_term_vec(U, r_test[1], r_test[2] - h, r_test[3])) / 2h atol = 1.0e-7 rtol = 1.0e-7
    @test gz_ref ≈ (bead_term_vec(U, r_test[1], r_test[2], r_test[3] + h) - bead_term_vec(U, r_test[1], r_test[2], r_test[3] - h)) / 2h atol = 1.0e-7 rtol = 1.0e-7
end

@testset "EwaldDipolar: α-invariance, traceless tensor, direct lattice sum and gradient" begin
    L = 3.5
    D = 1.7
    τ, λ = 0.1, 0.5
    Uz = prepare_interaction(EwaldDipolarInteraction(D; axis = (0.0, 0.0, 1.0)), 3, τ, λ, Box(Periodic(L); dim = 3))
    Ux = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 0.0, 0.0)), 3, τ, λ, Box(Periodic(L); dim = 3))
    Uy = prepare_interaction(EwaldDipolarInteraction(D; axis = (0.0, 1.0, 0.0)), 3, τ, λ, Box(Periodic(L); dim = 3))
    Ut = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0)), 3, τ, λ, Box(Periodic(L); dim = 3))

    # Simple-cubic self-energy vanishes identically under spherical-shell boundary conditions.
    @test abs(interaction_self_energy(Uz)) < 1.0e-12
    @test abs(interaction_self_energy(Ut)) < 1.0e-12

    # Exact traceless dipole tensor identity: E(x̂) + E(ŷ) + E(ẑ) = 0 for any vector or configuration.
    for r in ((0.61, -0.83, 1.17), (L / 2, 0.0, 0.0), (0.0, 0.0, L / 2), (0.4, 0.4, 0.4))
        @test abs(bead_term_vec(Ux, r...) + bead_term_vec(Uy, r...) + bead_term_vec(Uz, r...)) < 1.0e-12
    end

    # α-invariance for both z-aligned and tilted dipoles.
    r_test = (0.61, -0.83, 1.17)
    for (axis, Uref) in (((0.0, 0.0, 1.0), Uz), ((1.0, 2.0, 3.0), Ut))
        v_ref, gx_ref, gy_ref, gz_ref = pair_value_and_gradient_vec(Uref, r_test...)
        for αL in (1.5, 2.0, 2.5, 3.5, 4.5)
            Uα = prepare_interaction(EwaldDipolarInteraction(D; axis, α = αL / L), 3, τ, λ, Box(Periodic(L); dim = 3))
            v, gx, gy, gz = pair_value_and_gradient_vec(Uα, r_test...)
            @test v ≈ v_ref atol = 1.0e-11 rtol = 1.0e-11
            @test gx ≈ gx_ref atol = 1.0e-10 rtol = 1.0e-10
            @test gy ≈ gy_ref atol = 1.0e-10 rtol = 1.0e-10
            @test gz ≈ gz_ref atol = 1.0e-10 rtol = 1.0e-10
        end
    end

    # Direct spherical-shell lattice sum for aligned dipoles at r = (0, 0, L/2) and r = (L/2, 0, 0).
    # By cubic symmetry, V(0, 0, L/2; ẑ) = -2 V(L/2, 0, 0; ẑ) (since V(x̂)+V(ŷ)+V(ẑ) = 0 and V(x̂)=V(ŷ)).
    vz_head = bead_term_vec(Uz, 0.0, 0.0, L / 2)
    vz_side = bead_term_vec(Uz, L / 2, 0.0, 0.0)
    @test vz_head ≈ -2.0 * vz_side atol = 1.0e-12

    # Direct spherical-shell sum over |n| ≤ R_shell = 35 matches Ewald to < 1e-4.
    R_shell = 35
    direct_head = 0.0
    for nx in (-R_shell):R_shell, ny in (-R_shell):R_shell, nz in (-R_shell):R_shell
        nx^2 + ny^2 + nz^2 <= R_shell^2 || continue
        rx = nx * L
        ry = ny * L
        rz = 0.5 * L + nz * L
        r2 = rx^2 + ry^2 + rz^2
        r = sqrt(r2)
        direct_head += D * (1.0 - 3.0 * (rz^2 / r2)) / (r2 * r)
    end
    @test vz_head ≈ direct_head rtol = 1.0e-3

    # Analytic gradient vs central finite differences for tilted axis.
    v_t, gx_t, gy_t, gz_t = pair_value_and_gradient_vec(Ut, r_test...)
    h = 1.0e-6
    @test gx_t ≈ (bead_term_vec(Ut, r_test[1] + h, r_test[2], r_test[3]) - bead_term_vec(Ut, r_test[1] - h, r_test[2], r_test[3])) / 2h atol = 1.0e-6 rtol = 1.0e-6
    @test gy_t ≈ (bead_term_vec(Ut, r_test[1], r_test[2] + h, r_test[3]) - bead_term_vec(Ut, r_test[1], r_test[2] - h, r_test[3])) / 2h atol = 1.0e-6 rtol = 1.0e-6
    @test gz_t ≈ (bead_term_vec(Ut, r_test[1], r_test[2], r_test[3] + h) - bead_term_vec(Ut, r_test[1], r_test[2], r_test[3] - h)) / 2h atol = 1.0e-6 rtol = 1.0e-6
end

@testset "The Hessian tensor against central differences of the gradient" begin
    L, τ, λ = 3.5, 0.1, 0.5
    aziz = PrimitivePairInteraction(AzizPotential(); rmax = 1.6, cutoff = CutoffMode.ShiftedForce)
    interactions = (
        EwaldCoulombInteraction(2.3),
        EwaldDipolarInteraction(1.7; axis = (1.0, 2.0, 3.0)),
        ScaledInteraction(EwaldDipolarInteraction(1.7), 0.6),
        InteractionSum(EwaldCoulombInteraction(2.3), EwaldDipolarInteraction(1.7; axis = (0.0, 1.0, 1.0)), aziz),
    )
    # inside the cell, near its faces and corners, and at separations where the Aziz term of the sum acts
    separations = ((0.61, -0.83, 1.17), (1.74, 0.2, -0.3), (-1.73, 1.72, 0.9), (0.05, -1.2, 1.749), (1.1, 0.3, 0.2), (0.4, -0.9, -0.5))
    h = 1.0e-4
    for I in interactions
        U = prepare_interaction(I, 3, τ, λ, Box(Periodic(L); dim = 3))
        @test has_vector_hessian(U)
        for r in separations
            xx, yy, zz, xy, xz, yz = pair_hessian_vec(U, r...)
            H = [xx xy xz; xy yy yz; xz yz zz]
            # even in the separation, bit for bit
            @test pair_hessian_vec(U, (.-r)...) == (xx, yy, zz, xy, xz, yz)
            # the fourth-order central difference of the gradient, accurate to h⁴ ≈ 1e-16 of the tensor
            for b in 1:3
                gradient(t) = collect(pair_value_and_gradient_vec(U, (r .+ t .* h .* ntuple(==(b), 3))...)[2:4])
                column = (8 .* (gradient(1) .- gradient(-1)) .- (gradient(2) .- gradient(-2))) ./ (12h)
                @test maximum(abs, H[:, b] .- column) <= 1.0e-8 * maximum(abs, H)
            end
        end
    end
    # the force of a hard core jumps at its radius
    @test !has_vector_hessian(prepare_interaction(EwaldDipolarInteraction(1.7; rcore = 0.3), 3, τ, λ, Box(Periodic(L); dim = 3)))
    @test !has_vector_hessian(prepare_interaction(InteractionSum(EwaldDipolarInteraction(1.7; rcore = 0.3), aziz), 3, τ, λ, Box(Periodic(L); dim = 3)))
end

@testset "Finite-M PIMC: Coulomb ThermodynamicEnergy vs CentroidVirialEnergy and invariants" begin
    U = EwaldCoulombInteraction(1.0; tol = 1.0e-8)
    s = System(NoPotential(), U; N = 4, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed = 101)
    moves = canonical_moves(s)
    r = Replicas(s, moves; count = 4)
    thermalise!(r; steps = 5_000, executor = ThreadedEx())
    eth = ThermodynamicEnergy(s)
    ecv = CentroidVirialEnergy(s)
    measure!(r, (eth, ecv); steps = 20_000, executor = ThreadedEx())
    m_th, err_th = estimate(eth)
    m_cv, err_cv = estimate(ecv)
    @test abs(m_th - m_cv) < 4.0 * hypot(err_th, err_cv)

    # Uncached pair-action path and worm moves preserve invariants.
    s_unc = System(NoPotential(), U; N = 3, M = 6, β = 0.8, cell = Box(Periodic(6.0); dim = 3), seed = 202, cache_pairs = false)
    m_worm = worm_moves(s_unc)
    thermalise!(s_unc, m_worm; steps = 1_000)
    @test check_invariants(s_unc)
end

@testset "Finite-M PIMC: Dipolar with hard core, canonical vs worm and invariants" begin
    U = EwaldDipolarInteraction(0.5; rcore = 0.4, tol = 1.0e-8)
    s = System(NoPotential(), U; N = 3, M = 6, β = 0.8, cell = Box(Periodic(5.0); dim = 3), seed = 303)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 3_000)
    e_can = ThermodynamicEnergy(s)
    measure!(s, moves, (e_can,); steps = 10_000)
    @test check_invariants(s)

    # Verify hard-core constraint holds for all stored beads.
    pos = positions(s)
    for j in 1:nslices(s), p in 1:(nparticles(s) - 1), q in (p + 1):nparticles(s)
        dx = rem(pos[1, j, p] - pos[1, j, q], 5.0, RoundNearest)
        dy = rem(pos[2, j, p] - pos[2, j, q], 5.0, RoundNearest)
        dz = rem(pos[3, j, p] - pos[3, j, q], 5.0, RoundNearest)
        @test dx^2 + dy^2 + dz^2 >= 0.4^2 - 1.0e-12
    end

    sw = System(NoPotential(), U; N = 3, M = 6, β = 0.8, cell = Box(Periodic(5.0); dim = 3), seed = 304)
    mw = worm_moves(sw)
    thermalise!(sw, mw; steps = 5_000)
    e_worm = ThermodynamicEnergy(sw)
    measure!(sw, mw, (e_worm,); steps = 15_000)
    @test check_invariants(sw)
    mc, ec = estimate(e_can)
    mw_v, ew_v = estimate(e_worm)
    @test abs(mc - mw_v) < 4.0 * hypot(ec, ew_v)
end

@testset "GrandCanonical Coulomb self-energy exactness (N ∈ {0, 1})" begin
    # For capacity = 1, there are no pairs; the grand-canonical weight of N = 1 is
    # z = exp(β (μ - v_self)) * Z_1_free(β, L, λ), and <N> = z / (1 + z).
    g, L, β, M, λ = 2.0, 4.0, 1.0, 6, 0.5
    U = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-8), 3, β / M, λ, Box(Periodic(L); dim = 3))
    v_self = interaction_self_energy(U)
    # 1D free-particle partition function on a ring of length L.
    z1_1d = sum(exp(-β * λ * (2π * n / L)^2) for n in -20:20)
    e1_1d = sum((λ * (2π * n / L)^2) * exp(-β * λ * (2π * n / L)^2) for n in -20:20) / z1_1d
    Z1_free = z1_1d^3
    E1_exact = 3.0 * e1_1d + v_self
    # Choose μ so that <N> ≈ 0.5 for high statistical precision.
    μ = v_self - log(Z1_free) / β
    z = exp(β * (μ - v_self)) * Z1_free
    N_exact = z / (1.0 + z)
    E_exact = N_exact * E1_exact

    s = System(NoPotential(), U; N = 1, M, β, cell = Box(Periodic(L); dim = 3), λ, ensemble = GrandCanonical(μ; capacity = 1), seed = 404)
    moves = worm_moves(s)
    thermalise!(s, moves; steps = 20_000)
    en = ThermodynamicEnergy(s)
    nobs = ParticleNumber(s)
    measure!(s, moves, (en, nobs); steps = 80_000)
    mn, errn = estimate(nobs)
    me, erre = estimate(en)
    @test abs(mn - N_exact) < 4.0 * errn
    @test abs(me - E_exact) < 4.0 * erre
end

@testset "Boundary validation for Ewald interactions" begin
    @test_throws ArgumentError EwaldCoulombInteraction(0.0)
    @test_throws ArgumentError EwaldCoulombInteraction(-1.0)
    @test_throws ArgumentError EwaldCoulombInteraction(1.0; α = -0.1)
    @test_throws ArgumentError EwaldCoulombInteraction(1.0; tol = 0.0)
    @test_throws ArgumentError EwaldCoulombInteraction(1.0; tol = 1.0)
    @test_throws ArgumentError prepare_interaction(EwaldCoulombInteraction(1.0), 3, 0.1, 0.5)
    @test_throws ArgumentError prepare_interaction(EwaldCoulombInteraction(1.0), 2, 0.1, 0.5, Box(Periodic(4.0); dim = 2))
    Uc = prepare_interaction(EwaldCoulombInteraction(1.0), 3, 0.1, 0.5, Box(Periodic(4.0); dim = 3))
    @test_throws ArgumentError prepare_interaction(Uc, 3, 0.1, 0.5, Box(Periodic(5.0); dim = 3))

    @test_throws ArgumentError EwaldDipolarInteraction(0.0)
    @test_throws ArgumentError EwaldDipolarInteraction(1.0; axis = (0.0, 0.0, 0.0))
    @test_throws ArgumentError EwaldDipolarInteraction(1.0; axis = (1.0, 0.0))
    @test_throws ArgumentError EwaldDipolarInteraction(1.0; rcore = -0.1)
    @test_throws ArgumentError prepare_interaction(EwaldDipolarInteraction(1.0), 3, 0.1, 0.5)
    @test_throws ArgumentError prepare_interaction(EwaldDipolarInteraction(1.0), 2, 0.1, 0.5, Box(Periodic(4.0); dim = 2))
    @test_throws ArgumentError prepare_interaction(EwaldDipolarInteraction(1.0; rcore = 2.0), 3, 0.1, 0.5, Box(Periodic(4.0); dim = 3))

    # Scalar radial fallbacks are rejected on anisotropic Ewald interactions.
    Ud = prepare_interaction(EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-8), 3, 0.1, 0.5, Box(Periodic(4.0); dim = 3))
    for Ua in (Uc, Ud)
        @test_throws ArgumentError PathIntegralMonteCarlo.bead_term(Ua, 0.25)
        @test_throws ArgumentError PathIntegralMonteCarlo.pair_action(Ua, 0.25, 0.36, 0.01, 0.1, 0.5)
        @test_throws ArgumentError PathIntegralMonteCarlo.pair_action_derivative(Ua, 0.25, 0.36, 0.01, 0.1, 0.5)
    end

    # CentroidVirialEnergy rejects dipolar Ewald with hard core; the fourth-order actions need the vector gradient.
    s_dip = System(NoPotential(), EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-8); N = 2, M = 6, β = 0.6, cell = Box(Periodic(5.0); dim = 3), seed = 1)
    @test_throws ArgumentError CentroidVirialEnergy(s_dip)
    # the fourth-order actions take the force from the vector gradient, which the hard core of the
    # dipolar interaction does not have: the refusal names the core
    for action in (TakahashiImada(), Chin(; α = 0.3))
        @test_throws "hard core" System(NoPotential(), EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-8); N = 2, M = 6, β = 0.6, cell = Box(Periodic(5.0); dim = 3), action, seed = 1)
        @test_throws "hard core" System(NoPotential(), ScaledInteraction(EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-8), 0.5); N = 2, M = 6, β = 0.6, cell = Box(Periodic(5.0); dim = 3), action, seed = 1)
    end
    # Chin refuses the dipolar attraction (-2D/r³, not bounded without the force term) at an α for which a slice
    # has no force term, at both ends, and accepts it for 0 < α < 1; TakahashiImada has the term on every slice
    dipolar = EwaldDipolarInteraction(0.5; tol = 1.0e-8)
    build(U, action) = System(NoPotential(), U; N = 2, M = 6, β = 0.6, cell = Box(Periodic(5.0); dim = 3), action, seed = 1)
    for U in (dipolar, ScaledInteraction(dipolar, 0.7)), α in (0.0, 1.0)
        @test_throws "has_unbounded_attraction" build(U, Chin(; α))
    end
    # the primitive action has no force term at all, so it refuses the same channel, alone and in a sum, on the facts too
    for U in (dipolar, ScaledInteraction(dipolar, 0.7), InteractionSum(dipolar, PrimitivePairInteraction(AzizPotential(); rmax = 2.0, cutoff = CutoffMode.ShiftedForce)))
        @test_throws "has_unbounded_attraction" build(U, Primitive())
        @test_throws "has_unbounded_attraction" system_facts(NoPotential(), U; N = 2, M = 6, β = 0.6, cell = Box(Periodic(5.0); dim = 3), seed = 1)
    end
    @test check_invariants(build(ScaledInteraction(dipolar, 0.0), Primitive()))
    for U in (dipolar, ScaledInteraction(dipolar, 0.7))
        @test check_invariants(build(U, Chin(; α = 0.3)))
        @test check_invariants(build(U, TakahashiImada()))
    end
    # a repulsive interaction is bounded by its own sign, and a scale of zero removes the interaction
    @test check_invariants(build(EwaldCoulombInteraction(1.0; tol = 1.0e-8), Chin()))
    @test check_invariants(build(ScaledInteraction(dipolar, 0.0), Chin()))
    for action in (TakahashiImada(), Chin(; α = 0.3)), U in (EwaldCoulombInteraction(1.0; tol = 1.0e-8), EwaldDipolarInteraction(0.5; tol = 1.0e-8))
        s = System(NoPotential(), U; N = 2, M = 6, β = 0.6, cell = Box(Periodic(5.0); dim = 3), action, seed = 1)
        @test check_invariants(s)
    end
end
