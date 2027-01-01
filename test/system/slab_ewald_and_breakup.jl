# ADR 0181, docs/derivations.md §56: exact 2D+1D slab Ewald (`Box(Periodic, Periodic, Open)` and all axis permutations) for Coulomb
# and aligned Dipolar interactions, plus Natoli-Ceperley optimised breakup inside the pair action.
# Self-contained, public-API-only verification.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo:
    BreakupShortRangePotential, EwaldCoulomb, EwaldDipolar, HostLoop,
    bead_term_vec, chain, check_invariants, interaction_self_energy, log_weight, log_weight_ratio,
    observe!, pair_hessian_vec, pair_potential, pair_potential_derivative,
    pair_potential_second_derivative, pair_value_and_gradient_vec, prepare_interaction,
    system_facts, volume

# Exact 2D square Wigner crystal Madelung constant in 3D space (z = 0):
# M_sq = lim_{R->Inf} [sum_{0 < |n| <= R} 1/|n| - 2 pi R] = -3.900264920001956...
const M_SQ_2D = -3.9002649200019558

# Exact 2D square lattice Epstein zeta sum sum_{n != 0} |n|^{-3} = 4 zeta(3/2) beta(3/2)
# for perpendicular dipoles (n_z = 1) on a unit square lattice:
const ZETA_SQ_DIP_PERP = 9.033621683100904

function sample_once(o, s)
    observe!(o, s)
    observe!(o, s)
    return estimate(o).mean
end

function check_vec_grad_hess_fd(U, r; hess_rtol = 1.0e-8)
    _, gx, gy, gz = pair_value_and_gradient_vec(U, r...)
    h = 1.0e-6
    @test gx ≈ (bead_term_vec(U, r[1] + h, r[2], r[3]) - bead_term_vec(U, r[1] - h, r[2], r[3])) / (2h) atol = 1.0e-6 rtol = 1.0e-6
    @test gy ≈ (bead_term_vec(U, r[1], r[2] + h, r[3]) - bead_term_vec(U, r[1], r[2] - h, r[3])) / (2h) atol = 1.0e-6 rtol = 1.0e-6
    @test gz ≈ (bead_term_vec(U, r[1], r[2], r[3] + h) - bead_term_vec(U, r[1], r[2], r[3] - h)) / (2h) atol = 1.0e-6 rtol = 1.0e-6

    xx, yy, zz, xy, xz, yz = pair_hessian_vec(U, r...)
    H = [xx xy xz; xy yy yz; xz yz zz]
    hh = 1.0e-4
    for b in 1:3
        grad(t) = collect(pair_value_and_gradient_vec(U, (r .+ t .* hh .* ntuple(==(b), 3))...)[2:4])
        col = (8 .* (grad(1) .- grad(-1)) .- (grad(2) .- grad(-2))) ./ (12 * hh)
        @test maximum(abs, H[:, b] .- col) <= hess_rtol * max(1.0, maximum(abs, H))
    end
    return nothing
end

function check_log_weight_oracles(s, spec, make_U, θ0, β, M)
    hτ = 1.0e-6
    hτ2 = 5.0e-4
    hθ = 1.0e-5
    hτ_mix = 1.0e-4
    hθ_mix = 1.0e-3
    τ0 = timestep(s)

    dlogw_dβ = (log_weight(s; τ = τ0 + hτ, U = spec) - log_weight(s; τ = τ0 - hτ, U = spec)) / (2 * hτ * M)
    @test isapprox(sample_once(ThermodynamicEnergy(s), s), -dlogw_dβ; rtol = 1.0e-6, atol = 1.0e-6)

    d2logw_dβ2 = (
        -log_weight(s; τ = τ0 + 2 * hτ2, U = spec) + 16 * log_weight(s; τ = τ0 + hτ2, U = spec) -
            30 * log_weight(s; τ = τ0, U = spec) + 16 * log_weight(s; τ = τ0 - hτ2, U = spec) -
            log_weight(s; τ = τ0 - 2 * hτ2, U = spec)
    ) / (12 * (hτ2 * M)^2)
    @test isapprox(sample_once(SpecificHeat(s), s), β^2 * d2logw_dβ2; rtol = 1.0e-6, atol = 1.0e-6)

    dlogw_dθ = (log_weight(s; U = make_U(θ0 + hθ)) - log_weight(s; U = make_U(θ0 - hθ))) / (2 * hθ)
    @test isapprox(sample_once(FreeEnergyDerivative(s; parameter = Parameter.Interaction), s), -dlogw_dθ / β; rtol = 1.0e-6, atol = 1.0e-6)

    d2logw_dθdβ = (
        (log_weight(s; τ = τ0 + hτ_mix, U = make_U(θ0 + hθ_mix)) - log_weight(s; τ = τ0 - hτ_mix, U = make_U(θ0 + hθ_mix))) -
            (log_weight(s; τ = τ0 + hτ_mix, U = make_U(θ0 - hθ_mix)) - log_weight(s; τ = τ0 - hτ_mix, U = make_U(θ0 - hθ_mix)))
    ) / (4 * hτ_mix * M * hθ_mix)
    @test isapprox(sample_once(ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction), s), -d2logw_dθdβ; rtol = 1.0e-6, atol = 1.0e-6)
    return nothing
end

# High-precision direct 2D lattice sum of dipolar pair potential v_dd(r + R_n) with Richardson
# extrapolation in the cutoff radius R_cut (error O(R_cut^{-1}) -> O(R_cut^{-3})).
function direct_slab_dipolar(D, nvec, Lu, Lv, u, v, z; Nmax = 120)
    nu, nv, nw = nvec
    s_raw(N) = begin
        tot = 0.0
        for iu in (-N):N, iv in (-N):N
            rx = u + iu * Lu
            ry = v + iv * Lv
            rz = z
            r2 = rx * rx + ry * ry + rz * rz
            r = sqrt(r2)
            rn = rx * nu + ry * nv + rz * nw
            tot += (r2 - 3.0 * rn * rn) / (r2 * r2 * r)
        end
        D * tot
    end
    # Midpoint Euler-Maclaurin expansion of the rectangular 2D sum over -N:N has leading tail
    # c_1 / (N + 0.5) + O((N + 0.5)^{-3}) (no 1/(N+0.5)^2 term by symmetry).
    n1 = Nmax ÷ 2
    n2 = Nmax
    s1 = s_raw(n1)
    s2 = s_raw(n2)
    return ((n2 + 0.5) * s2 - (n1 + 0.5) * s1) / (n2 - n1)
end

# Direct 2D lattice sum of a neutral 4-point quadrupole V(u1,v1,z) - V(u1,v2,z) - V(u2,v1,z) + V(u2,v2,z):
# cancels monopole (1/R), dipole (1/R^2), and isotropic quadrupole trace, so the 2D sum is
# absolutely convergent and matches slab Ewald to < 1e-7 directly.
function direct_slab_coulomb_quadrupole(g, Lu, Lv, u1, v1, u2, v2, z; Nmax = 100)
    tot = 0.0
    for iu in (-Nmax):Nmax, iv in (-Nmax):Nmax
        xL = iu * Lu
        yL = iv * Lv
        r11 = sqrt((u1 + xL)^2 + (v1 + yL)^2 + z^2)
        r12 = sqrt((u1 + xL)^2 + (v2 + yL)^2 + z^2)
        r21 = sqrt((u2 + xL)^2 + (v1 + yL)^2 + z^2)
        r22 = sqrt((u2 + xL)^2 + (v2 + yL)^2 + z^2)
        tot += inv(r11) - inv(r12) - inv(r21) + inv(r22)
    end
    return g * tot
end

# ---------------------------------------------------------------------------------------------
# Part 1: Exact 2D+1D Slab Ewald (Coulomb & Dipolar)
# ---------------------------------------------------------------------------------------------

@testset "Slab EwaldCoulomb: 2D Wigner crystal Madelung constant, α-invariance, z-shift and axis permutations" begin
    τ, λ = 0.1, 0.5
    g = 2.3
    a = 1.0
    slab_z = Box(Periodic(a), Periodic(a), Open())
    Uz = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-12), 3, τ, λ, slab_z)

    # 1. Exact 2D square Wigner crystal Madelung constant: v_self = (g/2) M_sq / a to < 1e-11
    vs_exact = 0.5 * g * M_SQ_2D / a
    @test interaction_self_energy(Uz) ≈ vs_exact atol = 1.0e-11 rtol = 1.0e-11

    # 2x2 supercell (L = 2a, N = 4 at z = z0): energy per particle equals (g/2) M_sq / a
    # AND is invariant to shifting all particles by any z0!
    slab_2x2 = Box(Periodic(2.0 * a), Periodic(2.0 * a), Open())
    U2 = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-12), 3, τ, λ, slab_2x2)
    for z0 in (0.0, 3.7, -19.4)
        pts = [(ix * a, jy * a, z0) for ix in 0:1 for jy in 0:1]
        e_tot = length(pts) * interaction_self_energy(U2)
        for p in 1:(length(pts) - 1), q in (p + 1):length(pts)
            dx = rem(pts[p][1] - pts[q][1], 2.0 * a, RoundNearest)
            dy = rem(pts[p][2] - pts[q][2], 2.0 * a, RoundNearest)
            dz = pts[p][3] - pts[q][3]
            e_tot += bead_term_vec(U2, dx, dy, dz)
        end
        @test e_tot / length(pts) ≈ vs_exact atol = 1.0e-11 rtol = 1.0e-11
    end

    # 2. α-invariance across a wide range on rectangular slab with off-plane Δz != 0
    rect_slab = Box(Periodic(2.5), Periodic(3.7), Open())
    A_eff = sqrt(2.5 * 3.7)
    r_test = (0.83, -1.21, 1.45)
    Uref = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-12), 3, τ, λ, rect_slab)
    v_ref, gx_ref, gy_ref, gz_ref = pair_value_and_gradient_vec(Uref, r_test...)
    H_ref = collect(pair_hessian_vec(Uref, r_test...))
    vs_ref = interaction_self_energy(Uref)
    for α_mult in (1.2, 1.8, 2.5, 3.5, 5.0)
        Uα = prepare_interaction(EwaldCoulombInteraction(g; α = α_mult / A_eff, tol = 1.0e-12), 3, τ, λ, rect_slab)
        v, gx, gy, gz = pair_value_and_gradient_vec(Uα, r_test...)
        H = collect(pair_hessian_vec(Uα, r_test...))
        @test v ≈ v_ref atol = 1.0e-10 rtol = 1.0e-10
        @test gx ≈ gx_ref atol = 1.0e-9 rtol = 1.0e-9
        @test gy ≈ gy_ref atol = 1.0e-9 rtol = 1.0e-9
        @test gz ≈ gz_ref atol = 1.0e-9 rtol = 1.0e-9
        @test maximum(abs, H .- H_ref) < 1.0e-8
        @test interaction_self_energy(Uα) ≈ vs_ref atol = 1.0e-10 rtol = 1.0e-10
    end

    # 3. Direct 2D lattice sum verification for off-plane Coulomb neutral quadrupole
    u1, v1, z1 = r_test
    u2, v2 = -0.52, 0.91
    q_ewald = bead_term_vec(Uref, u1, v1, z1) - bead_term_vec(Uref, u1, v2, z1) -
        bead_term_vec(Uref, u2, v1, z1) + bead_term_vec(Uref, u2, v2, z1)
    q_direct = direct_slab_coulomb_quadrupole(g, 2.5, 3.7, u1, v1, u2, v2, z1)
    @test q_ewald ≈ q_direct atol = 1.0e-7 rtol = 1.0e-7

    # 4. All 3 open-axis permutations produce identical physics (value, permuted gradient, permuted Hessian, self-energy)
    slab_x = Box(Open(), Periodic(2.5), Periodic(3.7))
    slab_y = Box(Periodic(2.5), Open(), Periodic(3.7))
    Ux = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-12), 3, τ, λ, slab_x)
    Uy = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-12), 3, τ, λ, slab_y)
    @test interaction_self_energy(Ux) ≈ vs_ref atol = 1.0e-12
    @test interaction_self_energy(Uy) ≈ vs_ref atol = 1.0e-12

    # For open_axis = 1: (w, u, v) = (x, y, z) -> r_x = (1.45, 0.83, -1.21)
    vx, gxx, gxy, gxz = pair_value_and_gradient_vec(Ux, 1.45, 0.83, -1.21)
    @test vx ≈ v_ref atol = 1.0e-12
    @test [gxx, gxy, gxz] ≈ [gz_ref, gx_ref, gy_ref] atol = 1.0e-11
    # For open_axis = 2: (u, w, v) = (x, y, z) -> r_y = (0.83, 1.45, -1.21)
    vy, gyx, gyy, gyz = pair_value_and_gradient_vec(Uy, 0.83, 1.45, -1.21)
    @test vy ≈ v_ref atol = 1.0e-12
    @test [gyx, gyy, gyz] ≈ [gx_ref, gz_ref, gy_ref] atol = 1.0e-11

    # 5. Analytic gradient and Hessian vs finite differences on all 3 open-axis permutations
    for (U_p, r_p) in ((Uref, r_test), (Ux, (1.45, 0.83, -1.21)), (Uy, (0.83, 1.45, -1.21)))
        check_vec_grad_hess_fd(U_p, r_p)
    end
end

@testset "Slab EwaldDipolar: Epstein zeta self-energy, tracelessness, direct sum, α-invariance, gradient and Hessian" begin
    τ, λ = 0.1, 0.5
    D = 1.7
    sq_slab = Box(Periodic(1.0), Periodic(1.0), Open())
    Udz_sq = prepare_interaction(EwaldDipolarInteraction(D; axis = (0.0, 0.0, 1.0), tol = 1.0e-12), 3, τ, λ, sq_slab)
    Udx_sq = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 0.0, 0.0), tol = 1.0e-12), 3, τ, λ, sq_slab)
    Udy_sq = prepare_interaction(EwaldDipolarInteraction(D; axis = (0.0, 1.0, 0.0), tol = 1.0e-12), 3, τ, λ, sq_slab)

    # 1. Exact 2D square lattice Epstein zeta self-energy for perpendicular dipoles
    @test interaction_self_energy(Udz_sq) ≈ 0.5 * D * ZETA_SQ_DIP_PERP atol = 1.0e-10 rtol = 1.0e-10
    # In-plane dipoles have v_self(x) = v_self(y) = -(1/2) v_self(z) by symmetry + tracelessness
    @test interaction_self_energy(Udx_sq) ≈ -0.5 * interaction_self_energy(Udz_sq) atol = 1.0e-11
    @test abs(interaction_self_energy(Udx_sq) + interaction_self_energy(Udy_sq) + interaction_self_energy(Udz_sq)) < 1.0e-11

    # 2. Rectangular slab: exact tracelessness, α-invariance, direct 2D lattice sum, gradient & Hessian
    rect_slab = Box(Periodic(2.5), Periodic(3.7), Open())
    A_eff = sqrt(2.5 * 3.7)
    r_test = (0.71, -1.04, 0.93)
    Udx = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 0.0, 0.0), tol = 1.0e-12), 3, τ, λ, rect_slab)
    Udy = prepare_interaction(EwaldDipolarInteraction(D; axis = (0.0, 1.0, 0.0), tol = 1.0e-12), 3, τ, λ, rect_slab)
    Udz = prepare_interaction(EwaldDipolarInteraction(D; axis = (0.0, 0.0, 1.0), tol = 1.0e-12), 3, τ, λ, rect_slab)
    Udt = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), tol = 1.0e-12), 3, τ, λ, rect_slab)

    # Tracelessness at arbitrary off-plane points and self-energy
    @test abs(interaction_self_energy(Udx) + interaction_self_energy(Udy) + interaction_self_energy(Udz)) < 1.0e-11
    for r in (r_test, (0.5, 0.0, 0.0), (0.3, -0.7, 2.8), (1.25, 1.85, 0.6))
        @test abs(bead_term_vec(Udx, r...) + bead_term_vec(Udy, r...) + bead_term_vec(Udz, r...)) < 1.0e-11
    end

    # Direct 2D lattice sum check for perpendicular, in-plane, and tilted dipoles at Δz != 0
    for (U_case, ax) in ((Udz, (0.0, 0.0, 1.0)), (Udx, (1.0, 0.0, 0.0)), (Udt, (1.0, 2.0, 3.0)))
        nrm = sqrt(sum(abs2, ax))
        nvec = (ax[1] / nrm, ax[2] / nrm, ax[3] / nrm)
        v_ew = bead_term_vec(U_case, r_test...)
        v_dir = direct_slab_dipolar(D, nvec, 2.5, 3.7, r_test...)
        @test v_ew ≈ v_dir atol = 1.0e-5 rtol = 1.0e-5
    end

    # α-invariance for perpendicular and tilted dipoles
    for (axis, Uref) in (((0.0, 0.0, 1.0), Udz), ((1.0, 2.0, 3.0), Udt))
        v_ref, gx_ref, gy_ref, gz_ref = pair_value_and_gradient_vec(Uref, r_test...)
        H_ref = collect(pair_hessian_vec(Uref, r_test...))
        vs_ref = interaction_self_energy(Uref)
        for α_mult in (1.5, 2.0, 3.0, 4.5)
            Ud = prepare_interaction(EwaldDipolarInteraction(D; axis, α = α_mult / A_eff, tol = 1.0e-12), 3, τ, λ, rect_slab)
            v, gx, gy, gz = pair_value_and_gradient_vec(Ud, r_test...)
            H = collect(pair_hessian_vec(Ud, r_test...))
            @test v ≈ v_ref atol = 1.0e-10 rtol = 1.0e-10
            @test gx ≈ gx_ref atol = 1.0e-9 rtol = 1.0e-9
            @test gy ≈ gy_ref atol = 1.0e-9 rtol = 1.0e-9
            @test gz ≈ gz_ref atol = 1.0e-9 rtol = 1.0e-9
            @test maximum(abs, H .- H_ref) < 1.0e-8
            @test interaction_self_energy(Ud) ≈ vs_ref atol = 1.0e-10 rtol = 1.0e-10
        end
    end

    # Permutation check across open_axis ∈ {1, 2, 3} with tilted dipole
    slab_x = Box(Open(), Periodic(2.5), Periodic(3.7))
    slab_y = Box(Periodic(2.5), Open(), Periodic(3.7))
    Udt_x = prepare_interaction(EwaldDipolarInteraction(D; axis = (3.0, 1.0, 2.0), tol = 1.0e-12), 3, τ, λ, slab_x)
    Udt_y = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 3.0, 2.0), tol = 1.0e-12), 3, τ, λ, slab_y)
    v_ref, gx_ref, gy_ref, gz_ref = pair_value_and_gradient_vec(Udt, r_test...)
    @test interaction_self_energy(Udt_x) ≈ interaction_self_energy(Udt) atol = 1.0e-12
    @test interaction_self_energy(Udt_y) ≈ interaction_self_energy(Udt) atol = 1.0e-12
    vx, gxx, gxy, gxz = pair_value_and_gradient_vec(Udt_x, r_test[3], r_test[1], r_test[2])
    @test vx ≈ v_ref atol = 1.0e-12
    @test [gxx, gxy, gxz] ≈ [gz_ref, gx_ref, gy_ref] atol = 1.0e-11
    vy, gyx, gyy, gyz = pair_value_and_gradient_vec(Udt_y, r_test[1], r_test[3], r_test[2])
    @test vy ≈ v_ref atol = 1.0e-12
    @test [gyx, gyy, gyz] ≈ [gx_ref, gz_ref, gy_ref] atol = 1.0e-11

    # Analytic gradient and Hessian vs finite differences (including tilted dipole cross terms)
    for (U_p, r_p) in ((Udz, r_test), (Udx, r_test), (Udt, r_test), (Udt_x, (r_test[3], r_test[1], r_test[2])))
        check_vec_grad_hess_fd(U_p, r_p)
    end
end

@testset "Slab Ewald: large |Δz| overflow safety and exact asymptotics" begin
    slab = Box(Periodic(2.0), Periodic(3.0), Open())
    A = 6.0
    g = 1.5
    D = 1.2
    Uc = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-12), 3, 0.1, 0.5, slab)
    Ud = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), tol = 1.0e-12), 3, 0.1, 0.5, slab)

    for dz in (50.0, -50.0, 500.0, -500.0)
        vc, gxc, gyc, gzc = pair_value_and_gradient_vec(Uc, 0.4, -0.7, dz)
        Hc = pair_hessian_vec(Uc, 0.4, -0.7, dz)
        @test isfinite(vc) && isfinite(gxc) && isfinite(gyc) && isfinite(gzc)
        @test all(isfinite, Hc)
        # Asymptotic neutralizing-sheet limit: V(z) -> -(2π g / A) |z|, ∂_z V -> -(2π g / A) sign(z)
        @test vc ≈ -(2π * g / A) * abs(dz) atol = 1.0e-10 rtol = 1.0e-10
        @test gzc ≈ -(2π * g / A) * sign(dz) atol = 1.0e-10 rtol = 1.0e-10
        @test abs(gxc) < 1.0e-12 && abs(gyc) < 1.0e-12

        vd, gxd, gyd, gzd = pair_value_and_gradient_vec(Ud, 0.4, -0.7, dz)
        Hd = pair_hessian_vec(Ud, 0.4, -0.7, dz)
        @test isfinite(vd) && isfinite(gxd) && isfinite(gyd) && isfinite(gzd)
        @test all(isfinite, Hd)
        # Dipolar sheet field decays exponentially ~ exp(-k_min |z|) -> 0 for |z| >= 50
        @test abs(vd) < 1.0e-12
        @test abs(gxd) < 1.0e-12 && abs(gyd) < 1.0e-12 && abs(gzd) < 1.0e-12
    end
end

@testset "Slab Ewald: log_weight derivative oracles across Primitive, TakahashiImada and Chin" begin
    slab = Box(Periodic(5.0), Periodic(6.0), Open())
    V_trap = HarmonicTrap(1.5)
    M, β, λ = 6, 1.2, 0.5

    cases = (
        (
            "Slab EwaldCoulomb",
            g -> EwaldCoulombInteraction(g; tol = 1.0e-10),
            1.6,
            (Primitive(), TakahashiImada(), Chin(; α = 0.3)),
        ),
        (
            "Slab EwaldDipolar (rcore)",
            D -> EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), rcore = 0.15, tol = 1.0e-10),
            0.4,
            (Primitive(),),
        ),
        (
            "Slab EwaldDipolar (4th-order)",
            D -> EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), tol = 1.0e-10),
            0.35,
            (TakahashiImada(), Chin(; α = 0.3)),
        ),
    )

    for (cname, make_U, θ0, actions) in cases, action in actions
        spec = make_U(θ0)
        s = System(V_trap, spec; N = 3, M, β, cell = slab, λ, action, seed = 501, initial_extent = 1.0)
        thermalise!(s, (Displace(0.3), Reshape(3)); steps = 60)
        @test check_invariants(s)

        check_log_weight_oracles(s, spec, make_U, θ0, β, M)

        # Pressure requires an all-periodic cell
        @test_throws ArgumentError Pressure(s)
    end

    # VirialEnergy and CentroidVirialEnergy statistical agreement with ThermodynamicEnergy on a slab
    large_slab = Box(Periodic(16.0), Periodic(18.0), Open())
    for action in (Primitive(), TakahashiImada())
        s = System(HarmonicTrap(1.5), EwaldCoulombInteraction(1.0; tol = 1.0e-8); N = 2, M = 4, β = 1.0, cell = large_slab, λ, action, seed = 510, initial_extent = 1.0)
        thermalise!(s, (Displace(0.4), Reshape(2)); steps = 200)
        obs = (E = ThermodynamicEnergy(s), Ev = VirialEnergy(s), Ec = CentroidVirialEnergy(s))
        measure!(s, (Displace(0.4), Reshape(2)), obs; steps = 6_000, every = 4)
        @test abs(estimate(obs.Ev).mean - estimate(obs.E).mean) < 4.0 * hypot(estimate(obs.Ev).error, estimate(obs.E).error)
        @test abs(estimate(obs.Ec).mean - estimate(obs.E).mean) < 4.0 * hypot(estimate(obs.Ec).error, estimate(obs.E).error)
    end
end

@testset "Slab EwaldDipolar: exact finite-M GrandCanonical N ∈ {0, 1} self-energy stationarity" begin
    # 1D harmonic oscillator on open z-axis + 2D periodic box (Lx, Ly):
    # Z_1 / Z_0 = Z_free(Lx) * Z_free(Ly) * Z_HO(k_z; M, τ) * exp(β (μ - v_self)) is exact at finite M!
    struct ZAxisTrap <: PathIntegralMonteCarlo.AbstractPotential
        k::Float64
    end
    PathIntegralMonteCarlo.potential(V::ZAxisTrap, x) = 0.5 * V.k * x[3]^2
    PathIntegralMonteCarlo.is_confining(::ZAxisTrap) = false
    PathIntegralMonteCarlo.is_confining(::ZAxisTrap, d::Integer) = d == 3
    PathIntegralMonteCarlo.cloud_size(V::ZAxisTrap, λ::Float64, β::Float64) =
        sqrt(1.0 / (V.k * β) + sqrt(λ / (2.0 * V.k)))
    PathIntegralMonteCarlo.check_dimension(::ZAxisTrap, dim::Int) =
        dim == 3 || throw(ArgumentError("ZAxisTrap requires dim = 3"))

    Lx, Ly = 3.0, 4.0
    slab = Box(Periodic(Lx), Periodic(Ly), Open())
    β, M, λ = 1.2, 4, 0.5
    τ = β / M
    kz = 2.0
    ω = sqrt(2.0 * λ * kz)

    function exact_free_1d(L, β, λ)
        z = 0.0
        for n in -25:25
            z += exp(-β * λ * (2π * n / L)^2)
        end
        return z
    end
    # Exact finite-M Primitive partition function of 1D harmonic oscillator:
    # Z_HO(M, τ) = 1 / (2 sinh(M * asinh(τ ω / 2)))
    u_ho = asinh(0.5 * τ * ω)
    z_ho = 1.0 / (2.0 * sinh(M * u_ho))
    z1_free = exact_free_1d(Lx, β, λ) * exact_free_1d(Ly, β, λ) * z_ho

    μ = -1.2
    U = prepare_interaction(EwaldDipolarInteraction(0.8; axis = (0.0, 0.0, 1.0), rcore = 0.15, tol = 1.0e-8), 3, τ, λ, slab)
    vs = interaction_self_energy(U)
    ratio = z1_free * exp(β * (μ - vs))
    n_exact = ratio / (1.0 + ratio)

    s = System(ZAxisTrap(kz), U; N = 1, M, β, λ, cell = slab, ensemble = GrandCanonical(μ; capacity = 1), seed = 521)
    m = worm_moves(s)
    thermalise!(s, m; steps = 6_000)
    N_obs = ParticleNumber(s)
    measure!(s, m, (N_obs,); steps = 60_000, every = 4)
    @test check_invariants(s)
    ne = estimate(N_obs)
    @test abs(ne.mean - n_exact) < 4.0 * ne.error
end

# ---------------------------------------------------------------------------------------------
# Part 2: Natoli-Ceperley Optimised Breakup inside Ewald and Pair Actions
# ---------------------------------------------------------------------------------------------

@testset "OptimisedBreakup: strictly lower RMS error than GaussianBreakup at identical (r_c, k_c)" begin
    L = 1.0
    cub = Box(Periodic(L); dim = 3)
    τ, λ = 0.1, 0.5
    g = 1.0
    D = 1.0

    # High-accuracy reference Ewald (tol = 1e-13)
    Uc_ref = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-13), 3, τ, λ, cub)
    Ud_ref = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), tol = 1.0e-13), 3, τ, λ, cub)

    # Identical (r_c, k_c) comparison across two cutoffs: r_c = 0.45 (< L/2), k_c ∈ {4, 6} * 2π / L
    rcut = 0.45
    pts = [
        ((i - 0.37) / 4.0 - 0.5, (j - 0.61) / 4.0 - 0.5, (k - 0.23) / 4.0 - 0.5)
            for i in 1:4 for j in 1:4 for k in 1:4
    ]
    for n_shell in (4, 6)
        kcut = n_shell * 2π / L
        α_bal = sqrt(kcut / (2.0 * rcut))
        s_bal = α_bal * rcut
        tol_gauss = exp(-(max(s_bal - 0.5, 0.5))^2)

        Uc_opt = prepare_interaction(
            EwaldCoulombInteraction(g; breakup = OptimisedBreakup(; rcut, kcut, order = 6)),
            3, τ, λ, cub,
        )
        Uc_gau = prepare_interaction(
            EwaldCoulombInteraction(g; α = α_bal, tol = tol_gauss, breakup = GaussianBreakup()),
            3, τ, λ, cub,
        )
        Ud_opt = prepare_interaction(
            EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), breakup = OptimisedBreakup(; rcut, kcut, order = 6)),
            3, τ, λ, cub,
        )
        Ud_gau = prepare_interaction(
            EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), α = α_bal, tol = tol_gauss, breakup = GaussianBreakup()),
            3, τ, λ, cub,
        )

        rms_c_opt = sqrt(sum((bead_term_vec(Uc_opt, r...) - bead_term_vec(Uc_ref, r...))^2 for r in pts) / length(pts))
        rms_c_gau = sqrt(sum((bead_term_vec(Uc_gau, r...) - bead_term_vec(Uc_ref, r...))^2 for r in pts) / length(pts))
        rms_d_opt = sqrt(sum((bead_term_vec(Ud_opt, r...) - bead_term_vec(Ud_ref, r...))^2 for r in pts) / length(pts))
        rms_d_gau = sqrt(sum((bead_term_vec(Ud_gau, r...) - bead_term_vec(Ud_ref, r...))^2 for r in pts) / length(pts))

        @test rms_c_opt < 0.05 * rms_c_gau
        @test rms_d_opt < 0.1 * rms_d_gau
        @test abs(interaction_self_energy(Uc_opt) - interaction_self_energy(Uc_ref)) <
            abs(interaction_self_energy(Uc_gau) - interaction_self_energy(Uc_ref))
        if n_shell == 6
            @test rms_c_opt < 0.02 * rms_c_gau
            @test rms_c_opt < 5.0e-7
            @test rms_d_opt < 0.05 * rms_d_gau
            @test interaction_self_energy(Uc_opt) ≈ interaction_self_energy(Uc_ref) atol = 5.0e-6
            @test interaction_self_energy(Ud_opt) ≈ interaction_self_energy(Ud_ref) atol = 5.0e-3
            @test abs(interaction_self_energy(Ud_opt) - interaction_self_energy(Ud_ref)) <
                abs(interaction_self_energy(Ud_gau) - interaction_self_energy(Ud_ref))
        end
    end

    # Verify standalone optimised_breakup short-range potential smoothness and exact finite range
    kcut = 6.0 * 2π / L
    Uc_opt = prepare_interaction(
        EwaldCoulombInteraction(g; breakup = OptimisedBreakup(; rcut, kcut, order = 6)),
        3, τ, λ, cub,
    )
    bk = optimised_breakup(EwaldCoulombInteraction(g; tol = 1.0e-10), cub; rcut, kcut, order = 6)
    @test bk.short isa BreakupShortRangePotential
    @test bk.long isa EwaldCoulomb
    # The continuum estimate of the RMS error against the error measured at the points, in two cells and at three cutoffs
    for (cell, strength) in ((cub, g), (Box(Periodic(2.0), Periodic(3.0), Periodic(4.0)), 2.5)), kcut_L in (30.0, 40.0, 60.0)
        kc = kcut_L / cell.length[1]
        reference = prepare_interaction(EwaldCoulombInteraction(strength; tol = 1.0e-13), 3, τ, λ, cell)
        U = prepare_interaction(EwaldCoulombInteraction(strength; breakup = OptimisedBreakup(; kcut = kc)), 3, τ, λ, cell)
        measured = sqrt(sum((bead_term_vec(U, (r .* cell.length)...) - bead_term_vec(reference, (r .* cell.length)...))^2 for r in pts) / length(pts))
        @test 0.75 < optimised_breakup(EwaldCoulombInteraction(strength), cell; kcut = kc).rms_error / measured < 1.33
    end
    # Exact zero for r >= rcut and C^2 continuity at r -> rcut^-
    @test pair_potential(bk.short, rcut) == 0.0
    @test pair_potential(bk.short, rcut + 0.1) == 0.0
    @test pair_potential_derivative(bk.short, rcut) == 0.0
    @test pair_potential_second_derivative(bk.short, rcut) == 0.0
    eps_r = 1.0e-7
    @test abs(pair_potential(bk.short, rcut - eps_r)) < 1.0e-12
    @test abs(pair_potential_derivative(bk.short, rcut - eps_r)) < 1.0e-10
    @test abs(pair_potential_second_derivative(bk.short, rcut - eps_r)) < 1.0e-4

    # Finite-difference derivatives of BreakupShortRangePotential
    r0 = 0.21
    h = 1.0e-6
    @test pair_potential_derivative(bk.short, r0) ≈
        (pair_potential(bk.short, r0 + h) - pair_potential(bk.short, r0 - h)) / (2h) atol = 1.0e-6 rtol = 1.0e-6
    @test pair_potential_second_derivative(bk.short, r0) ≈
        (pair_potential_derivative(bk.short, r0 + h) - pair_potential_derivative(bk.short, r0 - h)) / (2h) atol = 1.0e-5 rtol = 1.0e-5

    # Exact identity: short(r) + long(r) == Uc_opt(r) everywhere!
    for r in pts
        rnorm = sqrt(r[1]^2 + r[2]^2 + r[3]^2)
        @test pair_potential(bk.short, rnorm) + bead_term_vec(bk.long, r...) ≈ bead_term_vec(Uc_opt, r...) atol = 1.0e-12
    end
end

@testset "OptimisedBreakup: analytic gradient, Hessian and log_weight derivative oracles" begin
    rect3 = Box(Periodic(4.0), Periodic(5.0), Periodic(6.0))
    M, β, λ = 6, 1.2, 0.5
    hs = 1.0e-6

    # Analytic gradient and Hessian vs finite differences for both Coulomb and Dipolar OptimisedBreakup
    Uc = prepare_interaction(EwaldCoulombInteraction(1.8; tol = 1.0e-10, breakup = OptimisedBreakup()), 3, β / M, λ, rect3)
    Ud = prepare_interaction(EwaldDipolarInteraction(0.6; axis = (1.0, 2.0, 3.0), tol = 1.0e-10, breakup = OptimisedBreakup()), 3, β / M, λ, rect3)
    for U in (Uc, Ud), r_test in ((0.41, -0.53, 0.62), (1.7, -2.1, 2.4))
        check_vec_grad_hess_fd(U, r_test; hess_rtol = 1.0e-7)
    end

    # log_weight derivative oracles across Primitive, TakahashiImada and Chin (including exact Pressure!)
    cases = (
        (
            "Optimised Coulomb",
            g -> EwaldCoulombInteraction(g; tol = 1.0e-10, breakup = OptimisedBreakup()),
            1.8,
            (Primitive(), TakahashiImada(), Chin(; α = 0.3)),
        ),
        (
            "Optimised Dipolar (4th-order)",
            D -> EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), tol = 1.0e-10, breakup = OptimisedBreakup()),
            0.4,
            (TakahashiImada(), Chin(; α = 0.3)),
        ),
    )

    for (cname, make_U, θ0, actions) in cases, action in actions
        spec = make_U(θ0)
        s = System(NoPotential(), spec; N = 3, M, β, cell = rect3, λ, action, seed = 601)
        thermalise!(s, (Displace(0.3), Reshape(3)); steps = 60)
        @test check_invariants(s)

        check_log_weight_oracles(s, spec, make_U, θ0, β, M)

        dlogw_ds = (
            log_weight(s; scale = 1.0 + hs, scale_cell = true, U = spec) -
                log_weight(s; scale = 1.0 - hs, scale_cell = true, U = spec)
        ) / (2 * hs)
        P_fd = (3 * nparticles(s) * M + dlogw_ds) / (3 * β * volume(rect3))
        @test isapprox(sample_once(Pressure(s), s), P_fd; rtol = 1.0e-6, atol = 1.0e-6)
    end
end

@testset "OptimisedBreakup: finite-M PIMC energy agreement (Gaussian vs Optimised vs primitive split)" begin
    cub = Box(Periodic(6.0); dim = 3)
    N, M, β, λ = 3, 6, 1.0, 0.5
    g = 1.5

    # 1. GaussianBreakup reference chain
    s_gau = System(NoPotential(), EwaldCoulombInteraction(g; tol = 1.0e-10); N, M, β, λ, cell = cub, seed = 701)
    m_gau = (Displace(0.6), Reshape(3), Permute(3))
    thermalise!(s_gau, m_gau; steps = 3_000)
    E_gau = ThermodynamicEnergy(s_gau)
    P_gau = Pressure(s_gau)
    measure!(s_gau, m_gau, (E_gau, P_gau); steps = 25_000, every = 4)

    # 2. OptimisedBreakup inside EwaldCoulomb
    s_opt = System(NoPotential(), EwaldCoulombInteraction(g; tol = 1.0e-10, breakup = OptimisedBreakup()); N, M, β, λ, cell = cub, seed = 702)
    m_opt = (Displace(0.6), Reshape(3), Permute(3))
    thermalise!(s_opt, m_opt; steps = 3_000)
    E_opt = ThermodynamicEnergy(s_opt)
    P_opt = Pressure(s_opt)
    measure!(s_opt, m_opt, (E_opt, P_opt); steps = 25_000, every = 4)

    # 3. Split InteractionSum(PrimitivePairInteraction(short), long)
    bk = optimised_breakup(EwaldCoulombInteraction(g; tol = 1.0e-10), cub)
    U_split_prim = InteractionSum(PrimitivePairInteraction(bk.short; rmax = bk.rcut, cutoff = CutoffMode.ShiftedForce), bk.long)
    s_sp = System(NoPotential(), U_split_prim; N, M, β, λ, cell = cub, seed = 703)
    m_sp = (Displace(0.6), Reshape(3), Permute(3))
    thermalise!(s_sp, m_sp; steps = 3_000)
    E_sp = ThermodynamicEnergy(s_sp)
    measure!(s_sp, m_sp, (E_sp,); steps = 25_000, every = 4)

    eg, eo, es = estimate(E_gau), estimate(E_opt), estimate(E_sp)
    pg, po = estimate(P_gau), estimate(P_opt)
    @test abs(eg.mean - eo.mean) < 4.0 * hypot(eg.error, eo.error)
    @test abs(eg.mean - es.mean) < 4.0 * hypot(eg.error, es.error)
    @test abs(pg.mean - po.mean) < 4.0 * hypot(pg.error, po.error)
end

@testset "OptimisedBreakup: two charges with the matrix-squaring split against the Gaussian sum at large M" begin
    # The pair action of the short-range part is exact, so few beads reach the energy that the primitive action of the
    # unsplit sum reaches at many. The self energies add 2 v_self = -0.71, over 100 times the error of the difference.
    cub = Box(Periodic(6.0); dim = 3)
    U = EwaldCoulombInteraction(1.5; tol = 1.0e-10)
    bk = optimised_breakup(U, cub)
    split = InteractionSum(PairPotentialInteraction(bk.short; rmax = bk.rcut, ngrid = 32, nangle = 12, nsquare = 6), bk.long)
    energies = map(((split, 6, 704), (U, 24, 705))) do (interaction, M, seed)
        s = System(NoPotential(), interaction; N = 2, M, β = 1.0, λ = 0.5, cell = cub, seed)
        moves = (Displace(1.5), Reshape(M ÷ 2), Permute(M ÷ 2))
        thermalise!(s, moves; steps = 5_000)
        E = CentroidVirialEnergy(s)
        measure!(s, moves, (E,); steps = 60_000, every = 4)
        @test check_invariants(s)
        estimate(E)
    end
    @test abs(energies[1].mean - energies[2].mean) < 4.0 * hypot(energies[1].error, energies[2].error)
    @test hypot(energies[1].error, energies[2].error) < 0.02
end

@testset "OptimisedBreakup: the default error does not grow with the order" begin
    cub = Box(Periodic(1.0); dim = 3)
    for tol in (1.0e-4, 1.0e-12)
        estimates = [optimised_breakup(EwaldCoulombInteraction(1.0; tol), cub; order).rms_error for order in 1:12]
        @test issorted(estimates; rev = true)
    end
    dipoles(; kwargs...) = prepare_interaction(EwaldDipolarInteraction(1.0; axis = (1.0, 2.0, 3.0), kwargs...), 3, 0.1, 0.5, cub)
    reference = dipoles(; tol = 1.0e-14)
    pts = [((i - 0.37) / 4 - 0.5, (j - 0.61) / 4 - 0.5, (k - 0.23) / 4 - 0.5) for i in 1:4 for j in 1:4 for k in 1:4]
    errors = map((4, 6, 8, 10, 12)) do order
        U = dipoles(; tol = 1.0e-12, breakup = OptimisedBreakup(; order))
        sqrt(sum((bead_term_vec(U, r...) - bead_term_vec(reference, r...))^2 for r in pts) / length(pts))
    end
    @test issorted(errors; rev = true)
end

@testset "OptimisedBreakup: ShortRangeScreen evaluates the short-range part of the breakup" begin
    # The full sum and its split into `short` and `long` have the same weight and the same short-range part, so the
    # same seed draws the same chain through both stages of the delayed acceptance.
    cub = Box(Periodic(5.0); dim = 3)
    U = EwaldCoulombInteraction(4.0; tol = 1.0e-8)
    bk = optimised_breakup(U, cub)
    full = EwaldCoulombInteraction(4.0; tol = 1.0e-8, breakup = OptimisedBreakup(; smoothness = 2))
    split = InteractionSum(PrimitivePairInteraction(bk.short; rmax = bk.rcut), bk.long)
    chains = map((full, split)) do interaction
        s = System(NoPotential(), interaction; N = 4, M = 8, β = 2.0, cell = cub, seed = 710)
        moves = map(m -> DelayedAcceptance(m, ShortRangeScreen()), (Displace(0.8), Reshape(4), Permute(4)))
        thermalise!(s, moves; steps = 300)
        @test check_invariants(s)
        (; s, moves)
    end
    @test positions(chains[1].s) ≈ positions(chains[2].s) rtol = 1.0e-10
    for (a, b) in zip(chains[1].moves, chains[2].moves)
        @test 0.0 < stage1_acceptance_rate(a) < 1.0
        @test stage1_acceptance_rate(a) == stage1_acceptance_rate(b)
    end
end

@testset "Slab Ewald & OptimisedBreakup: boundary refusals" begin
    slab = Box(Periodic(4.0), Periodic(5.0), Open())
    cub = Box(Periodic(4.0); dim = 3)

    # OptimisedBreakup refuses slab cells (identically in System and system_facts)
    for U in (
            EwaldCoulombInteraction(1.0; breakup = OptimisedBreakup()),
            EwaldDipolarInteraction(0.5; rcore = 0.2, breakup = OptimisedBreakup()),
        )
        err_s = try
            System(HarmonicTrap(1.0), U; N = 2, M = 4, β = 1.0, cell = slab, seed = 1)
            nothing
        catch e
            e
        end
        err_f = try
            system_facts(HarmonicTrap(1.0), U; N = 2, M = 4, β = 1.0, cell = slab, seed = 1)
            nothing
        catch e
            e
        end
        @test err_s isa ArgumentError
        @test err_f isa ArgumentError
        @test sprint(showerror, err_s) == sprint(showerror, err_f)
    end

    # optimised_breakup refuses slab cell and rcut >= Lmin/2
    @test_throws ArgumentError optimised_breakup(EwaldCoulombInteraction(1.0), slab)
    @test_throws ArgumentError optimised_breakup(EwaldCoulombInteraction(1.0), cub; rcut = 2.0)

    # kcut below the shortest reciprocal vector 2π/L of the cell leaves no reciprocal sum
    for kcut in (0.1, 0.99 * 2π / 4.0)
        breakup = OptimisedBreakup(; kcut)
        @test_throws "shortest reciprocal vector" prepare_interaction(EwaldCoulombInteraction(1.0; breakup), 3, 0.1, 0.5, cub)
        @test_throws "shortest reciprocal vector" prepare_interaction(EwaldDipolarInteraction(1.0; breakup), 3, 0.1, 0.5, cub)
        @test_throws "shortest reciprocal vector" optimised_breakup(EwaldCoulombInteraction(1.0), cub; kcut)
    end

    # The energy of slab charges falls as -N³ in a trap: no chemical potential bounds the grand-canonical sum
    charges = EwaldCoulombInteraction(1.5; tol = 1.0e-6)
    for U in (
            charges, ScaledInteraction(charges, 0.5), InteractionSum(charges, HarmonicInteraction(0.25)),
            ScaledInteraction(InteractionSum(HarmonicInteraction(0.25), charges), 0.5), prepare_interaction(charges, 3, 0.25, 0.5, slab),
        )
        for build in (System, system_facts)
            @test_throws "needs the Canonical ensemble" build(HarmonicTrap(1.0), U; N = 1, M = 4, β = 1.0, cell = slab, ensemble = GrandCanonical(-2.5; capacity = 1), seed = 1)
        end
        @test system_facts(HarmonicTrap(1.0), U; N = 2, M = 4, β = 1.0, cell = slab, seed = 1) isa PathIntegralMonteCarlo.SystemFacts
    end

    # Invalid OptimisedBreakup parameters
    @test_throws ArgumentError OptimisedBreakup(; rcut = -1.0)
    @test_throws ArgumentError OptimisedBreakup(; kcut = -1.0)
    @test_throws ArgumentError OptimisedBreakup(; order = 0)
    @test_throws ArgumentError OptimisedBreakup(; order = 13)
    @test_throws ArgumentError OptimisedBreakup(; smoothness = 7)
    @test_throws ArgumentError prepare_interaction(EwaldCoulombInteraction(1.0; breakup = OptimisedBreakup(; smoothness = 1)), 3, 0.1, 0.5, cub)
    @test_throws ArgumentError prepare_interaction(EwaldDipolarInteraction(1.0; breakup = OptimisedBreakup(; smoothness = 3)), 3, 0.1, 0.5, cub)

    # Non-zero α is only meaningful for GaussianBreakup and must be rejected with OptimisedBreakup
    @test_throws ArgumentError EwaldCoulombInteraction(1.0; α = 1.5, breakup = OptimisedBreakup())
    @test_throws ArgumentError EwaldDipolarInteraction(0.5; α = 1.5, breakup = OptimisedBreakup())

    # Pressure refuses OptimisedBreakup whenever explicit fixed rcut > 0 or kcut > 0 is supplied
    for b_fixed in (OptimisedBreakup(; rcut = 1.5), OptimisedBreakup(; kcut = 8.0), OptimisedBreakup(; rcut = 1.5, kcut = 8.0))
        s_cf = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-6, breakup = b_fixed); N = 2, M = 4, β = 1.0, cell = cub, seed = 2)
        @test_throws ArgumentError Pressure(s_cf)
        s_df = System(NoPotential(), EwaldDipolarInteraction(0.4; tol = 1.0e-6, breakup = b_fixed); N = 2, M = 4, β = 1.0, cell = cub, action = TakahashiImada(), seed = 3)
        @test_throws ArgumentError Pressure(s_df)
    end
    # Empty polynomial vector in BreakupShortRangePotential is bounds-safe (no OOB read)
    V_empty = BreakupShortRangePotential(1.0, 2.0, Float64[], UInt64(1))
    @test pair_potential(V_empty, 1.0) == 1.0
    @test pair_potential_derivative(V_empty, 1.0) == -1.0
    @test pair_potential_second_derivative(V_empty, 1.0) == 2.0

    # EventChainDisplace refuses slab Ewald and OptimisedBreakup cleanly
    s_sl = System(HarmonicTrap(1.0), EwaldCoulombInteraction(1.0; tol = 1.0e-6); N = 2, M = 4, β = 1.0, cell = slab, seed = 1)
    @test_throws ArgumentError thermalise!(s_sl, (EventChainDisplace(0.5), Reshape(2)); steps = 2)
    s_ob = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-6, breakup = OptimisedBreakup()); N = 2, M = 4, β = 1.0, cell = cub, seed = 1)
    @test_throws ArgumentError thermalise!(s_ob, (EventChainDisplace(0.5), Reshape(2)); steps = 2)

    # Prepared slab Ewald refuses permuted or 3D cell
    U_sl = prepare_interaction(EwaldCoulombInteraction(1.0; tol = 1.0e-6), 3, 0.1, 0.5, slab)
    @test prepare_interaction(U_sl, 3, 0.1, 0.5, slab) === U_sl
    @test_throws ArgumentError prepare_interaction(U_sl, 3, 0.1, 0.5, Box(Periodic(4.0), Open(), Periodic(5.0)))
    @test_throws ArgumentError prepare_interaction(U_sl, 3, 0.1, 0.5, Box(Periodic(4.0), Periodic(5.0), Periodic(6.0)))
end

@testset "OptimisedBreakup: tempering log_weight_ratio respects tol and coupling scaling" begin
    cub = Box(Periodic(5.0); dim = 3)
    N, M, β, λ = 3, 4, 1.0, 0.5
    moves = (Displace(0.4), Reshape(2))

    # Different tol values with default kcut = 0.0 can share the same reciprocal shell count while
    # having different q_c, polynomial coefficients, and k-weights: log_weight_ratio must not
    # take the coupling-scaling shortcut (which would return Δ = 0 when g1 == g2).
    for (action, dip_rcore) in ((Primitive(), 0.25), (TakahashiImada(), 0.0))
        # Coulomb: different tol (same shell count at order = 4), same g -> exact non-zero ratio
        Uc1 = EwaldCoulombInteraction(1.0; tol = 1.0e-4, breakup = OptimisedBreakup(; order = 4))
        Uc2 = EwaldCoulombInteraction(1.0; tol = 1.05e-4, breakup = OptimisedBreakup(; order = 4))
        Uc3 = EwaldCoulombInteraction(1.7; tol = 1.0e-4, breakup = OptimisedBreakup(; order = 4))
        sc1 = System(NoPotential(), Uc1; N, M, β, λ, cell = cub, action, seed = 801)
        sc2 = System(NoPotential(), Uc2; N, M, β, λ, cell = cub, action, seed = 802)
        sc3 = System(NoPotential(), Uc3; N, M, β, λ, cell = cub, action, seed = 803)
        thermalise!(sc1, moves; steps = 50)
        exact_diff_tol = log_weight(sc1; U = Uc2) - log_weight(sc1)
        @test exact_diff_tol != 0.0
        @test isapprox(log_weight_ratio(sc1, moves, sc2, moves), exact_diff_tol; rtol = 1.0e-12, atol = 1.0e-12)
        exact_diff_g = log_weight(sc1; U = Uc3) - log_weight(sc1)
        @test isapprox(log_weight_ratio(sc1, moves, sc3, moves), exact_diff_g; rtol = 1.0e-12, atol = 1.0e-12)

        # Dipolar: different tol with default kcut = 0.0 vs different D with same tol
        Ud1 = EwaldDipolarInteraction(0.6; axis = (1.0, 0.5, 2.0), rcore = dip_rcore, tol = 1.0e-4, breakup = OptimisedBreakup(; order = 4))
        Ud2 = EwaldDipolarInteraction(0.6; axis = (1.0, 0.5, 2.0), rcore = dip_rcore, tol = 1.05e-4, breakup = OptimisedBreakup(; order = 4))
        Ud3 = EwaldDipolarInteraction(1.1; axis = (1.0, 0.5, 2.0), rcore = dip_rcore, tol = 1.0e-4, breakup = OptimisedBreakup(; order = 4))
        sd1 = System(NoPotential(), Ud1; N, M, β, λ, cell = cub, action, seed = 804)
        sd2 = System(NoPotential(), Ud2; N, M, β, λ, cell = cub, action, seed = 805)
        sd3 = System(NoPotential(), Ud3; N, M, β, λ, cell = cub, action, seed = 806)
        thermalise!(sd1, moves; steps = 50)
        exact_d_tol = log_weight(sd1; U = Ud2) - log_weight(sd1)
        @test exact_d_tol != 0.0
        @test isapprox(log_weight_ratio(sd1, moves, sd2, moves), exact_d_tol; rtol = 1.0e-12, atol = 1.0e-12)
        exact_d_D = log_weight(sd1; U = Ud3) - log_weight(sd1)
        @test isapprox(log_weight_ratio(sd1, moves, sd3, moves), exact_d_D; rtol = 1.0e-12, atol = 1.0e-12)
    end

    # Include-short (full EwaldCoulomb) vs long-only (from optimised_breakup) must not share scaling shortcut
    bk = optimised_breakup(EwaldCoulombInteraction(1.0; tol = 1.0e-6), cub)
    sc_full = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-6, breakup = OptimisedBreakup(; rcut = bk.rcut, kcut = bk.kcut)); N, M, β, λ, cell = cub, seed = 807)
    sc_long = System(NoPotential(), bk.long; N, M, β, λ, cell = cub, seed = 808)
    thermalise!(sc_full, moves; steps = 50)
    exact_long = log_weight(sc_full; U = bk.long) - log_weight(sc_full)
    @test exact_long != 0.0
    @test isapprox(log_weight_ratio(sc_full, moves, sc_long, moves), exact_long; rtol = 1.0e-12, atol = 1.0e-12)
end

@testset "Slab Ewald & OptimisedBreakup: state I/O round-trip and KernelEx(HostLoop()) Tempering" begin
    slab = Box(Periodic(6.0), Periodic(7.0), Open())
    cub = Box(Periodic(5.0); dim = 3)
    N, M, β, λ = 2, 4, 1.0, 0.5
    moves = (Displace(0.4), Reshape(2))

    # 1. State-file round-trip and mismatch refusal for slab EwaldDipolar
    Ud1 = EwaldDipolarInteraction(0.4; axis = (1.0, 2.0, 3.0), rcore = 0.2, tol = 1.0e-6)
    Ud2 = EwaldDipolarInteraction(0.5; axis = (1.0, 2.0, 3.0), rcore = 0.2, tol = 1.0e-6)
    sd1 = System(HarmonicTrap(2.0), Ud1; N, M, β, λ, cell = slab, seed = 901, initial_extent = 1.0)
    od1 = (ThermodynamicEnergy(sd1),)
    thermalise!(sd1, moves; steps = 40)
    measure!(sd1, moves, od1; steps = 20, every = 5)
    buf = IOBuffer()
    write_state(buf, sd1, moves, od1)
    seekstart(buf)
    sd_copy = System(HarmonicTrap(2.0), Ud1; N, M, β, λ, cell = slab, seed = 901, initial_extent = 1.0)
    m_copy = (Displace(0.4), Reshape(2))
    od_copy = (ThermodynamicEnergy(sd_copy),)
    read_state!(buf, sd_copy, m_copy, od_copy)
    @test positions(sd_copy) == positions(sd1)
    @test check_invariants(sd_copy)
    seekstart(buf)
    sd_wrong = System(HarmonicTrap(2.0), Ud2; N, M, β, λ, cell = slab, seed = 901, initial_extent = 1.0)
    @test_throws ArgumentError read_state!(buf, sd_wrong, (Displace(0.4), Reshape(2)), (ThermodynamicEnergy(sd_wrong),))

    # 2. State-file round-trip and mismatch refusal for BreakupShortRangePotential + long InteractionSum
    bk1 = optimised_breakup(EwaldCoulombInteraction(1.0; tol = 1.0e-6), cub)
    bk2 = optimised_breakup(EwaldCoulombInteraction(1.3; tol = 1.0e-6), cub)
    U_bk1 = InteractionSum(PrimitivePairInteraction(bk1.short; rmax = bk1.rcut, cutoff = CutoffMode.ShiftedForce), bk1.long)
    U_bk2 = InteractionSum(PrimitivePairInteraction(bk2.short; rmax = bk2.rcut, cutoff = CutoffMode.ShiftedForce), bk2.long)
    sb1 = System(NoPotential(), U_bk1; N, M, β, λ, cell = cub, seed = 902)
    ob1 = (ThermodynamicEnergy(sb1),)
    thermalise!(sb1, moves; steps = 40)
    measure!(sb1, moves, ob1; steps = 20, every = 5)
    buf_bk = IOBuffer()
    write_state(buf_bk, sb1, moves, ob1)
    seekstart(buf_bk)
    sb_copy = System(NoPotential(), U_bk1; N, M, β, λ, cell = cub, seed = 902)
    mb_copy = (Displace(0.4), Reshape(2))
    ob_copy = (ThermodynamicEnergy(sb_copy),)
    read_state!(buf_bk, sb_copy, mb_copy, ob_copy)
    @test positions(sb_copy) == positions(sb1)
    @test check_invariants(sb_copy)
    seekstart(buf_bk)
    sb_wrong = System(NoPotential(), U_bk2; N, M, β, λ, cell = cub, seed = 902)
    @test_throws ArgumentError read_state!(buf_bk, sb_wrong, (Displace(0.4), Reshape(2)), (ThermodynamicEnergy(sb_wrong),))

    # 3. KernelEx(HostLoop()) Tempering and TemperingBatch exercising pack_rungs and deo_swap_pair!
    ex = KernelEx(HostLoop())
    # OptimisedBreakup Coulomb coupling ladder on Tempering
    sys_opt = [
        System(NoPotential(), EwaldCoulombInteraction(g; tol = 1.0e-6, breakup = OptimisedBreakup()); N, M, β, λ, cell = cub, seed = 910 + k)
            for (k, g) in enumerate((1.0, 1.5))
    ]
    t_opt = Tempering(sys_opt, moves)
    thermalise!(t_opt; steps = 30, swap_every = 10, executor = ex)
    o_opt = [(ThermodynamicEnergy(t_opt[k]),) for k in 1:2]
    measure!(t_opt, o_opt; steps = 40, every = 4, swap_every = 10, executor = ex)
    for k in 1:2
        @test check_invariants(t_opt[k])
        @test isfinite(estimate(o_opt[k][1]).mean)
    end

    # Slab EwaldDipolar coupling ladder on TemperingBatch
    build_slab_dip(D, seed) = System(
        HarmonicTrap(2.0), EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), rcore = 0.2, tol = 1.0e-6);
        N, M, β, λ, cell = slab, seed, initial_extent = 1.0,
    )
    tb_dip = TemperingBatch(build_slab_dip, moves, [0.3, 0.5]; ladders = 2, seed = 920)
    thermalise!(tb_dip; steps = 30, swap_every = 10, executor = ex)
    o_dip = [(ThermodynamicEnergy(chain(tb_dip, k)),) for k in 1:2]
    measure!(tb_dip, o_dip; steps = 40, every = 4, swap_every = 10, executor = ex)
    for k in 1:2
        @test sample_count(o_dip[k][1]) == 2 * 10
        @test isfinite(estimate(o_dip[k][1]).mean)
    end

    # BreakupShortRangePotential split InteractionSum coupling ladder on TemperingBatch
    function build_split(g, seed)
        bk = optimised_breakup(EwaldCoulombInteraction(g; tol = 1.0e-6), cub)
        U_sp = InteractionSum(PrimitivePairInteraction(bk.short; rmax = bk.rcut, cutoff = CutoffMode.ShiftedForce), bk.long)
        return System(NoPotential(), U_sp; N, M, β, λ, cell = cub, seed)
    end
    tb_sp = TemperingBatch(build_split, moves, [1.0, 1.4]; ladders = 2, seed = 930)
    thermalise!(tb_sp; steps = 30, swap_every = 10, executor = ex)
    o_sp = [(ThermodynamicEnergy(chain(tb_sp, k)),) for k in 1:2]
    measure!(tb_sp, o_sp; steps = 40, every = 4, swap_every = 10, executor = ex)
    for k in 1:2
        @test sample_count(o_sp[k][1]) == 2 * 10
        @test isfinite(estimate(o_sp[k][1]).mean)
    end
end
