# Analytical long-range tail corrections (CutoffMode.TailCorrected): exact integrals, convergence in the
# cutoff, worm moves on several lanes, slice derivatives and open paths.
# pocl-kernels
using KernelAbstractions: CPU
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: AbstractAnisotropicPairPotential, AbstractPairPotential, pair_potential,
    prepare_interaction, interaction_tail_energy, interaction_tail_virial, action_parameter_derivative,
    local_energy, log_weight, log_weight_ratio, log_ratios, copy_configuration!, propose!, accept!, reject!,
    is_possible, log_acceptance, Solo, check_invariants
using Test

include(joinpath(@__DIR__, "..", "helpers", "anisotropic_potentials.jl"))

# Anisotropic inverse-power potential in 2D: V(x, y) = -(c0 + c2 cos(2φ)) / (r^2 + a^2)^2
# For r >> a (or a = 0): exact angular average is -c0 / r^4.
struct AnisoInversePower2D <: AbstractAnisotropicPairPotential
    c0::Float64
    c2::Float64
end
function PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisoInversePower2D, rx::Float64, ry::Float64, ::Float64)
    r2 = rx * rx + ry * ry
    r2 == 0.0 && return 0.0
    cos2phi = (rx * rx - ry * ry) / r2
    return -(V.c0 + V.c2 * cos2phi) / (r2 * r2)
end
PathIntegralMonteCarlo.core_radius(::AnisoInversePower2D) = 0.4

# Anisotropic inverse-power potential in 3D: V(r, θ) = -(c0 + c2 cos^2 θ) / r^6
struct AnisoInversePower3D <: AbstractAnisotropicPairPotential
    c0::Float64
    c2::Float64
    nx::Float64
    ny::Float64
    nz::Float64
end
function PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisoInversePower3D, rx::Float64, ry::Float64, rz::Float64)
    r2 = rx * rx + ry * ry + rz * rz
    r2 == 0.0 && return 0.0
    c2 = (rx * V.nx + ry * V.ny + rz * V.nz)^2 / r2
    return -(V.c0 + V.c2 * c2) / (r2 * r2 * r2)
end
PathIntegralMonteCarlo.core_radius(::AnisoInversePower3D) = 0.4

# Slow-decay potential V(r) = -1 / r^2 (divergent tail in 3D and 2D)
struct DivergentTailPotential <: AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::DivergentTailPotential, r::Float64) = -1.0 / (r * r)
PathIntegralMonteCarlo.pair_potential_derivative(::DivergentTailPotential, r::Float64) = 2.0 / (r * r * r)

@testset "Analytical tail correction: exact integrals and Open refusal" begin
    # 3D inverse-power V(r) = -C6 / r^6:
    #   I_U = -4π C6 / (3 r_cut^3),  I_W = +8π C6 / r_cut^3
    C6, rcut3, L3 = 2.5, 2.0, 10.0
    V6_prim = InversePowerTailPotential(C6, 6, 0.0)
    V6 = InversePowerTailPotential(C6, 6, 0.2)
    U6_prim = prepare_interaction(PrimitivePairInteraction(V6_prim; rmax = rcut3, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Periodic(L3); dim = 3))
    IU3_exact = -4.0 * π * C6 / (3.0 * rcut3^3)
    IW3_exact = 8.0 * π * C6 / rcut3^3
    @test interaction_tail_energy(U6_prim) ≈ IU3_exact / L3^3 rtol = 1.0e-12
    @test interaction_tail_virial(U6_prim) ≈ IW3_exact / L3^3 rtol = 1.0e-12

    # 2D inverse-power V(r) = -C4 / r^4:
    #   I_U = -π C4 / r_cut^2,  I_W = +4π C4 / r_cut^2
    C4, rcut2, L2 = 1.8, 2.5, 12.0
    V4_prim = InversePowerTailPotential(C4, 4, 0.0)
    U4_prim = prepare_interaction(PrimitivePairInteraction(V4_prim; rmax = rcut2, cutoff = CutoffMode.TailCorrected), 2, 0.1, 0.5, Box(Periodic(L2); dim = 2))
    IU2_exact = -π * C4 / rcut2^2
    IW2_exact = 4.0 * π * C4 / rcut2^2
    @test interaction_tail_energy(U4_prim) ≈ IU2_exact / L2^2 rtol = 1.0e-12
    @test interaction_tail_virial(U4_prim) ≈ IW2_exact / L2^2 rtol = 1.0e-12

    # PairPotentialInteraction with CutoffMode.TailCorrected matches PrimitivePairInteraction tail identically
    U6_prop = prepare_interaction(
        PairPotentialInteraction(V6; rmax = rcut3, ngrid = 12, nangle = 6, nsquare = 3, cutoff = CutoffMode.TailCorrected),
        3, 0.1, 0.5, Box(Periodic(L3); dim = 3),
    )
    @test interaction_tail_energy(U6_prop) ≈ IU3_exact / L3^3 rtol = 1.0e-12
    @test interaction_tail_virial(U6_prop) ≈ IW3_exact / L3^3 rtol = 1.0e-12

    # Anisotropic 2D & 3D tail integrals: angular cos(2φ) integrates to 0; cos^2(θ) averages to 1/3
    Ua2 = prepare_interaction(
        AnisotropicPairInteraction(AnisoInversePower2D(1.5, 0.9); rmax = 2.0, ngrid = 10, cutoff = CutoffMode.TailCorrected),
        2, 0.1, 0.5, Box(Periodic(10.0); dim = 2),
    )
    @test interaction_tail_energy(Ua2) ≈ (-π * 1.5 / 2.0^2) / 10.0^2 rtol = 1.0e-10
    @test interaction_tail_virial(Ua2) ≈ (4.0 * π * 1.5 / 2.0^2) / 10.0^2 rtol = 1.0e-10

    Ua3 = prepare_interaction(
        AnisotropicPairInteraction(AnisoInversePower3D(1.2, 0.9, 0.0, 0.0, 1.0); rmax = 2.0, ngrid = 10, nangle = 6, cutoff = CutoffMode.TailCorrected),
        3, 0.1, 0.5, Box(Periodic(10.0); dim = 3),
    )
    c_avg3 = 1.2 + 0.9 / 3.0
    @test interaction_tail_energy(Ua3) ≈ (-4.0 * π * c_avg3 / (3.0 * 2.0^3)) / 10.0^3 rtol = 1.0e-10
    @test interaction_tail_virial(Ua3) ≈ (8.0 * π * c_avg3 / 2.0^3) / 10.0^3 rtol = 1.0e-10

    # Refusal on Open / infinite-volume cells or without a cell
    @test_throws ArgumentError prepare_interaction(PrimitivePairInteraction(V6_prim; rmax = 2.0, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5)
    @test_throws ArgumentError prepare_interaction(PrimitivePairInteraction(V6_prim; rmax = 2.0, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Open(); dim = 3))
    @test_throws ArgumentError prepare_interaction(PairPotentialInteraction(V6; rmax = 2.0, ngrid = 10, nangle = 6, nsquare = 2, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Open(); dim = 3))
    @test_throws ArgumentError prepare_interaction(AnisotropicPairInteraction(AnisoInversePower2D(1.0, 0.2); rmax = 2.0, ngrid = 10, cutoff = CutoffMode.TailCorrected), 2, 0.1, 0.5, Box(Open(); dim = 2))
    @test_throws ArgumentError System(NoPotential(), PrimitivePairInteraction(V6_prim; rmax = 2.0, cutoff = CutoffMode.TailCorrected); N = 2, M = 4, β = 1.0, cell = Box(Open(); dim = 3), seed = 1)

    # Divergent tail integral refused with ArgumentError
    @test_throws ArgumentError prepare_interaction(PrimitivePairInteraction(DivergentTailPotential(); rmax = 2.0, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Periodic(10.0); dim = 3))
    @test_throws ArgumentError prepare_interaction(PrimitivePairInteraction(DivergentTailPotential(); rmax = 2.0, cutoff = CutoffMode.TailCorrected), 2, 0.1, 0.5, Box(Periodic(10.0); dim = 2))
end

@testset "Analytical tail correction: AzizPotential r_cut convergence and log_weight FDs (1e-11)" begin
    # 1. Exact finite-difference checks of ∂_β log_weight and ∂_V log_weight to 1e-11
    L = 10.0
    rmax = 3.5
    β = 0.8
    M = 4
    N = 4
    λ = 6.0596
    U_spec = PrimitivePairInteraction(AzizPotential(); rmax, cutoff = CutoffMode.TailCorrected)
    s = System(NoPotential(), U_spec; N, M, β, cell = Box(Periodic(L); dim = 3), λ, seed = 77)
    thermalise!(s, (Displace(0.5), Reshape(2)); steps = 200)
    r_cfg = copy(positions(s))
    next_cfg = copy(permutation(s))

    # Measure single-configuration ThermodynamicEnergy and Pressure (twice so estimate works via public API)
    E_obs = ThermodynamicEnergy(s)
    P_obs = Pressure(s)
    PathIntegralMonteCarlo.observe!(E_obs, s)
    PathIntegralMonteCarlo.observe!(E_obs, s)
    PathIntegralMonteCarlo.observe!(P_obs, s)
    PathIntegralMonteCarlo.observe!(P_obs, s)
    E_sample = estimate(E_obs).mean
    P_sample = estimate(P_obs).mean

    # Central FD of -∂_β log_weight at fixed configuration (including τ^{-NMd/2} free normalization)
    # Wait: log_weight(s) already includes -NMd/2 ln(4πλτ)! So E_th == -∂_β log_weight(s) identically!
    h_β = 1.0e-6
    function logw_at_beta(β_val)
        st = System(NoPotential(), U_spec; N, M, β = β_val, cell = Box(Periodic(L); dim = 3), λ, seed = 77)
        copy_configuration!(st, r_cfg, next_cfg)
        return log_weight(st)
    end
    E_fd = -(logw_at_beta(β + h_β) - logw_at_beta(β - h_β)) / (2.0 * h_β)
    @test isapprox(E_sample, E_fd; atol = 1.0e-9, rtol = 1.0e-11)

    # Central FD of (1/β) ∂_V log_weight under simultaneous box+cutoff scaling (x, L, rmax) -> s (x, L, rmax)
    # This isolates the exact thermodynamic pressure including the tail virial ΔP_tail!
    h_s = 1.0e-6
    function logw_at_scale(eps)
        sc = exp(eps)
        Us = PrimitivePairInteraction(AzizPotential(); rmax = rmax * sc, cutoff = CutoffMode.TailCorrected)
        st = System(NoPotential(), Us; N, M, β, cell = Box(Periodic(L * sc); dim = 3), λ, seed = 77)
        copy_configuration!(st, r_cfg .* sc, next_cfg)
        return log_weight(st)
    end
    V_box = L^3
    dlnZ_dlns = N * M * 3 + (logw_at_scale(h_s) - logw_at_scale(-h_s)) / (2.0 * h_s)
    P_fd = dlnZ_dlns / (β * 3 * V_box)
    # Note: for Hard cutoff + TailCorrected, at r_cut * sc no pair in r_cfg crosses rmax during ±1e-6 scaling
    @test isapprox(P_sample, P_fd; atol = 1.0e-9, rtol = 1.0e-11)

    # Verify Hard cutoff without tail is refused by Pressure, while tail energy & pressure match exact formulas
    U_hard = PrimitivePairInteraction(AzizPotential(); rmax, cutoff = CutoffMode.Hard)
    s_hard = System(NoPotential(), U_hard; N, M, β, cell = Box(Periodic(L); dim = 3), λ, seed = 77)
    copy_configuration!(s_hard, r_cfg, next_cfg)
    @test_throws ArgumentError Pressure(s_hard)
    E_hard = ThermodynamicEnergy(s_hard)
    PathIntegralMonteCarlo.observe!(E_hard, s_hard)
    PathIntegralMonteCarlo.observe!(E_hard, s_hard)
    function logw_hard_at_scale(eps)
        sc = exp(eps)
        Uh = PrimitivePairInteraction(AzizPotential(); rmax = rmax * sc, cutoff = CutoffMode.Hard)
        st = System(NoPotential(), Uh; N, M, β, cell = Box(Periodic(L * sc); dim = 3), λ, seed = 77)
        copy_configuration!(st, r_cfg .* sc, next_cfg)
        return log_weight(st)
    end
    P_hard_bare = (N * M * 3 + (logw_hard_at_scale(h_s) - logw_hard_at_scale(-h_s)) / (2.0 * h_s)) / (β * 3 * V_box)
    U_prep = prepare_interaction(U_spec, 3, β / M, λ, Box(Periodic(L); dim = 3))
    @test (E_sample - estimate(E_hard).mean) ≈ 0.5 * N * (N - 1) * interaction_tail_energy(U_prep) atol = 1.0e-13
    @test (P_sample - P_hard_bare) ≈ -(0.5 * N * (N - 1) / (3.0 * V_box)) * interaction_tail_virial(U_prep) atol = 1.0e-9

    # 2. AzizPotential r_cut convergence: truncated + tail converges dramatically faster than truncated-only
    # Compute exact uniform-g(r) energy per particle u(r_cut) = (ρ/2) [∫_{r0}^{r_cut} 4π r^2 V(r) dr + I_U(r_cut)]
    # vs full integral to ∞: for uniform pair distribution beyond r0 = 3.2 Å, tail-corrected energy is EXACT
    # (zero truncation error) whereas truncated-only has O(r_cut^{-3}) error!
    # Also verify with realistic g(r) perturbation g(r) = 1 + 0.1 * exp(-1.5 * (r - 3.2)) * cos(2 * (r - 3.2)):
    V_az = AzizPotential()
    g_model(r) = 1.0 + 0.1 * exp(-1.5 * (r - 3.2)) * cos(2.0 * (r - 3.2))
    # Reference integral out to r = 100 Å via composite Simpson rule on [3.2, 100]
    function integral_aziz(r_hi; with_g = true)
        # Integrate 4π r^2 g(r) V(r) from 3.2 to r_hi using substituted t = 3.2 / r -> r = 3.2 / t
        t_lo = 3.2 / r_hi
        n_pts = 4000
        dt = (1.0 - t_lo) / n_pts
        acc = 0.0
        for i in 0:n_pts
            t = t_lo + i * dt
            r = 3.2 / t
            w = (i == 0 || i == n_pts) ? 1.0 : (isodd(i) ? 4.0 : 2.0)
            g = with_g ? g_model(r) : 1.0
            acc += w * 4.0 * π * r^2 * g * pair_potential(V_az, r) * (3.2 / (t * t))
        end
        return acc * dt / 3.0
    end
    ref_full = integral_aziz(200.0)
    err_trunc_35 = abs(integral_aziz(3.5) - ref_full)
    U_tc_35 = prepare_interaction(PrimitivePairInteraction(V_az; rmax = 3.5, cutoff = CutoffMode.TailCorrected), 3, 0.1, λ, Box(Periodic(20.0); dim = 3))
    err_tail_35 = abs(integral_aziz(3.5) + interaction_tail_energy(U_tc_35) * 20.0^3 - ref_full)
    U_tc_50 = prepare_interaction(PrimitivePairInteraction(V_az; rmax = 5.0, cutoff = CutoffMode.TailCorrected), 3, 0.1, λ, Box(Periodic(20.0); dim = 3))
    err_trunc_50 = abs(integral_aziz(5.0) - ref_full)
    err_tail_50 = abs(integral_aziz(5.0) + interaction_tail_energy(U_tc_50) * 20.0^3 - ref_full)
    @test err_tail_35 < 0.05 * err_trunc_35
    @test err_tail_50 < 0.01 * err_trunc_50

    # 3. GrandCanonical worm detailed balance with CutoffMode.TailCorrected
    s_gc = System(
        NoPotential(), U_spec; N = 3, M = 4, β = 0.5, cell = Box(Periodic(10.0); dim = 3), λ, seed = 88,
        ensemble = GrandCanonical(0.5; capacity = 8),
    )
    m_gc = (Displace(0.5), Reshape(2), OpenClose(3; sector_weight = 0.3), AdvanceRecede(2), Swap(3))
    thermalise!(s_gc, m_gc; steps = 500)
    sw_gc = sector_weight(m_gc[3])
    checked = 0
    for _ in 1:80
        for mv in m_gc
            PathIntegralMonteCarlo.is_applicable(mv, sector(s_gc)) || continue
            lw0 = log_weight(s_gc; sector_weight = sw_gc, largest_gap = 3)
            plan = propose!(mv, s_gc, Solo(s_gc))
            is_possible(plan) || continue
            lacc = log_acceptance(plan)
            lr = log_ratios(mv, s_gc, plan)
            if isfinite(lacc)
                accept!(mv, s_gc, plan)
                lw1 = log_weight(s_gc; sector_weight = sw_gc, largest_gap = 3)
                @test isapprox(lw1 - lw0, lr.target; atol = 1.0e-9, rtol = 1.0e-10)
                checked += 1
            else
                reject!(mv, s_gc, plan)
            end
        end
    end
    @test checked >= 20
end

@testset "Multi-lane KernelEx worm moves with CutoffMode.TailCorrected" begin
    U_tail = PairPotentialInteraction(
        AzizPotential(); rmax = 3.2, ngrid = 12, nangle = 6, nsquare = 2, cutoff = CutoffMode.TailCorrected,
    )
    ens = GrandCanonical(-2.0; capacity = 10)
    s_serial = System(NoPotential(), U_tail; N = 3, M = 6, β = 0.3, cell = Box(Periodic(10.0); dim = 3), λ = 6.0596, ensemble = ens, seed = 61)
    s_wg = System(NoPotential(), U_tail; N = 3, M = 6, β = 0.3, cell = Box(Periodic(10.0); dim = 3), λ = 6.0596, ensemble = ens, seed = 61)
    m_serial = worm_moves(s_serial)
    m_wg = worm_moves(s_wg)

    ex_wg = KernelEx(CPU(); lanes_per_chain = 4)
    r_serial = Replicas(s_serial, m_serial; count = 4, executor = SerialEx())
    r_wg = Replicas(s_wg, m_wg; count = 4, executor = ex_wg)
    thermalise!(r_serial; steps = 4_000, executor = SerialEx())
    thermalise!(r_wg; steps = 4_000, executor = ex_wg)
    E_serial, N_serial = ThermodynamicEnergy(s_serial), ParticleNumber(s_serial)
    E_wg, N_wg = ThermodynamicEnergy(s_wg), ParticleNumber(s_wg)
    measure!(r_serial, (E_serial, N_serial); steps = 8_000, every = 10, executor = SerialEx())
    measure!(r_wg, (E_wg, N_wg); steps = 8_000, every = 10, executor = ex_wg)
    @test check_invariants(r_wg)
    e1, se1 = estimate(E_serial)
    e2, se2 = estimate(E_wg)
    n1, sn1 = estimate(N_serial)
    n2, sn2 = estimate(N_wg)
    @test abs(e1 - e2) <= 4.0 * hypot(se1, se2) + 1.0e-6
    @test abs(n1 - n2) <= 4.0 * hypot(sn1, sn2) + 1.0e-6
end

@testset "Slice derivatives sum to the action derivative" begin
    aniso = AnisotropicPairInteraction(AnisoGaussianPair(1.5, 0.8, 1.6, 0.0); rmax = 2.5, ngrid = 12, cutoff = CutoffMode.ShiftedForce)
    tailed = ScaledInteraction(PrimitivePairInteraction(InversePowerTailPotential(1.0, 6, 0.0); rmax = 2.5, cutoff = CutoffMode.TailCorrected), 0.7)
    # Chin refuses the tail-corrected pair potential, whose cutoff leaves it without a gradient
    for (U, dim, action) in ((aniso, 2, Primitive()), (aniso, 2, Chin()), (tailed, 3, Primitive()))
        s = System(NoPotential(), U; N = 4, M = 6, β = 0.9, cell = Box(Periodic(6.0); dim), action, seed = 91)
        op = ParameterOperator(Parameter.Interaction)
        total = action_parameter_derivative(s, Parameter.Interaction)
        @test total != 0.0
        @test timestep(s) * sum(j -> op(s, j), 1:6) ≈ total rtol = 1.0e-11
    end
end

@testset "Tail correction on open paths" begin
    V = InversePowerTailPotential(1.0, 6, 0.0)
    open_system(cutoff) = System(
        NoPotential(), PrimitivePairInteraction(V; rmax = 2.5, cutoff); N = 4, M = 7, β = 0.6,
        cell = Box(Periodic(6.0); dim = 3), time = OpenTime(ConstantTrial()), seed = 92,
    )
    hard, tailed = open_system(CutoffMode.Hard), open_system(CutoffMode.TailCorrected)
    @test positions(hard) == positions(tailed)
    U = prepare_interaction(PrimitivePairInteraction(V; rmax = 2.5, cutoff = CutoffMode.TailCorrected), 3, 0.1, 0.5, Box(Periodic(6.0); dim = 3))
    E_tail = 6 * interaction_tail_energy(U)   # six pairs
    @test local_energy(tailed, 1) - local_energy(hard, 1) ≈ E_tail rtol = 1.0e-9
    # six links span β = 0.6
    @test log_weight(tailed) - log_weight(hard) ≈ -0.6 * E_tail rtol = 1.0e-9
    @test log_weight_ratio(tailed, 0.15) ≈ log_weight(tailed; τ = 0.15) - log_weight(tailed) atol = 1.0e-9
    # the energy is -∂_β ln W at fixed links
    for sample in (ThermodynamicEnergy, PotentialEnergy)
        o_hard, o_tailed = sample(hard), sample(tailed)
        measure!(hard, (Displace(1.0e-9),), (o_hard,); steps = 4, every = 1)
        measure!(tailed, (Displace(1.0e-9),), (o_tailed,); steps = 4, every = 1)
        @test estimate(o_tailed).mean - estimate(o_hard).mean ≈ E_tail rtol = 1.0e-5
    end
end
