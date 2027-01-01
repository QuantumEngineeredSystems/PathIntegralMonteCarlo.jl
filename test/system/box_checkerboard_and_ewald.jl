# Checkerboard and Ewald sums on non-cubic cells (ADR 0175, docs/derivations.md §50):
# Rectangular and clamped open/mixed `CheckerboardEx` (HostLoop and KernelAbstractions.CPU())
# and orthorhombic 3D Ewald sums (`EwaldCoulombInteraction`, `EwaldDipolarInteraction`).
# Self-contained, public-API-only verification.
using PathIntegralMonteCarlo, Test, Adapt, KernelAbstractions
using PathIntegralMonteCarlo:
    HostLoop, Solo,
    accept!, bead_term_vec, check_invariants, interaction_self_energy, is_all_periodic,
    is_confining, is_possible, log_acceptance, log_ratios, log_weight, observe!,
    pair_hessian_vec, pair_value_and_gradient_vec, prepare_interaction, propose!, reject!,
    system_facts, volume

function make_tab_soft_pair(; rmax = 1.2)
    rs = collect(range(0.0, rmax + 0.2; length = 32))
    vs = [1.5 * exp(-r^2 / 0.5) for r in rs]
    return PrimitivePairInteraction(TabulatedPairPotential(rs, vs); rmax, cutoff = CutoffMode.ShiftedForce)
end

struct CbAxisTrap{D} <: PathIntegralMonteCarlo.AbstractPotential
    k::Float64
    axes::NTuple{D, Bool}
end
function PathIntegralMonteCarlo.potential(V::CbAxisTrap{D}, x) where {D}
    s = 0.0
    for d in 1:D
        V.axes[d] && (s += 0.5 * V.k * x[d]^2)
    end
    return s
end
function PathIntegralMonteCarlo.potential_and_gradient!(g, V::CbAxisTrap{D}, x) where {D}
    s = 0.0
    for d in 1:D
        if V.axes[d]
            s += 0.5 * V.k * x[d]^2
            g[d] = V.k * x[d]
        else
            g[d] = 0.0
        end
    end
    return s
end
function PathIntegralMonteCarlo.virial(V::CbAxisTrap{D}, x) where {D}
    s = 0.0
    for d in 1:D
        V.axes[d] && (s += V.k * x[d]^2)
    end
    return s
end
PathIntegralMonteCarlo.has_gradient(::CbAxisTrap) = true
PathIntegralMonteCarlo.has_virial(::CbAxisTrap) = true
PathIntegralMonteCarlo.is_confining(V::CbAxisTrap) = all(V.axes)
PathIntegralMonteCarlo.is_confining(V::CbAxisTrap{D}, d::Integer) where {D} = (1 <= d <= D) ? V.axes[d] : false
PathIntegralMonteCarlo.cloud_size(V::CbAxisTrap, λ::Float64, β::Float64) =
    sqrt(1.0 / (V.k * β) + sqrt(λ / (2.0 * V.k)))
PathIntegralMonteCarlo.check_dimension(::CbAxisTrap{D}, dim::Int) where {D} =
    dim == D || throw(ArgumentError("CbAxisTrap{$D} requires $D dimensions, got $dim"))

function sample_once(o, s)
    observe!(o, s)
    observe!(o, s)
    return estimate(o).mean
end

# ---------------------------------------------------------------------------------------------
# Part 1: CheckerboardEx on rectangular periodic and open/mixed cells
# ---------------------------------------------------------------------------------------------

@testset "CheckerboardEx: rectangular 2D & 3D HostLoop vs KernelAbstractions.CPU() parity" begin
    U_s = make_tab_soft_pair(; rmax = 1.2)

    # 1. Rectangular 2D (8 x 12) and 3D (8 x 10 x 12) with Primitive + Permute + all parallel observables
    for (cell, seed) in (
            (Box(Periodic(8.0), Periodic(12.0)), 101),
            (Box(Periodic(8.0), Periodic(10.0), Periodic(12.0)), 102),
        )
        host_ex = CheckerboardEx(HostLoop(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        ka_ex = CheckerboardEx(KernelAbstractions.CPU(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
        s_h = System(NoPotential(), U_s; N = 6, M = 6, β = 1.0, cell, seed, cache_pairs = false)
        s_k = System(NoPotential(), U_s; N = 6, M = 6, β = 1.0, cell, seed, cache_pairs = false)
        moves = (Displace(0.4), Reshape(2), Permute(2))
        r_h = Replicas(s_h, moves; count = 2, executor = host_ex)
        r_k = Replicas(s_k, moves; count = 2, executor = ka_ex)
        thermalise!(r_h; steps = 15, executor = host_ex)
        thermalise!(r_k; steps = 15, executor = ka_ex)
        o_h = (
            ThermodynamicEnergy(s_h),
            CentroidVirialEnergy(s_h),
            WindingNumber(s_h),
            WindingNumber(s_h; axis = 1),
            WindingNumber(s_h; axis = 2),
            WindingSuperfluidFraction(s_h),
            WindingSuperfluidFraction(s_h; axis = 1),
            PairCorrelation(s_h; rmax = 3.5, nbins = 16),
            DensityITCF(s_h; nmax = 1),
        )
        o_k = (
            ThermodynamicEnergy(s_k),
            CentroidVirialEnergy(s_k),
            WindingNumber(s_k),
            WindingNumber(s_k; axis = 1),
            WindingNumber(s_k; axis = 2),
            WindingSuperfluidFraction(s_k),
            WindingSuperfluidFraction(s_k; axis = 1),
            PairCorrelation(s_k; rmax = 3.5, nbins = 16),
            DensityITCF(s_k; nmax = 1),
        )
        measure!(r_h, o_h; steps = 30, every = 2, executor = host_ex)
        measure!(r_k, o_k; steps = 30, every = 2, executor = ka_ex)
        @test check_invariants(r_h) && check_invariants(r_k)
        for i in 1:7
            @test estimate(o_h[i]).mean ≈ estimate(o_k[i]).mean atol = 1.0e-11 rtol = 1.0e-11
        end
        @test distribution(o_h[8]).mean ≈ distribution(o_k[8]).mean atol = 1.0e-11 rtol = 1.0e-11
        @test distribution(o_h[9]).mean ≈ distribution(o_k[9]).mean atol = 1.0e-11 rtol = 1.0e-11
    end

    # 2. Fourth-order actions (TakahashiImada, Chin), GrandCanonical, MultiTryDisplace, EventChainDisplace
    rect2 = Box(Periodic(10.0), Periodic(14.0))
    for (label, U_case, action, ensemble, moves_fn, ex_kw, seed) in (
            ("TakahashiImada", U_s, TakahashiImada(), Canonical(), s -> (Displace(0.4), Reshape(2)), (;), 110),
            ("Chin", U_s, Chin(; α = 0.3), Canonical(), s -> (Displace(0.4), Reshape(2)), (;), 111),
            ("GrandCanonical", NoInteraction(), Primitive(), GrandCanonical(0.0; capacity = 12), worm_moves, (;), 112),
            ("MultiTryDisplace", U_s, Primitive(), Canonical(), s -> (MultiTryDisplace(0.4; trials = 3), Reshape(2)), (;), 113),
            ("EventChainDisplace", U_s, Primitive(), Canonical(), s -> (EventChainDisplace(0.5), Reshape(2)), (;), 114),
        )
        host_ex = CheckerboardEx(HostLoop(); ex_kw...)
        ka_ex = CheckerboardEx(KernelAbstractions.CPU(); ex_kw...)
        s_h = System(NoPotential(), U_case; N = 5, M = 6, β = 1.0, cell = rect2, action, ensemble, seed, cache_pairs = false)
        s_k = System(NoPotential(), U_case; N = 5, M = 6, β = 1.0, cell = rect2, action, ensemble, seed, cache_pairs = false)
        r_h = Replicas(s_h, moves_fn(s_h); count = 2, executor = host_ex)
        r_k = Replicas(s_k, moves_fn(s_k); count = 2, executor = ka_ex)
        thermalise!(r_h; steps = 15, executor = host_ex)
        thermalise!(r_k; steps = 15, executor = ka_ex)
        o_h = (ThermodynamicEnergy(s_h), WindingNumber(s_h; axis = 1))
        o_k = (ThermodynamicEnergy(s_k), WindingNumber(s_k; axis = 1))
        measure!(r_h, o_h; steps = 25, every = 2, executor = host_ex)
        measure!(r_k, o_k; steps = 25, every = 2, executor = ka_ex)
        @test check_invariants(r_h) && check_invariants(r_k)
        @test estimate(o_h[1]).mean ≈ estimate(o_k[1]).mean atol = 1.0e-10 rtol = 1.0e-10
        @test estimate(o_h[2]).mean ≈ estimate(o_k[2]).mean atol = 1.0e-10 rtol = 1.0e-10
    end
end

@testset "CheckerboardEx: open and mixed cells HostLoop vs KernelAbstractions.CPU() parity" begin
    U_s = make_tab_soft_pair(; rmax = 1.2)

    # All-open 2D harmonic trap: Displace+Permute and EventChainDisplace+Permute on HostLoop vs CPU(),
    # plus GrandCanonical worm moves on HostLoop vs CPU()
    open2 = Box(Open(); dim = 2)
    for (label, U_case, ensemble, moves_fn, ex_kw, seed) in (
            ("open Displace+Permute", U_s, Canonical(), s -> (Displace(0.4), Reshape(2), Permute(2)), (; permute_sweeps = 1, permute_slices = 2), 120),
            ("open EventChainDisplace+Permute", U_s, Canonical(), s -> (EventChainDisplace(0.5), Reshape(2), Permute(2)), (; permute_sweeps = 1, permute_slices = 2), 122),
            ("open GrandCanonical", NoInteraction(), GrandCanonical(0.5; capacity = 12), worm_moves, (;), 123),
        )
        host_ex = CheckerboardEx(HostLoop(); ex_kw...)
        ka_ex = CheckerboardEx(KernelAbstractions.CPU(); ex_kw...)
        s_h = System(HarmonicTrap(1.0), U_case; N = 4, M = 6, β = 1.0, cell = open2, ensemble, seed, cache_pairs = false)
        s_k = System(HarmonicTrap(1.0), U_case; N = 4, M = 6, β = 1.0, cell = open2, ensemble, seed, cache_pairs = false)
        r_h = Replicas(s_h, moves_fn(s_h); count = 2, executor = host_ex)
        r_k = Replicas(s_k, moves_fn(s_k); count = 2, executor = ka_ex)
        thermalise!(r_h; steps = 15, executor = host_ex)
        thermalise!(r_k; steps = 15, executor = ka_ex)
        o_h = (ThermodynamicEnergy(s_h), CentroidVirialEnergy(s_h))
        o_k = (ThermodynamicEnergy(s_k), CentroidVirialEnergy(s_k))
        measure!(r_h, o_h; steps = 25, every = 2, executor = host_ex)
        measure!(r_k, o_k; steps = 25, every = 2, executor = ka_ex)
        @test check_invariants(r_h) && check_invariants(r_k)
        for i in eachindex(o_h)
            @test estimate(o_h[i]).mean ≈ estimate(o_k[i]).mean atol = 1.0e-10 rtol = 1.0e-10
        end
    end

    # Mixed 2D strip: Periodic(8.0) x Open() with CbAxisTrap + Permute + WindingNumber + WindingSuperfluidFraction
    strip2 = Box(Periodic(8.0), Open())
    host_ex = CheckerboardEx(HostLoop(); permute_sweeps = 1, permute_slices = 2)
    ka_ex = CheckerboardEx(KernelAbstractions.CPU(); permute_sweeps = 1, permute_slices = 2)
    V_strip = CbAxisTrap(1.0, (false, true))
    s_h = System(V_strip, U_s; N = 4, M = 6, β = 1.0, cell = strip2, seed = 124, cache_pairs = false)
    s_k = System(V_strip, U_s; N = 4, M = 6, β = 1.0, cell = strip2, seed = 124, cache_pairs = false)
    moves = (Displace(0.4), Reshape(2), Permute(2))
    r_h = Replicas(s_h, moves; count = 2, executor = host_ex)
    r_k = Replicas(s_k, moves; count = 2, executor = ka_ex)
    thermalise!(r_h; steps = 15, executor = host_ex)
    thermalise!(r_k; steps = 15, executor = ka_ex)
    o_h = (ThermodynamicEnergy(s_h), WindingNumber(s_h), WindingNumber(s_h; axis = 1), WindingSuperfluidFraction(s_h))
    o_k = (ThermodynamicEnergy(s_k), WindingNumber(s_k), WindingNumber(s_k; axis = 1), WindingSuperfluidFraction(s_k))
    measure!(r_h, o_h; steps = 25, every = 2, executor = host_ex)
    measure!(r_k, o_k; steps = 25, every = 2, executor = ka_ex)
    @test check_invariants(r_h) && check_invariants(r_k)
    for i in 1:4
        @test estimate(o_h[i]).mean ≈ estimate(o_k[i]).mean atol = 1.0e-10 rtol = 1.0e-10
    end
end

@testset "CheckerboardEx: finite-M stationarity against SerialEx on rectangular and open/mixed cells" begin
    U_s = make_tab_soft_pair(; rmax = 1.2)

    # 1. Rectangular 2D Box(Periodic(8.0), Periodic(12.0)): energy, density, and anisotropic winding
    rect2 = Box(Periodic(8.0), Periodic(12.0))
    s_serial = System(NoPotential(), U_s; N = 4, M = 6, β = 2.0, cell = rect2, seed = 201)
    m_serial = (Displace(0.5), Reshape(3), Permute(3), Wind())
    thermalise!(s_serial, m_serial; steps = 6_000)
    o_serial = (ThermodynamicEnergy(s_serial), WindingNumber(s_serial; axis = 1), WindingNumber(s_serial; axis = 2), PairCorrelation(s_serial; rmax = 3.5, nbins = 8))
    measure!(s_serial, m_serial, o_serial; steps = 40_000, every = 5)

    ex_cb = CheckerboardEx(HostLoop(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    s_cb = System(NoPotential(), U_s; N = 4, M = 6, β = 2.0, cell = rect2, seed = 202, cache_pairs = false)
    r_cb = Replicas(s_cb, (Displace(0.5), Reshape(3), Permute(3)); count = 4, executor = ex_cb)
    thermalise!(r_cb; steps = 250, executor = ex_cb)
    o_cb = (ThermodynamicEnergy(s_cb), WindingNumber(s_cb; axis = 1), WindingNumber(s_cb; axis = 2), PairCorrelation(s_cb; rmax = 3.5, nbins = 8))
    measure!(r_cb, o_cb; steps = 1_500, every = 2, executor = ex_cb)
    for i in 1:3
        e1, e2 = estimate(o_serial[i]), estimate(o_cb[i])
        @test abs(e1.mean - e2.mean) < 4.0 * hypot(e1.error, e2.error) + 1.0e-3
    end
    g1, g2 = distribution(o_serial[4]), distribution(o_cb[4])
    @test all(abs.(g1.mean .- g2.mean) .< 4.5 .* hypot.(g1.error, g2.error) .+ 0.05)

    # 2. Rectangular 3D Box(Periodic(8.0), Periodic(10.0), Periodic(12.0)) with EventChainDisplace
    rect3 = Box(Periodic(8.0), Periodic(10.0), Periodic(12.0))
    s3_serial = System(NoPotential(), U_s; N = 4, M = 4, β = 1.5, cell = rect3, seed = 203)
    m3_serial = (Displace(0.6), Reshape(2))
    thermalise!(s3_serial, m3_serial; steps = 4_000)
    E3_serial = ThermodynamicEnergy(s3_serial)
    measure!(s3_serial, m3_serial, (E3_serial,); steps = 30_000, every = 5)

    ex_ec = CheckerboardEx(HostLoop(); worldline_sweeps = 1)
    s3_cb = System(NoPotential(), U_s; N = 4, M = 4, β = 1.5, cell = rect3, seed = 204, cache_pairs = false)
    r3_cb = Replicas(s3_cb, (EventChainDisplace(0.8), Reshape(2)); count = 4, executor = ex_ec)
    thermalise!(r3_cb; steps = 200, executor = ex_ec)
    E3_cb = ThermodynamicEnergy(s3_cb)
    measure!(r3_cb, (E3_cb,); steps = 1_200, every = 2, executor = ex_ec)
    e1, e2 = estimate(E3_serial), estimate(E3_cb)
    @test abs(e1.mean - e2.mean) < 4.0 * hypot(e1.error, e2.error)

    # 3. Open 2D cell with HarmonicTrap + EventChainDisplace + Permute vs SerialEx
    open2 = Box(Open(); dim = 2)
    so_serial = System(HarmonicTrap(1.0), U_s; N = 3, M = 6, β = 1.5, cell = open2, seed = 205)
    mo_serial = (Displace(0.5), Reshape(3), Permute(3))
    thermalise!(so_serial, mo_serial; steps = 5_000)
    Eo_serial = ThermodynamicEnergy(so_serial)
    measure!(so_serial, mo_serial, (Eo_serial,); steps = 35_000, every = 5)

    ex_open = CheckerboardEx(HostLoop(); worldline_sweeps = 1, permute_sweeps = 1, permute_slices = 2)
    so_cb = System(HarmonicTrap(1.0), U_s; N = 3, M = 6, β = 1.5, cell = open2, seed = 206, cache_pairs = false)
    ro_cb = Replicas(so_cb, (EventChainDisplace(0.7), Reshape(3), Permute(3)); count = 4, executor = ex_open)
    thermalise!(ro_cb; steps = 250, executor = ex_open)
    Eo_cb = ThermodynamicEnergy(so_cb)
    measure!(ro_cb, (Eo_cb,); steps = 1_200, every = 2, executor = ex_open)
    e1, e2 = estimate(Eo_serial), estimate(Eo_cb)
    @test abs(e1.mean - e2.mean) < 4.0 * hypot(e1.error, e2.error)

    # 4. Mixed 2D strip Box(Periodic(8.0), Open()) with CbAxisTrap vs SerialEx
    strip2 = Box(Periodic(8.0), Open())
    V_strip = CbAxisTrap(1.0, (false, true))
    sm_serial = System(V_strip, U_s; N = 3, M = 6, β = 1.5, cell = strip2, seed = 207)
    mm_serial = (Displace(0.5), Reshape(3), Permute(3))
    thermalise!(sm_serial, mm_serial; steps = 5_000)
    Em_serial = ThermodynamicEnergy(sm_serial)
    measure!(sm_serial, mm_serial, (Em_serial,); steps = 35_000, every = 5)

    sm_cb = System(V_strip, U_s; N = 3, M = 6, β = 1.5, cell = strip2, seed = 208, cache_pairs = false)
    rm_cb = Replicas(sm_cb, (Displace(0.5), Reshape(3), Permute(3)); count = 4, executor = ex_open)
    thermalise!(rm_cb; steps = 250, executor = ex_open)
    Em_cb = ThermodynamicEnergy(sm_cb)
    measure!(rm_cb, (Em_cb,); steps = 1_200, every = 2, executor = ex_open)
    e1, e2 = estimate(Em_serial), estimate(Em_cb)
    @test abs(e1.mean - e2.mean) < 4.0 * hypot(e1.error, e2.error)
end

# At β = 0.4 a free ring has an opposite-bead variance λβ/2 = 0.1 per axis, so nearly every sweep has all
# worldline radii below (quarter span - r_cut) / 2 and moves the worldlines in the cells of the grid.
@testset "CheckerboardEx: cell-parallel worldline moves against SerialEx, $(nameof(typeof(move))) in $name" for
    (name, V, cell) in (
            ("a rectangular cell", NoPotential(), Box(Periodic(12.0), Periodic(16.0))),
            ("an open trap", HarmonicTrap(1.0), Box(Open(); dim = 2)),
            ("a trapped strip", CbAxisTrap{2}(1.0, (false, true)), Box(Periodic(12.0), Open())),
        ),
        # the event chain has no event rate for a user-defined potential
        move in (V isa CbAxisTrap ? (Displace(0.8), MultiTryDisplace(0.8; trials = 3)) : (Displace(0.8), MultiTryDisplace(0.8; trials = 3), EventChainDisplace(1.0)))

    U = make_tab_soft_pair(; rmax = 1.2)
    build(seed) = System(V, U; N = 6, M = 4, β = 0.4, cell, seed, cache_pairs = false)
    serial = build(301)
    serial_moves = (Displace(0.8), Reshape(2))
    thermalise!(serial, serial_moves; steps = 4_000)
    E_serial = ThermodynamicEnergy(serial)
    measure!(serial, serial_moves, (E_serial,); steps = 40_000, every = 5)

    executor = CheckerboardEx(HostLoop(); worldline_sweeps = 1)
    s = build(302)
    r = Replicas(s, (move, Reshape(2)); count = 4, executor)
    thermalise!(r; steps = 250, executor)
    E = ThermodynamicEnergy(s)
    measure!(r, (E,); steps = 2_000, every = 2, executor)
    e1, e2 = estimate(E_serial), estimate(E)
    @test abs(e1.mean - e2.mean) < 4 * hypot(e1.error, e2.error)
    @test check_invariants(r)
end

@testset "CheckerboardEx: an explicit ncells widens the grid of an open axis" begin
    s = System(HarmonicTrap(50.0), make_tab_soft_pair(; rmax = 1.2); N = 4, M = 4, β = 0.4, cell = Box(Open(); dim = 2), seed = 303, cache_pairs = false)
    executor = CheckerboardEx(HostLoop(); ncells = 8)
    r = Replicas(s, (Displace(0.2), Reshape(2)); count = 1, executor)
    thermalise!(r; steps = 20, executor)
    @test check_invariants(r)
end

@testset "CheckerboardEx: boundary refusals on rectangular boxes" begin
    U_s = make_tab_soft_pair(; rmax = 1.5)
    # Axis 1 too short for 4 * r_cut = 6.0 even though axis 2 is large
    s_short = System(NoPotential(), U_s; N = 4, M = 4, β = 1.0, cell = Box(Periodic(5.5), Periodic(12.0)), seed = 210, cache_pairs = false)
    r_short = Replicas(s_short, (Displace(0.4), Reshape(2)); count = 1, executor = CheckerboardEx(HostLoop()))
    @test_throws ArgumentError thermalise!(r_short; steps = 2, executor = CheckerboardEx(HostLoop()))

    # Explicit ncells = 6 violates shortest axis (8.0 / 6 < 1.5)
    s_fine = System(NoPotential(), U_s; N = 4, M = 4, β = 1.0, cell = Box(Periodic(8.0), Periodic(14.0)), seed = 211, cache_pairs = false)
    r_fine = Replicas(s_fine, (Displace(0.4), Reshape(2)); count = 1, executor = CheckerboardEx(HostLoop(); ncells = 6))
    @test_throws ArgumentError thermalise!(r_fine; steps = 2, executor = CheckerboardEx(HostLoop(); ncells = 6))

    # Orthorhombic Ewald is still infinite-range and refused by CheckerboardEx
    s_ew = System(NoPotential(), EwaldCoulombInteraction(1.0); N = 3, M = 4, β = 1.0, cell = Box(Periodic(6.0), Periodic(8.0), Periodic(10.0)), seed = 212)
    r_ew = Replicas(s_ew, (Displace(0.4), Reshape(2)); count = 1, executor = CheckerboardEx(HostLoop()))
    @test_throws ArgumentError thermalise!(r_ew; steps = 2, executor = CheckerboardEx(HostLoop()))
end

# ---------------------------------------------------------------------------------------------
# Part 2: Orthorhombic 3D Ewald sums
# ---------------------------------------------------------------------------------------------

const XI_SC_CUBIC = -2.8372974794806194

@testset "Orthorhombic Ewald: α-invariance, Madelung self-energy, tracelessness, gradient and Hessian" begin
    rect3 = Box(Periodic(4.0), Periodic(6.0), Periodic(9.0))
    L_eff = cbrt(volume(rect3))
    τ, λ = 0.1, 0.5
    r_test = (1.37, -2.14, 3.62)

    # 1. Cubic regression: exact Madelung constant to 1e-12
    L_cub = 5.0
    Uc_cub = prepare_interaction(EwaldCoulombInteraction(2.3), 3, τ, λ, Box(Periodic(L_cub); dim = 3))
    @test interaction_self_energy(Uc_cub) ≈ 0.5 * 2.3 * XI_SC_CUBIC / L_cub atol = 1.0e-12 rtol = 1.0e-12
    Ud_cub = prepare_interaction(EwaldDipolarInteraction(1.7), 3, τ, λ, Box(Periodic(L_cub); dim = 3))
    @test abs(interaction_self_energy(Ud_cub)) < 1.0e-12

    # 2. Orthorhombic EwaldCoulomb α-invariance (value, gradient, Hessian, self-energy)
    g = 2.3
    Uc_ref = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-12), 3, τ, λ, rect3)
    vs_c_ref = interaction_self_energy(Uc_ref)
    # Must differ from the naive cubic-volume approximation 0.5 * g * XI_SC / V^(1/3)
    @test abs(vs_c_ref - 0.5 * g * XI_SC_CUBIC / L_eff) > 0.01
    v_c_ref, gx_c_ref, gy_c_ref, gz_c_ref = pair_value_and_gradient_vec(Uc_ref, r_test...)
    H_c_ref = collect(pair_hessian_vec(Uc_ref, r_test...))
    max_dv_c, max_dg_c, max_dH_c, max_dvs_c = 0.0, 0.0, 0.0, 0.0
    for α_mult in (1.5, 2.0, 2.5, 3.5, 4.5)
        Uc = prepare_interaction(EwaldCoulombInteraction(g; α = α_mult / L_eff, tol = 1.0e-12), 3, τ, λ, rect3)
        v, gx, gy, gz = pair_value_and_gradient_vec(Uc, r_test...)
        H = collect(pair_hessian_vec(Uc, r_test...))
        vs = interaction_self_energy(Uc)
        max_dv_c = max(max_dv_c, abs(v - v_c_ref))
        max_dg_c = max(max_dg_c, maximum(abs, (gx - gx_c_ref, gy - gy_c_ref, gz - gz_c_ref)))
        max_dH_c = max(max_dH_c, maximum(abs, H .- H_c_ref))
        max_dvs_c = max(max_dvs_c, abs(vs - vs_c_ref))
    end
    @info "Orthorhombic EwaldCoulomb α-invariance on (4,6,9)" vs_c_ref max_dv_c max_dg_c max_dH_c max_dvs_c
    @test max_dv_c < 1.0e-10
    @test max_dg_c < 1.0e-9
    @test max_dH_c < 1.0e-8
    @test max_dvs_c < 1.0e-10

    # 3. Orthorhombic EwaldDipolar α-invariance (z-aligned and tilted), non-zero self-energy, and tracelessness
    D = 1.7
    Udx = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 0.0, 0.0), tol = 1.0e-12), 3, τ, λ, rect3)
    Udy = prepare_interaction(EwaldDipolarInteraction(D; axis = (0.0, 1.0, 0.0), tol = 1.0e-12), 3, τ, λ, rect3)
    Udz = prepare_interaction(EwaldDipolarInteraction(D; axis = (0.0, 0.0, 1.0), tol = 1.0e-12), 3, τ, λ, rect3)
    Udt = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), tol = 1.0e-12), 3, τ, λ, rect3)

    # Anisotropic self-energy is non-zero along every axis yet exactly traceless
    @test abs(interaction_self_energy(Udx)) > 1.0e-3
    @test abs(interaction_self_energy(Udz)) > 1.0e-3
    @test abs(interaction_self_energy(Udx) + interaction_self_energy(Udy) + interaction_self_energy(Udz)) < 1.0e-11
    for r in (r_test, (2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 4.5), (0.5, 1.1, -1.7))
        @test abs(bead_term_vec(Udx, r...) + bead_term_vec(Udy, r...) + bead_term_vec(Udz, r...)) < 1.0e-11
    end

    for (label, axis, Uref) in (("z-aligned", (0.0, 0.0, 1.0), Udz), ("tilted", (1.0, 2.0, 3.0), Udt))
        vs_ref = interaction_self_energy(Uref)
        v_ref, gx_ref, gy_ref, gz_ref = pair_value_and_gradient_vec(Uref, r_test...)
        H_ref = collect(pair_hessian_vec(Uref, r_test...))
        max_dv, max_dg, max_dH, max_dvs = 0.0, 0.0, 0.0, 0.0
        for α_mult in (1.5, 2.0, 2.5, 3.5, 4.5)
            Ud = prepare_interaction(EwaldDipolarInteraction(D; axis, α = α_mult / L_eff, tol = 1.0e-12), 3, τ, λ, rect3)
            v, gx, gy, gz = pair_value_and_gradient_vec(Ud, r_test...)
            H = collect(pair_hessian_vec(Ud, r_test...))
            vs = interaction_self_energy(Ud)
            max_dv = max(max_dv, abs(v - v_ref))
            max_dg = max(max_dg, maximum(abs, (gx - gx_ref, gy - gy_ref, gz - gz_ref)))
            max_dH = max(max_dH, maximum(abs, H .- H_ref))
            max_dvs = max(max_dvs, abs(vs - vs_ref))
        end
        @info "Orthorhombic EwaldDipolar ($label) α-invariance on (4,6,9)" vs_ref max_dv max_dg max_dH max_dvs
        @test max_dv < 1.0e-10
        @test max_dg < 1.0e-9
        @test max_dH < 1.0e-8
        @test max_dvs < 1.0e-10
    end

    # 4. Analytic gradient vs central differences and analytic Hessian vs 4th-order differences of gradient
    for U in (Uc_ref, Udz, Udt)
        _, gx, gy, gz = pair_value_and_gradient_vec(U, r_test...)
        h = 1.0e-6
        @test gx ≈ (bead_term_vec(U, r_test[1] + h, r_test[2], r_test[3]) - bead_term_vec(U, r_test[1] - h, r_test[2], r_test[3])) / (2h) atol = 1.0e-6 rtol = 1.0e-6
        @test gy ≈ (bead_term_vec(U, r_test[1], r_test[2] + h, r_test[3]) - bead_term_vec(U, r_test[1], r_test[2] - h, r_test[3])) / (2h) atol = 1.0e-6 rtol = 1.0e-6
        @test gz ≈ (bead_term_vec(U, r_test[1], r_test[2], r_test[3] + h) - bead_term_vec(U, r_test[1], r_test[2], r_test[3] - h)) / (2h) atol = 1.0e-6 rtol = 1.0e-6

        xx, yy, zz, xy, xz, yz = pair_hessian_vec(U, r_test...)
        H = [xx xy xz; xy yy yz; xz yz zz]
        hh = 1.0e-4
        for b in 1:3
            grad(t) = collect(pair_value_and_gradient_vec(U, (r_test .+ t .* hh .* ntuple(==(b), 3))...)[2:4])
            col = (8 .* (grad(1) .- grad(-1)) .- (grad(2) .- grad(-2))) ./ (12 * hh)
            @test maximum(abs, H[:, b] .- col) <= 1.0e-8 * max(1.0, maximum(abs, H))
        end
    end

    # 5. Direct Euler scaling check on orthorhombic cell: v_Coulomb(s r; s L) = s^-1 v_Coulomb(r; L), v_Dip(s r; s L) = s^-3 v_Dip(r; L)
    sf = 1.37
    rect3_s = Box(Periodic(4.0 * sf), Periodic(6.0 * sf), Periodic(9.0 * sf))
    Uc_s = prepare_interaction(EwaldCoulombInteraction(g; tol = 1.0e-12), 3, τ, λ, rect3_s)
    Ud_s = prepare_interaction(EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), tol = 1.0e-12), 3, τ, λ, rect3_s)
    @test interaction_self_energy(Uc_s) ≈ interaction_self_energy(Uc_ref) / sf atol = 1.0e-11 rtol = 1.0e-11
    @test bead_term_vec(Uc_s, (sf .* r_test)...) ≈ bead_term_vec(Uc_ref, r_test...) / sf atol = 1.0e-11 rtol = 1.0e-11
    @test interaction_self_energy(Ud_s) ≈ interaction_self_energy(Udt) / sf^3 atol = 1.0e-11 rtol = 1.0e-11
    @test bead_term_vec(Ud_s, (sf .* r_test)...) ≈ bead_term_vec(Udt, r_test...) / sf^3 atol = 1.0e-11 rtol = 1.0e-11
end

@testset "Orthorhombic Ewald: exact log_weight finite-difference derivative oracles" begin
    rect3 = Box(Periodic(4.0), Periodic(6.0), Periodic(9.0))
    M, β, λ = 6, 1.2, 0.5
    hτ = 1.0e-6
    hτ2 = 5.0e-4
    hs = 1.0e-6
    hθ = 1.0e-5

    # 1. Primitive, TakahashiImada, Chin on EwaldCoulomb, EwaldDipolar, and InteractionSum(EwaldCoulomb, Harmonic)
    cases = (
        (
            "EwaldCoulomb",
            g -> EwaldCoulombInteraction(g; tol = 1.0e-10),
            1.8,
            Parameter.Interaction,
            (Primitive(), TakahashiImada(), Chin(; α = 0.3)),
        ),
        (
            "EwaldDipolar (rcore)",
            D -> EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), rcore = 0.15, tol = 1.0e-10),
            0.5,
            Parameter.Interaction,
            (Primitive(),),
        ),
        (
            "EwaldDipolar (4th-order)",
            D -> EwaldDipolarInteraction(D; axis = (1.0, 2.0, 3.0), tol = 1.0e-10),
            0.4,
            Parameter.Interaction,
            (TakahashiImada(), Chin(; α = 0.3)),
        ),
        (
            "InteractionSum(EwaldCoulomb, Harmonic)",
            g -> InteractionSum(EwaldCoulombInteraction(g; tol = 1.0e-10), HarmonicInteraction(0.25)),
            1.5,
            Parameter.InteractionTerm(1),
            (Primitive(), TakahashiImada(), Chin(; α = 0.3)),
        ),
    )

    for (cname, make_U, θ0, param, actions) in cases, action in actions
        spec = make_U(θ0)
        s = System(NoPotential(), spec; N = 3, M, β, cell = rect3, λ, action, seed = 301)
        thermalise!(s, (Displace(0.3), Reshape(3)); steps = 80)
        @test check_invariants(s)

        # ThermodynamicEnergy = -∂(log_weight)/∂β
        τ0 = timestep(s)
        dlogw_dβ = (log_weight(s; τ = τ0 + hτ, U = spec) - log_weight(s; τ = τ0 - hτ, U = spec)) / (2 * hτ * M)
        E_est = sample_once(ThermodynamicEnergy(s), s)
        @test isapprox(E_est, -dlogw_dβ; rtol = 1.0e-6, atol = 1.0e-6)

        # Pressure = (d*N*M + ∂_s log_weight(scale=s, scale_cell=true)|_{s=1}) / (d * β * V)
        # Hard-core EwaldDipolar has a discontinuous core jump and explicitly refuses Pressure.
        if cname == "EwaldDipolar (rcore)"
            @test_throws ArgumentError Pressure(s)
        else
            dlogw_ds = (
                log_weight(s; scale = 1.0 + hs, scale_cell = true, U = spec) -
                    log_weight(s; scale = 1.0 - hs, scale_cell = true, U = spec)
            ) / (2 * hs)
            P_fd = (3 * nparticles(s) * M + dlogw_ds) / (3 * β * volume(rect3))
            P_est = sample_once(Pressure(s), s)
            @test isapprox(P_est, P_fd; rtol = 1.0e-6, atol = 1.0e-6)
        end

        # SpecificHeat single-configuration curvature term = β² ∂²(log_weight)/∂β²
        d2logw_dβ2 = (
            -log_weight(s; τ = τ0 + 2 * hτ2, U = spec) + 16 * log_weight(s; τ = τ0 + hτ2, U = spec) -
                30 * log_weight(s; τ = τ0, U = spec) + 16 * log_weight(s; τ = τ0 - hτ2, U = spec) -
                log_weight(s; τ = τ0 - 2 * hτ2, U = spec)
        ) / (12 * (hτ2 * M)^2)
        C_est = sample_once(SpecificHeat(s), s)
        @test isapprox(C_est, β^2 * d2logw_dβ2; rtol = 1.0e-6, atol = 1.0e-6)

        # FreeEnergyDerivative = -(1/β) ∂_θ log_weight
        dlogw_dθ = (log_weight(s; U = make_U(θ0 + hθ)) - log_weight(s; U = make_U(θ0 - hθ))) / (2 * hθ)
        dF_est = sample_once(FreeEnergyDerivative(s; parameter = param), s)
        @test isapprox(dF_est, -dlogw_dθ / β; rtol = 1.0e-6, atol = 1.0e-6)

        # ParameterDerivative of ThermodynamicEnergy (single-config ∂_θ ε = -∂_θ ∂_β log_weight)
        # Use hτ_mix = 1e-4, hθ_mix = 1e-3 so mixed 2nd finite difference avoids roundoff cancellation.
        hτ_mix = 1.0e-4
        hθ_mix = 1.0e-3
        d2logw_dθdβ = (
            (log_weight(s; τ = τ0 + hτ_mix, U = make_U(θ0 + hθ_mix)) - log_weight(s; τ = τ0 - hτ_mix, U = make_U(θ0 + hθ_mix))) -
                (log_weight(s; τ = τ0 + hτ_mix, U = make_U(θ0 - hθ_mix)) - log_weight(s; τ = τ0 - hτ_mix, U = make_U(θ0 - hθ_mix)))
        ) / (4 * hτ_mix * M * hθ_mix)
        dE_est = sample_once(ParameterDerivative(s, ThermodynamicEnergy(s); parameter = param), s)
        @test isapprox(dE_est, -d2logw_dθdβ; rtol = 1.0e-6, atol = 1.0e-6)

        # CentroidVirialEnergy builds on smooth interactions and refuses hard-core EwaldDipolar
        if cname == "EwaldDipolar (rcore)"
            @test_throws ArgumentError CentroidVirialEnergy(s)
        else
            E_cv = sample_once(CentroidVirialEnergy(s), s)
            @test isfinite(E_cv)
        end
    end

    # 2. VirialEnergy and CentroidVirialEnergy in a confining trap on a large orthorhombic box
    large3 = Box(Periodic(16.0), Periodic(18.0), Periodic(20.0))
    for action in (Primitive(), TakahashiImada(), Chin(; α = 0.3))
        spec = EwaldCoulombInteraction(1.2; tol = 1.0e-8)
        s = System(HarmonicTrap(1.0), spec; N = 2, M = 4, β = 1.0, cell = large3, λ, action, seed = 310, initial_extent = 1.2)
        thermalise!(s, (Displace(0.4), Reshape(2)); steps = 40)
        # Single-config VirialEnergy = (3*N/(2β)) - (1/β) * ∂_s (log_weight + kinetic_link_part)...
        # Check exact identity against Centre.Origin scaling of potential+action (for M=4, β=1.0):
        # VirialEnergy on a single config equals (d*N/(2β)) - (1/(2β)) * [∂_s log_weight_pot]_{s=1},
        # or equivalently check statistical agreement with ThermodynamicEnergy in a short chain!
        obs = (
            E = ThermodynamicEnergy(s),
            Ev = VirialEnergy(s),
            Ec = CentroidVirialEnergy(s),
            dEv = ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction),
            dEc = ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Interaction),
        )
        measure!(s, (Displace(0.4), Reshape(2)), obs; steps = 6_000, every = 4)
        @test abs(estimate(obs.Ev).mean - estimate(obs.E).mean) < 4.0 * hypot(estimate(obs.Ev).error, estimate(obs.E).error)
        @test abs(estimate(obs.Ec).mean - estimate(obs.E).mean) < 4.0 * hypot(estimate(obs.Ec).error, estimate(obs.E).error)
        @test isfinite(estimate(obs.dEv).mean) && isfinite(estimate(obs.dEc).mean)
    end
end

@testset "Orthorhombic Ewald: exact finite-M stationarity (GrandCanonical N∈{0,1}, SerialEx vs KernelEx, EventChainDisplace)" begin
    rect3 = Box(Periodic(4.0), Periodic(6.0), Periodic(9.0))
    V_box = volume(rect3)
    β, M, λ = 1.2, 4, 0.5

    # 1. Exact GrandCanonical N ∈ {0, 1} self-energy test for BOTH orthorhombic Coulomb and orthorhombic Dipolar!
    # For capacity = 1, Z_1 / Z_0 = Z_1^free(Lx, Ly, Lz) * exp(β(μ - v_self)) is exact at every finite M.
    function exact_free_1p(Ls, β, λ)
        z = 1.0
        ekin = 0.0
        for L in Ls
            za = 0.0
            ea = 0.0
            for n in -20:20
                e = λ * (2π * n / L)^2
                w = exp(-β * e)
                za += w
                ea += e * w
            end
            z *= za
            ekin += ea / za
        end
        return z, ekin
    end
    z1_free, ekin1 = exact_free_1p((4.0, 6.0, 9.0), β, λ)
    for (label, spec, μ, seed) in (
            ("Coulomb", EwaldCoulombInteraction(2.5; tol = 1.0e-8), -2.5, 401),
            ("Dipolar", EwaldDipolarInteraction(4.0; axis = (1.0, 0.0, 0.0), rcore = 0.2, tol = 1.0e-8), -2.0, 402),
        )
        U = prepare_interaction(spec, 3, β / M, λ, rect3)
        vs = interaction_self_energy(U)
        # Note: for dipolar on (4,6,9) with axis x̂, vs is clearly non-zero!
        @test abs(vs) > 1.0e-2
        ratio_exact = z1_free * exp(β * (μ - vs))
        n_exact = ratio_exact / (1.0 + ratio_exact)

        s = System(NoPotential(), U; N = 1, M, β, λ, cell = rect3, ensemble = GrandCanonical(μ; capacity = 1), seed)
        m = worm_moves(s)
        thermalise!(s, m; steps = 6_000)
        N_obs = ParticleNumber(s)
        E_obs = ThermodynamicEnergy(s)
        measure!(s, m, (N_obs, E_obs); steps = 60_000, every = 4)
        @test check_invariants(s)
        ne = estimate(N_obs)
        ee = estimate(E_obs)
        e_exact = n_exact * (ekin1 + vs)
        @test abs(ne.mean - n_exact) < 4.0 * ne.error
        @test abs(ee.mean - e_exact) < 4.0 * ee.error
    end

    # 2. Multi-particle SerialEx vs KernelEx(HostLoop()) + EventChainDisplace on orthorhombic Coulomb & Dipolar
    for (label, spec, has_pressure, seed_base) in (
            ("Coulomb", EwaldCoulombInteraction(1.5; tol = 1.0e-7), true, 410),
            ("Dipolar", EwaldDipolarInteraction(0.15; axis = (1.0, 2.0, 3.0), rcore = 0.4, tol = 1.0e-7), false, 420),
        )
        make_obs(s) = has_pressure ? (ThermodynamicEnergy(s), Pressure(s)) : (ThermodynamicEnergy(s), WindingNumber(s))
        s_serial = System(NoPotential(), spec; N = 3, M = 4, β = 1.0, cell = rect3, seed = seed_base)
        m_serial = (Displace(0.5), Reshape(2), Permute(2))
        thermalise!(s_serial, m_serial; steps = 3_000)
        o_serial = make_obs(s_serial)
        measure!(s_serial, m_serial, o_serial; steps = 20_000, every = 4)

        # KernelEx(HostLoop()) with same model
        ex_k = KernelEx(HostLoop())
        s_k = System(NoPotential(), spec; N = 3, M = 4, β = 1.0, cell = rect3, seed = seed_base + 1)
        r_k = Replicas(s_k, m_serial; count = 4, executor = ex_k)
        thermalise!(r_k; steps = 1_500, executor = ex_k)
        o_k = make_obs(s_k)
        measure!(r_k, o_k; steps = 8_000, every = 4, executor = ex_k)
        @test check_invariants(r_k)
        for i in 1:2
            e1, e2 = estimate(o_serial[i]), estimate(o_k[i])
            @test abs(e1.mean - e2.mean) < 4.0 * hypot(e1.error, e2.error)
        end

        # EventChainDisplace dominating whole-worldline updates
        s_ec = System(NoPotential(), spec; N = 3, M = 4, β = 1.0, cell = rect3, seed = seed_base + 2)
        m_ec = (EventChainDisplace(0.7; weight = 4.0), Reshape(2), Permute(2))
        thermalise!(s_ec, m_ec; steps = 3_000)
        o_ec = make_obs(s_ec)
        measure!(s_ec, m_ec, o_ec; steps = 20_000, every = 4)
        @test check_invariants(s_ec)
        for i in 1:2
            e1, e2 = estimate(o_serial[i]), estimate(o_ec[i])
            @test abs(e1.mean - e2.mean) < 4.0 * hypot(e1.error, e2.error)
        end
    end

    # 3. Fourth-order TakahashiImada EventChainDisplace on orthorhombic EwaldCoulomb & EwaldDipolar
    for (spec, seed) in (
            (EwaldCoulombInteraction(1.2; tol = 1.0e-5), 430),
            (EwaldDipolarInteraction(0.3; axis = (1.0, 2.0, 3.0), tol = 1.0e-5), 431),
        )
        s_ti = System(NoPotential(), spec; N = 3, M = 4, β = 1.0, cell = rect3, action = TakahashiImada(), seed)
        m_ti = (EventChainDisplace(0.5; weight = 3.0), Reshape(2))
        thermalise!(s_ti, m_ti; steps = 40)
        E_ti = ThermodynamicEnergy(s_ti)
        P_ti = Pressure(s_ti)
        measure!(s_ti, m_ti, (E_ti, P_ti); steps = 60, every = 4)
        @test check_invariants(s_ti)
        @test isfinite(estimate(E_ti).mean) && isfinite(estimate(P_ti).mean)
    end
end

@testset "Orthorhombic Ewald: boundary refusals" begin
    rect3 = Box(Periodic(4.0), Periodic(6.0), Periodic(9.0))
    # 1. All-open and 1D-periodic-2D-open 3D cells refused identically by System and system_facts
    #    (2D+1D slab cells with two periodic axes and one open axis are supported by slab Ewald)
    for bad_cell in (
                Box(Open(); dim = 3),
                Box(Periodic(6.0), Open(), Open()),
            ), U in (
                EwaldCoulombInteraction(1.0),
                EwaldDipolarInteraction(1.0),
                InteractionSum(EwaldCoulombInteraction(1.0), HarmonicInteraction(0.1)),
            )
        err_sys = try
            System(HarmonicTrap(1.0), U; N = 2, M = 4, β = 1.0, cell = bad_cell, seed = 1)
            nothing
        catch e
            e
        end
        err_facts = try
            system_facts(HarmonicTrap(1.0), U; N = 2, M = 4, β = 1.0, cell = bad_cell, seed = 1)
            nothing
        catch e
            e
        end
        @test err_sys isa ArgumentError
        @test err_facts isa ArgumentError
        @test sprint(showerror, err_sys) == sprint(showerror, err_facts)
    end

    # 2. Hard-core diameter must fit inside shortest periodic axis: 2 * rcore < min(Lx, Ly, Lz) = 4.0
    @test_throws ArgumentError prepare_interaction(EwaldDipolarInteraction(1.0; rcore = 2.0), 3, 0.1, 0.5, rect3)
    @test_throws ArgumentError prepare_interaction(EwaldDipolarInteraction(1.0; rcore = 2.5), 3, 0.1, 0.5, rect3)
    @test prepare_interaction(EwaldDipolarInteraction(1.0; rcore = 1.9), 3, 0.1, 0.5, rect3) isa PathIntegralMonteCarlo.EwaldDipolar

    # 3. Prepared Ewald object refuses a different or permuted orthorhombic box
    Uc = prepare_interaction(EwaldCoulombInteraction(1.0), 3, 0.1, 0.5, rect3)
    Ud = prepare_interaction(EwaldDipolarInteraction(1.0), 3, 0.1, 0.5, rect3)
    perm3 = Box(Periodic(6.0), Periodic(4.0), Periodic(9.0))
    @test prepare_interaction(Uc, 3, 0.1, 0.5, rect3) === Uc
    @test prepare_interaction(Ud, 3, 0.1, 0.5, rect3) === Ud
    @test_throws ArgumentError prepare_interaction(Uc, 3, 0.1, 0.5, perm3)
    @test_throws ArgumentError prepare_interaction(Ud, 3, 0.1, 0.5, perm3)
end
