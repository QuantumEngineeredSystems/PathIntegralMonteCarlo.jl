# compile-bound
# Exact finite-M tests for SuperfluidTensor, LocalEnergyProfile, and LocalPressureProfile:
# cycle-recursion superfluid tensors on rectangular tori, slabs, open boxes, and grand canonical
# ensembles; single-configuration exact spatial sum rules across actions, potentials, interactions,
# ensembles, and boxes; finite-M statistical checks in uniform gases and harmonic traps; and
# executor parity.
using LinearAlgebra: tr
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: AbstractAnisotropicPairPotential, AbstractPairPotential, AbstractPotential, ChainFirst, ChainLast, HostLoop, observe!, pool!, volume
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "run.jl"))

# Harmonic confinement along axis 2 only (slab Box(Periodic(Lx), Open())).
struct SlabHarmonicPotential <: AbstractPotential
    k::Float64
end

PathIntegralMonteCarlo.potential(V::SlabHarmonicPotential, x::AbstractVector{Float64}) = 0.5 * V.k * x[2]^2
PathIntegralMonteCarlo.virial(V::SlabHarmonicPotential, x::AbstractVector{Float64}) = V.k * x[2]^2
PathIntegralMonteCarlo.has_gradient(::SlabHarmonicPotential) = true
PathIntegralMonteCarlo.has_hessian(::SlabHarmonicPotential) = true
PathIntegralMonteCarlo.is_confining(::SlabHarmonicPotential) = false
PathIntegralMonteCarlo.is_confining(V::SlabHarmonicPotential, d::Integer) = d == 2 && V.k > 0
PathIntegralMonteCarlo.cloud_size(V::SlabHarmonicPotential, λ::Float64, β::Float64) =
    V.k > 0 && λ > 0 && β > 0 ? sqrt(sqrt(2λ / V.k) / (2 * tanh(β * sqrt(2λ * V.k) / 2))) : Inf

function PathIntegralMonteCarlo.potential_and_gradient!(g::AbstractVector{Float64}, V::SlabHarmonicPotential, x::AbstractVector{Float64})
    g[1] = 0.0
    g[2] = V.k * x[2]
    return 0.5 * V.k * x[2]^2
end

function PathIntegralMonteCarlo.hessian!(H::AbstractMatrix{Float64}, V::SlabHarmonicPotential, ::AbstractVector{Float64})
    fill!(H, 0.0)
    H[2, 2] = V.k
    return H
end

# Smooth Gaussian pair potential V(r) = g * exp(-r^2 / (2 * sigma^2)) for PrimitivePairInteraction.
struct GaussianPairPotential <: AbstractPairPotential
    g::Float64
    σ::Float64
end

PathIntegralMonteCarlo.pair_potential(V::GaussianPairPotential, r::Float64) = V.g * exp(-r^2 / (2 * V.σ^2))
PathIntegralMonteCarlo.has_gradient(::GaussianPairPotential) = true
PathIntegralMonteCarlo.has_hessian(::GaussianPairPotential) = true
PathIntegralMonteCarlo.pair_potential_derivative(V::GaussianPairPotential, r::Float64) =
    -(V.g * r / V.σ^2) * exp(-r^2 / (2 * V.σ^2))
PathIntegralMonteCarlo.pair_potential_second_derivative(V::GaussianPairPotential, r::Float64) =
    (V.g / V.σ^2) * (r^2 / V.σ^2 - 1.0) * exp(-r^2 / (2 * V.σ^2))

# V(r) = -1 / (1 + r^6), smooth with a homogeneous tail beyond the cutoff.
struct AttractiveInversePower6 <: AbstractPairPotential end
PathIntegralMonteCarlo.pair_potential(::AttractiveInversePower6, r::Float64) = -1 / (1 + r^6)
PathIntegralMonteCarlo.pair_potential_derivative(::AttractiveInversePower6, r::Float64) = 6 * r^5 / (1 + r^6)^2
PathIntegralMonteCarlo.has_gradient(::AttractiveInversePower6) = true

struct AnisotropicGaussianPair <: AbstractAnisotropicPairPotential end
PathIntegralMonteCarlo.anisotropic_pair_potential(::AnisotropicGaussianPair, x::Float64, y::Float64, ::Float64) =
    0.5 * exp(-(x^2 + 2 * y^2))

# Exact 1D free-cycle partition function z_k and second winding moment Σ_w w^2 e^{-w^2 L^2 / (4 k β λ)}
# normalized consistently with free_cycle via Poisson summation.
function exact_ring_cycle(k::Int, β::Float64, L::Float64, λ::Float64; wmax::Int = 30)
    pref = L / sqrt(4π * k * β * λ)
    z = 0.0
    w2 = 0.0
    for w in (-wmax):wmax
        weight = pref * exp(-(w * L)^2 / (4 * k * β * λ))
        z += weight
        w2 += w^2 * weight
    end
    return (; z, w2)
end

# Exact canonical partition functions Z[n+1] and second winding moments Z2[n+1] = Z_n * ⟨W_a^2⟩_n
# from cycle weights z(k) and cycle winding moments c2(k) = z_k * ⟨w_a^2⟩_k.
function winding_ladder(z, c2, N::Int)
    Z = canonical_partition_functions(z, N)
    Z2 = zeros(N + 1)
    for n in 1:N
        Z2[n + 1] = sum(c2(k) * Z[n - k + 1] + z(k) * Z2[n - k + 1] for k in 1:n) / n
    end
    return Z, Z2
end

# Exact canonical superfluid tensor diagonal (ρ_s^{xx}, ρ_s^{yy}) for N ideal bosons on a 2D rectangular torus.
function exact_rect_superfluid_canonical(β::Float64, Lx::Float64, Ly::Float64, λ::Float64, N::Int)
    zx(k) = exact_ring_cycle(k, β, Lx, λ)
    zy(k) = exact_ring_cycle(k, β, Ly, λ)
    z(k) = zx(k).z * zy(k).z
    Z, Z2x = winding_ladder(z, k -> zx(k).w2 * zy(k).z, N)
    _, Z2y = winding_ladder(z, k -> zx(k).z * zy(k).w2, N)
    ρxx = Lx^2 * (Z2x[N + 1] / Z[N + 1]) / (2 * λ * β * N)
    ρyy = Ly^2 * (Z2y[N + 1] / Z[N + 1]) / (2 * λ * β * N)
    return ρxx, ρyy
end

# Exact grand-canonical superfluid tensor diagonal (ρ_s^{xx}, ρ_s^{yy}) for ideal bosons on a 2D
# rectangular torus restricted to 0 <= N <= capacity.
function exact_rect_superfluid_grand_canonical(β::Float64, Lx::Float64, Ly::Float64, λ::Float64, μ::Float64, capacity::Int)
    zx(k) = exact_ring_cycle(k, β, Lx, λ)
    zy(k) = exact_ring_cycle(k, β, Ly, λ)
    z(k) = zx(k).z * zy(k).z
    Z, Z2x = winding_ladder(z, k -> zx(k).w2 * zy(k).z, capacity)
    _, Z2y = winding_ladder(z, k -> zx(k).z * zy(k).w2, capacity)
    P = grand_canonical_weights(Z, β, μ)
    mean_N = sum(n * P[n + 1] for n in 0:capacity)
    mean_W2x = sum(P[n + 1] * (Z2x[n + 1] / Z[n + 1]) for n in 0:capacity)
    mean_W2y = sum(P[n + 1] * (Z2y[n + 1] / Z[n + 1]) for n in 0:capacity)
    ρxx = Lx^2 * mean_W2x / (2 * λ * β * mean_N)
    ρyy = Ly^2 * mean_W2y / (2 * λ * β * mean_N)
    return ρxx, ρyy, mean_N
end

# Exact finite-M canonical superfluid fraction ρ_s^{xx} on a 2D slab Box(Periodic(Lx), Open())
# with harmonic confinement k_trap along y (Primitive action).
function exact_slab_superfluid(β::Float64, M::Int, Lx::Float64, λ::Float64, k_trap::Float64, N::Int)
    τ = β / M
    ω = sqrt(2 * λ * k_trap)
    zx(k) = exact_ring_cycle(k, β, Lx, λ)
    zy(k) = exp(mode_lnz(periodic(k * M), τ, ω))
    z(k) = zx(k).z * zy(k)
    Z, Z2x = winding_ladder(z, k -> zx(k).w2 * zy(k), N)
    return Lx^2 * (Z2x[N + 1] / Z[N + 1]) / (2 * λ * β * N)
end

# Exact finite-M energy and pressure of N ideal bosons on a 2D rectangular torus (Lx, Ly).
function exact_rect_free_energy_pressure(β::Float64, Lx::Float64, Ly::Float64, λ::Float64, N::Int)
    z(k) = free_cycle(k, β, Lx, λ).z * free_cycle(k, β, Ly, λ).z
    ε(k) = free_cycle(k, β, Lx, λ).energy + free_cycle(k, β, Ly, λ).energy
    E, _ = ideal_bosons(z, ε, N)
    lnz(s) = log(canonical_partition_functions(k -> free_cycle(k, β, s * Lx, λ).z * free_cycle(k, β, s * Ly, λ).z, N)[end])
    h = 1.0e-4
    # P = (1 / (d β V)) * (∂ ln Z / ∂ s)|_{s=1}
    P = (lnz(1 + h) - lnz(1 - h)) / (2 * h * 2 * β * Lx * Ly)
    return E, P
end

# Single-configuration helper: observe twice (identical samples) to read exact deterministic value.
function single_config_read!(obs, s)
    observe!(obs, s)
    observe!(obs, s)
    return obs
end

@testset "SuperfluidTensor: exact rectangular 2D torus at finite M = 4" begin
    N, M, β, Lx, Ly, λ = 3, 4, 1.5, 2.0, 3.0, 0.5
    s = System(NoPotential(); N, M, β, cell = Box(Periodic(Lx), Periodic(Ly)), λ, seed = 101)
    moves = (Displace(0.5), Reshape(3), Permute(3), Wind())
    t = SuperfluidTensor(s)
    fx = WindingSuperfluidFraction(s; axis = 1)
    fy = WindingSuperfluidFraction(s; axis = 2)
    fiso = WindingSuperfluidFraction(s)
    sample!(s, moves, (t, fx, fy, fiso); steps = 200_000, thermalisation = 20_000)

    est = estimate(t)
    exact_xx, exact_yy = exact_rect_superfluid_canonical(β, Lx, Ly, λ, N)
    @info "SuperfluidTensor rectangular 2D" exact_xx exact_yy mean = est.mean error = est.error

    @test size(est.mean) == (2, 2)
    @test size(est.error) == (2, 2)
    @test est.mean ≈ transpose(est.mean) atol = 1.0e-14
    @test agrees((est.mean[1, 1], est.error[1, 1]), exact_xx)
    @test agrees((est.mean[2, 2], est.error[2, 2]), exact_yy)
    @test agrees((est.mean[1, 2], est.error[1, 2]), 0.0)
    @test est.mean[1, 1] > est.mean[2, 2]

    # Diagonal entries match per-axis WindingSuperfluidFraction to machine precision
    @test est.mean[1, 1] ≈ estimate(fx).mean rtol = 1.0e-13
    @test est.mean[2, 2] ≈ estimate(fy).mean rtol = 1.0e-13
    @test tr(est.mean) / 2 ≈ estimate(fiso).mean rtol = 1.0e-13

    # Covariance matrix across tensor entries is symmetric positive semidefinite
    C = covariance(t; points = 1:4)
    @test size(C) == (4, 4)
    @test C ≈ transpose(C) atol = 1.0e-14
    @test all(>=(0.0), [C[i, i] for i in 1:4])
end

@testset "SuperfluidTensor: cubic box trace/average matches isotropic WindingSuperfluidFraction" begin
    s = System(NoPotential(); N = 3, M = 4, β = 1.0, cell = Box(Periodic(2.0); dim = 3), λ = 0.5, seed = 102)
    moves = (Displace(0.5), Reshape(3), Permute(3), Wind())
    t = SuperfluidTensor(s)
    fiso = WindingSuperfluidFraction(s)
    f1 = WindingSuperfluidFraction(s; axis = 1)
    f2 = WindingSuperfluidFraction(s; axis = 2)
    f3 = WindingSuperfluidFraction(s; axis = 3)
    measure!(s, moves, (t, fiso, f1, f2, f3); steps = 5_000)
    est = estimate(t)
    @test size(est.mean) == (3, 3)
    @test est.mean[1, 1] ≈ estimate(f1).mean rtol = 1.0e-13
    @test est.mean[2, 2] ≈ estimate(f2).mean rtol = 1.0e-13
    @test est.mean[3, 3] ≈ estimate(f3).mean rtol = 1.0e-13
    @test tr(est.mean) / 3 ≈ estimate(fiso).mean rtol = 1.0e-13
end

@testset "SuperfluidTensor: slab Box(Periodic(3.0), Open()) with harmonic confinement along y" begin
    N, M, β, Lx, λ, k_trap = 3, 4, 2.0, 3.0, 0.5, 1.0
    V = SlabHarmonicPotential(k_trap)
    s = System(V; N, M, β, cell = Box(Periodic(Lx), Open()), λ, seed = 103)
    moves = (Displace(0.5), Reshape(3), Permute(3), Wind())
    t = SuperfluidTensor(s)
    fx = WindingSuperfluidFraction(s; axis = 1)
    sample!(s, moves, (t, fx); steps = 200_000, thermalisation = 20_000)

    est = estimate(t)
    exact_xx = exact_slab_superfluid(β, M, Lx, λ, k_trap, N)
    @info "SuperfluidTensor slab" exact_xx mean = est.mean error = est.error

    @test est.mean[1, 1] > 0.0
    @test agrees((est.mean[1, 1], est.error[1, 1]), exact_xx)
    @test est.mean[1, 1] ≈ estimate(fx).mean rtol = 1.0e-13
    @test est.mean[2, 2] == 0.0 && est.error[2, 2] == 0.0
    @test est.mean[1, 2] == 0.0 && est.error[1, 2] == 0.0
    @test est.mean[2, 1] == 0.0 && est.error[2, 1] == 0.0
end

@testset "SuperfluidTensor: all-open box returns exact zero tensor and refusals work" begin
    s_open = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = Box(Open(); dim = 2), seed = 104)
    t_open = SuperfluidTensor(s_open)
    measure!(s_open, (Displace(0.5), Reshape(3)), (t_open,); steps = 500)
    est = estimate(t_open)
    @test est.mean == zeros(2, 2)
    @test est.error == zeros(2, 2)

    # Periodic axis with confining potential is refused
    s_trap_per = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 105)
    @test_throws ArgumentError SuperfluidTensor(s_trap_per)

    # Mismatched box / dimension / ensemble refused on measure! and pool!
    s_a = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(2.0), Periodic(3.0)), seed = 106)
    s_b = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(3.0), Periodic(3.0)), seed = 107)
    s_gc = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(2.0), Periodic(3.0)), ensemble = GrandCanonical(-0.5; capacity = 6), seed = 108)
    ta, tb, tgc = SuperfluidTensor(s_a), SuperfluidTensor(s_b), SuperfluidTensor(s_gc)
    @test_throws ArgumentError measure!(s_b, (Displace(0.5),), (ta,); steps = 10)
    @test_throws ArgumentError measure!(s_gc, (Displace(0.5),), (ta,); steps = 10)
    @test_throws ArgumentError pool!(ta, tb)
    @test_throws ArgumentError pool!(ta, tgc)
end

@testset "SuperfluidTensor: grand canonical ideal bosons on rectangular 2D torus" begin
    M, β, Lx, Ly, λ, μ, capacity = 4, 1.5, 2.0, 3.0, 0.5, -0.35, 10
    s = System(
        NoPotential(); N = 2, M, β, cell = Box(Periodic(Lx), Periodic(Ly)), λ,
        ensemble = GrandCanonical(μ; capacity), seed = 109,
    )
    moves = (worm_moves(s)..., Wind())
    t = SuperfluidTensor(s)
    fx = WindingSuperfluidFraction(s; axis = 1)
    fy = WindingSuperfluidFraction(s; axis = 2)
    number = ParticleNumber(s)
    sample!(s, moves, (t, fx, fy, number); steps = 300_000, thermalisation = 30_000)

    est = estimate(t)
    exact_xx, exact_yy, exact_N = exact_rect_superfluid_grand_canonical(β, Lx, Ly, λ, μ, capacity)
    @info "SuperfluidTensor grand canonical" exact_xx exact_yy exact_N sampled_N = estimate(number) mean = est.mean error = est.error

    @test agrees(estimate(number), exact_N)
    @test agrees((est.mean[1, 1], est.error[1, 1]), exact_xx)
    @test agrees((est.mean[2, 2], est.error[2, 2]), exact_yy)
    @test agrees((est.mean[1, 2], est.error[1, 2]), 0.0)
    @test est.error[1, 1] > 0.0 && est.error[2, 2] > 0.0
    @test abs(est.mean[1, 1] - estimate(fx).mean) < 0.5 * est.error[1, 1]
    @test abs(est.mean[2, 2] - estimate(fy).mean) < 0.5 * est.error[2, 2]
end

@testset "LocalEnergyProfile and LocalPressureProfile: exact single-configuration spatial sum rules" begin
    gauss = PrimitivePairInteraction(GaussianPairPotential(1.5, 0.8); rmax = 2.0, cutoff = CutoffMode.ShiftedForce)
    contact = ContactInteraction(0.8; rmax = 2.5, ngrid = 16)
    ewald = EwaldCoulombInteraction(1.0; tol = 1.0e-5)
    tail_primitive = PrimitivePairInteraction(AttractiveInversePower6(); rmax = 1.5, cutoff = CutoffMode.TailCorrected)
    tail_table = PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 12, nangle = 4, nsquare = 2, cutoff = CutoffMode.TailCorrected)
    anisotropic = AnisotropicPairInteraction(AnisotropicGaussianPair(); rmax = 2.5, ngrid = 9, cutoff = CutoffMode.ShiftedForce)
    mix_contact_harm = InteractionSum(contact, HarmonicInteraction(0.5))
    mix_ewald_harm = InteractionSum(ewald, HarmonicInteraction(0.4))

    # Periodic NoPotential systems: both LocalEnergyProfile == ThermodynamicEnergy AND LocalPressureProfile == Pressure
    periodic_cases = (
        ("Primitive, ideal, rectangular", NoPotential(), NoInteraction(), Primitive(), Box(Periodic(2.5), Periodic(3.5)), 4, 3, 4),
        ("Primitive, coarse images, rectangular", NoPotential(), NoInteraction(), Primitive(), Box(Periodic(1.8), Periodic(2.2)), 3, 3, 3),
        ("Primitive, HarmonicInteraction, rectangular", NoPotential(), HarmonicInteraction(0.7), Primitive(), Box(Periodic(3.0), Periodic(4.0)), 4, 3, 4),
        ("TakahashiImada, HarmonicInteraction, rectangular", NoPotential(), HarmonicInteraction(0.7), TakahashiImada(), Box(Periodic(3.0), Periodic(4.0)), 4, 3, 4),
        ("Chin, HarmonicInteraction, rectangular", NoPotential(), HarmonicInteraction(0.7), Chin(; α = 0.3), Box(Periodic(3.0), Periodic(4.0)), 4, 3, 4),
        ("Primitive, Gaussian pair, rectangular", NoPotential(), gauss, Primitive(), Box(Periodic(4.5), Periodic(5.5)), 4, 3, 4),
        ("TakahashiImada, Gaussian pair, rectangular", NoPotential(), gauss, TakahashiImada(), Box(Periodic(4.5), Periodic(5.5)), 4, 3, 4),
        ("Chin, Gaussian pair, rectangular", NoPotential(), gauss, Chin(; α = 0.25), Box(Periodic(4.5), Periodic(5.5)), 4, 3, 4),
        ("Primitive, ContactInteraction, rectangular", NoPotential(), contact, Primitive(), Box(Periodic(7.0), Periodic(8.0)), 6, 3, 4),
        ("TakahashiImada, ContactInteraction, rectangular", NoPotential(), contact, TakahashiImada(), Box(Periodic(7.0), Periodic(8.0)), 6, 3, 4),
        ("Chin, ContactInteraction, rectangular", NoPotential(), contact, Chin(; α = 0.35), Box(Periodic(7.0), Periodic(8.0)), 6, 3, 4),
        ("Primitive, EwaldCoulomb, orthorhombic 3D", NoPotential(), ewald, Primitive(), Box(Periodic(4.0), Periodic(5.0), Periodic(6.0)), 4, 3, 3),
        ("TakahashiImada, EwaldCoulomb, orthorhombic 3D", NoPotential(), ewald, TakahashiImada(), Box(Periodic(4.0), Periodic(5.0), Periodic(6.0)), 4, 3, 3),
        ("Chin, EwaldCoulomb, orthorhombic 3D", NoPotential(), ewald, Chin(; α = 0.4), Box(Periodic(4.0), Periodic(5.0), Periodic(6.0)), 4, 3, 3),
        ("TakahashiImada, InteractionSum(Contact + Harmonic), rectangular", NoPotential(), mix_contact_harm, TakahashiImada(), Box(Periodic(7.0), Periodic(8.0)), 6, 3, 4),
        ("Chin, InteractionSum(Contact + Harmonic), rectangular", NoPotential(), mix_contact_harm, Chin(; α = 0.3), Box(Periodic(7.0), Periodic(8.0)), 6, 3, 4),
        ("Chin, InteractionSum(EwaldCoulomb + Harmonic), orthorhombic 3D", NoPotential(), mix_ewald_harm, Chin(; α = 0.3), Box(Periodic(4.0), Periodic(5.0), Periodic(6.0)), 4, 3, 3),
        ("Primitive, tail-corrected pair, orthorhombic 3D", NoPotential(), tail_primitive, Primitive(), Box(Periodic(4.0), Periodic(5.0), Periodic(6.0)), 4, 3, 3),
        ("Primitive, tail-corrected table, orthorhombic 3D", NoPotential(), tail_table, Primitive(), Box(Periodic(7.0), Periodic(8.0), Periodic(9.0)), 4, 3, 3),
        ("Primitive, anisotropic propagator, rectangular", NoPotential(), anisotropic, Primitive(), Box(Periodic(7.0), Periodic(8.0)), 4, 3, 4),
    )

    for (idx, (label, V, U, action, box, M, N, nbins)) in enumerate(periodic_cases)
        s = System(V, U; N, M, β = 1.0, cell = box, action, seed = 200 + idx)
        thermalise!(s, (Displace(0.4), Reshape(min(3, M - 1)), Permute(min(3, M - 1))); steps = 40)

        e_glob = single_config_read!(ThermodynamicEnergy(s), s)
        p_glob = single_config_read!(Pressure(s), s)
        e_prof = single_config_read!(LocalEnergyProfile(s, Cells(nbins)), s)
        p_prof = single_config_read!(LocalPressureProfile(s, Cells(nbins)), s)

        ed = distribution(e_prof)
        pd = distribution(p_prof)
        cell_vol = prod(step(ax) for ax in ed.axes)
        @test cell_vol ≈ volume(cell(s)) / nbins^ndims(cell(s)) rtol = 1.0e-13
        @test sum(ed.mean) * cell_vol ≈ estimate(e_glob).mean rtol = 1.0e-12 atol = 1.0e-13
        @test estimate(e_prof).mean ≈ estimate(e_glob).mean rtol = 1.0e-12 atol = 1.0e-13
        @test sum(pd.mean) * cell_vol / volume(cell(s)) ≈ estimate(p_glob).mean rtol = 1.0e-12 atol = 1.0e-13
        @test estimate(p_prof).mean ≈ estimate(p_glob).mean rtol = 1.0e-12 atol = 1.0e-13
    end

    # Confined traps and open/mixed cells: exact energy sum rule and exact pressure grid-integral identity
    confined_cases = (
        ("Open 2D HarmonicTrap, Primitive, ideal", HarmonicTrap(1.0), NoInteraction(), Primitive(), Box(Open(); dim = 2), 4, 3, 5),
        ("Open 2D HarmonicTrap, TakahashiImada, ideal", HarmonicTrap(1.0), NoInteraction(), TakahashiImada(), Box(Open(); dim = 2), 4, 3, 5),
        ("Open 2D HarmonicTrap, Chin, ideal", HarmonicTrap(1.0), NoInteraction(), Chin(; α = 0.3), Box(Open(); dim = 2), 4, 3, 5),
        ("Open 2D HarmonicTrap, TakahashiImada, Gaussian pair", HarmonicTrap(1.0), gauss, TakahashiImada(), Box(Open(); dim = 2), 4, 3, 5),
        ("Open 2D HarmonicTrap, Chin, HarmonicInteraction", HarmonicTrap(1.0), HarmonicInteraction(0.5), Chin(; α = 0.25), Box(Open(); dim = 2), 4, 3, 5),
        ("Open 2D HarmonicTrap, Primitive, ContactInteraction", HarmonicTrap(1.0), contact, Primitive(), Box(Open(); dim = 2), 6, 3, 5),
        ("Slab Box(Periodic(4.0), Open()), TakahashiImada, Gaussian pair", SlabHarmonicPotential(1.0), gauss, TakahashiImada(), Box(Periodic(4.0), Open()), 4, 3, 4),
    )

    for (idx, (label, V, U, action, box, M, N, nbins)) in enumerate(confined_cases)
        s = System(V, U; N, M, β = 1.0, cell = box, action, seed = 300 + idx)
        thermalise!(s, (Displace(0.4), Reshape(min(3, M - 1)), Permute(min(3, M - 1))); steps = 40)

        e_glob = single_config_read!(ThermodynamicEnergy(s), s)
        e_prof = single_config_read!(LocalEnergyProfile(s, Cells(nbins)), s)
        p_prof = single_config_read!(LocalPressureProfile(s, Cells(nbins)), s)

        ed = distribution(e_prof)
        pd = distribution(p_prof)
        cell_vol = prod(step(ax) for ax in ed.axes)
        grid_vol = cell_vol * nbins^ndims(cell(s))
        @test sum(ed.mean) * cell_vol ≈ estimate(e_glob).mean rtol = 1.0e-12 atol = 1.0e-13
        @test estimate(e_prof).mean ≈ estimate(e_glob).mean rtol = 1.0e-12 atol = 1.0e-13
        @test sum(pd.mean) * cell_vol ≈ estimate(p_prof).mean * grid_vol rtol = 1.0e-12 atol = 1.0e-13
    end

    # Open-axis outlier beads beyond ±6 cloud_size clamp into edge cells while preserving exact sum rules
    s_out = System(
        HarmonicTrap(1.0), HarmonicInteraction(0.5);
        N = 4, M = 4, β = 1.0, cell = Box(Open(); dim = 2), action = TakahashiImada(),
        initial_extent = 15.0, seed = 360,
    )
    @test maximum(abs, positions(s_out)) > 6.0 * PathIntegralMonteCarlo.cloud_size(HarmonicTrap(1.0), 0.5, 1.0)
    e_out_glob = single_config_read!(ThermodynamicEnergy(s_out), s_out)
    e_out = single_config_read!(LocalEnergyProfile(s_out, Cells(5)), s_out)
    p_out = single_config_read!(LocalPressureProfile(s_out, Cells(5)), s_out)
    ed_out = distribution(e_out)
    pd_out = distribution(p_out)
    cell_vol_out = prod(step(ax) for ax in ed_out.axes)
    grid_vol_out = cell_vol_out * length(pd_out.mean)
    @test sum(ed_out.mean) * cell_vol_out ≈ estimate(e_out_glob).mean rtol = 1.0e-12 atol = 1.0e-13
    @test estimate(e_out).mean ≈ estimate(e_out_glob).mean rtol = 1.0e-12 atol = 1.0e-13
    @test sum(pd_out.mean) * cell_vol_out ≈ estimate(p_out).mean * grid_vol_out rtol = 1.0e-12 atol = 1.0e-13

    # Grand canonical including N = 0 configuration
    s_gc0 = System(NoPotential(); N = 0, M = 4, β = 1.0, cell = Box(Periodic(3.0), Periodic(4.0)), ensemble = GrandCanonical(-1.0; capacity = 4), seed = 350)
    e0 = single_config_read!(LocalEnergyProfile(s_gc0, Cells(3)), s_gc0)
    p0 = single_config_read!(LocalPressureProfile(s_gc0, Cells(3)), s_gc0)
    @test estimate(e0).mean == 0.0 && all(iszero, distribution(e0).mean)
    @test estimate(p0).mean == 0.0 && all(iszero, distribution(p0).mean)
end

@testset "LocalEnergyProfile and LocalPressureProfile: each term in the cells of its own beads" begin
    # Displacements and reshapes alone keep the identity permutation, and in this box one image of a link has weight
    N, M, β, λ, sides, nbins = 3, 6, 1.0, 0.5, (12.0, 15.0), 9
    V, rmax = GaussianPairPotential(1.5, 0.8), 3.0
    s = System(
        NoPotential(), PrimitivePairInteraction(V; rmax, cutoff = CutoffMode.ShiftedForce);
        N, M, β, λ, cell = Box(Periodic(sides[1]), Periodic(sides[2])), initial_extent = 1.0, seed = 380,
    )
    thermalise!(s, (Displace(0.4), Reshape(4)); steps = 40)
    x, τ = positions(s), β / M
    image(Δ, a) = Δ - sides[a] * round(Δ / sides[a])
    distance2(j, p, k, q) = sum(image(x[a, j, p] - x[a, k, q], a)^2 for a in 1:2)
    bin(j, p) = CartesianIndex(ntuple(a -> clamp(floor(Int, (image(x[a, j, p], a) / sides[a] + 0.5) * nbins), 0, nbins - 1) + 1, 2))
    slope(r) = PathIntegralMonteCarlo.pair_potential_derivative(V, r)
    value(r) = PathIntegralMonteCarlo.pair_potential(V, r)

    energy, pressure_volume = zeros(nbins, nbins), zeros(nbins, nbins)
    for p in 1:N, j in 1:M
        next = mod1(j + 1, M)
        rr = distance2(next, p, j, p)
        for b in (bin(j, p), bin(next, p))
            energy[b] += (1 / τ - rr / (4λ * τ^2)) / (2M)
            pressure_volume[b] += (2 - rr / (2λ * τ)) / (2 * 2β)
        end
        for q in (p + 1):N
            r = sqrt(distance2(j, p, j, q))
            r < rmax || continue
            for b in (bin(j, p), bin(j, q))
                energy[b] += (value(r) - value(rmax) - (r - rmax) * slope(rmax)) / (2M)
                pressure_volume[b] -= r * (slope(r) - slope(rmax)) / (2 * 2M)
            end
        end
    end
    ΔV = prod(sides) / nbins^2
    @test count(!iszero, energy) > 3
    @test distribution(single_config_read!(LocalEnergyProfile(s, Cells(nbins)), s)).mean ≈ vec(energy) ./ ΔV rtol = 1.0e-10
    @test distribution(single_config_read!(LocalPressureProfile(s, Cells(nbins)), s)).mean ≈ vec(pressure_volume) ./ ΔV rtol = 1.0e-10
end

@testset "LocalEnergyProfile and LocalPressureProfile: refusals and edge cases" begin
    s = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(3.0), Periodic(4.0)), seed = 401)
    s_other = System(NoPotential(); N = 2, M = 4, β = 1.0, cell = Box(Periodic(4.0), Periodic(4.0)), seed = 402)
    ep = LocalEnergyProfile(s, Cells(3))
    pp = LocalPressureProfile(s, Cells(3))
    @test_throws ArgumentError measure!(s_other, (Displace(0.5),), (ep,); steps = 10)
    @test_throws ArgumentError measure!(s_other, (Displace(0.5),), (pp,); steps = 10)
    @test_throws ArgumentError pool!(ep, LocalEnergyProfile(s_other, Cells(3)))
    @test_throws ArgumentError pool!(pp, LocalPressureProfile(s_other, Cells(3)))

    # Interactions without continuous scaling derivative are refused by LocalPressureProfile (but accepted by LocalEnergyProfile)
    s_hard = System(NoPotential(), PrimitivePairInteraction(AzizPotential(); rmax = 3.5); N = 2, M = 20, β = 0.5, cell = Box(Periodic(8.0); dim = 3), λ = 6.0596, seed = 403)
    @test LocalEnergyProfile(s_hard, Cells(2)) isa LocalEnergyProfile
    @test_throws ArgumentError LocalPressureProfile(s_hard, Cells(2))

    s_core = System(NoPotential(), ContactInteraction(2.0; rmax = 2.4, ngrid = 8); N = 2, M = 6, β = 1.0, cell = Box(Periodic(10.0); dim = 2), seed = 404)
    @test LocalEnergyProfile(s_core, Cells(2)) isa LocalEnergyProfile
    @test_throws ArgumentError LocalPressureProfile(s_core, Cells(2))

    # Open paths have no winding, and the profiles decompose closed-path estimators
    s_free = System(NoPotential(); N = 2, M = 5, β = 1.0, cell = Box(Periodic(3.0), Periodic(4.0)), time = OpenTime(ConstantTrial()), seed = 405)
    @test_throws ArgumentError SuperfluidTensor(s_free)
    @test_throws ArgumentError LocalEnergyProfile(s_free, Cells(2))
    @test_throws ArgumentError LocalPressureProfile(s_free, Cells(2))

    # Single cell Cells(1) reproduces global values directly
    e1 = single_config_read!(LocalEnergyProfile(s, Cells(1)), s)
    p1 = single_config_read!(LocalPressureProfile(s, Cells(1)), s)
    @test distribution(e1).mean[1] * volume(cell(s)) ≈ estimate(e1).mean rtol = 1.0e-13
    @test distribution(p1).mean[1] ≈ estimate(p1).mean rtol = 1.0e-13
end

@testset "LocalEnergyProfile and LocalPressureProfile: finite-M statistical check in uniform rectangular gas" begin
    N, M, β, Lx, Ly, λ = 3, 4, 1.0, 2.5, 3.5, 0.5
    s = System(NoPotential(); N, M, β, cell = Box(Periodic(Lx), Periodic(Ly)), λ, seed = 501)
    moves = (Displace(0.6), Reshape(3), Permute(3), Wind())
    ep = LocalEnergyProfile(s, Cells(3))
    pp = LocalPressureProfile(s, Cells(3))
    sample!(s, moves, (ep, pp); steps = 200_000, thermalisation = 20_000)

    E_exact, P_exact = exact_rect_free_energy_pressure(β, Lx, Ly, λ, N)
    V_box = Lx * Ly
    @info "Uniform rectangular gas profiles" E_exact est_E = estimate(ep) P_exact est_P = estimate(pp)

    @test agrees(estimate(ep), E_exact)
    @test agrees(estimate(pp), P_exact)

    ed = distribution(ep)
    pd = distribution(pp)
    cell_vol = prod(step(ax) for ax in ed.axes)
    @test sum(ed.mean) * cell_vol ≈ estimate(ep).mean rtol = 1.0e-12
    @test sum(pd.mean) * cell_vol / V_box ≈ estimate(pp).mean rtol = 1.0e-12

    # Uniform gas: every cell agrees with the flat density E_exact / V and pressure P_exact
    @test all(i -> abs(ed.mean[i] - E_exact / V_box) < 4 * ed.error[i], eachindex(ed.mean))
    @test all(i -> abs(pd.mean[i] - P_exact) < 4 * pd.error[i], eachindex(pd.mean))
end

@testset "LocalEnergyProfile and LocalPressureProfile: finite-M statistical check in 2D open harmonic trap" begin
    N, M, β, dim = 3, 4, 1.2, 2
    s = System(HarmonicTrap(1.0); N, M, β, cell = Box(Open(); dim), seed = 502)
    moves = (Displace(0.6), Reshape(3), Permute(3))
    ep = LocalEnergyProfile(s, Cells(5))
    pp = LocalPressureProfile(s, Cells(5))
    sample!(s, moves, (ep, pp); steps = 250_000, thermalisation = 25_000)

    E_exact, _ = trapped_bosons(β, M, dim, N)
    # Exact finite-M hydrostatic virial theorem for Primitive in HarmonicTrap: ∫ P(r) d^d r = E_exact / d
    PV_exact = E_exact / dim
    ed = distribution(ep)
    pd = distribution(pp)
    cell_vol = prod(step(ax) for ax in ed.axes)
    grid_vol = cell_vol * length(pd.mean)
    est_PV = (estimate(pp).mean * grid_vol, estimate(pp).error * grid_vol)
    @info "2D open harmonic trap profiles" E_exact est_E = estimate(ep) PV_exact est_PV

    @test agrees(estimate(ep), E_exact)
    @test agrees(est_PV, PV_exact)
    @test sum(ed.mean) * cell_vol ≈ estimate(ep).mean rtol = 1.0e-12
    @test sum(pd.mean) * cell_vol ≈ est_PV[1] rtol = 1.0e-12

    # Profile peaks at the trap centre (cell (3, 3) = index 13 in 5x5) and decays at corners (index 1)
    @test pd.mean[13] > 10.0 * abs(pd.mean[1])
    @test ed.mean[13] > 10.0 * abs(ed.mean[1])
end

@testset "Executor parity: SerialEx vs ThreadedEx and KernelEx(HostLoop()) layouts" begin
    s = System(NoPotential(), HarmonicInteraction(0.5); N = 2, M = 4, β = 1.0, cell = Box(Periodic(2.5), Periodic(3.5)), action = TakahashiImada(), seed = 601)
    moves = (Displace(0.5), Reshape(3), Permute(2), Wind())
    function run_exec(executor)
        r = Replicas(s, moves; count = 4, executor)
        thermalise!(r; steps = 200, executor)
        obs = (SuperfluidTensor(s), LocalEnergyProfile(s, Cells(3)), LocalPressureProfile(s, Cells(3)))
        measure!(r, obs; steps = 400, every = 2, executor)
        ed = distribution(obs[2])
        pd = distribution(obs[3])
        cell_vol = prod(step(ax) for ax in ed.axes)
        @test sum(ed.mean) * cell_vol ≈ estimate(obs[2]).mean rtol = 1.0e-12
        @test sum(pd.mean) * cell_vol / volume(cell(s)) ≈ estimate(obs[3]).mean rtol = 1.0e-12
        return (
            estimate(obs[1]).mean,
            estimate(obs[2]).mean,
            ed.mean,
            estimate(obs[3]).mean,
            pd.mean,
        )
    end
    serial = run_exec(SerialEx())
    threaded = run_exec(ThreadedEx())
    for k in 1:5
        @test threaded[k] == serial[k]
    end
    kern_first = run_exec(KernelEx(HostLoop(); layout = ChainFirst()))
    kern_last = run_exec(KernelEx(HostLoop(); layout = ChainLast()))
    for k in 1:5
        @test kern_last[k] == kern_first[k]
    end
end
