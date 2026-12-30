# Exact finite-M parameter derivatives (`FreeEnergyDerivative`, `ParameterDerivative`,
# `Parameter`, and the public extension hooks; ADR 0118, docs/derivations.md §33).
using PathIntegralMonteCarlo, Test
using LinearAlgebra: tr
using PathIntegralMonteCarlo:
    has_observable_derivative, observable_sample_and_derivative, prepare_interaction, pool!,
    slice_weights, ChainFirst, ChainLast, HostLoop
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))
include(joinpath(@__DIR__, "..", "helpers", "lieb_liniger.jl"))
include(joinpath(@__DIR__, "..", "helpers", "contact.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_potentials.jl"))
include(joinpath(@__DIR__, "..", "helpers", "pair_reference.jl"))

# Central finite difference helper.
central_diff(f, x, h) = (f(x + h) - f(x - h)) / (2h)

# Exact finite-M ln Z of N=2 bosons in HarmonicTrap(k) + HarmonicInteraction(κ) under
# Primitive, TakahashiImada, or Chin(α) (reusing the exact mode helpers from references.jl).
function exact_pair_lnZ(β, M, d; k = 1.0, κ = 1.0, action = Primitive())
    τ = β / M
    ω_cm = sqrt(k)
    ω_rel = sqrt(k + 2κ)
    if action isa Primitive
        cm = d * mode_lnz(periodic(M), τ, ω_cm)
        z1 = exp(d * mode_lnz(periodic(M), τ, ω_rel))
        z2 = exp(d * mode_lnz(antiperiodic(M), τ, ω_rel))
        return cm + log((z1 + z2) / 2)
    elseif action isa TakahashiImada
        cm = d * mode_lnz(periodic(M), τ, ti_frequency(τ, ω_cm))
        z1 = exp(d * mode_lnz(periodic(M), τ, ti_frequency(τ, ω_rel)))
        z2 = exp(d * mode_lnz(antiperiodic(M), τ, ti_frequency(τ, ω_rel)))
        return cm + log((z1 + z2) / 2)
    else
        α = 9 * last(slice_weights(action, 1)) / 2
        cm = d * chin_mode_lnz(chin_cell_angles(M, true), τ, ω_cm, α)
        z1 = exp(d * chin_mode_lnz(chin_cell_angles(M, true), τ, ω_rel, α))
        z2 = exp(d * chin_mode_lnz(chin_cell_angles(M, false), τ, ω_rel, α))
        return cm + log((z1 + z2) / 2)
    end
end

# A user anisotropic pair potential κ|dr|²/2 that declares a parameter derivative but not that of its vector gradient.
struct AnisotropicWithoutVectorDerivative <: PathIntegralMonteCarlo.AbstractInteraction
    κ::Float64
end
PathIntegralMonteCarlo.is_anisotropic(::AnisotropicWithoutVectorDerivative) = true
PathIntegralMonteCarlo.has_bead_terms(::AnisotropicWithoutVectorDerivative) = true
PathIntegralMonteCarlo.has_vector_gradient(::AnisotropicWithoutVectorDerivative) = true
PathIntegralMonteCarlo.has_parameter_derivative(::AnisotropicWithoutVectorDerivative) = true
PathIntegralMonteCarlo.bead_term_vec(U::AnisotropicWithoutVectorDerivative, dx::Float64, dy::Float64, dz::Float64) = U.κ * (dx^2 + dy^2 + dz^2) / 2
PathIntegralMonteCarlo.pair_value_and_gradient_vec(U::AnisotropicWithoutVectorDerivative, dx::Float64, dy::Float64, dz::Float64) =
    (U.κ * (dx^2 + dy^2 + dz^2) / 2, U.κ * dx, U.κ * dy, U.κ * dz)
PathIntegralMonteCarlo.bead_pair_action(::AnisotropicWithoutVectorDerivative, g, g′, τ) = -τ / 2 * (g + g′)
PathIntegralMonteCarlo.bead_pair_action_derivative(::AnisotropicWithoutVectorDerivative, g, g′, τ) = -(g + g′) / 2

@testset "Error validation" begin
    s_free = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed = 1)
    @test_throws ArgumentError FreeEnergyDerivative(s_free; parameter = Parameter.Interaction)
    @test_throws ArgumentError FreeEnergyDerivative(s_free; parameter = Parameter.Potential)
    @test_throws ArgumentError FreeEnergyDerivative(s_free; parameter = Parameter.ChemicalPotential)

    s_rod0 = System(NoPotential(), ScaledInteraction(HardRodInteraction(0.2), 0.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 1)
    @test_throws ArgumentError FreeEnergyDerivative(s_rod0; parameter = Parameter.Interaction)

    s_contact = System(HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 2.0, ngrid = 40); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 2.0)
    @test_throws ArgumentError ParameterDerivative(s_contact, VirialEnergy(s_contact); parameter = Parameter.Interaction)
    @test_throws ArgumentError ParameterDerivative(s_contact, CentroidVirialEnergy(s_contact); parameter = Parameter.Interaction)
    # Parameter.Potential still works on ContactInteraction with VirialEnergy and CentroidVirialEnergy
    @test ParameterDerivative(s_contact, VirialEnergy(s_contact); parameter = Parameter.Potential) isa ParameterDerivative
    @test ParameterDerivative(s_contact, CentroidVirialEnergy(s_contact); parameter = Parameter.Potential) isa ParameterDerivative

    s_ll = System(HarmonicTrap(1.0), LiebLinigerInteraction(2.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 1), seed = 1, initial_extent = 2.0)
    @test ParameterDerivative(s_ll, VirialEnergy(s_ll); parameter = Parameter.Interaction) isa ParameterDerivative

    s_pair = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 2.0)
    @test_throws ArgumentError ParameterDerivative(s_pair, Density(s_pair); parameter = Parameter.Interaction)

    s_chin = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.2), seed = 1, initial_extent = 2.0)
    @test ParameterDerivative(s_chin, RotationalSuperfluidFraction(s_chin; rmax = 4.0); parameter = Parameter.Interaction) isa ParameterDerivative

    s_aniso = System(HarmonicTrap(1.0), AnisotropicWithoutVectorDerivative(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 3), action = TakahashiImada(), seed = 1, initial_extent = 2.0)
    @test_throws "needs the derivative of the vector pair gradient" FreeEnergyDerivative(s_aniso; parameter = Parameter.Interaction)
end

@testset "Exact finite-M PIMC parameter derivatives" begin
    pulls = Float64[]
    function record_pull(est, exact, label)
        z = (est.mean - exact) / est.error
        @test abs(z) < 4.5
        push!(pulls, z)
        return z
    end

    # 1. Primitive 2D interacting harmonic pair (N=2, M=8, β=1.0, κ=1.5):
    #    ∂F/∂κ, ∂F/∂k, ∂E/∂κ, ∂⟨r²⟩/∂κ, ∂f_exch/∂κ
    let β = 1.0, M = 8, d = 2, κ = 1.5, k = 1.0, ϵ = 1.0e-5
        s = System(HarmonicTrap(k), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim = d), seed = 401, initial_extent = 2.0)
        moves = canonical_moves(s)
        dF_κ = FreeEnergyDerivative(s; parameter = Parameter.Interaction)
        dF_k = FreeEnergyDerivative(s; parameter = Parameter.Potential)
        dE_κ = ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction)
        dr2_κ = ParameterDerivative(s, PairDistance(s; rmax = 6.0); parameter = Parameter.Interaction)
        dex_κ = ParameterDerivative(s, PermutationCycles(s); parameter = Parameter.Interaction)
        obs = (dF_κ, dF_k, dE_κ, dr2_κ, dex_κ)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, obs; steps = 200_000, every = 10)

        ex_dF_κ = -central_diff(kv -> exact_pair_lnZ(β, M, d; k, κ = kv), κ, ϵ) / β
        ex_dF_k = -central_diff(kv -> exact_pair_lnZ(β, M, d; k = kv, κ), k, ϵ) / β
        ex_dE_κ = central_diff(kv -> pair_bosons(β, M, d, 2; κ = kv)[1], κ, ϵ)
        ex_dr2_κ = central_diff(kv -> pair_bosons(β, M, d, 2; κ = kv)[2], κ, ϵ)
        ex_dex_κ = central_diff(kv -> pair_bosons(β, M, d, 2; κ = kv)[3], κ, ϵ)

        record_pull(estimate(dF_κ), ex_dF_κ, "prim dF/dκ")
        record_pull(estimate(dF_k), ex_dF_k, "prim dF/dk")
        record_pull(estimate(dE_κ), ex_dE_κ, "prim dE/dκ")
        record_pull(estimate(dr2_κ), ex_dr2_κ, "prim dr2/dκ")
        record_pull(estimate(dex_κ), ex_dex_κ, "prim dexch/dκ")
    end

    # 2. Takahashi-Imada & Chin coupled-force 2D harmonic pair (N=2, M=8, β=1.0, κ=1.5):
    #    tests force derivatives ∂_θ |F|² and shifted-bead PairDistance derivatives!
    for (act, seed) in ((TakahashiImada(), 402), (Chin(; α = 0.25), 403))
        β, M, d, κ, k, ϵ = 1.0, 8, 2, 1.5, 1.0, 1.0e-5
        s = System(HarmonicTrap(k), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim = d), action = act, seed, initial_extent = 2.0)
        moves = canonical_moves(s)
        dF_κ = FreeEnergyDerivative(s; parameter = Parameter.Interaction)
        dF_k = FreeEnergyDerivative(s; parameter = Parameter.Potential)
        dE_κ = ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction)
        dr2_κ = ParameterDerivative(s, PairDistance(s; rmax = 6.0); parameter = Parameter.Interaction)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (dF_κ, dF_k, dE_κ, dr2_κ); steps = 200_000, every = 10)

        ex_dF_κ = -central_diff(kv -> exact_pair_lnZ(β, M, d; k, κ = kv, action = act), κ, ϵ) / β
        ex_dF_k = -central_diff(kv -> exact_pair_lnZ(β, M, d; k = kv, κ, action = act), k, ϵ) / β
        ex_dE_κ = act isa TakahashiImada ?
            central_diff(kv -> ti_pair_bosons(β, M, d, 2; κ = kv)[1], κ, ϵ) :
            central_diff(kv -> chin_pair_bosons(β, M, d, 2, 9 * last(slice_weights(act, 1)) / 2; κ = kv)[1], κ, ϵ)
        ex_dr2_κ = act isa TakahashiImada ?
            central_diff(kv -> ti_pair_r2(β, M, d; κ = kv, bosons = true), κ, ϵ) :
            central_diff(kv -> chin_pair_r2(β, M, d, 9 * last(slice_weights(act, 1)) / 2; κ = kv, bosons = true), κ, ϵ)

        record_pull(estimate(dF_κ), ex_dF_κ, "$(typeof(act)) dF/dκ")
        record_pull(estimate(dF_k), ex_dF_k, "$(typeof(act)) dF/dk")
        record_pull(estimate(dE_κ), ex_dE_κ, "$(typeof(act)) dE/dκ")
        record_pull(estimate(dr2_κ), ex_dr2_κ, "$(typeof(act)) dr2/dκ")
    end

    # 3. 1D Lieb-Liniger ring (N=2, M=8, β=2.0, L=4.0, g=2.0): exact 1D Tan contact ∂F/∂g and ∂E/∂g
    let β = 2.0, M = 8, L = 4.0, g = 2.0, ϵ = 1.0e-5
        s = System(NoPotential(), LiebLinigerInteraction(g); N = 2, M, β, cell = Box(Periodic(L); dim = 1), seed = 404)
        moves = canonical_moves(s)
        dF_g = FreeEnergyDerivative(s; parameter = Parameter.Interaction)
        dE_g = ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (dF_g, dE_g); steps = 200_000, every = 10)

        ex_dF_g = -central_diff(gv -> log(ring_pair(gv, β, L; λ = 0.5).Z), g, ϵ) / β
        ex_dE_g = central_diff(gv -> ring_pair(gv, β, L; λ = 0.5).energy, g, ϵ)

        record_pull(estimate(dF_g), ex_dF_g, "LL dF/dg (1D Tan contact)")
        record_pull(estimate(dE_g), ex_dE_g, "LL dE/dg")
    end

    # 4. 2D ContactInteraction in a harmonic trap (N=2, M=12, β=1.0, g0=1.2): exact fixed-M
    # 2D radial transfer-matrix check of 2D Tan contact ∂F_M/∂(ln a) using `relative_transfer`.
    let β = 1.0, M = 12, g0 = 1.2, rmax = 2.5, ngrid = 160, ϵ = 2.0e-4
        τ = β / M
        U = ContactInteraction(g0; rmax, ngrid)
        s = System(HarmonicTrap(1.0), U; N = 2, M, β, cell = Box(Periodic(16.0); dim = 2), λ = 0.5, seed = 405, initial_extent = 2.0)
        moves = canonical_moves(s)
        dF_lna = FreeEnergyDerivative(s; parameter = Parameter.Interaction)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (dF_lna,); steps = 200_000, every = 10)

        # Exact fixed-M relative partition function Z_rel^(M)(ln a) = tr(K_0(ln a)^M) + Z_{m ≥ 2 even}^(M)
        lna = -2π / g0
        R_grid, n_r, n_θ = 9.0, 120, 64
        Z_free_bos = 0.5 * (exp(2 * mode_lnz(periodic(M), τ, 1.0)) + exp(2 * mode_lnz(antiperiodic(M), τ, 1.0)))
        Z_higher_even = Z_free_bos - tr(relative_transfer(NoInteraction(), τ; dim = 2, a = 0.0, R = R_grid, n = n_r, ny = n_θ)^M)
        function fixedM_rel_lnZ(la)
            Up = prepare_interaction(ContactInteraction(-2π / la; rmax, ngrid, rtol = 1.0e-10), 2, τ, 0.5)
            K0 = relative_transfer(Up, τ; dim = 2, a = exp(la), R = R_grid, n = n_r, ny = n_θ)
            return log(tr(K0^M) + Z_higher_even)
        end
        ex_dF_lna = -central_diff(fixedM_rel_lnZ, lna, ϵ) / β
        record_pull(estimate(dF_lna), ex_dF_lna, "2D contact fixed-M dF/d(ln a)")
    end

    # 4b. VirialEnergy and CentroidVirialEnergy (full-cycle and windowed) ParameterDerivative
    let β = 1.0, M = 8, d = 2, κ = 1.5, ϵ = 1.0e-5
        for (act, name, seed) in ((Primitive(), "Prim", 412), (TakahashiImada(), "TI", 413), (Chin(; α = 0.0), "Chin", 414))
            s = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(16.0); dim = d), action = act, seed, initial_extent = 2.0)
            moves = canonical_moves(s)
            dEvir_κ = ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction)
            dEvir_k = ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Potential)
            obs = act isa Chin ?
                (dEvir_κ, dEvir_k) :
                (
                    dEvir_κ, dEvir_k,
                    ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Interaction),
                    ParameterDerivative(s, CentroidVirialEnergy(s; window = 3); parameter = Parameter.Potential),
                )
            thermalise!(s, moves; steps = 20_000)
            measure!(s, moves, obs; steps = 150_000, every = 10)

            E_fn(k0, κ0) = -central_diff(b -> exact_pair_lnZ(b, M, d; k = k0, κ = κ0, action = act), β, ϵ)
            ex_dE_κ = central_diff(κ0 -> E_fn(1.0, κ0), κ, ϵ)
            ex_dE_k = central_diff(k0 -> E_fn(k0, κ), 1.0, ϵ)
            record_pull(estimate(obs[1]), ex_dE_κ, "$name Virial dE/dκ")
            record_pull(estimate(obs[2]), ex_dE_k, "$name Virial dE/dk")
            if !(act isa Chin)
                record_pull(estimate(obs[3]), ex_dE_κ, "$name CentroidVirial dE/dκ")
                record_pull(estimate(obs[4]), ex_dE_k, "$name WindowedCentroidVirial dE/dk")
            end
        end
    end

    # 5. GrandCanonical harmonic pair (Parameter.ChemicalPotential): ∂Ω/∂μ = -⟨N⟩, ∂⟨N⟩/∂μ, ∂⟨E⟩/∂μ
    let β = 1.0, M = 8, d = 2, κ = 0.5, μ = 1.0, cap = 6, ϵ = 1.0e-5
        s = System(
            HarmonicTrap(1.0), HarmonicInteraction(κ); N = 2, M, β, cell = Box(Periodic(14.0); dim = d), seed = 406,
            initial_extent = 2.0, ensemble = GrandCanonical(μ; capacity = cap),
        )
        moves = worm_moves(s)
        dΩ_μ = FreeEnergyDerivative(s; parameter = Parameter.ChemicalPotential)
        dN_μ = ParameterDerivative(s, ParticleNumber(s); parameter = Parameter.ChemicalPotential)
        dE_μ = ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.ChemicalPotential)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (dΩ_μ, dN_μ, dE_μ); steps = 200_000, every = 10)

        Z, E = pair_ladder(β, M, d, cap; κ)
        gc0 = grand_canonical_moments(Z, E, β, μ; V = 1.0)
        ex_dΩ_μ = -gc0.N
        ex_dN_μ = central_diff(m -> grand_canonical_moments(Z, E, β, m; V = 1.0).N, μ, ϵ)
        ex_dE_μ = central_diff(m -> grand_canonical_moments(Z, E, β, m; V = 1.0).energy, μ, ϵ)

        record_pull(estimate(dΩ_μ), ex_dΩ_μ, "GC dΩ/dμ")
        record_pull(estimate(dN_μ), ex_dN_μ, "GC dN/dμ")
        record_pull(estimate(dE_μ), ex_dE_μ, "GC dE/dμ")
    end

    # 6. ScaledInteraction thermodynamic-integration derivative ∂F/∂scale
    let β = 1.0, M = 8, d = 2, κ0 = 2.0, α = 0.75, ϵ = 1.0e-5
        s = System(HarmonicTrap(1.0), ScaledInteraction(HarmonicInteraction(κ0), α); N = 2, M, β, cell = Box(Periodic(16.0); dim = d), seed = 407, initial_extent = 2.0)
        moves = canonical_moves(s)
        dF_α = FreeEnergyDerivative(s; parameter = Parameter.Interaction)
        thermalise!(s, moves; steps = 20_000)
        measure!(s, moves, (dF_α,); steps = 150_000, every = 10)

        ex_dF_α = -central_diff(a -> exact_pair_lnZ(β, M, d; k = 1.0, κ = a * κ0), α, ϵ) / β
        record_pull(estimate(dF_α), ex_dF_α, "ScaledInteraction dF/dα")
    end

    @test allunique(pulls)
    @test unbiased(pulls)
    @test calibrated(pulls)
end

@testset "Replicas, pooling, and state_io round-trip" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 410, initial_extent = 2.0)
    moves = canonical_moves(s)
    r_serial = Replicas(s, moves; count = 2, executor = SerialEx())
    r_threaded = Replicas(s, moves; count = 2, executor = ThreadedEx())
    thermalise!(r_serial; steps = 1_000, executor = SerialEx())
    thermalise!(r_threaded; steps = 1_000, executor = ThreadedEx())
    obs_serial = (FreeEnergyDerivative(s), ParameterDerivative(s, ThermodynamicEnergy(s)))
    obs_threaded = (FreeEnergyDerivative(s), ParameterDerivative(s, ThermodynamicEnergy(s)))
    measure!(r_serial, obs_serial; steps = 4_000, every = 10, executor = SerialEx())
    measure!(r_threaded, obs_threaded; steps = 4_000, every = 10, executor = ThreadedEx())
    @test estimate(obs_serial[1]) == estimate(obs_threaded[1])
    @test estimate(obs_serial[2]) == estimate(obs_threaded[2])
    @test replica_error(obs_serial[1]) == replica_error(obs_threaded[1])
    @test sample_count(obs_serial[1]) == sample_count(obs_serial[2]) == 800

    # state_io round-trip
    buf = IOBuffer()
    write_state(buf, s, moves, obs_serial)
    seekstart(buf)
    obs_in = (FreeEnergyDerivative(s), ParameterDerivative(s, ThermodynamicEnergy(s)))
    read_observables!(buf, obs_in)
    @test estimate(obs_in[1]) == estimate(obs_serial[1])
    @test estimate(obs_in[2]) == estimate(obs_serial[2])
end

@testset "Chains and KernelEx(HostLoop())" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 420, initial_extent = 2.0)
    moves = canonical_moves(s)
    ex_first = KernelEx(HostLoop(); layout = ChainFirst())
    ex_last = KernelEx(HostLoop(); layout = ChainLast())
    r_first = Replicas(s, moves; count = 4, executor = ex_first)
    r_last = Replicas(s, moves; count = 4, executor = ex_last)
    thermalise!(r_first; steps = 2_000, executor = ex_first)
    thermalise!(r_last; steps = 2_000, executor = ex_last)
    obs_first = (
        FreeEnergyDerivative(s; parameter = Parameter.Interaction),
        ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction),
        ParameterDerivative(s, CentroidVirialEnergy(s; window = 3); parameter = Parameter.Potential),
    )
    obs_last = (
        FreeEnergyDerivative(s; parameter = Parameter.Interaction),
        ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction),
        ParameterDerivative(s, CentroidVirialEnergy(s; window = 3); parameter = Parameter.Potential),
    )
    measure!(r_first, obs_first; steps = 8_000, every = 10, executor = ex_first)
    measure!(r_last, obs_last; steps = 8_000, every = 10, executor = ex_last)
    for i in 1:3
        @test isapprox(estimate(obs_first[i]).mean, estimate(obs_last[i]).mean; rtol = 1.0e-12)
        @test isapprox(estimate(obs_first[i]).error, estimate(obs_last[i]).error; rtol = 1.0e-12)
        @test sample_count(obs_first[i]) == sample_count(obs_last[i]) == 3_200
    end
end

struct CustomScalarRadius
    acc::PathIntegralMonteCarlo.BinningAccumulator{Vector{Float64}, Vector{Int}}
end
CustomScalarRadius() = CustomScalarRadius(PathIntegralMonteCarlo.BinningAccumulator())
PathIntegralMonteCarlo.has_observable_derivative(::CustomScalarRadius) = true
function PathIntegralMonteCarlo.observable_sample_and_derivative(::CustomScalarRadius, s::System, ::Parameter.T)
    r = positions(s)
    return (sum(abs2, r) / length(r), 1.0, 0.0, 0.0)
end

@testset "Accumulator-free ParameterDerivative targets, aliasing, validation, IO and custom observables" begin
    # 1. Simultaneous measurement of an observable and ParameterDerivative(s, obs) without aliasing
    s_a = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 430, initial_extent = 2.0)
    moves_a = canonical_moves(s_a)
    E_cv = CentroidVirialEnergy(s_a; window = 3)
    dE_cv = ParameterDerivative(s_a, E_cv; parameter = Parameter.Potential)
    pd_obs = PairDistance(s_a; nbins = 200, rmax = 6.0)
    dpd = ParameterDerivative(s_a, pd_obs; parameter = Parameter.Interaction)
    cyc_obs = PermutationCycles(s_a)
    dcyc = ParameterDerivative(s_a, cyc_obs; parameter = Parameter.Interaction)
    thermalise!(s_a, moves_a; steps = 500)
    measure!(s_a, moves_a, (E_cv, dE_cv, pd_obs, dpd, cyc_obs, dcyc); steps = 2_000, every = 10)

    # Compare against separate runs (identical seed & moves) to verify zero aliasing.
    s_b = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 430, initial_extent = 2.0)
    moves_b = canonical_moves(s_b)
    E_cv_ref = CentroidVirialEnergy(s_b; window = 3)
    pd_ref = PairDistance(s_b; nbins = 200, rmax = 6.0)
    cyc_ref = PermutationCycles(s_b)
    thermalise!(s_b, moves_b; steps = 500)
    measure!(s_b, moves_b, (E_cv_ref, pd_ref, cyc_ref); steps = 2_000, every = 10)
    @test estimate(E_cv) == estimate(E_cv_ref)
    @test estimate(pd_obs) == estimate(pd_ref)
    @test estimate(cyc_obs) == estimate(cyc_ref)

    # 2. Checkpoint size is compact (only the 4-channel HistogramAccumulator, no inner histograms)
    buf_th = IOBuffer()
    write_state(buf_th, (ParameterDerivative(s_a, ThermodynamicEnergy(s_a); parameter = Parameter.Interaction),))
    buf_pd = IOBuffer()
    write_state(buf_pd, (dpd,))
    buf_cv = IOBuffer()
    write_state(buf_cv, (dE_cv,))
    @test length(take!(buf_th)) == length(take!(buf_pd)) == length(take!(buf_cv))

    # 3. WindingSuperfluidFraction, PairDistance, CentroidVirialEnergy through save_state / load_state! / pool_state! / KernelEx(HostLoop())
    s_per = System(NoPotential(), LiebLinigerInteraction(1.5); N = 2, M = 6, β = 1.5, cell = Box(Periodic(4.0); dim = 1), seed = 431)
    moves_per = canonical_moves(s_per)
    wsf_obs = WindingSuperfluidFraction(s_per, Cells(8))
    dwsf = ParameterDerivative(s_per, wsf_obs; parameter = Parameter.Interaction)
    dwn = ParameterDerivative(s_per, WindingNumber(s_per; wmax = 12); parameter = Parameter.Interaction)
    dpd_per = ParameterDerivative(s_per, PairDistance(s_per; nbins = 100, rmax = 2.0); parameter = Parameter.Interaction)
    thermalise!(s_per, moves_per; steps = 500)
    measure!(s_per, moves_per, (wsf_obs, dwsf, dwn, dpd_per); steps = 2_000, every = 10)
    mktempdir() do dir
        path = joinpath(dir, "pd_state.bin")
        save_state(path, s_per, moves_per, (dwsf, dwn, dpd_per))
        dwsf_in = ParameterDerivative(s_per, WindingSuperfluidFraction(s_per); parameter = Parameter.Interaction)
        dwn_in = ParameterDerivative(s_per, WindingNumber(s_per; wmax = 2); parameter = Parameter.Interaction)
        dpd_in = ParameterDerivative(s_per, PairDistance(s_per; nbins = 10, rmax = 2.0); parameter = Parameter.Interaction)
        open(io -> read_observables!(io, (dwsf_in, dwn_in, dpd_in)), path, "r")
        @test estimate(dwsf_in) == estimate(dwsf)
        @test estimate(dwn_in) == estimate(dwn)
        @test estimate(dpd_in) == estimate(dpd_per)

        dwsf_pool = ParameterDerivative(s_per, WindingSuperfluidFraction(s_per); parameter = Parameter.Interaction)
        dwn_pool = ParameterDerivative(s_per, WindingNumber(s_per); parameter = Parameter.Interaction)
        dpd_pool = ParameterDerivative(s_per, PairDistance(s_per); parameter = Parameter.Interaction)
        pool_state!((dwsf_pool, dwn_pool, dpd_pool), path)
        @test estimate(dwsf_pool) == estimate(dwsf)
        @test estimate(dwn_pool) == estimate(dwn)
        @test estimate(dpd_pool) == estimate(dpd_per)
    end

    ex = KernelEx(HostLoop(); layout = ChainFirst())
    r_per = Replicas(s_per, moves_per; count = 2, executor = ex)
    thermalise!(r_per; steps = 500, executor = ex)
    obs_per = (
        ParameterDerivative(s_per, WindingSuperfluidFraction(s_per, Cells(8)); parameter = Parameter.Interaction),
        ParameterDerivative(s_per, PairDistance(s_per; nbins = 100, rmax = 2.0); parameter = Parameter.Interaction),
    )
    measure!(r_per, obs_per; steps = 2_000, every = 10, executor = ex)
    @test sample_count(obs_per[1]) == sample_count(obs_per[2]) == 400
    @test isfinite(estimate(obs_per[1]).mean) && isfinite(estimate(obs_per[2]).mean)

    # 4. check_observable catches mismatched systems at measure! time and pool! rejects mismatched targets
    s_trap_1d = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 1), seed = 432, initial_extent = 2.0)
    s_trap_n1 = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 1, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 433, initial_extent = 2.0)
    s_trap_m6 = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 434, initial_extent = 2.0)
    s_free_2d = System(NoPotential(), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 436)
    @test_throws ArgumentError measure!(s_free_2d, canonical_moves(s_free_2d), (ParameterDerivative(s_a, VirialEnergy(s_a); parameter = Parameter.Interaction),); steps = 10)
    @test_throws ArgumentError measure!(s_a, moves_a, (ParameterDerivative(s_free_2d, WindingSuperfluidFraction(s_free_2d); parameter = Parameter.Interaction),); steps = 10)
    @test_throws ArgumentError measure!(s_trap_m6, canonical_moves(s_trap_m6), (dE_cv,); steps = 10)
    @test_throws ArgumentError measure!(s_trap_n1, canonical_moves(s_trap_n1), (dpd,); steps = 10)
    @test_throws ArgumentError measure!(s_trap_1d, canonical_moves(s_trap_1d), (ParameterDerivative(s_a, RotationalSuperfluidFraction(s_a; rmax = 4.0); parameter = Parameter.Potential),); steps = 10)

    @test_throws ArgumentError pool!(
        ParameterDerivative(s_a, ThermodynamicEnergy(s_a); parameter = Parameter.Interaction),
        ParameterDerivative(s_a, ThermodynamicEnergy(s_a); parameter = Parameter.Potential),
    )
    @test_throws ArgumentError pool!(
        ParameterDerivative(s_a, ThermodynamicEnergy(s_a); parameter = Parameter.Interaction),
        ParameterDerivative(s_a, VirialEnergy(s_a); parameter = Parameter.Interaction),
    )
    @test_throws ArgumentError pool!(
        ParameterDerivative(s_a, CentroidVirialEnergy(s_a; window = 0); parameter = Parameter.Potential),
        ParameterDerivative(s_a, CentroidVirialEnergy(s_a; window = 3); parameter = Parameter.Potential),
    )

    # 5. Custom user observable via public has_observable_derivative / observable_sample_and_derivative
    s_u = System(HarmonicTrap(1.0), HarmonicInteraction(1.5); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 437, initial_extent = 2.0)
    moves_u = canonical_moves(s_u)
    custom = CustomScalarRadius()
    dcustom = ParameterDerivative(s_u, custom; parameter = Parameter.Interaction)
    thermalise!(s_u, moves_u; steps = 500)
    measure!(s_u, moves_u, (dcustom,); steps = 2_000, every = 10)
    est_u = estimate(dcustom)
    @test isfinite(est_u.mean) && est_u.error > 0
    @test sample_count(dcustom) == 200
    # Custom observable's own accumulator is never serialized by state_io (same byte count as built-in)
    buf_u = IOBuffer()
    write_state(buf_u, (dcustom,))
    bytes_u = take!(buf_u)
    dcustom_in = ParameterDerivative(s_u, CustomScalarRadius(); parameter = Parameter.Interaction)
    read_observables!(IOBuffer(bytes_u), (dcustom_in,))
    @test estimate(dcustom_in) == est_u
end
