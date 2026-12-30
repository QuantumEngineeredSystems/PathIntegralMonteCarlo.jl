# Self-contained tests for TimeSeries streaming to caller IO, single-state Ferrenberg-Swendsen
# reweighting (μ, β, θ), and multi-state MBAR across Tempering ladders (ADR 0166, derivations §42).
# Public API only.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: HostLoop, log_weight_ratio, pool!, series_value
using Random: Xoshiro
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

@testset "TimeSeries IO round-trip and contracts" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 601, initial_extent = 1.5)
    s_alt = System(HarmonicTrap(1.2), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.1, cell = Box(Periodic(16.0); dim = 2), seed = 602, initial_extent = 1.5)
    s_no_int = System(HarmonicTrap(1.0), NoInteraction(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 603, initial_extent = 1.5)
    moves = canonical_moves(s)
    thermalise!(s, moves; steps = 200)

    # Round-trip with observables, obs => target, custom callable, and vector targets.
    buf = IOBuffer()
    e_ref = ThermodynamicEnergy(s)
    v_ref = VirialEnergy(s)
    cv_ref = CentroidVirialEnergy(s)
    ts = TimeSeries(
        buf,
        (
            e_ref,
            v_ref,
            cv_ref,
            ParticleNumber(s),
            PairDistance(s; rmax = 4.0),
            PermutationCycles(s),
            ThermodynamicEnergy(s_alt) => s_alt,
            sys -> sum(abs2, positions(sys)) / nslices(sys),
        );
        targets = [s, s_alt],
    )
    measure!(s, moves, (e_ref, v_ref, cv_ref, ts); steps = 200, every = 10)
    @test sample_count(ts) == 20
    data = read_series(seekstart(buf))
    @test size(data.observables) == (8, 20)
    @test size(data.log_weights) == (2, 20)
    @test isapprox(sum(view(data.observables, 1, :)) / 20, estimate(e_ref).mean; rtol = 1.0e-13)
    @test isapprox(sum(view(data.observables, 2, :)) / 20, estimate(v_ref).mean; rtol = 1.0e-13)
    @test isapprox(sum(view(data.observables, 3, :)) / 20, estimate(cv_ref).mean; rtol = 1.0e-13)
    @test all(==(2.0), view(data.observables, 4, :))
    @test all(==(0.0), view(data.log_weights, 1, :))
    @test all(isfinite, view(data.log_weights, 2, :))
    @test isapprox(series_value(e_ref, s), series_value(ThermodynamicEnergy(s), s); rtol = 1.0e-14)

    # NamedTuple channels, heterogeneous Tuple targets, and zero-sample stream.
    buf_empty = IOBuffer()
    ts_empty = TimeSeries(buf_empty, (; E = ThermodynamicEnergy(s)); targets = (s_alt, s_no_int))
    @test sample_count(ts_empty) == 0
    empty_data = read_series(seekstart(buf_empty))
    @test size(empty_data.observables) == (1, 0)
    @test size(empty_data.log_weights) == (2, 0)

    # Targets-only TimeSeries (no observable channels) works and round-trips cleanly.
    buf_tgt = IOBuffer()
    ts_tgt = TimeSeries(buf_tgt, (); targets = (s_alt, s_no_int))
    measure!(s, moves, (ts_tgt,); steps = 50, every = 10)
    tgt_data = read_series(seekstart(buf_tgt))
    @test size(tgt_data.observables) == (0, 5)
    @test size(tgt_data.log_weights) == (2, 5)

    # Malformed / truncated streams, overflow header counts, and invalid constructions throw ArgumentError.
    @test_throws ArgumentError TimeSeries(IOBuffer(), ())
    @test_throws ArgumentError TimeSeries(IOBuffer(), (ThermodynamicEnergy(s),); targets = s_alt)
    @test_throws ArgumentError read_series(IOBuffer(UInt8[1, 2, 3, 4, 5, 6, 7, 8]))
    bad_header = IOBuffer()
    write(bad_header, UInt8[0x50, 0x49, 0x4d, 0x43, 0x54, 0x53, 0x45, 0x52])
    write(bad_header, htol(UInt32(1)))
    write(bad_header, htol(Int64(1) << 61))
    write(bad_header, htol(Int64(0)))
    @test_throws ArgumentError read_series(seekstart(bad_header))
    bytes = take!(copy(buf))
    @test_throws ArgumentError read_series(IOBuffer(bytes[1:(end - 3)]))

    # Incompatible target system is rejected at measure! boundary.
    s_bad_M = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 604)
    ts_bad = TimeSeries(IOBuffer(), (ThermodynamicEnergy(s),); targets = [s_bad_M])
    @test_throws ArgumentError measure!(s, moves, (ts_bad,); steps = 10, every = 5)

    # Replicas, pool!, write_state, and run_checkpointed! refuse TimeSeries at the boundary
    # without mutating sample_count or writing records.
    r = Replicas(s, moves; count = 2)
    @test_throws ArgumentError measure!(r, (ts,); steps = 10, every = 5, executor = SerialEx())
    @test_throws ArgumentError pool!(ts, TimeSeries(IOBuffer(), (ThermodynamicEnergy(s),)))
    @test_throws ArgumentError write_state(IOBuffer(), s, moves, (ts,))
    ts_ckpt = TimeSeries(IOBuffer(), (ThermodynamicEnergy(s),))
    @test_throws ArgumentError run_checkpointed!(
        joinpath(mktempdir(), "ckpt.bin"), s, moves, (ts_ckpt,); total_steps = 20, chunk_steps = 10, every = 5,
    )
    @test sample_count(ts_ckpt) == 0

    # Tempering on KernelEx/CheckerboardEx and TemperingBatch refuse TimeSeries at the boundary.
    t_small = Tempering([s, s_alt], moves; seed = 606)
    thermalise!(t_small; steps = 20, swap_every = 5, executor = SerialEx())
    obs_t = [(TimeSeries(IOBuffer(), (ThermodynamicEnergy(t_small[k]),)),) for k in 1:2]
    @test_throws "TimeSeries" measure!(t_small, obs_t; steps = 10, swap_every = 5, every = 5, executor = KernelEx(HostLoop()))
    @test_throws "TimeSeries" measure!(t_small, obs_t; steps = 10, swap_every = 5, every = 5, executor = CheckerboardEx(HostLoop(); ncells = 4))
    @test_throws "TimeSeries" run_checkpointed!(
        joinpath(mktempdir(), "ckpt_t.bin"), t_small, obs_t; total_steps = 20, chunk_steps = 10, swap_every = 5, every = 5, executor = SerialEx(),
    )
    @test all(k -> sample_count(obs_t[k][1]) == 0, 1:2)
    tb = TemperingBatch(s, moves, [1.0, 1.1]; ladders = 1)
    thermalise!(tb; steps = 20, swap_every = 5, executor = KernelEx(HostLoop()))
    @test_throws "TimeSeries" measure!(tb, obs_t; steps = 10, swap_every = 5, every = 5, executor = KernelEx(HostLoop()))
    @test_throws "TimeSeries" run_checkpointed!(
        joinpath(mktempdir(), "ckpt_tb.bin"), tb, obs_t; total_steps = 20, chunk_steps = 10, swap_every = 5, every = 5, executor = KernelEx(HostLoop()),
    )

    # Unsupported built-in observables and ratio estimators with fluctuating denominators are
    # refused at the boundary with ArgumentError (never biased ⟨A/B⟩ or MethodError in observe!).
    @test_throws ArgumentError TimeSeries(IOBuffer(), (Density(s; nbins = 8),))
    @test_throws ArgumentError TimeSeries(IOBuffer(), (RotationalSuperfluidFraction(s; rmax = 4.0),))
    @test_throws ArgumentError TimeSeries(IOBuffer(), (RotationalSuperfluidFraction(s; rmax = 4.0) => s,))
    @test_throws ArgumentError TimeSeries(IOBuffer(), (() -> 1.0,))
    s_gc = System(NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), ensemble = GrandCanonical(0.2; capacity = 6), seed = 605)
    m_gc = worm_moves(s_gc)
    for bad_ratio in (PairDistance(s_gc; rmax = 2.0), PermutationCycles(s_gc), WindingSuperfluidFraction(s_gc))
        @test_throws ArgumentError TimeSeries(IOBuffer(), (bad_ratio,))
    end
    # Canonical ratio observables passed into a GrandCanonical measure! are also refused.
    s_can_box = System(NoPotential(); N = 2, M = 6, β = 1.0, cell = Box(Periodic(6.0); dim = 2), seed = 607)
    for can_ratio in (PairDistance(s_can_box; rmax = 2.0), PermutationCycles(s_can_box), WindingSuperfluidFraction(s_can_box))
        ts_ratio = TimeSeries(IOBuffer(), (can_ratio,))
        @test_throws ArgumentError measure!(s_gc, m_gc, (ts_ratio,); steps = 10, every = 5)
    end
end

@testset "reweight contracts, zero-shift identity, and edge cases" begin
    rng = Xoshiro(610)
    x = randn(rng, 256) .+ 3.0
    lw0 = zeros(256)
    acc = PathIntegralMonteCarlo.BinningAccumulator()
    foreach(v -> push!(acc, v), x)
    est_acc = estimate(acc)
    est_rw = reweight(x, lw0)
    @test isapprox(est_rw.mean, est_acc.mean; rtol = 1.0e-14)
    @test isapprox(est_rw.error, est_acc.error; rtol = 1.0e-14)
    @test isapprox(est_rw.effective_samples, est_acc.effective_samples; rtol = 1.0e-12)
    @test isapprox(est_rw.weight_effective_samples, 256.0; rtol = 1.0e-14)
    @test est_rw.log_Z_ratio == 0.0
    @test est_rw.log_Z_error == 0.0

    # Zero-weight (-Inf) samples skip NaN/Inf observable values cleanly.
    x_sing = [1.0, NaN, 3.0, Inf, 5.0]
    lw_sing = [0.0, -Inf, 0.0, -Inf, 0.0]
    est_sing = reweight(x_sing, lw_sing)
    @test isapprox(est_sing.mean, 3.0; rtol = 1.0e-14)
    @test isapprox(est_sing.weight_effective_samples, 3.0; rtol = 1.0e-14)
    @test isapprox(est_sing.log_Z_ratio, log(3.0 / 5.0); rtol = 1.0e-14)

    # Multi-chain pooled reweight handles global shift and matches concatenated mean.
    x_chains = [x[1:64], x[65:128], x[129:192], x[193:256]]
    lw_full = 0.2 .* (x .- 3.0)
    lw_chains = [lw_full[1:64], lw_full[65:128], lw_full[129:192], lw_full[193:256]]
    est_single = reweight(x, lw_full)
    est_pooled = reweight(x_chains, lw_chains)
    @test isapprox(est_pooled.mean, est_single.mean; rtol = 1.0e-13)
    @test isapprox(est_pooled.weight_effective_samples, est_single.weight_effective_samples; rtol = 1.0e-13)
    @test isapprox(est_pooled.log_Z_ratio, est_single.log_Z_ratio; rtol = 1.0e-13)
    @test est_pooled.chains == 4

    # Invalid inputs throw ArgumentError (including empty Union{}[] without MethodError ambiguity).
    @test_throws ArgumentError reweight(Union{}[], Union{}[])
    @test_throws ArgumentError reweight(Float64[], Float64[])
    @test_throws ArgumentError reweight([1.0], [0.0])
    @test_throws ArgumentError reweight([1.0, 2.0], [0.0])
    @test_throws ArgumentError reweight([1.0, 2.0], [0.0, NaN])
    @test_throws ArgumentError reweight([1.0, 2.0], [0.0, Inf])
    @test_throws ArgumentError reweight([1.0, 2.0], [-Inf, -Inf])
    @test_throws ArgumentError reweight([1.0, NaN], [0.0, 0.0])
end

@testset "exact finite-M reweighting in chemical potential μ" begin
    # Ideal bosons in a 1D harmonic trap (GrandCanonical, capacity = 8, M = 6, β = 1.0).
    M, β, d, cap = 6, 1.0, 1, 8
    L = 16.0
    μ0 = 0.2
    μ1 = 0.45
    μ2 = -0.1
    Z, E_n = pair_ladder(β, M, d, cap; κ = 0.0)
    exact_1 = grand_canonical_moments(Z, E_n, β, μ1; V = L)
    exact_2 = grand_canonical_moments(Z, E_n, β, μ2; V = L)
    log_Xi(μ) = begin
        terms = [β * μ * n + log(Z[n + 1]) for n in 0:cap]
        m = maximum(terms)
        m + log(sum(exp(t - m) for t in terms))
    end
    exact_log_ratio_1 = log_Xi(μ1) - log_Xi(μ0)
    exact_log_ratio_2 = log_Xi(μ2) - log_Xi(μ0)

    s0 = System(HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(L); dim = d), ensemble = GrandCanonical(μ0; capacity = cap), seed = 620, initial_extent = 1.5)
    s1_tgt = System(HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(L); dim = d), ensemble = GrandCanonical(μ1; capacity = cap), seed = 621, initial_extent = 1.5)
    moves0 = worm_moves(s0)
    thermalise!(s0, moves0; steps = 40_000)
    buf = IOBuffer()
    ts = TimeSeries(buf, (ThermodynamicEnergy(s0), ParticleNumber(s0)); targets = [s1_tgt])
    measure!(s0, moves0, (ts,); steps = 250_000, every = 10)
    data = read_series(seekstart(buf))
    E_series = view(data.observables, 1, :)
    N_series = view(data.observables, 2, :)
    lw_1 = view(data.log_weights, 1, :)
    # Verify recorded log_weight_ratio equals exact β (μ1 - μ0) N bit-for-bit up to rounding.
    @test isapprox(lw_1, (β * (μ1 - μ0)) .* N_series; rtol = 1.0e-13, atol = 1.0e-13)

    rw_N1 = reweight(N_series, lw_1)
    rw_E1 = reweight(E_series, lw_1)
    rw_EN1 = reweight(E_series, N_series, lw_1)
    @test agrees(rw_N1, exact_1.N)
    @test agrees(rw_E1, exact_1.energy)
    @test agrees(rw_EN1, exact_1.energy / exact_1.N)
    @test agrees((rw_N1.log_Z_ratio, rw_N1.log_Z_error), exact_log_ratio_1)

    # Post-hoc reweighting to μ2 without having pre-specified s2 as a target.
    lw_2 = (β * (μ2 - μ0)) .* N_series
    rw_N2 = reweight(N_series, lw_2)
    rw_E2 = reweight(E_series, lw_2)
    @test agrees(rw_N2, exact_2.N)
    @test agrees(rw_E2, exact_2.energy)
    @test agrees((rw_N2.log_Z_ratio, rw_N2.log_Z_error), exact_log_ratio_2)

    # Cross-check against an independent PIMC simulation directly at μ1.
    s1_ind = System(HarmonicTrap(1.0); N = 2, M, β, cell = Box(Periodic(L); dim = d), ensemble = GrandCanonical(μ1; capacity = cap), seed = 622, initial_extent = 1.5)
    moves1 = worm_moves(s1_ind)
    thermalise!(s1_ind, moves1; steps = 40_000)
    n1_obs = ParticleNumber(s1_ind)
    e1_obs = ThermodynamicEnergy(s1_ind)
    measure!(s1_ind, moves1, (n1_obs, e1_obs); steps = 150_000, every = 10)
    est_n1 = estimate(n1_obs)
    est_e1 = estimate(e1_obs)
    @test abs(rw_N1.mean - est_n1.mean) < 4 * hypot(rw_N1.error, est_n1.error)
    @test abs(rw_E1.mean - est_e1.mean) < 4 * hypot(rw_E1.error, est_e1.error)
end

@testset "exact finite-M reweighting in inverse temperature β" begin
    # Two interacting bosons in a 2D harmonic trap: reweight from β0 = 0.8 to β1 = 0.95.
    N, M, d, κ = 2, 6, 2, 0.5
    β0, β1 = 0.8, 0.95
    L = 16.0
    exact_E1 = exact_energy_2(β1, M, d; κ, bosons = true)
    exact_r2_1 = exact_pair_r2(β1, M, d; κ, bosons = true)
    Z0, _ = pair_ladder(β0, M, d, N; κ)
    Z1, _ = pair_ladder(β1, M, d, N; κ)
    exact_log_Z_ratio = log(Z1[N + 1] / Z0[N + 1])

    s0 = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M, β = β0, cell = Box(Periodic(L); dim = d), seed = 630, initial_extent = 1.5)
    s1_tgt = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M, β = β1, cell = Box(Periodic(L); dim = d), seed = 631, initial_extent = 1.5)
    moves0 = canonical_moves(s0)
    thermalise!(s0, moves0; steps = 30_000)
    buf = IOBuffer()
    # VirialEnergy for Primitive + HarmonicTrap + HarmonicInteraction is β-independent, while
    # ThermodynamicEnergy => s1_tgt evaluates the β1-dependent thermodynamic estimator directly.
    ts = TimeSeries(
        buf,
        (ThermodynamicEnergy(s1_tgt) => s1_tgt, VirialEnergy(s0), PairDistance(s0; rmax = 6.0));
        targets = [s1_tgt],
    )
    measure!(s0, moves0, (ts,); steps = 250_000, every = 10)
    data = read_series(seekstart(buf))
    lw = view(data.log_weights, 1, :)

    rw_Eth = reweight(view(data.observables, 1, :), lw)
    rw_Evir = reweight(view(data.observables, 2, :), lw)
    rw_r2 = reweight(view(data.observables, 3, :), lw)
    @test agrees(rw_Evir, exact_E1)
    @test agrees(rw_Eth, exact_E1)
    @test agrees(rw_r2, exact_r2_1)
    @test agrees((rw_Evir.log_Z_ratio, rw_Evir.log_Z_error), exact_log_Z_ratio)

    # Cross-check against an independent PIMC simulation directly at β1.
    s1_ind = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M, β = β1, cell = Box(Periodic(L); dim = d), seed = 632, initial_extent = 1.5)
    moves1 = canonical_moves(s1_ind)
    thermalise!(s1_ind, moves1; steps = 30_000)
    v1 = VirialEnergy(s1_ind)
    measure!(s1_ind, moves1, (v1,); steps = 120_000, every = 10)
    est_v1 = estimate(v1)
    @test abs(rw_Evir.mean - est_v1.mean) < 4 * hypot(rw_Evir.error, est_v1.error)
end

@testset "exact finite-M reweighting in potential and interaction parameters θ" begin
    # (a) External potential strength k0 = 1.0 -> k1 = 1.25 for 1 particle in 2D harmonic trap.
    M, β, d = 6, 1.0, 2
    L = 16.0
    k0, k1 = 1.0, 1.25
    ω0, ω1 = sqrt(k0), sqrt(k1)
    τ = β / M
    exact_E_k1 = d * mode_energy(periodic(M), τ, ω1, M)
    exact_r2_k1 = d * mode_x2(periodic(M), τ, ω1, M, 1.0)
    exact_log_Z_k = d * (mode_lnz(periodic(M), τ, ω1) - mode_lnz(periodic(M), τ, ω0))

    sp0 = System(HarmonicTrap(k0); N = 1, M, β, cell = Box(Periodic(L); dim = d), seed = 640, initial_extent = 1.5)
    sp1 = System(HarmonicTrap(k1); N = 1, M, β, cell = Box(Periodic(L); dim = d), seed = 641, initial_extent = 1.5)
    mp0 = canonical_moves(sp0)
    thermalise!(sp0, mp0; steps = 20_000)
    buf_p = IOBuffer()
    ts_p = TimeSeries(
        buf_p,
        (VirialEnergy(sp1) => sp1, s -> sum(abs2, positions(s)) / nslices(s));
        targets = [sp1],
    )
    measure!(sp0, mp0, (ts_p,); steps = 200_000, every = 10)
    dp = read_series(seekstart(buf_p))
    rw_Ek = reweight(view(dp.observables, 1, :), view(dp.log_weights, 1, :))
    rw_r2k = reweight(view(dp.observables, 2, :), view(dp.log_weights, 1, :))
    @test agrees(rw_Ek, exact_E_k1)
    @test agrees(rw_r2k, exact_r2_k1)
    @test agrees((rw_r2k.log_Z_ratio, rw_r2k.log_Z_error), exact_log_Z_k)

    # (b) Pair interaction coupling κ0 = 0.4 -> κ1 = 0.8 for 2 bosons in 2D harmonic trap.
    N, κ0, κ1 = 2, 0.4, 0.8
    exact_E_κ1 = exact_energy_2(β, M, d; κ = κ1, bosons = true)
    exact_r2_κ1 = exact_pair_r2(β, M, d; κ = κ1, bosons = true)
    Z_κ0, _ = pair_ladder(β, M, d, N; κ = κ0)
    Z_κ1, _ = pair_ladder(β, M, d, N; κ = κ1)
    exact_log_Z_κ = log(Z_κ1[N + 1] / Z_κ0[N + 1])

    si0 = System(HarmonicTrap(1.0), HarmonicInteraction(κ0); N, M, β, cell = Box(Periodic(L); dim = d), seed = 642, initial_extent = 1.5)
    si1 = System(HarmonicTrap(1.0), HarmonicInteraction(κ1); N, M, β, cell = Box(Periodic(L); dim = d), seed = 643, initial_extent = 1.5)
    mi0 = canonical_moves(si0)
    thermalise!(si0, mi0; steps = 25_000)
    buf_i = IOBuffer()
    ts_i = TimeSeries(
        buf_i,
        (VirialEnergy(si1) => si1, PairDistance(si0; rmax = 6.0));
        targets = [si1],
    )
    measure!(si0, mi0, (ts_i,); steps = 200_000, every = 10)
    di = read_series(seekstart(buf_i))
    rw_Eκ = reweight(view(di.observables, 1, :), view(di.log_weights, 1, :))
    rw_r2κ = reweight(view(di.observables, 2, :), view(di.log_weights, 1, :))
    @test agrees(rw_Eκ, exact_E_κ1)
    @test agrees(rw_r2κ, exact_r2_κ1)
    @test agrees((rw_r2κ.log_Z_ratio, rw_r2κ.log_Z_error), exact_log_Z_κ)
end

@testset "synthetic IID Gaussian MBAR, +Inf handling, and contracts" begin
    # K = 3 1D Gaussians N(μ_k, σ_k^2) with reduced potential u_k(x) = (x - μ_k)^2 / (2 σ_k^2).
    # Exact partition function Z_k = √(2π) σ_k, so f_k - f_1 = -ln(σ_k / σ_1).
    rng = Xoshiro(650)
    μs = [0.0, 0.8, 1.6]
    σs = [1.0, 1.2, 0.9]
    counts = [1200, 1000, 1400]
    xs = vcat([μs[k] .+ σs[k] .* randn(rng, counts[k]) for k in 1:3]...)
    ntot = length(xs)
    U = [0.5 * ((xs[n] - μs[k]) / σs[k])^2 for k in 1:3, n in 1:ntot]

    res = mbar(U, counts; nblocks = 32)
    @test res isa MBARResult
    @test res.converged
    @test res.max_residual < 1.0e-11
    @test res.free_energies[1] == 0.0
    @test all(==(0.0), [res.free_energy_errors[k, k] for k in 1:3])
    @test all(k -> isapprox(sum(mbar_weights(res, k)), 1.0; atol = 1.0e-13), 1:3)

    # Exact free-energy differences and intermediate target state N(1.1, 1.05^2).
    for k in 2:3
        exact_df = -log(σs[k] / σs[1])
        @test abs(res.free_energies[k] - exact_df) < 4 * res.free_energy_errors[k, 1]
    end
    μ_mid, σ_mid = 1.1, 1.05
    u_mid = [0.5 * ((xs[n] - μ_mid) / σ_mid)^2 for n in 1:ntot]
    w_mid = mbar_weights(res, u_mid)
    @test isapprox(sum(w_mid), 1.0; atol = 1.0e-13)
    @test all(>=(0.0), w_mid)
    est_x = mbar_expectation(res, xs, u_mid)
    @test abs(est_x.mean - μ_mid) < 4 * est_x.error
    @test abs(est_x.free_energy - (-log(σ_mid / σs[1]))) < 4 * est_x.free_energy_error
    # Ratio observable ⟨x^2⟩ / ⟨1⟩ = μ_mid^2 + σ_mid^2.
    est_r = mbar_expectation(res, xs .^ 2, ones(ntot), u_mid)
    @test abs(est_r.mean - (μ_mid^2 + σ_mid^2)) < 4 * est_r.error

    # Reduced potential with +Inf (hard-wall restriction to x > 0 in target state) works cleanly.
    u_pos = [xs[n] > 0.0 ? 0.5 * ((xs[n] - μ_mid) / σ_mid)^2 : Inf for n in 1:ntot]
    x_sing = [xs[n] > 0.0 ? xs[n] : NaN for n in 1:ntot]
    est_pos = mbar_expectation(res, x_sing, u_pos)
    @test isfinite(est_pos.mean) && est_pos.mean > 0.0 && est_pos.error > 0.0

    # Finite target potential that underflows exp(-u) to w == 0.0 must still reject NaN observables.
    u_underflow = copy(u_mid)
    x_nan = copy(xs)
    u_underflow[1] = 10_000.0
    x_nan[1] = NaN
    @test_throws ArgumentError mbar_expectation(res, x_nan, u_underflow)
    @test_throws ArgumentError mbar_expectation(res, xs, x_nan, u_underflow)

    # Large-Δf connected ladder (K = 6, Δf = 800 per rung) must not falsely fail connectivity and
    # must recover exact free-energy differences across the whole ladder.
    K_tall = 6
    n_per = 120
    rng_tall = Xoshiro(651)
    offsets = [800.0 * (k - 1) for k in 1:K_tall]
    μ_tall = [0.6 * (k - 1) for k in 1:K_tall]
    xs_tall = vcat([μ_tall[k] .+ randn(rng_tall, n_per) for k in 1:K_tall]...)
    U_tall = [offsets[k] + 0.5 * (xs_tall[n] - μ_tall[k])^2 for k in 1:K_tall, n in 1:(K_tall * n_per)]
    res_tall = mbar(U_tall, fill(n_per, K_tall); nblocks = 12)
    @test res_tall.converged
    @test res_tall.max_residual < 1.0e-11
    for k in 2:K_tall
        @test abs(res_tall.free_energies[k] - offsets[k]) < 4 * res_tall.free_energy_errors[k, 1]
    end

    # Small max_iterations <= 3 reports finite max_residual and accurate convergence status.
    res_short = mbar(U, counts; nblocks = 8, max_iterations = 2, tol = 1.0e-12)
    @test isfinite(res_short.max_residual)
    @test res_short.max_residual > 1.0e-12
    @test !res_short.converged
    res_loose = mbar(U, counts; nblocks = 8, max_iterations = 2, tol = 0.5)
    @test isfinite(res_loose.max_residual)
    @test res_loose.max_residual <= 0.5
    @test res_loose.converged

    # Disconnected overlap graphs, one-sided support inclusion, jackknife bridge loss, own-state
    # +Inf, numerically disconnected finite potentials, and invalid arguments throw ArgumentError.
    U_disc = [0.0 0.0 Inf Inf; Inf Inf 0.0 0.0]
    @test_throws ArgumentError mbar(U_disc, [2, 2]; nblocks = 2)
    # One-sided overlap: undirected overlap exists (state 2 samples are finite in state 1),
    # but state 1 has no sample finite in state 2, so Φ(f) has no finite minimizer (MLE f_2 = +Inf).
    U_onesided = [0.0 0.0 0.0 0.0; Inf Inf 0.0 0.0]
    @test_throws ArgumentError mbar(U_onesided, [2, 2]; nblocks = 2)
    # Jackknife block removing the sole one-way bridge sample (sample 1 in block 1).
    U_jk_bridge = [
        0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0;
        0.0 Inf Inf Inf 0.0 0.0 0.0 0.0
    ]
    @test_throws ArgumentError mbar(U_jk_bridge, [4, 4]; nblocks = 2)
    # Infinite own-state potential on a sample drawn from state 1.
    U_own_inf = [Inf 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]
    @test_throws ArgumentError mbar(U_own_inf, [2, 2]; nblocks = 2)
    # Finite potentials everywhere with zero Float64 numerical overlap (N(0, 1) vs N(50, 2) + offset 200).
    rng_sep = Xoshiro(652)
    x_sep = vcat(randn(rng_sep, 40), 50.0 .+ 2.0 .* randn(rng_sep, 40))
    U_sep = [
        0.5 * x_sep[n]^2 for n in eachindex(x_sep)
    ]'
    U_num_disc = vcat(U_sep, [200.0 + 0.5 * ((x_sep[n] - 50.0) / 2.0)^2 for n in eachindex(x_sep)]')
    @test_throws ArgumentError mbar(U_num_disc, [40, 40]; nblocks = 4)
    # Strongly connected directed 3-cycle (1 -> 2 -> 3 -> 1) has a unique finite MLE.
    U_cycle = [
        0.0 0.0 0.0 0.0 Inf Inf Inf Inf 0.2 0.2 0.2 0.2;
        0.3 0.3 0.3 0.3 0.0 0.0 0.0 0.0 Inf Inf Inf Inf;
        Inf Inf Inf Inf 0.4 0.4 0.4 0.4 0.0 0.0 0.0 0.0
    ]
    res_cycle = mbar(U_cycle, [4, 4, 4]; nblocks = 2)
    @test res_cycle.converged
    @test res_cycle.max_residual < 1.0e-11
    @test all(isfinite, res_cycle.free_energies)
    # Hard-core overlap with partial +Inf in both directions recovers exact free-energy difference.
    # State 1: Uniform(-1, 2), Z_1 = 3; State 2: Uniform(0, 3), Z_2 = 3 (overlap on (0, 2), f_2 - f_1 = 0).
    rng_hc = Xoshiro(653)
    x_hc = vcat(-1.0 .+ 3.0 .* rand(rng_hc, 800), 3.0 .* rand(rng_hc, 800))
    U_hc = [
        (k == 1 ? (-1.0 <= x_hc[n] <= 2.0 ? 0.0 : Inf) : (0.0 <= x_hc[n] <= 3.0 ? 0.0 : Inf))
            for k in 1:2, n in eachindex(x_hc)
    ]
    res_hc = mbar(U_hc, [800, 800]; nblocks = 16)
    @test res_hc.converged
    @test abs(res_hc.free_energies[2]) < 4 * res_hc.free_energy_errors[2, 1]

    @test_throws ArgumentError mbar(zeros(1, 10), [10])
    @test_throws ArgumentError mbar(zeros(2, 3), [1, 2])
    @test_throws ArgumentError mbar(zeros(2, 4), [2, 3])
    @test_throws ArgumentError mbar([0.0 NaN 0.0 0.0; 0.0 0.0 0.0 0.0], [2, 2]; nblocks = 2)
    @test_throws ArgumentError mbar_weights(res, 0)
    @test_throws ArgumentError mbar_weights(res, 4)
    @test_throws ArgumentError mbar_expectation(res, xs[1:10], 1)
end

@testset "exact finite-M MBAR across a Tempering ladder" begin
    # 4-rung β-tempering ladder of 2 interacting bosons in a 2D harmonic trap plus two unsampled
    # intermediate temperatures β* = 1.0 and β* = 1.5.
    N, M, d, κ = 2, 8, 2, 0.5
    L = 20.0
    βs = [0.5, 0.8, 1.2, 1.8]
    β_mid1, β_mid2 = 1.0, 1.5
    K = length(βs)

    # Exact finite-M free-energy differences Δf_{kj} = -ln(Z_M(β_k) / Z_M(β_j)) and observables.
    Z_rung = [pair_ladder(β, M, d, N; κ)[1][N + 1] for β in βs]
    Z_mid1 = pair_ladder(β_mid1, M, d, N; κ)[1][N + 1]
    Z_mid2 = pair_ladder(β_mid2, M, d, N; κ)[1][N + 1]
    exact_E_mid1 = exact_energy_2(β_mid1, M, d; κ, bosons = true)
    exact_E_mid2 = exact_energy_2(β_mid2, M, d; κ, bosons = true)
    exact_r2_mid1 = exact_pair_r2(β_mid1, M, d; κ, bosons = true)

    build_sys(β, seed) = System(HarmonicTrap(1.0), HarmonicInteraction(κ); N, M, β, cell = Box(Periodic(L); dim = d), seed, initial_extent = 1.5)
    systems = [build_sys(βs[k], 660 + k) for k in 1:K]
    s_mid1 = build_sys(β_mid1, 670)
    s_mid2 = build_sys(β_mid2, 671)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    t = Tempering(systems, moves; seed = 680)

    thermalise!(t; steps = 30_000, swap_every = 20, executor = ThreadedEx())
    all_targets = [t[1], t[2], t[3], t[4], s_mid1, s_mid2]
    bufs = [IOBuffer() for _ in 1:K]
    obs = [
        (
            TimeSeries(
                bufs[k],
                (
                    VirialEnergy(t[k]),
                    PairDistance(t[k]; rmax = 6.0),
                    ThermodynamicEnergy(s_mid1) => s_mid1,
                );
                targets = all_targets,
            ),
        ) for k in 1:K
    ]
    measure!(t, obs; steps = 80_000, swap_every = 20, every = 20, executor = ThreadedEx())

    series = [read_series(seekstart(b)) for b in bufs]
    @test all(k -> size(series[k].observables) == (3, 4_000), 1:K)
    @test all(k -> size(series[k].log_weights) == (K + 2, 4_000), 1:K)

    # Solve MBAR on the K = 4 sampled rungs directly from the log_weight_ratio matrices.
    res = mbar([view(series[k].log_weights, 1:K, :) for k in 1:K]; nblocks = 32)
    @test res.converged
    @test res.max_residual < 1.0e-11
    @test all(>(100.0), res.effective_samples)

    # Check exact finite-M free-energy differences Δf_{k, 1} across the entire ladder.
    for k in 2:K
        exact_df = -log(Z_rung[k] / Z_rung[1])
        @test agrees((res.free_energy_differences[k, 1], res.free_energy_errors[k, 1]), exact_df)
    end

    # Pool observables and target reduced potentials for the two unsampled intermediate temperatures.
    O_vir = vcat((vec(view(series[k].observables, 1, :)) for k in 1:K)...)
    O_r2 = vcat((vec(view(series[k].observables, 2, :)) for k in 1:K)...)
    O_eth_mid1 = vcat((vec(view(series[k].observables, 3, :)) for k in 1:K)...)
    u_mid1 = vcat((-vec(view(series[k].log_weights, K + 1, :)) for k in 1:K)...)
    u_mid2 = vcat((-vec(view(series[k].log_weights, K + 2, :)) for k in 1:K)...)

    # Verify MBAR expectations and free energies at both unsampled intermediate temperatures.
    est_E_mid1 = mbar_expectation(res, O_vir, u_mid1)
    est_Eth_mid1 = mbar_expectation(res, O_eth_mid1, u_mid1)
    est_r2_mid1 = mbar_expectation(res, O_r2, u_mid1)
    est_E_mid2 = mbar_expectation(res, O_vir, u_mid2)

    @test agrees(est_E_mid1, exact_E_mid1)
    @test agrees(est_Eth_mid1, exact_E_mid1)
    @test agrees(est_r2_mid1, exact_r2_mid1)
    @test agrees((est_E_mid1.free_energy, est_E_mid1.free_energy_error), -log(Z_mid1 / Z_rung[1]))
    @test agrees(est_E_mid2, exact_E_mid2)
    @test agrees((est_E_mid2.free_energy, est_E_mid2.free_energy_error), -log(Z_mid2 / Z_rung[1]))

    # Verify SerialEx and ThreadedEx TimeSeries + MBAR are bit-identical on the same ladder.
    run_small(ex) = begin
        syss = [build_sys(βs[k], 690 + k) for k in 1:2]
        tl = Tempering(syss, moves; seed = 695)
        thermalise!(tl; steps = 200, swap_every = 20, executor = ex)
        bs = [IOBuffer() for _ in 1:2]
        os = [(TimeSeries(bs[k], (VirialEnergy(tl[k]),); targets = tl),) for k in 1:2]
        measure!(tl, os; steps = 400, swap_every = 20, every = 10, executor = ex)
        ss = [read_series(seekstart(b)) for b in bs]
        return ss, mbar([s.log_weights for s in ss]; nblocks = 8)
    end
    ss_serial, res_serial = run_small(SerialEx())
    ss_threaded, res_threaded = run_small(ThreadedEx())
    @test ss_serial[1].observables == ss_threaded[1].observables
    @test ss_serial[2].log_weights == ss_threaded[2].log_weights
    @test res_serial.free_energies == res_threaded.free_energies
end
