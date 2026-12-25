using PathIntegralMonteCarlo
import PathIntegralMonteCarlo: prepare_interaction, pair_action
L, λ, β, M = 8.0, 0.5, 0.25, 1
for (name, spec) in (("hc2", PairPotentialInteraction(HardCorePotential(0.4); rmax = 1.6, ngrid = 40, nangle = 16, nsquare = 8)), ("contact", ContactInteraction(2.0; rmax = 0.8, ngrid = 24)))
    U = prepare_interaction(spec, 2, β / M, λ)
    # exact: g(r) = e^{u(r,r,0)} / (1 + ∫ (e^u - 1) d²r / L²)
    rs = range(0.0005, 3.5; length = 7000); dr = step(rs)
    f(r) = exp(pair_action(U, r^2, r^2, 0.0, β / M, λ))
    Δ = sum((f(r) - 1) * 2π * r * dr for r in rs)
    norm = 1 + Δ / L^2
    nb, rm = 12, 3.0
    gex = [ (sum(r * f(r) for r in range((q - 1) * rm / nb + 1e-6, q * rm / nb - 1e-6; length = 400)) / sum(r for r in range((q - 1) * rm / nb + 1e-6, q * rm / nb - 1e-6; length = 400))) / norm for q in 1:nb]
    seeds = 1:8
    G = zeros(nb)
    Threads.@threads for sd in seeds
        s = System(NoPotential(), U; dim = 2, N = 2, M, β, L, λ, seed = 50 + sd, cache_pairs = false)
        mv = (Displace(0.8; weight = 10.0),)
        thermalise!(s, mv; steps = 20000)
        g = PairCorrelation(s; nbins = nb, rmax = rm)
        measure!(s, mv, (g,); steps = 10_000_000, every = 5)
        G .+= distribution(g).mean ./ length(seeds)
    end
    println(name, "\n exact ", round.(gex, digits = 4), "\n sim   ", round.(G, digits = 4))
end
