# Exact diagonalisation of N bosons on a ring, H = -λ Σ ∂² + g Σ_{i<j} δ(xᵢ - xⱼ), in the
# plane-wave basis |nⱼ| ≤ nmax, an independent check of the Bethe solver of
# lieb_liniger_bethe.jl at N ≥ 3 and finite coupling. The matrix element of the interaction
# is (g/2L) Σ a†_{p′} a†_{q′} a_q a_p over p + q = p′ + q′. Total momentum P is conserved, and
# the spectrum is symmetric in P, so only P ≥ 0 is diagonalised.
using LinearAlgebra: Symmetric, eigvals

# occupations (sorted lists of momenta) of N bosons with total momentum P
function plane_wave_basis(N, nmax, P)
    out = Vector{Vector{Int}}()
    function extend(current, lowest)
        if length(current) == N
            sum(current) == P && push!(out, copy(current))
            return
        end
        for n in lowest:nmax
            push!(current, n)
            extend(current, n)
            pop!(current)
        end
        return
    end
    extend(Int[], -nmax)
    return out
end

function occupations(b)
    d = Dict{Int, Int}()
    for n in b
        d[n] = get(d, n, 0) + 1
    end
    return d
end

function plane_wave_levels(N, nmax, P, L, g, λ)
    basis = plane_wave_basis(N, nmax, P)
    index = Dict(b => i for (i, b) in enumerate(basis))
    H = zeros(length(basis), length(basis))
    for (i, b) in enumerate(basis)
        H[i, i] += sum(λ * (2π * n / L)^2 for n in b)
        o = occupations(b)
        modes = collect(keys(o))
        for p in modes, q in modes
            amplitude = p == q ? sqrt(o[p] * (o[p] - 1)) : sqrt(o[p] * o[q])
            amplitude == 0 && continue
            rest = copy(o)
            rest[p] -= 1
            rest[q] -= 1
            for p′ in (-nmax):nmax
                q′ = p + q - p′
                abs(q′) <= nmax || continue
                after = copy(rest)
                after[p′] = get(after, p′, 0) + 1
                c1 = sqrt(after[p′])
                after[q′] = get(after, q′, 0) + 1
                c2 = sqrt(after[q′])
                j = index[sort!(reduce(vcat, [fill(k, m) for (k, m) in after if m > 0]))]
                H[j, i] += g / (2L) * amplitude * c1 * c2
            end
        end
    end
    return eigvals(Symmetric(H))
end

"""
    plane_wave_energy(N, β, L, g, nmax; λ = 0.5, Pmax = 4) -> Float64

Canonical energy from the levels of the basis of cutoff `nmax` with |P| ≤ `Pmax`; the states
beyond have a total-momentum energy above λ (2π/L)² Pmax²/N. A contact interaction converges as 1/nmax,
so `plane_wave_extrapolated` combines three cutoffs.
"""
function plane_wave_energy(N, β, L, g, nmax; λ = 0.5, Pmax = 4)
    Es, mult = Float64[], Float64[]
    for P in 0:Pmax
        e = plane_wave_levels(N, nmax, P, L, g, λ)
        append!(Es, e)
        append!(mult, fill(P == 0 ? 1.0 : 2.0, length(e)))
    end
    E0 = minimum(Es)
    w = mult .* exp.(-β .* (Es .- E0))
    return sum(w .* Es) / sum(w)
end

"""
Richardson extrapolation in the cutoff of `plane_wave_energy` at `nmax`, 2 `nmax` and 4 `nmax`, for an error a/n + b/n².
"""
function plane_wave_extrapolated(N, β, L, g, nmax; kwargs...)
    e1, e2, e3 = (plane_wave_energy(N, β, L, g, n * nmax; kwargs...) for n in (1, 2, 4))
    return (4 * (2 * e3 - e2) - (2 * e2 - e1)) / 3
end
