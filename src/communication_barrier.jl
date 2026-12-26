# The communication barrier of a tempering ladder and the schedule that equalises its rejection
# rates (Syed et al., J. R. Stat. Soc. B 84, 321 (2022), arXiv:1905.02939; docs/derivations.md
# §21). Pure functions of the rejection rates of the K - 1 adjacent pairs, shared by the host
# ladder (`Tempering`) and the batched device ladder (`TemperingBatch`); nothing here knows which
# coordinate of the Hamiltonian the ladder runs along.

# The mean Metropolis rejection probability 1 - E[min(1, e^Δ)] of each pair from the sums of the
# acceptance probabilities and the number of attempts. A pair never attempted has no estimate.
function rejection_from_sums(probability::AbstractVector{Float64}, attempts::AbstractVector{Int})
    r = similar(probability)
    for i in eachindex(r)
        attempts[i] > 0 || throw(ArgumentError("pair $i has had no swap attempt: run more swap rounds"))
        r[i] = 1 - probability[i] / attempts[i]
    end
    return r
end

# Λ̂ = Σ_i r_i, the estimate of the global communication barrier Λ = ∫ λ(x) dx.
barrier(r::AbstractVector{Float64}) = sum(r)

# The cumulative barrier at the rungs: Λ̂(x_1) = 0, Λ̂(x_k) = Σ_{i<k} r_i.
function cumulative_barrier(r::AbstractVector{Float64})
    Λ = zeros(length(r) + 1)
    for i in eachindex(r)
        Λ[i + 1] = Λ[i] + r[i]
    end
    return Λ
end

# The DEO round trip rate for K rungs of rejection rates r (Syed et al., Prop. 2):
# 1 / (2 + 2 Σ_i r_i / (1 - r_i)), exact when the exploration between swaps is perfect, and
# 1 / (2 + 2Λ) as K → ∞.
function predicted_rate(r::AbstractVector{Float64})
    s = 0.0
    for ri in r
        s += ri / (1 - ri)
    end
    return 1 / (2 + 2s)
end

"""
    adapted_ladder(ladder, rejection) -> Vector{Float64}

The ladder `x_1, ..., x_K` moved so that the rejection rates of its adjacent pairs become equal,
given the measured `rejection` rates `r_1, ..., r_{K-1}` of the pairs `(x_i, x_{i+1})`
(docs/derivations.md §21). The cumulative barrier `Λ_k = Σ_{i<k} r_i` is linearly interpolated
through the points `(Λ_k, x_k)`, and the new points are the values `x(kΛ_K/(K - 1))` of the inverse
cumulative barrier at equal steps of it (Syed et al., arXiv:1905.02939, Algorithm 2). The end
points stay and the order of the points is kept, so the map is the same for an increasing and a
decreasing ladder and for every coordinate. A ladder whose rejection rates are all equal is a
fixed point.
"""
function adapted_ladder(ladder::AbstractVector{Float64}, rejection::AbstractVector{Float64})
    K = length(ladder)
    length(rejection) == K - 1 || throw(ArgumentError("need $(K - 1) rejection rates for $K rungs, got $(length(rejection))"))
    all(r -> 0 <= r <= 1, rejection) || throw(ArgumentError("rejection rates must lie in [0, 1]"))
    Λ = cumulative_barrier(rejection)
    new = copy(ladder)
    Λ[end] > 0 || return new
    seg = 1
    for k in 2:(K - 1)
        target = (k - 1) * Λ[end] / (K - 1)
        while seg < K - 1 && Λ[seg + 1] < target
            seg += 1
        end
        # Λ[seg] <= target <= Λ[seg + 1]; a segment of zero rejection holds no target
        # strictly inside it, so the division below is by a positive width.
        width = Λ[seg + 1] - Λ[seg]
        w = width > 0 ? (target - Λ[seg]) / width : 0.0
        new[k] = ladder[seg] + w * (ladder[seg + 1] - ladder[seg])
    end
    return new
end
