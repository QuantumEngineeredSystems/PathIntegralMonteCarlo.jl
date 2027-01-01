# A harmonic trap k x_d²/2 along the axes d that `axes` names, and nothing along the others: the potential of a strip or
# of a slab with open and periodic axes. No axis at all is free space, on the same type.
using PathIntegralMonteCarlo

struct AxisTrap{D} <: PathIntegralMonteCarlo.AbstractPotential
    k::Float64
    axes::NTuple{D, Bool}
end
function PathIntegralMonteCarlo.potential(V::AxisTrap{D}, x) where {D}
    s = 0.0
    for d in 1:D
        V.axes[d] && (s += 0.5 * V.k * x[d]^2)
    end
    return s
end
function PathIntegralMonteCarlo.potential_and_gradient!(g, V::AxisTrap{D}, x) where {D}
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
function PathIntegralMonteCarlo.virial(V::AxisTrap{D}, x) where {D}
    s = 0.0
    for d in 1:D
        V.axes[d] && (s += V.k * x[d]^2)
    end
    return s
end
PathIntegralMonteCarlo.has_gradient(::AxisTrap) = true
PathIntegralMonteCarlo.has_virial(::AxisTrap) = true
PathIntegralMonteCarlo.is_confining(V::AxisTrap) = all(V.axes)
PathIntegralMonteCarlo.is_confining(V::AxisTrap{D}, d::Integer) where {D} = (1 <= d <= D) ? V.axes[d] : false
PathIntegralMonteCarlo.cloud_size(V::AxisTrap, λ::Float64, β::Float64) =
    sqrt(1.0 / (V.k * β) + sqrt(λ / (2.0 * V.k)))
PathIntegralMonteCarlo.check_dimension(::AxisTrap{D}, dim::Int) where {D} =
    dim == D || throw(ArgumentError("AxisTrap{$D} requires $D dimensions, got $dim"))
