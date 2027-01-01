# A user anisotropic interaction whose strength, and with it the bead terms, the self energy and the forces, depends on
# the time step it is prepared for, as an effective potential does.
struct EffectiveAnisotropic <: PathIntegralMonteCarlo.AbstractInteraction
    κ::Float64
    strength::Float64
end
PathIntegralMonteCarlo.prepare_interaction(U::EffectiveAnisotropic, ::Int, τ::Float64, ::Float64) = EffectiveAnisotropic(U.κ, U.κ * (1 + τ))
PathIntegralMonteCarlo.is_anisotropic(::EffectiveAnisotropic) = true
PathIntegralMonteCarlo.has_bead_terms(::EffectiveAnisotropic) = true
PathIntegralMonteCarlo.interaction_self_energy(U::EffectiveAnisotropic) = U.strength / 4
PathIntegralMonteCarlo.bead_term_vec(U::EffectiveAnisotropic, dx::Float64, dy::Float64, dz::Float64) = U.strength * (dx^2 + 2dy^2 + 3dz^2) / 2
PathIntegralMonteCarlo.bead_pair_action(::EffectiveAnisotropic, g, g′, τ) = -τ / 2 * (g + g′)
PathIntegralMonteCarlo.bead_pair_action_derivative(::EffectiveAnisotropic, g, g′, τ) = -(g + g′) / 2
PathIntegralMonteCarlo.has_vector_gradient(::EffectiveAnisotropic) = true
PathIntegralMonteCarlo.pair_value_and_gradient_vec(U::EffectiveAnisotropic, dx::Float64, dy::Float64, dz::Float64) =
    (U.strength * (dx^2 + 2dy^2 + 3dz^2) / 2, U.strength * dx, 2U.strength * dy, 3U.strength * dz)
