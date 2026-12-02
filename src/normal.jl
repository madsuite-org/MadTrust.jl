#=
    Normal step: dogleg on the subproblem

        min ‖c + J v‖₂   s.t.   ‖D⁻¹ v‖ ≤ ξ Δ,   v ≥ -(τ/2) (u - xl),   v ≤ (τ/2) (xu - u)

    (Byrd, Hribar & Nocedal, 1999, §3.1). Both points of the dogleg lie in D² range(Jᵀ), so
    the normal step is orthogonal, in the scaled metric, to any tangential step h with
    J h = 0: ‖D⁻¹(v + h)‖² = ‖D⁻¹v‖² + ‖D⁻¹h‖². The bounds take half the fraction to the
    boundary, which leaves room for the tangential step.
=#

"""
    normal_points!(solver::TrustSolver)

Compute the two points of the dogleg, which do not depend on the trust-region radius:
- the Cauchy point `v_C = -α D²Jᵀc`, the minimizer of `‖c + J v‖` along the steepest
  descent direction in the scaled variables, with `α = ‖DJᵀc‖² / ‖JD²Jᵀc‖²`;
- the Newton point `v_N = -D²Jᵀ(JD²Jᵀ)⁻¹c`, the least-norm solution of `J v = -c`, from the
  solve `K_P [v_N; λ] = [0; -c]`.

`J v_C` goes to `ws.Jv_cauchy`, for the truncated Cauchy step of `dogleg!`. When the solve
fails, the Newton point is replaced by the Cauchy point.

The Newton point is also replaced by the Cauchy point when it reduces `‖c + J v‖` less, which
the dogleg excludes in exact arithmetic. Rounding errors cause it when `c` is not in the
range of `J`: then `(JD²Jᵀ + Δ_c)⁻¹c` has a component of the size `‖c‖/Δ_c` along the null
space of `Jᵀ`, which `Jᵀ` cancels only up to `eps ‖c‖/Δ_c`. On the inconsistent constraints
x₁ + x₂ = 1 and x₁ + x₂ = 2, the error (1e-6) exceeded the step to the stationary point of
`‖c‖` (1.7e-7), and the feasibility phase stalled; the Cauchy point reaches it exactly.
"""
function normal_points!(solver::TrustSolver{T}) where {T}
    ws = solver.ws
    kkt = solver.kkt_proj

    jtprod!(ws.v_cauchy, kkt, solver.c)
    ws.v_cauchy ./= kkt.pr_diag # D²Jᵀc
    jprod!(ws.Jv_cauchy, kkt, ws.v_cauchy) # JD²Jᵀc
    num = scaled_dot(solver, ws.v_cauchy, ws.v_cauchy) # ‖DJᵀc‖²
    den = dot(ws.Jv_cauchy, ws.Jv_cauchy)
    alpha = den > zero(T) ? num / den : zero(T)
    ws.v_cauchy .*= -alpha
    ws.Jv_cauchy .*= -alpha

    p, w = solver.p, solver._w2
    fill!(full(p), zero(T))
    dual(p) .= .-solver.c
    if solve_projection!(solver, w, p)
        copyto!(ws.v_newton, primal(w))
        jprod!(ws.c_lin, kkt, ws.v_newton)
        ws.c_lin .+= solver.c
        residual_newton = norm(ws.c_lin)
        ws.c_lin .= solver.c .+ ws.Jv_cauchy
        if residual_newton > norm(ws.c_lin)
            @debug(solver.logger, "The Newton point of the normal step is less accurate than the Cauchy point: using the Cauchy point.")
            copyto!(ws.v_newton, ws.v_cauchy)
        end
    else
        @debug(solver.logger, "The Newton point of the normal step failed: using the Cauchy point.")
        copyto!(ws.v_newton, ws.v_cauchy)
    end
    return
end

"""
    dogleg!(solver::TrustSolver, radius, tau)

Compute the normal step `v` in the scaled radius `radius` from the points of
`normal_points!`, then cut it back to the fraction to the boundary `tau`. When the bounds
cut the dogleg, `v` is whichever of the truncated dogleg step and the truncated Cauchy step
reduces `‖c + J v‖` more, as in NITRO. Return `true` when `v` is the Newton point, which
satisfies the linearized constraints.

The normal step of a trust-region step lies in the radius `ξΔ` with the fraction `τ/2`; the
step of the feasibility phase, which has no tangential component, in `Δ` with `τ`.
"""
function dogleg!(solver::TrustSolver{T}, radius::T, tau::T) where {T}
    ws = solver.ws
    newton = dogleg_in_radius!(solver, radius)
    alpha = max_step_to_bounds(solver, nothing, ws.v, tau, one(T))
    alpha < one(T) || return newton

    # truncated dogleg step α v
    jprod!(ws.c_lin, solver.kkt_proj, ws.v)
    ws.c_lin .= solver.c .+ alpha .* ws.c_lin
    residual_dogleg = norm(ws.c_lin)
    # truncated Cauchy step t v_C, with t ≤ 1 and ‖D⁻¹ t v_C‖ ≤ ξΔ
    norm_cauchy = scaled_norm(solver, ws.v_cauchy)
    t_max = norm_cauchy > radius ? radius / norm_cauchy : one(T)
    t = max_step_to_bounds(solver, nothing, ws.v_cauchy, tau, t_max)
    ws.c_lin .= solver.c .+ t .* ws.Jv_cauchy
    if norm(ws.c_lin) < residual_dogleg
        ws.v .= t .* ws.v_cauchy
    else
        ws.v .*= alpha
    end
    return false
end

# The dogleg step in the radius, without the bounds.
function dogleg_in_radius!(solver::TrustSolver{T}, radius::T) where {T}
    ws = solver.ws
    norm_newton = scaled_norm(solver, ws.v_newton)
    if norm_newton <= radius
        copyto!(ws.v, ws.v_newton)
        return true
    end
    norm_cauchy = scaled_norm(solver, ws.v_cauchy)
    if norm_cauchy >= radius
        ws.v .= (radius / norm_cauchy) .* ws.v_cauchy
        return false
    end
    # v = v_C + t (v_N - v_C), with t ∈ (0, 1) the root of ‖D⁻¹v‖ = radius
    ws.v .= ws.v_newton .- ws.v_cauchy
    a = scaled_dot(solver, ws.v, ws.v)
    b = scaled_dot(solver, ws.v_cauchy, ws.v)
    c = norm_cauchy^2 - radius^2
    t = (-b + sqrt(b^2 - a * c)) / a
    ws.v .= ws.v_cauchy .+ t .* ws.v
    return false
end
