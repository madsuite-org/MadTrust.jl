#=
    Projection matrix K_P = [D⁻² Jᵀ; J -Δ_c], with Δ_c = δ_c min(1, diag(JD²Jᵀ))

    K_P is MadCore's augmented KKT matrix with a zero Hessian block. Its diagonal D⁻² is
    written through the fields that MadCore uses for the bound terms, so every KKT system,
    linear solver and refinement iterator of MadCore applies to it unchanged.

    The two wrappers below mirror MadCore's factorize_wrapper! and solve_refine_wrapper!,
    which work only on get_kkt(solver). They should move to MadCore as overloads that take
    the KKT system and the iterator (notes/trust_region.md, §6.2).
=#

"""
    set_projection_diagonal!(solver::TrustSolver; scaling = true)

Write the diagonals of the projection matrix `kkt_proj` at the current iterate `u`. The
Jacobian in `kkt_proj` must be the one at `u`.

With `scaling = true`, the primal diagonal is the affine scaling
`D⁻² = 1/(u - xl)² + 1/(xu - u)²` on the bounded components and 1 on the free ones. With
`scaling = false`, it is the identity (`D = I`), as in the least-squares estimate of the
initial multipliers.

The dual diagonal is `-Δ_c` with `Δ_c = δ_c min(1, (JD²Jᵀ)ᵢᵢ)`, `δ_c = solver.delta_c`: the dual regularization,
relative to the rows of `JD²Jᵀ` that are smaller than 1. A constant `δ_c` dominated the rows
of a degenerate problem whose variables all approach their bounds, where
`(JD²Jᵀ)ᵢᵢ = O(μ²)`: on the dense QP of MadNLPTests with fixed variables and equality
constraints, it fell to 1e-13 against `δ_c = 1e-10`, and the multipliers of these rows were
wrong. Without the min with 1, fewer HS problems were solved in Float32.
"""
function set_projection_diagonal!(solver::TrustSolver{T}; scaling::Bool = true) where {T}
    kkt = solver.kkt_proj
    fill!(kkt.reg, one(T))
    kkt.l_diag .= solver.xl_r .- solver.x_lr # (Xˡ - X)
    kkt.u_diag .= solver.x_ur .- solver.xu_r # (X - Xᵘ)
    if scaling
        # pr_diag = reg - l_lower / l_diag - u_lower / u_diag = 1/(u - xl)² + 1/(xu - u)²
        view(kkt.reg, solver.ind_lb) .= zero(T)
        view(kkt.reg, solver.ind_ub) .= zero(T)
        kkt.l_lower .= one(T) ./ (solver.x_lr .- solver.xl_r)
        kkt.u_lower .= one(T) ./ (solver.xu_r .- solver.x_ur)
    else
        fill!(kkt.l_lower, zero(T))
        fill!(kkt.u_lower, zero(T))
    end
    _set_aug_diagonal!(kkt)
    jac_scaled_row_norms!(kkt.du_diag, kkt, kkt.pr_diag)
    kkt.du_diag .= .-solver.delta_c .* clamp.(kkt.du_diag, eps(T), one(T))
    return
end

# The diagonal (JD²Jᵀ)ᵢᵢ = Σⱼ Jᵢⱼ² / D⁻²ⱼ, with D⁻² = `Dinv2`. A CPU kernel, like jprod! below.
function jac_scaled_row_norms!(buffer::AbstractVector{T}, kkt::SparseKKTSystem, Dinv2::AbstractVector{T}) where {T}
    J = kkt.jac_com # SparseMatrixCSC
    colptr, rows, vals = J.colptr, J.rowval, J.nzval
    fill!(buffer, zero(T))
    for j in eachindex(Dinv2)
        for k in colptr[j]:(colptr[j + 1] - 1)
            buffer[rows[k]] += vals[k]^2 / Dinv2[j]
        end
    end
    return buffer
end

"""
    factorize_projection!(solver::TrustSolver)

Assemble and factorize the projection matrix `kkt_proj`. Return `false` when the linear
solver reports an inertia other than `(n, 0, m)`, which happens when the Jacobian does
not have full row rank.
"""
function factorize_projection!(solver::TrustSolver)
    kkt = solver.kkt_proj
    cnt = solver.cnt
    @trace(solver.logger, "Factorization of the projection matrix started.")
    @timed_region cnt :linear_solver_time begin
        @timed_region cnt :build_kkt_time build_kkt!(kkt)
        cnt.symbolic_cnt += @timed_region cnt :symbolic_time analyze!(kkt.linear_solver)
        @timed_region cnt :factorization_time factorize!(kkt.linear_solver)
    end
    cnt.factorization_cnt += 1
    is_inertia(kkt.linear_solver) || return true
    return is_inertia_correct(kkt, inertia(kkt.linear_solver)...)
end

"""
    solve_projection!(solver::TrustSolver, d::AbstractKKTVector, p::AbstractKKTVector)

Solve `K_P d = p` with the last factorization of `kkt_proj`, with iterative refinement.
Return `true` when the refinement reaches its acceptable tolerance.
"""
function solve_projection!(solver::TrustSolver, d::AbstractKKTVector, p::AbstractKKTVector)
    cnt = solver.cnt
    linear_solver = solver.kkt_proj.linear_solver
    # solve_refine! resets cnt.ir, so backsolves are added after each attempt
    @timed_region cnt :linear_solver_time @timed_region cnt :solve_time begin
        result = solve_refine!(d, solver.iterator_proj, p, solver._w1)
        cnt.backsolve_cnt += cnt.ir
        if !result && improve!(linear_solver)
            result = solve_refine!(d, solver.iterator_proj, p, solver._w1)
            cnt.backsolve_cnt += cnt.ir
        end
    end
    return result
end

"""
    project!(solver::TrustSolver, z, r)

Project `r` onto the null space of `J` in the scaled metric: solve
```
[D⁻²  Jᵀ] [z]   [r]
[J     0] [λ] = [0]
```
so that `z = D²(r - Jᵀλ)` and `J z = 0`. Then apply the residual update `r ← r - Jᵀλ` of
Gould, Hribar & Nocedal (2001), which keeps the conjugate-gradient residuals away from the
range of `Jᵀ` and limits the rounding errors of the projections. Return `true` when the
solve succeeds.
"""
function project!(solver::TrustSolver{T}, z::AbstractVector{T}, r::AbstractVector{T}) where {T}
    p, w = solver.p, solver._w2
    copyto!(primal(p), r)
    fill!(dual(p), zero(T))
    fill!(dual_lb(p), zero(T))
    fill!(dual_ub(p), zero(T))
    is_solved = solve_projection!(solver, w, p)
    copyto!(z, primal(w))
    jtprod!(solver.ws.Jtl, solver.kkt_proj, dual(w))
    r .-= solver.ws.Jtl
    return is_solved
end

# J v, with the Jacobian stored in the KKT system. TODO: add jprod! to MadCore for every KKT
# system, next to jtprod! (notes/trust_region.md, §6.1).
jprod!(y::AbstractVector, kkt::SparseKKTSystem, v::AbstractVector) = mul!(y, kkt.jac_com, v)

# Inner product ⟨a, b⟩ = aᵀ D⁻² b of the scaled norm ‖D⁻¹ ⋅‖ of the trust region. D⁻² is
# the diagonal of the projection matrix.
function scaled_dot(solver::TrustSolver, a::AbstractVector, b::AbstractVector)
    buffer = solver.ws.scaled
    buffer .= solver.kkt_proj.pr_diag .* a
    return dot(buffer, b)
end
scaled_norm(solver::TrustSolver, a::AbstractVector) = sqrt(scaled_dot(solver, a, a))

# ‖D r‖², the size of a residual r in the norm dual to ‖D⁻¹ ⋅‖.
function dual_scaled_norm2(solver::TrustSolver, r::AbstractVector)
    buffer = solver.ws.scaled
    buffer .= r ./ solver.kkt_proj.pr_diag
    return dot(buffer, r)
end
