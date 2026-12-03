using Test, MadTrust, NLPModels, LinearAlgebra
using LDLFactorizations
using MUMPS_seq_jll, OpenBLAS32_jll

include("models.jl")

# HS15 and the dense QP of MadNLPTests, without its dependency on MadNLP
module MadNLPTestsInstances
    import NLPModels, Random
    import LinearAlgebra: norm, I, mul!, dot
    const INSTANCES = joinpath(@__DIR__, "..", "..", "MadNLPTests", "src", "Instances")
    include(joinpath(@__DIR__, "hs15.jl")) # MadNLPTests' hs15.jl needs MadNLP
    include(joinpath(INSTANCES, "dummy_qp.jl"))
end

const SOLVERS = (LDLSolver, MumpsSolver)
# :direct is the Interior/Direct hybrid, :cg the trust-region steps alone (Interior/CG)
const ALGORITHMS = (:direct, :cg)

@testset "MadTrust" begin
    @testset "Solver fields match the MadCore getters" begin
        # MadCore generates a getter get_x(solver) for each name x in SOLVER_FIELDS, which
        # reads the field of that name. TrustSolver has all of them except those below,
        # whose getters MadCore never calls: it has no separate bound step (dx_lr, dx_ur),
        # and its δ_c is delta_c, the regularization of the projection matrix.
        missing_ok = (:dx_lr, :dx_ur, :del_c)
        for name in MadTrust.MadCore.SOLVER_FIELDS
            name in missing_ok && continue
            @test hasfield(TrustSolver, name)
        end
    end

    @testset "Unsupported KKT system" begin
        @test_throws "does not support" TrustSolver(
            HS71(); kkt_system = MadTrust.SparseCondensedKKTSystem, linear_solver = LDLSolver,
        )
    end

    @testset "Unknown algorithm" begin
        @test_throws "Unknown algorithm" TrustSolver(HS71(); algorithm = :foo, linear_solver = LDLSolver)
    end

    @testset "Default sparse solver is DummySolver" begin
        @test_throws "No sparse linear solver is selected" TrustSolver(HS71(); print_level = MadTrust.ERROR)
    end

    for linear_solver in SOLVERS
        @testset "$linear_solver" begin
            opts = (; linear_solver, print_level = MadTrust.ERROR)
            # the tests of the trust-region step itself
            cg = (; opts..., algorithm = :cg)

            @testset "Starting point is optimal ($T, $algorithm)" for T in (Float32, Float64), algorithm in ALGORITHMS
                stats = madtrust(QuadEq(T); opts..., algorithm)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test stats.iter == 0
                @test stats.solution ≈ T[1, 1]
                @test stats.objective ≈ T(2)
                # the least-squares multiplier is exact at a KKT point
                @test stats.multipliers ≈ T[-2]
            end

            @testset "madsuite" begin
                stats = madsuite(Val(:madtrust), QuadEq(); opts...)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
            end

            @testset "Initialization (HS71)" begin
                solver = TrustSolver(HS71(); max_iter = 0, cg...)
                stats = MadTrust.solve!(solver)
                @test stats.status == MadTrust.MAXIMUM_ITERATIONS_EXCEEDED
                @test stats.iter == 0
                @test_throws "already solved" MadTrust.solve!(solver)

                x, xl, xu = MadTrust.full(solver.x), MadTrust.full(solver.xl), MadTrust.full(solver.xu)
                @test all(xl .< x .< xu)
                @test solver.mu == solver.opt.mu_init
                @test solver.delta == solver.opt.delta

                # least-squares multipliers: J (g + Jᵀ y) = 0, with g = f - zl + zu
                J = solver.kkt_proj.jac_com
                g = MadTrust.primal(solver.f) .- MadTrust.primal(solver.zl) .+ MadTrust.primal(solver.zu)
                @test !iszero(solver.y)
                @test norm(J * (g .+ J' * solver.y), Inf) <= 1.0e-8 * norm(g, Inf)
            end

            @testset "Projection matrix (HS71)" begin
                solver = TrustSolver(HS71(); max_iter = 0, cg...)
                MadTrust.solve!(solver)
                kkt = solver.kkt_proj
                u, l, h = MadTrust.full(solver.x), MadTrust.full(solver.xl), MadTrust.full(solver.xu)

                # D = I
                MadTrust.set_projection_diagonal!(solver; scaling = false)
                @test all(kkt.pr_diag .== 1)

                # D⁻² = 1/(u - xl)² + 1/(xu - u)² on the bounded components, 1 on the free ones
                MadTrust.set_projection_diagonal!(solver)
                Dinv2 = map(u, l, h) do u_, l_, h_
                    isfinite(l_) || isfinite(h_) || return 1.0
                    (isfinite(l_) ? 1 / (u_ - l_)^2 : 0.0) + (isfinite(h_) ? 1 / (h_ - u_)^2 : 0.0)
                end
                @test kkt.pr_diag ≈ Dinv2
                @test MadTrust.factorize_projection!(solver)

                # Newton point of the normal step: K_P [v; λ] = [0; -c] gives J v = -c and
                # D⁻² v + Jᵀ λ = 0, the least-norm solution in the scaled norm ‖D⁻¹ v‖.
                p, d = solver.p, solver.d
                fill!(MadTrust.full(p), 0.0)
                MadTrust.dual(p) .= .-solver.c
                @test MadTrust.solve_projection!(solver, d, p)
                J = kkt.jac_com
                v, λ = MadTrust.primal(d), MadTrust.dual(d)
                @test J * v ≈ -solver.c
                @test norm(Dinv2 .* v .+ J' * λ, Inf) <= 1.0e-8 * norm(J' * λ, Inf)
            end

            @testset "Byrd–Omojokun step ($name, Δ = $delta)" for name in ("HS39", "HS40"), delta in (1.0, 0.05)
                solver = TrustSolver(hs_equality(name); cg...)
                MadTrust.initialize!(solver)
                solver.delta = delta
                MadTrust.prepare_step!(solver)
                g = solver.ws.g
                @test g == MadTrust.primal(solver.f) # no bound: ∇φ_μ = ∇f
                MadTrust.compute_step!(solver, g)
                ws, J, c = solver.ws, solver.kkt_proj.jac_com, solver.c
                d = MadTrust.primal(solver.d)
                # the normal step lies in the radius ξΔ and decreases ‖c + J v‖
                @test norm(ws.v) <= solver.opt.xi * delta * (1 + 1.0e-12)
                @test norm(c .+ J * ws.v) < norm(c)
                # the tangential step stays in the null space of J and decreases the model
                @test norm(J * ws.h) <= 1.0e-8 * norm(ws.h)
                @test dot(g .+ ws.Hv, ws.h) + dot(ws.h, ws.Hh) / 2 < 0
                # the step lies in the trust region
                @test d ≈ ws.v .+ ws.h
                @test norm(d) <= delta * (1 + 1.0e-8)
            end

            @testset "Interior step (HS71, Δ = $delta)" for delta in (10.0, 1.0, 0.05)
                solver = TrustSolver(HS71(); cg...)
                MadTrust.initialize!(solver)
                solver.delta = delta
                MadTrust.prepare_step!(solver)
                g = solver.ws.g
                u, l, h = MadTrust.full(solver.x), MadTrust.full(solver.xl), MadTrust.full(solver.xu)
                lb, ub = solver.ind_lb, solver.ind_ub
                # ∇φ_μ = ∇f - μ/(u - xl) + μ/(xu - u)
                g_mu = copy(MadTrust.primal(solver.f))
                g_mu[lb] .-= solver.mu ./ (u[lb] .- l[lb])
                g_mu[ub] .+= solver.mu ./ (h[ub] .- u[ub])
                @test g ≈ g_mu
                MadTrust.compute_step!(solver, g)
                ws, J, c, tau = solver.ws, solver.kkt_proj.jac_com, solver.c, solver.tau
                d = MadTrust.primal(solver.d)
                Dinv2 = solver.kkt_proj.pr_diag
                # fraction to the boundary: τ/2 for the normal step, τ for the whole step
                @test all(ws.v[lb] .>= -(tau / 2) .* (u[lb] .- l[lb]) .* (1 + 1.0e-12))
                @test all(ws.v[ub] .<= (tau / 2) .* (h[ub] .- u[ub]) .* (1 + 1.0e-12))
                @test all(d[lb] .>= -tau .* (u[lb] .- l[lb]) .* (1 + 1.0e-12))
                @test all(d[ub] .<= tau .* (h[ub] .- u[ub]) .* (1 + 1.0e-12))
                @test norm(c .+ J * ws.v) < norm(c)
                @test norm(J * ws.h) <= 1.0e-8 * max(norm(ws.h), norm(c))
                # the trust region in the scaled norm ‖D⁻¹d‖
                @test sqrt(dot(d, Dinv2 .* d)) <= delta * (1 + 1.0e-8)
                @test solver.norm_d ≈ sqrt(dot(d, Dinv2 .* d))
            end

            @testset "Bound multipliers (HS71)" begin
                solver = TrustSolver(HS71(); max_iter = 3, cg...)
                MadTrust.solve!(solver)
                u, l, h = MadTrust.full(solver.x), MadTrust.full(solver.xl), MadTrust.full(solver.xu)
                zl, zu = MadTrust.full(solver.zl), MadTrust.full(solver.zu)
                f, mu, kappa = MadTrust.primal(solver.f), solver.mu, solver.opt.kappa_sigma
                jacl = solver.kkt_proj.jac_com' * solver.y
                # positive, and within a factor κ_Σ of μ / (u - xl)
                @test all(solver.zl_r .> 0) && all(solver.zu_r .> 0)
                lb, ub = solver.ind_lb, solver.ind_ub
                @test all(mu ./ (kappa .* (u[lb] .- l[lb])) .* (1 - 1.0e-12) .<= zl[lb] .<= kappa .* mu ./ (u[lb] .- l[lb]) .* (1 + 1.0e-12))
                @test all(mu ./ (kappa .* (h[ub] .- u[ub])) .* (1 - 1.0e-12) .<= zu[ub] .<= kappa .* mu ./ (h[ub] .- u[ub]) .* (1 + 1.0e-12))
                # dual feasibility on the components where the safeguard is inactive
                res = f .- zl .+ zu .+ jacl
                inactive = [
                    i for i in union(lb, ub) if
                        (!(i in lb) || mu / (kappa * (u[i] - l[i])) < zl[i] < kappa * mu / (u[i] - l[i])) &&
                        (!(i in ub) || mu / (kappa * (h[i] - u[i])) < zu[i] < kappa * mu / (h[i] - u[i]))
                ]
                @test !isempty(inactive)
                @test norm(res[inactive], Inf) <= 1.0e-10 * max(1, norm(f, Inf))
            end

            @testset "$name ($algorithm)" for name in sort(collect(keys(HS_EQUALITY))), algorithm in ALGORITHMS
                stats = madtrust(hs_equality(name); opts..., algorithm)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test stats.objective ≈ hs_optimal_value(name) atol = 1.0e-6
                @test stats.iter <= 25
            end

            # In Float32, tol = 1e-3 bounds ‖c‖∞, and the objective is accurate to |yᵀc|: the
            # primal-dual steps stop on HS7 at ‖c‖∞ = 5e-4, with |yᵀc| = 1.5e-4.
            @testset "$name (Float32, $algorithm)" for name in ("HS6", "HS7", "HS26", "HS28", "HS39", "HS40"), algorithm in ALGORITHMS
                stats = madtrust(hs_equality(name, Float32); opts..., algorithm)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test stats.objective ≈ hs_optimal_value(name) atol = 1.0e-3
            end

            @testset "$name ($algorithm)" for name in sort(collect(keys(HS_BOUNDS))), algorithm in ALGORITHMS
                stats = madtrust(hs_bounds(name); opts..., algorithm)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                fstar = hs_bounds_optimal_value(name)
                @test stats.objective ≈ fstar atol = 1.0e-6 * max(1, abs(fstar))
                @test stats.iter <= 50
            end

            # In Float32, tol = 1e-3: the objective is accurate to the complementarity. With
            # LDLFactorizations, HS100 needs a larger dual regularization of the projection
            # matrix from iteration 6 on (factorize_at_iterate!).
            @testset "$name (Float32, $algorithm)" for name in sort(collect(keys(HS_BOUNDS))), algorithm in ALGORITHMS
                stats = madtrust(hs_bounds(name, Float32); opts..., algorithm)
                fstar = hs_bounds_optimal_value(name)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test stats.objective ≈ fstar atol = 2.0e-3 * max(1, abs(fstar))
            end

            @testset "Robustness: $name ($T, $algorithm)" for name in sort(collect(keys(ROBUSTNESS))), T in (Float32, Float64), algorithm in ALGORITHMS
                expected = robustness_expected(name)
                stats = madtrust(robustness(name, T); max_iter = 300, opts..., algorithm)
                if expected === :infeasible
                    @test stats.status == MadTrust.INFEASIBLE_PROBLEM_DETECTED
                elseif expected === :diverging
                    @test stats.status == MadTrust.DIVERGING_ITERATES
                elseif name == "eigmina" && T == Float32 && algorithm === :direct
                    # At μ = 0.1, the primal-dual steps take x₁₀₁ to 5e-7 from its bound 1, where
                    # Float32 cannot resolve the gaps any more. MadNLP fails in the same way
                    # (SEARCH_DIRECTION_BECOMES_TOO_SMALL), and Interior/CG solves it.
                    @test_broken stats.status == MadTrust.SOLVE_SUCCEEDED
                else
                    @test stats.status == MadTrust.SOLVE_SUCCEEDED
                    atol = T == Float32 ? 2.0e-3 : 1.0e-6
                    @test stats.objective ≈ expected atol = atol * max(1, abs(expected))
                end
            end

            @testset "Feasibility phase (x₁² + x₂² ≤ -1, $algorithm)" for algorithm in ALGORITHMS
                solver = TrustSolver(robustness("infeasible_inequality"); max_iter = 300, opts..., algorithm)
                stats = MadTrust.solve!(solver)
                @test stats.status == MadTrust.INFEASIBLE_PROBLEM_DETECTED
                # the phase started, and ended at a stationary point of ‖c‖: x = 0
                @test solver.feasibility
                @test norm(stats.solution, Inf) <= 1.0e-4
                @test MadTrust.infeasibility_stationarity(solver) <= solver.opt.tol
            end

            @testset "Dual regularization of the projection matrix (redundant)" begin
                # J has two equal rows: K_P is nonsingular thanks to Δ_c, whatever its size
                solver = TrustSolver(robustness("redundant"); cg...)
                stats = MadTrust.solve!(solver)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test solver.delta_c >= solver.opt.default_dual_regularization
                y = stats.multipliers
                @test y[1] ≈ y[2] rtol = 1.0e-6 # the least-squares multipliers split the load
            end

            @testset "MadNLPTests instances ($T, $algorithm)" for T in (Float32, Float64), algorithm in ALGORITHMS
                # in Float32, the complementarity is 1e-3 on each of the bounds
                atol = T == Float32 ? 1.0e-2 : 1.0e-6
                stats = madtrust(MadNLPTestsInstances.HS15Model(; T); opts..., algorithm)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test stats.objective ≈ 306.5 rtol = atol
                stats = madtrust(MadNLPTestsInstances.HS15Model(; T, x0 = T[1, 1]); opts..., algorithm)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test stats.objective ≈ 306.5 rtol = atol
                # convex QPs, with their optimal value from MadNLP
                for (n, m, fixed, eq, fstar) in (
                        (10, 5, Int[], Int[], -3.90192818e-4),
                        (100, 10, Int[], Int[], -1.09504142e-1),
                        (20, 10, [1, 2], [3, 4, 5], 119.230201),
                    )
                    qp = MadNLPTestsInstances.DenseDummyQP(
                        zeros(T, n); m, fixed_variables = fixed, equality_cons = eq,
                    )
                    solver = TrustSolver(qp; opts..., algorithm)
                    stats = MadTrust.solve!(solver)
                    @test stats.status == MadTrust.SOLVE_SUCCEEDED
                    # By weak duality, the objective of a convex QP is within the duality gap
                    # Σ z (x - l) + Σ z (u - x) of the optimum. The stopping test bounds each
                    # term, not their sum: in Float32 on the QP with n = 100 and 220 bounds,
                    # the primal-dual steps (and MadNLP) stop at f = -0.0844, gap 0.067.
                    gap = dot(solver.zl_r, solver.x_lr .- solver.xl_r) +
                        dot(solver.zu_r, solver.xu_r .- solver.x_ur)
                    gap /= solver.cb.obj_scale[]
                    @test stats.objective ≈ fstar atol = gap + atol * max(1, abs(fstar))
                end
            end

            @testset "Primal-dual step (HS71)" begin
                solver = TrustSolver(HS71(); opts...)
                MadTrust.initialize!(solver)
                # with bounds, K_P is factorized only when a trust-region step needs it
                @test !solver.proj_ready
                @test MadTrust.factorize_primal_dual!(solver)
                kkt = solver.kkt
                @test kkt.jac_com == solver.kkt_proj.jac_com # the Jacobian is copied into K_PD
                @test solver.del_w == 0
                MadTrust.set_aug_rhs!(solver, kkt, solver.c, solver.mu)
                @test MadTrust.solve_refine_wrapper!(solver.d, solver, solver.p, solver._w1)
                J, c, mu = kkt.jac_com, solver.c, solver.mu
                d = solver.d
                dx = MadTrust.primal(d)
                # the Newton step satisfies the linearized constraints, up to the dual
                # regularization, and the linearized complementarity of the bounds
                @test norm(J * dx .+ c, Inf) <= 1.0e-8 * norm(c, Inf)
                u, l, h = MadTrust.full(solver.x), MadTrust.full(solver.xl), MadTrust.full(solver.xu)
                zl, zu = MadTrust.full(solver.zl), MadTrust.full(solver.zu)
                lb, ub = solver.ind_lb, solver.ind_ub
                @test zl[lb] .* dx[lb] .+ (u[lb] .- l[lb]) .* MadTrust.dual_lb(d) ≈ mu .- (u[lb] .- l[lb]) .* zl[lb]
                @test -zu[ub] .* dx[ub] .+ (h[ub] .- u[ub]) .* MadTrust.dual_ub(d) ≈ mu .- (h[ub] .- u[ub]) .* zu[ub]
            end

            @testset "Primal-dual steps only on a convex QP" begin
                qp = MadNLPTestsInstances.DenseDummyQP(zeros(10); m = 5)
                solver = TrustSolver(qp; opts...)
                stats = MadTrust.solve!(solver)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test solver.direct_cnt == stats.iter
                @test solver.fallback_cnt == 0
                @test solver.cg_total == 0
            end

            @testset "Fallback to trust-region steps (HS7)" begin
                # the reduced Hessian is indefinite at x₀: the first primal-dual step is
                # rejected, then primal-dual steps resume
                solver = TrustSolver(hs_equality("HS7"); opts...)
                stats = MadTrust.solve!(solver)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test solver.fallback_cnt >= 1
                @test solver.direct_cnt >= 1
                @test solver.cg_total > 0
                # after a fallback, bar_directinterval iterations of trust-region steps
                solver = TrustSolver(hs_equality("HS7"); bar_directinterval = 1000, opts...)
                stats = MadTrust.solve!(solver)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test solver.fallback_cnt == 1
                @test solver.direct_cnt == 0
                # with refactorizations, a Hessian perturbation fixes the inertia instead
                solver = TrustSolver(hs_equality("HS7"); bar_maxrefactor = 10, opts...)
                stats = MadTrust.solve!(solver)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test solver.del_w_last > 0
                # the trust-region steps alone never factorize the primal-dual matrix
                solver = TrustSolver(hs_equality("HS7"); cg...)
                stats = MadTrust.solve!(solver)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test solver.direct_cnt == 0 && solver.fallback_cnt == 0
            end

            @testset "Unconstrained (Rosenbrock, $algorithm)" for algorithm in ALGORITHMS
                rosenbrock = ADModel(
                    x -> 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2, x -> eltype(x)[], [-1.2, 1.0], 0,
                )
                stats = madtrust(rosenbrock; opts..., algorithm)
                @test stats.status == MadTrust.SOLVE_SUCCEEDED
                @test stats.solution ≈ [1.0, 1.0] atol = 1.0e-6
            end
        end
    end
end
