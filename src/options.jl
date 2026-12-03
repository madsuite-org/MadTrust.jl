"""
    TrustOptions{T}

Options of the trust-region interior-point method.

Option | Default | Description
:--- | :--- | :---
tol                      | `get_tolerance(T, kkt_system)` | tolerance on the scaled primal and dual infeasibilities and complementarity
kkt\\_system             | `SparseKKTSystem`    | KKT system of both the projection matrix and the primal-dual matrix
linear\\_solver          | `default_sparse_solver(nlp)` | linear solver (`MumpsSolver` once MadNLP is loaded)
iterator                 | `RichardsonIterator` | iterative refinement of the linear solves
algorithm                | `:direct`            | `:direct`: primal-dual line-search steps that fall back to trust-region steps (Knitro's Interior/Direct); `:cg`: trust-region steps only (Knitro's Interior/CG)
print\\_level            | `INFO`               | verbosity
rethrow\\_error          | true                 | rethrow the errors caught during the solve
acceptable\\_tol, acceptable\\_iter | 1e-6, 15  | stop after `acceptable_iter` consecutive iterates within `acceptable_tol`
diverging\\_iterates\\_tol | 1e20               | stop when ‖x‖∞ exceeds this value
obj\\_range              | 1e20                 | stop when the unscaled objective falls below `-obj_range` at a point feasible within `tol` (Knitro's `objrange`)
max\\_iter               | 3000                 | maximum number of iterations
max\\_wall\\_time        | 1e6                  | maximum wall time in seconds
s\\_max                  | 100                  | scaling threshold of the dual infeasibility and the complementarity (Ipopt's `s_max`)
bound\\_relax\\_factor   | 1e-8                 | relaxation of the bounds
nlp\\_scaling            | true                 | gradient-based scaling of the objective and the constraints
bound\\_push, bound\\_fac | 1e-2                | push of the starting point inside its bounds
constr\\_mult\\_init\\_max | 1e3                | the least-squares multipliers are set to zero when they exceed this value
mu\\_init                | 0.1                  | initial barrier parameter (Knitro's `bar_initmu`)
mu\\_min                 | 1e-11                | lower bound on the barrier parameter (it also stays above min(`tol`, 1e-4) / (`barrier_tol_factor` + 1))
mu\\_linear\\_decrease\\_factor | 0.2         | the barrier parameter decreases to min(κ_μ μ, μ^θ_μ) (Ipopt's κ_μ)
mu\\_superlinear\\_decrease\\_power | 1.5     | Ipopt's θ_μ
barrier\\_tol\\_factor   | 10                   | μ decreases once the barrier subproblem is solved to `barrier_tol_factor * μ` (Ipopt's κ_ε)
kappa\\_sigma            | 1e10                 | safeguard of the bound multipliers: μ / (κ_Σ (x - xl)) ≤ zl ≤ κ_Σ μ / (x - xl)
tau\\_min                | 0.99                 | lower bound on the fraction to the boundary
delta                    | 1                    | initial trust-region radius (Knitro's `delta`)
xi                       | 0.8                  | the normal step lies in the radius `xi * delta`
rho                      | 0.3                  | the penalty parameter ν keeps `pred ≥ rho * ν * vpred`
eta                      | 1e-8                 | a step is accepted when `ared ≥ eta * pred`
cg\\_maxit               | 0                    | maximum number of CG iterations per step (0: the number of variables)
cg\\_tol                 | 0.01                 | the CG stops when ‖r‖ ≤ min(`cg_tol`, √‖r₀‖) ‖r₀‖ (projected residuals)
feasibility\\_stall\\_iter | 10                 | the feasibility phase starts after this many iterations in which ‖c‖ does not decrease by the factor `feasibility_stall_factor`
feasibility\\_stall\\_factor | 0.9              | decrease of ‖c‖ that resets the count of stalled iterations
feasibility\\_exit\\_factor | 0.1               | the feasibility phase ends when ‖c‖ falls below this fraction of its value at the start of the phase
bar\\_maxrefactor       | 0                    | `:direct`: refactorizations of the primal-dual matrix with a larger Hessian perturbation δ_w when its inertia is wrong, before falling back to a trust-region step (Knitro's `bar_maxrefactor`)
bar\\_maxbacktrack      | 3                    | `:direct`: backtracks of the line search before falling back to a trust-region step (Knitro's `bar_maxbacktrack`)
bar\\_directinterval    | 1                    | `:direct`: after a fallback, the solver takes trust-region steps for this many iterations before it tries a primal-dual step again
default\\_primal\\_regularization | 0           | primal regularization of the primal-dual matrix
default\\_dual\\_regularization | 1e-10         | dual regularization δ_c of both matrices (scaled with the precision); in the projection matrix, δ_c min(1, (JD²Jᵀ)ᵢᵢ) on row i
"""
# 1e-10 in Float64, scaled in another precision so that it stays at the same place between
# the unit roundoff and 1 (as in MadLP).
default_regularization(::Type{T}) where {T} =
    T(1.0e-10 * exp2(5 * (exponent(eps(T)) - exponent(eps(Float64))) / 8))

@kwdef mutable struct TrustOptions{T} <: AbstractOptions
    tol::T
    kkt_system::Type
    linear_solver::Type
    iterator::Type = RichardsonIterator
    # Knitro's algorithm option: :direct (Interior/Direct, Waltz, Morales, Nocedal & Orban,
    # 2006) or :cg (Interior/CG, Byrd, Hribar & Nocedal, 1999)
    algorithm::Symbol = :direct
    # Output
    output_file::String = ""
    print_level::LogLevels = INFO
    file_print_level::LogLevels = INFO
    rethrow_error::Bool = true
    # Termination
    acceptable_tol::T = T(1.0e-6)
    acceptable_iter::Int = 15
    diverging_iterates_tol::T = T(1.0e20)
    obj_range::T = T(1.0e20)
    max_iter::Int = 3000
    max_wall_time::T = T(1.0e6)
    s_max::T = T(100)
    # Reformulation
    fixed_variable_treatment::Type = MakeParameter
    equality_treatment::Type = EnforceEquality
    bound_relax_factor::T = T(1.0e-8)
    # Initialization
    nlp_scaling::Bool = true
    nlp_scaling_max_gradient::T = T(100)
    bound_push::T = T(1.0e-2)
    bound_fac::T = T(1.0e-2)
    constr_mult_init_max::T = T(1.0e3)
    # Barrier
    mu_init::T = T(0.1)
    mu_min::T = T(1.0e-11)
    mu_linear_decrease_factor::T = T(0.2)
    mu_superlinear_decrease_power::T = T(1.5)
    barrier_tol_factor::T = T(10)
    kappa_sigma::T = T(1.0e10)
    tau_min::T = T(0.99)
    # Trust region (Byrd, Hribar & Nocedal, 1999)
    delta::T = one(T)
    xi::T = T(0.8)
    rho::T = T(0.3)
    eta::T = T(1.0e-8)
    cg_maxit::Int = 0
    cg_tol::T = T(0.01)
    # Feasibility phase
    feasibility_stall_iter::Int = 10
    feasibility_stall_factor::T = T(0.9)
    feasibility_exit_factor::T = T(0.1)
    # Primal-dual steps (algorithm = :direct)
    bar_maxrefactor::Int = 0
    bar_maxbacktrack::Int = 3
    bar_directinterval::Int = 1
    # Regularization. set_aug_diagonal!(kkt, solver) reads these two fields. With δ_c > 0, the
    # projection matrix [D⁻² Jᵀ; J -Δ_c] is quasi-definite (Δ_c = δ_c min(1, diag(JD²Jᵀ)),
    # set_projection_diagonal!): it has an LDLᵀ factorization in
    # any symmetric ordering, so a linear solver without pivoting (LDLFactorizations, cuDSS)
    # factorizes it even when J has two rows or more.
    default_primal_regularization::T = zero(T)
    default_dual_regularization::T = default_regularization(T)
end

function TrustOptions{T}(
        nlp::AbstractNLPModel;
        kkt_system = SparseKKTSystem,
        linear_solver = default_sparse_solver(nlp),
        tol = get_tolerance(T, kkt_system),
    ) where {T}
    return TrustOptions{T}(; tol = T(tol), kkt_system = kkt_system, linear_solver = linear_solver)
end

const TRUST_PRIMARY_OPTIONS = (:tol, :kkt_system, :linear_solver)

function load_trust_options(nlp::AbstractNLPModel{T}; options...) where {T}
    primary = Dict{Symbol, Any}()
    others = Dict{Symbol, Any}()
    for (key, val) in options
        if key in TRUST_PRIMARY_OPTIONS
            primary[key] = val
        else
            others[key] = val
        end
    end

    opt_trust = TrustOptions{T}(nlp; primary...)
    linear_solver_options = set_options!(opt_trust, others)
    if !(opt_trust.algorithm in (:direct, :cg))
        error("Unknown algorithm $(repr(opt_trust.algorithm)): use :direct or :cg.")
    end
    opt_linear_solver = default_options(nlp, opt_trust.kkt_system, opt_trust.linear_solver)
    iterator_options = set_options!(opt_linear_solver, linear_solver_options)
    opt_iterator = default_options(opt_trust.iterator, opt_trust.tol)
    remaining_options = set_options!(opt_iterator, iterator_options)

    logger = MadNLPLogger(
        print_level = opt_trust.print_level,
        file_print_level = opt_trust.file_print_level,
        file = opt_trust.output_file == "" ? nothing : open(opt_trust.output_file, "w+"),
    )
    if !isempty(remaining_options)
        print_ignored_options(logger, remaining_options)
    end
    return (
        trust = opt_trust,
        linear_solver = opt_linear_solver,
        iterative_refinement = opt_iterator,
        logger = logger,
    )
end
