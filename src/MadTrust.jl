"""
    MadTrust

Interior-point method with Byrd–Omojokun trust-region steps, built on the KKT systems,
callbacks and linear solvers of MadCore. The design follows Knitro's Interior/CG algorithm
(Byrd, Hribar & Nocedal, 1999) and, by default, its Interior/Direct hybrid, which takes
primal-dual line-search steps and falls back to the trust-region steps (Waltz, Morales,
Nocedal & Orban, 2006); see `notes/trust_region.md` for the plan.

MadTrust solves any `NLPModels.AbstractNLPModel`:
```
min  f(x)   s.t.   lcon ≤ c(x) ≤ ucon,   lvar ≤ x ≤ uvar
```
"""
module MadTrust

import MadCore
for name in MadCore.internal_names()
    @eval import MadCore: $name
end

export TrustSolver, TrustOptions, madtrust
# MadTrust also exports what MadCore exports (linear solvers, solve!, ...).
for name in names(MadCore)
    name === :MadCore && continue
    @eval export $name
end

include("options.jl")
include("structure.jl")
include("projection.jl")
include("barrier.jl")
include("normal.jl")
include("tangential.jl")
include("merit.jl")
include("feasibility.jl")
include("direct.jl")
include("solver.jl")

madsuite(::Val{:madtrust}, args...; kwargs...) = madtrust(args...; kwargs...)

end # module MadTrust
