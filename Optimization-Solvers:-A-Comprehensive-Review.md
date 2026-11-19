# Optimization Solvers: A Comprehensive Review

Solvers are software engines that implement the algorithms covered in the earlier reviews (simplex, barrier, PDHG, branch-and-cut, SQP, ADMM, metaheuristics). In practice, the choice of solver depends on four factors:

1. **Problem class:** LP, MIP, QP, conic, NLP, MINLP, CP or routing.
2. **Performance:** speed and robustness on *your* instances.
3. **Licensing and deployment:** cost, cloud and container support, open-source compatibility.
4. **Ecosystem:** modeling languages, APIs, support and tooling.

This review covers all four.

## Table of Contents

- [1. Solver Landscape at a Glance](#1-solver-landscape-at-a-glance)
- [2. Anatomy of a Modern Solver](#2-anatomy-of-a-modern-solver)
- [3. LP and MIP Solvers](#3-lp-and-mip-solvers)
- [4. GPU-Accelerated Solvers](#4-gpu-accelerated-solvers)
- [5. Quadratic and Conic Solvers](#5-quadratic-and-conic-solvers)
- [6. Nonlinear Solvers (NLP)](#6-nonlinear-solvers-nlp)
- [7. Mixed-Integer Nonlinear and Global Solvers (MINLP)](#7-mixed-integer-nonlinear-and-global-solvers-minlp)
- [8. Constraint Programming and SAT-Based Solvers](#8-constraint-programming-and-sat-based-solvers)
- [9. Routing, Scheduling and Heuristic Solvers](#9-routing-scheduling-and-heuristic-solvers)
- [10. Stochastic, Decomposition and Distributed Frameworks](#10-stochastic-decomposition-and-distributed-frameworks)
- [11. Modeling Languages and Interfaces](#11-modeling-languages-and-interfaces)
- [12. Benchmarking: How to Read the Results](#12-benchmarking-how-to-read-the-results)
- [13. Licensing and Deployment](#13-licensing-and-deployment)
- [14. Solver Tuning and Practical Tips](#14-solver-tuning-and-practical-tips)
- [15. Solver Selection Guide](#15-solver-selection-guide)
- [16. Trends and Outlook](#16-trends-and-outlook)
- [17. References](#17-references)

---

## 1. Solver Landscape at a Glance

```mermaid
flowchart TD
    A[Optimization Solvers] --> LP[LP / MIP]
    A --> QC[QP / Conic]
    A --> NL[NLP]
    A --> MN[MINLP / Global]
    A --> CP[CP / SAT]
    A --> RT[Routing / Heuristic]
    A --> GPU[GPU-Accelerated]

    LP --> LP1[Commercial: Gurobi, CPLEX, Xpress, COPT, MOSEK, OptVerse]
    LP --> LP2[Open source: HiGHS, SCIP, CBC/CLP, GLOP]
    QC --> QC1[MOSEK, Gurobi, COPT, Clarabel, OSQP, SCS, ECOS, PIQP]
    NL --> NL1[IPOPT, KNITRO, SNOPT, CONOPT, MINOS, Gurobi NL barrier]
    MN --> MN1[BARON, Gurobi, SCIP, Octeract, Couenne, Bonmin, KNITRO, Xpress]
    CP --> CP1[OR-Tools CP-SAT, CP Optimizer, Hexaly, Choco, Gecode]
    RT --> RT1[cuOpt, OR-Tools Routing, LKH, Concorde, HGS, Hexaly, Timefold]
    GPU --> GPU1[cuOpt, cuPDLPx, HiPDLP in HiGHS, Gurobi PDHG, COPT GPU]
```

| Class | Leading commercial | Leading open source |
|---|---|---|
| LP | COPT, Gurobi, Xpress, CPLEX, MOSEK | HiGHS, CLP, GLOP, PDLP, cuOpt |
| MILP | Gurobi, COPT, Xpress, CPLEX, OptVerse | HiGHS, SCIP, CBC |
| Convex QP / SOCP | MOSEK, Gurobi, COPT, Xpress | Clarabel, OSQP, PIQP, ECOS, SCS |
| SDP | MOSEK, COPT | SCS, Clarabel, SDPA, CSDP, COSMO |
| NLP (local) | KNITRO, SNOPT, CONOPT, Gurobi (NL barrier) | IPOPT, MadNLP, Uno |
| MINLP / global | BARON, Gurobi, Octeract, KNITRO, LINDO | SCIP, Couenne, Bonmin, SHOT |
| CP / scheduling | CP Optimizer, Hexaly | OR-Tools CP-SAT, Choco, Gecode, OptaPlanner/Timefold |
| VRP / TSP | Hexaly, cuOpt (open source) | OR-Tools Routing, LKH, Concorde, PyVRP/HGS |

---

## 2. Anatomy of a Modern Solver

Commercial and leading open-source MIP solvers share the same layered design:

```mermaid
flowchart LR
    IN[Model input: API / MPS / LP / NL] --> PRE[Presolve]
    PRE --> ALG{Algorithm selection}
    ALG --> S[Primal/Dual Simplex]
    ALG --> B[Barrier + Crossover]
    ALG --> P[PDHG / First-order]
    ALG --> CON[Concurrent: run several, take first]
    S --> BC[Branch-and-Cut engine]
    B --> BC
    BC --> CUT[Cuts]
    BC --> HEU[Heuristics]
    BC --> BR[Branching]
    BC --> SYM[Symmetry]
    BC --> PAR[Parallel tree search]
    BC --> POST[Postsolve & solution output]
    POST --> OUT[Solution, duals, IIS, logs]
```

| Component | What it does | Why it matters |
|---|---|---|
| Presolve | Removes redundant rows and columns, tightens bounds, aggregates, probes | Often the largest single speedup |
| LP engines | Dual simplex (warm starts), barrier (large LPs), PDHG (huge LPs) | Running engines concurrently protects against the worst case |
| Cutting planes | Gomory, MIR, cover, flow, clique, zero-half, etc. | Closes the gap between the LP bound and the integer solution |
| Primal heuristics | Feasibility pump, RINS, RENS, local branching, diving, NoRel | Finds good solutions early, which matters in production |
| Branching | Reliability / pseudo-cost / strong branching | Controls tree size |
| Parallelism | Deterministic and opportunistic multi-threading, distributed MIP | Uses multi-core and cluster hardware |
| Diagnostics | IIS (irreducible infeasible subsystem), solution pools, sensitivity analysis | Model debugging and what-if analysis |

---

## 3. LP and MIP Solvers

### 3.1 Commercial

| Solver | Vendor | Strengths | Notes |
|---|---|---|---|
| **Gurobi** | Gurobi Optimization | Very fast and robust on MIP; strong Python API (gurobipy); MIQCP, nonconvex MIQCP and MINLP; tuning tool; cloud and Kubernetes support | Version 13.0 reports about 16% faster solves on hard MIPs and over 2× faster on MINLPs. It adds a PDHG algorithm for very large LPs (GPU support in beta) and a nonlinear barrier method for locally optimal solutions (preview) [[1]](#17-references). Withdrew from the Mittelmann benchmarks in August 2024 [[3]](#17-references). |
| **IBM CPLEX** | IBM | Mature and widely deployed; strong on many MIP classes; Benders decomposition built in; CP Optimizer bundled | Slower pace of development in recent years; results not in Mittelmann benchmarks since 2018 [[3]](#17-references). |
| **FICO Xpress** | FICO | Strong on MIP and large LPs; MINLP via SLP and global solver; good for very large models; Insight application platform | Not in public benchmarks since 2018 [[3]](#17-references). |
| **COPT (Cardinal Optimizer)** | Cardinal Operations | Top of current public LP and MIP benchmarks; GPU LP (PDLP-based); SDP, SOCP and QP support | Ranked first on Mittelmann's LP-optimal, MIPLIB 2017 and network-LP benchmarks in 2026, with its GPU version first on the LP-feasibility benchmark [[4]](#17-references). |
| **OptVerse** | Huawei | Strong MIP performance | Second on the MIPLIB 2017 benchmark in 2026 [[4]](#17-references). |
| **MOSEK** | MOSEK ApS | Best known for conic (SOCP, exponential, power and SDP cones) | Also handles LP and MILP; interior-point-based. |
| **MindOpt** | Alibaba | LP / MIP / QP | Withdrew from Mittelmann benchmarks in December 2024 [[3]](#17-references). |

### 3.2 Open Source

| Solver | License | Strengths | Notes |
|---|---|---|---|
| **HiGHS** | MIT | Leading open-source LP/MIP; dual simplex, interior point (HiPO), PDLP (HiPDLP); default in SciPy and JuMP-friendly | Version 1.16 makes parallel branch-and-bound the default, rewrites the LP file reader, adds a Hessian oracle for QP and supports AMD GPUs in HiPDLP [[5]](#17-references). Version 1.12 introduced HiPO, a multi-threaded factorization-based interior-point solver [[6]](#17-references). |
| **SCIP** | Apache 2.0 | Branch-cut-and-price framework; MINLP; very extensible (plugins for cuts, pricing, propagation) | Main research platform; GCG (Dantzig–Wolfe) and UG (parallel) build on it. |
| **CBC / CLP** | EPL | Long-standing COIN-OR LP/MIP | CLP still does well on network LPs: second on the 2026 large network-LP benchmark [[4]](#17-references). |
| **GLOP / PDLP** (OR-Tools) | Apache 2.0 | Google's simplex (GLOP) and first-order LP solver (PDLP) | PDLP is the reference first-order LP method. |
| **SoPlex** | Apache 2.0 | Exact rational LP, used for verified MIP | Used inside SCIP. |
| **GLPK** | GPL | Simple, widely available | Teaching and small models; not competitive at scale. |

### 3.3 Commercial vs. Open-Source Gap

- On MIPLIB 2017 (8 threads), COPT leads, with HiGHS and SCIP well behind on shifted-geometric-mean time and number of instances solved [[4]](#17-references).
- Practitioner reviews estimate the remaining gap between commercial and open-source MIP solvers at about one order of magnitude on standard benchmarks [[7]](#17-references).
- **Practical implication:** open-source solvers are often enough for LP and easier MIPs. Commercial solvers still pay off for hard, time-critical MIPs.

---

## 4. GPU-Accelerated Solvers

| Solver | Problem types | Algorithm | Status |
|---|---|---|---|
| **NVIDIA cuOpt** | LP, QP, VRP; MIP, QCQP and SOCP in beta | GPU PDLP, GPU primal heuristics, GPU VRP metaheuristics | Open source; integrates with AMPL, CVXPY, PuLP, GAMSPy and JuMP [[8]](#17-references). |
| **cuPDLPx** | LP | Restarted Halpern PDHG with PID-controlled primal weights | Research and open source; large speedups over cuPDLP [[9]](#17-references). |
| **HiGHS HiPDLP** | LP | PDLP on NVIDIA and AMD GPUs | Part of HiGHS [[5]](#17-references). |
| **Gurobi PDHG** | LP | PDHG on CPU and GPU | GPU support is a beta feature in version 13.0 [[1]](#17-references). |
| **COPT GPU** | LP | GPU first-order LP | First on the 2026 LP-feasibility benchmark [[4]](#17-references). |
| **HPR-LP** | LP | Halpern–Peaceman–Rachford on GPU | Third on the LP-feasibility benchmark [[4]](#17-references). |
| **MadNLP / ExaModels** | NLP | Interior point on GPU (Julia) | Research and production in power systems. |

**When GPUs help:**
- Very large LPs (millions of variables or more) where moderate accuracy is acceptable.
- Large batches of similar problems.
- Routing heuristics.

**When they don't:**
- Small or medium problems.
- Cases that need high accuracy or an optimal basis.
- Proving MIP optimality, where branch-and-bound still runs on CPUs.

---

## 5. Quadratic and Conic Solvers

| Solver | Classes | Method | Notes |
|---|---|---|---|
| **MOSEK** | LP, QP, SOCP, exponential/power cones, SDP, MI-conic | Interior point (homogeneous self-dual) | Reference conic solver; widely used for portfolio optimization and robust optimization. |
| **Gurobi / COPT / Xpress / CPLEX** | QP, QCQP, SOCP, MIQP, MISOCP | Barrier + branch-and-cut | Gurobi and COPT also handle nonconvex QCQP to global optimality. |
| **Clarabel** | LP, QP, SOCP, exponential/power cones, SDP | Interior point with quadratic objectives | Rust/Julia; CVXPY default for many classes. |
| **OSQP** | Convex QP | ADMM | Warm starts; fast for MPC and embedded use; GPU version exists. |
| **SCS** | Cone programs incl. SDP | ADMM on homogeneous self-dual embedding | Scales to large problems at moderate accuracy. |
| **ECOS** | SOCP | Interior point | Lightweight, embedded. |
| **PIQP / ProxQP** | QP | Proximal interior point / proximal ALM | Robotics and control. |
| **SDPA / CSDP / SDPT3 / COSMO** | SDP | Interior point / ADMM | Academic SDP solvers. |

---

## 6. Nonlinear Solvers (NLP)

| Solver | Method | Strengths | License |
|---|---|---|---|
| **IPOPT** | Primal–dual interior point, filter line search | Large sparse NLPs; uses exact Hessians | Open source (EPL) |
| **KNITRO** | Interior point (direct and CG) + active set + SQP; multistart | Robust; also handles MINLP and complementarity constraints | Commercial |
| **SNOPT** | Sparse SQP with quasi-Newton | Many constraints with few degrees of freedom; trajectory optimization | Commercial |
| **CONOPT** | Generalized reduced gradient | Very reliable on feasibility-heavy models (GAMS/AMPL) | Commercial |
| **MINOS** | Reduced gradient + augmented Lagrangian | Classic large-scale sparse NLP | Commercial |
| **Gurobi nonlinear barrier** | Interior point for local optima | Integrated with Gurobi ecosystem | Commercial (preview in 13.0 [[1]](#17-references)) |
| **MadNLP / Uno** | Interior point / unified SQP-IPM | GPU (MadNLP); modular design (Uno) | Open source |
| **SciPy optimize / NLopt** | BFGS, L-BFGS-B, SLSQP, trust-constr, COBYLA | Small-to-medium problems, prototyping | Open source |

**Important:** local NLP solvers return **locally** optimal solutions. Use multistart, a global solver (Section 7) or a convex reformulation when the global optimum matters.

---

## 7. Mixed-Integer Nonlinear and Global Solvers (MINLP)

| Solver | Approach | Notes |
|---|---|---|
| **BARON** | Branch-and-reduce, convex relaxations, range reduction | Long-standing reference global solver |
| **Gurobi** | Spatial branch-and-bound for nonconvex MIQCP and general nonlinear functions | Over 2× faster MINLP in 13.0 [[1]](#17-references) |
| **SCIP** | Spatial branch-and-bound, NLP subsolvers (IPOPT) | Best open-source global MINLP |
| **Octeract** | Global MINLP, parallel | Commercial |
| **Xpress (global)** | Spatial branch-and-bound + SLP | Commercial |
| **KNITRO** | Nonlinear branch-and-bound (local) | Fast heuristics for convex MINLP |
| **Couenne** | Spatial branch-and-bound | COIN-OR global |
| **Bonmin** | Branch-and-bound, outer approximation (convex MINLP) | COIN-OR |
| **SHOT / Juniper / Pavito** | Outer approximation and supporting hyperplanes | Convex MINLP; open source |
| **LINDO Global / ANTIGONE** | Global | Commercial |

---

## 8. Constraint Programming and SAT-Based Solvers

| Solver | Strengths |
|---|---|
| **OR-Tools CP-SAT** | Lazy clause generation + LP relaxation + LNS portfolio; very strong on scheduling, rostering and assignment; regularly wins MiniZinc Challenge categories; free |
| **IBM CP Optimizer** | Interval variables and sequence modeling for scheduling |
| **Hexaly (formerly LocalSolver)** | Model-and-run hybrid: local search, LP/MIP and nonlinear; good for routing, scheduling and packing |
| **Choco / Gecode / Chuffed** | Open-source CP, often used from MiniZinc |
| **SAT/MaxSAT (CaDiCaL, Kissat, RC2)** | Pure Boolean feasibility and MaxSAT |

**When to use CP over MIP:** disjunctive scheduling, logical and all-different constraints, weak LP relaxations, problems where finding feasible solutions is the main challenge.

---

## 9. Routing, Scheduling and Heuristic Solvers

| Solver | Focus |
|---|---|
| **NVIDIA cuOpt** | GPU-accelerated VRP with time windows, capacities, pickup-and-delivery, and real-time re-optimization [[8]](#17-references) |
| **OR-Tools Routing** | Flexible VRP modeling with constraint propagation and metaheuristics |
| **LKH / LKH-3** | State of the art for TSP and many VRP variants |
| **Concorde** | Exact TSP (branch-and-cut) |
| **PyVRP / HGS-CVRP** | Hybrid Genetic Search; state of the art for CVRP and VRPTW |
| **Hexaly** | General-purpose; strong on routing and packing |
| **Timefold (formerly OptaPlanner)** | Java/Python planning engine; employee rostering, field service |
| **VROOM** | Fast open-source VRP for logistics applications |

Mittelmann also runs combinatorial benchmarks for TSP and ATSP (Concorde, LKH, Hexaly) and for CVRP instances from 100 up to 1 million customers [[3]](#17-references).

---

## 10. Stochastic, Decomposition and Distributed Frameworks

| Tool | Purpose |
|---|---|
| **mpi-sppy** | Scenario-based stochastic programming (progressive hedging, L-shaped) on MPI with Pyomo |
| **SDDP.jl** | Multi-stage stochastic programming (JuMP) |
| **GCG** | Generic branch-and-price (Dantzig–Wolfe) on top of SCIP; automatic structure detection |
| **UG / ParaSCIP / FiberSCIP** | Parallel and distributed branch-and-bound |
| **PIPS-IPM++** | Distributed interior point for block-structured LPs (energy systems) |
| **CPLEX Benders, Gurobi/Xpress callbacks** | Built-in or callback-based Benders decomposition |
| **Gurobi distributed MIP / concurrent / Kubernetes autoscaling** | Distributed solving in production [[2]](#17-references) |

---

## 11. Modeling Languages and Interfaces

| Tool | Language | Solver support | Best for |
|---|---|---|---|
| **AMPL** | Algebraic DSL | Very broad (commercial + open source, NL format) | Large production models; NLP/MINLP via automatic differentiation |
| **GAMS / GAMSPy** | Algebraic DSL / Python | Very broad | Economics, energy, large policy models |
| **Pyomo** | Python | Broad | Research, stochastic programming (mpi-sppy), decomposition |
| **JuMP** | Julia | Very broad via MathOptInterface | Fast model building; research; NLP and conic |
| **CVXPY** | Python | Conic solvers (Clarabel, MOSEK, SCS, OSQP, ...) | Convex modeling with disciplined convex programming (DCP) rules |
| **PuLP** | Python | CBC, HiGHS, Gurobi, CPLEX, ... | Simple LP/MIP |
| **linopy / PyPSA** | Python (xarray) | HiGHS, Gurobi, ... | Very large energy-system models |
| **gurobipy / docplex / xpress / coptpy / highspy** | Python | Vendor-specific | Maximum performance and access to solver features |
| **OR-Tools** | Python/C++/Java/C# | CP-SAT, GLOP, PDLP, SCIP, Gurobi, ... | CP, routing, LP/MIP |
| **MiniZinc** | CP DSL | CP, SAT, MIP backends | Constraint models |
| **Pyomo/CasADi/GEKKO** | Python | IPOPT etc. | Dynamic optimization and optimal control |

**Rule of thumb:** a solver-agnostic layer (Pyomo, JuMP, PuLP, linopy, CVXPY) avoids lock-in. Native APIs give the most speed and full access to solver features like callbacks.

---

## 12. Benchmarking: How to Read the Results

### 12.1 Mittelmann Benchmarks

- Hans Mittelmann (Arizona State University) maintains the most widely cited public benchmarks. They cover LP, MILP, SDP, SOCP, QP, NLP, MINLP, MPEC and combinatorial problems. Results are reported as **shifted geometric mean** run times, with log files provided [[3]](#17-references).
- **Notable absences:** IBM (CPLEX) and FICO (Xpress) asked for their results to be removed after 2018, Gurobi withdrew in August 2024, and MindOpt in December 2024 [[3]](#17-references).
- **Highlights from the 2026 results** [[4]](#17-references):

| Benchmark | Top performers (in order) |
|---|---|
| LP feasibility (incl. GPU) | COPT GPU, cuOpt, HPR-LP, COPT, cuPDLPx, MOSEK |
| LP optimal basic solution | COPT, MOSEK, XOPT, HiGHS |
| Large network LP | COPT, CLP, HiGHS |
| MIPLIB 2017 (8 threads) | COPT, OptVerse, XSMOO, HiGHS, SCIP |

### 12.2 How to Benchmark for Your Own Use

1. **Use your own instances.** Public libraries such as MIPLIB are static; production runs often solve many similar instances repeatedly, where warm starts and model structure matter more [[7]](#17-references).
2. **Measure what matters:** time to a target gap, time to first feasible solution, or solution quality at a fixed time limit.
3. **Repeat with different seeds.** MIP run times vary a lot between runs.
4. **Tune before comparing.** Use each solver's tuning tool or sensible parameters.
5. **Control the environment:** thread count, hardware, versions, tolerances.
6. **Report shifted geometric means and solve counts.** Don't rely on a single headline number.

---

## 13. Licensing and Deployment

| Solver | License model | Academic | Deployment notes |
|---|---|---|---|
| Gurobi | Commercial (named-user, floating, compute server, cloud, WLS) | Free | Docker, Kubernetes, cloud marketplaces, Gurobi Cloud |
| CPLEX | Commercial | Free (IBM Academic Initiative) | Bundled with ILOG CPLEX Optimization Studio |
| Xpress | Commercial | Free (community and academic licenses) | FICO Platform |
| COPT | Commercial | Free | Python/C/C++/Java APIs |
| MOSEK | Commercial | Free | Lightweight; easy to embed |
| KNITRO / BARON | Commercial | Academic discounts | Via AMPL, GAMS, Pyomo, JuMP |
| HiGHS | MIT | — | Safe for embedding in commercial products |
| SCIP | Apache 2.0 (since v9) | — | Commercial use allowed |
| OR-Tools / cuOpt / Clarabel / OSQP | Apache 2.0 | — | Permissive |
| IPOPT / CBC / CLP | EPL | — | Permissive with some conditions |
| GLPK | GPL | — | Copyleft; careful when embedding |

**Enterprise considerations:**
- License cost relative to the business value of better solutions.
- Containers and autoscaling.
- Approval of open-source licenses.
- Support SLAs.
- Reproducibility (deterministic mode).
- Licensing and data residency in the cloud.

---

## 14. Solver Tuning and Practical Tips

1. **Formulation first.** A tighter model (stronger big-M values, symmetry breaking, valid inequalities) usually beats parameter tuning.
2. **Use the solver's tuning tools:** Gurobi `grbtune`, CPLEX tuning tool, Xpress tuner, SCIP parameter sets.
3. **Key parameters:**
   - `MIPGap` / time limit: production targets.
   - `MIPFocus` (Gurobi) / emphasis settings: feasibility vs. optimality.
   - `Method` for LP: simplex / barrier / concurrent / PDHG.
   - `Threads`: more is not always faster.
   - `Presolve` level, cut aggressiveness, heuristic effort.
   - `Seed`: check how sensitive results are to it.
4. **Warm starts:** MIP start solutions, LP basis reuse, solution hints (CP-SAT).
5. **Numerics:** scale coefficients to a sensible range, avoid huge big-M values, check the condition-number and quality statistics.
6. **Infeasibility:** use an IIS or feasibility relaxation to debug.
7. **Callbacks:** lazy constraints (Benders, subtour elimination), user cuts, heuristics, early termination.
8. **Multi-objective and solution pools:** for alternative solutions and trade-off analysis.

---

## 15. Solver Selection Guide

| Need | First choice | Alternatives |
|---|---|---|
| Hard, time-critical MIP in production | Gurobi or COPT | Xpress, CPLEX, OptVerse |
| Free / embeddable LP and MIP | HiGHS | SCIP, CBC |
| Very large LP, moderate accuracy acceptable | GPU PDLP: cuOpt, COPT GPU, Gurobi PDHG, HiGHS HiPDLP | Barrier (COPT, Gurobi, MOSEK) |
| LP with optimal basis / sensitivity analysis | COPT, Gurobi, Xpress | HiGHS, CLP |
| Convex conic (SOCP, exponential cone, SDP) | MOSEK | Clarabel, SCS, COPT |
| Real-time / embedded QP (MPC) | OSQP, PIQP | Clarabel, qpOASES |
| Large sparse NLP (local) | IPOPT, KNITRO | CONOPT, SNOPT, Gurobi NL barrier |
| Global nonconvex (MINLP / QCQP) | Gurobi, BARON | SCIP, Octeract, Couenne |
| Scheduling / rostering | OR-Tools CP-SAT | CP Optimizer, Hexaly, Timefold |
| Vehicle routing | cuOpt, PyVRP/HGS, OR-Tools Routing | Hexaly, LKH-3, VROOM |
| Custom decomposition / branch-and-price | SCIP + GCG | Gurobi/CPLEX callbacks |
| Stochastic programming | mpi-sppy (Pyomo), SDDP.jl | Built-in Benders (CPLEX) |
| Convex modeling in Python | CVXPY + Clarabel/MOSEK | — |
| Large energy-system models | linopy/PyPSA + HiGHS or Gurobi | GAMS, JuMP |

```mermaid
flowchart TD
    Q[What is your problem?] --> I{Integer variables?}
    I -- No --> L{Linear?}
    L -- Yes --> SZ{Huge, low accuracy OK?}
    SZ -- Yes --> G1[GPU PDLP: cuOpt / COPT / Gurobi PDHG / HiPDLP]
    SZ -- No --> G2[Simplex or Barrier: COPT / Gurobi / HiGHS]
    L -- No --> CV{Convex?}
    CV -- Yes --> G3[Conic/QP: MOSEK / Clarabel / OSQP]
    CV -- No --> G4[Local NLP: IPOPT / KNITRO; Global: BARON / Gurobi / SCIP]
    I -- Yes --> LIN{Linear?}
    LIN -- Yes --> CPQ{Scheduling/logic heavy?}
    CPQ -- Yes --> G5[CP-SAT / CP Optimizer]
    CPQ -- No --> G6[MIP: Gurobi / COPT / Xpress / HiGHS / SCIP]
    LIN -- No --> G7[MINLP: Gurobi / BARON / SCIP / KNITRO]
```

---

## 16. Trends and Outlook

1. **GPU acceleration becomes standard.** PDHG on GPUs has moved from research into commercial solvers (Gurobi 13.0, COPT) and open-source ones (cuOpt, HiGHS) [[1]](#17-references)[[5]](#17-references)[[8]](#17-references).
2. **Benchmark fragmentation.** Several major vendors have left public benchmarks, so in-house benchmarking on your own instances is now essential [[3]](#17-references).
3. **Open source keeps improving.** HiGHS now has parallel MIP by default, a new interior-point solver and multi-GPU-vendor PDLP [[5]](#17-references)[[6]](#17-references). SCIP is under a permissive license.
4. **Nonlinear moves into the mainstream.** MIP vendors are adding general nonlinear functions, global MINLP and local NLP methods [[1]](#17-references).
5. **New entrants.** COPT, OptVerse and other newer solvers compete at the top of public benchmarks [[4]](#17-references).
6. **ML and AI integration.** Learned branching and heuristics, automatic parameter tuning, and LLM assistants for model formulation and debugging.
7. **Cloud-native operation:** containerized, autoscaled solve services, e.g. Gurobi's Kubernetes autoscaling [[2]](#17-references).

**Bottom line:**
- **Commercial MIP solvers (Gurobi, COPT, Xpress, CPLEX)** remain the safest choice for hard production MIPs.
- **HiGHS, SCIP and OR-Tools CP-SAT** are now strong enough for many enterprise workloads at no license cost.
- **MOSEK** remains the reference for conic problems, and **IPOPT/KNITRO** for NLP.
- **GPU first-order solvers** are the new option for extremely large LPs.

Always confirm the choice by benchmarking on your own instances.

---

## 17. References

1. Gurobi Optimization. *Gurobi 13.0 FAQ.* https://www.gurobi.com/resources/faq/gurobi-13-0
2. Gurobi Optimization. *What's New in Gurobi 13.0.* https://www.gurobi.com/resources/reports/what-s-new-in-gurobi-13-0
3. Mittelmann, H. *Benchmarks for Optimization Software.* Arizona State University. http://plato.asu.edu/bench.html
4. Miltenberger, M. *Visualizations of Mittelmann benchmarks.* https://mattmilten.github.io/mittelmann-plots/
5. ERGO-Code. *HiGHS Releases (v1.16.0).* https://github.com/ERGO-Code/HiGHS/releases
6. ERGO-Code. *HiGHS v1.12.0 release notes.* https://newreleases.io/project/github/ERGO-Code/HiGHS/release/v1.12.0
7. Ceris. *MIP Solver Comparison 2025: Gurobi, CPLEX, HiGHS, SCIP.* https://ceris.fyi/blog/mip-solver-comparison-2025/
8. NVIDIA. *cuOpt: GPU accelerated decision optimization.* https://github.com/NVIDIA/cuopt
9. Lu, H., Peng, Z., Yang, J. (2025). *cuPDLPx: A Further Enhanced GPU-Based First-Order Solver for Linear Programming.* arXiv:2507.14051. https://arxiv.org/abs/2507.14051
