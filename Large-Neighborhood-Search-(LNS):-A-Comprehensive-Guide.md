# Large Neighborhood Search (LNS): A Comprehensive Guide

**Large Neighborhood Search (LNS)** improves a solution by repeatedly **destroying** part of it and **repairing** the rest. Each step searches a very large neighborhood: often exponentially large, and explored by heuristics or by an exact solver (MIP, CP, dynamic programming). Since its introduction by Shaw (1998), and especially with **Adaptive LNS (ALNS)** (Ropke & Pisinger, 2006), it has become one of the most effective and broadly applicable metaheuristics for vehicle routing, scheduling, assignment, network design and general MIP. It is also the main primal heuristic engine inside modern MIP and CP solvers.

This guide covers:

- The concepts behind LNS.
- Designing destroy and repair operators.
- Acceptance criteria and adaptive operator selection.
- MIP- and CP-based LNS.
- Learning-based LNS.
- Parameter tuning and implementation, including a complete, runnable Python ALNS for the capacitated vehicle routing problem.

## Table of Contents

- [1. Motivation and Core Idea](#1-motivation-and-core-idea)
- [2. Neighborhood Search Background](#2-neighborhood-search-background)
- [3. The Basic LNS Framework](#3-the-basic-lns-framework)
- [4. Destroy Operators](#4-destroy-operators)
- [5. Repair Operators](#5-repair-operators)
- [6. Acceptance Criteria](#6-acceptance-criteria)
- [7. Adaptive LNS (ALNS)](#7-adaptive-lns-alns)
- [8. Destroy Size and Intensification vs. Diversification](#8-destroy-size-and-intensification-vs-diversification)
- [9. MIP-Based LNS (Matheuristics)](#9-mip-based-lns-matheuristics)
- [10. CP-Based LNS](#10-cp-based-lns)
- [11. LNS Variants and Related Methods](#11-lns-variants-and-related-methods)
- [12. Learning-Based LNS](#12-learning-based-lns)
- [13. Parallel and Distributed LNS](#13-parallel-and-distributed-lns)
- [14. Application Templates](#14-application-templates)
- [15. Implementation: Runnable ALNS for CVRP in Python](#15-implementation-runnable-alns-for-cvrp-in-python)
- [16. MIP-Based LNS Template (Pyomo / gurobipy Style)](#16-mip-based-lns-template-pyomo--gurobipy-style)
- [17. Parameter Tuning and Experimental Design](#17-parameter-tuning-and-experimental-design)
- [18. Software and Libraries](#18-software-and-libraries)
- [19. Pitfalls and Best Practices](#19-pitfalls-and-best-practices)
- [20. Applications in Auto Finance](#20-applications-in-auto-finance)
- [21. Further Reading](#21-further-reading)

---

## 1. Motivation and Core Idea

Classical local search uses **small neighborhoods** (swap two elements, move one customer, 2-opt). Such moves are cheap but get stuck in local optima, especially in **tightly constrained** problems where almost every small move breaks feasibility.

LNS makes **large moves**:

1. **Destroy:** remove a significant part of the current solution, e.g. 10–40% of customers, jobs or variables.
2. **Repair:** rebuild a complete solution from the partial one, using a fast heuristic or an exact solver.
3. **Accept or reject** the new solution, and repeat.

```mermaid
flowchart LR
    X[Current solution x] --> D[Destroy d: remove part of x]
    D --> P[Partial solution]
    P --> R[Repair r: rebuild]
    R --> XN[Candidate x']
    XN --> A{Accept?}
    A -- Yes --> X2[x := x']
    A -- No --> X
    X2 --> X
```

**Why it works:**

| Property | Benefit |
|---|---|
| Large neighborhoods | Escape local optima that small moves cannot |
| Implicit definition | The neighborhood is *defined* by destroy + repair; no need to enumerate it |
| Constraint handling | Repair rebuilds feasibility using constraint-aware construction |
| Reuse of existing heuristics | Constructive heuristics become repair operators |
| Exact solvers inside | MIP/CP solve the subproblem optimally (matheuristics) |
| Problem-agnostic framework | Only the operators are problem-specific |

---

## 2. Neighborhood Search Background

For a combinatorial problem $\min \lbrace f(x) : x \in X\rbrace$, a **neighborhood** $N(x) \subseteq X$ is the set of solutions reachable from $x$ by one move.

| Neighborhood type | Size | Example |
|---|---|---|
| Small | $O(n)$ or $O(n^2)$ | Swap, insert, 2-opt |
| Variable-depth | Exponential, explored greedily | Lin–Kernighan |
| **Very large-scale (VLSN)** | Exponential, explored efficiently | Ejection chains, cyclic exchange, dynasearch (Ahuja et al., 2002) |
| **Large (LNS)** | Exponential; defined by destroy-and-repair | Remove $q$ customers and reinsert |

With destroy size $q$ out of $n$ elements, the number of possible destroyed sets is $\binom{n}{q}$. Each partial solution can be repaired in exponentially many ways. LNS samples this huge space intelligently instead of enumerating it.

**Trade-off:** larger neighborhoods give better local optima, but each step costs more. LNS balances this through the **destroy size** and the **repair quality** (Section 8).

---

## 3. The Basic LNS Framework

### 3.1 Pseudocode (Shaw, 1998; Pisinger & Ropke, 2010)

```text
Input: initial feasible solution x
x_best ← x
repeat
    x_t ← repair( destroy(x) )
    if accept(x_t, x) then
        x ← x_t
    if f(x_t) < f(x_best) then
        x_best ← x_t
until stopping criterion
return x_best
```

### 3.2 Components to Design

| Component | Question | Options |
|---|---|---|
| Solution representation | How is a solution stored? | Routes, sequences, assignments, variable vectors |
| Initial solution | How to start? | Greedy construction, savings, MIP with time limit, random |
| Destroy operators | What to remove? | Random, worst, related (Shaw), cluster, time-based, historical |
| Destroy size $q$ | How much to remove? | Fixed %, random range, adaptive |
| Repair operators | How to rebuild? | Greedy, regret-$k$, randomized, MIP/CP, DP |
| Acceptance criterion | When to move? | Improving only, simulated annealing, record-to-record, threshold, late acceptance |
| Operator selection | Which operators to use? | Uniform random, roulette wheel (ALNS), bandits, learned policies |
| Stopping | When to stop? | Iteration / time limit, no-improvement limit, target gap |

### 3.3 Feasibility Handling

- **Feasible-only search:** repair always produces feasible solutions; the simplest approach.
- **Unassigned-element penalty:** allow some requests to remain unassigned with a large penalty $M \cdot (\text{unassigned count})$. Common in routing; keeps repair simple.
- **Penalized infeasibility:** allow soft constraint violations with adaptive penalty weights. Useful when feasibility is hard to find.

---

## 4. Destroy Operators

Destroy operators determine *which part* of the solution is reconsidered. A good mix includes:

- **Diversifying** operators (random).
- **Intensifying** operators (worst, related).

### 4.1 Catalog

| Operator | Idea | Purpose |
|---|---|---|
| **Random removal** | Remove $q$ elements uniformly at random | Diversification; baseline |
| **Worst removal** | Remove elements with the highest cost contribution $\Delta f_i = f(x) - f(x \setminus i)$; randomized by $y^p$ selection | Fix obviously bad parts |
| **Related (Shaw) removal** | Remove elements similar to each other (distance, time, demand, same route) so they can be exchanged | Enable meaningful reorganization |
| **Cluster removal** | Remove a geographic or attribute cluster (e.g., Kruskal-based split of a route) | Reorganize a region |
| **Route / machine removal** | Remove an entire route, machine schedule or block | Reduce number of routes; rebalance resources |
| **Time-window / time-segment removal** | Remove all elements in a time interval | Scheduling, rolling horizons |
| **Historical node-pair removal** | Remove elements whose current position is worse than in the best solutions seen | Learning from history |
| **Constraint-based removal** | Remove elements involved in tight or violated constraints | Focus where the problem is hard |
| **Sequence / string removal (SISR)** | Remove strings of consecutive customers from several nearby routes | Very effective for VRP (Christiaens & Vanden Berghe, 2020) |
| **Variable-block removal (MIP)** | Free a block of variables: by constraint, by time, by agent | Generic MIP-LNS |

### 4.2 Shaw Relatedness (Routing Example)

$$R(i,j) = \varphi\, \frac{d_{ij}}{d_{\max}} + \chi\, \frac{\lvert T_i - T_j\rvert}{T_{\max}} + \psi\, \frac{\lvert q_i - q_j\rvert}{q_{\max}} + \omega \, \mathbb{1}[\text{route}(i) \ne \text{route}(j)]$$

Lower $R$ means more related. Algorithm:

1. Pick a random seed element and put it in the removed set $D$.
2. Pick a random element $r \in D$. Sort the remaining elements by $R(r, \cdot)$.
3. Select the element at index $\lfloor y^{p} \cdot \lvert L\rvert\rfloor$ with $y \sim U(0,1)$ and $p \ge 1$. This favors close elements but stays randomized.
4. Repeat until $\lvert D\rvert = q$.

### 4.3 Worst Removal

Remove elements with the largest **savings** $\Delta f_i$ (cost reduction if removed), with the same $y^p$ randomization to avoid cycling.

---

## 5. Repair Operators

Repair operators **reinsert** the removed elements (or re-optimize freed variables).

### 5.1 Catalog

| Operator | Idea | Notes |
|---|---|---|
| **Greedy (cheapest) insertion** | Repeatedly insert the element whose best insertion is cheapest | Fast; myopic |
| **Regret-$k$ insertion** | Insert the element with the largest regret, $\sum_{h=2}^{k} (\Delta f_i^{h} - \Delta f_i^{1})$ | Looks ahead; handles "hard" elements first |
| **Randomized / noisy greedy** | Add noise to insertion costs | Diversification |
| **Blink insertion** | Skip insertion positions with small probability (SISR) | Cheap randomization; very effective |
| **Sorted insertion** | Order removed elements by demand, distance or time window before inserting | Simple variants of greedy |
| **Exact repair (MIP/CP/DP)** | Optimize the freed part exactly | Strongest; slower (Sections 9–10) |
| **Beam search / limited discrepancy search** | Explore several partial repairs | Middle ground between greedy and exact |

### 5.2 Regret-k Insertion

For each unassigned element $i$, let $\Delta f_i^{1} \le \Delta f_i^{2} \le \dots$ be its insertion costs in the best positions of *different routes*. Regret:

$$\text{regret}_k(i) = \sum_{h=2}^{k}\big(\Delta f_i^{h} - \Delta f_i^{1}\big)$$

Insert the element with the **maximum regret** at its best position. Break ties by $\Delta f_i^{1}$.

**Intuition:** elements with few good options should be placed first, before those options disappear. Regret-2, regret-3 and regret-$m$ are common choices.

### 5.3 Efficient Insertion Evaluation

- **Cache** insertion costs. After an insertion, only recompute costs for the **modified route**.
- Use **forward/backward slack** (time windows) and **cumulative load** to check feasibility in $O(1)$ per position.
- Restrict candidate positions to **nearest neighbors** (granular neighborhoods).

---

## 6. Acceptance Criteria

| Criterion | Rule | Notes |
|---|---|---|
| **Hill climbing (improving only)** | Accept if $f(x') < f(x)$ | Fast convergence; may stagnate |
| **Simulated annealing (SA)** | Accept with probability $\exp\big(-(f(x') - f(x))/T\big)$; $T \leftarrow \alpha T$ | ALNS default (Ropke & Pisinger, 2006) |
| **Record-to-record travel (RRT)** | Accept if $f(x') \le f(x^{\text{best}})(1 + \delta)$ | Simple; few parameters; strong in practice |
| **Threshold accepting** | Accept if $f(x') - f(x) \le \tau$ | Deterministic SA variant |
| **Great deluge** | Accept if $f(x') \le \text{level}$; level decreases | Similar to RRT |
| **Late acceptance hill climbing** | Accept if better than the solution $L$ iterations ago | Self-tuning |
| **Worse-accept with restarts** | Accept worse solutions, restart from best after stagnation | Diversification |

### 6.1 Calibrating the SA Temperature

Set the initial temperature so that a solution $w\%$ worse than the initial one is accepted with probability $p_0$ (e.g., $w = 5\%$, $p_0 = 0.5$):

$$T_0 = -\frac{w \cdot f(x_0)}{\ln p_0}$$

Choose the cooling rate $\alpha$ so the temperature reaches $T_{\text{end}}$ at the final iteration $N$:

$$\alpha = \left(\frac{T_{\text{end}}}{T_0}\right)^{1/N}$$

**Note:** recent large benchmarking studies (e.g., Santini, Ropke & Hvattum, 2018) found that **simple criteria such as record-to-record travel and threshold-based SA perform very well**, and hill climbing is usually worst.

---

## 7. Adaptive LNS (ALNS)

ALNS (Ropke & Pisinger, 2006) uses **multiple destroy and repair operators** and **learns** which ones work best during the search.

### 7.1 Roulette-Wheel Operator Selection

Each operator $j$ has weight $w_j$. Selection probability:

$$P(j) = \frac{w_j}{\sum_{k} w_k}$$

Destroy and repair operators are selected **independently** (or as pairs).

### 7.2 Scoring

After each iteration, the selected operators receive a score $\sigma$:

| Outcome | Score |
|---|---|
| New global best | $\sigma_1$ (e.g., 33) |
| Better than current, not yet seen | $\sigma_2$ (e.g., 9 or 20) |
| Accepted but worse, not yet seen | $\sigma_3$ (e.g., 13 or 2) |
| Rejected | $\sigma_4$ (e.g., 0) |

Use a hash set of visited solutions to recognize "not yet seen".

### 7.3 Weight Update

**Segment-based** (original): after each segment of $S$ iterations (e.g., 100),

$$w_j \leftarrow (1-\rho)\,w_j + \rho\,\frac{\pi_j}{\theta_j}$$

where $\pi_j$ is the accumulated score, $\theta_j$ the number of uses in the segment, and $\rho \in [0,1]$ the reaction factor.

**Per-iteration** (simpler, e.g. in the `alns` Python package):

$$w_j \leftarrow \lambda\, w_j + (1-\lambda)\,\sigma$$

### 7.4 ALNS Flow

```mermaid
flowchart TD
    I[Initial solution; equal weights] --> SEL[Roulette wheel: select destroy d and repair r]
    SEL --> DS[Choose destroy size q]
    DS --> APP[x' = r d x]
    APP --> ACC{Acceptance criterion}
    ACC -- accept --> UPD1[x := x']
    ACC -- reject --> UPD2[keep x]
    UPD1 --> SC[Score operators: σ1..σ4]
    UPD2 --> SC
    SC --> W{End of segment?}
    W -- Yes --> WU[Update weights w_j]
    W -- No --> STOP{Stop?}
    WU --> STOP
    STOP -- No --> SEL
    STOP -- Yes --> OUT[Return best]
```

### 7.5 Alternatives to the Roulette Wheel

- **Multi-armed bandits:** UCB1, $\varepsilon$-greedy, Thompson sampling.
- **Contextual bandits:** choose operators based on search state features.
- **Reinforcement learning:** learn a policy from state to (destroy, repair, $q$) (Section 12).
- **Operator pruning:** recent analyses (Turkeš, Sörensen & Hvattum, 2021) show the adaptive layer often adds only a small improvement. **Choosing good operators matters more than adaptivity**, so test simpler configurations.

---

## 8. Destroy Size and Intensification vs. Diversification

| Destroy size | Effect |
|---|---|
| Too small | Repair can only reproduce nearly the same solution; stagnation |
| Too large | Repair from almost scratch; quality limited by the repair heuristic; slow |
| Moderate (typical 10–40%) | Best balance |

**Strategies:**

- **Random range:** $q \sim U[q_{\min}, q_{\max}]$, e.g. $\min(0.1n, 30)$ to $\min(0.4n, 60)$.
- **Adaptive / VNS-like:** increase $q$ when there is no improvement, reset after improvement.
- **For exact (MIP) repair:** tune $q$ so the subproblem solves within a fixed time (e.g., 1–10 seconds). Adapt $q$ up if the subproblem solves too fast, down if it times out.
- **Absolute caps** for large instances so that each iteration stays fast.

**Intensification vs. diversification levers:**

| Lever | Intensify | Diversify |
|---|---|---|
| Destroy operator | Worst, related | Random, cluster |
| Destroy size | Small | Large |
| Repair | Greedy / exact | Noisy / random |
| Acceptance | Strict | Permissive (high temperature) |
| Restarts | From best | From random / perturbed |

---

## 9. MIP-Based LNS (Matheuristics)

### 9.1 Generic MIP-LNS

Given a MIP $\min \lbrace c^\top x : Ax \le b,\; x_j \in \mathbb{Z} \; (j \in I)\rbrace$ and incumbent $\bar{x}$:

1. **Destroy:** choose a subset $F \subseteq I$ of variables to **free**.
2. **Repair:** fix all other integer variables, $x_j = \bar{x}_j$ for $j \in I \setminus F$, and solve the **sub-MIP** with a time or node limit. Use the incumbent as a warm start.
3. Accept the result if it improves (or according to the acceptance criterion).

Since the sub-MIP includes the incumbent, the repair **never gets worse** when the sub-MIP is solved exactly or warm-started.

### 9.2 Neighborhoods Built Into MIP Solvers

| Heuristic | Neighborhood definition |
|---|---|
| **RINS** (Danna, Rothberg & Le Pape, 2005) | Fix variables whose value is the same in the incumbent and the LP relaxation; solve the rest |
| **RENS** (Berthold) | Fix integral LP values, restrict others to the floor/ceiling of the LP value |
| **Local branching** (Fischetti & Lodi, 2003) | Add $\Delta(x, \bar{x}) = \sum_{j: \bar{x}_j=0} x_j + \sum_{j:\bar{x}_j=1}(1-x_j) \le k$ |
| **Proximity search** (Fischetti & Monaci, 2014) | Minimize distance to $\bar{x}$ subject to objective $\le f(\bar{x}) - \theta$ |
| **Crossover / guided dives** | Fix variables that agree across several good solutions |
| **DINS, GINS, graph-induced neighborhoods** | Distance- or structure-based freeing |
| **Adaptive LNS in SCIP** (Hendel, 2022) | Bandit-based selection among RINS, RENS, crossover, mutation, local branching, proximity, DINS |

**Local branching constraint** for binary variables:

$$\sum_{j \in B:\, \bar{x}_j = 0} x_j \;+\; \sum_{j \in B:\, \bar{x}_j = 1} (1 - x_j) \;\le\; k$$

This defines a neighborhood within Hamming distance $k$ (e.g., $k = 10$–$20$) **without** fixing specific variables. The solver decides which ones to change.

### 9.3 Structure-Based Freeing (Problem-Aware)

Freeing variables by **structure** often beats random freeing:

| Structure | Free |
|---|---|
| Time-indexed models | A time window (rolling) |
| Multi-plant / multi-region | One or two plants or regions |
| Assignment | All variables for a subset of agents or tasks |
| Network design | Arcs in a geographic area |
| Scheduling | All jobs on two machines (enables exchange) |
| Constraint-based | Variables in a randomly chosen constraint (plus neighbors in the constraint graph) |

### 9.4 Practical Tips

- Set a **time limit per sub-MIP** and a **gap target** (e.g., 0.1–1%).
- **Warm start** with the incumbent (MIP start).
- Tune the neighborhood size so the sub-MIP is **solvable quickly**. A self-adjusting size works well.
- **Fix-and-optimize** with structured windows that cover the full problem systematically is a deterministic special case of MIP-LNS.

---

## 10. CP-Based LNS

Shaw's original LNS used **constraint programming** for repair: fix the non-destroyed part, then run a **limited discrepancy search** or a fail-limited CP search on the rest.

- **CP-SAT (OR-Tools)** runs a **portfolio of LNS workers** in parallel. Each uses different neighborhoods: random variables, random constraints, graph-based, scheduling time windows, relaxation-induced. Workers share the best solution and bounds. This is a major reason for CP-SAT's strength on scheduling and rostering.
- **IBM CP Optimizer** uses LNS with self-adapting neighborhoods as its default search for scheduling.
- **Advantages of CP repair:** strong propagation on scheduling constraints (no-overlap, cumulative); feasibility found quickly in tightly constrained areas.

---

## 11. LNS Variants and Related Methods

| Method | Relationship to LNS |
|---|---|
| **Ruin-and-Recreate** (Schrimpf et al., 2000) | Developed independently; essentially LNS with threshold acceptance |
| **Iterated Local Search (ILS)** | Perturbation + local search; LNS's destroy/repair is a strong perturbation |
| **Variable Neighborhood Search (VNS)** | Systematic change of neighborhood size; LNS with adaptive $q$ is similar |
| **SISR** (Slack Induction by String Removals) | LNS with string removal + blink insertion + SA; state of the art for many VRPs |
| **Hybrid Genetic Search (HGS)** | Genetic algorithm with local search; uses crossover as a large move; complementary to LNS |
| **Kernel search** | MIP-based; solve over a kernel of promising variables with buckets added |
| **POPMUSIC** | Decomposition of a solution into parts; optimizes subsets of parts (LNS-like) |
| **Ejection chains / VLSN** | Exponential neighborhoods explored with polynomial algorithms |
| **Partial optimization metaheuristic** | Solve subproblems exactly over parts of the solution |
| **Destroy-repair in reinforcement learning** | Learned destroy policies (Section 12) |

---

## 12. Learning-Based LNS

Machine learning can improve **destroy selection**, **repair** and **operator scheduling**:

| Approach | Idea | Examples |
|---|---|---|
| **Learned destroy for MIP** | A GNN on the variable–constraint graph predicts which variables to free | Song et al. (2020) "General LNS framework for solving ILPs"; Sonnerat et al. (2021) "Learning a LNS for MIP" (neural diving + neural neighborhood selection); Huang et al. (2023) contrastive learning for LNS (CL-LNS) |
| **Learned repair for routing** | Attention models rebuild partial routes | Hottung & Tierney (2020) "Neural Large Neighborhood Search" |
| **RL operator selection** | Policy chooses destroy/repair operators and $q$ from search state | Deep RL-ALNS variants (e.g., Reijnen et al., 2022) |
| **Bandit-based neighborhoods** | UCB/Thompson sampling over neighborhoods | SCIP ALNS heuristic (Hendel) |
| **Imitation learning** | Learn from "expert" neighborhoods (e.g., local branching outcomes) | CL-LNS, IL-LNS |

**Practical guidance:**

- Learned components help most when you **solve many similar instances**: daily routing, recurring planning, repeated collections allocation.
- Always keep a **classical fallback** (random or related destroy) for robustness.
- Measure gains against a **well-tuned classical ALNS**, not a weak baseline.

---

## 13. Parallel and Distributed LNS

| Strategy | Description |
|---|---|
| **Independent multi-start** | Run separate LNS chains with different seeds; take the best |
| **Cooperative / shared incumbent** | Chains periodically restart from the global best (with probability) |
| **Portfolio** | Different workers use different operators or acceptance settings (CP-SAT style) |
| **Parallel neighborhood evaluation** | Evaluate several destroy/repair pairs concurrently; accept the best |
| **Decomposition-parallel** | Workers own disjoint regions (e.g., route clusters) and repair in parallel; merge |
| **GPU-accelerated** | Batch evaluation of insertion costs (e.g., NVIDIA cuOpt routing heuristics) |

**Caution:** many parallel MIP-LNS workers compete for cores with the sub-MIP solver threads. Set solver `Threads = 1` per worker.

---

## 14. Application Templates

### 14.1 Vehicle Routing (CVRP / VRPTW / PDPTW)

| Element | Choice |
|---|---|
| Representation | List of routes; unassigned pool |
| Destroy | Random, worst (detour cost), Shaw (distance + time), route removal, string removal |
| Repair | Greedy, regret-2/3, blink insertion; time-window feasibility via slack |
| Objective | Distance + vehicle fixed cost + $M \cdot$ unassigned |
| Acceptance | SA or record-to-record |

### 14.2 Machine / Job-Shop Scheduling

| Element | Choice |
|---|---|
| Destroy | Time-window removal, machine-pair removal, critical-path jobs, related jobs (same family / setup) |
| Repair | CP (no-overlap, precedence), list scheduling, insertion by earliest start |
| Objective | Makespan, weighted tardiness, setup cost |

### 14.3 Generalized Assignment / Resource Allocation

| Element | Choice |
|---|---|
| Destroy | Free all tasks of 2–3 agents; free tasks with worst cost/resource ratio; random tasks |
| Repair | Sub-MIP (exact), regret-based greedy |
| Objective | Assignment cost / value with capacity constraints |

### 14.4 Rostering / Workforce Scheduling

| Element | Choice |
|---|---|
| Destroy | Free all shifts of a subset of employees; free a day or week window; free violated soft constraints |
| Repair | CP-SAT or MIP with soft constraint penalties |

### 14.5 Facility Location / Network Design

| Element | Choice |
|---|---|
| Destroy | Close/open sets of facilities in a region; free all assignment variables in a cluster |
| Repair | Sub-MIP; transportation LP for flows |

### 14.6 Bin Packing / Cutting Stock

| Element | Choice |
|---|---|
| Destroy | Empty the least-filled bins; random bins |
| Repair | First-fit decreasing, best-fit; small MIP for a few bins |

---

## 15. Implementation: Runnable ALNS for CVRP in Python

A complete, dependency-free (NumPy only) ALNS for the **capacitated vehicle routing problem**. It includes:

- Random, worst and Shaw (related) removal.
- Greedy and regret-2 insertion.
- Simulated annealing acceptance.
- Roulette-wheel adaptive weights.

```python
"""
ALNS for the Capacitated Vehicle Routing Problem (CVRP).
Pure Python + NumPy. Depot = node 0.
"""
import math
import random
import numpy as np

# ----------------------------------------------------------------------
# Instance
# ----------------------------------------------------------------------
def make_instance(n=60, capacity=100, seed=0):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 100, size=(n + 1, 2))
    coords[0] = [50, 50]                      # depot in the middle
    demand = rng.integers(5, 25, size=n + 1)
    demand[0] = 0
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    return coords, demand, capacity, dist

# ----------------------------------------------------------------------
# Solution helpers
# ----------------------------------------------------------------------
class Solution:
    def __init__(self, routes, unassigned=None):
        self.routes = routes                  # list of lists of customers (no depot)
        self.unassigned = unassigned or []

    def copy(self):
        return Solution([r[:] for r in self.routes], self.unassigned[:])

def route_cost(route, dist):
    if not route:
        return 0.0
    c = dist[0, route[0]] + dist[route[-1], 0]
    for a, b in zip(route[:-1], route[1:]):
        c += dist[a, b]
    return c

def cost(sol, dist, penalty=1e4):
    return sum(route_cost(r, dist) for r in sol.routes) + penalty * len(sol.unassigned)

def route_load(route, demand):
    return int(sum(demand[i] for i in route))

def key(sol):
    return tuple(sorted(tuple(r) for r in sol.routes if r))

# ----------------------------------------------------------------------
# Initial solution: greedy insertion from empty
# ----------------------------------------------------------------------
def initial_solution(n, demand, capacity, dist, rng):
    sol = Solution([], list(range(1, n + 1)))
    return greedy_insert(sol, demand, capacity, dist, rng)

# ----------------------------------------------------------------------
# Destroy operators
# ----------------------------------------------------------------------
def _remove(sol, customers):
    removed = set(customers)
    sol.routes = [[c for c in r if c not in removed] for r in sol.routes]
    sol.routes = [r for r in sol.routes if r]
    sol.unassigned.extend(customers)
    return sol

def random_removal(sol, q, dist, demand, rng):
    sol = sol.copy()
    customers = [c for r in sol.routes for c in r]
    return _remove(sol, rng.sample(customers, min(q, len(customers))))

def worst_removal(sol, q, dist, demand, rng, p=3):
    sol = sol.copy()
    removed = []
    for _ in range(q):
        savings = []
        for r in sol.routes:
            for idx, c in enumerate(r):
                prev = 0 if idx == 0 else r[idx - 1]
                nxt = 0 if idx == len(r) - 1 else r[idx + 1]
                savings.append((dist[prev, c] + dist[c, nxt] - dist[prev, nxt], c))
        if not savings:
            break
        savings.sort(reverse=True)
        pick = savings[int(rng.random() ** p * len(savings))][1]
        _remove(sol, [pick])
        removed.append(pick)
    return sol

def shaw_removal(sol, q, dist, demand, rng, p=6):
    sol = sol.copy()
    customers = [c for r in sol.routes for c in r]
    if not customers:
        return sol
    route_of = {c: k for k, r in enumerate(sol.routes) for c in r}
    dmax = dist.max()
    qmax = max(demand.max(), 1)
    removed = [rng.choice(customers)]
    while len(removed) < min(q, len(customers)):
        ref = rng.choice(removed)
        cand = [c for c in customers if c not in removed]
        rel = sorted(
            cand,
            key=lambda c: dist[ref, c] / dmax
            + 0.5 * abs(int(demand[ref]) - int(demand[c])) / qmax
            + 0.3 * (route_of[ref] != route_of[c]),
        )
        removed.append(rel[int(rng.random() ** p * len(rel))])
    return _remove(sol, removed)

# ----------------------------------------------------------------------
# Repair operators
# ----------------------------------------------------------------------
def _best_insertions(c, sol, demand, capacity, dist):
    """Return list of (delta_cost, route_index, position) per route (best position in each)."""
    options = []
    for k, r in enumerate(sol.routes):
        if route_load(r, demand) + demand[c] > capacity:
            continue
        best = (math.inf, k, 0)
        for pos in range(len(r) + 1):
            prev = 0 if pos == 0 else r[pos - 1]
            nxt = 0 if pos == len(r) else r[pos]
            delta = dist[prev, c] + dist[c, nxt] - dist[prev, nxt]
            if delta < best[0]:
                best = (delta, k, pos)
        options.append(best)
    # option: open a new route
    options.append((dist[0, c] + dist[c, 0], len(sol.routes), 0))
    options.sort()
    return options

def _apply(sol, c, k, pos):
    if k == len(sol.routes):
        sol.routes.append([c])
    else:
        sol.routes[k].insert(pos, c)

def greedy_insert(sol, demand, capacity, dist, rng):
    sol = sol.copy()
    pool = sol.unassigned[:]
    rng.shuffle(pool)
    sol.unassigned = []
    while pool:
        best = None
        for c in pool:
            d, k, pos = _best_insertions(c, sol, demand, capacity, dist)[0]
            if best is None or d < best[0]:
                best = (d, c, k, pos)
        _, c, k, pos = best
        _apply(sol, c, k, pos)
        pool.remove(c)
    return sol

def regret_insert(sol, demand, capacity, dist, rng, k_regret=2):
    sol = sol.copy()
    pool = sol.unassigned[:]
    sol.unassigned = []
    while pool:
        best = None
        for c in pool:
            opts = _best_insertions(c, sol, demand, capacity, dist)
            regret = sum(opts[h][0] - opts[0][0] for h in range(1, min(k_regret, len(opts))))
            score = (regret, -opts[0][0])
            if best is None or score > best[0]:
                best = (score, c, opts[0][1], opts[0][2])
        _, c, k, pos = best
        _apply(sol, c, k, pos)
        pool.remove(c)
    return sol

# ----------------------------------------------------------------------
# ALNS main loop
# ----------------------------------------------------------------------
def alns(n=60, iters=3000, seed=1, capacity=100):
    coords, demand, capacity, dist = make_instance(n=n, capacity=capacity, seed=seed)
    rng = random.Random(seed)

    destroy_ops = [random_removal, worst_removal, shaw_removal]
    repair_ops = [greedy_insert, regret_insert]
    w_d = [1.0] * len(destroy_ops)
    w_r = [1.0] * len(repair_ops)
    sigma = (33, 9, 13, 0)          # new best, better, accepted, rejected
    lam = 0.8                        # weight decay (per-iteration update)

    current = initial_solution(n, demand, capacity, dist, rng)
    best = current.copy()
    f_cur = f_best = cost(current, dist)

    # SA temperature: accept 5% worse with prob 0.5 at start
    T = -0.05 * f_cur / math.log(0.5)
    T_end = 0.01
    alpha = (T_end / T) ** (1.0 / iters)
    seen = {key(current)}

    for it in range(iters):
        di = rng.choices(range(len(destroy_ops)), weights=w_d)[0]
        ri = rng.choices(range(len(repair_ops)), weights=w_r)[0]
        q = rng.randint(max(2, int(0.1 * n)), max(3, int(0.3 * n)))

        cand = destroy_ops[di](current, q, dist, demand, rng)
        cand = repair_ops[ri](cand, demand, capacity, dist, rng)
        f_cand = cost(cand, dist)
        k = key(cand)

        if f_cand < f_best - 1e-9:
            best, f_best = cand.copy(), f_cand
            current, f_cur = cand, f_cand
            s = sigma[0]
        elif f_cand < f_cur - 1e-9:
            current, f_cur = cand, f_cand
            s = sigma[1] if k not in seen else sigma[3]
        elif rng.random() < math.exp(-(f_cand - f_cur) / max(T, 1e-12)):
            current, f_cur = cand, f_cand
            s = sigma[2] if k not in seen else sigma[3]
        else:
            s = sigma[3]
        seen.add(k)

        w_d[di] = lam * w_d[di] + (1 - lam) * s
        w_r[ri] = lam * w_r[ri] + (1 - lam) * s
        w_d = [max(w, 0.1) for w in w_d]      # keep every operator selectable
        w_r = [max(w, 0.1) for w in w_r]
        T *= alpha

        if it % 500 == 0:
            print(f"iter {it:5d}  current {f_cur:8.2f}  best {f_best:8.2f}  T {T:7.3f}")

    print("Final best cost:", round(f_best, 2), "| routes:", len(best.routes))
    print("Destroy weights:", [round(w, 2) for w in w_d])
    print("Repair weights:", [round(w, 2) for w in w_r])
    # feasibility check
    assert all(route_load(r, demand) <= capacity for r in best.routes)
    assert sorted(c for r in best.routes for c in r) == list(range(1, n + 1))
    return best, f_best

if __name__ == "__main__":
    alns(n=60, iters=3000, seed=1)
```

**Extending it:**

- Add **local search** (2-opt within routes, relocate between routes) after repair. This is often a large gain.
- Add **time windows**: store arrival times and forward slack per position; check feasibility in $O(1)$.
- Replace the roulette wheel with **segment-based updates** or **UCB bandits**.
- Use the [`alns`](https://github.com/N-Wouda/ALNS) Python package for a well-tested framework with many acceptance and selection schemes.

---

## 16. MIP-Based LNS Template (Pyomo / gurobipy Style)

```python
import random
import gurobipy as gp
from gurobipy import GRB

def mip_lns(model, int_vars, groups, time_per_sub=5.0, iters=200,
            free_frac=0.2, seed=0):
    """
    model:     gurobipy model with an incumbent available (run an initial solve first)
    int_vars:  list of integer/binary Vars
    groups:    dict group_name -> list of Vars (structure-based neighborhoods,
               e.g., per region, per time window, per agent)
    """
    rng = random.Random(seed)
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_per_sub
    best_obj = model.ObjVal
    incumbent = {v: v.X for v in int_vars}
    lb_orig = {v: v.LB for v in int_vars}
    ub_orig = {v: v.UB for v in int_vars}

    for it in range(iters):
        # --- destroy: choose neighborhood (structure-based or random) ---
        if rng.random() < 0.7:
            chosen = rng.sample(list(groups), k=max(1, int(free_frac * len(groups))))
            free = {v for g in chosen for v in groups[g]}
        else:
            free = set(rng.sample(int_vars, k=int(free_frac * len(int_vars))))

        # --- fix all other integer variables at incumbent values ---
        for v in int_vars:
            if v in free:
                v.LB, v.UB = lb_orig[v], ub_orig[v]
            else:
                v.LB = v.UB = incumbent[v]
            v.Start = incumbent[v]                 # warm start

        # --- repair: solve sub-MIP ---
        model.optimize()
        if model.SolCount > 0 and model.ObjVal < best_obj - 1e-6:
            best_obj = model.ObjVal
            incumbent = {v: v.X for v in int_vars}
            free_frac = max(0.05, free_frac * 0.95)     # intensify slightly
        elif model.Status == GRB.TIME_LIMIT:
            free_frac = max(0.05, free_frac * 0.9)      # neighborhood too big
        else:
            free_frac = min(0.6, free_frac * 1.1)       # solved fast: enlarge

    # restore bounds
    for v in int_vars:
        v.LB, v.UB = lb_orig[v], ub_orig[v]
    return incumbent, best_obj
```

**Local branching version:** instead of fixing variables, add a temporary constraint and remove it after the solve:

```python
B = [v for v in int_vars if v.VType == GRB.BINARY]
lb_expr = gp.quicksum(v if incumbent[v] < 0.5 else (1 - v) for v in B)
c = model.addConstr(lb_expr <= k, name="local_branch")
model.optimize()
model.remove(c)
```

---

## 17. Parameter Tuning and Experimental Design

### 17.1 Typical Parameter Ranges

| Parameter | Typical range | Notes |
|---|---|---|
| Destroy size $q$ | 10–40% of $n$ (capped, e.g., 30–100) | Most important parameter |
| Randomization $p$ (worst/Shaw) | 3–9 | Higher = more deterministic |
| Scores $(\sigma_1,\sigma_2,\sigma_3,\sigma_4)$ | (33, 9, 13, 0) or (25, 5, 1, 0) | Relative magnitudes matter |
| Reaction factor $\rho$ / decay $\lambda$ | 0.1 / 0.8 | |
| Segment length | 50–100 iterations | Segment-based updates |
| SA start: worse-by $w$ accepted with prob $p_0$ | $w = 0.05$, $p_0 = 0.5$ | |
| SA cooling $\alpha$ | 0.9997–0.99975 per iteration | Or computed from $T_{\text{end}}$ |
| RRT threshold $\delta$ | 0.5–5% | |
| Iterations | 10⁴–10⁵ (heuristic repair); 10²–10³ (MIP repair) | |
| Sub-MIP time limit | 1–30 s | Depends on instance size |

### 17.2 Tuning Tools and Practices

- **Automatic configuration:** irace, SMAC, Optuna, ParamILS.
- **Separate training and test instances.** Don't tune on the evaluation set.
- **Multiple seeds:** report mean, best and standard deviation over at least 10 runs.
- **Ablation:** remove one operator or component at a time to measure its contribution. Often several operators can be dropped.
- **Time-to-target plots** and **performance profiles** for comparisons.
- **Compare against strong baselines:** a MIP solver with a time limit, OR-Tools, HGS/PyVRP, Hexaly.

---

## 18. Software and Libraries

| Tool | Language | Notes |
|---|---|---|
| **alns** (N. Wouda) | Python | General ALNS framework; many acceptance/selection schemes (SA, RRT, late acceptance; roulette, bandits, MAB) |
| **PyVRP** | Python/C++ | State-of-the-art HGS for VRP; good baseline |
| **OR-Tools CP-SAT** | C++/Python/Java/C# | Built-in parallel LNS portfolio |
| **OR-Tools Routing** | C++/Python | Guided local search + LNS operators |
| **SCIP** | C | ALNS heuristic with RINS, RENS, crossover, local branching, DINS, proximity |
| **Gurobi / CPLEX / Xpress** | — | Built-in RINS, local branching, solution improvement mode (e.g., Gurobi `ImproveStartTime`, CPLEX solution polishing) |
| **Hexaly** | Multiple | Commercial; LNS-style local search engine |
| **Timefold (OptaPlanner)** | Java/Python | Ruin-and-recreate moves for planning problems |
| **jsprit** | Java | Ruin-and-recreate VRP library |
| **VROOM** | C++ | Fast VRP with local search |
| **NVIDIA cuOpt** | Python/C++ | GPU routing heuristics |

---

## 19. Pitfalls and Best Practices

| Pitfall | Fix |
|---|---|
| Slow iterations (full cost recomputation) | Incremental (delta) evaluation; cache route costs and insertion costs |
| Repair too weak | Add regret-$k$; add local search after repair; use exact repair for small neighborhoods |
| Destroy too small/large | Tune $q$; use random ranges; adapt by improvement rate |
| Only one operator pair | Add at least one diversifying and one intensifying destroy |
| Cycling (re-finding same solutions) | Randomization ($y^p$); hash visited solutions; noise in repair |
| Premature convergence | Permissive acceptance early (SA); restarts from best with probability |
| Infeasibility in tight problems | Penalized unassigned elements; exact repair; constraint-based destroy |
| ALNS weights collapse | Floor on weights; reaction factor not too high |
| Over-engineering the adaptive layer | Ablate: the adaptive layer often adds little; focus on operators |
| No quality measure | Compute lower bounds (LP, Lagrangian) to report the optimality gap |
| Sub-MIP timeouts | Self-adjusting neighborhood size; `Threads = 1` per worker |

**Best-practice checklist:**

1. Start with a **simple LNS**: random + related destroy, greedy + regret repair, RRT or SA acceptance.
2. Get **fast incremental evaluation** working before adding sophistication.
3. Add **local search** after repair.
4. Add operators **one at a time**, measuring each with ablation.
5. Use **exact repair** (MIP/CP) when the subproblem is small and the constraints are complex.
6. Report results over **multiple seeds** with **lower bounds** where possible.

---

## 20. Applications in Auto Finance

| Problem | LNS design |
|---|---|
| **Collections treatment assignment** (capacity, contact rules, budgets) | Destroy: free all accounts in a delinquency bucket or region, or free accounts assigned to an over-used channel. Repair: sub-MIP / LP assignment with capacity constraints |
| **Remarketing: vehicle → auction lane → week** | Destroy: free all vehicles of one model family (price-impact interactions) or one region. Repair: assignment MIP with concave price impact (piecewise linear) |
| **Repossession agent routing / field operations** | Standard VRPTW ALNS: Shaw removal by geography + time windows; regret insertion |
| **ABS pool selection** (concentration limits) | Destroy: remove receivables from the most-binding concentration bucket. Repair: knapsack/MIP to refill pool to target balance |
| **Rate-grid optimization with business rules** | Destroy: free rate cells for one credit tier or term band (and adjacent cells for monotonicity). Repair: sub-MIP over discrete rate grid |
| **F&I / ancillary rate cards** | Destroy: free price cells for one product × vehicle class. Repair: sub-MIP with loss-ratio and monotonicity constraints |
| **Contact center rostering** | CP-SAT LNS: free shifts of a subset of agents or a day window |
| **Dealer audit scheduling** | Destroy: remove audits in a territory/week; repair: insertion with auditor capacity and risk priorities |

**Why LNS fits here:** these problems are large, have many business rules and need good solutions within fixed time windows (overnight batch or intraday). MIP-based LNS with **structure-based neighborhoods** (by segment, region, time) works well on top of the existing MIP models, and Lagrangian bounds measure how far from optimal the result is.

---

## 21. Further Reading

**Foundational:**

- Shaw, P. (1998). *Using Constraint Programming and Local Search Methods to Solve Vehicle Routing Problems.* CP 1998, LNCS 1520.
- Schrimpf, G., Schneider, J., Stamm-Wilbrandt, H., Dueck, G. (2000). *Record Breaking Optimization Results Using the Ruin and Recreate Principle.* Journal of Computational Physics 159.
- Ropke, S., Pisinger, D. (2006). *An Adaptive Large Neighborhood Search Heuristic for the Pickup and Delivery Problem with Time Windows.* Transportation Science 40(4).
- Pisinger, D., Ropke, S. (2007). *A General Heuristic for Vehicle Routing Problems.* Computers & Operations Research 34(8).
- Pisinger, D., Ropke, S. (2010/2019). *Large Neighborhood Search.* In Handbook of Metaheuristics (Gendreau & Potvin, eds.). Springer.
- Ahuja, R. K., Ergun, Ö., Orlin, J. B., Punnen, A. P. (2002). *A Survey of Very Large-Scale Neighborhood Search Techniques.* Discrete Applied Mathematics 123.

**MIP-based LNS:**

- Fischetti, M., Lodi, A. (2003). *Local Branching.* Mathematical Programming 98.
- Danna, E., Rothberg, E., Le Pape, C. (2005). *Exploring Relaxation Induced Neighborhoods to Improve MIP Solutions.* Mathematical Programming 102.
- Fischetti, M., Monaci, M. (2014). *Proximity Search for 0-1 Mixed-Integer Convex Programming.* Journal of Heuristics 20.
- Hendel, G. (2022). *Adaptive Large Neighborhood Search for Mixed Integer Programming.* Mathematical Programming Computation 14.

**Analyses and modern variants:**

- Santini, A., Ropke, S., Hvattum, L. M. (2018). *A Comparison of Acceptance Criteria for the Adaptive Large Neighbourhood Search Metaheuristic.* Journal of Heuristics 24.
- Christiaens, J., Vanden Berghe, G. (2020). *Slack Induction by String Removals for Vehicle Routing Problems.* Transportation Science 54(2).
- Turkeš, R., Sörensen, K., Hvattum, L. M. (2021). *Meta-analysis of Metaheuristics: Quantifying the Effect of Adaptiveness in Adaptive Large Neighborhood Search.* EJOR 292(2).
- Mara, S. T. W., Norcahyo, R., Jodiawan, P., Lusiantoro, L., Rifai, A. P. (2022). *A Survey of Adaptive Large Neighborhood Search Algorithms and Applications.* Computers & Operations Research 146.

**Learning-based LNS:**

- Hottung, A., Tierney, K. (2020). *Neural Large Neighborhood Search for the Capacitated Vehicle Routing Problem.* ECAI 2020.
- Song, J., Lanka, R., Yue, Y., Dilkina, B. (2020). *A General Large Neighborhood Search Framework for Solving Integer Linear Programs.* NeurIPS 2020.
- Sonnerat, N., Wang, P., Ktena, I., Bartunov, S., Nair, V. (2021). *Learning a Large Neighborhood Search Algorithm for Mixed Integer Programs.* arXiv:2107.10201.
- Huang, T., Ferber, A., Tian, Y., Dilkina, B., Steiner, B. (2023). *Searching Large Neighborhoods for Integer Linear Programs with Contrastive Learning.* ICML 2023.
