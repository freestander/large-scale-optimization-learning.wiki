# Decomposition Algorithms in Mathematical Optimization: A Comprehensive Guide

Decomposition algorithms split a large optimization problem into a **master problem** that coordinates and **subproblems** that are easier, often independent and parallelizable. They work when the problem has *structure*: a small number of **complicating constraints** that tie otherwise independent blocks together, or a small number of **complicating variables** that, once fixed, make the rest easy.

This guide covers:

- The theory of each method.
- Step-by-step algorithms.
- Acceleration techniques.
- Worked examples.
- Python/Pyomo-style implementation templates.
- How to choose the right method.

## Table of Contents

- [1. Why Decompose?](#1-why-decompose)
- [2. Recognizing Decomposable Structure](#2-recognizing-decomposable-structure)
- [3. Lagrangian Relaxation and Lagrangian Decomposition](#3-lagrangian-relaxation-and-lagrangian-decomposition)
- [4. Dantzig–Wolfe Decomposition and Column Generation](#4-dantzigwolfe-decomposition-and-column-generation)
- [5. Branch-and-Price](#5-branch-and-price)
- [6. Benders Decomposition](#6-benders-decomposition)
- [7. Benders Variants](#7-benders-variants)
- [8. Relationships Between the Methods](#8-relationships-between-the-methods)
- [9. Augmented Lagrangian, ADMM and Progressive Hedging](#9-augmented-lagrangian-admm-and-progressive-hedging)
- [10. Cross Decomposition and Hybrid Schemes](#10-cross-decomposition-and-hybrid-schemes)
- [11. Decomposition for Stochastic Programming](#11-decomposition-for-stochastic-programming)
- [12. Heuristic and Temporal Decomposition](#12-heuristic-and-temporal-decomposition)
- [13. Implementation Templates](#13-implementation-templates)
- [14. Software Support](#14-software-support)
- [15. Method Selection Guide](#15-method-selection-guide)
- [16. Common Pitfalls and Debugging](#16-common-pitfalls-and-debugging)
- [17. Applications in Auto Finance and Industry](#17-applications-in-auto-finance-and-industry)
- [18. Further Reading](#18-further-reading)

---

## 1. Why Decompose?

| Motivation | Explanation |
|---|---|
| **Size** | The full model doesn't fit in memory or solves too slowly |
| **Stronger bounds** | Reformulations (e.g., Dantzig–Wolfe) give LP bounds much tighter than the compact LP relaxation |
| **Symmetry removal** | Identical blocks (e.g., identical vehicles) cause huge symmetry in compact MIPs; set-partitioning reformulations remove it |
| **Exponential formulations** | Some models only exist with exponentially many variables (routes, patterns, schedules) or constraints (subtour elimination, Benders cuts) |
| **Parallelism** | Independent subproblems solve in parallel |
| **Specialized subproblems** | Subproblems may have fast dedicated algorithms (shortest path, knapsack, dynamic programming) |
| **Organizational / data separation** | Blocks may belong to different units, regions or agents |

**The core trade-off:** decomposition replaces one hard solve with many easier solves plus iterations. It pays off only when the structure is strong and convergence is managed well.

---

## 2. Recognizing Decomposable Structure

### 2.1 Block-Angular Structure (Complicating Constraints)

Independent blocks linked by a few **linking constraints**: use **Lagrangian relaxation** or **Dantzig–Wolfe / column generation**.

$$\begin{bmatrix}
A_1 & A_2 & \cdots & A_K \\
B_1 & & & \\
& B_2 & & \\
& & \ddots & \\
& & & B_K
\end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_K \end{bmatrix}
\quad
\begin{matrix} \leftarrow \text{linking rows} \\ \leftarrow \text{block 1} \\ \leftarrow \text{block 2} \\ \\ \leftarrow \text{block } K \end{matrix}$$

### 2.2 Dual Block-Angular Structure (Complicating Variables)

A few **linking variables** $y$ appear in every block: use **Benders decomposition**.

$$\begin{bmatrix}
T_1 & W_1 & & \\
T_2 & & W_2 & \\
\vdots & & & \ddots \\
T_K & & & & W_K
\end{bmatrix}
\begin{bmatrix} y \\ x_1 \\ \vdots \\ x_K \end{bmatrix}$$

### 2.3 Both: Doubly Bordered Block-Diagonal (Arrowhead)

Both linking constraints and linking variables: use **cross decomposition**, nested decomposition, or **Lagrangian decomposition** (variable splitting).

```mermaid
flowchart TD
    Q[Look at constraint matrix] --> A{Few constraints link independent blocks?}
    A -- Yes --> LR[Lagrangian Relaxation / Dantzig-Wolfe / Column Generation]
    A -- No --> B{Few variables link otherwise independent blocks?}
    B -- Yes --> BD[Benders Decomposition]
    B -- No --> C{Both?}
    C -- Yes --> CD[Cross decomposition / Lagrangian decomposition / Nested]
    C -- No --> D{Exponentially many variables or constraints naturally?}
    D -- Variables --> CG[Column Generation]
    D -- Constraints --> CUT[Cutting planes / Branch-and-Cut]
    D -- No --> MONO[Solve monolithically]
```

**Typical complicating elements:**

| Problem | Complicating constraints | Complicating variables |
|---|---|---|
| Vehicle routing | Each customer visited once | — |
| Crew scheduling | Each flight covered | — |
| Facility location | Customer demand satisfaction | Open/close decisions |
| Network design | — | Arc capacity installation |
| Two-stage stochastic | — | First-stage decisions |
| Unit commitment | Demand balance, reserves | — |
| Multi-commodity flow | Shared arc capacities | — |
| Production planning (multi-plant) | Shared resources/demand | — |

---

## 3. Lagrangian Relaxation and Lagrangian Decomposition

### 3.1 Setup

Consider

$$z^\star = \min_x \lbrace c^\top x \;:\; Ax \ge b \;\; (\text{complicating}),\;\; x \in X \rbrace$$

where $X = \lbrace x : Dx \ge d,\; x \in \mathbb{Z}^{n_1}\times\mathbb{R}^{n_2}\rbrace$ is "easy" (often separable into blocks).

### 3.2 Lagrangian Relaxation

Move the complicating constraints into the objective with multipliers $\lambda \ge 0$:

$$L(\lambda) = \min_{x \in X} \; c^\top x + \lambda^\top (b - Ax)$$

**Weak duality:** $L(\lambda) \le z^\star$ for every $\lambda \ge 0$.

**Lagrangian dual:**

$$z_{LD} = \max_{\lambda \ge 0} L(\lambda)$$

**Key properties:**

- $L(\lambda)$ is **concave and piecewise linear** (the minimum of affine functions of $\lambda$). It is **nonsmooth**.
- If $x^\lambda$ solves the inner problem, then $g = b - Ax^\lambda$ is a **subgradient** of $L$ at $\lambda$.
- **Bound strength (Geoffrion, 1974):**

$$z_{LP} \;\le\; z_{LD} = \min \lbrace c^\top x : Ax \ge b,\; x \in \text{conv}(X)\rbrace \;\le\; z^\star$$

- **Integrality property:** if $\text{conv}(X) = \lbrace x : Dx \ge d\rbrace$ (the subproblem LP is already integral, e.g. shortest path, assignment), then $z_{LD} = z_{LP}$, with **no bound improvement**. You still get decomposition and speed benefits, but no tighter bound. Choose relaxations whose subproblems do *not* have this property when you want stronger bounds.

### 3.3 Decomposition by Relaxing Linking Constraints

If $X = X_1 \times \dots \times X_K$ and $A x = \sum_k A_k x_k$, then

$$L(\lambda) = \lambda^\top b + \sum_{k=1}^K \min_{x_k \in X_k} (c_k - A_k^\top \lambda)^\top x_k$$

The $K$ subproblems are **independent** and can be solved in parallel.

**Economic interpretation:** $\lambda$ are **prices** on shared resources. Each block optimizes against the prices, and the coordinator adjusts prices until supply and demand balance.

### 3.4 Lagrangian Decomposition (Variable Splitting)

When a problem has two "easy" constraint families $X_1$ and $X_2$ whose intersection is hard:

$$\min \lbrace c^\top x : x \in X_1 \cap X_2\rbrace$$

**duplicate** the variables, $x = y$, and dualize the copy constraint:

$$L(\mu) = \min_{x \in X_1} (c - \mu)^\top x \;+\; \min_{y \in X_2} \mu^\top y$$

**Bound (Guignard & Kim, 1987):**

$$z_{LDec} = \min \lbrace c^\top x : x \in \text{conv}(X_1) \cap \text{conv}(X_2)\rbrace$$

This is **at least as strong** as relaxing either constraint family alone.

**Example:** in the generalized assignment problem, split into a knapsack copy (capacity per agent) and an assignment copy (each job assigned once).

### 3.5 Solving the Lagrangian Dual

#### (a) Subgradient Method

$$\lambda^{k+1} = \max\Big(0,\; \lambda^k + t_k\, g^k\Big), \qquad g^k = b - A x^{\lambda^k}$$

**Polyak step size** (most common in practice):

$$t_k = \theta_k \,\frac{\overline{z} - L(\lambda^k)}{\lVert g^k\rVert^2}, \qquad 0 < \theta_k \le 2$$

where $\overline{z}$ is the best known upper bound (feasible solution value).

**Practical rules:**

- Start with $\theta = 2$ and halve it after $N$ iterations without improvement.
- Converges at $O(1/\sqrt{k})$ in theory. It is simple and robust, but **zig-zags**.
- Stop when the gap is small, $\theta$ is tiny, or after an iteration limit.

#### (b) Bundle Methods

- Keep a *bundle* of past cuts $L(\lambda) \le L(\lambda^j) + (g^j)^\top(\lambda - \lambda^j)$ and solve a **proximal** master:

$$\lambda^{k+1} = \arg\max_{\lambda \ge 0} \; \min_{j \in \mathcal{B}} \big[L(\lambda^j) + (g^j)^\top(\lambda - \lambda^j)\big] - \frac{1}{2t}\lVert \lambda - \hat{\lambda}\rVert^2$$

- **Serious steps** move the stability center $\hat{\lambda}$; **null steps** only add cuts.
- Much more stable than subgradient methods. Provides primal information (convex combinations of $x^{\lambda^j}$).

#### (c) Cutting-Plane (Kelley) Method

The bundle method without the proximal term. This is exactly **Dantzig–Wolfe column generation on the dual** (Section 8). Unstable without stabilization.

#### (d) Volume Algorithm

A subgradient variant that also produces approximate **primal** solutions (convex combinations). Useful for getting fractional primal solutions for rounding.

### 3.6 Lagrangian Heuristics

The relaxed solution $x^\lambda$ usually violates $Ax \ge b$. **Repair** it:

1. Fix the parts of $x^\lambda$ that satisfy the constraints.
2. Greedily fix violated linking constraints (cheapest repairs based on reduced costs).
3. Improve with local search.

This gives upper bounds $\overline{z}$ that feed back into the Polyak step size.

### 3.7 Algorithm Summary

```mermaid
flowchart TD
    S[Initialize λ ≥ 0, UB = +∞, LB = -∞] --> SUB[Solve separable subproblems for x^λ]
    SUB --> LB2[LB = max LB, L λ]
    LB2 --> HEU[Lagrangian heuristic: repair x^λ → feasible x̄]
    HEU --> UB2[UB = min UB, c'x̄]
    UB2 --> CHK{Gap UB-LB small or step tiny?}
    CHK -- Yes --> STOP[Stop: return x̄, bound LB]
    CHK -- No --> UPD[Update λ: subgradient / bundle]
    UPD --> SUB
```

### 3.8 Worked Example: Capacitated Facility Location

$$\begin{aligned}
\min \quad & \sum_i f_i y_i + \sum_{i,j} c_{ij} x_{ij} \\
\text{s.t.} \quad & \sum_i x_{ij} = 1 && \forall j \;\; (\text{demand: relax with } \lambda_j) \\
& \sum_j d_j x_{ij} \le s_i y_i && \forall i \;\; (\text{capacity}) \\
& x_{ij} \le y_i, \;\; x_{ij} \ge 0, \;\; y_i \in \lbrace 0,1\rbrace
\end{aligned}$$

Relaxing the demand constraints gives, for each facility $i$:

$$\min_{y_i, x_{i\cdot}} \; f_i y_i + \sum_j (c_{ij} - \lambda_j) x_{ij} \quad \text{s.t.} \quad \sum_j d_j x_{ij} \le s_i y_i$$

Solve this by computing a **continuous knapsack** over customers with negative reduced cost $c_{ij} - \lambda_j < 0$. Open facility $i$ if $f_i$ + knapsack value < 0. Each facility's subproblem is independent: $O(n\log n)$ each.

---

## 4. Dantzig–Wolfe Decomposition and Column Generation

### 4.1 Minkowski–Weyl Reformulation

For a bounded polyhedron $X_k = \lbrace x_k : D_k x_k \ge d_k\rbrace$ with extreme points $\lbrace x_k^p\rbrace_{p \in P_k}$, every point is a convex combination:

$$x_k = \sum_{p \in P_k} \lambda_k^p \, x_k^p, \qquad \sum_{p} \lambda_k^p = 1, \qquad \lambda_k^p \ge 0$$

(For unbounded polyhedra, add extreme rays with nonnegative weights.)

### 4.2 Master Problem

Substitute into the original problem:

$$\begin{aligned}
\text{(MP)} \quad \min_{\lambda} \quad & \sum_k \sum_{p \in P_k} (c_k^\top x_k^p)\, \lambda_k^p \\
\text{s.t.} \quad & \sum_k \sum_{p \in P_k} (A_k x_k^p)\, \lambda_k^p \ge b && (\text{duals } \pi) \\
& \sum_{p \in P_k} \lambda_k^p = 1 \quad \forall k && (\text{convexity, duals } \mu_k) \\
& \lambda_k^p \ge 0
\end{aligned}$$

- MP has few rows (linking + $K$ convexity) but **exponentially many columns**.
- For integer problems, using extreme points of $\text{conv}(X_k \cap \mathbb{Z}^n)$ (**convexification**) gives the **Lagrangian dual bound** $z_{LD}$. This can be much tighter than $z_{LP}$.
- For **identical blocks** (e.g., identical vehicles), aggregate: $\sum_p \lambda^p = K$, removing symmetry.

### 4.3 Column Generation

Solve the **Restricted Master Problem (RMP)** with a subset of columns, then ask: *is there a column with negative reduced cost?*

**Pricing subproblem** for block $k$:

$$\bar{c}_k = \min_{x_k \in X_k} \; (c_k - A_k^\top \pi)^\top x_k - \mu_k$$

- If $\bar{c}_k < 0$: add the column $(c_k^\top x_k^\star, A_k x_k^\star)$ to the RMP.
- If $\bar{c}_k \ge 0$ for all $k$: the RMP solution is **optimal** for the full master LP.

```mermaid
sequenceDiagram
    participant RMP as Restricted Master LP
    participant PR as Pricing Subproblems k=1..K
    RMP->>RMP: Solve LP with current columns
    RMP->>PR: Send duals π, μ_k
    PR->>PR: Solve min reduced cost (parallel over k)
    alt some reduced cost < 0
        PR->>RMP: Add negative reduced-cost columns
    else all reduced costs ≥ 0
        PR->>RMP: LP optimal — stop
    end
```

### 4.4 Bounds During Column Generation

- **Upper bound (for minimization):** the RMP objective $z_{RMP}$. It decreases monotonically.
- **Lagrangian lower bound** (available every iteration):

$$z_{LB} = z_{RMP} + \sum_k \bar{c}_k \quad \text{(with } \kappa \text{ identical blocks: } z_{RMP} + \kappa\,\bar{c}\text{)}$$

- **Early termination:** stop when $z_{RMP} - z_{LB} < \varepsilon$. When the objective is integral, stop when $\lceil z_{LB}\rceil \ge z_{RMP}$ (rounded up).

### 4.5 Classic Example: Cutting Stock (Gilmore–Gomory)

Cut rolls of width $W$ into pieces of width $w_i$ with demand $d_i$, minimizing the number of rolls used.

- **Column = cutting pattern** $p$, with $a_{ip}$ pieces of type $i$.
- **Master:**

$$\min \sum_p \lambda_p \quad \text{s.t.} \quad \sum_p a_{ip} \lambda_p \ge d_i \;\; \forall i, \;\; \lambda_p \ge 0 \text{ (integer)}$$

- **Pricing = integer knapsack:**

$$\max_{a \in \mathbb{Z}_+^n} \sum_i \pi_i a_i \quad \text{s.t.} \quad \sum_i w_i a_i \le W$$

  If the optimum is $> 1$, the pattern has reduced cost $1 - \sum_i \pi_i a_i < 0$; add it.

### 4.6 Classic Example: Vehicle Routing (Set Partitioning)

- **Column = feasible route** $r$ (respects capacity, time windows), cost $c_r$, with $a_{ir} = 1$ if it visits customer $i$.
- **Master:**

$$\min \sum_r c_r \lambda_r \quad \text{s.t.} \quad \sum_r a_{ir} \lambda_r = 1 \;\; \forall i, \;\; \sum_r \lambda_r \le K$$

- **Pricing = Elementary Shortest Path Problem with Resource Constraints (ESPPRC)** on arc costs $c_{ij} - \pi_i$. Solved with **labeling algorithms** (dynamic programming with dominance rules).
- **Relaxations for tractability:** ng-routes, $q$-routes; elementarity relaxed but bound preserved approximately.
- **State of the art:** branch-cut-and-price with subset-row cuts, rounded capacity cuts and bidirectional labeling (e.g., VRPSolver).

### 4.7 Convergence Issues and Acceleration

| Issue | Symptom | Remedies |
|---|---|---|
| **Tailing-off** | Many iterations with tiny objective improvement | Early termination with Lagrangian bound; dual stabilization |
| **Dual oscillation** | Duals jump wildly between iterations | **Stabilization**: boxstep, proximal (du Merle), Wentges smoothing, in–out (Ben Amor et al.) |
| **Degeneracy** | RMP is highly primal-degenerate (set partitioning) | Dual-optimal inequalities, perturbation, improved primal simplex |
| **Heading-in** | Poor early duals, useless columns | Good initial columns (heuristic solutions), artificial variables with big-M (Farkas pricing) |
| **Expensive pricing** | Exact pricing dominates time | Heuristic pricing first, exact only to prove optimality; partial pricing; multiple columns per iteration |
| **Column pool growth** | RMP becomes slow | Remove columns with large positive reduced cost for a while |

**Wentges smoothing** (simple and effective):

$$\tilde{\pi}^k = \alpha \,\hat{\pi} + (1-\alpha)\, \pi^k_{RMP}, \qquad \alpha \in [0, 1)$$

Price with $\tilde{\pi}$. If the column found doesn't have a negative reduced cost under the true RMP duals (a **mis-pricing**), reduce $\alpha$.

### 4.8 Farkas Pricing (Infeasible RMP)

If the RMP is infeasible, use the dual ray (Farkas multipliers) $\pi^F$ and solve

$$\min_{x_k \in X_k} \; -(A_k^\top \pi^F)^\top x_k - \mu_k^F$$

to generate columns that move toward feasibility. An alternative is to add artificial slack columns with large cost.

---

## 5. Branch-and-Price

Column generation solves the **LP relaxation** of the master. Getting integer solutions requires branching *while still generating columns*.

### 5.1 Why Standard Branching Fails

Branching on a master variable $\lambda_p = 0$ does not fit well with pricing: the pricing problem may regenerate the same column, and the branch is very unbalanced (most columns are 0 anyway).

### 5.2 Compatible Branching Rules

| Rule | Description | Effect on pricing |
|---|---|---|
| **Branch on original variables** | $x_{ij} = \sum_p x_{ij}^p \lambda_p \in \lbrace 0,1\rbrace$ (e.g., arc used or not) | Forbid / force arcs in subproblem: easy |
| **Ryan–Foster** (set partitioning) | For rows $i,j$ with fractional "together" value: branch on *same* vs. *differ* | Pricing must keep $i$, $j$ together or apart: adds constraints to subproblem |
| **Branch on number of vehicles** | $\sum_r \lambda_r \le \lfloor\cdot\rfloor$ or $\ge \lceil\cdot\rceil$ | Adds master constraint |
| **Branch on resource windows** | Split time windows (VRPTW) | Modifies subproblem bounds |

### 5.3 Branch-Cut-and-Price (BCP)

Add **cutting planes** to the master during column generation:

- **Robust cuts** (expressed in original variables, e.g., capacity cuts): don't change the pricing structure; just modify arc costs.
- **Non-robust cuts** (e.g., subset-row cuts on master variables): stronger, but change the pricing problem (extra label resources).

### 5.4 Primal Heuristics for Branch-and-Price

- **Restricted master heuristic:** solve the RMP as a MIP over the generated columns.
- **Diving:** fix columns with large $\lambda$ values, re-run column generation, repeat.
- **Rounding** and LNS on the column pool.

```mermaid
flowchart TD
    N[Node: column generation to LP optimality] --> I{Integral?}
    I -- Yes --> INC[Update incumbent]
    I -- No --> PRUNE{LB ≥ incumbent?}
    PRUNE -- Yes --> P[Prune]
    PRUNE -- No --> CUT{Violated cuts found?}
    CUT -- Yes --> ADD[Add cuts; re-run CG] --> N
    CUT -- No --> BR[Branch with pricing-compatible rule]
    BR --> N1[Child 1: CG] 
    BR --> N2[Child 2: CG]
```

---

## 6. Benders Decomposition

### 6.1 Setup

$$\begin{aligned}
z^\star = \min_{y, x} \quad & f^\top y + c^\top x \\
\text{s.t.} \quad & W x \ge h - T y \\
& y \in Y \;(\text{often integer}), \;\; x \ge 0
\end{aligned}$$

Once $y$ is fixed, the problem in $x$ is an **LP** (and often separable into scenarios or blocks).

### 6.2 Projection

$$z^\star = \min_{y \in Y} \; f^\top y + Q(y), \qquad Q(y) = \min_{x \ge 0} \lbrace c^\top x : W x \ge h - T y\rbrace$$

By LP duality,

$$Q(y) = \max_{u \ge 0} \lbrace (h - Ty)^\top u : W^\top u \le c\rbrace$$

The dual feasible region $U = \lbrace u \ge 0 : W^\top u \le c\rbrace$ **does not depend on $y$**. With extreme points $\lbrace u^p\rbrace$ and extreme rays $\lbrace v^r\rbrace$:

- **Optimality cuts:** $\eta \ge (h - Ty)^\top u^p$ for all $p$.
- **Feasibility cuts:** $0 \ge (h - Ty)^\top v^r$ for all $r$ (needed when $Q(y) = +\infty$ for some $y$).

### 6.3 Benders Master Problem

$$\begin{aligned}
\text{(BMP)} \quad \min_{y \in Y, \eta} \quad & f^\top y + \eta \\
\text{s.t.} \quad & \eta \ge (h - Ty)^\top u^p && p \in \mathcal{P}' \subseteq \mathcal{P} \\
& 0 \ge (h - Ty)^\top v^r && r \in \mathcal{R}' \subseteq \mathcal{R}
\end{aligned}$$

### 6.4 Algorithm

```mermaid
sequenceDiagram
    participant M as Master (y, η)
    participant S as Subproblem LP(s) given y
    loop until UB - LB ≤ ε
        M->>M: Solve master → y*, η*  (LB = f'y* + η*)
        M->>S: Fix y = y*
        S->>S: Solve dual subproblem(s)
        alt Subproblem infeasible (dual unbounded)
            S->>M: Feasibility cut from extreme ray v
        else Subproblem optimal
            S->>M: Optimality cut from u* if Q(y*) > η*
            Note over S: UB = min(UB, f'y* + Q(y*))
        end
    end
```

**Bounds:**

- Lower bound: master objective (the master is a relaxation).
- Upper bound: $f^\top y^\star + Q(y^\star)$ whenever the subproblem is feasible.
- Finite convergence: there are finitely many extreme points and rays.

### 6.5 Multi-Cut vs. Single-Cut

When the subproblem separates into $S$ blocks/scenarios with probabilities $p_s$:

- **Single-cut (aggregated):** one $\eta$ and one cut $\eta \ge \sum_s p_s (h_s - T_s y)^\top u_s$. Small master, more iterations.
- **Multi-cut:** one $\eta_s$ per scenario, so $S$ cuts per iteration. Fewer iterations, larger master. Usually better when $S$ is moderate.

### 6.6 Worked Example: Uncapacitated Facility Location

$$\min \sum_i f_i y_i + \sum_{i,j} c_{ij} x_{ij} \quad \text{s.t.} \quad \sum_i x_{ij} = 1, \;\; x_{ij} \le y_i, \;\; y_i \in \lbrace 0,1\rbrace$$

For fixed $y$, the subproblem separates by customer $j$: assign $j$ to the cheapest open facility. The duals have a **closed form**, so cuts come almost for free:

$$\eta_j \ge \min_{i: \bar{y}_i = 1} c_{ij} - \sum_i \big(\min_{k:\bar{y}_k=1} c_{kj} - c_{ij}\big)^+ \, y_i$$

This is why Benders is very effective for facility location (Fischetti, Ljubić & Sinnl, 2017).

### 6.7 Acceleration Techniques

| Technique | Idea |
|---|---|
| **Branch-and-Benders-cut** | Solve *one* master branch-and-bound tree and add Benders cuts as **lazy constraints** in callbacks at integer (and fractional) nodes, instead of re-solving the master MIP each iteration |
| **Pareto-optimal (Magnanti–Wong) cuts** | When the dual subproblem has multiple optima, choose the one that maximizes the cut at a **core point** $y^0$ (interior of conv $Y$) |
| **Papadakos cuts** | Practical Magnanti–Wong variant without an extra LP constraint |
| **LP-phase first** | Solve the LP relaxation of the master with cuts first (cheap), then switch to integer |
| **In–out / stabilization** | Separate at $\tilde{y} = \alpha y^{\text{in}} + (1-\alpha) y^{\text{out}}$, where $y^{\text{in}}$ is a stability center |
| **Trust region / local branching** | Limit how far $y$ moves per iteration (e.g., Hamming distance for binaries) |
| **Partial decomposition** | Keep some scenarios or a relaxation of the subproblem in the master (Crainic et al.) |
| **Valid inequalities in master** | Add constraints that prevent obviously infeasible $y$ (avoid feasibility-cut ping-pong) |
| **Cut management** | Remove inactive cuts; cut pool |
| **Inexact subproblems / early cuts** | Generate cuts from suboptimal dual solutions early on |
| **Normalized feasibility/optimality cuts** | Unified separation LP (Fischetti, Salvagnin & Zanette) for stronger, numerically stable cuts |
| **Parallel subproblems** | Solve scenarios concurrently |

---

## 7. Benders Variants

### 7.1 Generalized Benders Decomposition (Geoffrion, 1972)

For **convex nonlinear** subproblems: $\min_{x} \lbrace c(x) : g(x, y) \le 0\rbrace$, convex in $x$. Cuts come from the subproblem Lagrangian:

$$\eta \ge c(x^\star) + (u^\star)^\top g(x^\star, y)$$

Requires convexity and constraint qualifications. Similar to **outer approximation** for MINLP.

### 7.2 Logic-Based Benders Decomposition (Hooker & Ottosson, 2003)

The subproblem can be **any** optimization problem: an MIP, a CP scheduling model, a combinatorial algorithm. Cuts come from **inference duality**, i.e. a proof of the subproblem's bound as a function of $y$.

**Typical example: planning + scheduling.**

- **Master (MIP):** assign jobs to machines.
- **Subproblem (CP):** schedule jobs on each machine.
- If machine $m$ is infeasible with job set $J_m$, add a **no-good cut**:

$$\sum_{j \in J_m} (1 - y_{jm}) \ge 1$$

- Strengthen by finding a **minimal infeasible subset** of $J_m$.

### 7.3 Combinatorial Benders Cuts (Codato & Fischetti, 2006)

For MIPs with big-M constraints linking binaries to continuous variables. Replace weak big-M linearizations by cuts on minimal infeasible subsystems of the LP. Same idea as logic-based no-goods.

### 7.4 Integer Subproblems

Classical Benders requires LP (or convex) subproblems. When subproblems have **integer recourse**:

- **Integer L-shaped method** (Laporte & Louveaux, 1993) for binary first-stage variables.
- **Lagrangian cuts** / **strengthened Benders cuts** (Zou, Ahmed & Sun's SDDiP framework).
- **Disjunctive / lift-and-project cuts** on the subproblem.

### 7.5 Nested Benders

Multi-stage problems: apply Benders recursively across stages. **SDDP** (Section 11) is a sampling-based version.

---

## 8. Relationships Between the Methods

```mermaid
flowchart LR
    LR[Lagrangian Relaxation<br/>dual of linking constraints] <-->|LP duality: same bound| DW[Dantzig-Wolfe / Column Generation<br/>primal convexification]
    DW <-->|dual of each other| BD[Benders Decomposition<br/>projection onto complicating vars]
    LR -->|Kelley cutting planes on L λ| DW
    LR -->|add quadratic penalty| ALM[Augmented Lagrangian]
    ALM -->|split & alternate| ADMM[ADMM / Progressive Hedging]
    DW -->|+ branching| BP[Branch-and-Price]
    BD -->|+ lazy constraints| BBC[Branch-and-Benders-Cut]
```

| Property | Lagrangian relaxation | Dantzig–Wolfe / CG | Benders |
|---|---|---|---|
| Complicating element | Constraints | Constraints | Variables |
| Master works with | Multipliers $\lambda$ | Columns (convex weights) | Original $y$ + cuts |
| Subproblem returns | Primal solution $x^\lambda$, subgradient | Column (new extreme point) | Cut (dual extreme point/ray) |
| Bound type | Lower (min problems) | Upper (RMP) + Lagrangian lower | Lower (master) + upper (feasible solutions) |
| Bound strength | $z_{LD}$ | $z_{LD}$ (same) | Exact for LP subproblems |
| Primal solutions | Not directly; need heuristics | Yes (fractional) | Yes, feasible $y$ each iteration |
| Typical stabilizer | Bundle | Smoothing, boxstep, proximal | Trust regions, in–out, Pareto cuts |
| LP-duality relationship | — | Dual of Kelley on $L(\lambda)$ | Dantzig–Wolfe applied to the dual LP |

**Key identities:**

1. **Lagrangian dual = Dantzig–Wolfe master LP** (same bound $z_{LD}$). The duals of the DW linking constraints are optimal Lagrange multipliers.
2. **Column generation on the primal = Kelley's cutting-plane method on the Lagrangian dual.**
3. **Benders decomposition of a problem = Dantzig–Wolfe decomposition of its dual.**

---

## 9. Augmented Lagrangian, ADMM and Progressive Hedging

### 9.1 Augmented Lagrangian (Method of Multipliers)

$$L_\rho(x, \lambda) = c^\top x + \lambda^\top (b - Ax) + \frac{\rho}{2}\lVert b - Ax\rVert^2$$

- **Smooths** the dual and fixes the slow, oscillating behavior of subgradient methods.
- **Drawback:** the quadratic penalty **couples** the blocks again, so separability is lost.

### 9.2 ADMM

Restores separability by **alternating** between blocks (Gauss–Seidel), then updating multipliers. See the distributed optimization review for formulas. For decomposition, ADMM is:

- **Exact for convex** problems (convergence guaranteed).
- A **heuristic for MIPs**: converges to good, but not provably optimal, solutions.

### 9.3 Progressive Hedging (Rockafellar & Wets, 1991)

For scenario-based stochastic programs, relax **non-anticipativity** (first-stage decisions must agree across scenarios):

$$x_s^{k+1} = \arg\min_{x_s \in X_s} \; f_s(x_s) + w_s^{k\top} x_s + \frac{\rho}{2}\lVert x_s - \bar{x}^k\rVert^2 \quad \text{(parallel over scenarios)}$$

$$\bar{x}^{k+1} = \sum_s p_s x_s^{k+1}, \qquad w_s^{k+1} = w_s^k + \rho\,(x_s^{k+1} - \bar{x}^{k+1})$$

- Convergent for convex problems; a strong heuristic for stochastic MIPs (Watson & Woodruff, 2011).
- **Scenario-wise lower bounds** (Gade et al., 2016) certify solution quality.
- Implemented in **mpi-sppy** (Pyomo).

---

## 10. Cross Decomposition and Hybrid Schemes

| Scheme | Description |
|---|---|
| **Cross decomposition** (Van Roy, 1983) | Alternates between Lagrangian subproblems (give $y$ proposals and lower bounds) and Benders subproblems (give multipliers and upper bounds); uses the master problems only when needed |
| **Benders + column generation** | Benders master with subproblems solved by column generation (e.g., network design with path-based routing) |
| **Column-and-row generation** | Generate columns and the constraints they need simultaneously (e.g., time-indexed models) |
| **Lagrangian + Benders** | Lagrangian cuts to strengthen Benders with integer subproblems |
| **Decomposition + metaheuristics (matheuristics)** | Use column generation pools or Lagrangian reduced costs to guide LNS |
| **Dual decomposition for MIP** (Carøe & Schultz) | Lagrangian relaxation of non-anticipativity + branch-and-bound on the first stage |

---

## 11. Decomposition for Stochastic Programming

### 11.1 Two-Stage Stochastic Programs

$$\min_{y \in Y} \; f^\top y + \sum_{s=1}^S p_s \, Q_s(y), \qquad Q_s(y) = \min_{x_s \ge 0} \lbrace q_s^\top x_s : W x_s \ge h_s - T_s y\rbrace$$

| Method | Decomposes by | Notes |
|---|---|---|
| **L-shaped** (Van Slyke & Wets, 1969) | Scenarios (Benders) | Single- or multi-cut; regularized variants |
| **Regularized / level decomposition** | Scenarios | Proximal or level stabilization of the master |
| **Progressive hedging** | Scenarios (Lagrangian/ADMM) | Natural for MIP heuristics |
| **Dual decomposition** | Scenarios (Lagrangian) | Exact for MIP with branch-and-bound |
| **Stochastic decomposition** (Higle & Sen) | Sampling inside Benders | For continuous distributions |

### 11.2 Multi-Stage: SDDP

**Stochastic Dual Dynamic Programming** (Pereira & Pinto, 1991):

- **Forward pass:** sample scenario paths, solve stage problems using the current cost-to-go approximations, collect trial states.
- **Backward pass:** at trial states, solve stage subproblems and add Benders cuts to the cost-to-go functions $\mathcal{Q}_t(x_{t-1})$.
- Requires **stagewise independence** (or Markov chain uncertainty).
- **SDDiP** (Zou, Ahmed & Sun, 2019): integer state variables with Lagrangian cuts.
- Used for hydro-thermal scheduling, asset-liability management and inventory problems. Implemented in **SDDP.jl**.

---

## 12. Heuristic and Temporal Decomposition

When exact methods are too slow, structural decomposition still helps:

| Technique | Idea | Use case |
|---|---|---|
| **Rolling horizon** | Solve a window of $T$ periods, fix the first periods, roll forward | Production planning, unit commitment |
| **Relax-and-fix** | Integer only in the current window, relax later windows, fix and move | Lot sizing, scheduling |
| **Fix-and-optimize** | Fix most variables, optimize a subset, iterate | Large MIPs |
| **Hierarchical decomposition** | Strategic → tactical → operational models, each fixing the inputs for the next | Network planning, workforce |
| **Geographic clustering** | Cluster-first, route-second | Large VRPs |
| **Kernel search** | Solve over a "kernel" of promising variables, expand with buckets | Knapsack-type, portfolio |
| **Large neighborhood search with MIP** | Destroy part of the solution, repair by MIP | General MIP |

These provide **no optimality guarantee** by themselves. Pair them with Lagrangian or LP bounds to measure the gap.

---

## 13. Implementation Templates

### 13.1 Lagrangian Relaxation with Subgradient (Python)

```python
import numpy as np

def lagrangian_subgradient(solve_subproblems, repair_heuristic, b, A,
                           lam0, max_iter=500, theta0=2.0, patience=20, tol=1e-4):
    """
    solve_subproblems(lam) -> (x, L_val): solves min_{x in X} c'x + lam'(b - Ax)
    repair_heuristic(x)    -> (x_feas, ub_val) or (None, inf)
    """
    lam, theta = lam0.copy(), theta0
    best_lb, best_ub, best_x = -np.inf, np.inf, None
    no_improve = 0

    for k in range(max_iter):
        x, L_val = solve_subproblems(lam)          # separable, parallelizable
        if L_val > best_lb + 1e-9:
            best_lb, no_improve = L_val, 0
        else:
            no_improve += 1

        x_feas, ub = repair_heuristic(x)           # Lagrangian heuristic
        if ub < best_ub:
            best_ub, best_x = ub, x_feas

        gap = (best_ub - best_lb) / max(1.0, abs(best_ub))
        if gap < tol:
            break

        g = b - A @ x                              # subgradient
        if np.allclose(g, 0):
            break                                  # x is optimal for the original problem
        if no_improve >= patience:
            theta, no_improve = theta / 2, 0
        step = theta * (best_ub - L_val) / (g @ g)
        lam = np.maximum(0.0, lam + step * g)      # projection for >= constraints

    return best_x, best_ub, best_lb, lam
```

### 13.2 Column Generation Loop (Pyomo-style pseudocode)

```python
def column_generation(rmp, pricing_solvers, init_columns, eps=1e-6, max_iter=1000):
    for col in init_columns:
        rmp.add_column(col)

    for it in range(max_iter):
        rmp.solve_lp()                               # e.g., HiGHS / Gurobi
        pi, mu = rmp.duals_linking(), rmp.duals_convexity()

        new_cols, total_rc = [], 0.0
        for k, pricer in enumerate(pricing_solvers):  # parallelizable
            col, rc = pricer.solve(pi, mu[k])         # heuristic first, exact if none found
            total_rc += min(0.0, rc)
            if rc < -eps:
                new_cols.append(col)

        lb = rmp.objective() + total_rc               # Lagrangian lower bound
        if not new_cols or rmp.objective() - lb < eps:
            break
        for col in new_cols:
            rmp.add_column(col)

    return rmp, lb
```

### 13.3 Cutting Stock Column Generation (runnable with PuLP)

```python
import pulp

W = 100
widths = [45, 36, 31, 14]
demand = [97, 610, 395, 211]
n = len(widths)

# Initial patterns: one piece type per pattern, as many as fit
patterns = [[(W // widths[i]) if j == i else 0 for j in range(n)] for i in range(n)]

while True:
    # Restricted master LP
    m = pulp.LpProblem("RMP", pulp.LpMinimize)
    lam = [pulp.LpVariable(f"l{p}", lowBound=0) for p in range(len(patterns))]
    m += pulp.lpSum(lam)
    for i in range(n):
        m += pulp.lpSum(patterns[p][i] * lam[p] for p in range(len(patterns))) >= demand[i], f"d{i}"
    m.solve(pulp.PULP_CBC_CMD(msg=0))
    pi = [m.constraints[f"d{i}"].pi for i in range(n)]

    # Pricing: integer knapsack
    k = pulp.LpProblem("Pricing", pulp.LpMaximize)
    a = [pulp.LpVariable(f"a{i}", lowBound=0, cat="Integer") for i in range(n)]
    k += pulp.lpSum(pi[i] * a[i] for i in range(n))
    k += pulp.lpSum(widths[i] * a[i] for i in range(n)) <= W
    k.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.value(k.objective) <= 1 + 1e-6:       # reduced cost 1 - pi'a >= 0
        break
    patterns.append([int(round(a[i].value())) for i in range(n)])

print("LP bound:", pulp.value(m.objective), "patterns:", len(patterns))
# Integer solution: re-solve the master with lam integer (price-and-branch heuristic)
```

### 13.4 Branch-and-Benders-Cut with Lazy Constraints (gurobipy-style)

```python
import gurobipy as gp
from gurobipy import GRB

def benders_callback(model, where):
    if where == GRB.Callback.MIPSOL:
        y_val = model.cbGetSolution(model._y)
        eta_val = model.cbGetSolution(model._eta)
        for s, sub in enumerate(model._subproblems):        # parallelizable
            status, Q, u, ray = sub.solve_dual(y_val)       # LP dual of subproblem s
            if status == "infeasible":
                model.cbLazy(sub.feasibility_cut(ray, model._y) <= 0)
            elif Q > eta_val[s] + 1e-6:
                model.cbLazy(model._eta[s] >= sub.optimality_cut(u, model._y))

master = gp.Model("BendersMaster")
y = master.addVars(num_y, vtype=GRB.BINARY, name="y")
eta = master.addVars(num_scenarios, lb=eta_lower_bound, name="eta")  # multi-cut
master.setObjective(gp.quicksum(f[i] * y[i] for i in range(num_y))
                    + gp.quicksum(p[s] * eta[s] for s in range(num_scenarios)), GRB.MINIMIZE)
master._y, master._eta, master._subproblems = y, eta, subproblems
master.Params.LazyConstraints = 1
master.optimize(benders_callback)
```

**Implementation tips:**

- Always give $\eta$ a valid **lower bound**. Otherwise the first master is unbounded.
- Build the subproblem once and **update only the right-hand side** $h - Ty$ each iteration (warm start the dual simplex).
- Add cuts at fractional nodes too (`MIPNODE` callback with `cbCut`) for a stronger LP bound; be selective.
- Use **solver-native Benders** where available (CPLEX automatic Benders) as a quick baseline.

---

## 14. Software Support

| Tool | Decomposition support |
|---|---|
| **SCIP** | Generic Benders framework (built-in), pricer plugins for branch-and-price, cut callbacks |
| **GCG** (on SCIP) | Automatic Dantzig–Wolfe detection, generic branch-price-and-cut |
| **VRPSolver** | Specialized branch-cut-and-price for routing and related problems |
| **CPLEX** | Automatic Benders (annotation-based or fully automatic), callbacks |
| **Gurobi / Xpress / COPT** | Lazy-constraint and cut callbacks for branch-and-Benders-cut; no built-in Benders |
| **mpi-sppy** | Progressive hedging, L-shaped, Lagrangian bounds (Pyomo, MPI) |
| **SDDP.jl** | Multi-stage SDDP, SDDiP |
| **Coluna.jl** (JuMP) | Branch-cut-and-price, Benders |
| **DSP** | Dual decomposition for stochastic MIP |
| **PySP / Pyomo.contrib** | Older PH implementations; Pyomo GDP and decomposition utilities |
| **OR-Tools** | Building blocks (LP/MIP/CP solvers) for custom decomposition |

---

## 15. Method Selection Guide

| Situation | Recommended method | Why |
|---|---|---|
| Identical blocks, set partitioning/covering (routing, crew, cutting) | **Column generation / branch-and-price** | Removes symmetry; strong LP bound; specialized pricing |
| Few binary design/location/investment decisions + large LP operations | **Benders (branch-and-Benders-cut)** | Master small; subproblems separable LPs |
| Two-stage stochastic LP/MIP with continuous recourse | **L-shaped / multi-cut Benders** | Scenario parallelism |
| Stochastic MIP with integer recourse | **Progressive hedging** (heuristic) or **dual decomposition** (exact) | Benders needs LP subproblems |
| Need quick bounds + good heuristic solutions | **Lagrangian relaxation + heuristics** | Simple, fast, gives price signals |
| Two easy constraint sets whose intersection is hard | **Lagrangian decomposition** (variable splitting) | Stronger bound than either relaxation |
| Assignment/planning + scheduling | **Logic-based Benders** (MIP master + CP subproblems) | Each part uses the best technology |
| Multi-stage stochastic (hydro, ALM, inventory) | **SDDP / SDDiP** | Scales to many stages |
| Convex distributed problem, multiple agents | **ADMM / dual decomposition** | Parallel, privacy-preserving |
| Huge MIP, no clear structure | **Rolling horizon / fix-and-optimize / LNS** | Practical solutions; pair with bounds |

---

## 16. Common Pitfalls and Debugging

| Pitfall | Symptom | Fix |
|---|---|---|
| Relaxation has the integrality property | Lagrangian/DW bound = LP bound | Relax a different constraint set; use Lagrangian decomposition |
| No lower bound on $\eta$ | Unbounded Benders master | Add $\eta \ge$ a valid lower bound |
| Many feasibility cuts | Master proposes infeasible $y$ repeatedly | Add valid inequalities to the master (e.g., total capacity ≥ demand); complete recourse slack with penalty |
| Weak Benders cuts with big-M | Slow convergence | Pareto-optimal cuts; reformulate; combinatorial Benders |
| Tailing-off in column generation | Bound stalls near optimum | Stabilization; early termination with Lagrangian bound |
| Wrong dual signs | Columns with "negative" reduced cost re-generated forever | Check solver dual sign convention for ≥, ≤ and = rows |
| Mis-pricing with stabilization | No improving column found but CG not optimal | Fall back to true duals; reduce smoothing $\alpha$ |
| Numerical issues | Cuts slightly violated; cycles | Scale; use tolerances; normalize cuts; remove near-duplicates |
| Subgradient oscillation | Bound zig-zags | Polyak with good UB; reduce $\theta$; switch to bundle |
| Branching incompatible with pricing | Same column regenerated | Branch on original variables or Ryan–Foster |
| Overhead dominates | Decomposed version slower than monolithic | Check structure strength; use monolithic baseline first; warm starts; parallelize |

**Debugging checklist:**

1. Solve a **small instance monolithically** and compare the optimal value with the decomposition.
2. Verify that every generated **cut is valid** (doesn't cut off the known optimal solution) and every **column is feasible**.
3. Log LB, UB, gap, number of cuts/columns, and time per component every iteration.
4. Check the reduced cost of the known optimal columns at termination (should be ≥ 0).

---

## 17. Applications in Auto Finance and Industry

| Application | Decomposition | Structure |
|---|---|---|
| Collections treatment assignment (millions of accounts, shared agent capacity) | **Lagrangian relaxation** of capacity constraints | Per-account subproblems; shadow prices of capacity become a scoring rule |
| Portfolio pricing with volume/loss constraints | **Lagrangian relaxation** | Per-segment rate choice given multipliers on portfolio constraints |
| ABS pool selection with concentration limits | Lagrangian relaxation / column generation on sub-pools | Linking concentration constraints |
| Remarketing (vehicles × auctions × weeks) | **Lagrangian** on lane capacity; **Benders** for transport network design | Assignment blocks |
| Repossession agent routing | **Column generation** (routes) | Set partitioning |
| Funding / ALM under rate scenarios | **Benders / L-shaped** | First-stage funding mix, scenario recourse |
| Residual value / lease portfolio under price scenarios | **Progressive hedging** or Benders | Scenario-based stochastic program |
| Subvention budget across regions & models | **Dual decomposition** | Shared budget linking regions |
| Contact center workforce scheduling | **Column generation** (shift patterns) | Set covering |
| Supply chain / network design | **Benders** | Open/close decisions + flows |
| Airline crew / vehicle scheduling | **Branch-and-price** | Pairings and duties as columns |
| Power systems unit commitment | **Lagrangian relaxation / ADMM** | Per-unit subproblems linked by demand |

**Practical pattern for decision engines:** solve the portfolio-level problem offline with Lagrangian decomposition, then deploy the **optimal multipliers** as account-level scoring rules:

$$a_i^\star = \arg\max_a \big[\text{value}_{i,a} - \textstyle\sum_r \lambda_r^\star \,\text{use}_{i,a,r}\big]$$

This keeps real-time decisions simple and explainable while still respecting portfolio constraints approximately. Recalibrate $\lambda^\star$ periodically.

---

## 18. Further Reading

**Foundational papers:**

- Dantzig, G. B., Wolfe, P. (1960). *Decomposition Principle for Linear Programs.* Operations Research 8(1).
- Benders, J. F. (1962). *Partitioning Procedures for Solving Mixed-Variables Programming Problems.* Numerische Mathematik 4.
- Gilmore, P. C., Gomory, R. E. (1961). *A Linear Programming Approach to the Cutting-Stock Problem.* Operations Research 9(6).
- Held, M., Karp, R. M. (1971). *The Traveling-Salesman Problem and Minimum Spanning Trees: Part II.* Mathematical Programming 1.
- Geoffrion, A. M. (1972). *Generalized Benders Decomposition.* JOTA 10(4).
- Geoffrion, A. M. (1974). *Lagrangean Relaxation for Integer Programming.* Mathematical Programming Study 2.
- Fisher, M. L. (1981). *The Lagrangian Relaxation Method for Solving Integer Programming Problems.* Management Science 27(1).
- Magnanti, T. L., Wong, R. T. (1981). *Accelerating Benders Decomposition.* Operations Research 29(3).
- Van Roy, T. J. (1983). *Cross Decomposition for Mixed Integer Programming.* Mathematical Programming 25.
- Guignard, M., Kim, S. (1987). *Lagrangean Decomposition.* Mathematical Programming 39.
- Rockafellar, R. T., Wets, R. J.-B. (1991). *Scenarios and Policy Aggregation in Optimization Under Uncertainty.* Mathematics of Operations Research 16(1).
- Pereira, M. V. F., Pinto, L. M. V. G. (1991). *Multi-stage Stochastic Optimization Applied to Energy Planning.* Mathematical Programming 52.
- Barnhart, C., et al. (1998). *Branch-and-Price: Column Generation for Solving Huge Integer Programs.* Operations Research 46(3).
- Hooker, J. N., Ottosson, G. (2003). *Logic-Based Benders Decomposition.* Mathematical Programming 96.

**Surveys and books:**

- Lübbecke, M. E., Desrosiers, J. (2005). *Selected Topics in Column Generation.* Operations Research 53(6).
- Desaulniers, G., Desrosiers, J., Solomon, M. M. (eds.) (2005). *Column Generation.* Springer.
- Rahmaniani, R., Crainic, T. G., Gendreau, M., Rei, W. (2017). *The Benders Decomposition Algorithm: A Literature Review.* EJOR 259(3).
- Conejo, A. J., Castillo, E., Mínguez, R., García-Bertrand, R. (2006). *Decomposition Techniques in Mathematical Programming.* Springer.
- Birge, J. R., Louveaux, F. (2011). *Introduction to Stochastic Programming* (2nd ed.). Springer.
- Uchoa, E., Pessoa, A., Moreno, L. (2024). *Optimizing with Column Generation: Advanced Branch-Cut-and-Price Algorithms.* (Online book.)
- Desrosiers, J., Lübbecke, M., Desaulniers, G., Gauthier, J. B. (2024). *Branch-and-Price.* (Online book / GERAD.)
- Fischetti, M., Ljubić, I., Sinnl, M. (2017). *Redesigning Benders Decomposition for Large-Scale Facility Location.* Management Science 63(7).
