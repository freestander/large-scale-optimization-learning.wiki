# Large-Scale Distributed Optimization Algorithms: A Comprehensive Review

Distributed optimization is about solving one problem across many machines while keeping the cost of communication, synchronization and data movement under control. The field has three main branches:

- **Decomposition methods** from Operations Research and convex optimization: dual decomposition, ADMM, Benders, progressive hedging.
- **Consensus-based decentralized methods** from control and signal processing: DGD, gradient tracking, EXTRA.
- **Communication-efficient stochastic methods** from machine learning: data-parallel SGD, Local SGD, federated learning, DiLoCo.

All three trade local computation against communication.

## Table of Contents

- [1. Problem Setting and Why Distribute](#1-problem-setting-and-why-distribute)
- [2. Taxonomy](#2-taxonomy)
- [3. Architectures and Communication Topologies](#3-architectures-and-communication-topologies)
- [4. Dual Decomposition and Augmented Lagrangian Methods](#4-dual-decomposition-and-augmented-lagrangian-methods)
- [5. ADMM and Operator Splitting](#5-admm-and-operator-splitting)
- [6. Decentralized Consensus Optimization](#6-decentralized-consensus-optimization)
- [7. Distributed Stochastic Gradient Methods](#7-distributed-stochastic-gradient-methods)
- [8. Local SGD, Federated Learning and Low-Communication Training](#8-local-sgd-federated-learning-and-low-communication-training)
- [9. Communication Compression](#9-communication-compression)
- [10. Asynchronous and Fault-Tolerant Methods](#10-asynchronous-and-fault-tolerant-methods)
- [11. Distributed Second-Order and Newton-Type Methods](#11-distributed-second-order-and-newton-type-methods)
- [12. Distributed Methods for Discrete and Stochastic OR Problems](#12-distributed-methods-for-discrete-and-stochastic-or-problems)
- [13. Model Parallelism for Very Large Models](#13-model-parallelism-for-very-large-models)
- [14. Complexity and Communication Bounds](#14-complexity-and-communication-bounds)
- [15. Software and Frameworks](#15-software-and-frameworks)
- [16. Algorithm Selection Guide](#16-algorithm-selection-guide)
- [17. Open Challenges](#17-open-challenges)
- [18. References](#18-references)

---

## 1. Problem Setting and Why Distribute

Most distributed problems take one of two canonical forms.

**Finite-sum / consensus form** (data spread across $m$ nodes):

$$\min_{x \in \mathbb{R}^d} \; f(x) = \frac{1}{m}\sum_{i=1}^{m} f_i(x), \qquad f_i(x) = \mathbb{E}_{\xi \sim \mathcal{D}_i}[\ell(x;\xi)]$$

**Block-structured / resource-sharing form** (decisions spread across agents or subsystems):

$$\min_{x_1,\dots,x_m} \; \sum_{i=1}^{m} f_i(x_i) \quad \text{s.t.} \quad \sum_{i=1}^{m} A_i x_i = b, \;\; x_i \in X_i$$

**Reasons to distribute:**

| Driver | Example |
|---|---|
| Data volume | Training on terabytes of data; scenario sets too large for one node |
| Model size | Models whose parameters or optimizer state exceed one device's memory |
| Data locality and privacy | Federated learning across branches, devices or organizations |
| Physical decentralization | Power grids, multi-agent robotics, sensor networks, supply chains |
| Wall-clock time | Parallel subproblems in Benders, column generation, scenario decomposition |

**Core cost model.** A useful way to think about the time per iteration:

$$T \approx T_{\text{compute}} + \underbrace{\alpha \cdot N_{\text{msg}} + \beta \cdot N_{\text{bytes}}}_{\text{latency + bandwidth}} + T_{\text{sync/straggler}}$$

where $N_{\text{msg}}$ is the number of messages, $N_{\text{bytes}}$ is the number of bytes sent, $\alpha$ is the per-message latency, and $\beta$ is the per-byte transfer cost.

Algorithms reduce this cost in five ways:

1. Fewer communication rounds (local steps, acceleration).
2. Fewer bytes per round (compression).
3. Better topologies (sparse graphs, hierarchical setups).
4. Overlapping communication with computation.
5. Removing synchronization barriers (asynchrony).

---

## 2. Taxonomy

```mermaid
flowchart TD
    A[Large-Scale Distributed Optimization] --> B[Decomposition / Splitting]
    A --> C[Decentralized Consensus]
    A --> D[Distributed Stochastic / ML]
    A --> E[Systems-Level Parallelism]

    B --> B1[Dual Decomposition]
    B --> B2[Augmented Lagrangian / ADMM]
    B --> B3[Benders / Dantzig-Wolfe / Progressive Hedging]
    B --> B4[Block Coordinate Methods]

    C --> C1[DGD / Diffusion]
    C --> C2[EXTRA / NIDS / Exact Diffusion]
    C --> C3[Gradient Tracking / DIGing]
    C --> C4[Optimal: MSDA / OPAPC / Chebyshev]

    D --> D1[Synchronous Data-Parallel SGD]
    D --> D2[Local SGD / FedAvg / DiLoCo]
    D --> D3[Variance Reduction: SCAFFOLD, FedProx]
    D --> D4[Compression: QSGD, Top-k, Error Feedback]
    D --> D5[Asynchronous: Hogwild!, Parameter Server]

    E --> E1[Data Parallel / ZeRO / FSDP]
    E --> E2[Tensor / Pipeline Parallel]
    E --> E3[Hierarchical / Geo-Distributed]
```

---

## 3. Architectures and Communication Topologies

```mermaid
flowchart LR
    subgraph PS[Parameter Server / Master-Worker]
        S((Server)) --- W1[Worker 1]
        S --- W2[Worker 2]
        S --- W3[Worker 3]
    end
    subgraph AR[All-Reduce Ring]
        R1[Node 1] --> R2[Node 2] --> R3[Node 3] --> R4[Node 4] --> R1
    end
    subgraph DEC[Decentralized Graph / Gossip]
        D1[Agent 1] --- D2[Agent 2]
        D2 --- D3[Agent 3]
        D3 --- D4[Agent 4]
        D1 --- D4
    end
```

| Architecture | Communication pattern | Strengths | Weaknesses |
|---|---|---|---|
| Master–worker / parameter server | Star; workers push gradients and pull the model | Simple; natural fit for decomposition masters (Benders, column generation) | Server bottleneck; single point of failure |
| All-reduce (ring, tree, hierarchical) | Collective; bandwidth-optimal ring costs $\approx 2\frac{m-1}{m}\cdot d$ per node | Standard for GPU clusters | Global synchronization; sensitive to stragglers |
| Decentralized (gossip) | Neighbors only, via mixing matrix $W$ | No central node; robust; privacy-friendly | Slower information spread, governed by the spectral gap $1-\lambda_2(W)$ |
| Hierarchical | Fast intra-node or intra-region links, slow links between them | Matches real hardware and WAN setups | More hyperparameters |
| Federated (client–server, partial participation) | Sampled clients, intermittent | Privacy; edge devices | Heterogeneous data and systems; dropouts |

**Spectral gap.** For a decentralized graph with a doubly stochastic mixing matrix $W$, the gap $\delta = 1 - |\lambda_2(W)|$ controls how fast consensus is reached. Rings have $\delta = O(1/m^2)$, expanders and complete graphs have $\delta = \Theta(1)$, and exponential graphs reach $\delta = \Theta(1/\log m)$ with only $O(\log m)$ neighbors.

---

## 4. Dual Decomposition and Augmented Lagrangian Methods

### 4.1 Dual Decomposition

For the resource-sharing form, dualize the coupling constraint:

$$L(x,\lambda) = \sum_i \big[f_i(x_i) + \lambda^\top A_i x_i\big] - \lambda^\top b$$

- **Primal step (parallel):** $x_i^{k+1} = \arg\min_{x_i \in X_i} f_i(x_i) + (\lambda^k)^\top A_i x_i$
- **Dual step (coordinator):** $\lambda^{k+1} = \lambda^k + \alpha_k\big(\sum_i A_i x_i^{k+1} - b\big)$

**Economic reading:** $\lambda$ acts as a price on the shared resource. The coordinator adjusts prices and agents respond to them, much like market clearing.

**Limits:**
- The dual problem is nonsmooth unless $f_i$ is strictly convex, so subgradient convergence is slow at $O(1/\sqrt{k})$.
- The primal iterates may never be feasible.
- Bundle methods and smoothing help.

### 4.2 Augmented Lagrangian / Method of Multipliers

Adding $\frac{\rho}{2}\|\sum_i A_i x_i - b\|^2$ makes the dual smooth and robust. However, the quadratic term **couples** the blocks, so the primal step no longer splits. ADMM (Section 5) and other approximate splitting methods recover separability:

- **Diagonal Quadratic Approximation (DQA):** linearizes the cross terms.
- **Jacobi or Gauss–Seidel block updates.**
- **Proximal / linearized ALM.**

Recent work generalizes augmented-Lagrangian decomposition to both centralized and decentralized federated settings with convergence guarantees. It also shows that proximal, gradient and stochastic gradient methods are special cases of the same framework [[1]](#18-references).

---

## 5. ADMM and Operator Splitting

### 5.1 Standard ADMM

For $\min f(x) + g(z)$ s.t. $Ax + Bz = c$:

$$\begin{aligned}
x^{k+1} &= \arg\min_x \; f(x) + \tfrac{\rho}{2}\|Ax + Bz^k - c + u^k\|^2 \\
z^{k+1} &= \arg\min_z \; g(z) + \tfrac{\rho}{2}\|Ax^{k+1} + Bz - c + u^k\|^2 \\
u^{k+1} &= u^k + Ax^{k+1} + Bz^{k+1} - c
\end{aligned}$$

### 5.2 Global Consensus ADMM

Rewrite $\min \sum_i f_i(x)$ as $\min \sum_i f_i(x_i)$ s.t. $x_i = z$:

$$\begin{aligned}
x_i^{k+1} &= \arg\min_{x_i} \; f_i(x_i) + \tfrac{\rho}{2}\|x_i - z^k + u_i^k\|^2 \quad \text{(parallel)}\\
z^{k+1} &= \tfrac{1}{m}\textstyle\sum_i (x_i^{k+1} + u_i^k) \quad \text{(all-reduce)}\\
u_i^{k+1} &= u_i^k + x_i^{k+1} - z^{k+1}
\end{aligned}$$

```mermaid
sequenceDiagram
    participant W as Workers i=1..m
    participant C as Consensus (all-reduce)
    loop until primal & dual residuals small
        W->>W: Local prox solve x_i (any solver)
        W->>C: Send x_i + u_i
        C->>W: Broadcast average z
        W->>W: Dual update u_i
    end
```

### 5.3 Properties and Variants

| Aspect | Notes |
|---|---|
| Convergence | $O(1/k)$ ergodic for convex problems; linear under strong convexity and full rank |
| Practical behavior | Reaches moderate accuracy fast; slow to reach high accuracy |
| Penalty $\rho$ | Highly sensitive; use residual balancing or spectral (adaptive) $\rho$ |
| Inexact ADMM | Solve subproblems approximately, e.g. a few gradient steps (linearized ADMM) |
| Multi-block | Direct extension can diverge for ≥3 blocks; use Jacobi + proximal or randomized ordering |
| Asynchronous ADMM | Partial-barrier / bounded-delay versions |
| Decentralized ADMM | Edge-based constraints $x_i = x_j$ for neighbors; no central $z$ |
| Nonconvex | Convergence to stationary points under conditions (e.g., KL property); used as a heuristic for MIQP and nonconvex OPF |
| Accelerated | Nesterov-type and Anderson-accelerated ADMM |

**Related splitting methods:**
- Douglas–Rachford (ADMM is DR applied to the dual problem).
- Primal–dual hybrid gradient (Chambolle–Pock), which avoids inner solves.
- Davis–Yin three-operator splitting.
- Proximal-gradient with distributed prox.

**OR applications:**
- Distributed optimal power flow.
- Multi-period unit commitment (heuristic ADMM).
- Model predictive control (MPC) for networks.
- Large-scale lasso / logistic regression.
- Consensus pricing across regions.

---

## 6. Decentralized Consensus Optimization

Setting: $m$ agents on a graph, each with a private $f_i$ and no central coordinator.

### 6.1 Decentralized Gradient Descent (DGD)

$$x_i^{k+1} = \sum_{j \in \mathcal{N}_i} W_{ij} x_j^k - \alpha \nabla f_i(x_i^k)$$

- Simple, but with a **constant step size it only reaches an $O(\alpha)$ neighborhood of the optimum**. At the optimum the local gradients $\nabla f_i(x^\star)$ differ, so the method cannot settle there.
- A diminishing step size gives exact convergence, but slowly.

### 6.2 Exact Methods

| Algorithm | Key mechanism | Convergence (strongly convex, smooth) |
|---|---|---|
| EXTRA | Correction term using two mixing matrices | Linear, exact |
| NIDS / Exact Diffusion | Bias correction via adapt–correct–combine | Linear; step size independent of the graph |
| **Gradient tracking (DIGing, NEXT)** | Auxiliary variable $y_i$ tracks the global average gradient | Linear, exact |
| Push-sum / Push-DIGing | Handles directed or time-varying graphs | Linear |
| Decentralized ADMM | Edge-based augmented Lagrangian | Linear |

**Gradient tracking update:**

$$\begin{aligned}
x_i^{k+1} &= \textstyle\sum_j W_{ij} x_j^k - \alpha\, y_i^k \\
y_i^{k+1} &= \textstyle\sum_j W_{ij} y_j^k + \nabla f_i(x_i^{k+1}) - \nabla f_i(x_i^k)
\end{aligned}$$

Gradient tracking removes the bias caused by **data heterogeneity**. It is now combined with local updates for federated settings, including decentralized minimax problems [[2]](#18-references).

### 6.3 Optimal Decentralized Methods

- **Lower bound** (smooth, strongly convex, condition number $\kappa$, spectral gap $\delta$):

$$\Omega\!\left(\sqrt{\kappa}\,\log\tfrac{1}{\varepsilon}\right) \text{ gradient steps}, \qquad \Omega\!\left(\sqrt{\kappa/\delta}\,\log\tfrac{1}{\varepsilon}\right) \text{ communication rounds}$$

- **Algorithms that achieve it:** MSDA (dual accelerated with Chebyshev gossip), OPAPC, and accelerated gradient tracking with multi-round (Chebyshev) consensus.
- **Takeaway:** acceleration plus Chebyshev-accelerated gossip separates the computation cost from the communication cost.

### 6.4 Nonconvex and Stochastic Decentralized Methods

- D-PSGD (decentralized parallel SGD) can match the rate of centralized SGD once the iteration count is past a transient phase, while avoiding the all-reduce bottleneck.
- D² and GT-SARAH / GT-HSGD: variance-reduced gradient tracking.
- Time-varying, directed and random topologies: push-sum, random gossip, one-peer exponential graphs.

---

## 7. Distributed Stochastic Gradient Methods

### 7.1 Synchronous Data-Parallel SGD

Each of $m$ workers computes a mini-batch gradient. These are averaged with all-reduce, then a global step is taken.

$$x^{k+1} = x^k - \alpha \cdot \frac{1}{m}\sum_{i=1}^m g_i(x^k)$$

- **Speedup:** variance falls by a factor of $m$. Linear scaling holds up to the **critical batch size**; beyond that, returns diminish.
- **Large-batch techniques:**
  - Learning-rate warmup and linear scaling.
  - Layer-wise adaptive methods: LARS and LAMB.
- **Bottlenecks:** a gradient all-reduce every step, and stragglers.

### 7.2 Variance Reduction in the Distributed Setting

- **Distributed SVRG / SAGA / SARAH:** reach linear convergence on finite sums.
- **DANE / DiSCO / GIANT:** use local curvature (Section 11).
- **Katyusha-style acceleration:** distributed variants.

---

## 8. Local SGD, Federated Learning and Low-Communication Training

### 8.1 Local SGD / FedAvg

Each worker runs $H$ local steps, then the models are averaged. Communication drops by a factor of $H$.

```mermaid
flowchart LR
    G[Global model θ_t] --> L1[Worker 1: H local steps]
    G --> L2[Worker 2: H local steps]
    G --> L3[Worker m: H local steps]
    L1 --> AVG[Average pseudo-gradient Δ_t]
    L2 --> AVG
    L3 --> AVG
    AVG --> OUT[Outer optimizer update]
    OUT --> G
```

- **IID data:** Local SGD provably saves communication. For example, $O(\sqrt{mT})$ rounds can be enough for the convex rate.
- **Non-IID data:** **client drift** makes local optima pull apart, and the error grows with $H$ and with how heterogeneous the data is.

### 8.2 Fixing Client Drift and Heterogeneity

| Method | Mechanism |
|---|---|
| FedProx | Proximal term $\frac{\mu}{2}\|x - x^t\|^2$ in the local objective |
| SCAFFOLD | Control variates (similar to gradient tracking) correct the local gradient direction |
| FedDyn / FedPD | Dynamic regularization; a primal–dual (ALM-like) view |
| FedOpt (FedAdam, FedYogi) | Server-side adaptive outer optimizer on the pseudo-gradient |
| ProxSkip / Scaffnew | Randomized communication skipping with provable acceleration of communication |
| FedNova | Normalized averaging when clients take different numbers of local steps |

### 8.3 DiLoCo and Low-Communication Training of Large Models

**DiLoCo** treats training as an inner/outer optimization problem:
- Inner optimizer: AdamW, run for a large number $H$ of local steps on separate "islands" of accelerators.
- Outer optimizer: Nesterov momentum applied to the averaged pseudo-gradient.

The authors report that on C4, 8 workers matched fully synchronous training while communicating 500× less. The method also handled varying data distributions and workers joining or leaving during training [[3]](#18-references).

Scaling-law studies show that a well-tuned DiLoCo scales predictably with model size, and can do better than data-parallel training even at small scale. It also supports larger optimal batch sizes [[4]](#18-references).

Follow-up variants [[5]](#18-references):
- Streaming DiLoCo: synchronizes model fragments with overlapping communication.
- Asynchronous Local-SGD.
- HALoS: hierarchical asynchronous training for geo-distributed setups.
- OpenDiLoCo and DiLoCoX.

**Connection to OR:** the outer step is a consensus/averaging step, essentially a stochastic, inexact version of consensus ADMM or progressive hedging, where local subproblems are only partly solved.

---

## 9. Communication Compression

| Technique | Idea | Notes |
|---|---|---|
| Quantization (QSGD, TernGrad, signSGD, 1-bit Adam) | Send low-bit representations | Unbiased versions add variance; sign-based versions are biased |
| Sparsification (Top-$k$, Random-$k$) | Send only $k$ coordinates | Top-$k$ is biased and needs error feedback |
| Low-rank (PowerSGD) | Send low-rank factors of gradient matrices | Compatible with all-reduce; strong in practice |
| **Error feedback (EF, EF21)** | Accumulate the compression error locally and add it back | Restores convergence for biased compressors |
| Difference compression (DIANA, MARINA) | Compress gradient *differences* | Variance vanishes, giving linear rates |
| Compressed gossip (CHOCO-SGD) | Compression in decentralized settings | Consensus with quantized messages |

**Rule of thumb:** bandwidth-bound workloads gain most from compression; latency-bound workloads gain most from local steps. Production systems often combine both.

---

## 10. Asynchronous and Fault-Tolerant Methods

- **Hogwild!:** lock-free parallel SGD on shared memory. Works well when updates are sparse.
- **Bounded-staleness / stale-synchronous parallel (SSP):** workers may run at most $\tau$ steps ahead. Convergence degrades gracefully with $\tau$.
- **Asynchronous ADMM and asynchronous block-coordinate methods (ARock):** Krasnosel'skii–Mann-type fixed-point iterations with delays.
- **Straggler mitigation:**
  - Backup workers.
  - Gradient coding (redundant data assignment).
  - Partial aggregation (take the first $m-s$ responses).
- **Byzantine robustness:** robust aggregation that tolerates a fraction of faulty or malicious workers, e.g. coordinate-wise median, trimmed mean, Krum, centered clipping.
- **Elasticity:** workers can join or leave mid-run. Local-SGD and DiLoCo-style methods tolerate this naturally [[3]](#18-references).

---

## 11. Distributed Second-Order and Newton-Type Methods

| Method | Idea | Communication |
|---|---|---|
| DANE | Each worker solves a gradient-corrected local subproblem using its local Hessian | Few rounds when data is similar |
| DiSCO | Distributed inexact damped Newton with preconditioned CG | $O(\log)$-type rounds for self-concordant losses |
| GIANT | Averages local Newton directions | Two rounds per iteration |
| Distributed L-BFGS | Gradients are all-reduced; the two-loop recursion runs on the master or is sharded (VL-BFGS) | One all-reduce per iteration |
| Newton sketching / FedNL | Compressed Hessian learning | Compressed $d \times d$ information |
| Distributed IPM | Distributed linear algebra (block-structured Schur complements, e.g. PIPS-IPM) | Structure-dependent |

**Statistical preconditioning:** when local data is similar ($\|\nabla^2 f_i - \nabla^2 f\| \le \beta$ is small), local Hessians are good preconditioners. Communication rounds then scale with $\beta/\mu$ instead of $L/\mu$.

**OR relevance:** distributed IPMs such as PIPS-IPM++ solve stochastic and energy-system LPs with **billions of nonzeros** by running Schur-complement linear algebra on block-angular structure across HPC nodes.

---

## 12. Distributed Methods for Discrete and Stochastic OR Problems

### 12.1 Decomposition Algorithms Distributed Over Clusters

| Algorithm | What runs in parallel | Coordination |
|---|---|---|
| Benders / L-shaped | Scenario or block subproblems | Master MIP collects cuts (synchronous or asynchronous) |
| Column generation / branch-and-price | Pricing subproblems for each block | Restricted master LP |
| Lagrangian relaxation | Separable subproblems | Subgradient or bundle update of multipliers |
| **Progressive Hedging (PH)** | Scenario subproblems with proximal penalty | Averaging to reach non-anticipativity (ADMM on scenarios) |
| SDDP | Forward-pass sampling, backward-pass cut generation | Shared cut pool (parallel / asynchronous SDDP) |
| Asynchronous PH / APH | Scenario subsets solved asynchronously | Projective splitting |

### 12.2 Parallel and Distributed Branch-and-Bound

- **Tree-level parallelism:** nodes are spread over workers with load balancing (e.g., UG framework, ParaSCIP, FiberSCIP).
- **Racing:** the same problem runs with different settings, seeds or solvers, and the first to finish wins. Simple and effective because runtime varies widely between runs.
- **Ramp-up challenge:** early on there are few open nodes; racing ramp-up helps.
- **Determinism vs. throughput:** deterministic parallel modes give reproducible results at some cost in speed.

### 12.3 Distributed Metaheuristics

- **Island models:** separate populations with periodic migration.
- **Parallel LNS / portfolio approaches:** e.g. CP-SAT workers sharing bounds and clauses.
- **Multi-agent decomposition** for routing and scheduling, with consensus on shared resources.

### 12.4 Multi-Agent and Networked Systems

- **Distributed MPC:** coupled subsystems coordinated via ADMM or dual decomposition (energy, traffic, process control).
- **Distributed optimal power flow (OPF):** ADMM and ALADIN (augmented Lagrangian alternating direction inexact Newton) handle nonconvex AC-OPF across regions.
- **Market-based coordination:** price signals act as dual variables, e.g. transactive energy and ride-hailing dispatch.

---

## 13. Model Parallelism for Very Large Models

When the *optimization variable itself* does not fit on one device:

| Strategy | What is split | Communication |
|---|---|---|
| Data parallel | Data; full model replicated | Gradient all-reduce |
| ZeRO / FSDP | Optimizer state, gradients and parameters sharded across data-parallel ranks | All-gather / reduce-scatter |
| Tensor parallel | Individual layers' matrices | Activations all-reduce (needs high bandwidth) |
| Pipeline parallel | Layers across stages | Point-to-point activations; pipeline bubbles |
| Expert (MoE) parallel | Experts across devices | All-to-all token routing |
| 3D / 4D parallel | Combinations of the above | Topology-aware placement |

These are systems-level choices that sit underneath any of the algorithms above. Low-communication methods like DiLoCo matter most when links *between* clusters are slow even though links *within* a cluster are fast.

---

## 14. Complexity and Communication Bounds

| Method | Setting | Communication rounds to $\varepsilon$ |
|---|---|---|
| Dual subgradient | Convex | $O(1/\varepsilon^2)$ |
| Consensus ADMM | Convex | $O(1/\varepsilon)$ |
| Consensus ADMM | Strongly convex | $O(\kappa \log(1/\varepsilon))$ (typical) |
| Gradient tracking / EXTRA | $\mu$-strongly convex, $L$-smooth | Linear; depends on $\kappa$ and $\delta$ |
| Optimal decentralized (MSDA, OPAPC) | $\mu$-strongly convex, $L$-smooth | $O(\sqrt{\kappa/\delta}\log(1/\varepsilon))$ — matches lower bound |
| Minibatch SGD ($m$ workers) | Nonconvex, stochastic | $O\!\left(\frac{1}{m\varepsilon^2}\right)$ iterations to $\|\nabla f\|\le\varepsilon$ (linear speedup) |
| Local SGD (IID) | Nonconvex, stochastic | Fewer rounds by a factor of $H$ while $H$ stays below a threshold |
| SCAFFOLD | Heterogeneous | Removes the dependence on heterogeneity in the drift term |
| ProxSkip / Scaffnew | Strongly convex, heterogeneous | $O(\sqrt{\kappa}\log(1/\varepsilon))$ communication rounds |

Here $\kappa = L/\mu$ is the condition number, $\delta$ is the spectral gap, $m$ is the number of workers and $H$ is the number of local steps.

---

## 15. Software and Frameworks

| Domain | Tools |
|---|---|
| Distributed ML training | PyTorch DDP / FSDP, DeepSpeed (ZeRO), Megatron-LM, JAX (pjit / shard_map), Horovod |
| Low-communication / federated | Flower, FedML, TensorFlow Federated, NVIDIA FLARE, OpenDiLoCo / Prime |
| Collective communication | NCCL, Gloo, MPI, UCX |
| Distributed data / compute | Ray, Spark (MLlib), Dask |
| Distributed OR / decomposition | mpi-sppy (PH and stochastic programming), SDDP.jl, PIPS-IPM++, UG / ParaSCIP, Pyomo + MPI, GCG |
| Distributed convex / ADMM | OSQP / SCS (as subproblem solvers), ProxSDP, custom MPI ADMM |
| Cloud / managed | AWS SageMaker distributed training, Azure ML, Databricks |

---

## 16. Algorithm Selection Guide

| Situation | Recommended approach | Why |
|---|---|---|
| Convex, block-separable with coupling constraints | Consensus / sharing ADMM | Any solver can handle the subproblems; only modest accuracy is needed |
| Resource allocation with price interpretation | Dual decomposition + bundle methods | Prices are economically meaningful; agents stay autonomous |
| No central coordinator; peer-to-peer network | Gradient tracking / EXTRA (+ Chebyshev gossip) | Exact convergence despite heterogeneity |
| Data-parallel ML on one fast cluster | Synchronous SGD/Adam + all-reduce (+ ZeRO/FSDP) | Bandwidth is high; simplest and most reliable |
| Multiple clusters with slow links between them | DiLoCo / Local SGD with outer Nesterov | Hundreds of times less communication |
| Privacy-constrained, heterogeneous clients | FedAvg + SCAFFOLD / FedProx / FedOpt | Handles client drift and partial participation |
| Bandwidth-bound gradients | PowerSGD / Top-$k$ + error feedback | Fewer bytes without losing convergence |
| Stragglers, unreliable nodes | Asynchronous / bounded-staleness; backup workers; robust aggregation | Removes synchronization barriers |
| Ill-conditioned problem, similar data on each node | DANE / GIANT / distributed L-BFGS | Fewer rounds via curvature |
| Two-stage stochastic program, many scenarios | Parallel L-shaped or Progressive Hedging (mpi-sppy) | Scenario-parallel; scales on HPC |
| Multi-stage stochastic (energy, ALM) | Parallel SDDP | Shared cut pool across workers |
| Hard MIP | Racing + distributed branch-and-bound; decomposition if structured | Exploits runtime variability and tree parallelism |
| Huge block-angular LP | Distributed IPM (PIPS-IPM++) or GPU PDLP | Structure-exploiting linear algebra |

---

## 17. Open Challenges

1. **Heterogeneity:** data and system heterogeneity still limit how many local steps are useful. The best balance between local computation and communication under non-IID data is not settled.
2. **Communication–accuracy trade-off for nonconvex problems:** theory for combining local steps, compression and adaptive optimizers (Adam-type inner/outer loops) lags behind practice.
3. **Asynchrony with guarantees:** asynchronous, elastic, geo-distributed training of very large models needs stronger convergence and reproducibility guarantees.
4. **Distributed discrete optimization:** branch-and-bound is irregular, which makes it hard to scale efficiently past thousands of cores. Ramp-up and load balancing are still bottlenecks.
5. **Nonconvex distributed OR:** ADMM and ALADIN for AC-OPF, unit commitment and mixed-integer problems are mostly heuristics, with limited optimality certificates.
6. **Privacy and security:** combining differential privacy, secure aggregation and Byzantine robustness without losing too much accuracy.
7. **Hardware-aware co-design:** topology-aware algorithms for hierarchical networks (NVLink → InfiniBand → WAN).
8. **Hyperparameter sensitivity:** settings such as $\rho$ in ADMM, $H$ in Local SGD and the outer learning rate in DiLoCo still need manual tuning. Adaptive, parameter-free methods are an active research area.

**Bottom line:**
- **Decomposition methods (ADMM, dual decomposition, PH, Benders)** are the main tools for structured OR problems.
- **Gradient tracking and optimal decentralized methods** solve peer-to-peer consensus problems exactly.
- **Local-update methods with compression (FedAvg/SCAFFOLD, DiLoCo, PowerSGD + error feedback)** now dominate large-scale learning.

These are increasingly understood as one family: consensus optimization with inexact local solves and controlled communication.

---

## 18. References

1. Guo, W., Qu, T., Pan, C., Huang, G. Q. (2025). *Distributed optimization: designed for federated learning.* arXiv:2508.08606. https://arxiv.org/abs/2508.08606
2. Li, C. J. (2025). *Fast decentralized gradient tracking for federated learning with local updates.* NeurIPS 2025 OPT Workshop. https://neurips.cc/virtual/2025/124303
3. Douillard, A., et al. (2023/2024). *DiLoCo: Distributed Low-Communication Training of Language Models.* arXiv:2311.08105. https://arxiv.org/abs/2311.08105
4. Charles, Z., et al. (2025). *Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo.* arXiv:2503.09799. https://arxiv.org/abs/2503.09799
5. Barry, N. (2025). *Local SGD and DiLoCo Research Musings.* https://nathan.rs/posts/research-log/

**Foundational works (background):**
- Boyd, S., et al. (2011). *Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers.* Foundations and Trends in ML.
- Bertsekas, D., Tsitsiklis, J. (1989). *Parallel and Distributed Computation: Numerical Methods.*
- Nedić, A., Ozdaglar, A. (2009). *Distributed Subgradient Methods for Multi-Agent Optimization.* IEEE TAC.
- Shi, W., et al. (2015). *EXTRA: An Exact First-Order Algorithm for Decentralized Consensus Optimization.* SIAM J. Optim.
- Nedić, A., Olshevsky, A., Shi, W. (2017). *Achieving Geometric Convergence for Distributed Optimization over Time-Varying Graphs (DIGing).* SIAM J. Optim.
- Scaman, K., et al. (2017). *Optimal Algorithms for Smooth and Strongly Convex Distributed Optimization in Networks.* ICML.
- McMahan, B., et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg).* AISTATS.
- Karimireddy, S. P., et al. (2020). *SCAFFOLD: Stochastic Controlled Averaging for Federated Learning.* ICML.
- Rockafellar, R. T., Wets, R. J.-B. (1991). *Scenarios and Policy Aggregation in Optimization Under Uncertainty (Progressive Hedging).* Math. Oper. Res.
- Pereira, M., Pinto, L. (1991). *Multi-stage Stochastic Optimization Applied to Energy Planning (SDDP).* Math. Programming.
