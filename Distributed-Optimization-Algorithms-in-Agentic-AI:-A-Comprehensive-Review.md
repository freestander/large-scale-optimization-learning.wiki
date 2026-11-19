# Distributed Optimization Algorithms in Agentic AI: A Comprehensive Review

Agentic AI systems are groups of autonomous agents, often built on large language models (LLMs). They perceive, reason, use tools and act, either alone or together. Distributed optimization shows up in these systems at **three levels**:

1. **Decision level (inference time):** agents jointly solve an optimization problem, such as allocation, scheduling, planning or consensus on an answer.
2. **Learning level (training time):** agent policies or model weights are trained across distributed data, compute or clients.
3. **System level (orchestration):** the agent workflow itself is tuned, including which agents exist, how they communicate, and which prompts and tools they use.

This review covers the classical algorithm families and how they map onto each level, then turns to newer LLM-native methods, comparisons, open challenges and practical guidance.

## Table of Contents

- [1. Problem setting and notation](#1-problem-setting-and-notation)
- [2. Taxonomy](#2-taxonomy)
- [3. Classical algorithm families](#3-classical-algorithm-families)
  - [3.1 Distributed (sub)gradient and gradient tracking](#31-distributed-subgradient-and-gradient-tracking)
  - [3.2 Dual decomposition and price-based coordination](#32-dual-decomposition-and-price-based-coordination)
  - [3.3 ADMM and consensus ADMM](#33-admm-and-consensus-admm)
  - [3.4 Federated optimization](#34-federated-optimization)
  - [3.5 Gossip and asynchronous methods](#35-gossip-and-asynchronous-methods)
  - [3.6 Distributed zeroth-order and black-box optimization](#36-distributed-zeroth-order-and-black-box-optimization)
  - [3.7 Game-theoretic and equilibrium-seeking methods](#37-game-theoretic-and-equilibrium-seeking-methods)
  - [3.8 Distributed constraint optimization and message passing](#38-distributed-constraint-optimization-and-message-passing)
  - [3.9 Multi-agent reinforcement learning (MARL)](#39-multi-agent-reinforcement-learning-marl)
- [4. Distributed optimization for LLM-based agentic systems](#4-distributed-optimization-for-llm-based-agentic-systems)
  - [4.1 Language-space consensus: debate, voting and aggregation](#41-language-space-consensus-debate-voting-and-aggregation)
  - [4.2 Textual-gradient and prompt optimization across agents](#42-textual-gradient-and-prompt-optimization-across-agents)
  - [4.3 Training multi-agent LLM systems](#43-training-multi-agent-llm-systems)
  - [4.4 Federated and decentralized agent training](#44-federated-and-decentralized-agent-training)
  - [4.5 Topology and workflow optimization](#45-topology-and-workflow-optimization)
  - [4.6 LLM agents as distributed optimizers](#46-llm-agents-as-distributed-optimizers)
- [5. Mapping algorithms to agentic architectures](#5-mapping-algorithms-to-agentic-architectures)
- [6. Comparison of approaches](#6-comparison-of-approaches)
- [7. Open challenges](#7-open-challenges)
- [8. Practical guidance](#8-practical-guidance)
- [9. Relevance to auto finance](#9-relevance-to-auto-finance)
- [10. References](#10-references)

---

## 1. Problem setting and notation

The standard distributed optimization problem over $N$ agents connected by a communication graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ is:

$$
\min_{x \in \mathbb{R}^d} \; F(x) = \sum_{i=1}^{N} f_i(x)
$$

where agent $i$ has private access only to its local objective $f_i$ (its data, tools, costs or rewards). Common variants include:

| Variant | Formulation | Agentic example |
|---|---|---|
| **Consensus** | Agree on a shared $x$ | Agents agree on a forecast, plan or answer |
| **Resource allocation** | $\min \sum_i f_i(x_i)$ s.t. $\sum_i x_i \le b$ | Splitting a compute, token or budget limit |
| **Coupled constraints** | $\min \sum_i f_i(x_i)$ s.t. $\sum_i A_i x_i = c$ | Joint scheduling, inventory or capacity |
| **Game / equilibrium** | Each agent solves $\min_{x_i} f_i(x_i, x_{-i})$ | Competing agents for negotiation, pricing or bidding |
| **Sequential / stochastic** | Maximize expected cumulative reward | Multi-agent RL, tool-use policies |

Key design dimensions:

- **Topology:** centralized (server/orchestrator), decentralized (peer-to-peer) or hierarchical.
- **Synchrony:** synchronous rounds or asynchronous updates.
- **Information:** gradients, function values only (black-box) or natural-language messages.
- **Trust:** cooperative, self-interested or adversarial (Byzantine) agents.

---

## 2. Taxonomy

```mermaid
flowchart TD
    A[Distributed Optimization in Agentic AI] --> B[Decision Level]
    A --> C[Learning Level]
    A --> D[System Level]

    B --> B1[Consensus ADMM / dual decomposition]
    B --> B2[Gradient tracking / gossip]
    B --> B3[Equilibrium seeking / auctions]
    B --> B4[DCOP / message passing]
    B --> B5[Language-space consensus: debate, voting]

    C --> C1[Federated optimization: FedAvg, FedProx, SCAFFOLD]
    C --> C2[MARL: CTDE, MAPPO, QMIX]
    C --> C3[Multi-agent LLM fine-tuning: SFT, DPO, RL]
    C --> C4[Federated agent RL]

    D --> D1[Textual gradients / prompt optimization]
    D --> D2[Topology & workflow search]
    D --> D3[Communication efficiency optimization]
```

---

## 3. Classical algorithm families

### 3.1 Distributed (sub)gradient and gradient tracking

**Decentralized gradient descent (DGD).** Each agent mixes its neighbors' iterates with weights $W_{ij}$ and then takes a local gradient step:

$$
x_i^{k+1} = \sum_{j \in \mathcal{N}_i} W_{ij}\, x_j^{k} - \alpha_k \nabla f_i(x_i^{k})
$$

- Simple and fully decentralized. With a constant step size, however, it converges only to a neighborhood of the optimum.
- **Gradient tracking** (DIGing, NEXT, EXTRA, NIDS) adds a variable $y_i$ that tracks the average gradient, giving exact convergence with constant step sizes:

$$
y_i^{k+1} = \sum_{j} W_{ij}\, y_j^{k} + \nabla f_i(x_i^{k+1}) - \nabla f_i(x_i^{k})
$$

- **Push-sum / push-pull** variants handle *directed* communication graphs, for example when agents can broadcast but not receive symmetrically.

**Agentic relevance:** peer-to-peer agent swarms without an orchestrator, such as edge devices, robot fleets or decentralized agent marketplaces.

### 3.2 Dual decomposition and price-based coordination

Relax coupling constraints with Lagrange multipliers $\lambda$. Each agent then solves an independent subproblem given the current price, and a coordinator updates the price:

$$
x_i^{k+1} = \arg\min_{x_i} \; f_i(x_i) + \lambda^{k\top} A_i x_i, \qquad
\lambda^{k+1} = \left[\lambda^{k} + \alpha \left(\textstyle\sum_i A_i x_i^{k+1} - c\right)\right]_+
$$

- The multipliers act as **prices** for shared resources such as GPU time, API rate limits, token budgets or inventory.
- Converges under strict convexity; it can oscillate otherwise, which motivates augmented Lagrangian and ADMM methods.

**Agentic relevance:** an orchestrator can "price" scarce resources so that tool-using agents decide locally how much to consume. This is a market-based alternative to hard-coded quotas.

### 3.3 ADMM and consensus ADMM

The Alternating Direction Method of Multipliers combines the decomposability of dual methods with the robustness of the augmented Lagrangian. Consensus ADMM is built for problems where agents must agree on shared variables, and it is widely used in multi-robot systems, for example distributed model predictive control for drone navigation ([Consensus ADMM tutorial](https://arxiv.org/abs/2410.03753)).

Consensus form:

$$
\min_{x_1,\dots,x_N,\, z} \; \sum_{i=1}^{N} f_i(x_i) \quad \text{s.t.} \quad x_i = z, \;\; i = 1,\dots,N
$$

Iterations (scaled form, penalty $\rho$):

$$
\begin{aligned}
x_i^{k+1} &= \arg\min_{x_i} \; f_i(x_i) + \tfrac{\rho}{2}\left\lVert x_i - z^{k} + u_i^{k} \right\rVert_2^2 \\
z^{k+1} &= \tfrac{1}{N} \textstyle\sum_{i=1}^{N} \left(x_i^{k+1} + u_i^{k}\right) \\
u_i^{k+1} &= u_i^{k} + x_i^{k+1} - z^{k+1}
\end{aligned}
$$

Variants:

| Variant | Purpose |
|---|---|
| Decentralized / edge-based ADMM | Removes the central $z$ node; neighbors enforce agreement pairwise |
| Inexact / linearized ADMM | Cheap local steps (one gradient step instead of a full solve) ([Inexact consensus ADMM](https://ieeexplore.ieee.org/document/6945888)) |
| Asynchronous ADMM | Tolerates stragglers and delayed agents |
| Stochastic ADMM | Uses mini-batch local data |
| Nonconvex ADMM | Heuristic but effective for MPC, mixed-integer and neural problems |

**Agentic relevance:** each agent can wrap any local solver, including an LLM-generated optimization model, and still be coordinated with convergence guarantees in the convex case. This makes ADMM a natural "coordination protocol" between heterogeneous agents.

### 3.4 Federated optimization

A server coordinates clients that keep their data local:

| Algorithm | Key idea | Handles |
|---|---|---|
| **FedAvg** | Several local SGD steps, then average the weights | Communication cost |
| **FedProx** | Adds a proximal term $\tfrac{\mu}{2}\lVert w - w^{t} \rVert^2$ to the local objective | Heterogeneous data and systems |
| **SCAFFOLD** | Control variates correct client drift | Non-IID data |
| **FedAdam / FedYogi** | Adaptive optimizers on the server | Faster convergence |
| **FedNova** | Normalizes heterogeneous numbers of local steps | Unequal compute |
| **Personalized FL** (Ditto, pFedMe, FedPer) | Local model plus shared global model | Client-specific behavior |
| **Federated LoRA / PEFT** | Shares only low-rank adapters | LLM-scale models |

**Agentic relevance:** this is how you train or adapt agents on data that cannot be pooled because of privacy, regulation or data ownership (see [4.4](#44-federated-and-decentralized-agent-training)).

### 3.5 Gossip and asynchronous methods

- **Randomized gossip:** pairs of agents average their states at random times. It needs no global clock and suits large, dynamic agent populations.
- **Asynchronous SGD / parameter servers** (Hogwild!, stale-synchronous parallel): accept bounded staleness in exchange for throughput.
- **Event-triggered communication:** agents transmit only when their local state changes significantly, which reduces message volume.
- **Compression:** quantization, sparsification and error feedback (QSGD, Top-$k$, CHOCO-SGD) reduce bandwidth.

**Agentic relevance:** LLM agents have highly variable latency (tool calls, long reasoning). Asynchronous protocols keep slow agents from blocking the whole system.

### 3.6 Distributed zeroth-order and black-box optimization

Many agentic objectives are **not differentiable**. Examples include task success rate, human ratings, tool outcomes and simulator returns. The relevant methods are:

- **Zeroth-order gradient estimates:** $\hat{\nabla} f(x) = \tfrac{d}{\mu}\left(f(x + \mu u) - f(x)\right)u$, with $u$ a random direction.
- **Distributed Bayesian optimization:** parallel and batch acquisition (q-EI, Thompson sampling) across agents.
- **Evolution strategies and population methods:** CMA-ES, OpenAI-ES and population-based training, which parallelize naturally.
- **Distributed bandits:** agents share arm statistics to speed up exploration.

**Agentic relevance:** this is the natural toolkit for tuning prompts, tool configurations, hyperparameters and workflows when only the outcome can be observed.

### 3.7 Game-theoretic and equilibrium-seeking methods

When agents have **their own objectives**, the target is an equilibrium rather than a global optimum:

- **Best-response / fictitious play:** converge in potential games.
- **No-regret learning:** Hedge and online mirror descent. When all agents use no-regret learning, play converges to coarse correlated equilibria.
- **Distributed Nash-seeking:** projected pseudo-gradient methods with consensus on others' actions, and extragradient or optimistic gradient methods for monotone games.
- **Auction and market protocols:** Contract Net, combinatorial auctions and the Consensus-Based Bundle Algorithm (CBBA) for task allocation.
- **Mechanism design:** VCG-style payments make truthful reporting optimal.

**Agentic relevance:** negotiation agents, buyer/seller agents, competing agents bidding for shared compute, and agent-to-agent economies.

### 3.8 Distributed constraint optimization and message passing

- **DCOP algorithms:** DPOP (complete, dynamic programming on a pseudo-tree), Max-Sum (belief propagation), MGM and DSA (local search).
- **Factor-graph message passing:** belief propagation and ADMM-on-factor-graphs (for example, three-weight algorithms).

**Agentic relevance:** discrete coordination problems such as meeting scheduling, role assignment and frequency allocation, where agents control discrete variables and exchange messages.

### 3.9 Multi-agent reinforcement learning (MARL)

| Paradigm | Representative algorithms | Notes |
|---|---|---|
| Independent learners | IQL, IPPO | Simple; suffers from non-stationarity |
| Centralized training, decentralized execution (CTDE) | MADDPG, MAPPO, COMA | Centralized critic, local actors |
| Value factorization | VDN, QMIX, QPLEX | Decompose the team Q-function |
| Communication learning | CommNet, TarMAC, DIAL | Learn *what* to communicate |
| Mean-field MARL | MF-Q, MF-AC | Scales to very large populations |
| Decentralized actor–critic | Networked AC with consensus | Fully decentralized with critic consensus |

**Agentic relevance:** this is the learning backbone for agent policies in sequential, uncertain environments, and it now underpins RL fine-tuning of multi-agent LLM systems.

---

## 4. Distributed optimization for LLM-based agentic systems

LLM-based multi-agent systems (LLM-MAS) change the optimization picture in a basic way: **agents communicate in natural language, act through tools, and their "parameters" can be prompts, roles and workflows as well as weights**. Surveys describe collaboration along several dimensions: actors, types (cooperation, competition, coopetition), structures (peer-to-peer, centralized, distributed), strategies (role-based, model-based) and coordination protocols ([Multi-Agent Collaboration Mechanisms survey](https://arxiv.org/abs/2501.06322)). LLM-MAS are used for solving complex tasks, simulating scenarios and evaluating generative agents ([LLM-MAS survey](https://arxiv.org/html/2412.17481v2)).

```mermaid
flowchart LR
    subgraph Optimized_Objects[What gets optimized]
        W[Model weights]
        P[Prompts / roles]
        T[Topology / workflow]
        M[Messages / communication]
        A[Actions / decisions]
    end
    subgraph Methods[Distributed methods]
        F[Federated / MARL fine-tuning]
        TG[Textual gradients / evolutionary search]
        GS[Graph & workflow search]
        CE[Communication-efficiency training]
        CO[Consensus, ADMM, auctions, debate]
    end
    W --- F
    P --- TG
    T --- GS
    M --- CE
    A --- CO
```

### 4.1 Language-space consensus: debate, voting and aggregation

These methods are distributed optimization **over answers** rather than numeric variables:

- **Multi-agent debate:** agents propose answers, read each other's reasoning and revise over several rounds. This works like consensus averaging in language space.
- **Self-consistency and voting:** sample multiple reasoning paths or agents and aggregate them by majority or weighted vote.
- **Mixture-of-Agents:** layered aggregation, where proposer agents feed aggregator agents.
- **Judge/critic loops:** one agent evaluates and others refine, similar to a primal–dual split between proposers and evaluators.

**Optimization analogy:**

| Classical concept | Language-space analogue |
|---|---|
| Local iterate $x_i$ | Agent's current answer or plan |
| Mixing matrix $W$ | Who reads whose messages (communication graph) |
| Consensus step | Revise the answer after reading peers |
| Dual variable / penalty | Critic feedback, disagreement penalty |
| Convergence criterion | Agreement threshold or maximum number of rounds |

Known failure modes include herding (premature consensus on a wrong answer), sycophancy toward confident agents, and token costs that grow with the number of agents and rounds.

### 4.2 Textual-gradient and prompt optimization across agents

- **Textual gradients** (for example, TextGrad-style methods): an LLM critic produces natural-language "gradients" that are backpropagated through a computation graph of agent calls to update prompts.
- **Programmatic prompt optimization** (for example, DSPy-style optimizers): search over instructions and few-shot demonstrations for each module in a multi-agent pipeline, using a task metric.
- **Evolutionary prompt search:** populations of prompts are mutated and selected, which parallelizes across agents.
- **Credit assignment:** the core difficulty. When a multi-agent pipeline fails, which agent's prompt should change? Blockwise or coordinate-descent updates (optimize one agent at a time while holding the others fixed) are a common practical answer.

### 4.3 Training multi-agent LLM systems

- **Joint fine-tuning for communication efficiency:** Optima uses an iterative *generate, rank, select and train* loop. Its reward balances task performance, token efficiency and communication readability, and it is trained with SFT, DPO or hybrids using MCTS-inspired data generation. The authors report up to **2.8x** performance gain with **less than 10% of the tokens** on information-heavy tasks ([Optima](https://aclanthology.org/2025.findings-acl.601/)).
- **Multi-agent RL for LLMs:** MAPPO/GRPO-style updates with shared or role-specific policies. Rewards come from the team outcome, with per-agent shaping for credit assignment.
- **Role specialization vs. parameter sharing:** shared base weights with role-specific adapters (LoRA) is a common trade-off between sample efficiency and specialization.

### 4.4 Federated and decentralized agent training

Training LLM agents usually requires centralized user data, which raises privacy and scalability concerns:

- **FedAgent (Federated Agent RL)** trains LLM agents collaboratively across distributed clients without sharing local data ([FedAgent](https://fed-agent.github.io/)).
  - The authors report that FedAgent can match centralized agent training and outperform purely local training. They formalize heterogeneity at the **task level** and the **environment level**.
  - Their analysis argues an *asymmetric robustness* result: robust to task-level heterogeneity but not to environment-level heterogeneity. Benchmarks on WebShop and ALFWorld show a stable → degrade → collapse spectrum as environment heterogeneity rises ([FedAgent](https://fed-agent.github.io/)).
  - An earlier version was submitted to ICLR 2026. Reviewers questioned the theoretical novelty, given its reliance on assumptions such as the PL condition and bounded gradients ([OpenReview](https://openreview.net/forum?id=lZ2C7WcWce)). Treat its guarantees as preliminary.
- **Agentic federated learning (the reverse direction):** specialized LLM agents for planning, coding and optimization automate the design and tuning of FL strategies themselves ([Agentic FL position paper](https://openreview.net/pdf?id=ySzGiOFJfN)).

### 4.5 Topology and workflow optimization

The communication graph and workflow are themselves decision variables:

- **Graph search:** optimize nodes (agent operations) and edges (who talks to whom). Methods include pruning, RL over edges, and continuous relaxations of the adjacency matrix.
- **Workflow search:** MCTS or evolutionary search over code-represented workflows, scored by a task metric.
- **Dynamic routing:** a router or orchestrator chooses which agents to invoke for each query. This is a contextual-bandit problem under a cost constraint.
- **Objective:** typically

$$
\max_{\mathcal{G}} \; \mathbb{E}\left[\text{TaskScore}(\mathcal{G})\right] - \lambda \cdot \text{Cost}(\mathcal{G})
$$

  where cost covers tokens, latency or API spend. The multiplier $\lambda$ is a price on compute, the same idea as in dual decomposition.

### 4.6 LLM agents as distributed optimizers

LLM agents can also *perform* optimization:

- **LLM-in-the-loop decomposition:** each agent formulates and solves its local subproblem, for example by writing a MILP, while a classical coordinator (ADMM or a price update) enforces global consistency.
- **Hybrid neuro-symbolic pipelines:** LLM agents handle modeling, code generation and debugging, and certified solvers handle the numerical optimization.
- **LLM-guided heuristics:** LLMs propose large-neighborhood-search moves, branching rules or column candidates for distributed solvers.

The **recommended pattern** is to let LLMs do formulation, decomposition and interpretation, and to let proven algorithms do coordination and numerical solving.

---

## 5. Mapping algorithms to agentic architectures

| Agentic architecture | Typical structure | Best-fit distributed algorithms |
|---|---|---|
| **Orchestrator–worker** (supervisor + specialists) | Star topology | Dual decomposition, consensus ADMM, FedAvg-style aggregation, routing bandits |
| **Peer-to-peer swarm** | Arbitrary graph | Gradient tracking, gossip, decentralized ADMM, debate |
| **Hierarchical (manager of managers)** | Tree | Nested or Benders-style decomposition, hierarchical RL, multi-level aggregation |
| **Market / marketplace of agents** | Bipartite buyers and sellers | Auctions, mechanism design, Nash-seeking, no-regret learning |
| **Pipeline (assembly line)** | Directed chain | Blockwise / coordinate descent, textual-gradient backpropagation |
| **Edge / on-device agents** | Federated | FedProx, SCAFFOLD, federated LoRA, FedAgent-style RL |
| **Simulation-in-the-loop agents** | Agents + environment | MARL (CTDE), population-based training, zeroth-order methods |

---

## 6. Comparison of approaches

| Method | Guarantees | Communication | Handles nonconvex / black-box | Handles self-interest | Privacy | Agentic sweet spot |
|---|---|---|---|---|---|---|
| DGD / gradient tracking | Strong (convex) | Neighbor vectors, many rounds | Partial | ✗ | Moderate | Decentralized numeric coordination |
| Dual decomposition | Strong (strictly convex) | Prices | ✗ | Partial (prices) | Good | Resource or budget allocation |
| Consensus ADMM | Strong (convex); heuristic otherwise | Vectors, moderate rounds | Partial | ✗ | Good | Wrapping heterogeneous local solvers |
| Federated (FedAvg family) | Good under assumptions | Model weights or adapters | ✓ (deep nets) | ✗ | ✓✓ | Training agents on siloed data |
| Gossip / asynchronous | Good (convex) | Low per message | Partial | ✗ | Moderate | Large, dynamic agent populations |
| Zeroth-order / BO / ES | Weak to moderate | Scalars | ✓✓ | ✗ | Good | Prompt, workflow and config tuning |
| Equilibrium seeking / auctions | Equilibrium guarantees | Bids or actions | Partial | ✓✓ | Moderate | Negotiation, markets |
| DCOP / message passing | Exact or approximate | Messages | ✓ (discrete) | ✗ | Moderate | Discrete coordination |
| MARL | Mostly empirical | Low at execution | ✓✓ | Partial | Moderate | Sequential decision policies |
| Debate / voting | Empirical | Natural language (high token cost) | ✓✓ | ✗ | Low | Reasoning and answer quality |
| Textual gradients / prompt search | Empirical | Natural language | ✓✓ | ✗ | Low | Pipeline and prompt tuning |
| Topology / workflow search | Empirical | Offline | ✓✓ | ✗ | n/a | System design |

---

## 7. Open challenges

| Challenge | Description |
|---|---|
| **Convergence in language space** | No formal theory for when debate or consensus over text converges, or converges to the *right* answer |
| **Credit assignment** | Attributing team success or failure to individual agents, prompts or messages |
| **Communication cost** | Token usage grows with agents × rounds; compression and efficiency training (e.g., Optima) is still early |
| **Heterogeneity** | Agents differ in models, tools, latency and data; environment-level heterogeneity can break federated agent training ([FedAgent](https://fed-agent.github.io/)) |
| **Non-stationarity** | Co-adapting agents make each agent's environment shift over time |
| **Robustness and security** | Byzantine or compromised agents, prompt-injection spreading through messages, collusion |
| **Constraint satisfaction** | Enforcing hard business, regulatory or safety constraints on LLM-generated decisions |
| **Incentive alignment** | Agents representing different stakeholders may misreport; mechanism design for LLM agents is nascent |
| **Evaluation** | Few standardized benchmarks that measure both quality and cost of distributed agent optimization |
| **Theory–practice gap** | Classical guarantees assume convexity and numeric messages; agentic systems violate both |

---

## 8. Practical guidance

```mermaid
flowchart TD
    Q1{Is the objective numeric and differentiable?}
    Q1 -->|Yes| Q2{Can data or compute be centralized?}
    Q1 -->|No| Q5{Is it a sequential decision problem?}

    Q2 -->|Yes| R1[Centralized solver; parallelize]
    Q2 -->|No| Q3{Coupling via shared constraints or variables?}
    Q3 -->|Shared resources| R2[Dual decomposition / price-based]
    Q3 -->|Shared variables| R3[Consensus ADMM or gradient tracking]
    Q3 -->|Model training on siloed data| R4[Federated: FedProx / SCAFFOLD / federated LoRA]

    Q5 -->|Yes| R5[MARL: CTDE / MAPPO; federated agent RL if data siloed]
    Q5 -->|No| Q6{Are agents self-interested?}
    Q6 -->|Yes| R6[Auctions / mechanism design / no-regret learning]
    Q6 -->|No| Q7{What is being tuned?}
    Q7 -->|Answers| R7[Debate / voting / judge loops]
    Q7 -->|Prompts or workflows| R8[Textual gradients / BO / evolutionary search]
```

**Rules of thumb**

1. **Keep numerical optimization in proven solvers.** Use LLM agents for formulation, decomposition and explanation, and ADMM, dual or MILP solvers for the actual solving.
2. **Price scarce resources.** Put tokens, latency and API spend into the objective with a multiplier $\lambda$ instead of fixed caps.
3. **Start centralized, then distribute.** A star-topology orchestrator is easier to debug. Move to peer-to-peer only when scale, privacy or latency require it.
4. **Bound the communication.** Cap debate rounds, use early stopping on agreement, and summarize messages.
5. **Measure cost and quality together.** Report accuracy per 1,000 tokens or per dollar, not accuracy alone.
6. **Guard the edges.** Validate messages between agents, since a single faulty or compromised agent can spread errors.

---

## 9. Relevance to auto finance

| Use case | Agentic setup | Distributed optimization method |
|---|---|---|
| **Collections strategy** | Channel agents (call, SMS, email, settlement) under shared capacity | Dual decomposition on agent capacity; MARL for treatment sequencing |
| **Ancillary product pricing** | Product agents (GAP, VSC, tire & wheel) sharing dealer-margin constraints | Consensus ADMM across product-level pricing models |
| **Dealer incentive design** | Captive agent as leader, dealer agents as followers | Stackelberg / bilevel optimization; no-regret learning for dealer response |
| **Cross-region or cross-entity modeling** | Regional or legal-entity data silos | Federated learning (FedProx, federated LoRA) |
| **Repossession and remarketing** | Recovery-agent assignment, auction-lane selection | Auctions, distributed routing, DCOP |
| **Analytics copilots** | Planner, SQL, modeling and reviewer agents | Workflow optimization, textual-gradient prompt tuning, judge loops |

---

## 10. References

**Web sources used in this review**

- Tran et al., [Multi-Agent Collaboration Mechanisms: A Survey of LLMs](https://arxiv.org/abs/2501.06322), arXiv:2501.06322, 2025.
- Chen et al., [A Survey on LLM-based Multi-Agent System: Recent Advances and New Frontiers in Application](https://arxiv.org/html/2412.17481v2), arXiv:2412.17481, 2025.
- Chen et al., [Optima: Optimizing Effectiveness and Efficiency for LLM-Based Multi-Agent System](https://aclanthology.org/2025.findings-acl.601/), Findings of ACL 2025.
- Chen, [A Brief Tutorial on Consensus ADMM for Distributed Optimization with Applications in Robotics](https://arxiv.org/abs/2410.03753), arXiv:2410.03753, 2024.
- Chang et al., [Multi-Agent Distributed Optimization via Inexact Consensus ADMM](https://ieeexplore.ieee.org/document/6945888), IEEE Transactions on Signal Processing.
- Chen et al., [FedAgent: Is Decentralized LLM Agent RL Robust to Heterogeneity?](https://fed-agent.github.io/) ([OpenReview discussion](https://openreview.net/forum?id=lZ2C7WcWce)).
- Li et al., [Position: Agentic Federated Learning for AI-Driven Strategy Design and Optimization](https://openreview.net/pdf?id=ySzGiOFJfN).

**Classic texts**

- Boyd et al., *Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers* (2011).
- Bertsekas & Tsitsiklis, *Parallel and Distributed Computation: Numerical Methods* (1989).
- Nedić & Ozdaglar, *Distributed Subgradient Methods for Multi-Agent Optimization* (2009).
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg, 2017).
- Kairouz et al., *Advances and Open Problems in Federated Learning* (2021).
- Shoham & Leyton-Brown, *Multiagent Systems* (2009).
