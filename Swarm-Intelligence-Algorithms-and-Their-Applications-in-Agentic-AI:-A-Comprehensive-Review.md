# Swarm Intelligence Algorithms and Their Applications in Agentic AI: A Comprehensive Review

Swarm intelligence (SI) studies how simple agents with local perception and local interaction produce intelligent collective behavior without central control. Ant colonies, bird flocks, bee hives and fish schools are the classic examples. For decades, SI has supplied **population-based metaheuristics** (PSO, ACO, ABC and others) for hard optimization problems, and **self-organization principles** (stigmergy, flocking, quorum sensing) for robot swarms.

Agentic AI revives both threads. Large language model (LLM) agents can now **replace hand-coded swarm rules**, **act as the search operators inside swarm algorithms**, and **organize themselves into decentralized "agent swarms"** that divide work, share information and adapt without a central orchestrator. This review covers the classical algorithms, the core mechanisms that make swarms work, and how each one maps to modern agentic systems. It ends with comparisons, open challenges and practical guidance.

## Table of Contents

- [1. Foundations of swarm intelligence](#1-foundations-of-swarm-intelligence)
- [2. Taxonomy](#2-taxonomy)
- [3. Classical swarm intelligence algorithms](#3-classical-swarm-intelligence-algorithms)
  - [3.1 Particle Swarm Optimization (PSO)](#31-particle-swarm-optimization-pso)
  - [3.2 Ant Colony Optimization (ACO)](#32-ant-colony-optimization-aco)
  - [3.3 Artificial Bee Colony (ABC)](#33-artificial-bee-colony-abc)
  - [3.4 Firefly, Cuckoo Search and Bat algorithms](#34-firefly-cuckoo-search-and-bat-algorithms)
  - [3.5 Grey Wolf Optimizer and Whale Optimization Algorithm](#35-grey-wolf-optimizer-and-whale-optimization-algorithm)
  - [3.6 Bacterial Foraging and Glowworm Swarm Optimization](#36-bacterial-foraging-and-glowworm-swarm-optimization)
  - [3.7 Boids, flocking and collective motion](#37-boids-flocking-and-collective-motion)
  - [3.8 Swarm robotics control and task allocation](#38-swarm-robotics-control-and-task-allocation)
  - [3.9 A note on the "metaphor zoo"](#39-a-note-on-the-metaphor-zoo)
- [4. Core swarm mechanisms and their agentic analogues](#4-core-swarm-mechanisms-and-their-agentic-analogues)
- [5. Swarm intelligence in Agentic AI](#5-swarm-intelligence-in-agentic-ai)
  - [5.1 LLMs as swarm operators](#51-llms-as-swarm-operators)
  - [5.2 LLM-driven swarm agents](#52-llm-driven-swarm-agents)
  - [5.3 Decentralized agent swarms and self-orchestration](#53-decentralized-agent-swarms-and-self-orchestration)
  - [5.4 Swarm-based optimization of agentic systems](#54-swarm-based-optimization-of-agentic-systems)
  - [5.5 Stigmergic coordination through shared memory](#55-stigmergic-coordination-through-shared-memory)
  - [5.6 Swarm frameworks and orchestration patterns](#56-swarm-frameworks-and-orchestration-patterns)
  - [5.7 Benchmarking LLM swarm intelligence](#57-benchmarking-llm-swarm-intelligence)
- [6. Application domains](#6-application-domains)
- [7. Comparison of approaches](#7-comparison-of-approaches)
- [8. Open challenges](#8-open-challenges)
- [9. Practical guidance](#9-practical-guidance)
- [10. Relevance to auto finance](#10-relevance-to-auto-finance)
- [11. References](#11-references)

---

## 1. Foundations of swarm intelligence

A swarm system has four defining properties:

| Property | Meaning | Biological example |
|---|---|---|
| **Decentralization** | No agent has global control or global knowledge | No ant directs the colony |
| **Local interaction** | Agents sense and communicate only with neighbors or the local environment | A bird tracks its nearest neighbors |
| **Simple rules** | Each agent follows a small set of behavioral rules | Follow pheromone; align, separate, cohere |
| **Emergence** | Complex global behavior arises from local interactions | Shortest-path trails, flock formation |

Self-organization rests on four ingredients:

1. **Positive feedback:** reinforce good solutions (pheromone accumulation, recruitment dances).
2. **Negative feedback:** prevent lock-in (pheromone evaporation, food exhaustion).
3. **Randomness:** explore new options (random walks, scout bees).
4. **Multiple interactions:** information spreads through many agent-to-agent or agent-to-environment exchanges.

The central design tension in every swarm algorithm is **exploration vs. exploitation**: how much the swarm follows the current best solution versus how much it keeps searching.

---

## 2. Taxonomy

```mermaid
flowchart TD
    A[Swarm Intelligence] --> B[Optimization Metaheuristics]
    A --> C[Collective Behavior & Control]
    A --> D[Agentic AI Integration]

    B --> B1[PSO: particles, velocities]
    B --> B2[ACO: pheromone trails]
    B --> B3[ABC: employed, onlooker, scout bees]
    B --> B4[Firefly, Cuckoo, Bat]
    B --> B5[GWO, WOA, others]

    C --> C1[Boids / flocking]
    C --> C2[Stigmergy]
    C --> C3[Response-threshold task allocation]
    C --> C4[Quorum sensing / consensus]

    D --> D1[LLMs as swarm operators: LMPSO]
    D --> D2[LLM-driven swarm agents]
    D --> D3[Decentralized agent swarms: market-based self-orchestration]
    D --> D4[Swarm search over prompts / workflows]
    D --> D5[Shared memory as digital pheromone]
```

---

## 3. Classical swarm intelligence algorithms

### 3.1 Particle Swarm Optimization (PSO)

Introduced by Kennedy and Eberhart (1995), PSO models a flock searching a continuous space. Each particle $i$ has a position $x_i$, a velocity $v_i$, its personal best $p_i$ and the swarm's global (or neighborhood) best $g$:

$$
v_i^{t+1} = w\, v_i^{t} + c_1 r_1 \left(p_i - x_i^{t}\right) + c_2 r_2 \left(g - x_i^{t}\right)
$$

$$
x_i^{t+1} = x_i^{t} + v_i^{t+1}
$$

where $w$ is the inertia weight, $c_1$ and $c_2$ are the cognitive and social coefficients, and $r_1, r_2 \sim U(0,1)$.

| Variant | Key idea |
|---|---|
| Inertia-weight / constriction PSO | Damps velocity for stable convergence |
| Local-best (ring, von Neumann) topologies | Slower information spread, so better exploration |
| Binary / discrete PSO | Velocities become bit-flip probabilities |
| Multi-objective PSO (MOPSO) | An archive of Pareto-optimal leaders |
| Comprehensive learning PSO (CLPSO) | Each dimension learns from a different exemplar |
| Quantum-behaved PSO (QPSO) | Probabilistic position update without velocity |

**Strengths:** few parameters, fast early convergence, easy to parallelize. **Weaknesses:** premature convergence on multimodal problems; weak on discrete or structured solution spaces without adaptation.

### 3.2 Ant Colony Optimization (ACO)

Introduced by Dorigo (1992), ACO models ants laying pheromone on paths. It is naturally suited to **combinatorial and graph problems**. Ant $k$ at node $i$ moves to node $j$ with probability:

$$
P_{ij}^{k} = \frac{\left[\tau_{ij}\right]^{\alpha} \left[\eta_{ij}\right]^{\beta}}{\sum_{l \in \mathcal{N}_i^{k}} \left[\tau_{il}\right]^{\alpha} \left[\eta_{il}\right]^{\beta}}
$$

where $\tau_{ij}$ is the pheromone level and $\eta_{ij}$ is heuristic desirability (e.g., $1/d_{ij}$). After each iteration, pheromone evaporates and is reinforced:

$$
\tau_{ij} \leftarrow (1 - \rho)\, \tau_{ij} + \sum_{k} \Delta \tau_{ij}^{k}
$$

| Variant | Key idea |
|---|---|
| Ant System (AS) | The original version; all ants deposit pheromone |
| Ant Colony System (ACS) | Pseudo-random proportional rule plus local pheromone updates |
| MAX–MIN Ant System (MMAS) | Bounds pheromone to $[\tau_{\min}, \tau_{\max}]$ to avoid stagnation |
| AntNet | Adaptive routing in communication networks |
| ACO for continuous domains (ACO-R) | Pheromone represented as Gaussian kernels |

**Applications:** TSP, vehicle routing, job-shop scheduling, network routing, feature selection.

### 3.3 Artificial Bee Colony (ABC)

Introduced by Karaboga (2005). The colony has three roles:

- **Employed bees** exploit known food sources (solutions) and perturb them locally.
- **Onlooker bees** choose sources with probability proportional to fitness, which intensifies the search around good solutions.
- **Scout bees** abandon sources that have not improved after a set number of trials and search randomly.

ABC's explicit **role division** between exploiting, selecting and exploring maps directly onto role-specialized agent teams.

### 3.4 Firefly, Cuckoo Search and Bat algorithms

| Algorithm | Inspiration | Mechanism | Notes |
|---|---|---|---|
| **Firefly Algorithm (FA)** (Yang, 2008) | Flashing fireflies | Dimmer fireflies move toward brighter ones; attraction decays with distance | Naturally finds multiple optima through sub-swarms |
| **Cuckoo Search (CS)** (Yang & Deb, 2009) | Brood parasitism | Lévy-flight steps plus abandonment of poor nests | Heavy-tailed steps aid global exploration |
| **Bat Algorithm (BA)** (Yang, 2010) | Echolocation | Frequency, loudness and pulse rate control exploration vs. exploitation | Adaptive balance over time |

### 3.5 Grey Wolf Optimizer and Whale Optimization Algorithm

- **Grey Wolf Optimizer (GWO)** (Mirjalili et al., 2014): the three best solutions (alpha, beta, delta) guide the rest of the pack. This is a **hierarchical leadership** structure.
- **Whale Optimization Algorithm (WOA)** (Mirjalili & Lewis, 2016): combines encircling prey, a spiral "bubble-net" update and random search.

Both are popular in engineering applications. However, they are frequently criticized for limited novelty relative to PSO and other existing methods (see [3.9](#39-a-note-on-the-metaphor-zoo)).

### 3.6 Bacterial Foraging and Glowworm Swarm Optimization

- **Bacterial Foraging Optimization (BFO)** (Passino, 2002): chemotaxis (tumble and swim), swarming, reproduction and elimination–dispersal.
- **Glowworm Swarm Optimization (GSO)** (Krishnanand & Ghose, 2005): agents carry luciferin and move toward brighter neighbors within an adaptive sensing range. GSO is designed for **multimodal** functions where several optima must be found at once.

### 3.7 Boids, flocking and collective motion

Reynolds' **Boids** model (1987) produces realistic flocking from three local rules:

1. **Separation:** avoid crowding neighbors.
2. **Alignment:** steer toward neighbors' average heading.
3. **Cohesion:** steer toward neighbors' average position.

Related models include the **Vicsek model** (self-propelled particles with noisy alignment) and **Olfati-Saber flocking** (control-theoretic flocking with obstacle avoidance and convergence proofs).

### 3.8 Swarm robotics control and task allocation

| Mechanism | Description | Use |
|---|---|---|
| **Response-threshold models** | Agent $i$ takes task $j$ with probability $s_j^2 / (s_j^2 + \theta_{ij}^2)$, where $s_j$ is task stimulus and $\theta_{ij}$ is agent threshold | Adaptive, decentralized division of labor |
| **Stigmergy** | Agents coordinate indirectly by modifying the environment | Construction, foraging, digital coordination |
| **Quorum sensing** | Commit to a decision once enough neighbors agree | Collective decision-making, site selection |
| **Market / auction-based allocation** | Agents bid for tasks | Multi-robot task allocation |
| **Evolutionary swarm robotics** | Evolve controllers for the swarm | Automated behavior design |

### 3.9 A note on the "metaphor zoo"

The field has produced hundreds of nature-inspired algorithms (wolves, whales, moths, harmony, and many more). Critics such as Sörensen (2015) have argued that many of these contribute **new metaphors rather than new mechanisms**. Many reduce to variants of PSO or differential evolution, and some even have a built-in bias toward the origin of the search space.

**Practical implication:** when choosing a swarm method, focus on the *mechanism*: the update rule, the information-sharing topology and how exploration is balanced against exploitation. Benchmark against strong baselines such as PSO, CMA-ES, differential evolution and ACO for combinatorial problems.

---

## 4. Core swarm mechanisms and their agentic analogues

The most transferable lesson from SI is that **swarm mechanisms are coordination patterns**. Each has a direct counterpart in agentic AI design:

| Swarm mechanism | Classical example | Agentic AI analogue |
|---|---|---|
| **Personal best / global best** | PSO $p_i$ and $g$ | Each agent keeps its best draft; a shared "best-so-far" artifact guides the others |
| **Pheromone trails (stigmergy)** | ACO $\tau_{ij}$ | Shared memory, blackboards or vector stores where agents leave scored traces |
| **Evaporation** | $(1 - \rho)\tau_{ij}$ | Memory decay, recency weighting, pruning stale context |
| **Role division** | ABC employed / onlooker / scout | Worker, reviewer and explorer agents |
| **Leader hierarchy** | GWO alpha / beta / delta | Top-$k$ agents or answers steer the rest |
| **Heavy-tailed exploration** | Cuckoo Lévy flights | Occasional high-temperature or "wild idea" agents |
| **Local neighborhoods** | Ring / von Neumann topologies | Restricted communication graphs to prevent herding |
| **Response thresholds** | Division of labor | Agents self-select tasks based on skill and workload |
| **Quorum sensing** | Bee site selection | Voting with agreement thresholds and early stopping |
| **Alignment / cohesion / separation** | Boids | Keep agents on-goal, share context, enforce diversity |

---

## 5. Swarm intelligence in Agentic AI

```mermaid
flowchart LR
    subgraph SI[Swarm Intelligence]
        S1[Search operators]
        S2[Local behavior rules]
        S3[Self-organization]
        S4[Population search]
        S5[Stigmergy]
    end
    subgraph AG[Agentic AI]
        A1[LLM as PSO / ACO operator]
        A2[LLM-prompted swarm agents]
        A3[Decentralized agent swarms]
        A4[Swarm search over prompts & workflows]
        A5[Shared memory / blackboard]
    end
    S1 --> A1
    S2 --> A2
    S3 --> A3
    S4 --> A4
    S5 --> A5
```

### 5.1 LLMs as swarm operators

Classical PSO struggles with **structured** solutions such as programs, expressions and permutations, because "velocity" has no natural meaning there. LLMs can provide that meaning:

- **Language Model PSO (LMPSO)** represents each particle's velocity as a **prompt** that generates the next candidate solution. This keeps the PSO paradigm but lets the LLM perform the update ([LMPSO, arXiv](https://arxiv.org/abs/2504.09247)).
- Evaluated on the traveling salesman problem (TSP), TSP heuristic improvement and symbolic regression, LMPSO was particularly effective where solutions are **structured sequences** such as mathematical expressions or programs ([LMPSO paper](https://arxiv.org/pdf/2504.09247)). The work was also published at IEEE ([IEEE Xplore](https://ieeexplore.ieee.org/document/11043021)).

**General pattern:** take a swarm algorithm and replace its numeric update with an LLM call that receives the agent's current solution, its personal best and the swarm's best, then proposes an improved solution. The same idea extends to:

- **LLM-ACO:** the LLM proposes path or schedule components, and pheromone statistics are kept numerically.
- **LLM-ABC:** employed-bee LLMs refine, onlooker LLMs select, and scout LLMs brainstorm new candidates.

### 5.2 LLM-driven swarm agents

Instead of coding each agent's rules, you **prompt** each agent with its local observations and let the LLM decide what to do:

- Jimenez-Romero, Yegenoglu and Blum replaced hard-coded agent programs in **NetLogo** with GPT-4o-driven prompts, applied to **ant colony foraging** and **bird flocking** ([Frontiers in AI, 2025](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1593017/full)).
- They compared **structured, rule-based prompts** with **autonomous, knowledge-driven prompts**, and showed that LLM agents can reproduce self-organizing, emergent swarm behavior ([Frontiers in AI, 2025](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1593017/full)).

**Implications:**

- Agent-based simulations become easier to build, since behaviors can be described in natural language.
- Behaviors can be richer and more context-aware than fixed rules.
- The costs are inference cost, latency and reduced reproducibility compared with deterministic rules.

### 5.3 Decentralized agent swarms and self-orchestration

Most production multi-agent systems use a **central orchestrator**. Swarm-style systems instead let agents decide who acts:

- **Market-based post-training (MPT)** jointly learns each agent's **action policy** and its **self-orchestration**. Agents submit **bids** expressing willingness to participate. Bids decide who acts, and collective outcomes are converted into local training credit, so **no central coordinating agent** is needed ([Xu et al., arXiv:2610.22322](https://arxiv.org/abs/2610.22322)).
- The authors report gains over monolithic post-training on embodied crafting, robot navigation and deep research tasks. They find that learned self-orchestration beats alternative coordination strategies when the action policies are the same ([Xu et al.](https://arxiv.org/abs/2610.22322)).
- They also report that trained swarms **adapt faster to related tasks**, **perform better with larger populations** at inference time, and lose less performance under **agent dropout** ([Xu et al.](https://arxiv.org/abs/2610.22322)).

This connects swarm intelligence with market mechanisms: bidding works like a learned **response threshold** (see [3.8](#38-swarm-robotics-control-and-task-allocation)).

### 5.4 Swarm-based optimization of agentic systems

Swarm algorithms can tune the agentic system itself. These problems are typically **black-box**, **noisy** and **non-differentiable**, which is where population methods do well:

| What is optimized | Swarm approach | Fitness signal |
|---|---|---|
| Prompts and instructions | LLM-PSO / ABC over prompt text | Task accuracy, judge score |
| Agent team composition | Binary PSO or ACO over which agents and models to include | Quality minus cost |
| Communication topology | ACO over edges (pheromone = usefulness of an edge) | Task success, token count |
| Workflow structure | Population search over code-represented workflows | Benchmark score |
| Hyperparameters (temperature, rounds, top-$k$) | PSO / Bayesian optimization hybrids | Accuracy per token |
| Tool routing | ACO-style reinforcement of successful tool paths | Tool success rate |

A typical objective is:

$$
\max_{\theta} \; \mathbb{E}\left[\text{Quality}(\theta)\right] - \lambda \cdot \text{Cost}(\theta)
$$

where $\theta$ is the system configuration and $\lambda$ prices tokens, latency or API spend.

### 5.5 Stigmergic coordination through shared memory

Stigmergy (indirect coordination through the environment) is the swarm mechanism that maps most naturally onto agentic AI:

- **Blackboard architectures:** agents post partial results to a shared workspace, and others pick them up.
- **Scored traces as "digital pheromones":** agents write their reasoning paths, tool sequences or solution fragments with quality scores. Later agents are drawn to high-scoring traces.
- **Evaporation as memory hygiene:** decay old or low-value entries so the swarm doesn't lock into stale strategies.
- **Benefits:** agents don't need direct messages, which scales better than all-to-all chat and keeps an audit trail.

```mermaid
sequenceDiagram
    participant A1 as Agent 1
    participant M as Shared Memory - pheromone store
    participant A2 as Agent 2
    participant A3 as Agent 3
    A1->>M: Write trace and score - deposit
    A2->>M: Read top-scored traces - follow trail
    A2->>M: Write improved trace - reinforce
    Note over M: Periodic decay - evaporation
    A3->>M: Read and explore low-visited region - scout
    A3->>M: Write new trace
```

### 5.6 Swarm frameworks and orchestration patterns

Practitioners use "agent swarm" more loosely, to mean **collaborating specialized agents with handoffs, parallelism and resilience** ([AI Wiki: Agent Swarms Guide](https://artificial-intelligence-wiki.com/agentic-ai/agent-architectures-and-components/agent-swarms-guide/)). Commonly cited frameworks include the Swarms AI framework, OpenAI Swarm and Agency Swarm ([AI Wiki](https://artificial-intelligence-wiki.com/agentic-ai/agent-architectures-and-components/agent-swarms-guide/)). Industry write-ups describe **swarm agentic AI** as goal-driven agents that collaborate without a central controller. They emphasize distributed intelligence, emergent behavior, stigmergy, and resilience and scalability ([Codewave](https://codewave.com/insights/future-agentic-ai-swarms/)).

| Pattern | Swarm-ness | Description |
|---|---|---|
| Orchestrator–worker | Low | A central planner delegates to specialists |
| Handoff chains | Low–Medium | Agents pass control to each other based on context |
| Parallel fan-out / fan-in | Medium | Many agents work in parallel; results are aggregated |
| Blackboard / stigmergic | High | Coordination through shared state |
| Market / bidding | High | Agents self-select tasks through bids |
| Fully emergent (local rules only) | Very high | No global coordinator; behavior emerges |

**Note:** many "swarm" frameworks are actually orchestrated multi-agent systems. True swarm intelligence requires **decentralization, local information and emergent coordination**.

### 5.7 Benchmarking LLM swarm intelligence

- **SwarmBench** tests LLMs as decentralized agents with **local perception only** (a $k \times k$ view) and **local communication**. It covers five tasks: Pursuit, Synchronization, Foraging, Flocking and Transport ([Ruan et al., arXiv:2505.04364](https://arxiv.org/abs/2505.04364)).
- Zero-shot results for leading LLMs show large task-dependent variation. Some rudimentary coordination appears, but current LLMs **struggle with robust long-range planning and adaptive strategy formation** under decentralized uncertainty ([Ruan et al.](https://arxiv.org/abs/2505.04364)).

**Takeaway:** LLMs do not automatically become good swarm members. Swarm structure (local rules, stigmergy, thresholds) still has to be engineered or learned.

---

## 6. Application domains

| Domain | Classical SI use | Agentic AI extension |
|---|---|---|
| **Logistics & routing** | ACO / PSO for VRP, TSP | LLM agents propose routes; ACO maintains pheromone statistics; dispatch agents bid for jobs |
| **Scheduling & manufacturing** | PSO / ABC for job-shop scheduling | Machine and job agents self-allocate through response thresholds; LLMs explain schedules |
| **Robotics & drones** | Flocking, swarm task allocation | LLM-driven swarm agents for high-level goals; learned self-orchestration under dropout |
| **Network routing & cloud** | AntNet, load balancing | Agent swarms routing requests across models, tools and regions |
| **Feature selection & ML** | Binary PSO / ACO for feature subsets | Agent swarms run AutoML experiments in parallel and share a leaderboard (digital pheromone) |
| **Hyperparameter & architecture search** | PSO-based tuning | Swarm search over prompts, workflows and agent teams |
| **Research & knowledge work** | — | Parallel research agents with shared memory; bidding for subtopics ([Xu et al.](https://arxiv.org/abs/2610.22322)) |
| **Simulation & social science** | Agent-based models | LLM-prompted agents in NetLogo-style simulations ([Frontiers in AI](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1593017/full)) |
| **Cybersecurity** | Swarm-based intrusion detection | Distributed defense agents sharing threat traces |
| **Finance** | PSO for portfolio optimization; ABM of markets | Agent swarms for scenario generation, risk signals and strategy search |

---

## 7. Comparison of approaches

### 7.1 Classical algorithms

| Algorithm | Search space | Exploration mechanism | Exploitation mechanism | Strengths | Weaknesses |
|---|---|---|---|---|---|
| PSO | Continuous (discrete variants exist) | Inertia, random coefficients | Personal and global best | Simple, fast | Premature convergence |
| ACO | Combinatorial / graphs | Probabilistic construction, evaporation | Pheromone reinforcement | Strong on routing and scheduling | Slow on large continuous problems |
| ABC | Continuous | Scout bees | Onlooker selection | Clear role split, robust | Slower convergence |
| Firefly | Continuous, multimodal | Random moves | Attraction to brighter agents | Finds multiple optima | $O(n^2)$ interactions |
| Cuckoo Search | Continuous | Lévy flights | Elitist nest replacement | Strong global search | Step-size tuning |
| GWO / WOA | Continuous | Random coefficients | Leader-guided updates | Easy to implement | Questioned novelty; origin bias |
| Boids / flocking | Physical / spatial | Noise | Alignment, cohesion | Emergent coordination | Not an optimizer |

### 7.2 Agentic integrations

| Approach | Agent type | Coordination | Scalability | Cost | Maturity |
|---|---|---|---|---|---|
| LLM as swarm operator (LMPSO) | LLM calls inside a metaheuristic | Algorithmic (pbest / gbest) | Medium | High per iteration | Early research |
| LLM-driven swarm agents | LLM per agent | Local rules via prompts | Low–Medium | Very high | Early research |
| Market-based self-orchestration | Trained LLM agents | Learned bidding | High | Training-heavy | Emerging (2026) |
| Stigmergic shared memory | Any agents | Indirect, through the environment | High | Low per message | Practical today |
| Swarm search over prompts and workflows | Offline optimizer | Population search | Medium | Many evaluations | Practical today |
| Orchestrated "swarm" frameworks | Specialized agents | Central or handoff | Medium | Moderate | Production-ready |

---

## 8. Open challenges

| Challenge | Description |
|---|---|
| **Cost of LLM-based particles** | Each swarm member is an LLM call, so populations × iterations get expensive quickly |
| **Long-range planning under local information** | Current LLMs struggle with decentralized coordination when information is incomplete ([SwarmBench](https://arxiv.org/abs/2505.04364)) |
| **Premature consensus / herding** | Swarms and LLM agents both tend to collapse onto early leaders; diversity has to be preserved deliberately |
| **Reproducibility** | LLM sampling adds non-determinism to swarm dynamics |
| **Credit assignment** | Attributing collective success to individual agents; market bidding is one promising approach ([Xu et al.](https://arxiv.org/abs/2610.22322)) |
| **Controllability and safety** | Emergent behavior is harder to predict, audit and constrain |
| **Security** | Poisoned "digital pheromones" or compromised agents can mislead the whole swarm |
| **Theory** | Convergence results for PSO and ACO don't carry over to LLM-driven updates |
| **Evaluation** | Few benchmarks measure swarm quality, cost and robustness together |
| **Hype vs. substance** | "Swarm" is often used for orchestrated systems that aren't decentralized |

---

## 9. Practical guidance

```mermaid
flowchart TD
    Q1{What do you need?}
    Q1 -->|Optimize a numeric black-box| R1[PSO / CMA-ES / DE baselines]
    Q1 -->|Optimize a route, schedule or graph| R2[ACO / MMAS; LLM-ACO if components are complex]
    Q1 -->|Optimize structured artifacts: code, prompts, formulas| R3[LLM-as-operator: LMPSO-style or LLM-ABC]
    Q1 -->|Coordinate many agents at runtime| Q2{Central orchestrator acceptable?}
    Q2 -->|Yes| R4[Orchestrator-worker + parallel fan-out]
    Q2 -->|No / need resilience| Q3{Can you train agents?}
    Q3 -->|Yes| R5[Market-based self-orchestration / learned bidding]
    Q3 -->|No| R6[Stigmergic shared memory + response thresholds]
    Q1 -->|Simulate collective behavior| R7[ABM with rule-based or LLM-prompted agents]
```

**Rules of thumb**

1. **Use mechanisms, not metaphors.** Pick an algorithm for its update rule and how it balances exploration and exploitation, and benchmark against PSO, DE, CMA-ES or ACO.
2. **Use LLMs only where structure demands it.** Use numeric swarms for numeric problems; bring in LLM operators for code, text and symbolic solutions.
3. **Prefer stigmergy to chatter.** Shared scored memory scales better and is easier to audit than all-to-all messaging.
4. **Engineer diversity.** Use local-neighborhood topologies, scout or explorer agents, and different temperatures or models to avoid herding.
5. **Put a price on cost.** Include tokens and latency in the fitness function with a multiplier $\lambda$.
6. **Plan for failures.** Swarms should degrade gracefully, so test with agent dropout.
7. **Keep humans in control.** Add guardrails, audit logs and kill switches on emergent behavior.

---

## 10. Relevance to auto finance

| Use case | Swarm approach | Agentic extension |
|---|---|---|
| **Feature selection for credit, fraud and repossession models** | Binary PSO / ACO over feature subsets | Parallel modeling agents share a scored feature leaderboard (digital pheromone) |
| **Hyperparameter tuning** | PSO hybrids for gradient-boosting and survival models | Swarm of tuning agents with shared results and early stopping |
| **Collections routing and scheduling** | ACO for field-agent routing; PSO for call-time scheduling | Channel agents self-allocate accounts through response thresholds |
| **Repossession and recovery logistics** | ACO for recovery-agent routing | Recovery agents bid for assignments |
| **Ancillary product pricing** | PSO / MOPSO for multi-objective price grids (margin, take rate, loss ratio) | LLM agents propose pricing rule structures; the swarm searches parameters |
| **Portfolio stress testing** | Agent-based simulation of borrowers and dealers | LLM-prompted borrower agents for behavioral scenarios |
| **Analytics copilots** | — | Stigmergic workspace for SQL, modeling and review agents |

---

## 11. References

**Web sources used in this review**

- Shinohara, Xu, Li & Iba, [Large Language Models as Particle Swarm Optimizers](https://arxiv.org/abs/2504.09247), arXiv:2504.09247, 2025 ([PDF](https://arxiv.org/pdf/2504.09247); [IEEE Xplore](https://ieeexplore.ieee.org/document/11043021)).
- Jimenez-Romero, Yegenoglu & Blum, [Multi-agent systems powered by large language models: applications in swarm intelligence](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1593017/full), *Frontiers in Artificial Intelligence*, 2025.
- Ruan, Huang, Wen & Sun, [Benchmarking LLMs' Swarm Intelligence (SwarmBench)](https://arxiv.org/abs/2505.04364), arXiv:2505.04364, 2025.
- Xu, Qi, Kiruga, Lakkaraju & Du, [Learning Self-Orchestration in Decentralized Agent Swarms](https://arxiv.org/abs/2610.22322), arXiv:2610.22322, 2026.
- Luo et al., [Large Language Model Agent: A Survey on Methodology, Applications and Challenges](https://arxiv.org/abs/2503.21460), arXiv:2503.21460, 2025.
- [Agent Swarms Guide: Multi-Agent Orchestration](https://artificial-intelligence-wiki.com/agentic-ai/agent-architectures-and-components/agent-swarms-guide/), AI Wiki, 2026.
- [Exploring the Future of Agentic AI Swarms](https://codewave.com/insights/future-agentic-ai-swarms/), Codewave, 2025.

**Classic texts**

- Kennedy & Eberhart, *Particle Swarm Optimization*, IEEE ICNN (1995).
- Dorigo & Stützle, *Ant Colony Optimization*, MIT Press (2004).
- Bonabeau, Dorigo & Theraulaz, *Swarm Intelligence: From Natural to Artificial Systems* (1999).
- Karaboga, *An Idea Based on Honey Bee Swarm for Numerical Optimization* (2005).
- Yang, *Nature-Inspired Metaheuristic Algorithms* (2008/2010).
- Mirjalili, Mirjalili & Lewis, *Grey Wolf Optimizer*, Advances in Engineering Software (2014).
- Reynolds, *Flocks, Herds and Schools: A Distributed Behavioral Model*, SIGGRAPH (1987).
- Brambilla et al., *Swarm Robotics: A Review from the Swarm Engineering Perspective*, Swarm Intelligence (2013).
- Sörensen, *Metaheuristics: The Metaphor Exposed*, International Transactions in Operational Research (2015).
