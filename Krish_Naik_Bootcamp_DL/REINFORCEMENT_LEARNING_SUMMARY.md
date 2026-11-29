# Reinforcement Learning — Key Concepts

Synthesized from the structure and topics in *Fundamentals of Deep Learning* (Buduma et al.), Chapter on Deep Reinforcement Learning.  
High-level overview of core RL ideas covered in the book.

---

## 1. What Is Reinforcement Learning?

- Agent interacts with an environment.
- At each step: observe state \( s \), take action \( a \), receive reward \( r \), transition to new state \( s' \).
- Goal: learn a **policy** that maximizes expected cumulative reward over time.
- Distinct from supervised learning (no labeled “correct” actions; only sparse reward signal).

Classic examples: Atari games, pole-cart balancing, robotics.

---

## 2. Markov Decision Processes (MDPs)

Formal framework for RL:
- **State space** \( S \)
- **Action space** \( A \)
- **Transition function** \( P(s'|s,a) \)
- **Reward function** \( R(s,a,s') \)
- **Discount factor** \( \gamma \in [0,1) \)

**Markov property**: future depends only on current state (not full history).

---

## 3. Returns and Discounting

- **Future return**: sum of rewards from a time step onward.
- **Discounted future return**:

\[
G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots = \sum_{k=0}^{\infty} \gamma^k r_{t+k}
\]

Discounting prioritizes nearer rewards and keeps the sum finite.

---

## 4. Explore vs Exploit

- **Exploitation**: take the action currently believed to be best.
- **Exploration**: try other actions to discover potentially better ones.
- **ε-greedy**: with probability ε take random action; otherwise take greedy action.
- **Annealed ε-greedy**: gradually reduce ε over training (explore early, exploit later).

---

## 5. Policy vs Value Methods

- **Policy-based**: directly learn the policy \( \pi(a|s) \).
  - Example: Policy Gradients.
- **Value-based**: learn a value function (how good a state or state-action pair is), then derive the policy.
  - Example: Q-Learning / DQN.

---

## 6. Policy Gradients

- Parameterize policy with a neural network.
- Update parameters in the direction that increases expected return.
- Classic example: pole-cart balancing with OpenAI Gym.
- Variants: Trust-Region Policy Optimization (TRPO), Proximal Policy Optimization (PPO) — more stable updates.

---

## 7. Q-Learning and Deep Q-Networks (DQN)

- **Q-function** \( Q(s,a) \): expected return of taking action \( a \) in state \( s \) and then following the optimal policy.
- **Bellman equation**:

\[
Q(s,a) = \mathbb{E}\left[ r + \gamma \max_{a'} Q(s',a') \right]
\]

- **DQN**: approximate Q-function with a deep neural network.
- Key innovations for stability:
  - **Experience Replay**: store transitions in a buffer and sample randomly (breaks correlation).
  - **Target Network**: slowly updated copy of the Q-network used for targets (reduces moving-target problem).
- Famous result: DQN learning to play Atari games from raw pixels (Mnih et al.).

---

## 8. Practical Notes from the Book’s Coverage

- OpenAI Gym is used for environments (pole-cart, Breakout, etc.).
- Stacking frames helps satisfy the Markov assumption when the true state is not fully observable from one frame.
- Later improvements mentioned: Deep Recurrent Q-Networks, Asynchronous Advantage Actor-Critic (A3C), unsupervised auxiliary tasks.

---

## 9. How This Fits with Existing Materials

| Topic | Related Documents |
|-------|-------------------|
| Foundations | `FUNDAMENTALS_DL_SUMMARY.md` |
| Neural nets & training | `BOOK_CONCEPTS_EXPANDED.md`, exercise notebooks |
| Sequence / attention | `TRANSFORMERS_IN_DEPTH.md` |
| Generative | `GENERATIVE_AND_INTERPRETABILITY.md` |
| RL | This document |

RL is a distinct paradigm (trial-and-error with rewards) that builds on the neural network foundations covered earlier.

Last updated: 2026-11-30