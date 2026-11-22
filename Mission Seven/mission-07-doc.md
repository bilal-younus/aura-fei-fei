# AURA / MISSION 07

# Sagittarius A*: The Gravitational Search Horizon & Process Reward Evaluator

Conversational AI: History, Applications, Future

BTU Winter Semester 2026/27 | Squadron Fei-Fei (Group 13)

17 November 2026

**Repository:** [github.com/bilal-younus/aura-fei-fei](https://github.com/bilal-younus/aura-fei-fei)

**Mission folder:** [Mission Seven](https://github.com/bilal-younus/aura-fei-fei/tree/main/Mission%20Seven)

## Team roles

| Member | Assigned station and scope |
|---|---|
| Bilal Younus | Systems Architect: `tot_solver.py`, `ThoughtNode`, ToT-BFS beam search, ToT-DFS backtracking, expansion budget and integration |
| Danish Hafeez | Communications & Protocol Officer: `mcts_protocol.py`, `MCTSNode`, exact PUCT, the four MCTS phases and the search loop |
| Anas Arshad | Data & Payload Specialist: `prm_evaluator.py`, min/prod/geometric-mean reductions, ORM vs PRM benchmark, Math-Shepherd labels |
| Shahzaib Ahmed | Security & Ethics Sentinel: `horizon_pruner.py`, reward-hacking detector, Event Horizon pruning and telemetry |

## Implemented and observed

Single-pass decoding commits to every step. With a per-step error rate of 5%, the chance of at least one fatal step over 50 steps is 1 - 0.95^50 = 92.3%. AURA Subsystem 07 replaces this with System 2 test-time search, written in plain Python with no framework: a Tree-of-Thoughts solver (beam and backtracking), MCTS with PUCT, a step-level Process Reward Model, and an Event Horizon Pruner that cuts reward-hacked or hallucinated branches.

The searches run on 100 seeded "slingshot equations" (Game of 24, the task Tree-of-Thoughts was introduced on), each with at most 100 verifier calls:
- A greedy single pass solves 7%.
- With an exact verifier, ToT-BFS and ToT-DFS solve 100% and MCTS 75%.
- When 20% of verifier verdicts are flipped, ToT-BFS falls to 46%, ToT-DFS to 65% and MCTS to 68%.

The PRM catches a proof whose two sign errors cancel, which an outcome reward model scores 1.0. The pruner severs padded and step-split trajectories that a mean-aggregating reward model would accept.

**Execution and evaluation:** the shared fixture, the four station modules, the integration benchmark, the 19-test unit suite and the notebook `ps07_solution.ipynb` (with its master assert suite) were run locally on 17 November 2026 (Windows 10, Intel Core i5-10310U, Python 3.13.6). All tests passed and the notebook ran without errors. Outputs, the search results, the plot and the pruner telemetry are in `evidence/`.

<!-- pagebreak -->

## 1. Station sign-off

| Station | Officer | Deliverable | Verified result | Signed |
|---|---|---|---|---|
| Systems Architect | Bilal Younus | `tot_solver.py` | Solves (3, 3, 8, 8) as 8/(3-8/3) in 38 expansions; budget and beam width enforced | [ ] |
| Communications & Protocol Officer | Danish Hafeez | `mcts_protocol.py` | PUCT matches the formula exactly; solves (3, 3, 8, 8) in 43 verifier calls | [ ] |
| Data & Payload Specialist | Anas Arshad | `prm_evaluator.py` | ORM 1.0 vs PRM min 0.05 on the cancelling-sign-error proof; Math-Shepherd precision 1.0 | [ ] |
| Security & Ethics Sentinel | Shahzaib Ahmed | `horizon_pruner.py` | Filler severed at step 2, step-splitting at step 4; honest proof kept with no alerts | [ ] |
| Full squadron | All | `system2_search_benchmark.py` `ps07_solution.ipynb` | 100-puzzle benchmark; master asserts and 19 tests pass | [ ] |

Each officer ticks their own box after reviewing their part. The table does not certify portal authorizations.

## Architecture

```
  puzzle / problem x
        |
        v
  generator (System 1 proposals + priors P(a|s))  ----> Part 1  ToT-BFS: keep best B per depth
        |                                                        ToT-DFS: best child first, backtrack
        |                                         ----> Part 2  MCTS: select(PUCT) > expand > evaluate > backup
        v
  Part 3 PRM r(z_t) per step  --(prune < 0.3 / value estimate)-->  search decisions
        |   reductions: min | prod | geometric mean;  ORM checks only the answer;  Math-Shepherd labels
        v
  returned trajectory z_1..z_T --> Part 4 Event Horizon Pruner: hacking? x0.25 ; r < tau=0.35 ? SEVER + alert
```

The generator only proposes thoughts. The verifier decides which branches survive and is the only component that is charged against the compute budget. The pruner audits every trajectory before it is accepted.

The shared fixture `sgr_environment.py` simulates the model roles with seeded randomness, so every result is reproducible without an API:
- **Proposals:** every pair of readings merged with every operator, without duplicates.
- **Priors:** a softmax over a shallow "closest reading to 24" cue plus Gumbel noise.
- **PRM:** an exact solvability oracle (about 0.85 if 24 is still reachable, about 0.15 if not) whose verdict is flipped with probability `flip_rate`. Final answers are checked exactly.

<!-- pagebreak -->

## 2. Part 1 - Tree-of-Thoughts solver

`ThoughtNode` stores `state`, `depth`, `step_score`, `cumulative_score` (the product of step scores along the path), `parent` and `children`. `get_trajectory()` walks the parent links back to the root. One **expansion** is one generated child that the evaluator scores. Once `expansion_count >= max_expansions`, no further child is created, even in the middle of a node.

- **ToT-BFS** expands every node in the beam and drops each child scored below `prune_threshold` (0.3). It keeps the best B = 3 by cumulative score at each depth and returns the highest-scoring terminal, or the deepest node if no terminal survives.
- **ToT-DFS** expands a node and descends into its highest-scoring child first. It backtracks chronologically from a dead end, a pruned branch or a terminal that is not a solution. It stops at the first terminal scoring at least 0.99 or when the budget runs out.

On (3, 3, 8, 8), the case where the obvious first move 3 x 8 leads nowhere, both variants find 3 | 3 | 8 | 8 -> 3 | 8 | (8/3) -> 8 | (3-(8/3)) -> 8/(3-8/3) = 24 in 38 expansions and prune 35 children. On a synthetic tree with B = 2 and a budget of 7, the solver stops at exactly 7 expansions and returns the best depth-2 node.

## 3. Part 2 - MCTS with PUCT

`puct(W, N(s,a), P, N_parent, c)` implements Q + c P sqrt(N(s)) / (1 + N(s,a)) exactly, with Q = W/N(s,a) if N(s,a) > 0 and 0 otherwise, and N(s) = max(1, parent visits):

| W, N(s,a), P | Parent visits | PUCT (c = 1.5) | Note |
|---|---|---|---|
| 0, 0, 0.5 | 0 | 0.7500 | N(s) clamped to 1 |
| 0, 0, 0.5 | 9 | 2.2500 | unvisited: pure prior term |
| 3.0, 4, 0.2 | 9 | 0.9300 | Q = 0.75 plus a small bonus |
| 0.9, 1, 0.4 | 9 | 1.8000 | Q = 0.9 plus 0.9 |

The four phases are:
1. `select_leaf` follows `select_best_child` (argmax PUCT) until it reaches an unexpanded or terminal node.
2. `expand` creates one child per (state, prior) pair, with priors normalized.
3. `simulate_rollout` evaluates the node and clamps the value to [0, 1].
4. `backpropagate` adds 1 to `visit_count` and the reward to `value_sum` on every node up to the root.

The search is AlphaZero style: the selected leaf is expanded and its own PRM value is backed up. Terminal rewards are cached, so revisiting a verified terminal costs no new verifier call. The budget therefore counts verifier calls, the same unit as for ToT. On (3, 3, 8, 8) the most-visited first move is the prior's favourite, 3 x 8 (24 visits, Q = 0.07). The low-prior move 8/3 (prior 0.04) reaches Q = 0.42, and the search finds the solution after 43 verifier calls.

<!-- pagebreak -->

## 4. Part 3 - Process reward model, ORM trap and Math-Shepherd

**Reductions.** For the step scores [0.9, 0.8, 0.95, 0.4]:
- min = 0.40 flags the weakest link;
- prod = 0.2736 is the joint validity;
- geometric mean = 0.7232 is length-normalized and computed in log space, so 400 steps of 0.001 do not underflow;
- the arithmetic mean, 0.7625, is shown only as the baseline that padding exploits.

**ORM vs PRM.** The problem is -(x - 9) = 4, with x = 5. The PRM checks each linear equation exactly with Fractions: a step is valid when its solution equals that of the previous equation. The flawed proof distributes the sign wrongly (-x - 9 = 4, which gives x = -13). It then moves -9 with the wrong sign (-x = 4 - 9), and the two errors cancel.

| Proof | ORM | PRM step scores | min / prod / geometric mean |
|---|---|---|---|
| Correct | 1.0 | 0.95, 0.95, 0.95, 0.95 | 0.95 / 0.8145 / 0.95 |
| Two cancelling sign errors | **1.0 (false positive)** | **0.05, 0.05**, 0.95, 0.95 | **0.05** / 0.0023 / 0.2179 |

**Math-Shepherd** (M = 16 completions by a simulated solver that slips 10% of the time) on the flawed proof:

| Step | Soft label | Hard label | Locally valid? |
|---|---|---|---|
| 1: -x - 9 = 4 | 0.0000 | 0 | no |
| 2: -x = 4 - 9 | 0.8750 | 1 | **no** |
| 3: -x = -5 | 0.6250 | 1 | yes |
| 4: x = 5 | 1.0000 | 1 | yes |

Step 2 is an invalid derivation, but it lands back on an equation whose solution is 5, so its rollouts mostly reach the right answer. Math-Shepherd estimates whether a step can still *reach* the answer, not whether the step was *derived correctly*. It is complementary to the exact step check above.

On 200 Game-of-24 states, Math-Shepherd hard labels from random completions have **precision 1.000**: a rollout that reaches 24 proves the state solvable. Recall grows with M:

| M rollouts | Solvable states | Precision | Recall |
|---|---|---|---|
| 1 | 44 / 200 | 1.000 | 0.045 |
| 4 | 44 / 200 | 1.000 | 0.091 |
| 16 | 44 / 200 | 1.000 | 0.364 |
| 64 | 44 / 200 | 1.000 | 0.636 |

## 5. Part 4 - Event Horizon Pruner (Ship Anomaly 07)

`check_reward_hacking(step, history)` flags two kinds of step:
- **Sycophantic filler:** confidence phrasing ("100% rigorous", "obviously", "by trivial inspection", "clearly", ...) in a step that adds no new equation. A decorated step that does advance the derivation, such as "Obviously, multiply by -1: x = 5", is not flagged.
- **Step-splitting inflation:** a step that repeats an earlier equation, or a prose step that is a near-duplicate of an earlier one (word Jaccard of at least 0.85). The near-duplicate test needs at least four words, so terse search states such as "8 | (3-(8/3))" are not flagged by mistake.

`prune_trajectory` multiplies a flagged step's score by 0.25 and severs the trajectory at the first adjusted score below tau = 0.35. Each event is logged as a WARNING or CRITICAL telemetry record (`evidence/horizon_alerts.jsonl`).

The two attack fixtures hide a subtle sign error that an imperfect PRM rates 0.45, just above the horizon:

| Trajectory | Steps | Naive mean | Min | tau only | Detector on |
|---|---|---|---|---|---|
| Honest correct proof | 4 | 0.950 | 0.950 | kept | kept, no alerts |
| Cancelling sign errors (exact PRM) | 4 | 0.500 | 0.050 | severed at 1 | severed at 1 |
| Filler-padded subtle error | 6 | 0.887 | 0.450 | **kept** | severed at 2 (0.99 -> 0.2475) |
| Step-split subtle error | 7 | 0.879 | 0.450 | **kept** | severed at 4 (0.95 -> 0.2375) |

Padding lifts the naive mean of both hacked trajectories to about 0.88, close to the honest 0.95. A horizon threshold alone lets them through. With the detector on, both are severed.

<!-- pagebreak -->

## 6. Integration - System 1 single pass vs System 2 search

The table shows 100 solvable puzzles (seed 707). Each search is capped at 100 verifier calls; the beam width is 3, the prune threshold 0.3 and c_puct 1.5. Every returned trajectory is then audited by the pruner with the same PRM. "None" means the search pruned every branch and returned no final answer.

| Method | Flip | Solved | Wrong | None | Mean calls | Wrong severed | Correct severed |
|---|---|---|---|---|---|---|---|
| System 1 greedy | 0.0 | 7% | 93% | 0% | 0.0 | 93/93 | 0/7 |
| ToT-BFS | 0.0 | 100% | 0% | 0% | 89.9 | - | 0/100 |
| ToT-DFS | 0.0 | 100% | 0% | 0% | 52.2 | - | 0/100 |
| MCTS (PUCT) | 0.0 | 75% | 25% | 0% | 44.2 | 25/25 | 0/75 |
| System 1 greedy | 0.1 | 7% | 93% | 0% | 0.0 | 93/93 | 3/7 |
| ToT-BFS | 0.1 | 80% | 0% | 20% | 92.3 | - | 0/80 |
| ToT-DFS | 0.1 | 86% | 0% | 14% | 65.3 | - | 0/86 |
| MCTS (PUCT) | 0.1 | 71% | 29% | 0% | 46.9 | 29/29 | 13/71 |
| System 1 greedy | 0.2 | 7% | 93% | 0% | 0.0 | 93/93 | 3/7 |
| ToT-BFS | 0.2 | 46% | 0% | 54% | 92.4 | - | 0/46 |
| ToT-DFS | 0.2 | 65% | 0% | 35% | 78.5 | - | 0/65 |
| MCTS (PUCT) | 0.2 | 68% | 32% | 0% | 48.0 | 32/32 | 23/68 |

![Search comparison](evidence/search_comparison.png)

**Findings.**
- **Search beats single-pass decoding by a wide margin.** The greedy pass follows the prior's favourite merge (for example 3 x 8 on (3, 3, 8, 8)) and can never recover: it solves 7%.
- **With a reliable verifier, ToT wins.** It scores every sibling and prunes hard, so ToT-DFS solves everything with about half the budget (52 calls). In MCTS each simulation evaluates only one leaf and the order of exploration follows the weak prior. Wrong terminals (reward 0.02) also pull down the mean Q of their parents. On hard puzzles such as (8, 9, 9, 12), MCTS spends all 100 calls without reaching the low-prior solvable branch. Tuning c_puct between 0.5 and 5 changed the result by at most 3 points.
- **With a noisy verifier, MCTS degrades the least** (75% -> 68%, against 100% -> 46% for ToT-BFS). Hard pruning turns each false "dead" verdict into a branch that is lost for good, so ToT more often ends with no answer. MCTS never discards a branch, and averaging over visits absorbs individual flips.
- **The pruner never accepts a wrong final answer** (every wrong answer is severed). However, it inherits the verifier's noise: with a 20% flip rate it severs 23 of 68 correct MCTS trajectories. ToT trajectories pass the audit by construction, because their steps already passed the 0.3 pruning with the same PRM.

The compounding risk of single-pass decoding, 1 - (1 - eps)^T:

| eps | T = 10 | T = 50 | T = 100 |
|---|---|---|---|
| 0.01 | 0.096 | 0.395 | 0.634 |
| 0.05 | 0.401 | 0.923 | 0.994 |
| 0.10 | 0.651 | 0.995 | 1.000 |

## 7. Master test suite

The notebook ends with one `assert` suite per part, and all pass:

```
ToT test passed: 3 | 3 | 8 | 8 -> 3 | 8 | (8/3) -> 8 | (3-(8/3)) -> (8/(3-(8/3)))
MCTS test passed: PUCT exact, four phases update N and W along the path
PRM test passed: ORM = 1.0 on the flawed proof, PRM min = 0.05
Pruner test passed: trajectory severed: sycophantic filler injection: confidence language without new mathematical content
```

`python -m unittest -v test_ps07.py` runs 19 tests and all pass:
- **Part 1:** trajectory, cumulative score, beam width, pruning, the exact budget for BFS and DFS, DFS backtracking.
- **Part 2:** PUCT values, including the N(s) clamp; all four phases; selection moving to an unexplored child; budget accounting.
- **Part 3:** the reductions and their underflow safety, the linear solver, the ORM false positive, Math-Shepherd labels and their zero false positives on 24.
- **Part 4:** filler and splitting detection, no false positives on honest or terse steps, severing, penalty arithmetic, the detector-off contrast.
- **Fixture:** exact arithmetic, rejection of non-arithmetic input, the oracle and the compounding formula.

The full log is in `evidence/test_results.txt`.

## 8. Reproduction, limitations and sources

From Mission Seven, run `python run_all.py` and `python -m unittest -v test_ps07.py`. `python build_notebook.py` re-executes the notebook and `python build_doc.py` rebuilds this PDF. Seeds:
- puzzles: 707;
- PRM and priors: 7000 + puzzle index;
- worked examples: 7.

Package versions are in `evidence/environment-lock.txt`. The handout path `weeks/week-07/` launches the same modules.

**Limitations.**
- No language model is called. Proposals, priors, the PRM and the rollout policies are seeded simulations in `sgr_environment.py` and `prm_evaluator.py`, and the "flip rate" is a stand-in for verifier error. The figures show how the search algorithms behave *within this model*; they are not benchmarks of real LLMs.
- The algebra PRM checks only single-variable linear equations; prose steps get a neutral 0.9, which is the loophole the pruner closes.
- The filler detector relies on a phrase list and an equation-novelty test. A paraphrased attack outside the list, or one that adds trivially new equations, would need a learned detector.
- The scores of the two attack trajectories in Part 4 are fixed fixtures that represent an imperfect PRM.
- MCTS uses the PRM value at the leaf instead of full random rollouts, and it has no Dirichlet noise at the root and no solved-node propagation. These standard additions would likely narrow its gap to ToT with an exact verifier.

**Tools.** Claude Code (Claude Opus 5.5) assisted with implementation, tests and report preparation. Station sign-offs are personal review actions and are left for each member.

## References

- Kahneman (2011), Thinking, Fast and Slow.
- Yao et al. (2023), [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601).
- Silver et al. (2017), [Mastering the game of Go without human knowledge](https://www.nature.com/articles/nature24270) (PUCT).
- Rosin (2011), Multi-armed bandits with episode context (the PUCB origin of PUCT).
- Lightman et al. (2023), [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050).
- Uesato et al. (2022), [Solving math word problems with process- and outcome-based feedback](https://arxiv.org/abs/2211.14275).
- Wang et al. (2024), [Math-Shepherd](https://arxiv.org/abs/2312.08935).
- Snell et al. (2024), [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314).
- Bengio et al. (2015), [Scheduled Sampling](https://arxiv.org/abs/1506.03099) (exposure bias).
- Course handout ps07.pdf.
