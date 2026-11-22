"""
Mission 07 - Part 2: Communications & Protocol Officer
Four-phase Monte Carlo Tree Search guided by policy priors P_theta(a|s) and the PUCT rule:

    PUCT(s, a) = Q(s, a) + c_puct * P_theta(a|s) * sqrt(N(s)) / (1 + N(s, a))
    Q(s, a) = W(s, a) / N(s, a) if N(s, a) > 0 else 0.0,   N(s) = max(1, parent.visit_count)

Phases: select_leaf -> expand -> simulate_rollout -> backpropagate. One simulation = one evaluator call.

Run: python mcts_protocol.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

ExpandFn = Callable[[str], Sequence[Tuple[str, float]]]
RolloutEvaluator = Callable[["MCTSNode"], float]


def puct(value_sum: float, visit_count: int, prior: float, parent_visits: int, c_puct: float) -> float:
    """The exact PUCT formula of the brief, as a pure function."""
    q = value_sum / visit_count if visit_count > 0 else 0.0
    n_s = max(1, parent_visits)
    return q + c_puct * prior * math.sqrt(n_s) / (1 + visit_count)


@dataclass(eq=False)
class MCTSNode:
    state: str
    prior: float = 1.0
    parent: Optional["MCTSNode"] = field(default=None, repr=False)
    children: List["MCTSNode"] = field(default_factory=list, repr=False)
    visit_count: int = 0
    value_sum: float = 0.0
    is_terminal: bool = False
    expanded: bool = False
    cached_reward: Optional[float] = None      # terminal states are verified once, then reused

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0

    def get_trajectory(self) -> List[str]:
        chain, node = [], self
        while node is not None:
            chain.append(node.state)
            node = node.parent
        return chain[::-1]


class MCTSEngine:
    def __init__(self, c_puct: float = 1.5, is_terminal_fn: Optional[Callable[[str], bool]] = None):
        self.c_puct = c_puct
        self.is_terminal_fn = is_terminal_fn or (lambda state: False)
        self.simulations = 0          # completed select-expand-evaluate-backup cycles
        self.evaluations = 0          # verifier calls actually spent (the compute budget)
        self.best_terminal: Optional[MCTSNode] = None
        self.best_terminal_reward = -1.0

    def puct_score(self, child: MCTSNode) -> float:
        parent_visits = child.parent.visit_count if child.parent is not None else 0
        return puct(child.value_sum, child.visit_count, child.prior, parent_visits, self.c_puct)

    def select_best_child(self, node: MCTSNode) -> MCTSNode:
        """argmax PUCT; ties go to the earlier (higher-prior after sorting) child."""
        return max(node.children, key=self.puct_score)

    # Phase 1
    def select_leaf(self, root: MCTSNode) -> MCTSNode:
        node = root
        while node.expanded and node.children and not node.is_terminal:
            node = self.select_best_child(node)
        return node

    # Phase 2
    def expand(self, node: MCTSNode, candidate_priors: Sequence[Tuple[str, float]]) -> List[MCTSNode]:
        node.expanded = True
        total = sum(p for _, p in candidate_priors)
        for state, prior in sorted(candidate_priors, key=lambda sp: -sp[1]):
            p = prior / total if total > 0 else 1.0 / len(candidate_priors)
            node.children.append(MCTSNode(state, p, node, is_terminal=self.is_terminal_fn(state)))
        return node.children

    # Phase 3
    def simulate_rollout(self, node: MCTSNode, rollout_evaluator: RolloutEvaluator) -> float:
        if node.cached_reward is not None:
            return node.cached_reward
        reward = min(1.0, max(0.0, float(rollout_evaluator(node))))
        self.evaluations += 1
        if node.is_terminal:
            node.cached_reward = reward
        if node.is_terminal and reward > self.best_terminal_reward:
            self.best_terminal, self.best_terminal_reward = node, reward
        return reward

    # Phase 4
    def backpropagate(self, node: MCTSNode, reward: float) -> None:
        while node is not None:
            node.visit_count += 1
            node.value_sum += reward
            node = node.parent

    def search(self, root: MCTSNode, expand_fn: ExpandFn, rollout_evaluator: RolloutEvaluator,
               num_simulations: int = 100, stop_reward: Optional[float] = 0.999,
               max_iterations: Optional[int] = None) -> MCTSNode:
        """
        Select-expand-evaluate-backup cycles (AlphaZero style: the selected leaf is expanded and its own value is
        estimated) until `num_simulations` verifier calls are spent. Revisiting an already verified terminal reuses
        its cached reward (no new call) but still counts as a cycle; `max_iterations` (default 10x) caps cycles.
        Stops early once a terminal with reward >= stop_reward is found. Returns the best verified terminal if one
        was reached, otherwise the end of the most-visited path.
        """
        max_iterations = max_iterations or 10 * num_simulations
        while self.evaluations < num_simulations and self.simulations < max_iterations:
            leaf = self.select_leaf(root)
            if not leaf.is_terminal and not leaf.expanded:
                self.expand(leaf, expand_fn(leaf.state))
            reward = self.simulate_rollout(leaf, rollout_evaluator)
            self.backpropagate(leaf, reward)
            self.simulations += 1
            if stop_reward is not None and self.best_terminal_reward >= stop_reward:
                break
        if self.best_terminal is not None and self.best_terminal_reward >= (stop_reward or 0.0):
            return self.best_terminal
        node = root
        while node.children:
            node = max(node.children, key=lambda c: (c.visit_count, c.q_value))
        return node


def main():
    import sgr_environment as env

    print("PUCT worked example (c_puct = 1.5):")
    for w, n, p, parent in [(0.0, 0, 0.5, 0), (0.0, 0, 0.5, 9), (3.0, 4, 0.2, 9), (0.9, 1, 0.4, 9)]:
        print(f"  W={w}, N(s,a)={n}, P={p}, parent N={parent}: PUCT = {puct(w, n, p, parent, 1.5):.4f}")

    # one explicit pass through the four phases
    engine = MCTSEngine(c_puct=1.5)
    root = MCTSNode("s0")
    leaf = engine.select_leaf(root)
    engine.expand(leaf, [("s0->a", 0.7), ("s0->b", 0.3)])
    reward = engine.simulate_rollout(leaf.children[0], lambda node: 0.8)
    engine.backpropagate(leaf.children[0], reward)
    print(f"Four phases on a toy tree: root N={root.visit_count}, W={root.value_sum}; "
          f"child a N={root.children[0].visit_count}, Q={root.children[0].q_value}; "
          f"next selection -> {engine.select_leaf(root).state}")

    def expand_fn(state):
        kids = env.generate_children(state)
        return list(zip(kids, env.policy_prior(state, kids, seed=7)))

    for flip in (0.0, 0.1):
        prm = env.NoisyPRM(flip_rate=flip, seed=7)
        engine = MCTSEngine(c_puct=1.5, is_terminal_fn=env.is_terminal)
        root = MCTSNode(env.root_state((3, 3, 8, 8)))
        best = engine.search(root, expand_fn, lambda node: prm(node.state), num_simulations=100)
        print(f"MCTS on (3, 3, 8, 8), flip={flip:.1f}: solved={env.is_solution(best.state)} answer={best.state} "
              f"verifier calls={engine.evaluations} simulations={engine.simulations} root visits={root.visit_count}")
        top = sorted(root.children, key=lambda c: -c.visit_count)[:3]
        print("  most-visited first thoughts:",
              [(c.state, c.visit_count, round(c.q_value, 3), round(c.prior, 3)) for c in top])


if __name__ == "__main__":
    main()
