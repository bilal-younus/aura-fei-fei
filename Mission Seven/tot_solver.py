"""
Mission 07 - Part 1: Systems Architect
Tree-of-Thoughts solver: breadth-first beam search (ToT-BFS) and depth-first backtracking (ToT-DFS)
under a strict inference budget.

Cost model: one *expansion* = one generated child thought that is scored by the evaluator (one verifier call).
`max_expansions` caps that number; once `expansion_count >= max_expansions` no new child is created.
`cumulative_score` is the product of step scores along the path (the joint-validity reduction of Part 3).

Run: python tot_solver.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

GeneratorFn = Callable[[str], List[str]]
EvaluatorFn = Callable[[str], float]


@dataclass(eq=False)
class ThoughtNode:
    state: str
    depth: int = 0
    step_score: float = 1.0
    cumulative_score: float = 1.0
    parent: Optional["ThoughtNode"] = field(default=None, repr=False)
    children: List["ThoughtNode"] = field(default_factory=list, repr=False)
    is_terminal: bool = False

    def add_child(self, state: str, step_score: float, is_terminal: bool = False) -> "ThoughtNode":
        child = ThoughtNode(state, self.depth + 1, step_score, self.cumulative_score * step_score, self, [], is_terminal)
        self.children.append(child)
        return child

    def get_trajectory(self) -> List[str]:
        """Reasoning chain from the root to this node."""
        chain, node = [], self
        while node is not None:
            chain.append(node.state)
            node = node.parent
        return chain[::-1]


class TreeOfThoughtsSolver:
    def __init__(self, beam_width: int = 3, max_expansions: int = 100, prune_threshold: float = 0.3,
                 solution_threshold: float = 0.99, is_terminal_fn: Optional[Callable[[str], bool]] = None):
        if beam_width < 1 or max_expansions < 1:
            raise ValueError("beam_width and max_expansions must be >= 1")
        self.beam_width = beam_width
        self.max_expansions = max_expansions
        self.prune_threshold = prune_threshold
        self.solution_threshold = solution_threshold
        self.is_terminal_fn = is_terminal_fn or (lambda state: False)
        self.reset()

    def reset(self):
        self.expansion_count = 0
        self.pruned_count = 0
        self.backtrack_count = 0
        self.events: List[str] = []

    @property
    def budget_exhausted(self) -> bool:
        return self.expansion_count >= self.max_expansions

    def _expand(self, node: ThoughtNode, generator_fn: GeneratorFn, evaluator_fn: EvaluatorFn,
                max_depth: int) -> List[ThoughtNode]:
        """Generate and score children of `node` until the budget runs out; drop those below prune_threshold."""
        kept = []
        for state in generator_fn(node.state):
            if self.budget_exhausted:
                self.events.append(f"budget exhausted at {self.expansion_count} expansions")
                break
            self.expansion_count += 1
            score = float(evaluator_fn(state))
            if score < self.prune_threshold:
                self.pruned_count += 1
                continue
            terminal = node.depth + 1 >= max_depth or self.is_terminal_fn(state)
            kept.append(node.add_child(state, score, terminal))
        return kept

    @staticmethod
    def _best(nodes: List[ThoughtNode]) -> Optional[ThoughtNode]:
        """Highest-scoring terminal node if any, else the deepest, highest-scoring node."""
        if not nodes:
            return None
        return max(nodes, key=lambda n: (n.is_terminal, n.depth, n.cumulative_score, n.step_score))

    # ------------------------------------------------------------------------------- ToT-BFS
    def bfs_beam_search(self, root: ThoughtNode, generator_fn: GeneratorFn, evaluator_fn: EvaluatorFn,
                        max_depth: int) -> ThoughtNode:
        self.reset()
        frontier, seen = [root], [root]
        for depth in range(1, max_depth + 1):
            candidates = []
            for node in frontier:
                if node.is_terminal:
                    continue
                candidates.extend(self._expand(node, generator_fn, evaluator_fn, max_depth))
                if self.budget_exhausted:
                    break
            if not candidates:
                self.events.append(f"depth {depth}: no surviving candidates")
                break
            frontier = sorted(candidates, key=lambda n: (n.cumulative_score, n.step_score), reverse=True)[:self.beam_width]
            seen.extend(frontier)
            self.events.append(f"depth {depth}: {len(candidates)} candidates -> beam {[round(n.cumulative_score, 3) for n in frontier]}")
            if self.budget_exhausted:
                break
        return self._best(seen)

    # ------------------------------------------------------------------------------- ToT-DFS
    def dfs_backtrack_search(self, root: ThoughtNode, generator_fn: GeneratorFn, evaluator_fn: EvaluatorFn,
                             max_depth: int) -> ThoughtNode:
        """
        Expand a node, then descend into its best child first. Backtrack (chronologically, to the most recent
        node with an untried child) on a dead end, a terminal that is not a solution, or a score below the
        prune threshold. Stops at the first terminal with step_score >= solution_threshold or when the budget ends.
        """
        self.reset()
        best: List[ThoughtNode] = [root]

        def visit(node: ThoughtNode) -> Optional[ThoughtNode]:
            if node.is_terminal or node.depth >= max_depth:
                if node.step_score >= self.solution_threshold:
                    return node
                self.backtrack_count += 1
                self.events.append(f"backtrack from terminal at depth {node.depth} (score {node.step_score:.2f})")
                return None
            children = self._expand(node, generator_fn, evaluator_fn, max_depth)
            if not children:
                self.backtrack_count += 1
                self.events.append(f"backtrack from dead end at depth {node.depth}")
                return None
            for child in sorted(children, key=lambda n: n.step_score, reverse=True):
                best.append(child)
                found = visit(child)
                if found is not None:
                    return found
                if self.budget_exhausted:
                    return None
            self.backtrack_count += 1
            return None

        found = visit(root)
        return found if found is not None else self._best(best)


def main():
    import sgr_environment as env

    puzzle = (3, 3, 8, 8)
    print(f"Puzzle {puzzle}: reach 24 (classic hard case 8/(3-8/3))")
    for flip in (0.0, 0.1):
        prm = env.NoisyPRM(flip_rate=flip, seed=7)
        solver = TreeOfThoughtsSolver(beam_width=3, max_expansions=100, prune_threshold=0.3,
                                      is_terminal_fn=env.is_terminal)
        for name, method in (("ToT-BFS", solver.bfs_beam_search), ("ToT-DFS", solver.dfs_backtrack_search)):
            node = method(ThoughtNode(env.root_state(puzzle)), env.generate_children, prm, max_depth=3)
            print(f"  flip={flip:.1f} {name}: solved={env.is_solution(node.state)} answer={node.state} "
                  f"expansions={solver.expansion_count} pruned={solver.pruned_count} backtracks={solver.backtrack_count}")
            print(f"    trajectory: {' -> '.join(node.get_trajectory())}")

    # budget enforcement and beam width on a wide synthetic tree
    solver = TreeOfThoughtsSolver(beam_width=2, max_expansions=7, prune_threshold=0.5)
    gen = lambda s: [f"{s}.{i}" for i in range(3)]
    ev = lambda s: 0.9 if s.endswith("0") else (0.6 if s.endswith("1") else 0.2)
    node = solver.bfs_beam_search(ThoughtNode("r"), gen, ev, max_depth=4)
    print(f"Synthetic tree, B=2, budget 7: returned {node.state} at depth {node.depth}, expansions "
          f"{solver.expansion_count}, pruned {solver.pruned_count}")
    for event in solver.events:
        print("   ", event)


if __name__ == "__main__":
    main()
