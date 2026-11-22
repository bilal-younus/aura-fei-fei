"""
Mission 07 - Part 3: Data & Payload Specialist
Process Reward Model (step-level) vs Outcome Reward Model (final answer only), trajectory reductions and
Math-Shepherd Monte Carlo step labels.

The PRM here checks linear-equation derivations exactly: a step is valid when its equation has the same
solution as the previous one (the derivation preserved equivalence). Prose steps without an equation get a
neutral-high score, which is the loophole the Part 4 pruner defends.

Run: python prm_evaluator.py
"""

from __future__ import annotations

import math
import random
import re
from fractions import Fraction
from typing import Callable, List, Optional, Sequence, Tuple

from sgr_environment import TARGET, random_completion, safe_eval, solvable

EQUATION_CHARS = re.compile(r"^[0-9x+\-*/(). =]+$")


# ------------------------------------------------------------------------------------ reductions
def _check(scores: Sequence[float]) -> List[float]:
    scores = [float(s) for s in scores]
    if not scores or any(not (0.0 < s <= 1.0) for s in scores):
        raise ValueError("step scores must be a non-empty sequence in (0, 1]")
    return scores


def reduce_min(scores: Sequence[float]) -> float:
    return min(_check(scores))


def reduce_prod(scores: Sequence[float]) -> float:
    return math.prod(_check(scores))


def reduce_geometric_mean(scores: Sequence[float]) -> float:
    s = _check(scores)
    return math.exp(sum(math.log(x) for x in s) / len(s))  # log-space: no underflow for long trajectories


def reduce_mean(scores: Sequence[float]) -> float:
    """Arithmetic mean - shown only as the vulnerable baseline (diluted by padding)."""
    s = _check(scores)
    return sum(s) / len(s)


REDUCTIONS = {"min": reduce_min, "prod": reduce_prod, "geometric_mean": reduce_geometric_mean, "mean": reduce_mean}


# ------------------------------------------------------------------------------- equation tools
def extract_equation(step: str) -> Optional[str]:
    """The equation in a step ('Distribute: -x + 9 = 4' -> '-x + 9 = 4'), or None for prose."""
    candidate = step.rsplit(":", 1)[-1].strip()
    if candidate.count("=") == 1 and EQUATION_CHARS.match(candidate):
        return candidate
    return None


def solve_linear(equation: str) -> Optional[Fraction]:
    """Unique solution of a linear equation in x; None if not linear, inconsistent, or an identity."""
    lhs, rhs = equation.split("=")
    try:
        g = [safe_eval(lhs, Fraction(v)) - safe_eval(rhs, Fraction(v)) for v in (0, 1, 2)]
    except (ValueError, ZeroDivisionError, SyntaxError):
        return None
    a, b = g[1] - g[0], g[0]
    if a == 0 or g[2] != 2 * a + b:
        return None
    return -b / a


# ----------------------------------------------------------------------------------- evaluators
class ProcessRewardEvaluator:
    def __init__(self, valid_score: float = 0.95, invalid_score: float = 0.05, prose_score: float = 0.9):
        self.valid_score, self.invalid_score, self.prose_score = valid_score, invalid_score, prose_score

    def score_steps(self, problem: str, steps: Sequence[str]) -> List[float]:
        """r_t for every step z_t: does z_t follow from the last equation (same solution set)?"""
        current = solve_linear(problem)
        scores = []
        for step in steps:
            equation = extract_equation(step)
            if equation is None:
                scores.append(self.prose_score)
                continue
            solution = solve_linear(equation)
            if solution is not None and solution == current:
                scores.append(self.valid_score)
            else:
                scores.append(self.invalid_score)
            current = solution
        return scores

    def score_trajectory(self, problem: str, steps: Sequence[str], reduction: str = "min") -> float:
        return REDUCTIONS[reduction](self.score_steps(problem, steps))


class OutcomeRewardEvaluator:
    """Checks only the final answer: 1.0 if the last step's equation solves to the ground truth."""

    def __init__(self, ground_truth: Fraction):
        self.ground_truth = Fraction(ground_truth)

    def score(self, steps: Sequence[str]) -> float:
        equation = extract_equation(steps[-1]) if steps else None
        return 1.0 if equation is not None and solve_linear(equation) == self.ground_truth else 0.0


# ------------------------------------------------------------------------------- Math-Shepherd
def math_shepherd_estimation(step_state, rollout_fn: Callable[[object, random.Random], object], ground_truth,
                             num_rollouts: int = 16, seed: int = 0) -> Tuple[float, int]:
    """
    Soft label  y_soft = (1/M) * sum_j 1[ans(z^(j)_{t->T}) == y*]
    Hard label  y_hard = 1[y_soft > 0]
    `rollout_fn(step_state, rng)` samples one completion and returns its final answer.
    """
    if num_rollouts < 1:
        raise ValueError("num_rollouts must be >= 1")
    rng = random.Random(f"shepherd|{seed}|{step_state}")
    hits = sum(1 for _ in range(num_rollouts) if rollout_fn(step_state, rng) == ground_truth)
    soft = hits / num_rollouts
    return soft, int(soft > 0)


def algebra_completer(slip_rate: float = 0.1):
    """A simulated solver LLM: finishes the derivation from a step correctly, but slips with probability slip_rate."""
    def rollout(step: str, rng: random.Random):
        solution = solve_linear(extract_equation(step))
        if rng.random() < slip_rate:
            return solution + rng.choice([-3, -2, -1, 1, 2, 3])
        return solution
    return rollout


# --------------------------------------------------------------------------------------- fixtures
PROBLEM = "-(x - 9) = 4"
GROUND_TRUTH = Fraction(5)
CORRECT_PROOF = [
    "Distribute the minus sign: -x + 9 = 4",
    "Subtract 9 from both sides: -x = 4 - 9",
    "Simplify: -x = -5",
    "Multiply by -1: x = 5",
]
FLAWED_PROOF = [  # two sign errors that cancel: the final answer is still x = 5
    "Distribute the minus sign: -x - 9 = 4",      # sign error 1 (should be +9)
    "Subtract 9 from both sides: -x = 4 - 9",     # sign error 2 (moving -9 needs +9)
    "Simplify: -x = -5",
    "Multiply by -1: x = 5",
]


def shepherd_recall_on_24(num_states: int = 200, rollouts=(1, 4, 16, 64), seed: int = 7) -> List[dict]:
    """Hard-label precision/recall of Math-Shepherd against the exact solvability oracle on Game-of-24 states."""
    import sgr_environment as env
    rng = random.Random(seed)
    states = []
    for puzzle in env.make_puzzles(60):
        children = env.generate_children(env.root_state(puzzle))
        states.extend(rng.sample(children, 4))
    states = states[:num_states]
    truth = [solvable(s) for s in states]
    rows = []
    for m in rollouts:
        labels = [math_shepherd_estimation(s, random_completion, TARGET, m, seed)[1] for s in states]
        tp = sum(1 for y, t in zip(labels, truth) if y and t)
        fp = sum(1 for y, t in zip(labels, truth) if y and not t)
        rows.append(dict(M=m, states=len(states), solvable=sum(truth), precision=tp / max(1, tp + fp),
                         recall=tp / max(1, sum(truth))))
    return rows


def main():
    scores = [0.9, 0.8, 0.95, 0.4]
    print(f"Reductions of {scores}: " + ", ".join(f"{k}={f(scores):.4f}" for k, f in REDUCTIONS.items()))

    prm, orm = ProcessRewardEvaluator(), OutcomeRewardEvaluator(GROUND_TRUTH)
    print(f"\nORM vs PRM on {PROBLEM!r} (ground truth x = {GROUND_TRUTH}):")
    for name, proof in (("correct proof", CORRECT_PROOF), ("flawed proof (two cancelling sign errors)", FLAWED_PROOF)):
        steps = prm.score_steps(PROBLEM, proof)
        print(f"  {name}: ORM = {orm.score(proof):.1f} | PRM steps = {steps} | "
              + ", ".join(f"{k} = {REDUCTIONS[k](steps):.4f}" for k in ("min", "prod", "geometric_mean")))
    flagged = [i + 1 for i, s in enumerate(prm.score_steps(PROBLEM, FLAWED_PROOF)) if s < 0.5]
    print(f"  ORM false positive: final answer correct, but PRM flags steps {flagged} "
          f"(x = {solve_linear('-x - 9 = 4')} after step 1)")

    print("\nMath-Shepherd labels on the flawed proof (M = 16 completions, slip rate 0.1):")
    completer = algebra_completer(0.1)
    for i, step in enumerate(FLAWED_PROOF, 1):
        soft, hard = math_shepherd_estimation(step, completer, GROUND_TRUTH, 16, seed=i)
        print(f"  step {i}: {step!r:48} soft = {soft:.4f} hard = {hard}")
    print("  Step 2 is invalid locally but still leads to x = 5, so its Monte Carlo label is high: Math-Shepherd "
          "estimates reachability of the answer, not derivation validity.")

    print("\nMath-Shepherd hard labels vs the exact oracle on 200 Game-of-24 states (random completions):")
    for row in shepherd_recall_on_24():
        print(f"  M = {row['M']:3d}: precision = {row['precision']:.3f}, recall = {row['recall']:.3f} "
              f"({row['solvable']} solvable of {row['states']})")


if __name__ == "__main__":
    main()
