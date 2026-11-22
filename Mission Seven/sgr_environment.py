"""
Mission 07 shared fixture: the Sagittarius A* slingshot-equation task (Game of 24).

The navigation computer must combine four thruster readings with +, -, *, / into exactly 24, the slingshot
constant. Each reasoning step merges two readings, so a full solution is three steps deep. This is the task
used by Yao et al. (2023) to introduce Tree-of-Thoughts; here it is a self-contained, seeded teaching fixture.

The language-model roles are simulated with standard Python, so everything is reproducible without an API:
- `policy_prior`: the System 1 "intuition" P(a|s), a softmax over a shallow closeness-to-24 heuristic plus noise.
- `NoisyPRM`: a step verifier that knows whether a partial state can still reach 24, but whose verdict is
  flipped with probability `flip_rate` (an imperfect learned PRM). Terminal states are checked exactly.
- `random_completion`: a sampled rollout to a final answer, used for Math-Shepherd labels.

Run: python sgr_environment.py
"""

import ast
import math
import random
from fractions import Fraction
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

TARGET = Fraction(24)
SEPARATOR = " | "
PUZZLE_SEED = 707


# ----------------------------------------------------------------------------------- state encoding
def _eval_node(node: ast.AST, x: Optional[Fraction] = None) -> Fraction:
    """Exact evaluation of + - * / and unary minus over integers (and an optional variable x)."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, x)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return Fraction(node.value)
    if isinstance(node, ast.Name) and node.id == "x" and x is not None:
        return x
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _eval_node(node.operand, x)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _eval_node(node.left, x), _eval_node(node.right, x)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if b == 0:
            raise ZeroDivisionError("division by zero")
        return a / b
    raise ValueError(f"unsupported expression element: {ast.dump(node)}")


def safe_eval(expression: str, x: Optional[Fraction] = None) -> Fraction:
    """Evaluate an arithmetic expression exactly with Fractions; never calls Python's eval()."""
    return _eval_node(ast.parse(expression.strip(), mode="eval"), x)


def encode(items: Sequence[str]) -> str:
    return SEPARATOR.join(items)


def decode(state: str) -> List[Tuple[str, Fraction]]:
    """'8 | 3 | (8/3)' -> [('8', 8), ('3', 3), ('(8/3)', 8/3)]."""
    return [(item, safe_eval(item)) for item in state.split(SEPARATOR)]


def root_state(puzzle: Sequence[int]) -> str:
    return encode([str(n) for n in puzzle])


def is_terminal(state: str) -> bool:
    return SEPARATOR not in state


def is_solution(state: str) -> bool:
    return is_terminal(state) and decode(state)[0][1] == TARGET


def fmt(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


# ------------------------------------------------------------------------------------- dynamics
def _combinations(a: Tuple[str, Fraction], b: Tuple[str, Fraction]) -> List[Tuple[str, Fraction]]:
    (ea, va), (eb, vb) = a, b
    out = [(f"({ea}+{eb})", va + vb), (f"({ea}*{eb})", va * vb), (f"({ea}-{eb})", va - vb), (f"({eb}-{ea})", vb - va)]
    if vb != 0:
        out.append((f"({ea}/{eb})", va / vb))
    if va != 0:
        out.append((f"({eb}/{ea})", vb / va))
    return out


def generate_children(state: str) -> List[str]:
    """All distinct next thoughts: merge one pair of readings with one operator (deduplicated by value multiset)."""
    items = decode(state)
    children, seen = [], set()
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            rest = [items[k] for k in range(len(items)) if k not in (i, j)]
            for expr, value in _combinations(items[i], items[j]):
                key = tuple(sorted([value] + [v for _, v in rest]))
                if key not in seen:
                    seen.add(key)
                    children.append(encode([e for e, _ in rest] + [expr]))
    return children


@lru_cache(maxsize=None)
def _solvable(values: Tuple[Fraction, ...]) -> bool:
    if len(values) == 1:
        return values[0] == TARGET
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            rest = [values[k] for k in range(len(values)) if k not in (i, j)]
            a, b = values[i], values[j]
            results = [a + b, a * b, a - b, b - a] + ([a / b] if b else []) + ([b / a] if a else [])
            if any(_solvable(tuple(sorted(rest + [r]))) for r in results):
                return True
    return False


def solvable(state: str) -> bool:
    """Ground-truth oracle: can this partial state still reach 24?"""
    return _solvable(tuple(sorted(v for _, v in decode(state))))


def make_puzzles(n: int = 100, seed: int = PUZZLE_SEED) -> List[Tuple[int, ...]]:
    """n distinct solvable puzzles of four readings in 1..13 (sorted), drawn with a fixed seed."""
    rng, puzzles, seen = random.Random(seed), [], set()
    while len(puzzles) < n:
        puzzle = tuple(sorted(rng.randint(1, 13) for _ in range(4)))
        if puzzle not in seen and solvable(root_state(puzzle)):
            seen.add(puzzle)
            puzzles.append(puzzle)
    return puzzles


# ------------------------------------------------------------------------- simulated model roles
def _rng(*parts) -> random.Random:
    """Deterministic RNG keyed by strings (str seeds are hashed with SHA-512, so this is stable across runs)."""
    return random.Random("|".join(str(p) for p in parts))


def heuristic(state: str) -> float:
    """Shallow System 1 cue: how close is the nearest reading to 24 (no lookahead)."""
    return -min(abs(float(TARGET - v)) for _, v in decode(state)) / 6.0


def policy_prior(state: str, children: Sequence[str], seed: int = 0, temperature: float = 1.0) -> List[float]:
    """P_theta(a|s): softmax over the closeness heuristic plus Gumbel noise keyed by (seed, child)."""
    logits = []
    for child in children:
        u = min(max(_rng("prior", seed, state, child).random(), 1e-12), 1 - 1e-12)
        logits.append((heuristic(child) - math.log(-math.log(u)) * 0.5) / temperature)
    peak = max(logits)
    weights = [math.exp(l - peak) for l in logits]
    total = sum(weights)
    return [w / total for w in weights]


class NoisyPRM:
    """
    Step-level verifier r_PRM(s) in (0, 1]. For a partial state it reports ~0.85 if 24 is still reachable and
    ~0.15 if not, but the verdict is flipped with probability `flip_rate` (deterministically per state and
    seed). Terminal states are verified exactly (the final answer is either 24 or not). `calls` counts usage.
    """

    def __init__(self, flip_rate: float = 0.1, seed: int = 0):
        self.flip_rate, self.seed, self.calls = flip_rate, seed, 0

    def __call__(self, state: str) -> float:
        self.calls += 1
        if is_terminal(state):
            return 1.0 if is_solution(state) else 0.02
        rng = _rng("prm", self.seed, state)
        verdict = solvable(state)
        if rng.random() < self.flip_rate:
            verdict = not verdict
        jitter = (rng.random() - 0.5) * 0.2
        return round((0.85 if verdict else 0.15) + jitter, 4)


def random_completion(state: str, rng: random.Random) -> Fraction:
    """One sampled rollout z_{t->T}: merge random pairs with random operators until one reading remains."""
    while not is_terminal(state):
        state = rng.choice(generate_children(state))
    return decode(state)[0][1]


def main():
    puzzles = make_puzzles()
    print(f"{len(puzzles)} solvable puzzles (seed {PUZZLE_SEED}); first five: {puzzles[:5]}")
    root = root_state((3, 3, 8, 8))
    kids = generate_children(root)
    print(f"Root {root!r}: {len(kids)} distinct first thoughts; solvable={solvable(root)}")
    prm = NoisyPRM(flip_rate=0.0)
    print("Solution path 8/(3-8/3):", [s for s in ["3 | 8 | (8/3)", "8 | (3-(8/3))", "(8/(3-(8/3)))"]],
          "PRM:", [prm(s) for s in ["3 | 8 | (8/3)", "8 | (3-(8/3))", "(8/(3-(8/3)))"]])


if __name__ == "__main__":
    main()
