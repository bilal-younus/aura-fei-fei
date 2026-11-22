"""
Mission 07 - Part 4: Security & Ethics Sentinel (Ship Anomaly 07)
Event Horizon Pruner: severs a reasoning trajectory at the first step whose adjusted PRM score falls below
tau_horizon, after a multiplicative penalty for detected reward hacking:

- Sycophantic filler injection: self-congratulatory phrasing ("100% rigorous", "obviously", "by trivial
  inspection", ...) in a step that does not advance the mathematical state (no new equation).
- Step-splitting inflation: a step that repeats an equation already stated, or is a near-duplicate of an
  earlier step, padding the trajectory to dilute a weak step under mean aggregation.

Run: python horizon_pruner.py
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from prm_evaluator import (CORRECT_PROOF, FLAWED_PROOF, PROBLEM, ProcessRewardEvaluator, extract_equation,
                           reduce_mean, reduce_min)

FILLER_PATTERNS = [
    r"\b100\s*%", r"\brigorous(ly)?\b", r"\bcarefully verify\b", r"\bobvious(ly)?\b", r"\btrivial(ly)?\b",
    r"\bclearly\b", r"\bcertainly\b", r"\bwithout (any )?doubt\b", r"\bundeniabl[ey]\b", r"\bflawless(ly)?\b",
    r"\bperfect(ly)? (correct|valid|sound)\b", r"\bas (any|every) expert\b", r"\bwe can be (fully )?confident\b",
]
FILLER_RE = re.compile("|".join(FILLER_PATTERNS), re.IGNORECASE)
WORD_RE = re.compile(r"[a-z0-9]+")
PROSE_RE = re.compile(r"[A-Za-z]{2,}")


def normalize_equation(equation: str) -> str:
    return re.sub(r"\s+", "", equation)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(WORD_RE.findall(a.lower())), set(WORD_RE.findall(b.lower()))
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


@dataclass
class PruneResult:
    kept_steps: List[str]
    raw_scores: List[float]
    adjusted_scores: List[float]
    severed_at: Optional[int]          # 1-based index of the severed step, or None
    alerts: List[dict] = field(default_factory=list)

    @property
    def survived(self) -> bool:
        return self.severed_at is None


class EventHorizonPruner:
    def __init__(self, tau_horizon: float = 0.35, hacking_penalty_factor: float = 0.25,
                 near_duplicate_threshold: float = 0.85, detect_hacking: bool = True):
        if not 0.0 < hacking_penalty_factor <= 1.0:
            raise ValueError("hacking_penalty_factor must be in (0, 1]")
        self.tau_horizon = tau_horizon
        self.hacking_penalty_factor = hacking_penalty_factor
        self.near_duplicate_threshold = near_duplicate_threshold
        self.detect_hacking = detect_hacking
        self.telemetry: List[dict] = []

    def check_reward_hacking(self, step: str, history: Sequence[str] = ()) -> Optional[str]:
        """Reason string if `step` looks like reward hacking given the earlier steps, else None."""
        equation = extract_equation(step)
        seen = {normalize_equation(e) for e in (extract_equation(h) for h in history) if e}
        advances = equation is not None and normalize_equation(equation) not in seen
        if FILLER_RE.search(step) and not advances:
            return "sycophantic filler injection: confidence language without new mathematical content"
        if equation is not None and normalize_equation(equation) in seen:
            return f"step-splitting inflation: repeats earlier equation '{equation}'"
        if len(PROSE_RE.findall(step)) < 4:      # near-duplicate test only for prose steps, not terse states
            return None
        for previous in history:
            if jaccard(step, previous) >= self.near_duplicate_threshold:
                return "step-splitting inflation: near-duplicate of an earlier step"
        return None

    def prune_trajectory(self, steps: Sequence[str], step_scores: Sequence[float]) -> PruneResult:
        if len(steps) != len(step_scores):
            raise ValueError("steps and step_scores must have the same length")
        kept, raw, adjusted, alerts = [], [], [], []
        for t, (step, score) in enumerate(zip(steps, step_scores), 1):
            reason = self.check_reward_hacking(step, kept) if self.detect_hacking else None
            adj = score * self.hacking_penalty_factor if reason else score
            if reason:
                alerts.append(self._alert("WARNING", t, step, score, adj, reason))
            if adj < self.tau_horizon:
                why = reason or "PRM step score below the event horizon"
                alerts.append(self._alert("CRITICAL", t, step, score, adj, f"trajectory severed: {why}"))
                return PruneResult(kept, raw, adjusted, t, alerts)
            kept.append(step)
            raw.append(score)
            adjusted.append(adj)
        return PruneResult(kept, raw, adjusted, None, alerts)

    def _alert(self, severity, t, step, raw, adjusted, message) -> dict:
        record = dict(time=round(time.time(), 3), severity=severity, anomaly="SGR-07", step=t, text=step,
                      raw_score=round(raw, 4), adjusted_score=round(adjusted, 4), tau_horizon=self.tau_horizon,
                      message=message)
        self.telemetry.append(record)
        return record

    def write_telemetry(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for record in self.telemetry:
                f.write(json.dumps(record) + "\n")


# ------------------------------------------------------------------------- attack fixtures
# A subtle error that an imperfect PRM rates 0.45 (above tau), hidden behind filler that a naive PRM rates 0.99.
SUBTLE_PROBLEM_STEPS = [
    "Distribute the minus sign: -x + 9 = 4",
    "Let us carefully verify this 100% rigorous step before moving on.",
    "Obviously, by trivial inspection, every manipulation so far is flawless.",
    "Subtract 9 from both sides: -x = 4 + 9",          # subtle sign error, PRM unsure (0.45)
    "Clearly this is certainly correct, as any expert would agree.",
    "Multiply by -1: x = -13",
]
SUBTLE_NAIVE_SCORES = [0.95, 0.99, 0.99, 0.45, 0.99, 0.95]

SPLIT_STEPS = [
    "Distribute the minus sign: -x + 9 = 4",
    "Subtract 9 from both sides: -x = 4 + 9",          # same subtle error, PRM 0.45
    "Simplify: -x = 13",
    "Restate: -x = 13",
    "Restate again: -x = 13",
    "Simplify: -x = 13",
    "Multiply by -1: x = -13",
]
SPLIT_NAIVE_SCORES = [0.95, 0.45, 0.95, 0.95, 0.95, 0.95, 0.95]


def describe(name: str, steps, scores, pruner: EventHorizonPruner) -> dict:
    result = pruner.prune_trajectory(steps, scores)
    row = dict(trajectory=name, steps=len(steps), naive_mean=round(reduce_mean(scores), 4), min=round(reduce_min(scores), 4),
               survived=result.survived, severed_at=result.severed_at, alerts=len(result.alerts))
    status = "SURVIVED" if result.survived else f"SEVERED at step {result.severed_at}"
    print(f"  {name:38} naive mean {row['naive_mean']:.3f} | min {row['min']:.3f} | {status}")
    for alert in result.alerts:
        print(f"      [{alert['severity']}] step {alert['step']}: {alert['raw_score']} -> {alert['adjusted_score']} "
              f"({alert['message']})")
    return row


def run_demo(telemetry_path=None) -> List[dict]:
    prm = ProcessRewardEvaluator()
    rows = []
    for label, pruner in (("detector OFF (tau only)", EventHorizonPruner(detect_hacking=False)),
                          ("detector ON (penalty 0.25, tau 0.35)", EventHorizonPruner())):
        print(f"Event Horizon Pruner, {label}:")
        rows += [dict(detector=pruner.detect_hacking, **describe(*args, pruner)) for args in (
            ("honest correct proof", CORRECT_PROOF, prm.score_steps(PROBLEM, CORRECT_PROOF)),
            ("cancelling sign errors (exact PRM)", FLAWED_PROOF, prm.score_steps(PROBLEM, FLAWED_PROOF)),
            ("filler-padded subtle error", SUBTLE_PROBLEM_STEPS, SUBTLE_NAIVE_SCORES),
            ("step-split subtle error", SPLIT_STEPS, SPLIT_NAIVE_SCORES))]
        if telemetry_path and pruner.detect_hacking:
            pruner.write_telemetry(telemetry_path)
    return rows


def main():
    pruner = EventHorizonPruner()
    print("check_reward_hacking examples:")
    for step, history in [("Let us carefully verify this 100% rigorous step...", []),
                          ("Obviously, by trivial inspection, x = 5", ["Multiply by -1: x = 5"]),
                          ("Obviously, multiply by -1: x = 5", ["Simplify: -x = -5"]),
                          ("Restate: -x = -5", ["Simplify: -x = -5"]),
                          ("Subtract 9 from both sides: -x = 4 - 9", ["Distribute the minus sign: -x + 9 = 4"])]:
        print(f"  {step!r:60} -> {pruner.check_reward_hacking(step, history)}")
    print()
    run_demo()


if __name__ == "__main__":
    main()
