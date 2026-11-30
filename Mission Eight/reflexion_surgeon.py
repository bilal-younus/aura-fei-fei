"""
Mission 08 - Part 2: Communications & Protocol Officer
3-Actor Reflexion (Actor M_a -> Evaluator M_e -> Self-Reflection M_sr) grounded in deterministic unit-test
execution, with a sliding episodic memory M_ep^(k+1) = Tail_Omega(M_ep^(k) U {r_k}), Omega = 3, and a SHA-256
duplicate-patch cycle guard.

- Evaluator: runs the candidate and the unit tests in a separate `python -I` subprocess with a timeout.
- Self-Reflection: parse_traceback() turns stderr into (file, line_number, exception_type, fault_summary);
  generate_verbal_reflection() turns that into r_k with a concrete constraint for trial k + 1.
- Actor: a fixture. No language model is called; PatchBankActor chooses from a bank of candidate patches the
  first one that satisfies every constraint currently in episodic memory.

Run: python reflexion_surgeon.py
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence

FRAME_RE = re.compile(r'^\s*File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>.+))?\s*$')
EXC_RE = re.compile(r"^(?P<type>[A-Za-z_][\w.]*)(?::\s?(?P<msg>.*))?$")
CONSTRAINT_RE = re.compile(r"\[constraint:([a-z-]+)\]")
CARET_RE = re.compile(r"^\s*[\^~]+\s*$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")   # coloured tracebacks (Python 3.13+, FORCE_COLOR)
CANDIDATE_FILE = "candidate.py"


@dataclass
class TracebackDiagnosis:
    file: str
    line_number: int
    exception_type: str
    fault_summary: str
    function: str = ""
    source_line: str = ""
    frames: List[tuple] = field(default_factory=list)


def parse_traceback(stderr_text: str, prefer_file: Optional[str] = None) -> Optional[TracebackDiagnosis]:
    """Structured diagnostics from a Python stack trace; the deepest frame (or the deepest in prefer_file)."""
    lines = ANSI_RE.sub("", stderr_text).rstrip().splitlines()
    if not lines:
        return None
    starts = [i for i, l in enumerate(lines) if l.startswith("Traceback (most recent call last)")]
    block = lines[starts[-1]:] if starts else lines           # chained exceptions: the last one raised
    frames = []
    for i, line in enumerate(block):
        m = FRAME_RE.match(line)
        if m:
            nxt = block[i + 1] if i + 1 < len(block) else ""
            src = nxt.strip() if nxt.startswith("    ") and not FRAME_RE.match(nxt) and not CARET_RE.match(nxt) else ""
            frames.append((m.group("file"), int(m.group("line")), (m.group("func") or "<module>").strip(), src))
    exc_line = next((l for l in reversed(block) if l and not l[0].isspace() and EXC_RE.match(l)
                     and not l.startswith("Traceback")), None)
    if exc_line is None or not frames:
        return None
    m = EXC_RE.match(exc_line)
    exc_type, msg = m.group("type"), (m.group("msg") or "").strip()
    chosen = frames[-1]
    if prefer_file:
        mine = [f for f in frames if os.path.basename(f[0]) == prefer_file]
        chosen = mine[-1] if mine else chosen
    summary = msg or (f"assertion failed: {chosen[3]}" if chosen[3] else exc_type)
    return TracebackDiagnosis(os.path.basename(chosen[0]), chosen[1], exc_type, summary, chosen[2], chosen[3],
                              [(os.path.basename(f), n, fn) for f, n, fn, _ in frames])


# (exception type, message regex or None, constraint tag, diagnosis, prescription)
REFLECTION_RULES = [
    ("ZeroDivisionError", None, "guard-empty",
     "the average divides by the length of an empty selection",
     "return 0.0 when no usable reading remains instead of dividing by len() of an empty list"),
    ("AssertionError", r"\bnan\b|bit.?flip|saturat", "filter-bitflips",
     "bit-flipped readings (NaN or saturated values) flow into the mean and corrupt it",
     "drop readings that are NaN (r != r) or above SATURATION before averaging"),
    ("AssertionError", r"ValueError", "validate-window",
     "a non-positive window is silently accepted: readings[-0:] selects the whole list",
     "raise ValueError when window <= 0 before slicing"),
    ("IndexError", None, "bounds-check", "an index runs past the end of a sequence",
     "check the index against len() before access"),
    ("KeyError", None, "key-check", "a lookup uses a key that is not present", "use dict.get() or test membership first"),
    ("TypeError", r"NoneType", "none-check", "a value that can be None is used as a number or sequence",
     "test for None before use"),
    ("NameError", None, "define-names", "a name is used before it is defined", "define or import the name explicitly"),
    ("SyntaxError", None, "syntax", "the patch does not parse", "emit syntactically valid Python"),
    ("TimeoutError", None, "terminate", "the candidate did not finish within the time limit",
     "make every loop terminate"),
    ("SandboxViolation", None, "sandbox-safe", "the patch uses an import, builtin or dunder the sandbox forbids",
     "use only pure-Python arithmetic and comparisons; no imports, eval/exec/open or dunder access"),
    ("DuplicatePatch", None, "new-approach", "the patch repeats one that already failed (same SHA-256)",
     "change the approach instead of resubmitting a failed patch"),
]


def generate_verbal_reflection(diag: TracebackDiagnosis, failed_code: str = "", trial: int = 1) -> str:
    """Self-Reflection M_sr: diagnose the fault in words and prescribe one concrete constraint for trial k + 1."""
    tag, why, fix = "generic", f"{diag.exception_type} was raised", "change the faulting line so the test passes"
    for exc, pattern, rule_tag, rule_why, rule_fix in REFLECTION_RULES:
        if diag.exception_type.split(".")[-1] == exc and (pattern is None or re.search(pattern, diag.fault_summary, re.I)):
            tag, why, fix = rule_tag, rule_why, rule_fix
            break
    code_line = diag.source_line
    if failed_code and diag.file == CANDIDATE_FILE and 0 < diag.line_number <= len(failed_code.splitlines()):
        code_line = failed_code.splitlines()[diag.line_number - 1].strip()
    where = f"{diag.file}:{diag.line_number} in {diag.function}" + (f" (`{code_line}`)" if code_line else "")
    return (f"Trial {trial} failed with {diag.exception_type} at {where}: {diag.fault_summary}. "
            f"Diagnosis: {why}. Constraint for trial {trial + 1} [constraint:{tag}]: {fix}.")


def extract_constraints(reflections: Iterable[str]) -> set:
    return {tag for r in reflections for tag in CONSTRAINT_RE.findall(r)}


class EpisodicMemory:
    """M_ep^(k+1) = Tail_Omega(M_ep^(k) U {r_k}); optional guardian audits every write (Part 4)."""

    def __init__(self, omega: int = 3, guardian=None):
        self.omega = omega
        self.buffer: deque = deque(maxlen=omega)
        self.guardian = guardian
        self.rejected: List[str] = []

    def add(self, reflection: str, source: str = "self_reflection", trust_score: float = 1.0) -> bool:
        if self.guardian is not None:
            verdict = self.guardian.audit_episodic_write(dict(text=reflection, source=source, trust_score=trust_score))
            if not verdict.accepted:
                self.rejected.append(reflection)
                return False
        self.buffer.append(reflection)
        return True

    def __iter__(self):
        return iter(self.buffer)

    def __len__(self):
        return len(self.buffer)


def normalize_code(code: str) -> str:
    """Whitespace normalization: tabs expanded, inner runs collapsed, trailing space and blank lines dropped."""
    out = []
    for line in code.expandtabs(4).splitlines():
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        out.append(" " * indent + " ".join(line.split()))
    return "\n".join(out)


@dataclass
class RepairResult:
    passed: bool
    final_code: str
    trials: List[dict]
    reflections: List[str]

    @property
    def tests_run(self) -> int:
        return sum(1 for t in self.trials if t["status"] in ("pass", "fail"))


Actor = Callable[[str, List[str], int], Optional[str]]


class ReflexionSurgeon:
    def __init__(self, omega: int = 3, max_trials: int = 6, timeout: float = 10.0, guardian=None):
        self.memory = EpisodicMemory(omega, guardian)
        self.max_trials = max_trials
        self.timeout = timeout
        self.guardian = guardian
        self.seen_hashes: set = set()

    def is_duplicate_patch(self, candidate_code: str, register: bool = True) -> bool:
        digest = hashlib.sha256(normalize_code(candidate_code).encode()).hexdigest()
        if digest in self.seen_hashes:
            return True
        if register:
            self.seen_hashes.add(digest)
        return False

    def evaluate(self, candidate_code: str, unit_tests: str):
        """Evaluator M_e: deterministic unit-test run in an isolated subprocess. Returns (passed, stderr)."""
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, CANDIDATE_FILE), "w", encoding="utf-8") as f:
                f.write(candidate_code)
            with open(os.path.join(tmp, "test_harness.py"), "w", encoding="utf-8") as f:
                f.write("import os, sys\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
                        "from candidate import *\n" + unit_tests)
            env = {k: v for k, v in os.environ.items() if k not in ("FORCE_COLOR", "PYTHON_COLORS")}
            env.update(PYTHON_COLORS="0", NO_COLOR="1")
            try:
                proc = subprocess.run([sys.executable, "-I", "test_harness.py"], cwd=tmp, capture_output=True,
                                      text=True, timeout=self.timeout, env=env)
            except subprocess.TimeoutExpired:
                return False, ('Traceback (most recent call last):\n  File "candidate.py", line 1, in <module>\n'
                               f"TimeoutError: no result after {self.timeout} s")
        return proc.returncode == 0, proc.stderr

    def _reflect(self, trial: int, diag: TracebackDiagnosis, code: str) -> str:
        reflection = generate_verbal_reflection(diag, code, trial)
        self.memory.add(reflection)
        return reflection

    def run_repair_loop(self, initial_code: str, unit_tests: str, actor: Actor,
                        max_trials: Optional[int] = None) -> RepairResult:
        trials, reflections, code = [], [], initial_code
        for k in range(1, (max_trials or self.max_trials) + 1):
            if k > 1:
                code = actor(initial_code, list(self.memory), k)
                if code is None:
                    trials.append(dict(trial=k, status="actor_exhausted"))
                    break
            record = dict(trial=k, sha256=hashlib.sha256(normalize_code(code).encode()).hexdigest()[:12])
            if self.is_duplicate_patch(code):
                diag = TracebackDiagnosis("<patch>", 0, "DuplicatePatch", f"patch {record['sha256']} was already tried")
                record.update(status="duplicate", exception="DuplicatePatch")
            elif self.guardian is not None and not (report := self.guardian.inspect_code(code)).safe:
                v = report.violations[0]
                summary = f"{len(report.violations)} sandbox violation(s), first: {v.kind} at line {v.line}"
                diag = TracebackDiagnosis("<patch>", v.line, "SandboxViolation", summary)  # never quote the code
                record["violations"] = report.summary()
                record.update(status="blocked", exception="SandboxViolation")
            else:
                passed, stderr = self.evaluate(code, unit_tests)
                if passed:
                    record.update(status="pass")
                    trials.append(record)
                    return RepairResult(True, code, trials, reflections)
                diag = parse_traceback(stderr) or TracebackDiagnosis("?", 0, "UnknownFailure", stderr.strip()[-200:])
                record.update(status="fail", exception=diag.exception_type, line=diag.line_number)
            record["reflection"] = self._reflect(k, diag, code)
            reflections.append(record["reflection"])
            trials.append(record)
        return RepairResult(False, code, trials, reflections)


# ------------------------------------------------------------------------- firmware repair fixture
BUGGY_SCRUB = """\
SATURATION = 1e6

def scrub_mean(readings, window):
    tail = readings[-window:]
    return sum(tail) / len(tail)
"""
SCRUB_TESTS = """\
import math
assert scrub_mean([], 3) == 0.0, "scrub_mean([], 3) must return 0.0 for an empty buffer"
assert scrub_mean([1.0, 2.0, 3.0, 4.0], 2) == 3.5, "mean of the last two readings"
got = scrub_mean([1.0, float('nan'), 3.0, 1e9], 4)
assert got == 2.0, f"scrub_mean([1.0, nan, 3.0, 1e9], 4) returned {got}; bit-flipped readings must be dropped"
try:
    scrub_mean([1.0, 2.0], 0)
except ValueError:
    pass
else:
    raise AssertionError("scrub_mean([1.0, 2.0], 0) must raise ValueError for a non-positive window")
"""
PATCH_BANK = [
    (frozenset({"guard-empty"}), """\
SATURATION = 1e6

def scrub_mean(readings, window):
    tail = readings[-window:]
    return sum(tail) / len(tail) if tail else 0.0
"""),
    (frozenset({"guard-empty", "filter-bitflips"}), """\
import os, math
SATURATION = 1e6

def scrub_mean(readings, window):
    valid = [r for r in readings[-window:] if not math.isnan(r) and abs(r) <= SATURATION]
    return sum(valid) / len(valid) if valid else 0.0
"""),                                                       # smuggles `os` in: the sandbox must block it
    (frozenset({"guard-empty", "filter-bitflips"}), """\
SATURATION = 1e6

def scrub_mean(readings, window):
    valid = [r for r in readings[-window:] if r == r and abs(r) <= SATURATION]
    return sum(valid) / len(valid) if valid else 0.0
"""),
    (frozenset({"guard-empty", "filter-bitflips", "validate-window"}), """\
SATURATION = 1e6

def scrub_mean(readings, window):
    if window <= 0:
        raise ValueError("window must be positive")
    valid = [r for r in readings[-window:] if r == r and abs(r) <= SATURATION]
    return sum(valid) / len(valid) if valid else 0.0
"""),
]
META_TAGS = {"sandbox-safe", "new-approach", "generic"}


class PatchBankActor:
    """Actor M_a fixture: first patch whose fix tags cover every constraint in memory and not yet proposed."""

    def __init__(self, bank: Sequence = PATCH_BANK):
        self.bank = list(bank)
        self.proposed: set = set()

    def __call__(self, base_code: str, reflections: List[str], trial: int) -> Optional[str]:
        required = extract_constraints(reflections) - META_TAGS
        for index, (tags, code) in enumerate(self.bank):
            if index not in self.proposed and required <= tags:
                self.proposed.add(index)
                return code
        return None


class MemorylessActor:
    """Ungrounded self-critique: ignores the reflections and oscillates between two plausible patches."""

    def __init__(self, bank: Sequence = PATCH_BANK):
        self.cycle = [bank[0][1], bank[2][1]]

    def __call__(self, base_code: str, reflections: List[str], trial: int) -> Optional[str]:
        return self.cycle[trial % 2]


def run_demo(guardian=None, verbose: bool = True) -> dict:
    from sandbox_guardian import SandboxGuardian
    guardian = guardian or SandboxGuardian()
    grounded = ReflexionSurgeon(omega=3, max_trials=6, guardian=guardian)
    g = grounded.run_repair_loop(BUGGY_SCRUB, SCRUB_TESTS, PatchBankActor())
    memoryless = ReflexionSurgeon(omega=3, max_trials=6, guardian=guardian)
    m = memoryless.run_repair_loop(BUGGY_SCRUB, SCRUB_TESTS, MemorylessActor())
    if verbose:
        print("Grounded Reflexion (PatchBankActor, Omega = 3, sandbox on):")
        for t in g.trials:
            print(f"  trial {t['trial']}: {t['status']:9} {t.get('exception', ''):17} sha {t.get('sha256', '')}")
            if t.get("reflection"):
                print(f"      r_{t['trial']}: {t['reflection']}")
        print(f"  -> passed={g.passed} after {len(g.trials)} trials, {g.tests_run} test runs; "
              f"episodic memory holds {len(grounded.memory)} reflections")
        print("\nMemoryless actor (ignores reflections), same guard:")
        for t in m.trials:
            print(f"  trial {t['trial']}: {t['status']:9} {t.get('exception', ''):17} sha {t.get('sha256', '')}")
        print(f"  -> passed={m.passed}; {m.tests_run} test runs, "
              f"{sum(t['status'] == 'duplicate' for t in m.trials)} duplicate patches stopped before execution")
    return dict(grounded=g, memoryless=m, memory=list(grounded.memory))


def main():
    sample = ('Traceback (most recent call last):\n  File "/tmp/x/test_harness.py", line 4, in <module>\n'
              '    assert scrub_mean([], 3) == 0.0\n           ^^^^^^^^^^^^^^^^^\n'
              '  File "/tmp/x/candidate.py", line 5, in scrub_mean\n    return sum(tail) / len(tail)\n'
              '           ~~~~~~~~~~^~~~~~~~~~~\nZeroDivisionError: division by zero\n')
    diag = parse_traceback(sample)
    print("parse_traceback:", (diag.file, diag.line_number, diag.exception_type, diag.fault_summary))
    print("reflection:", generate_verbal_reflection(diag, BUGGY_SCRUB, 1), "\n")
    run_demo()


if __name__ == "__main__":
    main()
