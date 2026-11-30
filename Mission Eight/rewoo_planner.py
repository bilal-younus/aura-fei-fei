"""
Mission 08 - Part 1: Systems Architect
ReWOO decoupled DAG planner (Planner -> Worker -> Solver) with topological level grouping, #E symbolic variable
substitution, fallback re-planning on ERR_ tool outputs, and a ReAct vs ReWOO token-cost profiler.

    C_ReAct(K) = K L0 + K(K-1)/2 * L_step_bar      (L_step_bar = step_tokens + obs_tokens)
    C_ReWOO(K) = 2 L0 + K (L_step + L_obs)         (one Planner call, one Solver call)

Run: python rewoo_planner.py
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

from cyg_environment import count_tokens, make_toolbox

VAR_RE = re.compile(r"#E(\d+)")
STEP_RE = re.compile(r"^\s*(#E\d+)\s*=\s*([A-Za-z_]\w*)\s*\[(.*)\]\s*$")
PLAN_RE = re.compile(r"^\s*Plan\s*:\s*(.*)$", re.IGNORECASE)
ERROR_PREFIX = "ERR_"


class PlanStep(NamedTuple):
    var_name: str
    plan_desc: str
    tool_name: str
    raw_arg: str

    @property
    def deps(self) -> tuple:
        """#E variables referenced in the argument, in order of first appearance."""
        return tuple(dict.fromkeys(f"#E{n}" for n in VAR_RE.findall(self.raw_arg)))


def parse_blueprint(blueprint_text: str) -> List[PlanStep]:
    """Parse 'Plan: ...' and '#E_i = Tool[arg]' lines into PlanStep tuples (var_name, plan_desc, tool_name, raw_arg)."""
    steps: List[PlanStep] = []
    plan, defined = "", set()
    for number, line in enumerate(blueprint_text.splitlines(), 1):
        if not line.strip():
            continue
        match = PLAN_RE.match(line)
        if match:
            plan = match.group(1).strip()
            continue
        match = STEP_RE.match(line)
        if match:
            var, tool, arg = match.groups()
            if var in defined:
                raise ValueError(f"line {number}: {var} is defined twice")
            defined.add(var)
            steps.append(PlanStep(var, plan, tool, arg.strip()))
            plan = ""
            continue
        if plan:                                  # wrapped continuation of a Plan: line
            plan = f"{plan} {line.strip()}"
            continue
        raise ValueError(f"line {number}: cannot parse {line.strip()!r}")
    for step in steps:
        missing = [d for d in step.deps if d not in defined]
        if missing:
            raise ValueError(f"{step.var_name} references undefined evidence {missing}")
    return steps


def build_dependency_levels(steps: Sequence[PlanStep]) -> List[List[PlanStep]]:
    """Kahn layering: level 0 has no #E dependencies; level i depends only on levels < i. Raises on a cycle."""
    remaining = {s.var_name: s for s in steps}
    done, levels = set(), []
    while remaining:
        level = [s for s in remaining.values() if all(d in done for d in s.deps)]
        if not level:
            raise ValueError(f"dependency cycle among {sorted(remaining)}")
        level.sort(key=lambda s: int(s.var_name[2:]))
        levels.append(level)
        for s in level:
            done.add(s.var_name)
            del remaining[s.var_name]
    return levels


def substitute(raw_arg: str, evidence: Dict[str, str]) -> str:
    """Replace every #Ek by its resolved evidence (#E12 is never confused with #E1)."""
    return VAR_RE.sub(lambda m: str(evidence[m.group(0)]), raw_arg)


def is_error(output: str) -> bool:
    return str(output).startswith(ERROR_PREFIX)


@dataclass
class ExecutionResult:
    evidence: Dict[str, str]
    levels: List[List[str]]
    log: List[dict] = field(default_factory=list)
    replans: List[dict] = field(default_factory=list)
    wall_time: float = 0.0

    @property
    def tool_time(self) -> float:
        """Sum of individual tool durations = the wall time a sequential executor would need."""
        return sum(entry["seconds"] for entry in self.log)

    @property
    def failed(self) -> List[str]:
        return [var for var, out in self.evidence.items() if is_error(out)]


def _run_step(step: PlanStep, evidence: Dict[str, str], tools: Dict[str, Callable]) -> dict:
    arg = substitute(step.raw_arg, evidence)
    start = time.perf_counter()
    tool = tools.get(step.tool_name)
    if tool is None or step.tool_name.startswith("_"):
        output = f"ERR_UNKNOWN_TOOL: {step.tool_name}"
    else:
        try:
            output = str(tool(arg))
        except Exception as exc:                  # a worker failure becomes evidence, never a crash
            output = f"ERR_{type(exc).__name__}: {exc}"
    return dict(var=step.var_name, tool=step.tool_name, arg=arg, output=output,
                seconds=round(time.perf_counter() - start, 4))


Replanner = Callable[[PlanStep, str, Dict[str, str]], Optional[PlanStep]]


def execute_dag(steps: Sequence[PlanStep], tools: Dict[str, Callable], max_workers: int = 4,
                replanner: Optional[Replanner] = None, max_replans: int = 2) -> ExecutionResult:
    """Worker: run each topological level in parallel; substitute evidence downstream; re-plan ERR_ outputs."""
    levels = build_dependency_levels(steps)
    result = ExecutionResult({}, [[s.var_name for s in level] for level in levels])
    start = time.perf_counter()
    for index, level in enumerate(levels):
        runnable = []
        for step in level:
            failed = [d for d in step.deps if is_error(result.evidence[d])]
            if failed:
                result.evidence[step.var_name] = f"ERR_UPSTREAM: {', '.join(failed)} failed"
                result.log.append(dict(level=index, var=step.var_name, tool=step.tool_name, arg=step.raw_arg,
                                       output=result.evidence[step.var_name], seconds=0.0))
            else:
                runnable.append(step)
        snapshot = dict(result.evidence)
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(runnable) or 1))) as pool:
            entries = list(pool.map(lambda s: _run_step(s, snapshot, tools), runnable))
        for step, entry in zip(runnable, entries):
            entry["level"] = index
            result.log.append(entry)
            output, attempt, current = entry["output"], 0, step
            while is_error(output) and replanner is not None and attempt < max_replans:
                attempt += 1
                new_step = replanner(current, output, dict(result.evidence))
                if new_step is None:
                    break
                current = new_step._replace(var_name=step.var_name)
                retry = _run_step(current, result.evidence, tools)
                retry.update(level=index, replan=attempt)
                result.log.append(retry)
                result.replans.append(dict(var=step.var_name, error=output, new_tool=current.tool_name,
                                           new_arg=current.raw_arg, output=retry["output"]))
                output = retry["output"]
            result.evidence[step.var_name] = output
    result.wall_time = time.perf_counter() - start
    return result


# ------------------------------------------------------------------------- Planner and Solver prompts
PLANNER_PROMPT = (
    "You are AURA's ReWOO planner. For the task, write the full plan up front. Each step is a 'Plan:' line "
    "followed by '#E<n> = Tool[argument]'. Tools: TelemetryRead[sensor], FirmwareChecksum[bank], "
    "ChecksumVerify[bank, checksum], BitFlipModel[flux_kcps], Calculator[expression]. Later arguments may "
    "reference earlier evidence as #E<n>. Do not call tools yourself.\nTask: {task}")
SOLVER_PROMPT = "Solve the task using the plan and the evidence below.\nTask: {task}\n{plan_and_evidence}\nAnswer:"


def build_solver_prompt(task: str, steps: Sequence[PlanStep], evidence: Dict[str, str]) -> str:
    lines = [f"Plan: {s.plan_desc}\n{s.var_name} = {s.tool_name}[{s.raw_arg}] -> {evidence[s.var_name]}" for s in steps]
    return SOLVER_PROMPT.format(task=task, plan_and_evidence="\n".join(lines))


def solve(task: str, steps: Sequence[PlanStep], evidence: Dict[str, str], answer_template: str) -> str:
    """Deterministic Solver stand-in: fills #E references in an answer template (an LLM would read the prompt)."""
    return substitute(answer_template, evidence)


# ------------------------------------------------------------------------- token-cost profiler
def compare_token_cost(k_steps: int, base_tokens: int, step_tokens: int, obs_tokens: int) -> dict:
    """Exact cumulative input tokens of a K-step ReAct loop vs ReWOO (one Planner and one Solver call)."""
    if k_steps < 1 or min(base_tokens, step_tokens, obs_tokens) < 0:
        raise ValueError("k_steps must be >= 1 and token counts >= 0")
    per_step = step_tokens + obs_tokens
    react = k_steps * base_tokens + k_steps * (k_steps - 1) // 2 * per_step
    rewoo = 2 * base_tokens + k_steps * per_step
    return dict(k_steps=k_steps, react_tokens=react, rewoo_tokens=rewoo,
                savings_pct=round(100.0 * (react - rewoo) / react, 2) if react else 0.0,
                speedup_ratio=round(react / rewoo, 3) if rewoo else float("inf"))


def measure_token_cost(base_prompt: str, step_texts: Sequence[str], obs_texts: Sequence[str]) -> dict:
    """Count tokens of the prompts each paradigm actually sends, for steps of unequal length."""
    l0 = count_tokens(base_prompt)
    step_lens = [count_tokens(s) for s in step_texts]
    obs_lens = [count_tokens(o) for o in obs_texts]
    react, history = 0, 0
    for s, o in zip(step_lens, obs_lens):        # call t re-reads the prompt and all t-1 earlier steps
        react += l0 + history
        history += s + o
    rewoo = l0 + (l0 + history)                   # Planner reads the task; Solver reads task + plan + evidence
    k = len(step_lens)
    formula = compare_token_cost(k, l0, round(sum(step_lens) / k), round(sum(obs_lens) / k))
    return dict(k_steps=k, base_tokens=l0, mean_step_tokens=round(sum(step_lens) / k, 1),
                mean_obs_tokens=round(sum(obs_lens) / k, 1), react_measured=react, rewoo_measured=rewoo,
                react_formula=formula["react_tokens"], rewoo_formula=formula["rewoo_tokens"],
                savings_pct=round(100.0 * (react - rewoo) / react, 2))


# ------------------------------------------------------------------------- Cygnus X-1 blueprint
CYGNUS_TASK = ("Diagnose the navigation firmware during the Cygnus X-1 flare: is bank A corrupted, what is the "
               "expected upset rate, and how often should the bank be scrubbed?")
CYGNUS_BLUEPRINT = """\
Plan: Read the hard X-ray flux of the accretion corona.
#E1 = TelemetryRead[corona_xray_flux]
Plan: Read the current checksum of navigation firmware bank A.
#E2 = FirmwareChecksum[nav_bank_A]
Plan: Read the Veil shock-front sensor to see whether the shock is compressing the field.
#E3 = TelemetryRead[veil_shock_front]
Plan: Convert the flux into an expected single-event upset rate for the bank.
#E4 = BitFlipModel[#E1]
Plan: Compare the bank A checksum with the golden image.
#E5 = ChecksumVerify[nav_bank_A, #E2]
Plan: Scrub interval in hours so that on average 0.1 upsets accumulate between scrubs.
#E6 = Calculator[0.1 / #E4]
"""
CYGNUS_ANSWER = "Bank A: #E5. Upset rate #E4 per hour; scrub every #E6 h. Shock sensor: #E3. Flux #E1 kcps."
BACKUP_SENSORS = {"veil_shock_front": "veil_shock_backup"}


def fallback_replanner(step: PlanStep, error: str, evidence: Dict[str, str]) -> Optional[PlanStep]:
    """Re-plan a saturated sensor read onto its backup sensor; give up on anything else."""
    if step.tool_name == "TelemetryRead" and "SATURATED" in error and step.raw_arg in BACKUP_SENSORS:
        return step._replace(plan_desc=step.plan_desc + " (re-planned onto the backup sensor)",
                             raw_arg=BACKUP_SENSORS[step.raw_arg])
    return None


def run_cygnus(latency: float = 0.05, replanner: Optional[Replanner] = fallback_replanner) -> dict:
    steps = parse_blueprint(CYGNUS_BLUEPRINT)
    result = execute_dag(steps, make_toolbox(latency), replanner=replanner)
    return dict(steps=steps, result=result, answer=solve(CYGNUS_TASK, steps, result.evidence, CYGNUS_ANSWER))


def main():
    steps = parse_blueprint(CYGNUS_BLUEPRINT)
    print("Parsed ReWOO blueprint:")
    for s in steps:
        print(f"  {s.var_name} = {s.tool_name}[{s.raw_arg}]  deps={list(s.deps)}")
    print("Topological levels:", [[s.var_name for s in lv] for lv in build_dependency_levels(steps)])

    run = run_cygnus()
    result = run["result"]
    print(f"\nWorker execution (0.05 s per tool call): wall {result.wall_time:.3f} s vs sequential "
          f"{result.tool_time:.3f} s over {len(result.log)} calls")
    for entry in result.log:
        tag = f" (re-plan {entry['replan']})" if entry.get("replan") else ""
        print(f"  L{entry['level']} {entry['var']} {entry['tool']}[{entry['arg']}] -> {entry['output']}{tag}")
    print("Solver:", run["answer"])

    without = run_cygnus(latency=0.0, replanner=None)["result"]
    print("\nWithout re-planning: failed evidence", without.failed, "->", without.evidence["#E3"])

    print("\nToken cost, L0 = 500, L_step = 40, L_obs = 80:")
    print(f"  {'K':>3} {'ReAct':>8} {'ReWOO':>8} {'savings %':>10} {'speed-up':>9}")
    for k in (1, 2, 3, 5, 10, 20, 50):
        c = compare_token_cost(k, 500, 40, 80)
        print(f"  {k:>3} {c['react_tokens']:>8} {c['rewoo_tokens']:>8} {c['savings_pct']:>10} {c['speedup_ratio']:>9}")


if __name__ == "__main__":
    main()
