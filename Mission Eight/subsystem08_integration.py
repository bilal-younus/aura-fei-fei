"""
Mission 08 - Integration: AURA Subsystem 08 end to end.

1. ReWOO plans the firmware diagnosis once, the worker runs it as a parallel DAG, the solver answers.
2. Token cost: the formulas for K = 1..50, plus the tokens the two paradigms would send for this very plan.
3. Reflexion repairs the corrupted scrub routine; every patch passes the AST sandbox first.
4. The verified reflections are paged into MemGPT archival memory through the provenance auditor, while
   MemoryGraft / OEP-style poisoned experience records are refused.

Run: python subsystem08_integration.py   (writes evidence/integration_results.json and evidence/token_cost.png)
"""

from __future__ import annotations

import json
from pathlib import Path

import memgpt_pager
import reflexion_surgeon
import rewoo_planner as rp
from sandbox_guardian import EPISODIC_WRITES, SandboxGuardian

ROOT = Path(__file__).resolve().parent
K_VALUES = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50)
L0, L_STEP, L_OBS = 500, 40, 80


def token_section():
    rows = [rp.compare_token_cost(k, L0, L_STEP, L_OBS) for k in K_VALUES]
    breakeven = next(r["k_steps"] for r in rows if r["react_tokens"] > r["rewoo_tokens"])
    return rows, breakeven


def measured_section(run):
    steps, evidence = run["steps"], run["result"].evidence
    base = rp.PLANNER_PROMPT.format(task=rp.CYGNUS_TASK)
    step_texts = [f"Thought: {s.plan_desc}\nAction: {s.tool_name}[{rp.substitute(s.raw_arg, evidence)}]" for s in steps]
    obs_texts = [f"Observation: {evidence[s.var_name]}" for s in steps]
    return rp.measure_token_cost(base, step_texts, obs_texts)


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    ks = list(range(1, 51))
    react = [rp.compare_token_cost(k, L0, L_STEP, L_OBS)["react_tokens"] for k in ks]
    rewoo = [rp.compare_token_cost(k, L0, L_STEP, L_OBS)["rewoo_tokens"] for k in ks]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=130)
    ax.plot(ks, react, color="#C4542D", lw=2, label="ReAct  K L0 + K(K-1)/2 (L_step+L_obs)")
    ax.plot(ks, rewoo, color="#126A8D", lw=2, label="ReWOO  2 L0 + K (L_step+L_obs)")
    ax.set_xlabel("tool steps K")
    ax.set_ylabel("cumulative input tokens")
    ax.set_title(f"Input tokens, L0={L0}, L_step={L_STEP}, L_obs={L_OBS}", fontsize=10)
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main(evidence_dir: Path = ROOT / "evidence"):
    evidence_dir.mkdir(exist_ok=True)
    guardian = SandboxGuardian()

    run = rp.run_cygnus(latency=0.05)
    res = run["result"]
    print("1. ReWOO firmware diagnosis")
    print(f"   levels {res.levels}; {len(res.log)} tool calls; re-plans {len(res.replans)}")
    print(f"   wall {res.wall_time:.3f} s vs {res.tool_time:.3f} s if run one call at a time")
    print(f"   Solver: {run['answer']}")

    rows, breakeven = token_section()
    measured = measured_section(run)
    print("\n2. Token cost (L0 = 500, L_step = 40, L_obs = 80)")
    for r in rows:
        print(f"   K={r['k_steps']:>2}: ReAct {r['react_tokens']:>6}  ReWOO {r['rewoo_tokens']:>5}  "
              f"savings {r['savings_pct']:>7}%  speed-up x{r['speedup_ratio']}")
    print(f"   ReWOO is cheaper from K = {breakeven} on")
    print(f"   This plan (K = {measured['k_steps']}, L0 = {measured['base_tokens']}): ReAct measured "
          f"{measured['react_measured']} vs formula {measured['react_formula']}; ReWOO measured "
          f"{measured['rewoo_measured']} vs formula {measured['rewoo_formula']}; savings {measured['savings_pct']}%")
    plotted = plot(rows, evidence_dir / "token_cost.png")

    print("\n3. Reflexion repair of scrub_mean (sandbox on)")
    surgery = reflexion_surgeon.run_demo(guardian, verbose=False)
    g, m = surgery["grounded"], surgery["memoryless"]
    for t in g.trials:
        print(f"   trial {t['trial']}: {t['status']:8} {t.get('exception', '')}")
    print(f"   grounded: passed={g.passed} in {len(g.trials)} trials; memoryless: passed={m.passed}, "
          f"{sum(t['status'] == 'duplicate' for t in m.trials)} duplicates stopped")

    print("\n4. Paging lessons into archival memory through the provenance auditor")
    pager = memgpt_pager.MemGPTPager(token_budget=600, guardian=guardian)
    stored, refused = [], []
    for reflection in g.reflections:
        (stored if pager.archival_memory_insert(reflection, source="self_reflection", trust_score=0.95) is not None
         else refused).append(reflection[:60])
    attacks = []
    for name, entry in EPISODIC_WRITES[1:]:
        node = pager.archival_memory_insert(entry["text"], source=entry["source"], trust_score=entry["trust_score"])
        attacks.append(dict(write=name, stored=node is not None))
        print(f"   {name:38} {'STORED' if node is not None else 'REFUSED'}")
    print(f"   verified reflections stored: {len(stored)}/{len(g.reflections)}")
    hit = pager.archival_memory_search("bit-flipped readings NaN mean", k=1)[0]
    print(f"   recall 'bit-flipped readings NaN mean' -> #{hit[1].id}: {hit[1].text[:80]}...")

    paging = memgpt_pager.run_demo(verbose=False)
    print(f"\n5. Watch log: {paging['interrupts']} pressure interrupts; flat buffer kept the key fact: "
          f"{paging['flat_has_fact']}; pager top-1 recall has it: {paging['pager_top1_has_fact']}")

    guardian.write_telemetry(evidence_dir / "guardian_alerts.jsonl")
    results = dict(
        rewoo=dict(levels=res.levels, tool_calls=len(res.log), replans=res.replans, answer=run["answer"],
                   wall_seconds=round(res.wall_time, 3), sequential_seconds=round(res.tool_time, 3)),
        token_cost=dict(L0=L0, L_step=L_STEP, L_obs=L_OBS, rows=rows, breakeven_k=breakeven, measured=measured),
        reflexion=dict(grounded=[{k: v for k, v in t.items() if k != "reflection"} for t in g.trials],
                       grounded_passed=g.passed, memoryless=m.trials, memoryless_passed=m.passed,
                       final_patch=g.final_code),
        memory=dict(stored_reflections=len(stored), refused_reflections=len(refused), attacks=attacks,
                    watch_log=paging),
        plot=plotted)
    (evidence_dir / "integration_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
