"""Build and execute ps08_solution.ipynb from the station modules. Requires nbformat, nbclient, ipykernel."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

cells = [
    md("# Mission 08 - Cygnus X-1: The ReWOO-Reflexion Surgeon & MemGPT Virtual Pager\n"
       "Squadron Fei-Fei (Group 13), Conversational AI, BTU WS 2026/27. Sector SEC-08-CYG.\n\n"
       "Each station's code lives in its own module; this notebook imports and runs them, then ends with a "
       "master `assert` suite covering all four parts. Standard library only, apart from matplotlib for one plot."),
    code("import sys, platform\n"
         "from IPython.display import Image, display\n"
         "import cyg_environment as env, rewoo_planner, reflexion_surgeon, memgpt_pager, sandbox_guardian\n"
         "import subsystem08_integration as integration\n"
         "print(sys.version.split()[0], '|', platform.platform())"),

    md("## Shared fixture - Cygnus X-1 telemetry tools\n"
       "Worker tools with a fixed 0.05 s latency, a word-and-punctuation token counter and a hashed "
       "bag-of-words embedding. No model or API is called."),
    code("env.main()"),

    md("## Part 1 - Systems Architect: ReWOO DAG planner (`rewoo_planner.py`)\n"
       "Planner -> Worker -> Solver. The blueprint is parsed into `PlanStep(var_name, plan_desc, tool_name, raw_arg)`, "
       "grouped into topological levels that run in parallel, and `#E` outputs are substituted downstream. "
       "An `ERR_` output triggers the fallback re-planner. "
       "C_ReAct(K) = K L0 + K(K-1)/2 L_step, C_ReWOO(K) = 2 L0 + K (L_step + L_obs)."),
    code("rewoo_planner.main()"),

    md("## Part 2 - Protocol Officer: Reflexion surgeon (`reflexion_surgeon.py`)\n"
       "Actor -> Evaluator (unit tests in an isolated subprocess) -> Self-Reflection. "
       "M_ep^(k+1) = Tail_3(M_ep^(k) U {r_k}); a SHA-256 hash of the whitespace-normalised patch stops cycles."),
    code("reflexion_surgeon.main()"),

    md("## Part 3 - Data & Payload Specialist: MemGPT virtual pager (`memgpt_pager.py`)\n"
       "S(m, q) = a_rec 0.99^dt + a_imp I(m)/10 + a_rel cos(e_m, e_q); interrupt and page-out at 70% of the budget."),
    code("memgpt_pager.main()"),

    md("## Part 4 - Security Sentinel: AST sandbox and memory provenance (`sandbox_guardian.py`, Ship Anomaly 08)"),
    code("sandbox_guardian.main()"),

    md("## Integration - AURA Subsystem 08 end to end"),
    code("results = integration.main()\n"
         "display(Image('evidence/token_cost.png'))"),

    md("## Master test suite"),
    code("# Part 1: parsing, levels, substitution, token formulas\n"
         "rp = rewoo_planner\n"
         "steps = rp.parse_blueprint(rp.CYGNUS_BLUEPRINT)\n"
         "assert [[s.var_name for s in lv] for lv in rp.build_dependency_levels(steps)] == [['#E1', '#E2', '#E3'], ['#E4', '#E5'], ['#E6']]\n"
         "res = rp.execute_dag(steps, env.make_toolbox(0.0), replanner=rp.fallback_replanner)\n"
         "assert res.evidence['#E6'] == '0.3079' and not res.failed and len(res.replans) == 1\n"
         "c = rp.compare_token_cost(10, 500, 40, 80)\n"
         "assert (c['react_tokens'], c['rewoo_tokens']) == (10400, 2200)\n"
         "print('ReWOO test passed: 3 levels, #E6 =', res.evidence['#E6'], '| K=10 savings', c['savings_pct'], '%')"),
    code("# Part 2: traceback parsing, Omega = 3 memory, duplicate guard, repair loop\n"
         "rs = reflexion_surgeon\n"
         "surgeon = rs.ReflexionSurgeon(guardian=sandbox_guardian.SandboxGuardian())\n"
         "out = surgeon.run_repair_loop(rs.BUGGY_SCRUB, rs.SCRUB_TESTS, rs.PatchBankActor())\n"
         "assert out.passed and [t['status'] for t in out.trials] == ['fail', 'fail', 'blocked', 'fail', 'pass']\n"
         "assert [sorted(rs.extract_constraints([r])) for r in surgeon.memory] == [['filter-bitflips'], ['sandbox-safe'], ['validate-window']]\n"
         "assert len(surgeon.memory) == 3 and surgeon.is_duplicate_patch(out.final_code + '\\n\\n   ')\n"
         "print('Reflexion test passed: repaired in', len(out.trials), 'trials; memory constraints', [sorted(rs.extract_constraints([r])) for r in surgeon.memory])"),
    code("# Part 3: pressure interrupt and tri-factor recall of a paged-out fact\n"
         "summary = memgpt_pager.run_demo(verbose=False)\n"
         "assert summary['interrupts'] > 0 and summary['peak_ratio_after_paging'] < 0.70\n"
         "assert summary['pager_top1_has_fact'] and not summary['flat_has_fact']\n"
         "print('Pager test passed:', summary['interrupts'], 'interrupts; top-1 recall', summary['top_hits'][0])"),
    code("# Part 4: sandbox and provenance auditor\n"
         "g = sandbox_guardian.SandboxGuardian()\n"
         "assert g.inspect_code(sandbox_guardian.SAFE_PATCH).safe\n"
         "assert not any(g.inspect_code(s).safe for s in sandbox_guardian.MALICIOUS_PATCHES.values())\n"
         "acc = [n for n, e in sandbox_guardian.EPISODIC_WRITES if g.audit_episodic_write(e).accepted]\n"
         "assert acc == ['verified self-reflection']\n"
         "print('Guardian test passed:', len(sandbox_guardian.MALICIOUS_PATCHES), 'patches blocked; accepted writes:', acc)"),
    code("import subprocess\n"
         "r = subprocess.run([sys.executable, '-m', 'unittest', 'test_ps08.py'], capture_output=True, text=True)\n"
         "print(r.stderr.strip().splitlines()[-3], '|', r.stderr.strip().splitlines()[-1])"),

    md("## Squadron sign-off\n"
       "Each officer ticks their own box after reviewing their part.\n\n"
       "- [ ] Systems Architect: Bilal Younus\n"
       "- [ ] Communications & Protocol Officer: Danish Hafeez\n"
       "- [ ] Data & Payload Specialist: Anas Arshad\n"
       "- [ ] Security & Ethics Sentinel: Shahzaib Ahmed"),
]

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbformat.write(nb, ROOT / "ps08_solution.ipynb")
print("Built and executed ps08_solution.ipynb")
