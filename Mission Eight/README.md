# Mission Eight - Cygnus X-1: The ReWOO-Reflexion Surgeon & MemGPT Virtual Pager

Squadron Fei-Fei (Group 13), Conversational AI, BTU WS 2026/27.

Repository: https://github.com/bilal-younus/aura-fei-fei

## Run
Python 3.11+. The four station modules, the integration script and the tests use only the standard library; no API key, model or framework is needed.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
python -m pip install -r requirements.txt
python run_all.py
python -m unittest -v test_ps08.py
```

Each part also runs on its own:

```bash
python rewoo_planner.py             # Part 1 - Systems Architect: ReWOO DAG planner and token profiler
python reflexion_surgeon.py         # Part 2 - Protocol Officer: Reflexion traceback surgeon
python memgpt_pager.py              # Part 3 - Data & Payload: MemGPT pager and tri-factor retrieval
python sandbox_guardian.py          # Part 4 - Security Sentinel: AST sandbox and memory provenance audit
python subsystem08_integration.py   # Integration: the four parts end to end
```

`ps08_solution.ipynb` integrates all parts with executed outputs and ends with a master `assert` suite. `python build_notebook.py` re-executes it. `mission-08-doc.md` is the report source; `python build_doc.py` converts it to `mission-08-doc.pdf`. `evidence/` contains the script outputs, `integration_results.json`, the token-cost plot, the guardian telemetry `guardian_alerts.jsonl`, the test log and `environment-lock.txt`.

## Files and the brief
The four deliverables keep the file names of the handout `ps08.pdf`: `rewoo_planner.py`, `reflexion_surgeon.py`, `memgpt_pager.py`, `sandbox_guardian.py`. `cyg_environment.py` is the shared fixture: Cygnus X-1 telemetry tools with a fixed latency, a token counter and a hashed bag-of-words embedding. The planner blueprint, the Reflexion actor and the importance ratings are teaching fixtures; no language model is called.

The top-level `Mission Eight` folder follows the repository's mission naming. `weeks/week-08/` provides launchers for the handout path.
