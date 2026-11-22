# Mission Seven - Sagittarius A*: The Gravitational Search Horizon & Process Reward Evaluator

Squadron Fei-Fei (Group 13), Conversational AI, BTU WS 2026/27.

Repository: https://github.com/bilal-younus/aura-fei-fei

## Run
Python 3.11+. The four station modules, the benchmark and the tests use only the standard library; no API key, model or framework is needed.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
python -m pip install -r requirements.txt
python run_all.py
python -m unittest -v test_ps07.py
```

Each part also runs on its own:

```bash
python tot_solver.py                 # Part 1 - Systems Architect: ToT-BFS / ToT-DFS
python mcts_protocol.py              # Part 2 - Protocol Officer: PUCT and the four MCTS phases
python prm_evaluator.py              # Part 3 - Data & Payload: PRM reductions, ORM trap, Math-Shepherd
python horizon_pruner.py             # Part 4 - Security Sentinel: Event Horizon Pruner
python system2_search_benchmark.py   # Integration: System 1 vs ToT vs MCTS on 100 puzzles
```

`ps07_solution.ipynb` integrates all parts with executed outputs and ends with a master `assert` suite. `python build_notebook.py` re-executes it. `mission-07-doc.md` is the report source; `python build_doc.py` converts it to `mission-07-doc.pdf`. `evidence/` contains the script outputs, `search_results.json`, the plot, the pruner telemetry `horizon_alerts.jsonl`, the test log and `environment-lock.txt`.

## Files and the brief
The four deliverables keep the file names of the handout `ps07.pdf`: `tot_solver.py`, `mcts_protocol.py`, `prm_evaluator.py`, `horizon_pruner.py`. `sgr_environment.py` is the shared fixture: the Game-of-24 "slingshot equation" task with a seeded, simulated policy prior and a noisy step verifier. These model roles and their error rates are teaching fixtures, not course data. No language model is called.

The top-level `Mission Seven` folder follows the repository's mission naming. `weeks/week-07/` provides launchers for the handout path.
