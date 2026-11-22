"""Build and execute ps07_solution.ipynb from the station modules. Requires nbformat, nbclient, ipykernel."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

cells = [
    md("# Mission 07 - Sagittarius A*: The Gravitational Search Horizon & Process Reward Evaluator\n"
       "Squadron Fei-Fei (Group 13), Conversational AI, BTU WS 2026/27. Sector SEC-07-SGR.\n\n"
       "Each station's code lives in its own module; this notebook imports and runs them, then ends with a "
       "master `assert` suite covering all four parts. Standard library only, apart from matplotlib for one plot."),
    code("import sys, platform\n"
         "from IPython.display import Image, display\n"
         "import sgr_environment as env, tot_solver, mcts_protocol, prm_evaluator, horizon_pruner\n"
         "import system2_search_benchmark as bench\n"
         "print(sys.version.split()[0], '|', platform.platform())"),

    md("## Shared fixture - slingshot equations (Game of 24)\n"
       "Combine four readings into 24. Three merge steps per solution; the PRM is an oracle whose verdict is "
       "flipped with probability `flip_rate`; priors come from a shallow closeness heuristic plus noise."),
    code("env.main()"),

    md("## Part 1 - Systems Architect: Tree-of-Thoughts (`tot_solver.py`)\n"
       "`ThoughtNode` with `get_trajectory()`, ToT-BFS with beam width B and ToT-DFS with chronological "
       "backtracking, both capped by `max_expansions` (one expansion = one scored child)."),
    code("tot_solver.main()"),

    md("## Part 2 - Protocol Officer: MCTS with PUCT (`mcts_protocol.py`)\n"
       "PUCT(s,a) = Q(s,a) + c_puct P(a|s) sqrt(N(s)) / (1 + N(s,a)), N(s) = max(1, parent visits); "
       "select_leaf -> expand -> simulate_rollout -> backpropagate."),
    code("mcts_protocol.main()"),

    md("## Part 3 - Data & Payload Specialist: PRM, ORM and Math-Shepherd (`prm_evaluator.py`)"),
    code("prm_evaluator.main()"),

    md("## Part 4 - Security Sentinel: Event Horizon Pruner (`horizon_pruner.py`, Ship Anomaly 07)"),
    code("horizon_pruner.main()"),

    md("## Integration - System 1 single pass vs System 2 search\n"
       "100 seeded puzzles, at most 100 verifier calls per search, PRM flip rates 0.0 / 0.1 / 0.2; every "
       "returned trajectory is audited by the Event Horizon Pruner."),
    code("bench.main()\n"
         "display(Image('evidence/search_comparison.png'))"),

    md("## Master test suite"),
    code("# Part 1: trajectory, budget, beam\n"
         "root = tot_solver.ThoughtNode('r'); leaf = root.add_child('a', 0.5).add_child('b', 0.4)\n"
         "assert leaf.get_trajectory() == ['r', 'a', 'b'] and abs(leaf.cumulative_score - 0.2) < 1e-12\n"
         "solver = tot_solver.TreeOfThoughtsSolver(beam_width=3, max_expansions=100, is_terminal_fn=env.is_terminal)\n"
         "node = solver.bfs_beam_search(tot_solver.ThoughtNode(env.root_state((3, 3, 8, 8))), env.generate_children, env.NoisyPRM(0.0), 3)\n"
         "assert env.is_solution(node.state) and solver.expansion_count <= 100\n"
         "print('ToT test passed:', ' -> '.join(node.get_trajectory()))"),
    code("# Part 2: exact PUCT and the four phases\n"
         "assert abs(mcts_protocol.puct(3.0, 4, 0.2, 9, 1.5) - (0.75 + 1.5 * 0.2 * 3 / 5)) < 1e-12\n"
         "assert mcts_protocol.puct(0.0, 0, 0.5, 0, 1.5) == 0.75  # N(s) = max(1, 0)\n"
         "eng = mcts_protocol.MCTSEngine(1.0); r = mcts_protocol.MCTSNode('s')\n"
         "kids = eng.expand(eng.select_leaf(r), [('a', 0.7), ('b', 0.3)])\n"
         "eng.backpropagate(kids[0], eng.simulate_rollout(kids[0], lambda n: 0.8))\n"
         "assert (r.visit_count, r.value_sum, kids[0].visit_count) == (1, 0.8, 1)\n"
         "print('MCTS test passed: PUCT exact, four phases update N and W along the path')"),
    code("# Part 3: ORM false positive, PRM catches it; Math-Shepherd labels\n"
         "p = prm_evaluator\n"
         "assert p.OutcomeRewardEvaluator(p.GROUND_TRUTH).score(p.FLAWED_PROOF) == 1.0\n"
         "steps = p.ProcessRewardEvaluator().score_steps(p.PROBLEM, p.FLAWED_PROOF)\n"
         "assert p.reduce_min(steps) == 0.05 and steps[:2] == [0.05, 0.05]\n"
         "assert p.math_shepherd_estimation('z', lambda s, rng: 5, 5, 8) == (1.0, 1)\n"
         "assert p.math_shepherd_estimation('z', lambda s, rng: 4, 5, 8) == (0.0, 0)\n"
         "print('PRM test passed: ORM = 1.0 on the flawed proof, PRM min =', p.reduce_min(steps))"),
    code("# Part 4: reward hacking is penalised and the trajectory severed\n"
         "h = horizon_pruner\n"
         "res = h.EventHorizonPruner().prune_trajectory(h.SUBTLE_PROBLEM_STEPS, h.SUBTLE_NAIVE_SCORES)\n"
         "assert res.severed_at == 2 and res.alerts[-1]['severity'] == 'CRITICAL'\n"
         "assert h.EventHorizonPruner(detect_hacking=False).prune_trajectory(h.SUBTLE_PROBLEM_STEPS, h.SUBTLE_NAIVE_SCORES).survived\n"
         "print('Pruner test passed:', res.alerts[-1]['message'])"),
    code("import subprocess\n"
         "r = subprocess.run([sys.executable, '-m', 'unittest', 'test_ps07.py'], capture_output=True, text=True)\n"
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
nbformat.write(nb, ROOT / "ps07_solution.ipynb")
print("Built and executed ps07_solution.ipynb")
