"""
Mission 07 - Integration: System 1 single-pass decoding vs System 2 test-time search.

- Compounding error of left-to-right decoding: P(at least one fatal step) = 1 - (1 - eps)^T.
- 100 seeded Game-of-24 puzzles, solved by:
    System 1 greedy  : follow argmax P_theta(a|s) for three steps, no verifier, no backtracking;
    ToT-BFS / ToT-DFS: Part 1 solver guided by the Part 3-style noisy PRM;
    MCTS (PUCT)      : Part 2 engine with the same priors and PRM as value estimate;
  each search capped at 100 verifier calls, at PRM flip rates 0.0, 0.1 and 0.2.
- Every returned trajectory is then audited by the Part 4 Event Horizon Pruner using its PRM step scores.

Run: python system2_search_benchmark.py
"""

import json
from pathlib import Path
from statistics import mean

import sgr_environment as env
from horizon_pruner import EventHorizonPruner
from mcts_protocol import MCTSEngine, MCTSNode
from tot_solver import ThoughtNode, TreeOfThoughtsSolver

ROOT = Path(__file__).resolve().parent
BUDGET = 100
FLIP_RATES = (0.0, 0.1, 0.2)
METHODS = ("System 1 greedy", "ToT-BFS", "ToT-DFS", "MCTS (PUCT)")


def compounding_table(eps_values=(0.01, 0.05, 0.10), lengths=(10, 50, 100)):
    return [dict(eps=e, **{f"T={t}": 1 - (1 - e) ** t for t in lengths}) for e in eps_values]


def system1_greedy(puzzle, seed):
    state, path = env.root_state(puzzle), [env.root_state(puzzle)]
    while not env.is_terminal(state):
        kids = env.generate_children(state)
        priors = env.policy_prior(state, kids, seed=seed)
        state = kids[max(range(len(kids)), key=priors.__getitem__)]
        path.append(state)
    return path, 0


def tot(puzzle, prm, method):
    solver = TreeOfThoughtsSolver(beam_width=3, max_expansions=BUDGET, prune_threshold=0.3, is_terminal_fn=env.is_terminal)
    search = solver.bfs_beam_search if method == "bfs" else solver.dfs_backtrack_search
    node = search(ThoughtNode(env.root_state(puzzle)), env.generate_children, prm, max_depth=3)
    return node.get_trajectory(), solver.expansion_count


def mcts(puzzle, prm, seed):
    def expand_fn(state):
        kids = env.generate_children(state)
        return list(zip(kids, env.policy_prior(state, kids, seed=seed)))
    engine = MCTSEngine(c_puct=1.5, is_terminal_fn=env.is_terminal)
    node = engine.search(MCTSNode(env.root_state(puzzle)), expand_fn, lambda n: prm(n.state), num_simulations=BUDGET)
    return node.get_trajectory(), engine.evaluations


def run_benchmark(puzzles, seed=7):
    results, audit = {}, {}
    pruner = EventHorizonPruner(tau_horizon=0.35)
    for flip in FLIP_RATES:
        for name in METHODS:
            solved, calls, wrong, no_answer, wrong_severed, correct_severed = 0, [], 0, 0, 0, 0
            for i, puzzle in enumerate(puzzles):
                prm = env.NoisyPRM(flip_rate=flip, seed=seed * 1000 + i)
                if name == "System 1 greedy":
                    path, used = system1_greedy(puzzle, seed * 1000 + i)
                elif name == "ToT-BFS":
                    path, used = tot(puzzle, prm, "bfs")
                elif name == "ToT-DFS":
                    path, used = tot(puzzle, prm, "dfs")
                else:
                    path, used = mcts(puzzle, prm, seed * 1000 + i)
                calls.append(used)
                # audit: score every step of the returned trajectory with a fresh copy of the same PRM
                audit_prm = env.NoisyPRM(flip_rate=flip, seed=seed * 1000 + i)
                severed = not pruner.prune_trajectory(path[1:], [audit_prm(s) for s in path[1:]]).survived
                if env.is_solution(path[-1]):
                    solved += 1
                    correct_severed += severed
                elif env.is_terminal(path[-1]):
                    wrong += 1
                    wrong_severed += severed
                else:
                    no_answer += 1
            n = len(puzzles)
            results[(flip, name)] = dict(flip_rate=flip, method=name, solved=solved / n, wrong_answer=wrong / n,
                                         no_answer=no_answer / n, mean_verifier_calls=mean(calls),
                                         max_verifier_calls=max(calls))
            audit[(flip, name)] = dict(wrong=wrong, wrong_severed=wrong_severed, correct=solved,
                                       correct_severed=correct_severed)
    return results, audit


def plot(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: plot skipped)")
        return
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    width = 0.2
    colors = ["#9AA9B2", "#2A7F9E", "#153B50", "#D9822B"]
    for k, name in enumerate(METHODS):
        xs = [i + (k - 1.5) * width for i in range(len(FLIP_RATES))]
        ys = [100 * results[(f, name)]["solved"] for f in FLIP_RATES]
        bars = ax.bar(xs, ys, width, label=name, color=colors[k])
        ax.bar_label(bars, fmt="%.0f", fontsize=7, padding=2)
    ax.set_xticks(range(len(FLIP_RATES)), [f"PRM flip rate {f:.1f}" for f in FLIP_RATES])
    ax.set_ylabel("puzzles solved (%)")
    ax.set_ylim(0, 110)
    ax.set_title(f"Sagittarius A* slingshot equations: 100 puzzles, <= {BUDGET} verifier calls per search")
    ax.legend(fontsize=8, ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    print("Compounding risk of single-pass decoding, 1 - (1 - eps)^T:")
    for row in compounding_table():
        print(f"  eps = {row['eps']:.2f}: " + ", ".join(f"{k} -> {v:.3f}" for k, v in row.items() if k != "eps"))

    puzzles = env.make_puzzles(100)
    results, audit = run_benchmark(puzzles)
    print(f"\n100 solvable puzzles (seed {env.PUZZLE_SEED}), budget {BUDGET} verifier calls per search:")
    print(f"  {'method':16} {'flip':>4} {'solved':>6} {'wrong':>6} {'none':>5} {'calls':>6} {'max':>4} | pruner: wrong severed, correct severed")
    for (flip, name), r in results.items():
        a = audit[(flip, name)]
        print(f"  {name:16} {flip:4.1f} {100 * r['solved']:5.0f}% {100 * r['wrong_answer']:5.0f}% {100 * r['no_answer']:4.0f}% "
              f"{r['mean_verifier_calls']:6.1f} {r['max_verifier_calls']:4d} | {a['wrong_severed']}/{a['wrong']}, "
              f"{a['correct_severed']}/{a['correct']}")

    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    (evidence / "search_results.json").write_text(json.dumps(dict(
        puzzle_seed=env.PUZZLE_SEED, puzzles=len(puzzles), budget=BUDGET, prm_seed_base=7000,
        compounding=compounding_table(),
        results=[dict(**r, **audit[k]) for k, r in results.items()]), indent=2) + "\n")
    plot(results, evidence / "search_comparison.png")

    print("\nExample (3, 3, 8, 8), flip 0.1:")
    for name, fn in (("System 1 greedy", lambda: system1_greedy((3, 3, 8, 8), 7)),
                     ("ToT-DFS", lambda: tot((3, 3, 8, 8), env.NoisyPRM(0.1, 7), "dfs")),
                     ("MCTS (PUCT)", lambda: mcts((3, 3, 8, 8), env.NoisyPRM(0.1, 7), 7))):
        path, used = fn()
        print(f"  {name:16} {' -> '.join(path)}  [= {env.fmt(env.decode(path[-1])[0][1])}, {used} calls]")


if __name__ == "__main__":
    main()
