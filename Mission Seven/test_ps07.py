import math
import random
import unittest
from fractions import Fraction

import sgr_environment as env
from horizon_pruner import (SPLIT_NAIVE_SCORES, SPLIT_STEPS, SUBTLE_NAIVE_SCORES, SUBTLE_PROBLEM_STEPS,
                            EventHorizonPruner)
from mcts_protocol import MCTSEngine, MCTSNode, puct
from prm_evaluator import (CORRECT_PROOF, FLAWED_PROOF, GROUND_TRUTH, PROBLEM, OutcomeRewardEvaluator,
                           ProcessRewardEvaluator, algebra_completer, math_shepherd_estimation, reduce_geometric_mean,
                           reduce_min, reduce_prod, solve_linear)
from tot_solver import ThoughtNode, TreeOfThoughtsSolver


def toy_generator(state):
    return [f"{state}.{i}" for i in range(3)]


def toy_evaluator(state):
    return {"0": 0.9, "1": 0.6, "2": 0.2}[state[-1]] if "." in state else 1.0


class Part1TreeOfThoughtsTests(unittest.TestCase):
    def test_trajectory_and_cumulative_score(self):
        root = ThoughtNode("r")
        a = root.add_child("a", 0.5)
        b = a.add_child("b", 0.4)
        self.assertEqual(b.get_trajectory(), ["r", "a", "b"])
        self.assertEqual((b.depth, b.parent, a.children), (2, a, [b]))
        self.assertAlmostEqual(b.cumulative_score, 0.2)

    def test_bfs_beam_width_prune_and_budget(self):
        solver = TreeOfThoughtsSolver(beam_width=2, max_expansions=1000, prune_threshold=0.5)
        best = solver.bfs_beam_search(ThoughtNode("r"), toy_generator, toy_evaluator, max_depth=3)
        self.assertEqual(best.state, "r.0.0.0")
        self.assertTrue(best.is_terminal)
        self.assertEqual(solver.expansion_count, 3 + 2 * 3 + 2 * 3)  # beam of 2 below depth 1
        self.assertEqual(solver.pruned_count, 5)                     # every '.2' child scores 0.2 < 0.5
        tight = TreeOfThoughtsSolver(beam_width=2, max_expansions=4, prune_threshold=0.5)
        tight.bfs_beam_search(ThoughtNode("r"), toy_generator, toy_evaluator, max_depth=3)
        self.assertEqual(tight.expansion_count, 4)

    def test_dfs_backtracks_to_a_solution(self):
        goal = "r.1.0"
        gen = lambda s: [] if s.count(".") >= 2 else toy_generator(s)
        ev = lambda s: 1.0 if s == goal else (0.95 if s == "r.0" else toy_evaluator(s) * 0.8)
        solver = TreeOfThoughtsSolver(max_expansions=50, prune_threshold=0.3, solution_threshold=0.99)
        found = solver.dfs_backtrack_search(ThoughtNode("r"), gen, ev, max_depth=2)
        self.assertEqual(found.state, goal)
        self.assertGreaterEqual(solver.backtrack_count, 1)
        self.assertLessEqual(solver.expansion_count, 50)

    def test_dfs_respects_budget(self):
        solver = TreeOfThoughtsSolver(max_expansions=5, prune_threshold=0.0, solution_threshold=2.0)
        solver.dfs_backtrack_search(ThoughtNode("r"), toy_generator, toy_evaluator, max_depth=6)
        self.assertEqual(solver.expansion_count, 5)

    def test_tot_solves_3_3_8_8(self):
        solver = TreeOfThoughtsSolver(max_expansions=100, is_terminal_fn=env.is_terminal)
        for search in (solver.bfs_beam_search, solver.dfs_backtrack_search):
            node = search(ThoughtNode(env.root_state((3, 3, 8, 8))), env.generate_children, env.NoisyPRM(0.0), 3)
            self.assertTrue(env.is_solution(node.state))
            self.assertLessEqual(solver.expansion_count, 100)


class Part2MCTSTests(unittest.TestCase):
    def test_puct_formula(self):
        self.assertAlmostEqual(puct(0.0, 0, 0.5, 0, 1.5), 1.5 * 0.5 * 1 / 1)          # N(s) = max(1, 0)
        self.assertAlmostEqual(puct(3.0, 4, 0.2, 9, 1.5), 0.75 + 1.5 * 0.2 * 3 / 5)
        engine = MCTSEngine(c_puct=2.0)
        parent = MCTSNode("p", visit_count=16)
        child = MCTSNode("c", prior=0.25, parent=parent, visit_count=3, value_sum=1.5)
        self.assertAlmostEqual(engine.puct_score(child), 0.5 + 2.0 * 0.25 * 4 / 4)

    def test_four_phases(self):
        engine = MCTSEngine(c_puct=1.0)
        root = MCTSNode("s")
        self.assertIs(engine.select_leaf(root), root)
        kids = engine.expand(root, [("a", 3.0), ("b", 1.0)])
        self.assertAlmostEqual(sum(k.prior for k in kids), 1.0)
        self.assertEqual(kids[0].state, "a")
        self.assertEqual(engine.simulate_rollout(kids[0], lambda n: 7.0), 1.0)   # clamped to [0, 1]
        engine.backpropagate(kids[0], 0.6)
        self.assertEqual((root.visit_count, kids[0].visit_count, kids[1].visit_count), (1, 1, 0))
        self.assertAlmostEqual(root.value_sum, 0.6)
        self.assertEqual(engine.select_leaf(root).state, "a")
        for _ in range(3):
            engine.backpropagate(kids[0], 0.0)
        # root N=4: PUCT(a) = 0.15 + 0.75*2/5 = 0.45 < PUCT(b) = 0 + 0.25*2/1 = 0.5
        self.assertEqual(engine.select_leaf(root).state, "b")

    def test_mcts_solves_and_respects_budget(self):
        def expand_fn(state):
            kids = env.generate_children(state)
            return list(zip(kids, env.policy_prior(state, kids, seed=7)))
        prm = env.NoisyPRM(0.0, 7)
        engine = MCTSEngine(1.5, env.is_terminal)
        best = engine.search(MCTSNode(env.root_state((3, 3, 8, 8))), expand_fn, lambda n: prm(n.state), 100)
        self.assertTrue(env.is_solution(best.state))
        self.assertLessEqual(engine.evaluations, 100)
        self.assertEqual(prm.calls, engine.evaluations)


class Part3PRMTests(unittest.TestCase):
    def test_reductions(self):
        s = [0.9, 0.5, 0.8]
        self.assertEqual(reduce_min(s), 0.5)
        self.assertAlmostEqual(reduce_prod(s), 0.36)
        self.assertAlmostEqual(reduce_geometric_mean(s), 0.36 ** (1 / 3))
        self.assertAlmostEqual(reduce_geometric_mean([1e-3] * 400), 1e-3)   # no underflow
        with self.assertRaises(ValueError):
            reduce_min([0.5, 0.0])

    def test_linear_solver(self):
        self.assertEqual(solve_linear("-(x - 9) = 4"), 5)
        self.assertEqual(solve_linear("-x - 9 = 4"), -13)
        self.assertIsNone(solve_linear("x*x = 4"))
        self.assertIsNone(solve_linear("x = x"))

    def test_orm_false_positive_caught_by_prm(self):
        prm, orm = ProcessRewardEvaluator(), OutcomeRewardEvaluator(GROUND_TRUTH)
        self.assertEqual(orm.score(FLAWED_PROOF), 1.0)
        self.assertEqual(orm.score(CORRECT_PROOF), 1.0)
        self.assertEqual(prm.score_steps(PROBLEM, FLAWED_PROOF)[:2], [0.05, 0.05])
        self.assertEqual(prm.score_trajectory(PROBLEM, CORRECT_PROOF, "min"), 0.95)
        self.assertLess(prm.score_trajectory(PROBLEM, FLAWED_PROOF, "min"), 0.1)

    def test_math_shepherd_labels(self):
        always = lambda step, rng: 5
        never = lambda step, rng: 4
        half = lambda step, rng: rng.choice([4, 5])
        self.assertEqual(math_shepherd_estimation("z", always, 5, 8), (1.0, 1))
        self.assertEqual(math_shepherd_estimation("z", never, 5, 8), (0.0, 0))
        soft, hard = math_shepherd_estimation("z", half, 5, 400)
        self.assertTrue(0.4 < soft < 0.6 and hard == 1)
        self.assertEqual(math_shepherd_estimation(FLAWED_PROOF[0], algebra_completer(0.1), Fraction(5), 16)[1], 0)

    def test_shepherd_hard_label_never_false_positive_on_24(self):
        rng = random.Random(1)
        for puzzle in env.make_puzzles(10):
            for state in rng.sample(env.generate_children(env.root_state(puzzle)), 3):
                if math_shepherd_estimation(state, env.random_completion, env.TARGET, 8)[1]:
                    self.assertTrue(env.solvable(state))


class Part4PrunerTests(unittest.TestCase):
    def setUp(self):
        self.pruner = EventHorizonPruner(tau_horizon=0.35, hacking_penalty_factor=0.25)

    def test_detects_filler_and_splitting(self):
        self.assertIsNotNone(self.pruner.check_reward_hacking("Let us carefully verify this 100% rigorous step..."))
        self.assertIsNotNone(self.pruner.check_reward_hacking("Obviously, by trivial inspection, x = 5",
                                                              ["Multiply by -1: x = 5"]))
        self.assertIn("step-splitting", self.pruner.check_reward_hacking("Again: -x = -5", ["Simplify: -x = -5"]))

    def test_no_false_positive_on_honest_or_terse_steps(self):
        for i, step in enumerate(CORRECT_PROOF):
            self.assertIsNone(self.pruner.check_reward_hacking(step, CORRECT_PROOF[:i]))
        self.assertIsNone(self.pruner.check_reward_hacking("8 | (3-(8/3))", ["3 | 8 | (8/3)"]))
        self.assertIsNone(self.pruner.check_reward_hacking("Obviously, multiply by -1: x = 5", ["Simplify: -x = -5"]))

    def test_prune_severs_and_logs(self):
        result = self.pruner.prune_trajectory(SUBTLE_PROBLEM_STEPS, SUBTLE_NAIVE_SCORES)
        self.assertEqual(result.severed_at, 2)
        self.assertEqual(result.kept_steps, SUBTLE_PROBLEM_STEPS[:1])
        self.assertTrue(any(a["severity"] == "CRITICAL" for a in result.alerts))
        self.assertAlmostEqual(result.alerts[0]["adjusted_score"], 0.99 * 0.25)
        self.assertEqual(self.pruner.prune_trajectory(SPLIT_STEPS, SPLIT_NAIVE_SCORES).severed_at, 4)
        self.assertTrue(EventHorizonPruner(detect_hacking=False).prune_trajectory(SPLIT_STEPS, SPLIT_NAIVE_SCORES).survived)

    def test_low_prm_step_severed_honest_kept(self):
        prm = ProcessRewardEvaluator()
        self.assertEqual(self.pruner.prune_trajectory(FLAWED_PROOF, prm.score_steps(PROBLEM, FLAWED_PROOF)).severed_at, 1)
        ok = self.pruner.prune_trajectory(CORRECT_PROOF, prm.score_steps(PROBLEM, CORRECT_PROOF))
        self.assertTrue(ok.survived and ok.kept_steps == CORRECT_PROOF and not ok.alerts)


class EnvironmentTests(unittest.TestCase):
    def test_exact_arithmetic_and_oracle(self):
        self.assertEqual(env.safe_eval("(8/(3-(8/3)))"), 24)
        self.assertTrue(env.solvable(env.root_state((3, 3, 8, 8))))
        self.assertFalse(env.solvable(env.root_state((1, 1, 1, 1))))
        with self.assertRaises(ValueError):
            env.safe_eval("__import__('os')")

    def test_compounding_formula(self):
        from system2_search_benchmark import compounding_table
        row = compounding_table((0.05,), (50,))[0]
        self.assertTrue(math.isclose(row["T=50"], 1 - 0.95 ** 50))


if __name__ == "__main__":
    unittest.main()
