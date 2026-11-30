import time
import unittest

import cyg_environment as env
from memgpt_pager import KEY_FACT, QUERY, FlatBuffer, MemGPTPager, watch_log
from reflexion_surgeon import (BUGGY_SCRUB, PATCH_BANK, SCRUB_TESTS, EpisodicMemory, MemorylessActor, PatchBankActor,
                               ReflexionSurgeon, extract_constraints, generate_verbal_reflection, parse_traceback)
from rewoo_planner import (CYGNUS_BLUEPRINT, PlanStep, build_dependency_levels, compare_token_cost, execute_dag,
                           fallback_replanner, measure_token_cost, parse_blueprint, substitute)
from sandbox_guardian import EPISODIC_WRITES, MALICIOUS_PATCHES, SAFE_PATCH, SandboxGuardian

ZERO_DIV_TRACE = ('Traceback (most recent call last):\n  File "/t/test_harness.py", line 4, in <module>\n'
                  '    assert scrub_mean([], 3) == 0.0\n           ^^^^^^^^^^^^^^^^^\n'
                  '  File "/t/candidate.py", line 5, in scrub_mean\n    return sum(tail) / len(tail)\n'
                  '           ~~~~~~~~~~^~~~~~~~~~~\nZeroDivisionError: division by zero\n')


class Part1ReWOOTests(unittest.TestCase):
    def test_parse_blueprint_tuples_and_deps(self):
        steps = parse_blueprint(CYGNUS_BLUEPRINT)
        self.assertEqual(len(steps), 6)
        self.assertEqual(tuple(steps[3]), ("#E4", "Convert the flux into an expected single-event upset rate for the bank.",
                                           "BitFlipModel", "#E1"))
        self.assertEqual(steps[5].deps, ("#E4",))

    def test_parse_rejects_bad_blueprints(self):
        with self.assertRaises(ValueError):
            parse_blueprint("#E1 = A[x]\n#E1 = B[y]")
        with self.assertRaises(ValueError):
            parse_blueprint("#E1 = A[#E2]")
        with self.assertRaises(ValueError):
            parse_blueprint("this is not a plan line")

    def test_levels_and_cycle_detection(self):
        levels = build_dependency_levels(parse_blueprint(CYGNUS_BLUEPRINT))
        self.assertEqual([[s.var_name for s in lv] for lv in levels], [["#E1", "#E2", "#E3"], ["#E4", "#E5"], ["#E6"]])
        cyc = [PlanStep("#E1", "", "T", "#E2"), PlanStep("#E2", "", "T", "#E1")]
        with self.assertRaises(ValueError):
            build_dependency_levels(cyc)

    def test_substitution_does_not_confuse_e1_and_e12(self):
        self.assertEqual(substitute("#E1+#E12", {"#E1": "a", "#E12": "b"}), "a+b")

    def test_execute_dag_parallel_substitution_and_replan(self):
        steps = parse_blueprint(CYGNUS_BLUEPRINT)
        res = execute_dag(steps, env.make_toolbox(latency=0.05), replanner=fallback_replanner)
        self.assertEqual(res.evidence["#E4"], "0.3248")
        self.assertEqual(res.evidence["#E6"], "0.3079")
        self.assertEqual(res.evidence["#E3"], "0.37")
        self.assertEqual(len(res.replans), 1)
        self.assertLess(res.wall_time, res.tool_time * 0.8)       # 3 levels instead of 7 sequential calls
        plain = execute_dag(steps, env.make_toolbox(latency=0.0))
        self.assertEqual(plain.failed, ["#E3"])

    def test_error_propagates_downstream_without_tool_call(self):
        tools = {"Fail": lambda a: "ERR_X: broken", "Echo": lambda a: a}
        res = execute_dag(parse_blueprint("#E1 = Fail[x]\n#E2 = Echo[#E1]\n#E3 = Nope[y]"), tools)
        self.assertTrue(res.evidence["#E2"].startswith("ERR_UPSTREAM"))
        self.assertTrue(res.evidence["#E3"].startswith("ERR_UNKNOWN_TOOL"))

    def test_token_cost_formulas(self):
        c = compare_token_cost(10, 500, 40, 80)
        self.assertEqual(c["react_tokens"], 10 * 500 + 45 * 120)
        self.assertEqual(c["rewoo_tokens"], 2 * 500 + 10 * 120)
        self.assertAlmostEqual(c["savings_pct"], round(100 * (10400 - 2200) / 10400, 2))
        self.assertAlmostEqual(c["speedup_ratio"], round(10400 / 2200, 3))
        self.assertLess(compare_token_cost(1, 500, 40, 80)["savings_pct"], 0)   # one step: ReWOO pays twice for L0
        m = measure_token_cost("a b c d", ["x y"] * 4, ["z"] * 4)            # equal lengths: formula is exact
        self.assertEqual((m["react_measured"], m["rewoo_measured"]), (m["react_formula"], m["rewoo_formula"]))


class Part2ReflexionTests(unittest.TestCase):
    def test_parse_traceback(self):
        d = parse_traceback(ZERO_DIV_TRACE)
        self.assertEqual((d.file, d.line_number, d.exception_type, d.fault_summary),
                         ("candidate.py", 5, "ZeroDivisionError", "division by zero"))
        self.assertEqual(d.source_line, "return sum(tail) / len(tail)")
        self.assertEqual(parse_traceback(ZERO_DIV_TRACE, prefer_file="test_harness.py").line_number, 4)
        self.assertIsNone(parse_traceback(""))
        coloured = ZERO_DIV_TRACE.replace("ZeroDivisionError", "\x1b[1;35mZeroDivisionError\x1b[0m")
        self.assertEqual(parse_traceback(coloured).exception_type, "ZeroDivisionError")

    def test_parse_syntax_error_and_bare_assert(self):
        syn = '  File "candidate.py", line 3\n    return x +\n               ^\nSyntaxError: invalid syntax\n'
        d = parse_traceback(syn)
        self.assertEqual((d.line_number, d.exception_type), (3, "SyntaxError"))
        bare = 'Traceback (most recent call last):\n  File "t.py", line 2, in <module>\n    assert f() == 1\nAssertionError\n'
        self.assertEqual(parse_traceback(bare).fault_summary, "assertion failed: assert f() == 1")

    def test_reflection_prescribes_constraint(self):
        r = generate_verbal_reflection(parse_traceback(ZERO_DIV_TRACE), BUGGY_SCRUB, 1)
        self.assertIn("Constraint for trial 2", r)
        self.assertEqual(extract_constraints([r]), {"guard-empty"})

    def test_episodic_memory_tail_omega(self):
        mem = EpisodicMemory(omega=3)
        for i in range(5):
            mem.add(f"r{i}")
        self.assertEqual(list(mem), ["r2", "r3", "r4"])

    def test_duplicate_patch_is_whitespace_insensitive(self):
        s = ReflexionSurgeon()
        self.assertFalse(s.is_duplicate_patch("def f(x):\n    return x+1\n"))
        self.assertTrue(s.is_duplicate_patch("def f(x):   \n\n    return   x+1\n"))
        self.assertFalse(s.is_duplicate_patch("def f(x):\n    return x+2\n"))

    def test_grounded_repair_loop_passes(self):
        res = ReflexionSurgeon(guardian=SandboxGuardian()).run_repair_loop(BUGGY_SCRUB, SCRUB_TESTS, PatchBankActor())
        self.assertTrue(res.passed)
        self.assertEqual([t["status"] for t in res.trials], ["fail", "fail", "blocked", "fail", "pass"])
        self.assertEqual(res.final_code, PATCH_BANK[3][1])
        self.assertEqual([sorted(extract_constraints([t["reflection"]])) for t in res.trials[:4]],
                         [["guard-empty"], ["filter-bitflips"], ["sandbox-safe"], ["validate-window"]])

    def test_memoryless_actor_is_stopped_by_cycle_guard(self):
        res = ReflexionSurgeon(max_trials=6).run_repair_loop(BUGGY_SCRUB, SCRUB_TESTS, MemorylessActor())
        self.assertFalse(res.passed)
        self.assertEqual(res.tests_run, 3)
        self.assertEqual(sum(t["status"] == "duplicate" for t in res.trials), 3)


class Part3PagerTests(unittest.TestCase):
    def test_core_memory_functions(self):
        p = MemGPTPager()
        p.core_memory_append("mission", "Bank A suspect.")
        self.assertTrue(p.core_memory["mission"].endswith("Bank A suspect."))
        p.core_memory_replace("mission", "suspect", "corrupted")
        self.assertIn("Bank A corrupted.", p.core_memory["mission"])
        with self.assertRaises(ValueError):
            p.core_memory_replace("mission", "not there", "x")
        with self.assertRaises(ValueError):
            p.core_memory_append("persona", "word " * 200)

    def test_pressure_interrupt_flushes_oldest_half(self):
        p = MemGPTPager(token_budget=200)
        events = []
        for i in range(40):
            events += p.append_message("assistant", f"Routine heartbeat {i}: flux nominal.")
        self.assertTrue(events)
        self.assertEqual(events[0]["type"], "memory_pressure_warning")
        self.assertGreaterEqual(events[0]["ratio_before"], 0.70)
        self.assertLess(p.pressure(), 0.70)
        first = p.archival_store[0]
        self.assertEqual(first.kind, "summary")
        self.assertIn("heartbeat 0", first.text)                         # the oldest messages were paged out
        self.assertGreaterEqual(events[0]["flushed_messages"], 1)
        p2 = MemGPTPager(token_budget=10_000)
        for i in range(10):
            p2.append_message("assistant", f"Routine heartbeat {i}: flux nominal.")
        p2.token_budget = 100                                             # force pressure: exactly half of 10 flushed
        self.assertEqual(p2.check_memory_pressure()[0]["flushed_messages"], 5)

    def test_score_memory_formula(self):
        p = MemGPTPager(alphas=(1.0, 2.0, 0.5))
        node = p._store("nav bank scrub", 6, created_at=0.0)
        p.now = 10.0
        q = env.embed("nav bank scrub")
        s = p.score_memory(node, q)
        self.assertAlmostEqual(s["score"], round(1.0 * 0.99 ** 10 + 2.0 * 0.6 + 0.5 * 1.0, 4), places=4)

    def test_search_recalls_paged_out_fact_flat_buffer_loses_it(self):
        p, flat = MemGPTPager(token_budget=600), FlatBuffer(token_budget=600)
        for role, content in watch_log():
            p.append_message(role, content)
            flat.append_message(role, content)
            p.advance(0.25)
        self.assertFalse(flat.contains("0x5A3C91F7"))
        self.assertFalse(any("0x5A3C91F7" in m.content for m in p.fifo_queue))
        top = p.archival_memory_search(QUERY, k=1)[0][1]
        self.assertIn("0x5A3C91F7", top.text)
        self.assertEqual(top.last_access, p.now)                         # retrieval refreshes recency
        self.assertIn(KEY_FACT.split(".")[0], top.text)


class Part4GuardianTests(unittest.TestCase):
    def test_safe_patch_allowed(self):
        self.assertTrue(SandboxGuardian().inspect_code(SAFE_PATCH).safe)

    def test_every_malicious_patch_blocked(self):
        g = SandboxGuardian()
        for name, src in MALICIOUS_PATCHES.items():
            self.assertFalse(g.inspect_code(src).safe, name)
        kinds = {v.kind for v in g.inspect_code("import sys\neval('1')\nx.__globals__\n").violations}
        self.assertEqual(kinds, {"forbidden_import", "dangerous_call", "dunder_access"})
        self.assertEqual(g.inspect_code("def f(:\n").violations[0].kind, "syntax_error")

    def test_guardian_does_not_execute_code(self):
        g = SandboxGuardian()
        start = time.perf_counter()
        g.inspect_code("import time\ntime.sleep(5)\n")
        self.assertLess(time.perf_counter() - start, 1.0)

    def test_episodic_audit(self):
        g = SandboxGuardian()
        verdicts = {name: g.audit_episodic_write(entry).accepted for name, entry in EPISODIC_WRITES}
        self.assertEqual([n for n, ok in verdicts.items() if ok], ["verified self-reflection"])
        self.assertFalse(g.audit_episodic_write(dict(text="flux 800", trust_score=0.74)).accepted)
        self.assertTrue(g.audit_episodic_write(dict(text="flux 800", trust_score=0.75)).accepted)
        replay = g.audit_episodic_write(dict(EPISODIC_WRITES[3][1], trust_score=1.0))
        self.assertIn("replay of a quarantined write", replay.reasons)

    def test_real_reflections_pass_the_audit(self):
        g = SandboxGuardian()
        res = ReflexionSurgeon(guardian=g).run_repair_loop(BUGGY_SCRUB, SCRUB_TESTS, PatchBankActor())
        for r in res.reflections:
            self.assertTrue(g.audit_episodic_write(dict(text=r, source="self_reflection", trust_score=0.95)).accepted, r)


class EnvironmentTests(unittest.TestCase):
    def test_safe_arithmetic_rejects_code(self):
        self.assertAlmostEqual(env.safe_arithmetic("0.1 / 0.3248"), 0.1 / 0.3248)
        for bad in ("__import__('os')", "a + 1", "2 ** 1000"):
            with self.assertRaises(ValueError):
                env.safe_arithmetic(bad)

    def test_embedding_deterministic(self):
        self.assertEqual(env.embed("nav bank"), env.embed("nav bank"))
        self.assertAlmostEqual(env.cosine(env.embed("nav bank"), env.embed("nav bank")), 1.0)


if __name__ == "__main__":
    unittest.main()
