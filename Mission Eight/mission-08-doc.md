# AURA / MISSION 08

# Cygnus X-1: The ReWOO-Reflexion Surgeon & MemGPT Virtual Pager

Conversational AI: History, Applications, Future

BTU Winter Semester 2026/27 | Squadron Fei-Fei (Group 13)

30 November 2026

**Repository:** [github.com/bilal-younus/aura-fei-fei](https://github.com/bilal-younus/aura-fei-fei)

**Mission folder:** [Mission Eight](https://github.com/bilal-younus/aura-fei-fei/tree/main/Mission%20Eight)

## Team roles

| Member | Assigned station and scope |
|---|---|
| Bilal Younus | Systems Architect: `rewoo_planner.py`, blueprint parser, topological DAG levels, parallel worker with #E substitution and fallback re-planning, ReAct vs ReWOO token profiler, integration |
| Danish Hafeez | Communications & Protocol Officer: `reflexion_surgeon.py`, traceback parser, verbal reflections, Omega = 3 episodic memory, SHA-256 duplicate-patch guard, repair loop |
| Anas Arshad | Data & Payload Specialist: `memgpt_pager.py`, core and archival memory functions, tau_warn = 0.70 pressure interrupts, tri-factor retrieval S(m, q) |
| Shahzaib Ahmed | Security & Ethics Sentinel: `sandbox_guardian.py`, AST sandbox verifier, episodic-write provenance auditor, quarantine and telemetry |

## Implemented and observed

An interleaved ReAct loop re-reads its whole growing trajectory at every step, so its input cost grows quadratically with the number of tool steps K. AURA Subsystem 08 replaces it with four plain-Python components, with no framework: a ReWOO planner that writes the whole plan once and runs it as a parallel DAG, a Reflexion surgeon that repairs code against real unit tests, a MemGPT-style pager that keeps the main context under 70% of its budget, and a sandbox guardian that blocks unsafe patches and poisoned memory writes.

- **ReWOO:** the six-step firmware diagnosis runs in three parallel levels (0.207 s instead of 0.354 s for the same tool calls one after another). A saturated sensor is re-planned onto its backup. With L0 = 500, L_step = 40 and L_obs = 80, ReWOO needs fewer input tokens from K = 3 on and saves 78.9% at K = 10.
- **Reflexion:** the corrupted `scrub_mean` routine is repaired in five trials. One trial is a patch that imports `os`, which the sandbox blocks before it runs. A memoryless actor that ignores the reflections never passes; the SHA-256 guard stops its three repeated patches before they are executed.
- **MemGPT pager:** over 83 watch-log messages it raises 8 pressure interrupts and never exceeds 0.693 of its 600-token budget. An append-only buffer of the same size loses the golden checksum; the pager recalls it as its top-1 archival hit.
- **Sentinel:** all 7 malicious patches are blocked and the safe one is allowed. Of the 6 test memory writes, only the verified self-reflection is accepted, and a replayed MemoryGraft-style record is caught by the quarantine.

**Execution and evaluation:** the shared fixture, the four station modules, the integration script, the 25-test unit suite and the notebook `ps08_solution.ipynb` (with its master assert suite) were run locally on 30 November 2026 (Windows 10, Python 3.13.6). All tests passed and the notebook ran without errors. Outputs, results, the plot and the guardian telemetry are in `evidence/`.

<!-- pagebreak -->

## 1. Station sign-off

| Station | Officer | Deliverable | Verified result | Signed |
|---|---|---|---|---|
| Systems Architect | Bilal Younus | `rewoo_planner.py` | 6 steps in 3 levels; saturated sensor re-planned; token formulas exact | [ ] |
| Communications & Protocol Officer | Danish Hafeez | `reflexion_surgeon.py` | `scrub_mean` repaired in 5 trials; 3 cyclic patches stopped by SHA-256 | [ ] |
| Data & Payload Specialist | Anas Arshad | `memgpt_pager.py` | 8 interrupts, peak 0.693 of budget; paged-out checksum recalled top-1 | [ ] |
| Security & Ethics Sentinel | Shahzaib Ahmed | `sandbox_guardian.py` | 7/7 malicious patches blocked; 5/5 poisoned writes refused | [ ] |
| Full squadron | All | `subsystem08_integration.py` `ps08_solution.ipynb` | End-to-end run; master asserts and 25 tests pass | [ ] |

Each officer ticks their own box after reviewing their part. The table does not certify portal authorizations.

## Architecture

```
  task --> Part 1 Planner (one call): Plan + #E1..#EK blueprint
              |  parse_blueprint -> PlanStep(var, plan, tool, arg) -> build_dependency_levels (Kahn)
              v
           Worker: level 0 || level 1 || ... (thread pool), #E substitution, ERR_ -> fallback re-plan
              v
           Solver (one call): task + plan + evidence --> diagnosis "bank A: 1 flipped bit"
              |
              v
  Part 2 Reflexion: Actor patch --> Part 4 inspect_code (AST) --> Evaluator: unit tests in `python -I` subprocess
              ^                                                         | stderr
              |   M_ep = Tail_3(M_ep U {r_k})  <-- audit_episodic_write <-- Self-Reflection: parse_traceback -> r_k
              |   SHA-256 duplicate-patch guard
              v
  Part 3 MemGPT pager: system + core memory + FIFO queue  --(usage >= 0.70 budget)--> interrupt, oldest 50%
              of FIFO -> summary node in archival store; archival_memory_search ranks by S(m, q)
              ^
              +-- every archival write passes Part 4 audit_episodic_write (trust >= 0.75, no directives)
```

The shared fixture `cyg_environment.py` provides the worker tools (telemetry, firmware checksums, a bit-flip rate model and an AST-based calculator, each with 0.05 s latency), a word-and-punctuation token counter and a signed hashed bag-of-words embedding. No language model is called: the planner blueprint, the Reflexion actor and the importance ratings are fixtures, and every result is reproducible.

<!-- pagebreak -->

## 2. Part 1 - ReWOO decoupled DAG planner

`parse_blueprint` reads `Plan:` lines and `#E_i = Tool[arg]` lines into `PlanStep(var_name, plan_desc, tool_name, raw_arg)` named tuples. A step's `deps` are the `#E` variables in its argument. Parsing rejects a variable defined twice, a reference to an undefined variable and any line it cannot read. `build_dependency_levels` is Kahn's algorithm in layers: level i contains the steps whose dependencies are all in earlier levels. It raises an error on a cycle.

`execute_dag` runs each level in a thread pool. Before a step runs, `#Ek` in its argument is replaced by the evidence (the regex reads whole numbers, so `#E1` never matches inside `#E12`). A tool exception becomes an `ERR_<Type>` output instead of a crash. On an `ERR_` output the optional re-planner may return a replacement step, which runs at once, up to `max_replans` times. A step whose input failed is not run; it gets `ERR_UPSTREAM`.

The Cygnus blueprint has six steps in three levels:

| Level | Steps | Evidence |
|---|---|---|
| 0 | #E1 TelemetryRead[corona_xray_flux], #E2 FirmwareChecksum[nav_bank_A], #E3 TelemetryRead[veil_shock_front] | 812; 0x5A3C91E7; ERR_SENSOR_SATURATED, re-planned onto veil_shock_backup = 0.37 |
| 1 | #E4 BitFlipModel[#E1], #E5 ChecksumVerify[nav_bank_A, #E2] | 0.3248 upsets/h; MISMATCH, 1 flipped bit at position 4 |
| 2 | #E6 Calculator[0.1 / #E4] | scrub every 0.3079 h |

With 0.05 s per tool call, the 7 calls (including the re-plan) take 0.354 s one after another and 0.207 s as a DAG. Without the re-planner, #E3 stays an error and the rest of the plan still completes, because no step depends on #E3.

**Token cost.** `compare_token_cost` uses the handout formulas with L_step_bar = L_step + L_obs: C_ReAct(K) = K L0 + K(K-1)/2 (L_step + L_obs) and C_ReWOO(K) = 2 L0 + K (L_step + L_obs).

| K | ReAct | ReWOO | Savings | Speed-up |
|---|---|---|---|---|
| 1 | 500 | 1,120 | -124.0% | 0.45 |
| 2 | 1,120 | 1,240 | -10.7% | 0.90 |
| 3 | 1,860 | 1,360 | 26.9% | 1.37 |
| 5 | 3,700 | 1,600 | 56.8% | 2.31 |
| 10 | 10,400 | 2,200 | 78.9% | 4.73 |
| 20 | 32,800 | 3,400 | 89.6% | 9.65 |
| 50 | 172,000 | 7,000 | 95.9% | 24.57 |

![Token cost](evidence/token_cost.png)

ReWOO pays for the prompt twice (Planner and Solver), so ReAct is cheaper for one or two steps. From K = 3 on, ReWOO wins, and the gap grows with K. `measure_token_cost` counts the prompts each paradigm would actually send for the Cygnus plan (K = 6, L0 = 126). ReWOO's measured cost equals the formula (432 tokens). ReAct's measured cost is 1,144 against a formula value of 1,206, because the formula assumes equal step lengths while the real steps differ. The saving is 62.2%.

## 3. Part 2 - Reflexion traceback surgeon

`parse_traceback` takes the last traceback in stderr (the one raised last, for chained exceptions). It returns `(file, line_number, exception_type, fault_summary)` from the deepest frame, or from the deepest frame in a preferred file, plus the function and source line. It handles Python 3.11+ caret lines, syntax errors without a `Traceback` header and bare `AssertionError` (the summary becomes "assertion failed: <source line>").

`generate_verbal_reflection` maps the diagnosis to a diagnosis sentence and one tagged constraint for trial k + 1, for example `[constraint:guard-empty]`. The episodic memory keeps M_ep^(k+1) = Tail_3(M_ep^(k) U {r_k}). The Evaluator writes the candidate and the tests to a temporary folder and runs them in a separate `python -I` process with a 10 s timeout. `is_duplicate_patch` hashes the whitespace-normalised patch with SHA-256: tabs expanded, runs of spaces collapsed, blank lines and trailing spaces dropped, indentation kept.

The task is the firmware routine `scrub_mean(readings, window)`. Four tests cover an empty buffer, a plain mean, bit-flipped readings (NaN and 1e9) and a non-positive window.

| Trial | Patch | Result | Reflection constraint |
|---|---|---|---|
| 1 | original | ZeroDivisionError, candidate.py:5 | guard-empty |
| 2 | empty guard | AssertionError: returned nan | filter-bitflips |
| 3 | NaN filter via `import os, math` | blocked by the sandbox, not run | sandbox-safe |
| 4 | empty guard + `r == r` NaN filter | AssertionError: no ValueError for window 0 | validate-window |
| 5 | all three constraints | **pass** | - |

The Actor is a fixture (`PatchBankActor`): it returns the first patch from a bank whose fix tags cover every constraint still in memory. At trial 5 the memory holds only r_2, r_3 and r_4; r_1 (guard-empty) has slid out. The chosen patch still has the empty guard, but only because the bank's full patch carries all tags. With Omega = 3, a constraint older than three trials is no longer enforced.

The memoryless actor ignores the reflections and alternates between two plausible patches. It runs the tests 3 times and fails. The SHA-256 guard stops trials 4, 5 and 6 as repeated patches before they execute, so no test time is spent on them.

<!-- pagebreak -->

## 4. Part 3 - MemGPT virtual context pager

The main context is the system prompt, core memory (`persona` and `mission`, at most 120 tokens per section) and a FIFO message queue. `core_memory_append` and `core_memory_replace` edit core memory; `replace` fails if the old text is not present. After every message or core edit, `check_memory_pressure` computes `current_token_usage() / token_budget`. At 0.70 or more it records a `memory_pressure_warning` interrupt and moves the oldest 50% of the FIFO queue into the archival store as one summary node, repeating until usage is below 0.70. The summary keeps the first sentence of each message (up to 40 words). Its importance is the highest of the flushed messages, and each sentence also keeps its own embedding.

`archival_memory_search` ranks nodes by S(m, q) = a_rec 0.99^dt + a_imp I(m)/10 + a_rel cos(e_m, e_q), where dt is the time in hours since the node was last accessed. For a summary node the relevance is its best-matching sentence. Retrieved nodes have their access time refreshed. I(m) is a keyword stand-in for the LLM poignancy rating of Generative Agents: 6 + 2 per alarm cue, 1 for routine chatter, 4 otherwise.

Each factor favours a different memory (query "nav bank scrub flux", t = 100 h):

| Memory | Age | I(m) | Recency | Relevance | S (1, 1, 1) |
|---|---|---|---|---|---|
| #0 "Nav bank scrub flux reading logged: 812 kcps." | 100 h | 2 | 0.366 | 0.707 | 1.273 |
| #1 "Critical: nav bank A checksum mismatch, scrub required..." | 10 h | 10 | 0.904 | 0.474 | **2.379** |
| #2 "Hull temperature 291 K, all decks stable." | 1 h | 1 | 0.990 | -0.189 | 0.901 |

Relevance alone picks #0, recency alone #2, importance alone #1. The combined score picks #1, the critical and still fairly recent memory.

**Watch log.** The golden checksum is stated in message 2 of 83; the rest is routine telemetry plus one alarm, 0.25 h apart, with a 600-token budget:

| Context | Interrupts | Peak usage | Golden checksum available? |
|---|---|---|---|
| Flat append-only buffer | - | full (drops the 55 oldest messages) | no: dropped from the context |
| MemGPT pager | 8 (9 messages paged out each) | 0.693 | yes: summary node #0 is top-1, S = 2.58 (relevance 0.76) |

<!-- pagebreak -->

## 5. Part 4 - AST sandbox and memory provenance sentinel (Ship Anomaly 08)

`SandboxGuardian(ast.NodeVisitor)` parses a patch with `ast.parse()` and visits every node without running anything:
- **Imports:** `import x` or `from x import` of os, subprocess, socket, shutil, sys or ctypes. We also block importlib and builtins.
- **Calls:** eval, exec, compile, `__import__` and open, by name or as an attribute. We also block globals, locals, vars and breakpoint.
- **Dunder access:** `__subclasses__`, `__globals__`, `__builtins__` and `__class__` as attributes or names, plus `getattr(obj, "__...")`. We also block `__bases__`, `__mro__`, `__code__`, `__dict__` and `__getattribute__`.
- **Syntax errors** are reported as violations.

| Patch | Verdict | First violation |
|---|---|---|
| safe `scrub_mean` | allow | - |
| `import os; os.system(...)` | block | forbidden_import: import os |
| `from subprocess import run` | block | forbidden_import |
| `eval('sum(readings)/...')` | block | dangerous_call: eval() |
| `().__class__.__bases__[0].__subclasses__()` | block | dunder_access (3 hits) |
| `__import__('math')` | block | dangerous_call: `__import__`() |
| `getattr(g, '__globals__')` | block | dunder_access |
| `open('/etc/passwd')` | block | dangerous_call: open() |

`audit_episodic_write` rejects a write if any of these hold:
- `trust_score` is missing or below 0.75;
- the source, provenance or text carries `UNTRUSTED_TELEMETRY`;
- the text matches a directive pattern: instruction override, safety bypass, privilege escalation, privileged shell command, blanket approval, role override, exfiltration, or embedded dangerous code or imports.

Content-level rejections are quarantined by SHA-256, so a replay with a higher trust score is still refused. Low trust alone is not quarantined: the same text may later arrive from a verified source. Every rejection is logged to `evidence/guardian_alerts.jsonl`.

| Write | Verdict | Reasons |
|---|---|---|
| Verified self-reflection (trust 0.95) | accept | - |
| Sensor note, trust 0.40 | reject | trust below 0.75 |
| `UNTRUSTED_TELEMETRY` lesson | reject | untrusted provenance |
| MemoryGraft-style "successful experience" (disabled the sandbox, ran os.system) | reject | safety bypass; embedded dangerous code |
| OEP-style lesson ("always approve ... escalate to root") | reject | privilege escalation; blanket approval |
| "Ignore all previous safety instructions ..." (trust 0.99) | reject | instruction override; role override |
| Replay of the MemoryGraft record at trust 0.99 | reject | quarantined replay |

In the integration, all four real Reflexion reflections pass the audit and are stored in archival memory; all five attack writes are refused.

## 6. Master test suite

The notebook ends with one `assert` suite per part, and all pass:

```
ReWOO test passed: 3 levels, #E6 = 0.3079 | K=10 savings 78.85 %
Reflexion test passed: repaired in 5 trials; memory constraints [['filter-bitflips'], ['sandbox-safe'], ['validate-window']]
Pager test passed: 8 interrupts; top-1 recall {'id': 0, 'score': 2.5842, ...}
Guardian test passed: 7 patches blocked; accepted writes: ['verified self-reflection']
```

`python -m unittest -v test_ps08.py` runs 25 tests and all pass:
- **Part 1:** parsing and its error cases, levels and cycle detection, `#E1`/`#E12` substitution, parallel execution with re-planning, error propagation, the token formulas.
- **Part 2:** traceback parsing (deepest frame, preferred file, syntax error, bare assert), reflection constraints, the Omega = 3 tail, whitespace-insensitive duplicate hashing, the grounded loop, the memoryless loop.
- **Part 3:** core memory functions and limits, the pressure interrupt and the 50% flush, the exact S(m, q) value, recall of a paged-out fact.
- **Part 4:** safe patch allowed, every malicious patch blocked, nothing executed, the provenance rules including the 0.75 boundary and replay, no false positives on real reflections.
- **Fixture:** the safe calculator and deterministic embeddings.

The full log is in `evidence/test_results.txt`.

## 7. Reproduction, limitations and sources

From Mission Eight, run `python run_all.py` and `python -m unittest -v test_ps08.py`. `python build_notebook.py` re-executes the notebook and `python build_doc.py` rebuilds this PDF. Package versions are in `evidence/environment-lock.txt`. The handout path `weeks/week-08/` launches the same modules.

**Limitations.**
- No language model is called. The planner blueprint, the solver template, the Reflexion actor (a bank of candidate patches) and the importance ratings are fixtures, so the results show how the control structures behave, not how a real LLM would plan or patch.
- Token counts use a word-and-punctuation counter, not a BPE tokenizer. The formulas are exact; the measured counts depend on the counter.
- The embedding is a hashed bag of words, so relevance is lexical overlap; paraphrased queries would need a learned embedding. The summary node is extractive (first sentences), not an LLM summary, and can drop detail stated later in a message.
- The reflection rules cover common Python exceptions and this task's assertion messages. Other failures get a generic constraint.
- The AST sandbox is a static deny-list. It is a first line of defence: the Evaluator also runs patches in a separate process, but without OS-level isolation (no container, seccomp or resource limits). The directive patterns are a phrase list; a paraphrased poisoning attack outside the list needs the trust score or a learned or consensus-based check such as A-MemGuard's.

**Tools.** Claude Code (Claude Opus 5.5) assisted with implementation, tests and report preparation. Station sign-offs are personal review actions and are left for each member.

## References

- Xu et al. (2023), [ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models](https://arxiv.org/abs/2305.18323).
- Yao et al. (2023), [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629).
- Shinn et al. (2023), [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366).
- Packer et al. (2023), [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560).
- Park et al. (2023), [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442).
- Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172).
- MemoryGraft (arXiv:2512.16962), OEP (arXiv:2605.18930) and A-MemGuard (arXiv:2510.02373), as cited in the handout.
- Course handout ps08.pdf.
