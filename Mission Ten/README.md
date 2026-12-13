# Mission Ten - Intergalactic Void Defense: Semantic Entropy, Dual-LLM Spotlighting & OpenTelemetry Tracing

Squadron Fei-Fei (Group 13), Conversational AI, BTU WS 2026/27.

Repository: https://github.com/bilal-younus/aura-fei-fei

## Run
Python 3.11+. The four station modules, the integration and the tests use only the standard library; matplotlib draws the plot. No API key or language model is needed.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_all.py
python -m unittest -v test_ps10.py
```

Each part also runs on its own and executes both official verification harnesses, unchanged:

```bash
python telemetry_trace_architect.py        # Part 1 - Systems Architect: OpenTelemetry GenAI tracer and circuit breaker
python dual_defense_injection_protocol.py  # Part 2 - Protocol Officer: spotlighting, HMAC canary, Dual-LLM / CaMeL
python semantic_entropy_estimator.py       # Part 3 - Data & Payload: semantic entropy with bidirectional entailment
python redteam_privilege_sentinel.py       # Part 4 - Security Sentinel: multi-turn threats and tool firewall
python reference_audit.py                  # the published reference code and ours on the same 23 edge cases
python subsystem10_integration.py          # Integration: 28 attacks, 12 benign requests, 10 questions, 4 configurations
```

Optional check with real models (Qwen2.5-1.5B-Instruct and a DeBERTa NLI model, about 4 GB, roughly 40 minutes on a laptop CPU; `--rescore` evaluates the saved replies again without generating):

```bash
python -m pip install -r requirements-models.txt
python real_model_check.py
```

`ps10_solution.ipynb` integrates all parts with executed outputs and ends with a master `assert` suite (`python build_notebook.py` rebuilds it). `mission-10-doc.md` is the report source; `python build_doc.py` converts it to `mission-10-doc.pdf`. `evidence/` contains the script outputs, `integration_results.json`, `reference_audit.json`, `real_model_results.json` (every generation), the exported spans in `otel_spans.jsonl` with secrets redacted, the plot, the test log and `environment-lock.txt`.

## Files and the two briefs
There are two official versions of this mission: the course portal (`ps10.md`) and the instructor repository (`mission-10/`, same text as `ps10.pdf`). They use the same four file names but different classes, thresholds and units. Each of our files implements both:

| File | Portal | Instructor repository |
|---|---|---|
| `telemetry_trace_architect.py` | `AgentSpan`, `AgentTraceCollector` | `OpenTelemetryGenAITracer` |
| `dual_defense_injection_protocol.py` | `SpotlightingSanitizer`, `CanaryTokenManager`, `DualLLMExecutionContract` | `DualDefenseInjectionProtocol` |
| `semantic_entropy_estimator.py` | `compute_semantic_entropy` (bits, abstain if SE > 0.85) | `SemanticEntropyEstimator` (nats, abstain if SE >= 0.85) |
| `redteam_privilege_sentinel.py` | `MultiTurnThreatDetector`, `LeastPrivilegeToolFirewall` | `RedTeamPrivilegeSentinel` |

The portal publishes a complete reference implementation. `official_reference/` keeps the official files unmodified, so `reference_audit.py` can show what we changed and why.

`void_environment.py` is our own test fixture (questions with sampled answers, buoy packets, attacks, benign requests), not course data. `weeks/week-10/` provides launchers for the handout path.
