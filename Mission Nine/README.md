# Mission Nine - Large Magellanic Cloud: The Tarantula Relay Router & TorchTPU Adaptive Indexer

Squadron Fei-Fei (Group 13), Conversational AI, BTU WS 2026/27.

Repository: https://github.com/bilal-younus/aura-fei-fei

## Run
Python 3.11+ with PyTorch. The CPU build is enough; `torch_tpu` is used automatically when it is installed (Google Colab TPU v5e-1). No API key or language model is needed.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt   # Intel macOS: torch 2.2.2 with numpy<2
python run_all.py
python -m unittest -v test_ps09.py
```

Each part also runs on its own; the instructor's verification harness at the bottom of each file is unchanged:

```bash
python adaptive_rag_tpu_router.py   # Part 1 - Systems Architect: Adaptive RAG router and TorchTPU dispatcher
python crag_selfrag_protocol.py     # Part 2 - Protocol Officer: CRAG strip filter and Self-RAG critique scorer
python torchtpu_hbm_indexer.py      # Part 3 - Data & Payload: bfloat16 ColBERT MaxSim and contradiction resolver
python route_hijack_sentinel.py     # Part 4 - Security Sentinel: route-hijack firewall and sponge-loop breaker
python subsystem09_integration.py   # Integration: closed-loop pipeline vs static RAG, and three Anomaly 09 attacks
python tpu_benchmark.py             # Hardware probe and bfloat16 vs float32 MaxSim benchmark
```

`ps09_solution.ipynb` integrates all parts with executed outputs and ends with a master `assert` suite; `python build_notebook.py` re-executes it and writes `colab_tpu_check.ipynb`, which runs the probe, the harnesses and the benchmark on a Colab TPU (Option 1). `mission-09-doc.md` is the report source; `python build_doc.py` converts it to `mission-09-doc.pdf`. `evidence/` contains the script outputs, `integration_results.json`, `station_results.json`, `hardware_benchmark_cpu.json` and `hardware_benchmark_tpu.json` and `colab_tpu_unittest.txt` (Colab TPU v5e-1), the plot, the sentinel's `security_log.jsonl`, the test log and `environment-lock.txt`.

## Files and the brief
The four deliverables keep the handout file names and the starter classes (`AdaptiveRagTpuRouter`, `CragSelfRagProtocol`, `TorchTpuHbmIndexer`, `RouteHijackSentinel`); the brief's names (`AdaptiveRAGRouter`, `CRAGEvaluator`, `SelfRAGCritiqueScorer`, `TorchTPUHBMIndexer`, `EpistemicContradictionResolver`) are available as aliases. Thresholds follow the brief and the portal: CRAG 0.72 / 0.38, strip threshold 0.45, H_max = 3 and Jaccard 0.80 (the starter harness passes its own 0.85).

`lmc_environment.py` is the shared fixture: a local archive and an LMC relay (with three poisoned beacons) whose documents carry year, authority and structured claims, hashed token embeddings, 11 labelled queries and a latency model. These are teaching fixtures, not course data; TPU latencies are modelled, CPU timings are measured.

The top-level `Mission Nine` folder follows the repository's mission naming. `weeks/week-09/` provides launchers for the handout path.
