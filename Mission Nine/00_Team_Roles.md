# Squadron Fei-Fei - Mission 09

| Member | Role | Responsibility |
|---|---|---|
| Bilal Younus | Systems Architect (Lead Engineer) | `adaptive_rag_tpu_router.py`: `get_compute_device()` probe, complexity score and Routes A/B/C, query decomposition, TTFT/token budget, integration |
| Danish Hafeez | Communications & Protocol Officer | `crag_selfrag_protocol.py`: CRAG tri-band evaluator (0.72 / 0.38), Decompose-then-Recompose strips (0.45), LMC relay rewrite, Self-RAG critique scorer |
| Anas Arshad | Data & Payload Specialist | `torchtpu_hbm_indexer.py`: bfloat16 dense + ColBERT MaxSim with padding masks, CPU/TPU benchmark, epistemic contradiction resolver |
| Shahzaib Ahmed | Security & Ethics Sentinel | `route_hijack_sentinel.py`: strip sanitiser, critique-spoof defence, H_max = 3 hop ceiling, Jaccard sponge-loop breaker (J >= 0.80) |
