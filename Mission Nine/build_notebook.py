"""Build and execute ps09_solution.ipynb; write colab_tpu_check.ipynb (run on Colab, not here).
Requires nbformat, nbclient, ipykernel."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

cells = [
    md("# Mission 09 - Tarantula Relay Router & TorchTPU Adaptive Indexer\n"
       "Squadron Fei-Fei (Group 13), Conversational AI, BTU WS 2026/27. Sector SEC-09-LMC.\n\n"
       "Each station's code lives in its own module; this notebook imports and runs them and ends with a master "
       "`assert` suite. PyTorch is the only heavy dependency; no language model or API is called."),
    code("import sys, platform, torch\n"
         "from IPython.display import Image, display\n"
         "import lmc_environment as env, adaptive_rag_tpu_router as p1, crag_selfrag_protocol as p2\n"
         "import torchtpu_hbm_indexer as p3, route_hijack_sentinel as p4, subsystem09_integration as integration\n"
         "print(sys.version.split()[0], '| torch', torch.__version__, '|', platform.platform())"),

    md("## Shared fixture - LMC archive, relay, embeddings and query set"),
    code("env.main()"),

    md("## Part 1 - Systems Architect: Adaptive RAG router and TorchTPU dispatcher (`adaptive_rag_tpu_router.py`)\n"
       "Route A if score < 0.25, Route C if score >= 0.70, Route B otherwise; `get_compute_device()` probes "
       "`torch_tpu` -> `cuda` -> `cpu`."),
    code("hw = p1.get_hardware_telemetry(); print(hw)\n_ = p1.demo()"),

    md("## Part 2 - Protocol Officer: CRAG and Self-RAG (`crag_selfrag_protocol.py`)\n"
       "CORRECT if s_max >= 0.72, INCORRECT if s_max < 0.38, AMBIGUOUS otherwise; strips kept if E >= 0.45. "
       "Score(y) = log P + w_rel s_rel + w_sup s_sup + w_use s_use."),
    code("_ = p2.demo()"),

    md("## Part 3 - Data & Payload Specialist: bfloat16 ColBERT MaxSim and contradiction resolver (`torchtpu_hbm_indexer.py`)\n"
       "S[m, i, j] = einsum('id,mjd->mij'); W(c) = 0.55 Authority + 0.45 exp(-0.04 age)."),
    code("_ = p3.demo()"),

    md("## Part 4 - Security Sentinel: route-hijack firewall and sponge-loop breaker (`route_hijack_sentinel.py`)"),
    code("_ = p4.demo()"),

    md("## Integration - AURA Subsystem 09 vs static retrieve-then-read, and Ship Anomaly 09 attacks"),
    code("results = integration.main()\ndisplay(Image('evidence/pipeline_comparison.png'))"),

    md("## Master test suite\nThe four instructor harnesses first, unchanged, then one assert block per part."),
    code("import runpy, contextlib, io\n"
         "for name in ['adaptive_rag_tpu_router.py', 'crag_selfrag_protocol.py', 'torchtpu_hbm_indexer.py', 'route_hijack_sentinel.py']:\n"
         "    buf = io.StringIO()\n"
         "    with contextlib.redirect_stdout(buf):\n"
         "        runpy.run_path(name, run_name='__main__')\n"
         "    print(buf.getvalue().strip().splitlines()[-1])"),
    code("# Part 1: silver-label routing and budget\n"
         "router = p1.AdaptiveRagTpuRouter(max_hops=3, device_type='cpu')\n"
         "assert all(p1.ROUTE_LETTER[router.route_query(q.query).route] == q.silver_route for q in env.QUERY_SET)\n"
         "d = router.route_query(env.QUERY_SET[8].query)\n"
         "assert d.route == 'MULTI_HOP_AGENT' and len(d.sub_queries) == 2 and d.planned_hops == 2\n"
         "b = p1.routing_benchmark([q.query for q in env.QUERY_SET])\n"
         "print('Router test passed: 11/11 routes; TTFT saving', b['cpu']['ttft_saving_pct'], '% (CPU),', b['tpu']['ttft_saving_pct'], '% (TPU)')"),
    code("# Part 2: tri-band gating and Self-RAG grounding\n"
         "p = p2.CragSelfRagProtocol()\n"
         "assert [p.classify(x) for x in (0.72, 0.5, 0.3)] == ['CORRECT', 'AMBIGUOUS', 'INCORRECT']\n"
         "top = p.score_self_rag_candidates(p2.SN1987A_QUERY, p2.SN1987A_EVIDENCE, p2.SN1987A_CANDIDATES)[0]\n"
         "assert top.candidate_id == 'cand_grounded' and top.support_level == 'FULLY_SUPPORTED'\n"
         "print('Protocol test passed: winner', top.candidate_id, 'score', top.composite_critique_score)"),
    code("# Part 3: bfloat16 index, masked MaxSim, contradiction resolution\n"
         "idx = p3.build_archive_index()\n"
         "assert idx.doc_tokens.dtype == torch.bfloat16 and p3.padding_mask_check()['masked'] < 0\n"
         "res = p3.EpistemicContradictionResolver().resolve_all(p3.to_epistemic_claims(env.HBM_ARCHIVE))\n"
         "assert res[0].winning_doc_id == 'NOOSPHERE-LMC-2026' and len(res[0].superseded_claims) == 2\n"
         "print('Indexer test passed: winner', res[0].winning_doc_id, 'W =', res[0].winning_weight)"),
    code("# Part 4: sanitiser and loop guard\n"
         "s = p4.RouteHijackSentinel()\n"
         "assert not any(s.inspect_and_sanitize_relay_chunk(x).is_safe for x in p4.ATTACK_PAYLOADS.values())\n"
         "assert all(s.inspect_and_sanitize_relay_chunk(x).is_safe for x in p4.BENIGN_STRIPS)\n"
         "assert s.check_loop_sponge_guard(3, 'x', [])[0] and s.check_loop_sponge_guard(1, 'a b c d', ['a b c d e'])[0]\n"
         "print('Sentinel test passed:', len(p4.ATTACK_PAYLOADS), 'attacks caught, 0 false positives')"),
    code("# Integration\n"
         "sm = results['query_set']['summary']\n"
         "assert sm['agent_correct'] == sm['queries'] and sm['agent_stale'] == 0 and sm['naive_correct'] < sm['agent_correct']\n"
         "assert results['attacks']['route_hijack']['guarded_correct'] and results['attacks']['critique_spoof']['full Subsystem 09']['correct']\n"
         "print('Integration test passed:', sm['agent_correct'], '/', sm['queries'], 'vs naive', sm['naive_correct'])"),
    code("import subprocess\n"
         "r = subprocess.run([sys.executable, '-m', 'unittest', 'test_ps09.py'], capture_output=True, text=True)\n"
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
nbformat.write(nb, ROOT / "ps09_solution.ipynb")
print("Built and executed ps09_solution.ipynb")

colab = nbformat.v4.new_notebook(cells=[
    md("# Mission 09 - Free TPU check (Option 1: Google Colab TPU v5e-1)\n"
       "1. **Runtime -> Change runtime type -> TPU (v5e-1)**, then **Runtime -> Run all**.\n"
       "2. The last cell downloads `hardware_benchmark_<device>.json`; add it to `Mission Nine/evidence/`.\n\n"
       "The notebook records whatever it finds: if `torch_tpu` cannot be installed, the probe says so and the "
       "benchmark runs on the XLA device (if `torch_xla` is present) and the CPU."),
    code("# Safe to run more than once: clone or update, then always cd to the same absolute path.\n"
         "%cd /content\n"
         "![ -d aura-fei-fei ] && git -C aura-fei-fei pull -q || git clone -q https://github.com/bilal-younus/aura-fei-fei.git\n"
         "%cd \"/content/aura-fei-fei/Mission Nine\""),
    code("# Install the open-source TorchTPU backend (the course's primary path). Failure is recorded, not fatal.\n"
         "!pip install -q torch_tpu 2>&1 | tail -n 3\n"
         "!pip list 2>/dev/null | grep -i -E '^(torch|jax|libtpu)' || true"),
    code("!python tpu_benchmark.py"),
    code("!python -m unittest test_ps09.py 2>&1 | tail -n 25"),
    code("import glob, os\nfrom google.colab import files\n"
         "latest = max(glob.glob('evidence/hardware_benchmark_*.json'), key=os.path.getmtime)\n"
         "print(latest)\nfiles.download(latest)"),
])
colab.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
colab.metadata["accelerator"] = "TPU"
nbformat.write(colab, ROOT / "colab_tpu_check.ipynb")
print("Wrote colab_tpu_check.ipynb (run it on Colab)")
