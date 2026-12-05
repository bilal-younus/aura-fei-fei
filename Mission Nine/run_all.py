"""Run the four instructor harnesses, each station's extended demo, the integration and the hardware benchmark;
save every output to evidence/."""
import contextlib
import importlib
import io
import json
import platform
import runpy
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
STATIONS = ["lmc_environment", "adaptive_rag_tpu_router", "crag_selfrag_protocol", "torchtpu_hbm_indexer",
            "route_hijack_sentinel"]


def capture(fn) -> str:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        fn()
    return stream.getvalue()


def main():
    start = time.perf_counter()
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT))
    demos = {}
    for k, name in enumerate(STATIONS):
        text = ""
        if name != "lmc_environment":
            text += f"$ python {name}.py   (instructor verification harness)\n"
            text += capture(lambda: runpy.run_path(str(ROOT / f"{name}.py"), run_name="__main__"))
            text += "\n$ extended demo\n"
            module = importlib.import_module(name)
            box = {}
            text += capture(lambda: box.update(result=module.demo()))
            demos[name] = box["result"]
        else:
            text += capture(importlib.import_module(name).main)
        (evidence / f"{k:02d}_{name}_output.txt").write_text(text, encoding="utf-8")
        print(f"=== {name}.py\n{text}", flush=True)
    text = capture(importlib.import_module("subsystem09_integration").main)
    (evidence / "05_subsystem09_integration_output.txt").write_text(text, encoding="utf-8")
    print(f"=== subsystem09_integration.py\n{text}", flush=True)
    text = capture(importlib.import_module("tpu_benchmark").main)
    (evidence / "06_tpu_benchmark_output.txt").write_text(text, encoding="utf-8")
    print(f"=== tpu_benchmark.py\n{text}", flush=True)
    (evidence / "station_results.json").write_text(json.dumps(demos, indent=2, default=str) + "\n")
    lock = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (evidence / "environment-lock.txt").write_text(f"# python {sys.version.split()[0]} | {platform.platform()}\n" + lock)
    (evidence / "execution.json").write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), torch=torch.__version__,
        elapsed_seconds=round(time.perf_counter() - start, 2),
        crag=dict(theta_high=0.72, theta_low=0.38, tau_strip=0.45),
        router=dict(tau_param=0.25, tau_agent=0.70, max_hops=3),
        self_rag=dict(w_rel=1.0, w_sup=2.0, w_use=0.5, logp_per_token=-0.02),
        resolver=dict(alpha=0.55, decay_lambda=0.04, current_year=2026),
        sentinel=dict(h_max=3, tau_loop=0.80), embed_dim=64, top_k=3), indent=2) + "\n")


if __name__ == "__main__":
    main()
