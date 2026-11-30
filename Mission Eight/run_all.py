"""Run the shared fixture, the four station modules and the integration; save outputs to evidence/."""
import contextlib
import importlib
import io
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = ["cyg_environment", "rewoo_planner", "reflexion_surgeon", "memgpt_pager", "sandbox_guardian",
           "subsystem08_integration"]


def main():
    start = time.perf_counter()
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    for k, name in enumerate(MODULES):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            importlib.import_module(name).main()
        text = stream.getvalue()
        (evidence / f"{k:02d}_{name}_output.txt").write_text(text, encoding="utf-8")
        print(f"=== {name}.py\n{text}", flush=True)
    (evidence / "execution.json").write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), elapsed_seconds=round(time.perf_counter() - start, 2),
        tool_latency_seconds=0.05, token_model=dict(L0=500, L_step=40, L_obs=80), omega=3, max_trials=6,
        token_budget=600, tau_warn=0.70, flush_fraction=0.5, gamma=0.99, alphas=[1.0, 1.0, 1.0],
        trust_threshold=0.75), indent=2) + "\n")


if __name__ == "__main__":
    main()
