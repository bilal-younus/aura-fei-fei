"""Run the shared fixture, the four station modules and the integration benchmark; save outputs to evidence/."""
import contextlib
import importlib
import io
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = ["sgr_environment", "tot_solver", "mcts_protocol", "prm_evaluator", "horizon_pruner",
           "system2_search_benchmark"]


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
    import horizon_pruner
    with contextlib.redirect_stdout(io.StringIO()):
        horizon_pruner.run_demo(evidence / "horizon_alerts.jsonl")
    (evidence / "execution.json").write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), elapsed_seconds=round(time.perf_counter() - start, 2),
        puzzle_seed=707, puzzles=100, verifier_budget=100, prm_flip_rates=[0.0, 0.1, 0.2], c_puct=1.5,
        beam_width=3, prune_threshold=0.3, tau_horizon=0.35, hacking_penalty_factor=0.25), indent=2) + "\n")


if __name__ == "__main__":
    main()
