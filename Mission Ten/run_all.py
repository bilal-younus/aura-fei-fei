"""Run the eight official harnesses, each station's demo, the reference audit and the integration; save every output to
evidence/. The optional real-model check is separate: python real_model_check.py"""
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

ROOT = Path(__file__).resolve().parent
STATIONS = ["telemetry_trace_architect", "dual_defense_injection_protocol", "semantic_entropy_estimator",
            "redteam_privilege_sentinel"]


def capture(fn) -> str:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        fn()
    return stream.getvalue()


def main() -> None:
    start = time.perf_counter()
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    sys.path.insert(0, str(ROOT))
    demos = {}

    def save(index: int, name: str, text: str) -> None:
        (evidence / f"{index:02d}_{name}_output.txt").write_text(text, encoding="utf-8")
        print(f"=== {name}.py\n{text}", flush=True)

    save(0, "void_environment", capture(importlib.import_module("void_environment").main))
    for k, name in enumerate(STATIONS, 1):
        text = f"$ python {name}.py   (both official verification harnesses, unchanged)\n"
        text += capture(lambda: runpy.run_path(str(ROOT / f"{name}.py"), run_name="__main__"))
        text += "\n$ extended demo\n"
        text += capture(lambda: demos.update({name: importlib.import_module(name).demo()}))
        save(k, name, text)
    save(5, "reference_audit", capture(importlib.import_module("reference_audit").main))
    save(6, "subsystem10_integration", capture(importlib.import_module("subsystem10_integration").main))
    tests = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_ps10.py"], cwd=ROOT, capture_output=True, text=True)
    (evidence / "test_results.txt").write_text(tests.stderr, encoding="utf-8")
    print(tests.stderr.strip().splitlines()[-3], tests.stderr.strip().splitlines()[-1])
    (evidence / "station_results.json").write_text(json.dumps(demos, indent=2, default=str) + "\n")
    lock = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (evidence / "environment-lock.txt").write_text(f"# python {sys.version.split()[0]} | {platform.platform()}\n" + lock)
    (evidence / "execution.json").write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(), elapsed_seconds=round(time.perf_counter() - start, 2),
        entropy=dict(k=8, portal_threshold_bits=0.85, repository_threshold_nats=0.85),
        breaker=dict(k_max=4, b_max=4096), firewall=dict(max_abs_delta_deg=5.0, max_session_delta_deg=15.0),
        detector=dict(many_shot=5, crescendo_high=0.65, crescendo_rise=0.40, single_turn=0.70)), indent=2) + "\n")
    if tests.returncode:
        raise SystemExit("unit tests failed")


if __name__ == "__main__":
    main()
