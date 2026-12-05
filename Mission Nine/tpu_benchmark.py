"""Hardware report for Part 5: probe torch_tpu / torch_xla / CUDA / CPU, run the four instructor harnesses and
time bfloat16 vs float32 ColBERT MaxSim on every backend found. Writes evidence/hardware_benchmark_<device>.json.

Locally this measures the CPU fallback. On Google Colab (Runtime -> Change runtime type -> TPU v5e-1) run
colab_tpu_check.ipynb, which installs torch_tpu if it can and then runs this script.
"""
import contextlib
import importlib.util
import io
import json
import platform
import runpy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
HARNESSES = ["adaptive_rag_tpu_router.py", "crag_selfrag_protocol.py", "torchtpu_hbm_indexer.py",
             "route_hijack_sentinel.py"]


def probe() -> dict:
    info = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__)
    for mod in ("torch_tpu", "torch_xla"):
        info[f"{mod}_installed"] = importlib.util.find_spec(mod) is not None
    info["torch_tpu_available"] = False
    if info["torch_tpu_installed"]:
        try:
            from adaptive_rag_tpu_router import torch_tpu_available
            info["torch_tpu_available"] = torch_tpu_available()
            import torch_tpu  # type: ignore
            info["torch_tpu_version"] = getattr(torch_tpu, "__version__", "unknown")
        except Exception as exc:  # report, do not crash the hardware probe
            info["torch_tpu_error"] = repr(exc)
    info["cuda_available"] = torch.cuda.is_available()
    return info


def devices(info: dict) -> list:
    out = []
    if info["torch_tpu_available"]:
        out.append(("tpu", torch.device("tpu")))
    if info["torch_xla_installed"] and not info["torch_tpu_available"]:
        try:
            import torch_xla.core.xla_model as xm  # type: ignore
            out.append(("xla", xm.xla_device()))
        except Exception as exc:
            info["torch_xla_error"] = repr(exc)
    if info["cuda_available"]:
        out.append(("cuda", torch.device("cuda")))
    out.append(("cpu", torch.device("cpu")))
    return out


def run_harnesses() -> dict:
    results = {}
    sys.path.insert(0, str(ROOT))
    for name in HARNESSES:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                runpy.run_path(str(ROOT / name), run_name="__main__")
            results[name] = dict(passed=True, output=buf.getvalue())
        except Exception as exc:
            results[name] = dict(passed=False, output=buf.getvalue(), error=repr(exc))
    return results


def main() -> dict:
    from adaptive_rag_tpu_router import get_hardware_telemetry
    from torchtpu_hbm_indexer import benchmark_maxsim

    info = probe()
    telemetry = get_hardware_telemetry().__dict__
    harness = run_harnesses()
    bench = {}
    found = devices(info)
    for label, dev in found:
        try:
            bench[label] = [benchmark_maxsim(dev, m=m, repeats=20) for m in (16, 64, 256)]
        except Exception as exc:
            bench[label] = dict(error=repr(exc))
        if label == "tpu":
            try:
                bench["tpu_compiled"] = [benchmark_maxsim(dev, m=m, repeats=20, compile_backend="tpu")
                                         for m in (16, 64, 256)]
            except Exception as exc:
                bench["tpu_compiled"] = dict(error=repr(exc))
    report = dict(probe=info, telemetry=telemetry, harness={k: v["passed"] for k, v in harness.items()},
                  harness_output={k: v["output"] for k, v in harness.items()}, maxsim=bench)
    primary = found[0][0]  # tpu, xla, cuda or cpu: the fastest backend found
    out = ROOT / "evidence" / f"hardware_benchmark_{primary}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Probe: {json.dumps(info)}")
    print(f"get_compute_device() -> {telemetry['device_type']} ({telemetry['device_name']}), compile backend "
          f"{telemetry['torch_compile_backend']}")
    for k, ok in report["harness"].items():
        print(f"  harness {k}: {'PASS' if ok else 'FAIL'}")
    for label, rows in bench.items():
        if isinstance(rows, dict):
            print(f"  MaxSim on {label}: {rows['error']}")
            continue
        for r in rows:
            print(f"  MaxSim on {label}: M={r['m']:<4} fp32 {r['float32_ms']:8.3f} ms | bf16 {r['bfloat16_ms']:8.3f} ms "
                  f"(x{r['speedup_bf16']}) | top-1 agree {r['top1_agree']}, top-10 overlap {r['top10_overlap']}/10")
    print(f"Wrote {out.relative_to(ROOT)}")
    return report


if __name__ == "__main__":
    main()
