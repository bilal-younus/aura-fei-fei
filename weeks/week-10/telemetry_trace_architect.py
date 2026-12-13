"""Handout-path launcher for the canonical Mission Ten implementation."""
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[2]/'Mission Ten'
sys.path.insert(0,str(root))
runpy.run_path(str(root/'telemetry_trace_architect.py'),run_name='__main__')
