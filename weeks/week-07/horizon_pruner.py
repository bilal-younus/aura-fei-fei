"""Handout-path launcher for the canonical Mission Seven implementation."""
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[2]/'Mission Seven'
sys.path.insert(0,str(root))
runpy.run_path(str(root/'horizon_pruner.py'),run_name='__main__')
