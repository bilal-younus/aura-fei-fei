"""Handout-path launcher for the canonical Mission Ten implementation."""
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[2]/'Mission Ten'
sys.path.insert(0,str(root))
runpy.run_path(str(root/'semantic_entropy_estimator.py'),run_name='__main__')
