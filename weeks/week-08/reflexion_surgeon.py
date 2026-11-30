"""Handout-path launcher for the canonical Mission Eight implementation."""
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[2]/'Mission Eight'
sys.path.insert(0,str(root))
runpy.run_path(str(root/'reflexion_surgeon.py'),run_name='__main__')
