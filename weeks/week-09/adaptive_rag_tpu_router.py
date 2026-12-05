"""Handout-path launcher for the canonical Mission Nine implementation."""
from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[2]/'Mission Nine'
sys.path.insert(0,str(root))
runpy.run_path(str(root/'adaptive_rag_tpu_router.py'),run_name='__main__')
