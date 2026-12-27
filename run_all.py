"""Run all five phases in order, then score the example patient."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [["-m", f"scripts.run_phase{i}"] for i in range(1, 6)] + [["predict.py", "examples/patient.json"]]

for step in STEPS:
    print(f"\n===== {' '.join(step)} =====", flush=True)
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
