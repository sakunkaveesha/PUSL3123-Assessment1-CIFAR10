"""Execute the four exercise notebooks in order, in place, saving their outputs.

Usage:  python run_all.py            # use cached runs in outputs/runs when present
        python run_all.py --fresh    # delete cached runs/checkpoints first (full retrain, ~3-4 h on a 12-thread CPU)
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ["exercise_1_mlp.ipynb", "exercise_2_cnn.ipynb",
             "exercise_3_regularisation.ipynb", "exercise_4_width_depth.ipynb"]

if "--fresh" in sys.argv:
    for d in ("runs", "checkpoints"):
        shutil.rmtree(ROOT / "outputs" / d, ignore_errors=True)

for nb in NOTEBOOKS:
    print(f"==> executing notebooks/{nb}", flush=True)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                    "--inplace", "--ExecutePreprocessor.timeout=-1",
                    "--ExecutePreprocessor.kernel_name=python3", str(ROOT / "notebooks" / nb)],
                   check=True)
print("All notebooks executed. Results are in outputs/.")
