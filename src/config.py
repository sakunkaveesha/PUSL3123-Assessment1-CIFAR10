"""Single source of truth for experimental settings shared by every exercise.

Keeping these values in one place guarantees that the MLP, CNN, regularisation
and width/depth experiments are trained under identical conditions, so any
difference in results is attributable to the architecture or the intervention
being studied rather than to a change in the training recipe.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

SEED = 42                # global seed for Python / NumPy / PyTorch
VAL_SIZE = 5_000         # images held out of the 50k official training split
BATCH_SIZE = 128
EPOCHS = 30              # identical epoch budget for every run
LR = 1e-3                # Adam learning rate
WEIGHT_DECAY = 0.0       # no implicit regularisation in the baselines
NUM_THREADS = 12         # CPU threads used by PyTorch

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")

# Per-channel statistics computed on the 45k training subset (see data.py);
# they are recomputed at load time and only listed here for documentation.
