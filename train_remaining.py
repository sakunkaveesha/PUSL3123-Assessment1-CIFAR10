"""Train every configuration used by the notebooks outside Jupyter (robust, resumable).

Each finished run is cached in outputs/runs/ with exactly the same name/config the
notebooks use, so the notebooks afterwards load these results (and replay the
training logs) instead of retraining. Already-finished runs are skipped.
Interrupted runs resume from their last completed epoch.

Usage: python train_remaining.py                # run everything to completion
       python train_remaining.py --budget 540   # stop cleanly after ~540 s (rerun to continue)
"""
import sys
import time

from src.data import load_cifar10
from src.models import CNN, MLP
from src import train
from src.train import TimeBudgetExceeded

T0 = time.time()
BUDGET = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else None


def run_experiment(*args, **kw):
    """run_experiment with the remaining share of this call's time budget."""
    if BUDGET is not None:
        kw["time_budget_s"] = BUDGET - (time.time() - T0)
    return train.run_experiment(*args, verbose=VERBOSE, **kw)


VERBOSE = "--quiet" not in sys.argv
from src.utils import set_seed

set_seed()
splits = load_cifar10()
cnn_cfg = lambda w, d, p=0.0: {"type": "CNN", "width": w, "convs_per_stage": d, "dropout": p}

try:
    # Exercises 1-2
    run_experiment("mlp", lambda: MLP(hidden=(512, 256)), splits, model_cfg={"type": "MLP", "hidden": [512, 256]})
    run_experiment("cnn_w32_d1", lambda: CNN(32, 1), splits, model_cfg=cnn_cfg(32, 1))
    # Exercise 3 (required)
    run_experiment("cnn_w32_d1_dropout0.5", lambda: CNN(32, 1, dropout=0.5), splits, model_cfg=cnn_cfg(32, 1, 0.5))
    run_experiment("cnn_w32_d1_aug", lambda: CNN(32, 1), splits, model_cfg=cnn_cfg(32, 1), augment=True)
    # Exercise 4 (W2 = D1 = cnn_w32_d1)
    for w, d in [(16, 1), (64, 1), (32, 2), (32, 3)]:
        run_experiment(f"cnn_w{w}_d{d}", lambda w=w, d=d: CNN(w, d), splits, model_cfg=cnn_cfg(w, d))
    # Exercise 3 (supplementary)
    run_experiment("cnn_w32_d1_dropout0.5_aug", lambda: CNN(32, 1, dropout=0.5), splits,
                   model_cfg=cnn_cfg(32, 1, 0.5), augment=True)
    for s in (1, 2):
        run_experiment("cnn_w32_d1", lambda: CNN(32, 1), splits, model_cfg=cnn_cfg(32, 1), seed=s)
except TimeBudgetExceeded as e:
    print("PAUSED:", e)
    sys.exit(0)
print("ALL RUNS DONE")
