"""Training / evaluation loops and the experiment runner shared by all exercises.

Protocol (identical for every run)
----------------------------------
* Loss: cross-entropy on raw logits. Optimiser: Adam (lr 1e-3, no weight decay),
  batch size 128, fixed epoch budget (``config.EPOCHS``).
* After every epoch the model is evaluated on the validation set; the weights
  from the epoch with the highest validation accuracy are kept (model
  selection uses validation data only).
* Only after training finishes is the selected model evaluated, once, on the
  clean training set, the validation set and the held-out test set.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config
from .data import CIFAR10Splits, make_loaders
from .models import count_parameters, count_trainable_layers
from .utils import out_path, set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _uses_conv(model: nn.Module) -> bool:
    return any(isinstance(m, nn.Conv2d) for m in model.modules())


def _to_device(model, xb, yb):
    """Move a batch to the device; CNNs use channels-last layout (faster oneDNN
    convolutions on CPU, numerically equivalent)."""
    xb = xb.to(DEVICE)
    if getattr(model, "_channels_last", False):
        xb = xb.contiguous(memory_format=torch.channels_last)
    return xb, yb.to(DEVICE)


def prepare_model(model: nn.Module) -> nn.Module:
    model = model.to(DEVICE)
    if _uses_conv(model):
        model = model.to(memory_format=torch.channels_last)
        model._channels_last = True
    return model


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion=None, return_preds: bool = False):
    criterion = criterion or nn.CrossEntropyLoss()
    model.eval()
    tot_loss, correct, n, preds = 0.0, 0, 0, []
    for xb, yb in loader:
        xb, yb = _to_device(model, xb, yb)
        logits = model(xb)
        tot_loss += criterion(logits, yb).item() * len(yb)
        p = logits.argmax(1)
        correct += (p == yb).sum().item()
        n += len(yb)
        if return_preds:
            preds.append(p.cpu())
    out = {"loss": tot_loss / n, "acc": correct / n}
    if return_preds:
        out["preds"] = torch.cat(preds).numpy()
    return out


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = _to_device(model, xb, yb)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        n += len(yb)
    return {"loss": tot_loss / n, "acc": correct / n}


class TimeBudgetExceeded(RuntimeError):
    """Raised when a run is paused (state saved) because its time budget ran out."""


def _epoch_line(name: str, row: dict, epochs: int) -> str:
    extra = f" | clean-train acc {row['clean_train_acc']:.4f}" if "clean_train_acc" in row else ""
    return (f"[{name}] ep {row['epoch']:02d}/{epochs} | train loss {row['train_loss']:.4f} "
            f"acc {row['train_acc']:.4f} | val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f}"
            f"{extra} | {row['epoch_time_s']:.1f}s")


def _final_line(name: str, s: dict) -> str:
    return (f"[{name}] selected epoch {s['best_epoch']}: train {s['train_acc']:.4f} | "
            f"val {s['val_acc']:.4f} | test {s['test_acc']:.4f} | "
            f"params {s['params']:,} | {s['train_time_s']/60:.1f} min")


def _print_log(name: str, history: list, summary: dict) -> None:
    for row in history:
        print(_epoch_line(name, row, summary["epochs"]))
    print(_final_line(name, summary))


def _cache_key(name: str, cfg: dict) -> str:
    h = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    return f"{name}_{h}"


def run_experiment(name: str, model_fn, splits: CIFAR10Splits, *, augment: bool = False,
                   epochs: int = config.EPOCHS, lr: float = config.LR,
                   weight_decay: float = config.WEIGHT_DECAY, seed: int = config.SEED,
                   model_cfg: dict | None = None, track_clean_train: bool = True,
                   use_cache: bool = True, verbose: bool = True,
                   time_budget_s: float | None = None) -> dict:
    """Train ``model_fn()`` under the shared protocol and return a result dict.

    Results are written to ``outputs/runs/<name>_<hash>.json`` (hash of the full
    configuration). If an identical configuration has already been trained and
    ``use_cache`` is True the stored result is returned instead of retraining;
    since every run is seeded the numbers would be identical anyway. Set
    ``use_cache=False`` to force a fresh run.

    After every epoch the full training state is written to
    ``outputs/checkpoints/<key>.partial.pt``; an interrupted run resumes from it
    exactly (same RNG streams), so results are identical to an uninterrupted run.
    ``time_budget_s`` pauses the run cleanly (TimeBudgetExceeded) once exceeded.

    ``track_clean_train`` additionally evaluates the model on the clean
    (un-augmented) training set every epoch so that the generalisation gap can
    be plotted over time.
    """
    cfg = {"name": name, "model_cfg": model_cfg or {}, "augment": augment, "epochs": epochs,
           "lr": lr, "weight_decay": weight_decay, "seed": seed,
           "batch_size": config.BATCH_SIZE, "val_size": config.VAL_SIZE,
           "track_clean_train": track_clean_train}
    key = _cache_key(name, cfg)
    cache_file = out_path("runs", f"{key}.json")
    ckpt_file = out_path("checkpoints", f"{key}.pt")
    if use_cache and cache_file.exists() and ckpt_file.exists():
        with open(cache_file) as f:
            res = json.load(f)
        if verbose:
            print(f"[{name}] cached run found ({cache_file.name}); replaying its recorded training log:")
            _print_log(name, res["history"], res["summary"])
        return res

    call_start = time.time()
    set_seed(seed)                       # same initialisation stream for every run
    model = prepare_model(model_fn())
    train_dl, train_eval_dl, val_dl, test_dl = make_loaders(splits, augment=augment, seed=seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history, best_acc, best_state, best_epoch, start = [], -1.0, None, 0, 1
    partial_file = out_path("checkpoints", f"{key}.partial.pt")
    if partial_file.exists():
        # Resume an interrupted run exactly: model, optimiser, RNG streams and history.
        st = torch.load(partial_file, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); optimizer.load_state_dict(st["optimizer"])
        train_dl.gen.set_state(st["loader_rng"]); torch.set_rng_state(st["torch_rng"])
        history, best_acc, best_state, best_epoch = (st["history"], st["best_acc"],
                                                     st["best_state"], st["best_epoch"])
        start = len(history) + 1
        if verbose:
            print(f"[{name}] resuming interrupted run from epoch {start}; epochs so far:")
            for row in history:
                print(_epoch_line(name, row, epochs))
    t0 = time.time() - sum(h["epoch_time_s"] for h in history)
    for epoch in range(start, epochs + 1):
        te = time.time()
        tr = train_one_epoch(model, train_dl, optimizer, criterion)
        va = evaluate(model, val_dl, criterion)
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"],
               "val_loss": va["loss"], "val_acc": va["acc"]}
        if track_clean_train:
            ce = evaluate(model, train_eval_dl, criterion)
            row.update(clean_train_loss=ce["loss"], clean_train_acc=ce["acc"])
        row["epoch_time_s"] = time.time() - te
        history.append(row)
        if va["acc"] > best_acc:
            best_acc, best_epoch = va["acc"], epoch
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(_epoch_line(name, row, epochs))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "loader_rng": train_dl.gen.get_state(), "torch_rng": torch.get_rng_state(),
                    "history": history, "best_acc": best_acc, "best_state": best_state,
                    "best_epoch": best_epoch}, partial_file)
        if time_budget_s is not None and time.time() - call_start > time_budget_s and epoch < epochs:
            raise TimeBudgetExceeded(f"[{name}] paused after epoch {epoch}/{epochs}; rerun to resume")
    train_time = time.time() - t0
    partial_file.unlink(missing_ok=True)

    # ---- final evaluation of the validation-selected model -----------------
    model.load_state_dict(best_state)
    torch.save(best_state, ckpt_file)
    tr_e = evaluate(model, train_eval_dl, criterion)
    va_e = evaluate(model, val_dl, criterion)
    te_e = evaluate(model, test_dl, criterion, return_preds=True)   # test used once, here
    last = history[-1]
    summary = {
        "name": name, "best_epoch": best_epoch, "epochs": epochs,
        "params": count_parameters(model), "trainable_layers": count_trainable_layers(model),
        "train_acc": tr_e["acc"], "train_loss": tr_e["loss"],
        "val_acc": va_e["acc"], "val_loss": va_e["loss"],
        "test_acc": te_e["acc"], "test_loss": te_e["loss"],
        "gap_train_test": tr_e["acc"] - te_e["acc"],
        "gap_train_val": tr_e["acc"] - va_e["acc"],
        "final_epoch_train_loss": last["train_loss"], "final_epoch_val_loss": last["val_loss"],
        "final_epoch_val_acc": last["val_acc"],
        "min_val_loss": min(h["val_loss"] for h in history),
        "min_val_loss_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
        "train_time_s": train_time,
    }
    res = {"config": cfg, "summary": summary, "history": history,
           "test_preds": te_e["preds"].tolist(), "cache_key": key}
    with open(cache_file, "w") as f:
        json.dump(res, f)
    if verbose:
        print(_final_line(name, summary))
    return res


def load_model(res: dict, model_fn) -> nn.Module:
    """Rebuild a model and load the checkpoint saved by ``run_experiment``."""
    model = model_fn()
    model.load_state_dict(torch.load(out_path("checkpoints", f"{res['cache_key']}.pt"),
                                     map_location="cpu"))
    return prepare_model(model).eval()


def history_frame(res: dict) -> pd.DataFrame:
    return pd.DataFrame(res["history"])
