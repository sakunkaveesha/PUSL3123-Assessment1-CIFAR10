# Task 01 – CIFAR-10 Set Exercises (MLP, CNN, Regularisation, Width & Depth)

Reproducible PyTorch solution to Exercises 1–4. The experimental report is submitted separately as a PDF.
All numbers in the report and figures were produced by running the notebooks in this repository.
None of them were typed in by hand.

## Layout

```
Task01_CIFAR10/
├── src/                         shared, importable code (used by every notebook)
│   ├── config.py                seed, split size, batch size, epochs, LR: one source of truth
│   ├── data.py                  CIFAR-10 loading, stratified seeded 45k/5k split, normalisation,
│   │                            in-memory loader, vectorised data augmentation
│   ├── models.py                MLP (3 FC layers) and the configurable CNN (width x depth, optional dropout),
│   │                            parameter counter and per-layer parameter table
│   ├── train.py                 training / evaluation loops, experiment runner with result caching
│   ├── analysis.py              per-class accuracy, confusion matrix, summary rows
│   ├── plots.py                 matplotlib figure helpers
│   └── utils.py                 seeding, JSON/CSV exporters, environment info
├── notebooks/
│   ├── exercise_1_mlp.ipynb
│   ├── exercise_2_cnn.ipynb
│   ├── exercise_3_regularisation.ipynb
│   └── exercise_4_width_depth.ipynb
├── outputs/
│   ├── figures/                 every PNG used in the report
│   ├── tables/                  CSV/JSON metric tables (summaries, per-epoch histories, per-class accuracy)
│   ├── runs/                    full JSON record of each training run (config, history, summary, test predictions)
│   ├── checkpoints/             validation-selected weights of each run (.pt)
│   └── split_indices.json       the exact train/validation indices (seed 42)
├── train_remaining.py           trains every configuration outside Jupyter (resumable, time-boxed chunks)
├── run_all.py                   executes the four notebooks in order
├── requirements.txt
└── data/                        CIFAR-10 is downloaded here automatically by torchvision
```

## Reproduction

```bash
# 1. Environment (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# 2a. Recommended: train all 11 runs first (resumable; rerun after any interruption)
python train_remaining.py                 # or: python train_remaining.py --budget 540  (pause after ~9 min)

# 2b. Execute the four notebooks (they load the finished runs and replay the training logs)
python run_all.py
#   or open them interactively:  jupyter lab notebooks/

# Alternative: python run_all.py --fresh   (deletes cached runs; notebooks retrain everything themselves)
```

CIFAR-10 (~170 MB) is downloaded automatically into `data/` on first use.

* Run the notebooks **in order 1 → 4**. Each notebook is self-contained: if an earlier notebook has not been run, any
  shared configuration it needs (e.g. the MLP in Exercise 2, or the CNN baseline in Exercises 3 and 4) is trained on
  the spot.
* `run_experiment` caches every finished run under `outputs/runs/<name>_<config-hash>.json` with its checkpoint, so
  shared configurations are trained once. Without `--fresh`, `run_all.py` re-executes the notebooks from these cached
  runs in a few minutes, and all figures and tables are regenerated.
* Full training on a 12-thread CPU (no GPU) takes about 4–5 hours, dominated by the deeper and wider CNNs in Exercise 4.
  A CUDA GPU is used automatically if available.
* Every epoch writes a resumable checkpoint (`outputs/checkpoints/*.partial.pt`). An interrupted run continues from its
  last finished epoch and produces results identical to an uninterrupted run (verified).

## Experimental protocol (shared by all exercises)

| Item | Setting |
|---|---|
| Data | `torchvision.datasets.CIFAR10`: official 50,000 train / 10,000 test |
| Validation | stratified, seeded (42) split of the 50k training images: 45,000 train / 5,000 val (500 per class); indices saved to `outputs/split_indices.json` |
| Test set | evaluated **once per run**, after model selection. Never used for training, tuning or selection |
| Preprocessing | scale to [0,1], per-channel standardisation with statistics from the 45k training subset only |
| Loss / optimiser | cross-entropy; Adam, lr 1e-3, no weight decay, batch 128 |
| Epochs | 30 for every run |
| Model selection | weights from the epoch with the highest validation accuracy |
| Seeds | Python, NumPy and PyTorch seeded (42); deterministic algorithms enabled; verified bit-identical reruns on CPU |
| Augmentation (Ex. 3 only) | random horizontal flip (p=0.5), translation ±4 px, rotation ±10°, reflection fill. Training batches only |

## Notes

* Trainable layer = a layer with learnable weights (`Conv2d` / `Linear`). The MLP has 3 linear layers. The baseline
  CNN has 2 convolutional layers and 1 linear layer.
* Training accuracy is always reported on the **clean** (un-augmented) training images, in eval mode, so the
  train–test generalisation gap is comparable across all runs.
* Data are held in memory and batches are augmented by a vectorised affine warp (`src/data.py:BatchAugment`). This uses
  the same flip/shift/rotate transform family as `torchvision.transforms`, but it is much faster on CPU.

## Runs produced (11 trained runs; W2 and D1 are the same network and share one run)

| Exercise | Run | Val. acc. | Test acc. |
|---|---|---:|---:|
| 1 | MLP 3072-512-256-10 | 52.9% | 52.6% |
| 2 | CNN 32/64, 2 conv + FC (baseline) | 71.7% | 70.7% |
| 3 | + dropout 0.5 | 76.4% | 75.4% |
| 3 | + augmentation | 77.2% | 76.9% |
| 3 | dropout + augmentation (supplementary) | 76.4% | 75.1% |
| 3 | baseline, seeds 1 and 2 (supplementary) | 73.0% / 72.3% | 71.9% / 70.4% |
| 4 | W1 16/32 · W3 64/128 (2 conv) | 69.4% · 72.5% | 68.5% · 72.0% |
| 4 | D2 4 conv · D3 6 conv (32/64) | 76.2% · 76.5% | 76.1% · 75.6% |

