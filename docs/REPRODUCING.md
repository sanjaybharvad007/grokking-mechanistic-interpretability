# Reproducing and extending

## Timings

Measured on two CPU cores, no GPU, PyTorch 2.x, one thread per process and two processes.

| Stage | Command | Time |
|---|---|---:|
| Train 16 runs | `python -m grokking train` | about 40 minutes wall, 79 CPU-minutes |
| Ten experiments | `python -m grokking analyze` | 72 s (56 s of it the autoencoder) |
| Report | `python -m grokking report` | about 10 s |
| Python tests | `python -m pytest -q` | about 1 minute |

Per-run training time ranged from 141 s (weight decay 3, stops early) to 676 s (weight decay 0.1, runs all 6,000 steps). Times were measured while other processes shared the machine and are upper bounds.

## Disk

`runs/` is 681 MB, almost all of it the 60 snapshots per run. It is not committed. `results/` is 1.7 MB and is.

## Determinism

- Data split, initialisation and bootstrap resampling are seeded.
- Training and analysis use a single thread, which makes them repeatable on one machine.
- Across machines, PyTorch versions or BLAS builds, low-order bits differ. Training before the transition is chaotic enough that this can move the generalisation step by tens or hundreds of steps and can change which frequencies are selected.

What should hold on any machine: memorisation near step 125; generalisation several times later; a sparse embedding spectrum with four to six key frequencies; a clock formula explaining over 90% of logit variance; chance accuracy when the key frequencies are removed.

`scripts/inspect_model.py` checks the committed weights against the committed numbers and involves no training, so it should pass everywhere.

## Adding a run

Edit `grokking/registry.py`. A sweep is a list of runs that differ from the baseline in one field:

```python
"mlp_width": [_run(f"mlp{w}", model={"d_mlp": w}) for w in (128, 256, 1024)],
```

`python -m grokking train --only mlp_width` trains them. A test (`test_registry_varies_one_thing_per_sweep`) fails if a sweep changes more than one setting.

If you change a run's configuration after it has been trained, the runner stops with an error naming the run. Delete its directory under `runs/` to retrain.

## Adding an experiment

1. Write a function `(store, runs_dir) -> None` in `grokking/experiments/` that loads runs and calls `store.put(experiment, run, key, value)`.
2. Register it in `EXPERIMENTS` in `grokking/experiments/__init__.py`.
3. If it needs a figure, add a function to `grokking/report/figures.py` that reads from the store, and append it to `FIGURES`.

`python -m grokking analyze --only <name>` runs it alone.

## Analysing your own model

Any module that subclasses `HookedModule` and has a `W_E` parameter with one row per token works with the spectrum, neuron and intervention functions. `activation_grid(model, view, hook_name)` and `logit_grid(model, view)` are the two entry points the rest of the analysis is built on.
