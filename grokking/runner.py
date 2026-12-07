"""Run training jobs in parallel, skipping any that are already done."""
from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

from grokking.store import Store
from grokking.train import Run, RunConfig, train


def is_complete(run_dir: Path) -> bool:
    return all((run_dir / name).exists() for name in ("config.json", "history.json", "snapshots.pt", "final.pt"))


def _train_one(job: tuple[dict, str]) -> str:
    import torch

    torch.set_num_threads(1)  # one core per run; parallelism comes from running several runs
    config, out_dir = job
    cfg = RunConfig.from_dict(config)
    train(cfg, out_dir)
    return cfg.name


def run_all(groups: dict[str, list[RunConfig]], runs_dir: str | Path, store: Store | None = None,
            workers: int = 2, quiet: bool = False) -> list[str]:
    """Train every run that does not have complete artifacts yet. Returns the names trained.

    A run is identified by its name and compared by config: if a directory
    exists with a different config, it is an error rather than a silent reuse.
    """
    runs_dir = Path(runs_dir)
    jobs: list[tuple[dict, str]] = []
    for configs in groups.values():
        for cfg in configs:
            out = runs_dir / cfg.name
            if is_complete(out):
                if Run.load(out).config.to_dict() != cfg.to_dict():
                    raise ValueError(f"{out} holds a run with a different config; delete it or rename the run")
                continue
            jobs.append((cfg.to_dict(), str(out)))

    trained: list[str] = []
    if jobs:
        if workers <= 1:
            results = map(_train_one, jobs)
        else:
            pool = mp.get_context("spawn").Pool(workers)
            results = pool.imap_unordered(_train_one, jobs)
        for name in results:
            trained.append(name)
            if not quiet:
                print(f"trained {name} ({len(trained)}/{len(jobs)})", flush=True)
        if workers > 1:
            pool.close()
            pool.join()

    if store is not None:
        for group, configs in groups.items():
            for cfg in configs:
                run = Run.load(runs_dir / cfg.name)
                store.put_run(cfg.name, group, cfg.to_dict(), run.summary, run.path)
    return trained
