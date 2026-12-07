"""Full-batch training with the bookkeeping needed to study grokking.

Grokking happens over thousands of steps and looks like nothing is going on
for most of them, so the trainer records metrics densely and saves weight
snapshots on a roughly logarithmic schedule: many early, fewer later.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from grokking.model import ModelConfig, Transformer
from grokking.tasks import Dataset, TaskConfig, make_dataset


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 6000
    lr: float = 1e-3
    weight_decay: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.98
    eval_every: int = 25
    n_snapshots: int = 60           # weight snapshots, spread log-uniformly over training
    stop_after_grok: int = 1500     # keep training this many epochs after generalising (0 = never stop early)
    grok_threshold: float = 0.99    # test accuracy that counts as "generalised"


@dataclass
class RunConfig:
    """Everything needed to reproduce one training run."""

    name: str
    task: TaskConfig = field(default_factory=TaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return {"name": self.name, "task": asdict(self.task), "model": asdict(self.model), "train": asdict(self.train)}

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return cls(d["name"], TaskConfig(**d["task"]), ModelConfig(**d["model"]), TrainConfig(**d["train"]))


def loss_and_accuracy(model: Transformer, inputs: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, float]:
    logits = model(inputs)
    # float64: a memorised training set drives the loss below float32 resolution,
    # at which point gradients become noise ("slingshots")
    loss = F.cross_entropy(logits.double(), labels)
    return loss, float((logits.argmax(-1) == labels).float().mean())


def snapshot_epochs(epochs: int, n: int) -> list[int]:
    """About ``n`` distinct epochs from 0 to ``epochs``, denser near the start."""
    if n <= 1:
        return [epochs]
    points = {0, epochs}
    for i in range(n):
        points.add(int(round(epochs ** (i / (n - 1)))))
    return sorted(points)


def first_sustained(epochs: list[int], values: list[float], threshold: float, patience: int = 3) -> int | None:
    """First epoch from which ``values`` stays at or above ``threshold`` for ``patience`` evaluations."""
    for i in range(len(values) - patience + 1):
        if all(v >= threshold for v in values[i:i + patience]):
            return epochs[i]
    return None


def train(cfg: RunConfig, out_dir: str | Path | None = None, quiet: bool = True) -> dict:
    """Train one model. Returns the history; writes artifacts to ``out_dir`` if given.

    Artifacts: ``config.json``, ``history.json``, ``snapshots.pt`` (a list of
    ``(epoch, state_dict)``) and ``final.pt``.
    """
    if cfg.model.p != cfg.task.p:
        raise ValueError("model.p and task.p must match")
    torch.manual_seed(cfg.model.seed)
    data: Dataset = make_dataset(cfg.task)
    train_x, train_y = data.train()
    test_x, test_y = data.test()
    model = Transformer(cfg.model)
    tc = cfg.train
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=(tc.beta1, tc.beta2))

    history = {k: [] for k in ("epoch", "train_loss", "test_loss", "train_acc", "test_acc", "weight_norm")}
    snapshots: list[tuple[int, dict]] = []
    wanted = set(snapshot_epochs(tc.epochs, tc.n_snapshots))
    grok_epoch: int | None = None
    started = time.perf_counter()

    def evaluate(epoch: int) -> None:
        with torch.no_grad():
            train_loss, train_acc = loss_and_accuracy(model, train_x, train_y)
            test_loss, test_acc = loss_and_accuracy(model, test_x, test_y)
        for key, value in (("epoch", epoch), ("train_loss", float(train_loss)), ("test_loss", float(test_loss)),
                           ("train_acc", train_acc), ("test_acc", test_acc), ("weight_norm", model.weight_norm())):
            history[key].append(value)
        if not quiet:
            print(f"{cfg.name} epoch {epoch:>6}  train {float(train_loss):.3e}  test {float(test_loss):.3e}  "
                  f"test acc {test_acc:.3f}", flush=True)

    def snapshot(epoch: int) -> None:
        if not snapshots or snapshots[-1][0] != epoch:
            snapshots.append((epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}))

    evaluate(0)
    snapshot(0)
    last = 0
    for epoch in range(1, tc.epochs + 1):
        loss, _ = loss_and_accuracy(model, train_x, train_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last = epoch
        if epoch % tc.eval_every == 0 or epoch == tc.epochs:
            evaluate(epoch)
            if grok_epoch is None:
                grok_epoch = first_sustained(history["epoch"], history["test_acc"], tc.grok_threshold)
        if epoch in wanted:
            snapshot(epoch)
        if tc.stop_after_grok and grok_epoch is not None and epoch >= grok_epoch + tc.stop_after_grok:
            break
    if history["epoch"][-1] != last:
        evaluate(last)
    snapshot(last)

    summary = {
        "name": cfg.name,
        "epochs_run": last,
        "memorise_epoch": first_sustained(history["epoch"], history["train_acc"], tc.grok_threshold),
        "grok_epoch": first_sustained(history["epoch"], history["test_acc"], tc.grok_threshold),
        "final_train_loss": history["train_loss"][-1], "final_test_loss": history["test_loss"][-1],
        "final_train_acc": history["train_acc"][-1], "final_test_acc": history["test_acc"][-1],
        "final_weight_norm": history["weight_norm"][-1],
        "seconds": round(time.perf_counter() - started, 1),
    }
    result = {"config": cfg.to_dict(), "history": history, "summary": summary}
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        (out / "history.json").write_text(json.dumps({"history": history, "summary": summary}))
        torch.save(snapshots, out / "snapshots.pt")
        torch.save(model.state_dict(), out / "final.pt")
    return result


@dataclass
class Run:
    """A finished training run loaded from disk."""

    config: RunConfig
    history: dict
    summary: dict
    path: Path

    @classmethod
    def load(cls, path: str | Path) -> "Run":
        path = Path(path)
        saved = json.loads((path / "history.json").read_text())
        return cls(RunConfig.from_dict(json.loads((path / "config.json").read_text())), saved["history"],
                   saved["summary"], path)

    def dataset(self) -> Dataset:
        return make_dataset(self.config.task)

    def model(self, epoch: int | None = None) -> Transformer:
        """The final model, or the snapshot taken at ``epoch``."""
        model = Transformer(self.config.model)
        if epoch is None:
            state = torch.load(self.path / "final.pt", weights_only=True)
        else:
            by_epoch = dict(torch.load(self.path / "snapshots.pt", weights_only=True))
            if epoch not in by_epoch:
                raise KeyError(f"no snapshot at epoch {epoch}; available: {sorted(by_epoch)}")
            state = by_epoch[epoch]
        model.load_state_dict(state)
        return model.eval()

    def snapshot_epochs(self) -> list[int]:
        return [epoch for epoch, _ in torch.load(self.path / "snapshots.pt", weights_only=True)]
