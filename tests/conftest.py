import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grokking.model import ModelConfig  # noqa: E402
from grokking.tasks import TaskConfig  # noqa: E402
from grokking.train import Run, RunConfig, TrainConfig, train  # noqa: E402


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(1234)


@pytest.fixture(scope="session")
def grokked_run(tmp_path_factory) -> Run:
    """A small model trained until it generalises: the subject of most analysis tests.

    p = 31 with 90% of the pairs for training generalises within a few hundred
    steps (under ten seconds). One CPU thread keeps the run bit-reproducible:
    with several threads, floating-point sums can be reordered between runs,
    and training this close to an instability amplifies the difference.
    """
    torch.set_num_threads(1)
    out = tmp_path_factory.mktemp("runs") / "grokked"
    cfg = RunConfig("grokked", TaskConfig(p=31, train_fraction=0.9), ModelConfig(p=31, d_model=64, n_heads=2, d_mlp=256),
                    TrainConfig(epochs=3000, eval_every=20, n_snapshots=12, stop_after_grok=300, weight_decay=2.0,
                                grok_threshold=0.95))
    result = train(cfg, out)
    assert result["summary"]["grok_epoch"] is not None, "fixture model failed to generalise"
    return Run.load(out)
