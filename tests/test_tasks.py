import pytest
import torch

from grokking.tasks import OPERATIONS, TaskConfig, is_prime, make_dataset


def test_dataset_enumerates_every_pair_once_in_grid_order():
    data = make_dataset(TaskConfig(p=7, train_fraction=0.5))
    assert data.inputs.shape == (49, 3) and data.labels.shape == (49,)
    assert (data.inputs[:, 2] == 7).all()                       # "=" token
    index = data.inputs[:, 0] * 7 + data.inputs[:, 1]
    assert torch.equal(index, torch.arange(49))                 # row i is the pair (i // p, i % p)
    assert torch.equal(data.labels, (data.inputs[:, 0] + data.inputs[:, 1]) % 7)


def test_split_is_a_partition_and_depends_only_on_the_seed():
    a = make_dataset(TaskConfig(p=11, train_fraction=0.3, seed=0))
    b = make_dataset(TaskConfig(p=11, train_fraction=0.3, seed=0))
    c = make_dataset(TaskConfig(p=11, train_fraction=0.3, seed=1))
    assert len(a.train_idx) == round(0.3 * 121) and len(a.train_idx) + len(a.test_idx) == 121
    assert set(a.train_idx.tolist()).isdisjoint(a.test_idx.tolist())
    assert torch.equal(a.train_idx, b.train_idx) and not torch.equal(a.train_idx, c.train_idx)
    mask = a.train_mask()
    assert mask.shape == (11, 11) and int(mask.sum()) == len(a.train_idx)
    x, y = a.train()
    assert mask[x[:, 0], x[:, 1]].all() and len(y) == len(a.train_idx)


@pytest.mark.parametrize("op", sorted(OPERATIONS))
def test_operations_are_correct_mod_p(op):
    p = 13
    data = make_dataset(TaskConfig(p=p, operation=op, train_fraction=0.5))
    a, b = data.inputs[:, 0], data.inputs[:, 1]
    expected = {"add": a + b, "sub": a - b, "mul": a * b, "quad": a * a + a * b + b * b}[op] % p
    assert torch.equal(data.labels, expected)
    assert data.labels.min() >= 0 and data.labels.max() < p


def test_invalid_configs_are_rejected():
    for bad in (dict(p=12), dict(operation="pow"), dict(train_fraction=0.0), dict(train_fraction=1.0)):
        with pytest.raises(ValueError):
            TaskConfig(**bad)
    assert [n for n in range(20) if is_prime(n)] == [2, 3, 5, 7, 11, 13, 17, 19]
