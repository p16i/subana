from collections import OrderedDict

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from subana.subspaces import RandomSubspace


def test_random_subspace_estimation_returns_seeded_orthonormal_basis():
    model = torch.nn.Sequential(OrderedDict([("identity", torch.nn.Identity())]))
    x = torch.randn(10, 5)
    dataloader = DataLoader(TensorDataset(x), batch_size=4)

    torch.manual_seed(7)
    basis = RandomSubspace.estimate(
        model=model,
        layers=["identity"],
        dataloader=dataloader,
        center=True,
    )["identity"]

    assert basis._eigvals is None
    assert basis.d == 5
    np.testing.assert_allclose(basis.mean.numpy(), x.mean(dim=0).numpy(), atol=1e-6)
    np.testing.assert_allclose((basis.Uk(5).T @ basis.Uk(5)).numpy(), np.eye(5), atol=1e-6)

    torch.manual_seed(7)
    repeated_basis = RandomSubspace.estimate(
        model=model,
        layers=["identity"],
        dataloader=dataloader,
        center=True,
    )["identity"]
    np.testing.assert_array_equal(basis.Uk(5).numpy(), repeated_basis.Uk(5).numpy())


def test_random_subspace_seed_option():
    model = torch.nn.Sequential(OrderedDict([("lin1", torch.nn.Linear(5, 6)), ("lin2", torch.nn.Linear(6, 6))]))
    dataloader = DataLoader(TensorDataset(torch.randn(10, 5)), batch_size=4)

    def estimate(**kwargs):
        return RandomSubspace.estimate(model, ["lin1", "lin2"], dataloader, center=False, **kwargs)

    first, again, other = estimate(seed=0), estimate(seed=0), estimate(seed=1)

    for layer in ["lin1", "lin2"]:
        np.testing.assert_array_equal(first[layer].Uk(6).numpy(), again[layer].Uk(6).numpy())
        assert not np.allclose(first[layer].Uk(6).numpy(), other[layer].Uk(6).numpy())

    # layers of the same width get different bases
    assert not np.allclose(first["lin1"].Uk(6).numpy(), first["lin2"].Uk(6).numpy())

    with pytest.raises(TypeError, match="sed"):
        estimate(sed=0)

