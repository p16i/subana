from collections import OrderedDict

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from subana.subspaces import FunctionalSubspace, PCA, RandomSubspace


def make_model() -> nn.Sequential:
    torch.manual_seed(0)
    model = nn.Sequential(
        OrderedDict([
            ("fc1", nn.Linear(10, 8)),
            ("relu1", nn.ReLU()),
            ("fc2", nn.Linear(8, 6)),
            ("relu2", nn.ReLU()),
            ("head", nn.Linear(6, 3)),
        ])
    )
    return model.eval()


@pytest.mark.parametrize("batch_size", [7, 100])
def test_same_mean(batch_size: int) -> None:
    """Subspaces with center=True use the mean of each layer's activations."""
    model = make_model()
    layers = ["relu1", "relu2"]

    torch.manual_seed(1)
    x = torch.randn(100, 10) + 1
    dl = DataLoader(TensorDataset(x), batch_size=batch_size)

    pcas = PCA.estimate(model, layers, dl, center=True)
    random_subspaces = RandomSubspace.estimate(model, layers, dl, center=True)
    functionals = FunctionalSubspace.estimate(
        model, layers, dl, center=True, arr_ks={layer: [2] for layer in layers}, n_epochs=1
    )

    with torch.no_grad():
        expected_means = {"relu1": model[:2](x).mean(0), "relu2": model[:4](x).mean(0)}

    for layer in layers:
        pca_mean = pcas[layer]._mean
        random_mean = random_subspaces[layer]._mean
        functional_mean = functionals[layer]._mean
        assert pca_mean is not None
        assert random_mean is not None
        assert functional_mean is not None

        np.testing.assert_allclose(pca_mean.numpy(), expected_means[layer].numpy(), atol=1e-5)
        np.testing.assert_allclose(random_mean.numpy(), pca_mean.numpy(), atol=1e-6)
        np.testing.assert_allclose(functional_mean.numpy(), pca_mean.numpy(), atol=1e-6)
