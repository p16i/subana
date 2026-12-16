from collections import OrderedDict
from collections.abc import Mapping
from typing import Union

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from subana.subspaces import PCA


class SubtractionPreTransform(torch.nn.Module):
    """Subtract a fixed vector from the activations."""

    def __init__(self, v: torch.Tensor) -> None:
        super().__init__()
        self.v = v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.v


@pytest.mark.parametrize(
    "center",
    [True, False, {"relu1": torch.randint(0, 5, size=(32,)).float(), "relu2": torch.randint(0, 5, size=(10,)).float()}],
)
def test_pca_2layer_mlp_estimation(center: Union[bool, Mapping[str, torch.Tensor]]) -> None:
    torch.manual_seed(1)

    model = torch.nn.Sequential(
        OrderedDict([
            ("fc1", torch.nn.Linear(45, 32)),
            ("relu1", torch.nn.ReLU()),
            ("fc2", torch.nn.Linear(32, 10)),
            ("relu2", torch.nn.ReLU()),
            ("fc3", torch.nn.Linear(10, 5)),
        ])
    )

    N = 100
    x = torch.randint(0, 10, size=(N, 45)).float()

    # 100 is not divisible by 7, so the last batch is smaller
    dataloader = DataLoader(TensorDataset(x), batch_size=7)

    # get output at relu1 and relu2 layers
    layers = ["relu1", "relu2"]

    pca = PCA.estimate(model=model, layers=layers, dataloader=dataloader, center=center, device="cpu")

    assert list(pca) == layers

    with torch.no_grad():
        expected_outputs = {"relu1": model[:2](x), "relu2": model[:4](x)}

    layer_centers: Mapping[str, Union[bool, torch.Tensor]] = (
        dict.fromkeys(layers, center) if isinstance(center, bool) else center
    )

    for layer, output in expected_outputs.items():
        basis = pca[layer]

        layer_center = layer_centers[layer]

        assert basis.layer == layer
        d = output.shape[1]

        output_mean = output.mean(dim=0)

        if isinstance(layer_center, bool):  # noqa: SIM108
            expected_mean = output_mean if layer_center else None
        else:
            expected_mean = layer_center

        if isinstance(layer_center, bool) and not layer_center:
            assert basis._mean is None
        else:
            assert isinstance(basis._mean, torch.Tensor)
            assert expected_mean is not None
            np.testing.assert_allclose(basis._mean.numpy(), expected_mean.numpy(), atol=1e-5)

        output = output - expected_mean if expected_mean is not None else output

        # ground truth from the SVD of the activations: cov = V diag(s^2 / N) V^T
        _, s, Vt = np.linalg.svd(output.double().numpy(), full_matrices=False)
        expected_eigvals = s**2 / N
        scale = expected_eigvals[0]

        assert basis._eigvecs.shape == (d, d)
        np.testing.assert_allclose(basis._eigvals.numpy(), expected_eigvals, atol=1e-5 * scale)
        np.testing.assert_allclose((basis._eigvecs.T @ basis._eigvecs).numpy(), np.eye(d), atol=1e-5)

        # eigenvectors are unique only up to sign, so compare the projection matrices instead
        for k in [1, 3]:
            Uk = basis.Uk(k).numpy()

            assert Uk.shape == (d, k)
            np.testing.assert_allclose(Uk @ Uk.T, Vt[:k].T @ Vt[:k], atol=1e-3)


# todo: test case for cnn, vit-like output
