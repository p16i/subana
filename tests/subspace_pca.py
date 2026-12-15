from collections import OrderedDict
from collections.abc import Sequence
from typing import Optional

import numpy as np
import pytest
import torch
from torch import nn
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
    "center", [True, False]
)
@pytest.mark.parametrize("use_pre_transform", [True, False])
def test_pca_2layer_mlp_estimation(center: bool, use_pre_transform: bool) -> None:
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

    pre_transforms: Optional[Sequence[nn.Module]] = (
        [
            SubtractionPreTransform(torch.randn(1, 32)),
            SubtractionPreTransform(torch.randn(1, 10)),
        ]
        if use_pre_transform
        else None
    )

    pca = PCA.estimate(
        model=model, layers=layers, dataloader=dataloader, center=center, device="cpu", pre_transforms=pre_transforms
    )

    assert list(pca) == layers

    with torch.no_grad():
        expected_outputs = {"relu1": model[:2](x), "relu2": model[:4](x)}

        if pre_transforms is not None:
            expected_outputs["relu1"] = pre_transforms[0](expected_outputs["relu1"])
            expected_outputs["relu2"] = pre_transforms[1](expected_outputs["relu2"])

    for layer, output in expected_outputs.items():
        basis = pca[layer]
        d = output.shape[1]

        # ground truth from the SVD of the activations: cov = V diag(s^2 / N) V^T

        output = output - output.mean(dim=0) if center else output

        _, s, Vt = np.linalg.svd(output.double().numpy(), full_matrices=False)
        expected_eigvals = s**2 / N
        scale = expected_eigvals[0]

        assert basis.eigvecs.shape == (d, d)
        np.testing.assert_allclose(basis.eigvals.numpy(), expected_eigvals, atol=1e-5 * scale)
        np.testing.assert_allclose((basis.eigvecs.T @ basis.eigvecs).numpy(), np.eye(d), atol=1e-5)

        # eigenvectors are unique only up to sign, so compare the projection matrices instead
        for k in [1, 3]:
            Uk = basis.Uk(k).numpy()

            assert Uk.shape == (d, k)
            np.testing.assert_allclose(Uk @ Uk.T, Vt[:k].T @ Vt[:k], atol=1e-3)


# todo: test case for cnn, vit-like output