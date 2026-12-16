from collections.abc import Mapping
from typing import Optional, Union

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from subana.subspaces import FunctionalSubspace, get_subspace


class FeatureLinear(nn.Module):
    """A bias-free linear map on the feature dimension: dim 1 for CNNs (i.e., a 1x1 conv), the last one otherwise."""

    def __init__(self, W: torch.Tensor) -> None:
        super().__init__()
        self.W = nn.Parameter(W.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return nn.functional.conv2d(x, self.W[:, :, None, None])
        return x @ self.W.T


class SubtractionPreTransform(nn.Module):
    """Subtract a fixed vector from the activations."""

    def __init__(self, v: torch.Tensor, input_shape: tuple) -> None:
        super().__init__()

        if len(input_shape) == 4:
            v = v.view(1, -1, 1, 1)
        elif len(input_shape) == 3:
            v = v.view(1, -1, 1)
        elif len(input_shape) == 2:
            v = v.view(1, -1)

        self.v = v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.v


def make_model(d: int, rank: int, identity_head: bool = False) -> tuple[nn.Module, Optional[torch.Tensor]]:
    """Return a model whose head follows `layer1`, together with the head's weight (None for an identity head).

    - identity_head=False: the head only reads a rank-`rank` subspace of layer1's output, the row space of its weight.
    - identity_head=True: the output is layer1's output itself, so the best subspace is the PCA one.
    """
    torch.manual_seed(0)

    W: Optional[torch.Tensor] = None
    head: nn.Module
    if identity_head:
        head = nn.Identity()
    else:
        W = torch.randn(4, rank) @ torch.randn(rank, d)
        head = FeatureLinear(W)

    model = nn.Sequential()
    model.add_module("layer1", nn.Identity())
    model.add_module("head", head)
    return model.eval(), W


def projector(U: torch.Tensor) -> np.ndarray:
    return (U @ U.T).numpy()


def to_features_last(x: torch.Tensor) -> torch.Tensor:
    """Flatten to (n, d), with one row per sample, token or spatial position; channels are dim 1 for CNNs."""
    if x.ndim == 4:
        x = x.permute(0, 2, 3, 1)
    return x.reshape(-1, x.shape[-1])


def scale_features(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Multiply each feature (dim 1 for CNNs, the last dim otherwise) by `scale`."""
    if x.ndim == 4:
        return x * scale.view(1, -1, 1, 1)
    return x * scale


def assert_model_untouched(model: nn.Module, x: torch.Tensor, original_output: torch.Tensor) -> None:
    with torch.no_grad():
        np.testing.assert_allclose(model(x).numpy(), original_output.numpy())
    assert all(p.grad is None for p in model.parameters())
    assert not any(m._forward_hooks for m in model.modules())


SHAPES = [(256, 12), (256, 3, 12), (256, 12, 4, 4)]
SHAPE_IDS = ["mlp", "vit", "cnn"]

# remark: a fixed center, other than the mean of the data, shared by the test cases below.
EXTERNAL_CENTER = {"layer1": torch.randint(0, 10, size=(12,), generator=torch.Generator().manual_seed(0)).float() / 100}


@pytest.mark.parametrize(
    "center",
    [
        False,
        #
        True,
        #
        EXTERNAL_CENTER,
    ],
)
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
@pytest.mark.parametrize("init_with_pca", [False, True])
@pytest.mark.slow
def test_functional_subspace_recovers_the_row_space(center: bool, shape: tuple[int, ...], init_with_pca: bool) -> None:
    d, rank = 12, 2
    model, W = make_model(d, rank)
    assert W is not None

    torch.manual_seed(1)
    x = torch.randn(shape) + 1

    with torch.no_grad():
        original_output = model(x)

    dl = DataLoader(TensorDataset(x), batch_size=32)

    subspaces = FunctionalSubspace.estimate(
        model,
        ["layer1"],
        dl,
        center=center,
        arr_ks={"layer1": [rank, d]},
        lr=0.01,
        n_epochs=150,
        init_with_pca=init_with_pca,
    )
    subspace = subspaces["layer1"]

    assert subspace.layer == "layer1"

    # the head ignores everything outside the row space of W, so projecting onto it loses nothing
    _, _, Vt = torch.linalg.svd(W)
    expected = Vt[:rank].T

    for k in [rank, d]:
        Uk = subspace.Uk(k)
        assert Uk.shape == (d, k)
        np.testing.assert_allclose((Uk.T @ Uk).numpy(), np.eye(k), atol=1e-4)

    np.testing.assert_allclose(projector(subspace.Uk(rank)), projector(expected), atol=1e-2)

    if isinstance(center, bool):
        expected_mean = to_features_last(x).mean(0).numpy() if center else None
    else:
        expected_mean = center["layer1"]

    if expected_mean is None:
        assert subspace._mean is None
    else:
        np.testing.assert_allclose(subspace._mean.numpy(), expected_mean, atol=1e-4)

    return

    assert_model_untouched(model, x, original_output)

    with pytest.raises(ValueError, match="k=5"):
        subspace.Uk(5)


@pytest.mark.parametrize("center", [False, True, EXTERNAL_CENTER])
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
@pytest.mark.slow
def test_functional_subspace_recovers_pca_with_identity_head(
    center: Union[bool, Mapping[str, torch.Tensor]], shape: tuple[int, ...]
) -> None:
    """With an identity head, the loss is the reconstruction error of layer1's output, which PCA minimizes."""
    d = 12
    model, _ = make_model(d, rank=2, identity_head=True)

    # remark: each variance is about twice the next one, so that sampling noise can't swap the PCA directions.
    torch.manual_seed(1)
    x = scale_features(torch.randn(shape), 3 * 0.7 ** torch.arange(d)) + 1

    with torch.no_grad():
        original_output = model(x)

    dl = DataLoader(TensorDataset(x), batch_size=32)

    arr_ks = [1, 3, 6]
    subspace = FunctionalSubspace.estimate(
        model, ["layer1"], dl, center=center, arr_ks={"layer1": arr_ks}, lr=0.01, n_epochs=100, init_with_pca=False
    )["layer1"]

    # the loss is E||(I - P)(x - mean)||^2, which the top eigenvectors of the second moment around the mean minimize
    flattened_x = to_features_last(x)
    if isinstance(center, bool):  # noqa: SIM108
        mean = flattened_x.mean(0) if center else None
    else:
        mean = center["layer1"]

    if mean is not None:
        flattened_x = flattened_x - mean

    _, expected = torch.linalg.eigh(flattened_x.T @ flattened_x / flattened_x.shape[0])
    expected = torch.flip(expected, dims=[1])  # descending order

    for k in arr_ks:
        np.testing.assert_allclose(projector(subspace.Uk(k)), projector(expected[:, :k]), atol=1e-2)

    if mean is None:
        assert subspace._mean is None
    else:
        assert subspace._mean is not None
        np.testing.assert_allclose(subspace._mean.numpy(), mean.numpy(), atol=1e-4)

    assert_model_untouched(model, x, original_output)


def test_functional_subspace_is_registered_and_validates_args() -> None:
    assert get_subspace("FunctionalSubspace") is FunctionalSubspace

    model, _ = make_model(6, 2)
    dl = DataLoader(TensorDataset(torch.randn(8, 6)), batch_size=4)

    with pytest.raises(ValueError, match="arr_ks is required"):
        FunctionalSubspace.estimate(model, ["layer1"], dl, center=False)
    with pytest.raises(ValueError, match="1 <= k <= 6"):
        FunctionalSubspace.estimate(model, ["layer1"], dl, center=False, arr_ks={"layer1": [7]})
