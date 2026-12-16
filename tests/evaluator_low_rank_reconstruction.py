from typing import Optional

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from subana.evaluators import (
    ReconstructionErrorWithLowRankProjectionEvaluator,
)
from subana.feature_map_shape_normalizers import ViTFeatureMapShapeNormalizer
from subana.feature_map_shape_normalizers.interface import FeatureMapShapeNormalizer
from subana.subspaces import PCA


class DummyModel(nn.Module):
    def __init__(self, feature_map_shape: tuple[int, ...], num_classes: int) -> None:
        super().__init__()
        self.layer1 = nn.Identity()
        output_dim = 5 if num_classes == 0 else num_classes
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(feature_map_shape)), output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(self.layer1(x))
        return out


@pytest.mark.parametrize(
    "feature_map_shape,d,shape_normalizer",
    [
        ((8, 28, 28), 8, None),  # No shape normalizer
        ((17, 8), 8, ViTFeatureMapShapeNormalizer()),  # Identity shape normalizer
    ],
)
@pytest.mark.parametrize("num_classes", [0, 8])
def test_reconstruction_error_with_low_rank_projection_evaluator(
    feature_map_shape: tuple[int, ...],
    d: int,
    shape_normalizer: Optional[FeatureMapShapeNormalizer],
    num_classes: int,
) -> None:
    n_neighbors = [1, 5]
    # Create dummy data: 10 samples, 4 features, 3 classes
    X = torch.randn(10, *feature_map_shape)  # 4 channels, 8x8 spatial dimensions
    y = torch.randint(0, num_classes, (10,)) if num_classes > 0 else None

    dataset = TensorDataset(X) if y is None else TensorDataset(X, y)

    dataloader = DataLoader(dataset, batch_size=5)

    # Dummy projection matrix: identity (no projection)
    arr_ks = [1, 2, 4, 8]  # test for k=2 and k=4

    model = DummyModel(feature_map_shape, num_classes).eval()

    pca_subspace = PCA.estimate(
        model=model,
        layers=["layer1"],
        dataloader=dataloader,
        center=False,
        device="cpu",
    )["layer1"]

    evaluator = ReconstructionErrorWithLowRankProjectionEvaluator(num_classes=num_classes, n_neighbors=n_neighbors)

    df = evaluator.evaluate(
        model,
        pca_subspace,
        dataloader=dataloader,
        arr_ks=arr_ks,
        device="cpu",
        verbose=False,
    )

    assert df.shape[0] == len(arr_ks)

    expected_columns = ["d", "k", "norm", "recon_err", "cossim"] + [f"nn_iou@{n}" for n in n_neighbors]
    if num_classes > 0:
        expected_columns += ["acc_wrt_gt", "acc_wrt_ori", "xent"]

    assert sorted(df.columns.tolist()) == sorted(expected_columns)

    assert np.all(df["norm"] >= 0)
    assert np.all(df["recon_err"] >= 0)

    np.testing.assert_equal(df["k"].values, arr_ks)  # Check if k values are as expected

    np.testing.assert_allclose(df["recon_err"].values[-1], 0, atol=1e-5)
    # with k < d the projection discards something, so the output must change
    assert np.all(df["recon_err"].values[:-1] > 1e-3)
    assert np.all(df["cossim"].values[:-1] < 1 - 1e-6)

    if num_classes > 0:
        assert np.all((df["acc_wrt_gt"] >= 0) & (df["acc_wrt_gt"] <= 1))
        assert np.all((df["acc_wrt_ori"] >= 0) & (df["acc_wrt_ori"] <= 1))
