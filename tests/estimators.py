import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from subana import estimators


@pytest.mark.parametrize(
    "N,d,bs",
    [
        (100, 45, 7),
        (100, 45, 100),
        (100, 45, 100),
    ],
)
@pytest.mark.parametrize("center", [True, False])
def test_estimate_cov_2d_tensor(N: int, d: int, bs: int, center: bool) -> None:
    torch.manual_seed(1)

    X = torch.randint(0, 10, size=(N, d)).float()

    dl = DataLoader(TensorDataset(X), batch_size=bs)

    expected_cov = ((X.T @ X) / N).detach().numpy()

    cov_estimator = estimators.CovarianceEstimator(center=False)

    for (x,) in dl:
        cov_estimator.update(x)

    actual_mean, actual_cov = cov_estimator.mean, cov_estimator.cov

    np.testing.assert_allclose(actual_mean, X.mean(dim=0).detach().numpy(), atol=1e-3)

    if center:
        expected_cov = ((X - X.mean(dim=0)).T @ (X - X.mean(dim=0)) / N).detach().numpy()
    else:
        np.testing.assert_allclose(actual_cov, expected_cov, atol=1e-3)


@pytest.mark.parametrize(
    "N,d,h,w,bs",
    [
        (100, 45, 8, 6, 7),
        (100, 32, 8, 6, 50),
    ],
)
@pytest.mark.parametrize("center", [True, False])
def test_estimate_cov_4d_tensor(N: int, d: int, h: int, w: int, bs: int, center: bool) -> None:
    torch.manual_seed(1)

    X = torch.randint(0, 10, size=(N, d, h, w)).float()

    dl = DataLoader(TensorDataset(X), batch_size=bs)

    # every spatial position counts as one sample
    flatten_x = X.permute(0, 2, 3, 1).reshape(-1, d)
    expected_mean = flatten_x.mean(dim=0)

    if center:
        flatten_x = flatten_x - expected_mean

    expected_cov = (flatten_x.T @ flatten_x) / (N * h * w)

    cov_estimator = estimators.CovarianceEstimator(center=center)

    for (x,) in dl:
        cov_estimator.update(x)

    np.testing.assert_allclose(cov_estimator.mean.numpy(), expected_mean.numpy(), atol=1e-3)
    np.testing.assert_allclose(cov_estimator.cov.numpy(), expected_cov.numpy(), atol=1e-3)
