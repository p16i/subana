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
@pytest.mark.parametrize("center", [True, False, torch.randint(0, 10, size=(45,)).float()])
def test_estimate_cov_2d_tensor(N: int, d: int, bs: int, center: bool) -> None:
    torch.manual_seed(1)

    X = torch.randint(0, 10, size=(N, d)).float()

    dl = DataLoader(TensorDataset(X), batch_size=bs)

    cov_estimator = estimators.CovarianceEstimator(center=center)

    for (x,) in dl:
        cov_estimator.update(x)

    actual_mean, actual_cov = cov_estimator.mean, cov_estimator.cov

    if isinstance(center, bool):
        if center:
            expected_mean = X.mean(dim=0)
            expected_cov = ((X - expected_mean).T @ (X - expected_mean) / N).detach().numpy()
        else:
            expected_mean = None
            expected_cov = (X.T @ X / N).detach().numpy()
    elif isinstance(center, torch.Tensor):
        expected_mean = center
        expected_cov = ((X - expected_mean).T @ (X - expected_mean) / N).detach().numpy()

    if expected_mean is not None:
        np.testing.assert_allclose(actual_mean, expected_mean, atol=1e-3)
    else:
        assert actual_mean is None
    np.testing.assert_allclose(actual_cov.numpy(), expected_cov, atol=1e-3)


@pytest.mark.parametrize(
    "N,d,h,w,bs",
    [
        (100, 45, 8, 6, 7),
        (100, 45, 8, 6, 50),
    ],
)
@pytest.mark.parametrize("center", [True, False, torch.randint(0, 10, size=(45,)).float()])
# @pytest.mark.skip
def test_estimate_cov_4d_tensor(N: int, d: int, h: int, w: int, bs: int, center: bool) -> None:
    torch.manual_seed(1)

    X = torch.randint(0, 10, size=(N, d, h, w)).float()

    dl = DataLoader(TensorDataset(X), batch_size=bs)

    cov_estimator = estimators.CovarianceEstimator(center=center)

    for (x,) in dl:
        cov_estimator.update(x)

    actual_mean, actual_cov = cov_estimator.mean, cov_estimator.cov

    # every spatial position counts as one sample
    flatten_x = X.permute(0, 2, 3, 1).reshape(-1, d)
    N = flatten_x.shape[0]

    if isinstance(center, bool):
        if not center:
            expected_mean = None
            expected_cov = (flatten_x.T @ flatten_x / N).detach().numpy()
        else:
            expected_mean = flatten_x.mean(dim=0)
            expected_cov = ((flatten_x - expected_mean).T @ (flatten_x - expected_mean) / N).detach().numpy()
    elif isinstance(center, torch.Tensor):
        expected_mean = center
        expected_cov = ((flatten_x - expected_mean).T @ (flatten_x - expected_mean) / N).detach().numpy()

    if expected_mean is not None:
        np.testing.assert_allclose(actual_mean, expected_mean, atol=1e-3)
    else:
        assert actual_mean is None
    np.testing.assert_allclose(actual_cov.numpy(), expected_cov, atol=1e-3)
