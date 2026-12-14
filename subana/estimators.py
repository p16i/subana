import typing

import torch

from subana import utils


class CovarianceEstimator:
    """Batch-wisee covariance matrix estimator."""

    def __init__(self, center: bool = False):
        # remark: whether we center the covariance or not depends on whether we provide a mean or not.
        self._center = center

        self._mean: typing.Optional[torch.Tensor] = None

        self._cov_mat: typing.Optional[torch.Tensor] = None
        self._N = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if len(x.shape) not in [2, 4]:
            raise ValueError(f"Expected input tensor with 2 or 4 dimensions, got shape {x.shape}")  # noqa: TRY003

        if len(x.shape) == 4:
            x = utils.flatten_4d_tensor(x)

        N, _ = x.shape

        # remark: we use cpu here to avoid memory issues when d is large.
        curr_mat = (x.T @ x).cpu() / N

        if self._cov_mat is None or self._mean is None:
            self._cov_mat = curr_mat
            self._mean = x.mean(dim=0).cpu()
            self._N = N
        else:
            denom = self.N + N
            self._cov_mat = ((self.N * self._cov_mat) + (N * curr_mat)) / denom
            self._mean = ((self.N * self._mean) + (N * x.mean(dim=0).cpu())) / denom
            self._N = denom

    @property
    def cov(self) -> torch.Tensor:

        cov_mat, mean = self._get_fitted()

        # remark: this might lead to numerical issues (e.g., negative eigenvalues due to catastrophic cancellation)
        if self._center:
            return cov_mat - torch.outer(mean, mean)

        return cov_mat

    @property
    def mean(self) -> torch.Tensor:
        _, mean = self._get_fitted()
        return mean

    @property
    def N(self) -> int:
        return self._N

    def _get_fitted(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cov_mat is None or self._mean is None:
            raise ValueError("The estimator is not yet fitted.")  # noqa: TRY003

        return self._cov_mat, self._mean
