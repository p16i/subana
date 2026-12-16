from typing import Optional, Union

import torch

from subana import utils


class CovarianceEstimator:
    """Batch-wisee covariance matrix estimator."""

    def __init__(self, center: Union[bool, torch.Tensor] = False):
        assert isinstance(center, bool) or isinstance(center, torch.Tensor)

        self._center = center


        self._external_mean = center if isinstance(center, torch.Tensor) else None
        self._internal_mean: Optional[torch.Tensor] = None

        self._cov_mat: Optional[torch.Tensor] = None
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

        if self._cov_mat is None or self._internal_mean is None:
            self._cov_mat = curr_mat
            self._internal_mean = x.mean(dim=0).cpu()
            self._N = N
        else:
            denom = self.N + N
            self._cov_mat = ((self.N * self._cov_mat) + (N * curr_mat)) / denom
            self._internal_mean = ((self.N * self._internal_mean) + (N * x.mean(dim=0).cpu())) / denom
            self._N = denom

    @property
    def cov(self) -> torch.Tensor:

        cov_mat, center = self._get_fitted()

        if center is not None:
            m = self._internal_mean
            assert m is not None  # remark: guaranteed by _get_fitted(); narrows the type for mypy.

            # remark: this might lead to numerical issues (e.g., negative eigenvalues due to catastrophic cancellation)
            cov_mat = cov_mat - torch.outer(center, m) - torch.outer(m, center) + torch.outer(center, center)

        return cov_mat

    @property
    def mean(self) -> Optional[torch.Tensor]:
        _, mean = self._get_fitted()
        return mean

    @property
    def N(self) -> int:
        return self._N

    def _get_fitted(self) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._cov_mat is None or self._internal_mean is None:
            raise ValueError("The estimator is not yet fitted.")  # noqa: TRY003

        mean: Optional[torch.Tensor] = None
        if isinstance(self._center, torch.Tensor):
            mean = self._center
        elif isinstance(self._center, bool) and self._center:
            mean = self._internal_mean

        return self._cov_mat, mean
