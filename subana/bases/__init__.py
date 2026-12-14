from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Optional

import torch
from torch import nn

from subana.estimators import CovarianceEstimator


REGSITER_BASIS = {}


def register_basis(cls):
    REGSITER_BASIS[cls.__name__] = cls
    return cls


def get_basis(name: str) -> "Basis":
    if name not in REGSITER_BASIS:
        raise ValueError(f"Basis {name} is not registered. Available bases: {list(REGSITER_BASIS.keys())}")
    return REGSITER_BASIS[name]


class Basis(ABC):
    @abstractmethod
    def create_projector_at_k(self, k: int) -> nn.Module:
        pass

    @classmethod
    @abstractmethod
    def estimate(
        cls,
        model: nn.Module,
        layers: Sequence[str],
        dataloader: torch.utils.data.DataLoader,
        center: bool,
        device: str = "cpu",
        # todo: add pre_transform
    ) -> Mapping[str, "Basis"]:
        pass


# remark: keep this at the bottom (pca.py imports from this module); importing it also registers PCA.
from subana.bases.pca import PCA  # noqa: E402, F401
