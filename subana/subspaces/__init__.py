from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Optional, TypeVar, Union

import torch
from torch import nn

# remark: maps a class name to the class itself (not an instance).
REGSITER_SUBSPACE: dict[str, type["Subspace"]] = {}

TSubspace = TypeVar("TSubspace", bound=type["Subspace"])


def register_subspace(cls: TSubspace) -> TSubspace:
    REGSITER_SUBSPACE[cls.__name__] = cls
    return cls


def get_subspace(name: str) -> type["Subspace"]:
    if name not in REGSITER_SUBSPACE:
        raise ValueError(f"Subspace {name} is not registered. Available bases: {list(REGSITER_SUBSPACE.keys())}")  # noqa: TRY003
    return REGSITER_SUBSPACE[name]


class Subspace(ABC):
    @classmethod
    @abstractmethod
    def estimate(
        cls,
        model: nn.Module,
        layers: Sequence[str],
        dataloader: torch.utils.data.DataLoader,
        center: Union[bool, Mapping[str, torch.Tensor]],
        device: str = "cpu",
        **kwargs: Mapping[str, Any],
    ) -> Mapping[str, "Subspace"]:
        pass

    @abstractmethod
    def Uk(self, k: int) -> torch.Tensor:
        # We have this method as an abstract property to ensure that subclasses implement it
        pass

    @property
    def layer(self) -> str:
        return self._layer

    @property
    def d(self) -> int:
        return self._d

    @property
    def mean(self) -> Optional[torch.Tensor]:
        return self._mean


# remark: keep these imports at the bottom; the modules import from this module and register their subspaces.
from subana.subspaces.functional_subspace import FunctionalSubspace  # noqa: E402, F401
from subana.subspaces.pca import PCA  # noqa: E402, F401
from subana.subspaces.random import RandomSubspace  # noqa: E402, F401
