import typing
from abc import ABC, abstractmethod

import pandas as pd
import torch
from numpy import typing as npt
from torch import nn
from torch.utils.data import DataLoader

from subana.subspaces import Subspace


class EvaluatorWithLowRankProjection(ABC):
    """
    Abstract base class for evaluators.
    """

    feature_map_transform: typing.Optional[typing.Callable[[list[torch.Tensor]], torch.Tensor]]

    @abstractmethod
    def evaluate(
        self,
        model: nn.Module,
        subspace: Subspace,
        dataloader: DataLoader,
        arr_ks: npt.NDArray,
        device: str = "cpu",
        verbose: bool = True,
    ) -> pd.DataFrame:
        pass
