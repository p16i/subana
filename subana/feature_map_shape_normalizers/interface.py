from abc import ABC, abstractmethod

import torch


class FeatureMapShapeNormalizer(ABC):
    @staticmethod
    @abstractmethod
    def to_cnn_shape(x: torch.Tensor) -> torch.Tensor:
        pass

    @staticmethod
    @abstractmethod
    def to_original_shape(x: torch.Tensor) -> torch.Tensor:
        pass
