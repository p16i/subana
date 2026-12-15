from collections.abc import Sequence
from functools import partial
from typing import Any, Optional

import torch
from torch import nn
from tqdm.autonotebook import tqdm

from subana import intercepts, utils
from subana.estimators import CovarianceEstimator
from subana.feature_map_shape_normalizers import resolve_shape_normalizer
from subana.feature_map_shape_normalizers.interface import FeatureMapShapeNormalizer
from subana.subspaces import Subspace, register_subspace


def _fh_update_estimator(
    mod: nn.Module,
    inp: tuple[Any, ...],
    out: torch.Tensor,
    pre_transform: Optional[nn.Module],
    estimator: CovarianceEstimator,
    shape_normalizer: Optional[FeatureMapShapeNormalizer],
) -> None:
    if pre_transform is not None:
        out = pre_transform(out)

    if shape_normalizer is not None:
        out = shape_normalizer.to_cnn_shape(out)

    estimator.update(out)


@register_subspace
class PCA(Subspace):
    def __init__(
        self,
        eigvecs: torch.Tensor,
        eigvals: torch.Tensor,
        mean: torch.Tensor,
        is_cov_centered: bool,
        pre_transform: Optional[nn.Module],
    ) -> None:
        super().__init__()

        self.eigvals = eigvals
        self.eigvecs = eigvecs
        self.mean = mean
        self.is_cov_centered = is_cov_centered

    def Uk(self, k: int) -> torch.Tensor:
        return self.eigvecs[:, :k]

    @classmethod
    @torch.no_grad()
    def estimate(
        cls,
        model: nn.Module,
        layers: Sequence[str],
        dataloader: torch.utils.data.DataLoader,
        center: bool,
        device: str = "cpu",
        pre_transforms: Optional[Sequence[nn.Module]] = None,
    ) -> dict[str, "PCA"]:
        """Estimate one PCA basis per layer, using a single pass over the data for all layers.

        The model is used as is: move it to `device` and call `model.eval()` beforehand.

        Args:
            model (nn.Module): model to extract the activations from.
            layers (Sequence[str]): names of the layers, e.g., ("layer1", "blocks.0").
            dataloader (DataLoader): the first item in each batch is used as input to the model.
            center (bool): whether to subtract the mean.
            device (str): device to which the inputs are moved.
            pre_transform (Optional[Sequence[nn.Module]]): applied to the activations before estimating the covariance.

        Returns:
            dict[str, PCA]: mapping from layer name to its basis.
        """
        if isinstance(layers, str):
            raise TypeError(f"Expected a sequence of layer names, got the string {layers!r}")  # noqa: TRY003

        if pre_transforms is not None:
            assert len(pre_transforms) == len(layers), (
                f"Expected {len(layers)} pre_transforms, got {len(pre_transforms)}"
            )

        estimators = {layer: CovarianceEstimator(center=center) for layer in layers}

        # remark: resolving runs the model, so do it before registering any hook.
        shape_normalizers = {
            layer: resolve_shape_normalizer(model=model, layer=layer, dataloader=dataloader, device=device)[1]
            for layer in estimators
        }

        handles = []
        try:
            for lix, (layer, estimator) in enumerate(estimators.items()):
                layer_pre_transform = pre_transforms[lix] if pre_transforms is not None else None
                # remark: update inside the hook, so that later in-place ops (e.g., ReLU) can't alter the activations.

                fh = partial(
                    _fh_update_estimator,
                    estimator=estimator,
                    shape_normalizer=shape_normalizers[layer],
                    pre_transform=layer_pre_transform,
                )
                handles.append(intercepts.get_module_for_layer(model, layer).register_forward_hook(fh))

            for batch in tqdm(dataloader, desc="estimating PCA bases"):
                model(utils.first_tensor_in_batch(batch).to(device))
        finally:
            for handle in handles:
                handle.remove()

        bases = {}
        for lix, (layer, estimator) in enumerate(estimators.items()):
            # remark: utils.eigh already sorts by decreasing eigenvalue.
            pre_transform = pre_transforms[lix] if pre_transforms is not None else None
            eigvals, eigvecs = utils.eigh(estimator.cov)
            bases[layer] = cls(
                eigvecs=eigvecs,
                eigvals=eigvals,
                mean=estimator.mean,
                is_cov_centered=estimator._center,
                pre_transform=pre_transform,
            )

        return bases
