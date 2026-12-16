from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any, Optional, Union

import numpy as np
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
    estimator: CovarianceEstimator,
    shape_normalizer: Optional[FeatureMapShapeNormalizer],
) -> None:
    if shape_normalizer is not None:
        out = shape_normalizer.to_cnn_shape(out)

    estimator.update(out)


@register_subspace
class RandomSubspace(Subspace):
    """A seeded random orthonormal basis for each requested model layer."""

    def __init__(self, layer: str, eigvecs: torch.Tensor, mean: Optional[torch.Tensor]) -> None:
        super().__init__()

        self._eigvals = None
        self._eigvecs = eigvecs
        self._mean = mean
        self._layer = layer
        self._d = eigvecs.shape[0]

    def Uk(self, k: int) -> torch.Tensor:
        return self._eigvecs[:, :k]

    @classmethod
    @torch.no_grad()
    def estimate(
        cls,
        model: nn.Module,
        layers: Sequence[str],
        dataloader: torch.utils.data.DataLoader,
        center: Union[bool, Mapping[str, torch.Tensor]],
        device: str = "cpu",
        **kwargs: Mapping[str, Any],
    ) -> dict[str, "RandomSubspace"]:
        """Estimate one random basis per layer, using a single pass over the data (for the mean and d).

        The model is used as is: move it to ``device`` and call ``model.eval()`` beforehand.

        Args:
            **kwargs: the options below.
            seed (int, optional): makes the bases reproducible; each layer gets its own seed, derived from this one.
                If not given, it is drawn from torch's global generator, so ``torch.manual_seed`` also works.
        """
        if isinstance(layers, str):
            raise TypeError(f"Expected a sequence of layer names, got the string {layers!r}")  # noqa: TRY003

        options: dict[str, Any] = dict(kwargs)
        seed: Optional[int] = options.pop("seed", None)
        if options:
            # remark: a misspelled option would otherwise be ignored silently.
            raise TypeError(f"Unexpected keyword arguments: {sorted(options)}")  # noqa: TRY003
        if seed is None:
            seed = int(torch.randint(0, 2**32, ()).item())

        # remark: one seed per layer, so that layers of the same width don't get the same basis.
        per_layer_seeds = dict(zip(layers, np.random.default_rng(seed).integers(0, 2**32, size=len(layers)).tolist()))

        layer_center = dict.fromkeys(layers, center) if isinstance(center, bool) else center
        estimators = {layer: CovarianceEstimator(center=layer_center[layer]) for layer in layers}

        shape_normalizers = {
            layer: resolve_shape_normalizer(model=model, layer=layer, dataloader=dataloader, device=device)[1]
            for layer in estimators
        }

        handles = []
        try:
            for layer, estimator in estimators.items():
                fh = partial(
                    _fh_update_estimator,
                    estimator=estimator,
                    shape_normalizer=shape_normalizers[layer],
                )
                handles.append(intercepts.get_module_for_layer(model, layer).register_forward_hook(fh))

            for batch in tqdm(dataloader, desc="estimating random subspaces"):
                model(utils.first_tensor_in_batch(batch).to(device))
        finally:
            for handle in handles:
                handle.remove()

        bases = {}
        for layer, estimator in estimators.items():
            d = estimator.cov.shape[0]
            eigvecs = utils.get_random_orthogonal_matrix(d=d, seed=per_layer_seeds[layer])
            bases[layer] = cls(layer=layer, eigvecs=eigvecs, mean=estimator.mean)

        return bases
