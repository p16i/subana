from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Any, Optional, Union, cast

import torch
from torch import nn
from torch.nn.utils.parametrizations import orthogonal
from tqdm.autonotebook import tqdm

from subana import intercepts, utils
from subana.feature_map_shape_normalizers import resolve_shape_normalizer
from subana.feature_map_shape_normalizers.interface import FeatureMapShapeNormalizer
from subana.subspaces import Subspace, register_subspace
from subana.subspaces.pca import PCA


def _parse_kwargs(
    kwargs: Mapping[str, Any],
) -> tuple[Mapping[str, Sequence[int]], Callable[[torch.Tensor, torch.Tensor], torch.Tensor], bool, float, int]:
    # remark: Mapping is read-only, so pop from a copy; this also leaves the caller's kwargs untouched.
    options = dict(kwargs)
    arr_ks: Optional[Mapping[str, Sequence[int]]] = options.pop("arr_ks", None)
    if arr_ks is None:
        raise ValueError("arr_ks is required, e.g., {'layer1': [1, 8, 32]}")  # noqa: TRY003

    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = options.pop("loss_fn", nn.functional.mse_loss)
    init_with_pca: bool = options.pop("init_with_pca", True)
    lr: float = options.pop("lr", 0.001)
    n_epochs: int = options.pop("n_epochs", 10)

    if options:
        # remark: a misspelled option would otherwise be ignored silently.
        raise TypeError(f"Unexpected keyword arguments: {sorted(options)}")  # noqa: TRY003

    return arr_ks, loss_fn, init_with_pca, lr, n_epochs


def fh(
    module: nn.Module,
    inp: tuple[Any, ...],
    outp: torch.Tensor,
    P: torch.Tensor,
    shape_normalizer: Optional[FeatureMapShapeNormalizer],
    mean: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Forward hook that replaces the layer's output with its projection onto the subspace: (x - mean) P + mean."""

    # canonicalize the feature map to (b, d, h, w); for CNNs, shape_normalizer is None.
    cnn_like_output = shape_normalizer.to_cnn_shape(outp) if shape_normalizer is not None else outp

    b, d, h, w = cnn_like_output.shape
    output_flattened = cnn_like_output.permute(0, 2, 3, 1).reshape(-1, d)

    if mean is not None:
        output_flattened = output_flattened - mean

    projected = output_flattened @ P

    if mean is not None:
        projected = projected + mean

    cnn_like_projected = projected.reshape(b, h, w, d).permute(0, 3, 1, 2)

    if shape_normalizer is None:
        return cnn_like_projected

    original_shape_output = shape_normalizer.to_original_shape(cnn_like_projected)

    return original_shape_output.reshape(outp.shape)


def _get_Uk(lin: nn.Module) -> torch.Tensor:
    # remark: an orthogonal parametrization recomputes the weight on every access, so mypy can't infer its type.
    return cast(torch.Tensor, lin.weight).T


@register_subspace
class FunctionalSubspace(Subspace):
    """
    A functional subspace: for each k, the k-dimensional subspace of a layer's activations that best preserves
    the model's output, learned by gradient descent.

    Related works:
        - https://openreview.net/forum?id=39z0zPZ0AvB
        - https://arxiv.org/abs/2609.40127
    """

    def __init__(self, layer: str, mean: Optional[torch.Tensor], arr_eigvecs: Mapping[int, torch.Tensor]) -> None:
        """
        Args:
            mean (torch.Tensor): (d,) mean of the layer's activations.
            arr_eigvecs (Mapping[int, torch.Tensor]): maps each k to a (d, k) matrix with orthonormal columns.
                Unlike PCA, these subspaces are learned separately, so they are not nested.
            is_centered (bool): whether the mean was subtracted before projecting.
        """
        super().__init__()

        self._layer = layer
        self._mean = mean
        self._arr_eigvecs = arr_eigvecs
        self._d = arr_eigvecs[next(iter(arr_eigvecs))].shape[0]

    def Uk(self, k: int) -> torch.Tensor:
        """
        Return the basis vectors of the k-dimensional functional subspace.
        """
        if k not in self._arr_eigvecs:
            raise ValueError(f"No subspace was estimated for k={k}. Available: {sorted(self._arr_eigvecs)}")  # noqa: TRY003

        return self._arr_eigvecs[k]

    @classmethod
    def estimate(
        cls,
        model: nn.Module,
        layers: Sequence[str],
        dataloader: torch.utils.data.DataLoader,
        center: Union[bool, Mapping[str, torch.Tensor]],
        device: str = "cpu",
        **kwargs: Mapping[str, Any],
    ) -> dict[str, "FunctionalSubspace"]:
        """Learn, for each layer and each k, the k-dimensional subspace that minimizes
        loss_fn(output with the layer projected onto the subspace, original output).

        The model is used as is: move it to `device` and call `model.eval()` beforehand.
        Its parameters are not updated, and no gradient is accumulated on them.

        Args:
            model (nn.Module): model to analyze.
            layers (Sequence[str]): names of the layers, e.g., ("layer1", "blocks.0").
            dataloader (DataLoader): the first item in each batch is used as input to the model.
            center (bool): whether to subtract the mean of the activations before projecting.
            device (str): device to which the inputs are moved.
            **kwargs: the options below.
            arr_ks (Mapping[str, Sequence[int]]): the dimensions k to learn a subspace for, per layer. Required.
            loss_fn (Callable): compares the approximated output with the original one.
            lr (float): learning rate of Adam.
            n_epochs (int): number of passes over the data for each (layer, k).

        Returns:
            dict[str, FunctionalSubspace]: mapping from layer name to its subspaces.
        """
        if isinstance(layers, str):
            raise TypeError(f"Expected a sequence of layer names, got the string {layers!r}")  # noqa: TRY003

        arr_ks, loss_fn, init_with_pca, lr, n_epochs = _parse_kwargs(kwargs)

        # remark: the mean is a by-product of PCA; it is computed with a single pass for all layers.
        pcas = PCA.estimate(model, layers, dataloader, center, device)


        _layer_Uk: dict[tuple[str, int], torch.Tensor] = {}

        _layer_mean: dict[str, torch.Tensor | None] = {}

        for layer in layers:
            _mean = pcas[layer]._mean
            _layer_mean[layer] = _mean.to(device) if _mean is not None else None

        for _, layer in enumerate(layers):
            mean = _layer_mean[layer]
            d = pcas[layer]._eigvecs.shape[0]

            _, shape_normalizer = resolve_shape_normalizer(model, layer, dataloader, device=device)
            module = intercepts.get_module_for_layer(model, layer)

            for k in arr_ks[layer]:
                if not (1 <= k <= d):
                    raise ValueError(f"Expected 1 <= k <= {d} for layer {layer}, got k={k}")  # noqa: TRY003

                # remark: the rows of lin.weight, i.e., the columns of Uk, are kept orthonormal.
                lin: nn.Module = nn.Linear(d, k, bias=False)
                lin = lin.to(device)

                lin = orthogonal(lin)
                if init_with_pca:
                    with torch.no_grad():
                        lin.weight = pcas[layer]._eigvecs[:, :k].T.to(device)

                params = list(lin.parameters())

                optimizer = torch.optim.Adam(params, lr=lr)

                for _ in tqdm(
                    range(n_epochs), desc=f"Estimating functional subspace for layer {layer} with k={k}", leave=False
                ):
                    for batch in dataloader:
                        optimizer.zero_grad()

                        x = utils.first_tensor_in_batch(batch).to(device)

                        with torch.no_grad():
                            original_output = model(x)

                        Uk = _get_Uk(lin)
                        P = Uk @ Uk.T

                        handle = module.register_forward_hook(
                            partial(fh, P=P, shape_normalizer=shape_normalizer, mean=mean)
                        )
                        try:
                            approximated_output = model(x)
                        finally:
                            handle.remove()

                        loss = loss_fn(approximated_output, original_output)
                        # remark: restrict backward to Uk, so that no gradient is accumulated on the model.
                        loss.backward(inputs=params)
                        optimizer.step()

                with torch.no_grad():
                    Uk = _get_Uk(lin).detach().clone()
                assert Uk.shape == (d, k)

                _layer_Uk[(layer, k)] = Uk

        _subspace = {}

        for layer in layers:
            arr_Uk = {k: _layer_Uk[(layer, k)] for k in arr_ks[layer]}

            _subspace[layer] = cls(
                layer=layer,
                mean=_layer_mean[layer],
                arr_eigvecs=arr_Uk,
            )

        return _subspace
