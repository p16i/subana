import typing

import torch
from torch import nn
from torch.nn import functional as F

from subana import utils
from subana.feature_map_shape_normalizers.interface import FeatureMapShapeNormalizer

ATTRIBUTE_OUTPUT_KEY = "__output"


def fh_intercept_output(mod: nn.Module, inp: tuple[typing.Any, ...], outp: torch.Tensor) -> None:
    setattr(mod, ATTRIBUTE_OUTPUT_KEY, outp)


def fh_intercept_output_and_retain_grad(mod: nn.Module, inp: tuple[typing.Any, ...], outp: torch.Tensor) -> None:
    outp.retain_grad()

    setattr(mod, ATTRIBUTE_OUTPUT_KEY, outp)


def get_module_output(module: nn.Module) -> torch.Tensor:
    return typing.cast(torch.Tensor, getattr(module, ATTRIBUTE_OUTPUT_KEY))


def get_module_for_layer(model: nn.Module, layer: str) -> nn.Module:
    return model.get_submodule(layer)


def construct_fh_with_projection(
    U: torch.Tensor,
    bias: typing.Optional[torch.Tensor] = None,
    shape_normalizer: typing.Optional[FeatureMapShapeNormalizer] = None,
    device: str = "cpu",
) -> typing.Callable[[nn.Module, tuple[typing.Any, ...], torch.Tensor], torch.Tensor]:
    d, K = U.shape

    if not (d >= K):
        raise ValueError(f"Expected d >= K, got d={d}, K={K}")  # noqa: TRY003

    UUT = (U @ U.T).unsqueeze(2).unsqueeze(3).to(device)

    bias = bias.reshape(1, d, 1, 1) if bias is not None else torch.zeros(1, d, 1, 1)
    bias = bias.to(device)

    def fh(mod: nn.Module, inp: tuple[typing.Any, ...], out: torch.Tensor) -> torch.Tensor:
        orig_shape = out.shape

        # canonicalize the featuremap shape
        if shape_normalizer is not None:
            out = shape_normalizer.to_cnn_shape(out)
        out = out - bias
        out = F.conv2d(out, UUT)
        out = out + bias

        # decanonicalize the featuremap shape
        if shape_normalizer is not None:
            out = shape_normalizer.to_original_shape(out)
            if out.shape != orig_shape:
                raise ValueError(f"Expected shape {orig_shape}, got {out.shape}")  # noqa: TRY003

        return out.reshape(orig_shape)

    return fh


def forward_with_forward_hook(
    model: nn.Module,
    layer: str,
    x: torch.Tensor,
    # remark: a hook that returns a tensor replaces the layer's output, e.g., construct_fh_with_projection's.
    forward_hook: typing.Callable[[nn.Module, tuple[typing.Any, ...], torch.Tensor], typing.Optional[torch.Tensor]],
) -> torch.Tensor:
    handle = None
    try:
        module = get_module_for_layer(model=model, layer=layer)
        handle = module.register_forward_hook(forward_hook)
        # remark: calling an nn.Module is untyped (Any); the models used here return a tensor.
        output: torch.Tensor = model(x)

    finally:
        if handle is not None:
            handle.remove()

    return output


def get_feature_map_shape(
    model: nn.Module,
    layer: str,
    dataloader: torch.utils.data.DataLoader,
    device: str = "cpu",
) -> torch.Size:
    hook = None
    try:
        batch = next(iter(dataloader))
        x = utils.first_tensor_in_batch(batch)

        module = get_module_for_layer(model=model, layer=layer)
        hook = module.register_forward_hook(fh_intercept_output)

        model(x.to(device))

        output = get_module_output(module)
        shape = output.shape

    finally:
        if hook is not None:
            hook.remove()

    return shape
