from collections import OrderedDict
from typing import Optional

import numpy as np
import pytest
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from subana import feature_map_shape_normalizers, intercepts, utils


class MLP3(nn.Module):
    def __init__(self, num_classes=10, d=100):
        super().__init__()
        self.lin1 = nn.Linear(28 * 28, d)
        self.d = d
        self.act1 = nn.ReLU()
        self.lin2 = nn.Linear(100, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten the input
        x = self.lin1(x)
        x = self.act1(x)
        x = self.lin2(x)
        return x

    def __str__(self):
        return "mlp3"


class CNN3(nn.Module):
    def __init__(self, num_classes=10, d=100):
        super().__init__()
        self.d = d
        self.conv1 = nn.Conv2d(1, d, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()
        self.avgpool1 = nn.AdaptiveAvgPool2d(18)
        self.conv2 = nn.Conv2d(d, d, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()
        self.avgpool = nn.AdaptiveAvgPool2d(1)  # Outpu

        self.fc = nn.Linear(d, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.act1(x)
        x = self.avgpool1(x)  # Output shape: (batch_size, d, 18, 18)
        x = self.conv2(x)
        x = self.act2(x)
        print("xxx", x.shape)  # Debugging line to check shape
        x = self.avgpool(x)  # Output shape: (batch_size, d, 1, 1)
        x = torch.flatten(x, 1)  # Flatten the output to (batch_size, d)
        x = self.fc(x)
        return x

    def __str__(self):
        return "cnn3"




class ViT3(nn.Module):
    """A tiny ViT: act1 outputs tokens of shape (batch_size, 1 + num_patches, d), mixed afterwards by attention."""

    def __init__(self, num_classes=10, d=100):
        super().__init__()
        self.d = d
        self.patch_embed = nn.Conv2d(1, d, kernel_size=7, stride=7)  # 28 x 28 -> 4 x 4 patches
        self.cls_token = nn.Parameter(torch.randn(1, 1, d))
        self.lin1 = nn.Linear(d, d)
        self.act1 = nn.GELU()
        self.attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
        self.fc = nn.Linear(d, num_classes)

    def tokens(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (batch_size, num_patches, d)
        return torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)

    def head(self, x):
        x, _ = self.attn(x, x, x, need_weights=False)
        return self.fc(x[:, 0])  # the cls token

    def forward(self, x):
        return self.head(self.act1(self.lin1(self.tokens(x))))

    def __str__(self):
        return "vit3"


def project(h: torch.Tensor, U: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    """(h - bias) U U^T + bias on the feature dimension: dim 1 for CNNs (b, d, h, w), the last one otherwise,
    i.e., for MLPs (b, d) and ViTs (b, num_tokens, d)."""
    b = torch.zeros(U.shape[0]) if bias is None else bias.float()

    if h.ndim == 4:
        h = h.permute(0, 2, 3, 1)
    h = (h - b) @ U @ U.T + b
    if h.ndim == 4:
        h = h.permute(0, 3, 1, 2)
    return h


def forward_with_projection(
    model: nn.Module, x: torch.Tensor, U: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    """The models' forward, with act1's output projected, written out by hand."""
    if isinstance(model, MLP3):
        h = model.act1(model.lin1(x.view(x.size(0), -1)))
        return model.lin2(project(h, U, bias))

    if isinstance(model, CNN3):
        h = model.act1(model.conv1(x))
        h = model.act2(model.conv2(model.avgpool1(project(h, U, bias))))
        return model.fc(torch.flatten(model.avgpool(h), 1))

    if isinstance(model, ViT3):
        h = model.act1(model.lin1(model.tokens(x)))
        return model.head(project(h, U, bias))

    raise NotImplementedError(type(model))


@torch.no_grad()
@pytest.mark.parametrize(
    "model,shape_normalizer",
    [
        (MLP3(), feature_map_shape_normalizers.MLPFeatureMapShapeNormalizer()),
        (CNN3(), None),
        (ViT3(), feature_map_shape_normalizers.ViTFeatureMapShapeNormalizer()),
    ],
)
@pytest.mark.parametrize(
    "bias",
    [
        None,
        #
        torch.randint(0, 10, size=(100,)),
    ],
)
@pytest.mark.parametrize(
    "k",
    [
        20,
        #
        100,
    ],
)
def test_projection(model, shape_normalizer, bias, k):
    rng = torch.Generator()
    rng.manual_seed(1)

    x = torch.randn((7, 1, 28, 28), generator=rng)

    U = utils.get_random_orthogonal_matrix(d=model.d, seed=1)[:, :k]

    expected = forward_with_projection(model, x, U, bias).cpu().numpy()

    hook = None
    try:
        hook = model.act1.register_forward_hook(
            intercepts.construct_fh_with_projection(U, shape_normalizer=shape_normalizer, bias=bias)
        )

        actual = model(x).cpu().numpy()

        np.testing.assert_allclose(actual, expected, atol=1e-5)

    finally:
        if hook is not None:
            hook.remove()


def test_intercept():
    rng = torch.Generator()
    rng.manual_seed(1)

    d = 20
    x = torch.randn((2, 10), generator=rng)

    model = nn.Sequential(
        OrderedDict([
            ("lin1", nn.Linear(10, d)),
            ("act1", nn.ReLU()),
            ("lin2", nn.Linear(d, 5)),
        ])
    )

    with torch.no_grad():
        expected = nn.Sequential(*model[:2])(x).detach().cpu().numpy()

    hook = None
    try:
        hook = model.act1.register_forward_hook(intercepts.fh_intercept_output)

        x = x.clone()
        x.requires_grad = True

        model(x)

        actual = getattr(model.act1, intercepts.ATTRIBUTE_OUTPUT_KEY).detach().cpu().numpy()

        np.testing.assert_allclose(actual, expected, atol=1e-6)

    finally:
        if hook is not None:
            hook.remove()


def make_mlp() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(
        OrderedDict([
            ("lin1", nn.Linear(10, 20)),
            ("act1", nn.ReLU()),
            ("lin2", nn.Linear(20, 5)),
        ])
    ).eval()


@torch.no_grad()
def test_forward_with_forward_hook_observes_the_layer() -> None:
    model = make_mlp()
    x = torch.randn(3, 10)

    seen = []
    output = intercepts.forward_with_forward_hook(
        model, layer="act1", x=x, forward_hook=lambda mod, inp, out: seen.append(out)
    )

    # a hook that returns None leaves the output unchanged, and sees the layer's output
    np.testing.assert_allclose(output.numpy(), model(x).numpy())
    assert len(seen) == 1
    np.testing.assert_allclose(seen[0].numpy(), model[:2](x).numpy())


@torch.no_grad()
def test_forward_with_forward_hook_replaces_the_layer_output() -> None:
    model = make_mlp()
    x = torch.randn(3, 10)

    output = intercepts.forward_with_forward_hook(
        model, layer="act1", x=x, forward_hook=lambda mod, inp, out: torch.zeros_like(out)
    )

    # with act1's output set to zero, only lin2's bias remains
    lin2 = model.get_submodule("lin2")
    assert isinstance(lin2, nn.Linear)
    np.testing.assert_allclose(output.numpy(), lin2.bias.expand(3, -1).numpy())


@torch.no_grad()
def test_forward_with_forward_hook_removes_the_hook() -> None:
    model = make_mlp()
    x = torch.randn(3, 10)

    act1 = model.get_submodule("act1")

    intercepts.forward_with_forward_hook(model, layer="act1", x=x, forward_hook=lambda mod, inp, out: None)
    assert not act1._forward_hooks

    # also when the forward pass fails
    def failing_hook(mod: nn.Module, inp: tuple, out: torch.Tensor) -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        intercepts.forward_with_forward_hook(model, layer="act1", x=x, forward_hook=failing_hook)
    assert not act1._forward_hooks


@pytest.mark.parametrize(
    "model,inp,layer,expecteted_shape",
    [
        (MLP3(), torch.randn(20, 784), "act1", (20, 100)),
        (CNN3(), torch.randn(20, 1, 28, 28), "avgpool1", (20, 100, 18, 18)),
    ],
)
def test_feature_map_shape(model, inp, layer, expecteted_shape):
    b = inp.shape[0]

    dl = DataLoader(TensorDataset(inp), batch_size=b)

    actual = intercepts.get_feature_map_shape(
        model=model,
        layer=layer,
        dataloader=dl,
    )
    np.testing.assert_allclose(actual, expecteted_shape)


@pytest.fixture(scope="module")
def dinov3():
    # randomly initialized, so no weights are downloaded; 64x64 inputs keep it fast
    return timm.create_model("vit_small_patch16_dinov3", pretrained=False, img_size=64).eval()


@pytest.mark.parametrize(
    "layer,get_expected",
    [
        ("blocks.0", lambda model: model.blocks[0]),
        ("blocks.11", lambda model: model.blocks[11]),
        ("blocks.3.mlp.fc1", lambda model: model.blocks[3].mlp.fc1),
    ],
)
def test_get_module_for_layer_dinov3(dinov3, layer, get_expected):
    # DINOv3 keeps its blocks in nn.ModuleList, not nn.Sequential
    assert isinstance(dinov3.blocks, nn.ModuleList)

    assert intercepts.get_module_for_layer(dinov3, layer) is get_expected(dinov3)


@torch.no_grad()
def test_feature_map_shape_dinov3(dinov3):
    dl = DataLoader(TensorDataset(torch.randn(2, 3, 64, 64)), batch_size=2)

    actual = intercepts.get_feature_map_shape(model=dinov3, layer="blocks.0", dataloader=dl)

    # 4x4 patches + 1 cls token + 4 register tokens
    assert actual == (2, 16 + 1 + 4, 384)
