"""Cheap fusion around a frozen trunk. A tiny stand-in replaces ViT-L, so these
run in seconds on CPU; the head and pixel readout are Cellpose-SAM's own code."""

import numpy as np
import pytest
import torch
from torch import nn

from multipose2 import fusion as fz
from multipose2 import vit_sam


class MiniBase(nn.Module):
    """Same interface as vit_sam.Transformer, with a one-layer trunk."""

    forward_head = vit_sam.Transformer.forward_head

    def __init__(self, ps=8, nout=3, width=16):
        super().__init__()
        self.ps, self.nout = ps, nout
        self.trunk = nn.Conv2d(3, width, kernel_size=ps, stride=ps)
        self.out = nn.Conv2d(width, nout * ps ** 2, kernel_size=1)
        self.W2 = nn.Parameter(torch.eye(nout * ps ** 2).reshape(nout * ps ** 2, nout, ps, ps),
                               requires_grad=False)
        self.diam_mean = nn.Parameter(torch.tensor([30.]), requires_grad=False)
        self.diam_labels = nn.Parameter(torch.tensor([30.]), requires_grad=False)

    def forward_trunk(self, x):
        return torch.tanh(self.trunk(x))

    @property
    def dtype(self):
        return torch.float32

    @property
    def device(self):
        return next(self.parameters()).device


def _stock(base, x):
    """Stock Cellpose-SAM on one modality: zero-pad to 3 channels, trunk, head."""
    if x.shape[1] < 3:
        x = torch.cat([x, x.new_zeros(x.shape[0], 3 - x.shape[1], *x.shape[2:])], 1)
    return base.forward_head(base.forward_trunk(x))


@pytest.fixture
def base():
    torch.manual_seed(0)
    return MiniBase()


@pytest.mark.parametrize("fuse", fz.FUSE_MODES)
@pytest.mark.parametrize("nchan", [2, 3])
def test_one_modality_is_exactly_stock(base, fuse, nchan):
    x = torch.randn(2, nchan, 32, 32)
    net = fz.FusionNet(base, [list(range(nchan))], fuse=fuse)
    torch.testing.assert_close(net(x)[0], _stock(base, x))


def test_untrained_output_fusion_averages_the_modalities(base):
    x = torch.randn(2, 5, 32, 32)
    net = fz.FusionNet(base, [[0, 1, 2], [3, 4]], fuse="output")
    mean = (_stock(base, x[:, :3]) + _stock(base, x[:, 3:])) / 2
    torch.testing.assert_close(net(x)[0], mean)


@pytest.mark.parametrize("fuse", fz.FUSE_MODES)
def test_modality_order_does_not_matter(base, fuse):
    x = torch.randn(2, 5, 32, 32)
    he_first = fz.FusionNet(base, [[0, 1, 2], [3, 4]], fuse=fuse)
    st_first = fz.FusionNet(base, [[0, 1], [2, 3, 4]], fuse=fuse)
    x_st_first = torch.cat([x[:, 3:], x[:, :3]], 1)
    torch.testing.assert_close(he_first(x)[0], st_first(x_st_first)[0])

    # learned weights stay with their modality: reordering permutes them
    he_first.gate.data = torch.rand_like(he_first.gate)
    st_first.gate.data = he_first.gate.data.flip(0)
    if fuse == "feature":
        st_first.head.load_state_dict(he_first.head.state_dict())
    torch.testing.assert_close(he_first(x)[0], st_first(x_st_first)[0])


def test_layouts_that_cannot_go_through_the_trunk_are_rejected(base):
    with pytest.raises(ValueError, match="at most 3"):
        fz.FusionNet(base, [[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="exactly once"):
        fz.FusionNet(base, [[0, 1, 2], [4]])


def _toy_data(n=6, size=48, seed=0):
    rng = np.random.default_rng(seed)
    images, flows = [], []
    for _ in range(n):
        mask = np.zeros((size, size), np.float32)
        cy, cx = rng.integers(12, size - 12, 2)
        yy, xx = np.mgrid[:size, :size]
        mask[(yy - cy) ** 2 + (xx - cx) ** 2 < 64] = 1
        img = rng.normal(0, 0.1, (5, size, size)).astype(np.float32)
        img[3] += mask            # one modality marks the cell
        img[0] += 0.5 * mask
        fy, fx = np.gradient(mask)
        flows.append(np.stack([mask, mask, fy, fx]).astype(np.float32))
        images.append(img)
    return images, flows


@pytest.mark.parametrize("fuse", fz.FUSE_MODES)
def test_training_on_cached_features_lowers_the_loss_and_leaves_the_trunk(base, fuse):
    images, flows = _toy_data()
    net = fz.FusionNet(base, [[0, 1, 2], [3, 4]], fuse=fuse)
    trunk_before = {k: v.clone() for k, v in base.state_dict().items()}

    feats, labels = fz.cache_training_views(net, images, flows, n_views=2, bsize=32)
    assert feats.shape == (12, 2, 16, 4, 4) and labels.shape == (12, 3, 32, 32)
    assert feats.dtype == torch.float16

    log = fz.train_fusion(net, feats, labels, n_epochs=30, learning_rate=1e-2)
    assert log["train_loss"][-1] < log["train_loss"][0]
    for k, v in base.state_dict().items():
        torch.testing.assert_close(v, trunk_before[k])
    assert not torch.allclose(net.gate, torch.full_like(net.gate, 0.5))


def test_a_single_modality_arm_trains_on_its_slice_of_the_cache(base):
    images, flows = _toy_data()
    combo = fz.FusionNet(base, [[0, 1, 2], [3, 4]])
    feats, labels = fz.cache_training_views(combo, images, flows, n_views=1, bsize=32)
    st_only = fz.FusionNet(base, [[0, 1]])
    fz.train_fusion(st_only, feats, labels, modality_index=[1], n_epochs=2)
    with pytest.raises(ValueError, match="modalities"):
        fz.train_fusion(st_only, feats, labels, n_epochs=1)


def test_fusion_state_round_trips_and_checks_the_layout(base):
    a = fz.FusionNet(base, [[0, 1, 2], [3, 4]])
    a.gate.data = torch.rand_like(a.gate)
    b = fz.FusionNet(base, [[0, 1, 2], [3, 4]]).load_fusion_state(a.fusion_state())
    x = torch.randn(1, 5, 32, 32)
    torch.testing.assert_close(a(x)[0], b(x)[0])
    with pytest.raises(ValueError, match="saved fusion"):
        fz.FusionNet(base, [[0, 1], [2, 3, 4]]).load_fusion_state(a.fusion_state())


def test_runs_through_cellpose_tiling(base):
    """core.run_net is what CellposeModel.eval calls; it must accept the net."""
    from multipose2 import core
    net = fz.FusionNet(base, [[0, 1, 2], [3, 4]])
    img = np.random.default_rng(0).normal(size=(1, 40, 40, 5)).astype(np.float32)
    y, _ = core.run_net(net, img, bsize=32, batch_size=2)
    assert y.shape[:3] == (1, 40, 40) and y.shape[-1] == 3


@pytest.mark.parametrize("fuse", fz.FUSE_MODES)
def test_one_modality_matches_the_real_cellpose_sam_forward(fuse):
    torch.manual_seed(0)
    net = vit_sam.Transformer(in_channels=2, bsize=64, adapter_type="none").eval()
    x = torch.randn(1, 2, 64, 64)
    with torch.no_grad():
        stock = net(x)[0]
        fused = fz.FusionNet(net, [[0, 1]], fuse=fuse)(x)[0]
    torch.testing.assert_close(fused, stock)
