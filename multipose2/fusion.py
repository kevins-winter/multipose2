"""Cheap fusion of modalities around a frozen Cellpose-SAM.

Fine-tuning the whole 304M-parameter trunk is what makes multimodal training
expensive. Here the trunk is never trained. Each modality goes through it on
its own, exactly as stock Cellpose-SAM would see that image, and the modalities
are combined afterwards, at one of two points:

- ``fuse="output"``: combine the per-modality predictions (flows and cell
  probability), one weight per modality per output channel.
- ``fuse="feature"``: combine the per-modality trunk features (256 channels,
  one weight per modality per channel), then read out with the head.

Both work untrained (tier 0): with equal weights they average the modalities.
Both can then be trained cheaply (tier 1): the trunk is frozen and
deterministic, so its features are computed once per training view and cached;
training only touches the weights (and, for ``"feature"``, the 1x1 head), which
takes seconds to minutes instead of a full fine-tune.

The design keeps the two properties the multimodal adapter has:

- order independence: every modality starts with the same weight, and
  listing modalities in another order permutes the weights with them;
- with one modality and its weights at 1 the network is exactly stock
  Cellpose-SAM, in either fusion mode.
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FUSE_MODES = ("output", "feature")


def _check_modalities(modalities):
    groups = [[int(c) for c in chans] for chans in modalities]
    if not groups or any(len(g) == 0 for g in groups):
        raise ValueError("every modality needs at least one channel")
    if any(len(g) > 3 for g in groups):
        raise ValueError(
            "each modality goes through Cellpose-SAM on its own, which takes at "
            "most 3 channels; got " + repr(groups))
    every = sorted(c for g in groups for c in g)
    if every != list(range(len(every))):
        raise ValueError(
            "modalities must cover channels 0..C-1 exactly once; got " + repr(groups))
    return groups


class FusionNet(nn.Module):
    """A frozen Cellpose-SAM run once per modality, fused after the trunk.

    Drop-in for ``CellposeModel.net``: ``forward`` takes all channels stacked,
    as the adapter model does, and returns the same outputs, so Cellpose's own
    tiling, flow following and mask step are reused unchanged.

    Args:
        base: a ``vit_sam.Transformer`` (anything with ``forward_trunk``,
            ``forward_head``, ``out``, ``W2`` and ``ps``). Frozen here.
        modalities: list of channel lists, one per modality, covering
            channels 0..C-1 exactly once, each at most 3 channels.
        fuse: "output" or "feature".
    """

    def __init__(self, base, modalities, fuse="feature"):
        super().__init__()
        if fuse not in FUSE_MODES:
            raise ValueError(f"fuse must be one of {FUSE_MODES}; got {fuse!r}")
        self.modalities = _check_modalities(modalities)
        self.fuse = fuse
        self.in_channels = sum(len(g) for g in self.modalities)

        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.base.eval()

        n_mod = len(self.modalities)
        width = base.out.in_channels if fuse == "feature" else base.nout
        # equal start: the untrained network averages the modalities, and no
        # modality is privileged by where it was listed
        self.gate = nn.Parameter(torch.full((n_mod, width), 1.0 / n_mod,
                                            device=base.out.weight.device))
        if fuse == "feature":
            # a trainable copy of the readout; the base keeps its own
            self.head = copy.deepcopy(base.out).float()
            for p in self.head.parameters():
                p.requires_grad_(True)
        else:
            self.head = None

    # --- what CellposeModel.eval and core.run_net read off the network ---
    @property
    def dtype(self):
        return self.base.dtype

    @property
    def device(self):
        return self.base.device

    @property
    def diam_mean(self):
        return self.base.diam_mean

    @property
    def diam_labels(self):
        return self.base.diam_labels

    @property
    def nout(self):
        return self.base.nout

    def train(self, mode=True):
        # the trunk stays in eval mode: no stochastic depth on frozen weights
        super().train(mode)
        self.base.eval()
        return self

    def trainable_parameters(self):
        params = [self.gate]
        if self.head is not None:
            params += list(self.head.parameters())
        return params

    # --- forward ---
    def _modality_input(self, x, chans):
        """One modality's channels, zero-padded to 3: what stock sees."""
        xm = x[:, chans]
        if xm.shape[1] < 3:
            pad = xm.new_zeros((xm.shape[0], 3 - xm.shape[1], *xm.shape[2:]))
            xm = torch.cat([xm, pad], dim=1)
        return xm

    @torch.no_grad()
    def modality_features(self, x):
        """Frozen trunk features per modality: [N x M x 256 x h x w]."""
        self.base.eval()
        return torch.stack([self.base.forward_trunk(self._modality_input(x, g))
                            for g in self.modalities], dim=1)

    def forward_features(self, feats):
        """Fused flow outputs from per-modality trunk features.

        Args:
            feats: [N x M x 256 x h x w], as ``modality_features`` returns.

        Returns:
            [N x nout x h*ps x w*ps] in float32.
        """
        n, m = feats.shape[:2]
        gate = self.gate.float()
        if self.fuse == "feature":
            fused = (gate[None, :, :, None, None] * feats.float()).sum(1)
            x1 = self.head(fused)
            return F.conv_transpose2d(x1, self.base.W2.float(),
                                      stride=self.base.ps, padding=0)
        with torch.no_grad():
            ys = self.base.forward_head(
                feats.flatten(0, 1).to(self.base.out.weight.dtype))
        ys = ys.float().view(n, m, *ys.shape[1:])
        return (gate[None, :, :, None, None] * ys).sum(1)

    def forward(self, x):
        feats = self.modality_features(x)
        y = self.forward_features(feats)
        return y, torch.zeros((y.shape[0], 256), device=y.device)

    # --- saving only what was trained ---
    def fusion_state(self):
        return {"modalities": self.modalities, "fuse": self.fuse,
                "gate": self.gate.detach().cpu(),
                "head": None if self.head is None else
                {k: v.detach().cpu() for k, v in self.head.state_dict().items()}}

    def load_fusion_state(self, state):
        if state["modalities"] != self.modalities or state["fuse"] != self.fuse:
            raise ValueError(
                f"saved fusion is {state['fuse']} over {state['modalities']}; this "
                f"network is {self.fuse} over {self.modalities}")
        self.gate.data.copy_(state["gate"])
        if self.head is not None:
            self.head.load_state_dict(state["head"])
        return self


def cache_training_views(fusion, images, flows, n_views=8, bsize=256,
                         scale_range=0.5, seed=0, batch_size=8):
    """Augmented training views and their frozen trunk features, computed once.

    The trunk is frozen and deterministic, so its features for a given view
    never change; computing them once replaces a forward pass through 304M
    parameters at every step. The price is a fixed set of ``n_views`` random
    rotations, flips and rescalings per image (Cellpose's own augmentation)
    rather than a fresh one every epoch.

    Args:
        fusion: a FusionNet over every modality to cache.
        images: list of normalized [C x Ly x Lx] arrays.
        flows: list of [4 x Ly x Lx] arrays from ``dynamics.labels_to_flows``.

    Returns:
        (feats, labels): float16 CPU tensors [V*N x M x 256 x h x w] and
        [V*N x 3 x bsize x bsize].
    """
    from .transforms import random_rotate_and_resize

    np.random.seed(seed)
    feats, labels = [], []
    for _ in range(n_views):
        imgi, lbl = random_rotate_and_resize(
            images, Y=[f[1:] for f in flows], scale_range=scale_range,
            xy=(bsize, bsize))[:2]
        for k in range(0, len(imgi), batch_size):
            x = torch.from_numpy(imgi[k:k + batch_size]).to(
                device=fusion.device, dtype=fusion.dtype)
            feats.append(fusion.modality_features(x).to("cpu", torch.float16))
        labels.append(torch.from_numpy(lbl).to(torch.float16))
    return torch.cat(feats), torch.cat(labels)


def train_fusion(fusion, feats, labels, modality_index=None, n_epochs=100,
                 learning_rate=1e-4, weight_decay=0.1, batch_size=8, seed=0,
                 log_every=0):
    """Train only the fusion weights (and the head, for "feature") on cached features.

    Args:
        fusion: the FusionNet to train; its modalities must match
            ``modality_index``.
        feats, labels: from ``cache_training_views``.
        modality_index: which cached modalities this network uses, in its
            order; None means all of them.
        log_every: print the loss every this many epochs; 0 is silent.

    Returns:
        dict with per-epoch training loss and wall time in seconds.
    """
    from .train import _loss_fn_seg

    if modality_index is not None:
        feats = feats[:, list(modality_index)]
    if feats.shape[1] != len(fusion.modalities):
        raise ValueError(
            f"cached features hold {feats.shape[1]} modalities; the network "
            f"fuses {len(fusion.modalities)}")
    device = fusion.device
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    groups = [{"params": [fusion.gate], "weight_decay": 0.0}]
    if fusion.head is not None:
        groups.append({"params": list(fusion.head.parameters()),
                       "weight_decay": weight_decay})
    optimizer = torch.optim.AdamW(groups, lr=learning_rate)

    fusion.train()
    n = len(feats)
    losses = []
    t0 = time.time()
    for epoch in range(n_epochs):
        total = 0.0
        for idx in torch.randperm(n, generator=gen).split(batch_size):
            f = feats[idx].to(device)
            lbl = labels[idx].to(device).float()
            y = fusion.forward_features(f)
            loss = _loss_fn_seg(lbl, y, device)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        losses.append(total / n)
        if log_every and (epoch + 1) % log_every == 0:
            print(f"    epoch {epoch + 1:>4}  loss {losses[-1]:.4f}")
    fusion.eval()
    return {"train_loss": losses, "seconds": time.time() - t0}
