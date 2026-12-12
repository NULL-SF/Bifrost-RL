#!/usr/bin/env python3
"""Define the policy and win/draw/loss network for Stages 2–4.
Provide residual blocks, global pooling, NumPy weight archives and inference folding."""
import io
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IN_PLANES = 10
POLICY_CH = 32
POLICY_SIZE = POLICY_CH * 81


def _fuse_conv_bn_eval(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Mathematically exact Conv2d + BatchNorm2d folding into Conv2d(bias=True) for inference."""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        w = conv.weight.detach().float()
        b = (
            conv.bias.detach().float()
            if conv.bias is not None
            else torch.zeros(conv.out_channels, device=w.device, dtype=torch.float32)
        )
        gamma = bn.weight.detach().float()
        beta = bn.bias.detach().float()
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        inv_std = gamma / torch.sqrt(var + bn.eps)
        fused.weight.copy_((w * inv_std.reshape(-1, 1, 1, 1)).to(dtype=conv.weight.dtype))
        fused.bias.copy_((beta + (b - mean) * inv_std).to(dtype=conv.weight.dtype))
    return fused


# --- Apply a residual convolutional block with optional global pooling ---
class ResBlock(nn.Module):
    # --- Initialize model layers ---
    def __init__(self, ch, use_gpool=False):
        super().__init__()
        self.use_gpool = use_gpool
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        if use_gpool:
            # KataGo-style Global Pooling: split 32 channels for global mean+max -> project back to ch
            self.g_ch = 32
            self.g_fc = nn.Linear(self.g_ch * 2, ch, bias=True)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)

    # --- Compute the module outputs for the input tensor ---
    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        if self.use_gpool:
            g = h[:, : self.g_ch, :, :]
            g_mean = g.mean(dim=(2, 3))
            g_max = g.amax(dim=(2, 3))
            g_bias = self.g_fc(torch.cat([g_mean, g_max], dim=1)).unsqueeze(-1).unsqueeze(-1)
            h = h + g_bias
        h = self.bn2(self.conv2(h))
        return F.relu(x + h, inplace=True)


# --- Predict spatial move logits and win/draw/loss values from board planes ---
class TablutResNet(nn.Module):
    # --- Initialize model layers ---
    def __init__(self, in_planes=IN_PLANES, channels=128, n_blocks=10):
        super().__init__()
        self.in_planes = in_planes
        self.channels = channels
        self.n_blocks = n_blocks

        self.stem_conv = nn.Conv2d(in_planes, channels, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)

        # Embed KataGo Global Pooling into blocks 3 and 7 for full-board 9x9 corridor awareness
        self.blocks = nn.ModuleList([
            ResBlock(channels, use_gpool=(i in (3, 7))) for i in range(n_blocks)
        ])

        # Spatial Policy Head -> (B, 32, 9, 9) -> flatten (B, 2592)
        self.pol_conv1 = nn.Conv2d(channels, 64, kernel_size=1, bias=False)
        self.pol_bn1 = nn.BatchNorm2d(64)
        self.pol_conv2 = nn.Conv2d(64, POLICY_CH, kernel_size=1, bias=True)

        # WDL Value Head -> (B, 3) logits: [Att_Win, Draw, Def_Win]
        self.val_conv = nn.Conv2d(channels, 16, kernel_size=1, bias=False)
        self.val_bn = nn.BatchNorm2d(16)
        self.val_fc1 = nn.Linear(16 * 81, 128)
        self.val_fc2 = nn.Linear(128, 3)

    # --- Compute the module outputs for the input tensor ---
    def forward(self, x):
        h = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
        for blk in self.blocks:
            h = blk(h)

        p = F.relu(self.pol_bn1(self.pol_conv1(h)), inplace=True)
        p_logits = self.pol_conv2(p).reshape(x.shape[0], POLICY_SIZE)

        v = F.relu(self.val_bn(self.val_conv(h)), inplace=True)
        v = v.reshape(x.shape[0], 16 * 81)
        v = F.relu(self.val_fc1(v), inplace=True)
        wdl_logits = self.val_fc2(v)
        return p_logits, wdl_logits

    # --- Return the number of model parameters ---
    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def export_fp16_npz(self, path):
        """Export model parameters and batch-normalization statistics to a NumPy archive."""
        sd = self.state_dict()
        arrays = {}
        for k, v in sd.items():
            arr = np.ascontiguousarray(v.detach().cpu().numpy())
            if arr.dtype == np.float32 and arr.ndim >= 2:
                arrays[k] = arr.astype(np.float16)
            elif arr.dtype == np.float32:
                # Keep 1D biases & BN running stats in fp32 (~30 KB total) for rock-solid numerical precision!
                arrays[k] = arr.astype(np.float32)
            else:
                arrays[k] = arr
        np.savez(path, **arrays)

    def load_from_npz(self, path_or_bytes):
        """Load NumPy weight arrays into the model state dictionary."""
        source = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
        with np.load(source, allow_pickle=False) as data:
            sd = self.state_dict()
            new_sd = {}
            for k, ref in sd.items():
                arr = np.ascontiguousarray(data[k])
                new_sd[k] = torch.from_numpy(arr).to(dtype=ref.dtype)
            self.load_state_dict(new_sd, strict=True)

    def fuse_bn_inplace(self):
        """Fold convolution and batch-normalization pairs for evaluation-only inference."""
        self.eval()
        if isinstance(self.stem_bn, nn.BatchNorm2d):
            self.stem_conv = _fuse_conv_bn_eval(self.stem_conv, self.stem_bn)
            self.stem_bn = nn.Identity()
        for blk in self.blocks:
            if isinstance(blk.bn1, nn.BatchNorm2d):
                blk.conv1 = _fuse_conv_bn_eval(blk.conv1, blk.bn1)
                blk.bn1 = nn.Identity()
            if isinstance(blk.bn2, nn.BatchNorm2d):
                blk.conv2 = _fuse_conv_bn_eval(blk.conv2, blk.bn2)
                blk.bn2 = nn.Identity()
        if isinstance(self.pol_bn1, nn.BatchNorm2d):
            self.pol_conv1 = _fuse_conv_bn_eval(self.pol_conv1, self.pol_bn1)
            self.pol_bn1 = nn.Identity()
        if isinstance(self.val_bn, nn.BatchNorm2d):
            self.val_conv = _fuse_conv_bn_eval(self.val_conv, self.val_bn)
            self.val_bn = nn.Identity()
        return self
