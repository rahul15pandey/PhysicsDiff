"""1D U-Net that predicts the noise of a diffusion step (the score network of PhysDiffCF).

Input: a batch of noised windows (B, features, length) and their diffusion steps t (B,).
Output: the predicted noise, of the same shape as the windows. Windows whose length is not a
multiple of the total downsampling factor are padded at the end and cropped back.

The attribute names define the keys of the saved checkpoints (results_v2/<exp>/models/diffusion.pth)
and the order of construction defines the random initialization; change neither.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_count(channels, requested=8):
    """Largest number of GroupNorm groups that divides `channels` and does not exceed `requested`."""
    for g in range(min(requested, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def crop_to_common_length(a, b):
    """Crop the longer of two (B, C, L) tensors at the end so that both have the same length."""
    n = min(a.shape[2], b.shape[2])
    return a[:, :, :n], b[:, :, :n]


class UNet1DBlock(nn.Module):
    """Two convolutions with GroupNorm and SiLU, the time embedding added after the first, and a residual path."""

    def __init__(self, in_channels, out_channels, time_emb_dim, kernel_size=3, num_groups=8):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.norm1 = nn.GroupNorm(num_groups=group_count(out_channels, num_groups), num_channels=out_channels)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.norm2 = nn.GroupNorm(num_groups=group_count(out_channels, num_groups), num_channels=out_channels)
        self.act2 = nn.SiLU()
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_channels))
        self.res_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_emb):
        h = self.norm1(self.conv1(x)) + self.time_mlp(t_emb).unsqueeze(-1)
        h = self.act1(h)
        h = self.act2(self.norm2(self.conv2(h)))
        return h + self.res_conv(x)


class SelfAttention1D(nn.Module):
    """Multi-head self-attention over the time axis, with a residual connection."""

    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        self.norm = nn.GroupNorm(num_groups=group_count(channels, 8), num_channels=channels)

    def forward(self, x):
        h = self.norm(x).permute(0, 2, 1)  # (B, L, C)
        attn_out, _ = self.mha(h, h, h)
        return x + attn_out.permute(0, 2, 1)


class UNet1D(nn.Module):
    """U-Net with one level per entry of `channel_mults`; each level has two blocks and halves the length,
    except the last. Self-attention sits in the middle; the decoder uses the skips in reverse order."""

    def __init__(self, num_features, seq_length, time_emb_dim=64, base_channels=32, channel_mults=(1, 2, 4, 8)):
        super().__init__()
        self.num_features = num_features
        self.seq_length = seq_length
        self.time_emb_dim_config = time_emb_dim

        # sinusoidal embedding of the diffusion step, then an MLP
        half = time_emb_dim // 2
        freq_factor = math.log(10000) / (half - 1 if half > 1 else 1)
        self.time_emb_coeffs = nn.Parameter(torch.exp(torch.arange(half, dtype=torch.float32) * -freq_factor),
                                            requires_grad=False)
        self.time_mlp_initial = nn.Sequential(nn.Linear(time_emb_dim, time_emb_dim * 2), nn.SiLU(),
                                              nn.Linear(time_emb_dim * 2, time_emb_dim))

        channels = [base_channels * m for m in channel_mults]
        levels = len(channels)
        self.init_conv = nn.Conv1d(num_features, base_channels, kernel_size=3, padding=1)

        # encoder: two blocks per level, then a strided convolution (none after the last level)
        self.downs = nn.ModuleList([])
        ch = base_channels
        for i, out in enumerate(channels):
            self.downs.append(nn.ModuleList([
                UNet1DBlock(ch, out, time_emb_dim),
                UNet1DBlock(out, out, time_emb_dim),
                nn.Conv1d(out, out, kernel_size=3, stride=2, padding=1) if i < levels - 1 else nn.Identity()]))
            ch = out

        self.mid_block1 = UNet1DBlock(ch, ch, time_emb_dim)
        self.mid_attn = SelfAttention1D(ch, num_heads=4)
        self.mid_block2 = UNet1DBlock(ch, ch, time_emb_dim)

        # decoder: each block takes one skip connection; a transposed convolution doubles the length
        self.ups = nn.ModuleList([])
        for i in range(levels):
            level = levels - 1 - i
            out, skip = channels[level], channels[level]
            if i < levels - 1:
                up_channels = channels[level - 1]
                up = nn.ConvTranspose1d(out, up_channels, kernel_size=4, stride=2, padding=1)
            else:
                up_channels, up = out, nn.Identity()
            self.ups.append(nn.ModuleList([UNet1DBlock(ch + skip, out, time_emb_dim),
                                           UNet1DBlock(out + skip, out, time_emb_dim),
                                           up]))
            ch = up_channels

        final_in = ch + base_channels  # concatenated with the output of init_conv
        self.final_conv = nn.Sequential(nn.GroupNorm(num_groups=group_count(final_in, 8), num_channels=final_in),
                                        nn.SiLU(),
                                        nn.Conv1d(final_in, num_features, kernel_size=1))

    def _time_embedding(self, t, device):
        angles = t.float().view(-1, 1) * self.time_emb_coeffs.to(device).view(1, -1)
        return self.time_mlp_initial(torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1))

    def forward(self, x_t_seq, t):
        length = x_t_seq.shape[-1]
        multiple = 2 ** (len(self.downs) - 1)
        pad = (-length) % multiple
        if pad:
            x_t_seq = F.pad(x_t_seq, (0, pad), mode="replicate")
        return self._forward_padded(x_t_seq, t)[..., :length]

    def _forward_padded(self, x, t):
        t_emb = self._time_embedding(t, x.device)
        h = self.init_conv(x)
        skips = [h]
        for block1, block2, down in self.downs:
            h = block1(h, t_emb)
            skips.append(h)
            h = block2(h, t_emb)
            skips.append(h)
            h = down(h)

        h = self.mid_block2(self.mid_attn(self.mid_block1(h, t_emb)), t_emb)

        for block1, block2, up in self.ups:
            h, skip = crop_to_common_length(h, skips.pop())
            h = block1(torch.cat((h, skip), dim=1), t_emb)
            h, skip = crop_to_common_length(h, skips.pop())
            h = block2(torch.cat((h, skip), dim=1), t_emb)
            h = up(h)

        h, skip = crop_to_common_length(h, skips.pop())
        out = self.final_conv(torch.cat((h, skip), dim=1))

        if out.shape[:2] != x.shape[:2]:
            raise RuntimeError(f"UNet output shape {tuple(out.shape)} does not match the input {tuple(x.shape)}")
        if out.shape[2] > x.shape[2]:
            out = out[:, :, :x.shape[2]]
        elif out.shape[2] < x.shape[2]:
            out = F.pad(out, (0, x.shape[2] - out.shape[2]))
        return out
