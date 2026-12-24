"""Causal / non-causal 3D-conv LTX-2.5 video VAE decoder (``CausalVideoAutoencoder``).

Pure-PyTorch implementation of Lightricks' ``ConvVideoDecoder`` (from ``ltx-core``)
for Kukkiri's open-weights ``kiyo-ltx-v1-vae.safetensors``, running natively on
Apple Silicon MPS (contiguous NCDHW) as well as CUDA/ROCm/CPU with zero external
``ltx-core`` dependency.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from jasna.models.ltx_vae.ops import PerChannelStatistics, PixelNorm, unpatchify
from jasna.models.ltx_vae.tiling import SpatioTemporalScaleFactors


class DecoderConv3d(nn.Module):
    """3x3x3 conv with configurable causal (2 front) or symmetric (1 front, 1 back)
    edge-frame replication along time, matching Lightricks' ``CausalConv3d``."""

    time_kernel_size = 3

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, padding=(0, 1, 1), padding_mode="zeros")

    def forward(self, x: torch.Tensor, *, causal: bool = False) -> torch.Tensor:
        front = self.time_kernel_size - 1 if causal else (self.time_kernel_size - 1) // 2
        back = 0 if causal else front
        parts: list[torch.Tensor] = []
        if front:
            parts.extend((x[:, :, :1],) * front)
        parts.append(x)
        if back:
            parts.extend((x[:, :, -1:],) * back)
        padded = torch.cat(parts, dim=2) if len(parts) > 1 else x
        return self.conv(padded)


class DecoderResnetBlock3D(nn.Module):
    """PixelNorm -> SiLU -> conv1 -> PixelNorm -> SiLU -> conv2 + skip."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = PixelNorm()
        self.non_linearity = nn.SiLU()
        self.conv1 = DecoderConv3d(channels, channels)
        self.norm2 = PixelNorm()
        self.conv2 = DecoderConv3d(channels, channels)

    def forward(self, x: torch.Tensor, *, causal: bool = False) -> torch.Tensor:
        h = self.conv1(self.non_linearity(self.norm1(x)), causal=causal)
        h = self.conv2(self.non_linearity(self.norm2(h)), causal=causal)
        return x + h


class DecoderUNetMidBlock3D(nn.Module):
    def __init__(self, channels: int, num_layers: int) -> None:
        super().__init__()
        self.res_blocks = nn.ModuleList([DecoderResnetBlock3D(channels) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, *, causal: bool = False) -> torch.Tensor:
        for block in self.res_blocks:
            x = block(x, causal=causal)
        return x


def depth_to_space(x: torch.Tensor, stride: tuple[int, int, int]) -> torch.Tensor:
    """``b (c p1 p2 p3) d h w -> b c (d p1) (h p2) (w p3)``."""
    b, cp, d, h, w = x.shape
    p1, p2, p3 = stride
    c = cp // (p1 * p2 * p3)
    x = x.reshape(b, c, p1, p2, p3, d, h, w).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(b, c, d * p1, h * p2, w * p3)


class DepthToSpaceUpsample(nn.Module):
    """3x3x3 conv + depth-to-space expansion (+ optional residual skip); drops frame 0 when ``stride[0] == 2``."""

    def __init__(
        self,
        in_channels: int,
        stride: tuple[int, int, int],
        *,
        out_channels_reduction_factor: int = 1,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.residual = residual
        self.out_channels_reduction_factor = out_channels_reduction_factor
        self.out_channels = math.prod(stride) * in_channels // out_channels_reduction_factor
        self.conv = DecoderConv3d(in_channels, self.out_channels)

    def forward(self, x: torch.Tensor, *, causal: bool = False) -> torch.Tensor:
        if self.residual:
            x_in = depth_to_space(x, self.stride)
            num_repeat = math.prod(self.stride) // self.out_channels_reduction_factor
            x_in = x_in.repeat(1, num_repeat, 1, 1, 1)
            if self.stride[0] == 2:
                x_in = x_in[:, :, 1:, :, :]
        h = depth_to_space(self.conv(x, causal=causal), self.stride)
        if self.stride[0] == 2:
            h = h[:, :, 1:, :, :]
        return h + x_in if self.residual else h


_UPSAMPLE_STRIDES = {
    "compress_time": (2, 1, 1),
    "compress_space": (1, 2, 2),
    "compress_all": (2, 2, 2),
}


def _decoder_bottleneck_channels(base_channels: int, decoder_blocks: list[tuple[str, dict[str, Any]]]) -> int:
    mult = 1
    for block_name, params in decoder_blocks:
        if block_name in _UPSAMPLE_STRIDES:
            mult *= int(params.get("multiplier", 1))
    return base_channels * mult


def _make_decoder_block(
    block_name: str, block_config: dict[str, Any], in_channels: int
) -> tuple[nn.Module, int]:
    if block_name == "res_x":
        return DecoderUNetMidBlock3D(in_channels, int(block_config["num_layers"])), in_channels
    if block_name in _UPSAMPLE_STRIDES:
        mult = int(block_config.get("multiplier", 1))
        out_channels = in_channels // mult
        return (
            DepthToSpaceUpsample(
                in_channels,
                _UPSAMPLE_STRIDES[block_name],
                out_channels_reduction_factor=mult,
                residual=bool(block_config.get("residual", False)),
            ),
            out_channels,
        )
    raise ValueError(f"unsupported conv decoder block: {block_name}")


def _temporal_blend_mask(length: int, left_ramp: int, right_ramp: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones(length, dtype=torch.float32, device=device)
    if left_ramp > 0:
        ramp = min(left_ramp, length)
        mask[:ramp] = torch.linspace(0.0, 1.0, ramp + 2, device=device)[1:-1]
    if right_ramp > 0:
        ramp = min(right_ramp, length)
        mask[-ramp:] = torch.linspace(1.0, 0.0, ramp + 2, device=device)[1:-1]
    return mask.view(1, 1, length, 1, 1)


class ConvVideoDecoder(nn.Module):
    """Decodes normalized LTX-2.5 latents ``(B, 128, T', H', W')`` to ``(B, 3, F, H, W)`` in ``[-1, 1]``."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        decoder_blocks: list[tuple[str, dict[str, Any]]],
        patch_size: int,
        base_channels: int = 128,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.causal = causal
        self.video_downscale_factors = SpatioTemporalScaleFactors.from_blocks(decoder_blocks, patch_size)
        self.per_channel_statistics = PerChannelStatistics(latent_channels=in_channels)

        feature_channels = _decoder_bottleneck_channels(base_channels, decoder_blocks)
        self.conv_in = DecoderConv3d(in_channels, feature_channels)

        self.up_blocks = nn.ModuleList([])
        for block_name, block_params in reversed(decoder_blocks):
            cfg = {"num_layers": block_params} if isinstance(block_params, int) else dict(block_params)
            block, feature_channels = _make_decoder_block(block_name, cfg, feature_channels)
            self.up_blocks.append(block)

        self.conv_norm_out = PixelNorm()
        self.conv_act = nn.SiLU()
        self.conv_out = DecoderConv3d(feature_channels, out_channels * patch_size**2)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        out_dtype = sample.dtype
        weight_dtype = next(self.parameters()).dtype
        x = self.per_channel_statistics.un_normalize(sample.to(weight_dtype))
        x = self.conv_in(x, causal=self.causal)
        for up_block in self.up_blocks:
            x = up_block(x, causal=self.causal)
        x = self.conv_norm_out(x)
        x = self.conv_act(x)
        x = self.conv_out(x, causal=self.causal)
        x = unpatchify(x, patch_size_hw=self.patch_size)
        return x.to(out_dtype)

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor, free_bytes: int | None = None) -> torch.Tensor:
        """Decode ``(B, 128, T', H', W')`` -> ``(B, 3, F, H, W)`` in ``[-1, 1]``,
        falling back to overlapping temporal tiles when ``free_bytes`` is tight."""
        b, _c, t_lat, h_lat, w_lat = latent.shape
        scale = self.video_downscale_factors
        out_frames = (t_lat - 1) * scale.time + 1
        out_h = h_lat * scale.height
        out_w = w_lat * scale.width

        # Peak conv activation estimate (~256 ch * 2 bytes * 6x intermediates at full spatial/temporal res).
        est_peak_bytes = b * out_frames * (out_h // self.patch_size) * (out_w // self.patch_size) * 256 * 2 * 6
        tile_t = 6  # 41 pixel frames per tile
        overlap_t = 2  # 16 pixel frames overlap
        needs_tiling = t_lat > tile_t and free_bytes is not None and est_peak_bytes > int(free_bytes * 0.75)

        if not needs_tiling:
            return self(latent)

        stride_t = tile_t - overlap_t
        starts: list[int] = []
        pos = 0
        while True:
            starts.append(pos)
            if pos + tile_t >= t_lat:
                break
            pos = min(pos + stride_t, t_lat - tile_t)

        accum = torch.zeros((b, 3, out_frames, out_h, out_w), dtype=torch.float32, device=latent.device)
        weights = torch.zeros((1, 1, out_frames, 1, 1), dtype=torch.float32, device=latent.device)

        for idx, start in enumerate(starts):
            end = min(start + tile_t, t_lat)
            tile_out = self(latent[:, :, start:end]).float()
            px_start = start * scale.time
            expected = 1 + (end - 1) * scale.time - px_start
            tile_out = tile_out[:, :, :expected]
            px_end = px_start + tile_out.shape[2]
            prev_end_px = (1 + (min(starts[idx - 1] + tile_t, t_lat) - 1) * scale.time) if idx > 0 else 0
            next_start_px = (starts[idx + 1] * scale.time) if idx + 1 < len(starts) else px_end
            left_ramp = max(0, prev_end_px - px_start) if idx > 0 else 0
            right_ramp = max(0, px_end - next_start_px) if idx + 1 < len(starts) else 0
            mask = _temporal_blend_mask(tile_out.shape[2], left_ramp, right_ramp, latent.device)
            accum[:, :, px_start:px_end] += tile_out * mask
            weights[:, :, px_start:px_end] += mask

        return (accum / weights.clamp_min(1e-8)).to(latent.dtype)
