"""End-to-end verification of Kukkiri open-weights LTX-2.5 adaptation on macOS / MPS."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from jasna.accelerator import AcceleratorVendor, has_mps
from jasna.cli_parser import build_parser
from jasna.gui import ltx_models as ltx_models_module
from jasna.gui.locales import EN, JA, KO, TH, ZH
from jasna.gui.models import AppSettings, JobItem, _migrate_preset_dict
from jasna.gui.start_flow import LtxLicense, StartBlock, StartBlocked, read_ltx_license, start_blocker
from jasna.gui.video_session import video_session_key
from jasna.ltx import downloads, model_files, mps_kernels, sampler, transformer as T
from jasna.ltx.kukkiri_weights import (
    KUKKIRI_HF_REPO,
    KUKKIRI_LTX_MODELS,
    KUKKIRI_POSITION_FPS,
    KUKKIRI_SIGMAS,
    KukkiriTransformerHandle,
    is_kukkiri_model,
    kukkiri_bundle_specs,
)
from jasna.models.ltx_vae.conv_video_decoder import ConvVideoDecoder
from jasna.models.ltx_vae.loader import (
    decode_latent,
    load_video_decoder,
    load_video_encoder,
)
from jasna.models.ltx_vae.video_encoder import VideoEncoder

MPS_REQUIRED = pytest.mark.skipif(not has_mps(), reason="Apple Silicon MPS required")


def _quantize_rowwise_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w_f32 = w.float()
    max_abs = w_f32.abs().amax(dim=-1).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float32)
    q = torch.round(w_f32 / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def _write_synthetic_kukkiri_bundle(
    directory: Path,
    *,
    num_blocks: int = 2,
    dim: int = 256,
    heads: int = 8,
    latent_channels: int = 16,
    ff_mult: int = 4,
    lora_rank: int = 8,
    lora_alpha: float | None = None,
) -> tuple[Path, Path, Path, dict[str, torch.Tensor]]:
    """Create a real safetensors triple matching Kukkiri's exact HF tensor names, shapes & dtypes."""
    g = torch.Generator().manual_seed(1234)
    inner = dim * ff_mult
    base_fp32: dict[str, torch.Tensor] = {}
    base_tensors: dict[str, torch.Tensor] = {}
    lora_tensors: dict[str, torch.Tensor] = {}

    def rand(shape, std=0.05, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=g) * std).to(dtype)

    def add_plain_int8(jasna_key: str, out_f: int, in_f: int, *, with_bias: bool, with_lora: bool):
        w = rand((out_f, in_f), std=0.05, dtype=torch.float32)
        q, s = _quantize_rowwise_int8(w)
        kukkiri_key = f"model.diffusion_model.{jasna_key.replace('blocks.', 'transformer_blocks.')}"
        base_tensors[f"{kukkiri_key}.weight"] = q
        base_tensors[f"{kukkiri_key}.weight_scale"] = s
        if with_bias:
            base_tensors[f"{kukkiri_key}.bias"] = rand((out_f,), std=0.01, dtype=torch.bfloat16)
        base_fp32[jasna_key] = q.float() * s[:, None]
        if with_lora:
            lora_prefix = f"diffusion_model.{jasna_key.replace('blocks.', 'transformer_blocks.')}"
            a = rand((lora_rank, in_f), std=0.04, dtype=torch.bfloat16)
            b = rand((out_f, lora_rank), std=0.04, dtype=torch.bfloat16)
            lora_tensors[f"{lora_prefix}.lora_A.weight"] = a
            lora_tensors[f"{lora_prefix}.lora_B.weight"] = b
            if lora_alpha is not None:
                lora_tensors[f"{lora_prefix}.alpha"] = torch.tensor(lora_alpha, dtype=torch.float32)

    # Top-level tensors (exact 18 keys published by treehog/kukkiri)
    top_prefix = "model.diffusion_model."
    base_tensors[f"{top_prefix}patchify_proj.weight"] = rand((dim, latent_channels))
    base_tensors[f"{top_prefix}patchify_proj.bias"] = rand((dim,), std=0.01)
    base_tensors[f"{top_prefix}adaln_single.emb.timestep_embedder.linear_1.weight"] = rand((dim, 256))
    base_tensors[f"{top_prefix}adaln_single.emb.timestep_embedder.linear_1.bias"] = rand((dim,), std=0.01)
    base_tensors[f"{top_prefix}adaln_single.emb.timestep_embedder.linear_2.weight"] = rand((dim, dim))
    base_tensors[f"{top_prefix}adaln_single.emb.timestep_embedder.linear_2.bias"] = rand((dim,), std=0.01)
    base_tensors[f"{top_prefix}adaln_single.linear.weight"] = rand((9 * dim, dim))
    base_tensors[f"{top_prefix}adaln_single.linear.bias"] = rand((9 * dim,), std=0.01)
    base_tensors[f"{top_prefix}prompt_adaln_single.emb.timestep_embedder.linear_1.weight"] = rand((dim, 256))
    base_tensors[f"{top_prefix}prompt_adaln_single.emb.timestep_embedder.linear_1.bias"] = rand((dim,), std=0.01)
    base_tensors[f"{top_prefix}prompt_adaln_single.emb.timestep_embedder.linear_2.weight"] = rand((dim, dim))
    base_tensors[f"{top_prefix}prompt_adaln_single.emb.timestep_embedder.linear_2.bias"] = rand((dim,), std=0.01)
    base_tensors[f"{top_prefix}prompt_adaln_single.linear.weight"] = rand((2 * dim, dim))
    base_tensors[f"{top_prefix}prompt_adaln_single.linear.bias"] = rand((2 * dim,), std=0.01)
    base_tensors[f"{top_prefix}scale_shift_table"] = rand((2, dim), std=0.02, dtype=torch.float32)
    base_tensors[f"{top_prefix}proj_out.weight"] = rand((latent_channels, dim))
    base_tensors[f"{top_prefix}proj_out.bias"] = rand((latent_channels,), std=0.01)
    base_tensors[f"{top_prefix}keyframes_abs_pos_embedding"] = rand((1, dim), std=0.01)

    for i in range(num_blocks):
        bp = f"model.diffusion_model.transformer_blocks.{i}."
        base_tensors[f"{bp}scale_shift_table"] = rand((9, dim), std=0.02, dtype=torch.float32)
        base_tensors[f"{bp}prompt_scale_shift_table"] = rand((2, dim), std=0.02, dtype=torch.float32)
        for attn in ("attn1", "attn2"):
            for sub in ("to_q", "to_k", "to_v", "to_out.0"):
                add_plain_int8(f"blocks.{i}.{attn}.{sub}", dim, dim, with_bias=True, with_lora=True)
            base_tensors[f"{bp}{attn}.q_norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
            base_tensors[f"{bp}{attn}.k_norm.weight"] = torch.ones((dim,), dtype=torch.bfloat16)
            add_plain_int8(f"blocks.{i}.{attn}.to_gate_logits", heads, dim, with_bias=True, with_lora=False)
        # Real Kukkiri FF layers have no biases
        add_plain_int8(f"blocks.{i}.ff.net.0.proj", inner, dim, with_bias=False, with_lora=True)
        add_plain_int8(f"blocks.{i}.ff.net.2", dim, inner, with_bias=False, with_lora=True)

    directory.mkdir(parents=True, exist_ok=True)
    transformer_path = directory / "ltx-2.5-22b-distilled-transformer-int8.safetensors"
    prompt_path = directory / "kiyo-ltx-v1-prompt.safetensors"
    lora_path = directory / "kiyo-ltx-v1.2-lora.safetensors"

    save_file(base_tensors, str(transformer_path))
    save_file({"video_encoding": rand((1, 8, dim), dtype=torch.bfloat16)}, str(prompt_path))
    save_file(lora_tensors, str(lora_path))
    return transformer_path, prompt_path, lora_path, base_fp32


@MPS_REQUIRED
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_unrotated_int8_metal_kernels_parity_on_mps(dtype: torch.dtype) -> None:
    torch.manual_seed(7)
    device = torch.device("mps")
    # Even rows & dim=256 (ROT_SIZE) exercises the actual Metal shaders on Apple Silicon!
    m, dim, inner, heads, head_dim = 20, 256, 512, 8, 32

    # 1. modulate_plain (2-half AdaLN)
    x = torch.randn((1, m, dim), device=device, dtype=dtype)
    shift = torch.randn((1, 2, dim), device=device, dtype=dtype) * 0.1
    scale = torch.randn((1, 2, dim), device=device, dtype=dtype) * 0.2
    out_plain = mps_kernels.modulate_plain(x, shift, scale)
    assert isinstance(out_plain, mps_kernels.PlainActivation)
    assert out_plain.x.shape == (m, dim)
    ref_norm = F.rms_norm(x.float(), (dim,), eps=1e-6).unflatten(1, (2, -1))
    ref_mod = (ref_norm * (1.0 + scale.float()[:, :, None]) + shift.float()[:, :, None]).flatten(1, 2)
    assert torch.allclose(out_plain.x.float(), ref_mod[0], atol=4e-2, rtol=4e-2)

    # 2. gated_heads_plain
    attn = torch.randn((heads, m, head_dim), device=device, dtype=dtype)
    gates = torch.randn((m, heads), device=device, dtype=dtype)
    out_gated = mps_kernels.gated_heads_plain(attn, gates)
    assert isinstance(out_gated, mps_kernels.PlainActivation)
    ref_gated = (attn.float().transpose(0, 1) * (2.0 * torch.sigmoid(gates.float())).unsqueeze(-1)).reshape(m, dim)
    assert torch.allclose(out_gated.x.float(), ref_gated, atol=4e-2, rtol=4e-2)

    # 3. plain_int8_linear_mps (both with bias and without bias)
    w_ref = torch.randn((inner, dim), dtype=torch.float32) * 0.05
    w_q, w_s = _quantize_rowwise_int8(w_ref)
    bias = torch.randn((inner,), dtype=dtype) * 0.01
    got = mps_kernels.plain_int8_linear_mps(out_plain, w_q.to(device), w_s.to(device), bias.to(device))
    expected = F.linear(out_plain.x.float(), (w_q.float() * w_s[:, None]).to(device), bias.float().to(device)).unsqueeze(0)
    assert torch.allclose(got.float(), expected, atol=4e-2, rtol=4e-2)

    # 4. feed_forward_plain_int8_mps (bias=None as in real Kukkiri)
    w_down_ref = torch.randn((dim, inner), dtype=torch.float32) * 0.05
    w_down_q, w_down_s = _quantize_rowwise_int8(w_down_ref)
    gate = torch.randn((1, 2, dim), device=device, dtype=dtype) * 0.5
    residual = torch.randn((1, m, dim), device=device, dtype=dtype)
    got_ff = mps_kernels.feed_forward_plain_int8_mps(
        out_plain,
        w_q.to(device),
        w_s.to(device),
        None,
        w_down_q.to(device),
        w_down_s.to(device),
        None,
        residual,
        gate,
        chunk_rows=8,
    )
    h = F.linear(out_plain.x.float(), (w_q.float() * w_s[:, None]).to(device))
    h = F.gelu(h, approximate="tanh")
    ff_out = F.linear(h, (w_down_q.float() * w_down_s[:, None]).to(device)).unsqueeze(0)
    expected_ff = residual.float() + (ff_out.unflatten(1, (2, -1)) * gate.float()[:, :, None]).flatten(1, 2)
    assert got_ff.dtype == residual.dtype
    assert torch.allclose(got_ff.float(), expected_ff, atol=6e-2, rtol=6e-2)


@MPS_REQUIRED
@pytest.mark.parametrize("lora_alpha", [None, 16.0])
def test_kukkiri_handle_lora_merge_and_mps_inference(tmp_path: Path, monkeypatch, lora_alpha: float | None) -> None:
    transformer_path, prompt_path, lora_path, base_fp32 = _write_synthetic_kukkiri_bundle(
        tmp_path, num_blocks=2, dim=256, heads=8, latent_channels=16, lora_alpha=lora_alpha
    )
    device = torch.device("mps")

    # 1. Verify KukkiriTransformerHandle key normalization, metadata, and exact LoRA math
    with KukkiriTransformerHandle(
        transformer_path, prompt_path, lora_path, lora_strength=0.75, merge_device=device
    ) as handle:
        meta = handle.metadata()
        assert json.loads(meta["sigmas"]) == list(KUKKIRI_SIGMAS)
        assert float(meta["stg_scale"]) == 0.0
        assert float(meta["position_fps"]) == KUKKIRI_POSITION_FPS

        keys = set(handle.keys())
        assert "prompt_context" in keys
        assert "blocks.0.attn1.to_q.weight" in keys
        assert "blocks.0.attn1.to_q.weight_scale" in keys
        assert not any(k.startswith("model.diffusion_model.") for k in keys)

        merged_q = handle.get_tensor("blocks.0.attn1.to_q.weight")
        merged_s = handle.get_tensor("blocks.0.attn1.to_q.weight_scale")
        assert merged_q.dtype == torch.int8
        assert merged_s.dtype == torch.float32

        from safetensors import safe_open

        with safe_open(str(lora_path), framework="pt", device="cpu") as lf:
            a = lf.get_tensor("diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight").float()
            b = lf.get_tensor("diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight").float()
        scale = 0.75 * (lora_alpha / a.shape[0] if lora_alpha is not None else 1.0)
        expected_w = base_fp32["blocks.0.attn1.to_q"] + scale * (b @ a)
        reconstructed = merged_q.float() * merged_s[:, None]
        max_err = (reconstructed - expected_w).abs().max().item()
        assert max_err <= merged_s.max().item() * 0.6 + 1e-4

    # 2. Verify strength=0.0 leaves base weights intact
    with KukkiriTransformerHandle(
        transformer_path, prompt_path, lora_path, lora_strength=0.0, merge_device=device
    ) as zero_handle:
        q0 = zero_handle.get_tensor("blocks.0.attn1.to_q.weight")
        s0 = zero_handle.get_tensor("blocks.0.attn1.to_q.weight_scale")
        assert torch.allclose(q0.float() * s0[:, None], base_fp32["blocks.0.attn1.to_q"], atol=1e-6)

    # 3. Run full LtxTransformer.denoise_chain (both resident & streamed BlockStore) on MPS
    monkeypatch.setattr(T, "NUM_BLOCKS", 2)
    monkeypatch.setattr(T, "HEADS", 8)
    monkeypatch.setattr(sampler, "_block_functions", lambda dev, specs: (
        lambda w, x, cond, prompt, rope, skip_self_attention=False: T.block_forward(
            w, x, cond, prompt, rope, heads=8, skip_self_attention=skip_self_attention
        ),
        lambda w, cond, context: T.prompt_key_value(w, cond, context, heads=8),
        "mps-plain-test",
    ))

    outputs: list[torch.Tensor] = []
    for free_bytes in (8 << 30, 0):
        src = sampler.TransformerSource(
            transformer_path,
            prompt_path=prompt_path,
            lora_path=lora_path,
            lora_strength=1.0,
            merge_device=device,
        )
        model = sampler.LtxTransformer(src, device, lambda _dev: free_bytes)
        try:
            assert tuple(round(float(s), 4) for s in model.sigmas.tolist()) == KUKKIRI_SIGMAS
            assert model.stg_scale == 0.0
            assert model.position_fps == KUKKIRI_POSITION_FPS

            torch.manual_seed(99)
            ref = torch.randn((1, 16, 2, 2, 2), dtype=torch.bfloat16)
            steps_reported: list[int] = []
            (denoised,) = model.denoise_chain([ref], [42], window_hop=1, advance=steps_reported.append)
            assert denoised.shape == ref.shape
            assert denoised.dtype == torch.bfloat16
            assert torch.isfinite(denoised).all()
            assert sum(steps_reported) == len(KUKKIRI_SIGMAS) - 1
            outputs.append(denoised)
        finally:
            model.close()

    # Resident and streamed BlockStore must produce identical denoised latents
    assert torch.allclose(outputs[0].float(), outputs[1].float(), atol=1e-3, rtol=1e-3)


@MPS_REQUIRED
def test_conv_video_decoder_and_causal_video_autoencoder_roundtrip_on_mps(tmp_path: Path) -> None:
    """Build a synthetic CausalVideoAutoencoder checkpoint matching Kukkiri's exact schema,
    load via load_video_encoder / load_video_decoder, and verify untiled & tiled MPS decode."""
    device = torch.device("mps")
    torch.manual_seed(42)

    encoder_blocks = [
        ["res_x", {"num_layers": 1}],
        ["compress_space_res", {"multiplier": 2}],
        ["compress_time_res", {"multiplier": 2}],
        ["compress_all_res", {"multiplier": 2}],
        ["compress_all_res", {"multiplier": 1}],
    ]
    decoder_blocks = [
        ["res_x", {"num_layers": 1}],
        ["compress_space", {"multiplier": 2}],
        ["compress_time", {"multiplier": 2}],
        ["compress_all", {"multiplier": 1}],
        ["compress_all", {"multiplier": 2}],
        ["res_x", {"num_layers": 1}],
    ]
    config = {
        "vae": {
            "_class_name": "CausalVideoAutoencoder",
            "in_channels": 3,
            "out_channels": 3,
            "dims": 3,
            "latent_channels": 16,
            "patch_size": 4,
            "latent_log_var": "uniform",
            "encoder_base_channels": 16,
            "decoder_base_channels": 16,
            "encoder_blocks": encoder_blocks,
            "decoder_blocks": decoder_blocks,
            "causal_decoder": False,
            "timestep_conditioning": False,
            "norm_layer": "pixel_norm",
            "spatial_padding_mode": "zeros",
        }
    }

    enc = VideoEncoder(
        in_channels=3,
        out_channels=16,
        encoder_blocks=encoder_blocks,
        patch_size=4,
    )
    dec = ConvVideoDecoder(
        in_channels=16,
        out_channels=3,
        decoder_blocks=decoder_blocks,
        patch_size=4,
        base_channels=16,
        causal=False,
    )

    state: dict[str, torch.Tensor] = {}
    for k, v in enc.state_dict().items():
        if k.startswith("per_channel_statistics."):
            state[k] = v.to(torch.bfloat16)
        else:
            state[f"encoder.{k}"] = v.to(torch.bfloat16)
    for k, v in dec.state_dict().items():
        if not k.startswith("per_channel_statistics."):
            state[f"decoder.{k}"] = v.to(torch.bfloat16)
    state["per_channel_statistics.mean-of-means"] = torch.zeros(16, dtype=torch.bfloat16)
    state["per_channel_statistics.std-of-means"] = torch.ones(16, dtype=torch.bfloat16)

    vae_path = tmp_path / "kiyo-ltx-v1-vae.safetensors"
    save_file(state, str(vae_path), metadata={"config": json.dumps(config)})

    loaded_enc = load_video_encoder(vae_path, device)
    loaded_dec = load_video_decoder(vae_path, vae_path, device)
    assert isinstance(loaded_dec, ConvVideoDecoder)

    # 17 input frames -> (17 - 1) / 8 + 1 = 3 latent frames; 64x64 -> 2x2 latent spatial
    video = torch.randn((1, 3, 17, 64, 64), device=device, dtype=torch.bfloat16).clamp(-1, 1)
    with torch.inference_mode():
        latent = loaded_enc(video)
        assert latent.shape == (1, 16, 3, 2, 2)
        assert torch.isfinite(latent).all()

        # Untiled decode
        decoded_full = decode_latent(loaded_dec, latent, free_bytes=4 << 30, generator=None)
        assert decoded_full.shape == video.shape
        assert decoded_full.dtype == latent.dtype
        assert torch.isfinite(decoded_full).all()

        # Forced temporal tiling (tiny free_bytes) should match exact shape & stay finite
        decoded_tiled = decode_latent(loaded_dec, latent, free_bytes=1, generator=None)
        assert decoded_tiled.shape == video.shape
        assert torch.isfinite(decoded_tiled).all()
        assert torch.allclose(decoded_tiled.float(), decoded_full.float(), atol=0.15, rtol=0.15)


def test_kukkiri_model_files_downloads_and_cli_no_protection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(model_files, "is_frozen", lambda: True)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)

    for variant in KUKKIRI_LTX_MODELS:
        assert is_kukkiri_model(variant)
        names = model_files.bundle_names(variant, fast=False)
        assert len(names) == 4
        assert names[0] == "ltx-2.5-22b-distilled-transformer-int8.safetensors"
        assert names[1] == "kiyo-ltx-v1-vae.safetensors"
        assert names[2] == "kiyo-ltx-v1-prompt.safetensors"
        assert names[3].endswith("-lora.safetensors")

        assert not model_files.needs_license(tmp_path, variant, fast=False)
        missing = model_files.missing_downloads(tmp_path, variant, fast=False)
        assert len(missing) == 4
        assert all(item.repo_id == KUKKIRI_HF_REPO for item in missing)
        assert all(item.remote_path for item in missing)

        sources_direct, remote = downloads._sources_for_file(missing[0], mirror_first=False)
        assert sources_direct == (downloads.KUKKIRI_DOWNLOAD_URL, downloads.KUKKIRI_MIRROR_URL)
        assert remote == missing[0].remote_path

        sources_mirror, _ = downloads._sources_for_file(missing[0], mirror_first=True)
        assert sources_mirror == (downloads.KUKKIRI_MIRROR_URL, downloads.KUKKIRI_DOWNLOAD_URL)

    monkeypatch.setenv("HF_ENDPOINT", "https://custom-hf.example.com/")
    sources_custom, _ = downloads._sources_for_file(
        model_files.missing_downloads(tmp_path, "kukkiri-v1.2", fast=False)[0], mirror_first=False
    )
    assert sources_custom[0] == f"https://custom-hf.example.com/{KUKKIRI_HF_REPO}/resolve/main"

    for spec in kukkiri_bundle_specs("kukkiri-v1.2"):
        (tmp_path / spec.local_name).write_bytes(b"ok")

    bundle = model_files.LtxModelFiles.from_dir(tmp_path, "kukkiri-v1.2", fast=False, strength=0.85)
    assert bundle.transformer == tmp_path / "ltx-2.5-22b-distilled-transformer-int8.safetensors"
    assert bundle.vae == tmp_path / "kiyo-ltx-v1-vae.safetensors"
    assert bundle.tuned_decoder == bundle.vae
    assert bundle.prompt == tmp_path / "kiyo-ltx-v1-prompt.safetensors"
    assert bundle.lora == tmp_path / "kiyo-ltx-v1.2-lora.safetensors"
    assert bundle.lora_strength == 0.85

    parser = build_parser()
    args = parser.parse_args(
        ["--input", "in.mp4", "--output", "out.mp4", "--restoration-model-name", "kukkiri-v1.2", "--ltx-strength", "0.85"]
    )
    assert args.restoration_model_name == "kukkiri-v1.2"
    assert args.ltx_strength == 0.85


def test_kukkiri_locales_complete_across_all_five_languages() -> None:
    required_keys = [
        "ltx_strength",
        "tip_ltx_strength",
        *(f"ltx_model_{m}" for m in KUKKIRI_LTX_MODELS),
        *(f"model_ltx_{m}" for m in KUKKIRI_LTX_MODELS),
        *(f"tip_model_ltx_{m}" for m in KUKKIRI_LTX_MODELS),
    ]
    for name, table in (("en", EN), ("zh", ZH), ("ja", JA), ("ko", KO), ("th", TH)):
        missing = [k for k in required_keys if k not in table]
        assert not missing, f"Locale {name} missing Kukkiri keys: {missing}"


def test_kukkiri_gui_state_download_flow_and_preset_migration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(ltx_models_module, "protection_available", lambda: False)

    state = ltx_models_module.read_install_state(tmp_path, "auto", "auto")
    assert not state.downloadable
    for variant in KUKKIRI_LTX_MODELS:
        assert state.can_download(variant)
        assert state.usable(variant, False)
        assert (
            ltx_models_module.run_unavailable_reason(state, variant, False, AcceleratorVendor.APPLE, trial=False)
            == "model_ltx_not_downloaded"
        )
        assert not ltx_models_module.license_missing(tmp_path, variant, False, "auto", "auto")

    if sys.platform == "darwin":
        assert not ltx_models_module.trial_only(state)

    kukkiri_settings = replace(AppSettings(), restoration_model="ltx", ltx_model="kukkiri-v1.2", ltx_strength=0.9)
    jobs = [JobItem(path=Path("clip.mp4"))]

    blocked_missing = start_blocker(
        kukkiri_settings,
        jobs,
        ltx_ready=False,
        ltx_runs_on_this_pc=True,
        ltx_downloadable=state.can_download("kukkiri-v1.2"),
        dlss5_installed=lambda: True,
        ltx_license=lambda: read_ltx_license(tmp_path, kukkiri_settings),
    )
    assert blocked_missing == StartBlocked(StartBlock.DOWNLOAD_LTX)

    monkeypatch.setattr(ltx_models_module, "license_blocked", lambda: True)
    monkeypatch.setattr(ltx_models_module, "license_missing", lambda *_args: True)
    assert read_ltx_license(tmp_path, kukkiri_settings) is LtxLicense.USABLE
    blocked_ready = start_blocker(
        kukkiri_settings,
        jobs,
        ltx_ready=True,
        ltx_runs_on_this_pc=True,
        ltx_downloadable=True,
        dlss5_installed=lambda: True,
        ltx_license=lambda: read_ltx_license(tmp_path, kukkiri_settings),
    )
    assert blocked_ready is None

    assert video_session_key(kukkiri_settings) != video_session_key(replace(kukkiri_settings, ltx_strength=1.2))

    if sys.platform == "darwin":
        migrated = _migrate_preset_dict({"restoration_model": "ltx", "ltx_model": "distilled2"})
        assert migrated["ltx_model"] == "kukkiri-v1.2"


def test_kukkiri_settings_panel_controls_and_roundtrip(tk_root, tmp_path: Path, user_config_dir, monkeypatch) -> None:
    from factories import CallsAtOnce
    from jasna.gui.ltx_models import LtxModels
    from jasna.gui.models import PresetManager
    from jasna.gui.settings_panel import SettingsPanel

    monkeypatch.setattr(ltx_models_module, "protection_available", lambda: False)
    models = LtxModels(tmp_path / "ltx", CallsAtOnce(), lambda: None)
    panel = SettingsPanel(tk_root, PresetManager(), ltx_models=models)
    section = panel._model_section
    section.set_gpu_support(vendor=AcceleratorVendor.APPLE, blackwell=False)

    section._cards["ltx"].radio.invoke()
    section.layout("advanced", standard=False, ltx=True)

    settings = panel.get_settings()
    if sys.platform == "darwin":
        assert settings.ltx_model == "kukkiri-v1.2"
        assert settings.ltx_trial is False
        assert section._strength_row.winfo_manager()
        assert not section._fast_row.winfo_manager()
        assert all(not row.winfo_manager() for row in section._vae_rows)

    custom = replace(settings, restoration_model="ltx", ltx_model="kukkiri-v1.1", ltx_strength=0.85)
    section.apply(custom)
    collected = panel.get_settings()
    assert collected.ltx_model == "kukkiri-v1.1"
    assert collected.ltx_strength == pytest.approx(0.85)
