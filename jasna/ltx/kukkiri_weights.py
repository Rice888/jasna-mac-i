"""Kukkiri (treehog2/kukkiri) open-weights LTX-2.5 model registry and on-load LoRA merger.

Provides open-weights, plaintext Lightricks LTX-2.5 22B mosaic restoration models
published at ``https://huggingface.co/treehog/kukkiri`` (LTX-2.x Community License):

- Shared base INT8 transformer (``ltx-2.5-22b-distilled-transformer-int8.safetensors``)
- Shared CausalVideoAutoencoder VAE (``kiyo-ltx-v1-vae.safetensors``)
- Shared pre-encoded prompt embedding (``kiyo-ltx-v1-prompt.safetensors``)
- Per-version restoration LoRA adapter (``kiyo-ltx-v1.2-lora.safetensors``, v1.1, v1)

``KukkiriTransformerHandle`` presents these files through the exact same reader interface
as Jasna's native ``_PlaintextHandle`` (normalizing ``model.diffusion_model.*`` and
``transformer_blocks.N.*`` keys, injecting ``prompt_context``, synthesizing Kukkiri's
``sigmas=[1.0, 0.725, 0.0]`` / ``position_fps=30.0`` metadata, and merging LoRA weights
into per-row INT8 tensors on the fly with <250 MB transient overhead).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

KUKKIRI_HF_REPO = "treehog/kukkiri"
KUKKIRI_LTX_MODELS: tuple[str, ...] = ("kukkiri-v1.2", "kukkiri-v1.1", "kukkiri-v1")
KUKKIRI_DEFAULT_MODEL = "kukkiri-v1.2"
KUKKIRI_SIGMAS = (1.0, 0.725, 0.0)
KUKKIRI_POSITION_FPS = 30.0

_DIFFUSION_PREFIX = "model.diffusion_model."
_LORA_PREFIX = "diffusion_model."

_TORCH_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


@dataclass(frozen=True)
class KukkiriFileSpec:
    local_name: str
    remote_path: str
    size_bytes: int
    sha256: str


KUKKIRI_TRANSFORMER_FILE = KukkiriFileSpec(
    local_name="ltx-2.5-22b-distilled-transformer-int8.safetensors",
    remote_path="shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors",
    size_bytes=13_364_075_432,
    sha256="43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09",
)
KUKKIRI_VAE_FILE = KukkiriFileSpec(
    local_name="kiyo-ltx-v1-vae.safetensors",
    remote_path="ltx-v1/kiyo-ltx-v1-vae.safetensors",
    size_bytes=1_452_269_922,
    sha256="685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d",
)
KUKKIRI_PROMPT_FILE = KukkiriFileSpec(
    local_name="kiyo-ltx-v1-prompt.safetensors",
    remote_path="ltx-v1/kiyo-ltx-v1-prompt.safetensors",
    size_bytes=8_388_704,
    sha256="46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511",
)

KUKKIRI_LORA_FILES: dict[str, KukkiriFileSpec] = {
    "kukkiri-v1.2": KukkiriFileSpec(
        local_name="kiyo-ltx-v1.2-lora.safetensors",
        remote_path="ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors",
        size_bytes=1_308_756_368,
        sha256="78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4",
    ),
    "kukkiri-v1.1": KukkiriFileSpec(
        local_name="kiyo-ltx-v1.1-lora.safetensors",
        remote_path="ltx-v1.1/kiyo-ltx-v1.1-lora.safetensors",
        size_bytes=1_308_756_368,
        sha256="607b75857810ce3fdcdf74947bb039f0ddcccbd72f9bfee5770e04e979795d57",
    ),
    "kukkiri-v1": KukkiriFileSpec(
        local_name="kiyo-ltx-v1-lora.safetensors",
        remote_path="ltx-v1/kiyo-ltx-v1-lora.safetensors",
        size_bytes=1_308_756_832,
        sha256="806ea78fcfdd09db0623f5f8f009606be472cb383c51359aa7d732308c3b10ce",
    ),
}

KUKKIRI_ALL_FILES: dict[str, KukkiriFileSpec] = {
    spec.local_name: spec
    for spec in (
        KUKKIRI_TRANSFORMER_FILE,
        KUKKIRI_VAE_FILE,
        KUKKIRI_PROMPT_FILE,
        *KUKKIRI_LORA_FILES.values(),
    )
}


def is_kukkiri_model(model: str) -> bool:
    return model in KUKKIRI_LORA_FILES


def kukkiri_bundle_specs(model: str) -> tuple[KukkiriFileSpec, ...]:
    """Return ``(transformer, vae, prompt, lora)`` file specs for a Kukkiri LTX model."""
    return (
        KUKKIRI_TRANSFORMER_FILE,
        KUKKIRI_VAE_FILE,
        KUKKIRI_PROMPT_FILE,
        KUKKIRI_LORA_FILES[model],
    )


def _normalize_transformer_key(raw_key: str) -> str:
    key = raw_key.removeprefix(_DIFFUSION_PREFIX)
    if key.startswith("transformer_blocks."):
        return "blocks." + key.removeprefix("transformer_blocks.")
    return key


def _lora_key_to_normalized_stem(lora_a_key: str) -> str:
    stem = lora_a_key.removeprefix(_LORA_PREFIX).removeprefix(_DIFFUSION_PREFIX)
    stem = stem.removesuffix(".lora_A.weight")
    if stem.startswith("transformer_blocks."):
        return "blocks." + stem.removeprefix("transformer_blocks.")
    return stem


class KukkiriTransformerHandle:
    """``safe_open``-compatible reader over Kukkiri's base INT8 LTX-2.5 transformer,
    prompt embedding, and LoRA adapter, merging LoRA deltas on-the-fly into INT8."""

    def __init__(
        self,
        transformer_path: Path,
        prompt_path: Path,
        lora_path: Path | None = None,
        *,
        lora_strength: float = 1.0,
        merge_device: torch.device | None = None,
    ) -> None:
        from safetensors import safe_open

        self._transformer_path = Path(transformer_path)
        self._prompt_path = Path(prompt_path)
        self._lora_path = Path(lora_path) if lora_path is not None else None
        self._lora_strength = float(lora_strength)
        self._merge_device = merge_device if merge_device is not None else torch.device("cpu")

        self._source = safe_open(str(self._transformer_path), framework="pt", device="cpu")
        self._prompt = safe_open(str(self._prompt_path), framework="pt", device="cpu")
        self._lora = (
            safe_open(str(self._lora_path), framework="pt", device="cpu")
            if self._lora_path is not None and self._lora_strength != 0.0
            else None
        )
        self._norm_to_raw: dict[str, str] = {}
        self._offset_norm_keys: list[str] = []
        self._lora_pairs: dict[str, tuple[str, str, str | None]] = {}
        self._merged_cache: dict[str, torch.Tensor] = {}

    def __enter__(self) -> KukkiriTransformerHandle:
        self._source.__enter__()
        self._prompt.__enter__()
        if self._lora is not None:
            self._lora.__enter__()

        for raw_key in self._source.offset_keys():
            norm_key = _normalize_transformer_key(raw_key)
            self._norm_to_raw[norm_key] = raw_key
            self._offset_norm_keys.append(norm_key)

        if self._lora is not None:
            lora_keys = set(self._lora.keys())
            for key in sorted(lora_keys):
                if not key.endswith(".lora_A.weight"):
                    continue
                b_key = key[:-len(".lora_A.weight")] + ".lora_B.weight"
                if b_key not in lora_keys:
                    raise RuntimeError(f"Kukkiri LoRA adapter is missing partner key {b_key}")
                alpha_key = key[:-len(".lora_A.weight")] + ".alpha"
                stem = _lora_key_to_normalized_stem(key)
                if f"{stem}.weight" in self._norm_to_raw and f"{stem}.weight_scale" in self._norm_to_raw:
                    self._lora_pairs[stem] = (key, b_key, alpha_key if alpha_key in lora_keys else None)
            if not self._lora_pairs:
                raise RuntimeError(f"Kukkiri LoRA adapter {self._lora_path} matched no transformer layers")
            logger.info(
                "Kukkiri LTX: merging %d LoRA layers (strength=%.2f) on %s",
                len(self._lora_pairs),
                self._lora_strength,
                self._merge_device,
            )
        return self

    def __exit__(self, *exc) -> None:
        self._merged_cache.clear()
        try:
            if self._lora is not None:
                self._lora.__exit__(*exc)
        finally:
            try:
                self._prompt.__exit__(*exc)
            finally:
                self._source.__exit__(*exc)

    def keys(self) -> list[str]:
        return [*self._offset_norm_keys, "prompt_context"]

    def offset_keys(self) -> list[str]:
        return [*self._offset_norm_keys, "prompt_context"]

    def metadata(self) -> dict[str, str]:
        base_meta = dict(self._source.metadata() or {})
        base_meta["sigmas"] = json.dumps(list(KUKKIRI_SIGMAS))
        base_meta["stg_scale"] = "0.0"
        base_meta["position_fps"] = str(KUKKIRI_POSITION_FPS)
        return base_meta

    def tensor_specs(self) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
        specs: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}
        for norm_key, raw_key in self._norm_to_raw.items():
            sl = self._source.get_slice(raw_key)
            specs[norm_key] = (_TORCH_DTYPES[sl.get_dtype()], tuple(sl.get_shape()))
        prompt_key = self._prompt_tensor_key()
        psl = self._prompt.get_slice(prompt_key)
        specs["prompt_context"] = (torch.bfloat16, tuple(psl.get_shape()))
        return specs

    def _prompt_tensor_key(self) -> str:
        keys = list(self._prompt.keys())
        if "video_encoding" in keys:
            return "video_encoding"
        if "prompt_context" in keys:
            return "prompt_context"
        raise KeyError(f"Prompt file {self._prompt_path} has neither 'video_encoding' nor 'prompt_context'")

    def _lora_stem_for(self, name: str) -> str | None:
        if not self._lora_pairs:
            return None
        if name.endswith(".weight"):
            stem = name[:-len(".weight")]
            return stem if stem in self._lora_pairs else None
        if name.endswith(".weight_scale"):
            stem = name[:-len(".weight_scale")]
            return stem if stem in self._lora_pairs else None
        return None

    def _merge_layer(self, stem: str) -> tuple[torch.Tensor, torch.Tensor]:
        a_key, b_key, alpha_key = self._lora_pairs[stem]
        dev = self._merge_device
        w_key = f"{stem}.weight"
        sc_key = f"{stem}.weight_scale"
        with torch.inference_mode():
            base_q = self._source.get_tensor(self._norm_to_raw[w_key]).to(dev, torch.float32)
            base_sc = self._source.get_tensor(self._norm_to_raw[sc_key]).to(dev, torch.float32)
            lora_a = self._lora.get_tensor(a_key).to(dev, torch.float32)
            lora_b = self._lora.get_tensor(b_key).to(dev, torch.float32)
            scale = self._lora_strength
            if alpha_key is not None:
                alpha = float(self._lora.get_tensor(alpha_key).float().item())
                scale = scale * (alpha / float(lora_a.shape[0]))
            full = base_q * base_sc[:, None] + (lora_b @ lora_a) * scale
            new_sc = full.abs().amax(dim=1).clamp_min(1e-12) / 127.0
            new_q = (full / new_sc[:, None]).round().clamp(-127, 127).to(torch.int8)
            return new_q.cpu(), new_sc.cpu()

    def get_tensor(self, name: str) -> torch.Tensor:
        if name == "prompt_context":
            return self._prompt.get_tensor(self._prompt_tensor_key()).to(torch.bfloat16)
        cached = self._merged_cache.pop(name, None)
        if cached is not None:
            return cached
        stem = self._lora_stem_for(name)
        if stem is not None:
            new_q, new_sc = self._merge_layer(stem)
            w_key = f"{stem}.weight"
            sc_key = f"{stem}.weight_scale"
            if name == w_key:
                self._merged_cache[sc_key] = new_sc
                return new_q
            self._merged_cache[w_key] = new_q
            return new_sc
        return self._source.get_tensor(self._norm_to_raw[name])

    def get_tensor_into(self, name: str, destination: torch.Tensor) -> None:
        destination.copy_(self.get_tensor(name))

    def read_tensors_into(self, group_names, groups) -> None:
        for names, destinations in zip(group_names, groups, strict=True):
            if tuple(destinations) != tuple(names):
                raise ValueError("tensor group does not match its declared names")
            for name, destination in destinations.items():
                self.get_tensor_into(name, destination)
