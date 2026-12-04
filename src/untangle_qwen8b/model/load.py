"""Download and load Qwen3-VL at its pinned revision, in the precision Study 3 used."""

import os
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from untangle_qwen8b import paths
from untangle_qwen8b.settings import DTYPE, ModelSpec

PROCESSOR_FILES = ["*.json", "*.txt", "*.jinja", "tokenizer*"]


def download(spec: ModelSpec, dest: Path | None = None, weights: bool = True) -> Path:
    """Fetch the pinned snapshot (or only its processor and config files) and return its folder."""
    from huggingface_hub import snapshot_download

    dest = dest or paths.MODELS / spec.name
    patterns = PROCESSOR_FILES + (["*.safetensors"] if weights else [])
    snapshot_download(spec.repo, revision=spec.revision, local_dir=str(dest), allow_patterns=patterns)
    return dest


def load(spec: ModelSpec, folder: Path | None = None) -> tuple[Qwen3VLForConditionalGeneration, AutoProcessor]:
    """The frozen model in eval mode and its processor; every weight must have the requested dtype."""
    folder = folder or paths.MODELS / spec.name
    dtype = getattr(torch, DTYPE)
    device_map = os.environ.get("UQ8_DEVICE_MAP", spec.device_map)
    model = Qwen3VLForConditionalGeneration.from_pretrained(folder, dtype=dtype, device_map=device_map)
    model.eval()
    model.requires_grad_(False)
    # transformers 5 can build the language part in the config's dtype (bfloat16), so this is checked, not assumed
    kinds = {p.dtype for p in model.parameters()}
    assert kinds == {dtype}, f"model loaded with weights in {kinds}, wanted {dtype}"
    text = model.config.text_config
    assert (text.hidden_size, text.num_hidden_layers) == (spec.width, spec.layers), (
        f"{spec.name} should have width {spec.width} and {spec.layers} layers, found {text.hidden_size} and {text.num_hidden_layers}")
    return model, AutoProcessor.from_pretrained(folder)


def decoder_layers(model: Qwen3VLForConditionalGeneration) -> torch.nn.ModuleList:
    return model.model.language_model.layers
