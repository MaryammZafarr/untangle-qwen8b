import os

# the tiny test model runs in full precision on the CPU; set before the package reads its settings
os.environ.setdefault("UQ8_DTYPE", "float32")
os.environ.setdefault("UQ8_DEVICE_MAP", "cpu")

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

import synthetic
from pipeline import run, stage_env
from untangle_qwen8b import files, paths
from untangle_qwen8b.model import load
from untangle_qwen8b.settings import MODELS, DatasetSpec

# a 6-layer, width-64 Qwen3-VL with random weights and the real 8B token ids, processor and generation config
TINY = MODELS["tiny"]


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, DatasetSpec]:
    """Root folder and pinned spec of a 6-scene synthetic Objects-VQA."""
    root = tmp_path_factory.mktemp("data")
    return root, synthetic.build(root)


@pytest.fixture(scope="session")
def processor_dir() -> Path:
    """The real processor, tokenizer and config files of the pinned 8B model (no weights), downloaded once."""
    return load.download(MODELS["qwen8b"], paths.CACHE / "processor_qwen8b", weights=False)


@pytest.fixture(scope="session")
def tiny_dir(processor_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    real = Qwen3VLConfig.from_pretrained(processor_dir)
    text = real.text_config.to_dict()
    text.update({"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 6, "num_attention_heads": 4,
                 "num_key_value_heads": 2, "head_dim": 16, "dtype": "float32"})
    # the three M-RoPE sections must add up to half the head size
    text["rope_parameters"] = {**text["rope_parameters"], "mrope_section": [4, 2, 2]}
    vision = real.vision_config.to_dict()
    vision.update({"depth": 4, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64,
                   "deepstack_visual_indexes": [0, 1, 2], "dtype": "float32"})
    config = Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=real.image_token_id,
                           video_token_id=real.video_token_id, vision_start_token_id=real.vision_start_token_id,
                           vision_end_token_id=real.vision_end_token_id, tie_word_embeddings=False)
    torch.manual_seed(0)
    folder = tmp_path_factory.mktemp("models") / "tiny"
    Qwen3VLForConditionalGeneration(config).save_pretrained(folder)
    # the real processor files and generation config, but not the real model config or its weight index
    shutil.copytree(processor_dir, folder, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("config.json", "*.index.json", ".cache"))
    return folder


@pytest.fixture(scope="session")
def tiny(tiny_dir: Path):
    """The tiny model and the real processor, loaded through the package's own loader."""
    return load.load(TINY, tiny_dir)


@pytest.fixture(scope="session")
def pipeline(tiny_dir: Path, synthetic_data, tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """One results folder that the Kaggle modes fill in order, as the real sessions do."""
    tmp = tmp_path_factory.mktemp("pipeline")
    return SimpleNamespace(tmp=tmp, results=tmp / "results", env=stage_env(tmp, tiny_dir.parent, synthetic_data[0]))


def run_mode(p: SimpleNamespace, mode: str) -> SimpleNamespace:
    run("untangle_qwen8b.stages.run", p.env, "--mode", mode, "--model", "tiny")
    return p


@pytest.fixture(scope="session")
def layers_run(pipeline):
    return run_mode(pipeline, "layers")


@pytest.fixture(scope="session")
def editors_run(layers_run):
    return run_mode(layers_run, "editors")


@pytest.fixture(scope="session")
def sae_run(editors_run):
    return run_mode(editors_run, "sae")


@pytest.fixture(scope="session")
def test_run(sae_run):
    """Freeze stage 3's proposal (with k = 4, so the per-fold ranking runs) and run the test on three folds."""
    run("untangle_qwen8b.analysis.select", sae_run.env, str(sae_run.results), "--model", "tiny")
    proposal = files.read_json(sae_run.tmp / "analysis" / "stats" / "frozen_proposal_tiny.json")
    frozen = sae_run.tmp / "frozen_tiny_objects.json"
    files.write_json(frozen, {**proposal, "k": 4, "alpha": 0.5})
    sae_run.env = {**sae_run.env, "UQ8_FROZEN": str(frozen), "UQ8_FOLDS": "3"}
    return run_mode(sae_run, "test")
