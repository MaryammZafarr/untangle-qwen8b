"""Every pinned value of the replication in one place.

Sources: the team's frozen rules (part2/RULES.md in Mohidali2005/seeing-through-the-clutter) and the 8B notes
pre-registered in this repo's README. The CPU tests shrink a few values through UQ8_* environment variables.
"""

import os
from dataclasses import dataclass

# the team repo commit whose rules, folds and scorer this replication follows
TEAM_REPO = "Mohidali2005/seeing-through-the-clutter"
TEAM_COMMIT = "b711be2129aaa3807f37ebbb514ea00ac9aea292"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str
    device_map: str
    # model copies run side by side, one per GPU; a model split over both GPUs has one copy
    copies: int
    width: int
    layers: int
    # task slots of the partitioned SAE and slot counts of the plain SAEs (README note 3)
    sae_task: int
    plain_sizes: tuple[int, ...]


MODELS = {
    "qwen8b": ModelSpec(
        name="qwen8b",
        repo="Qwen/Qwen3-VL-8B-Instruct",
        revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        device_map="auto",
        copies=1,
        width=4096,
        layers=36,
        sae_task=6144,
        plain_sizes=(6144, 12288),
    ),
    # the bridge run only fits the cheap editors on 4B; its SAE sizes are the team's, kept for completeness
    "qwen4b": ModelSpec(
        name="qwen4b",
        repo="Qwen/Qwen3-VL-4B-Instruct",
        revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
        device_map="cuda:0",
        copies=2,
        width=2560,
        layers=36,
        sae_task=4096,
        plain_sizes=(4096, 8192),
    ),
    # the CPU test model: random weights, the real 8B token ids and processor, built by tests/conftest.py
    "tiny": ModelSpec(
        name="tiny",
        repo="built by tests/conftest.py",
        revision="none",
        device_map="cpu",
        copies=2,
        width=64,
        layers=6,
        sae_task=96,
        plain_sizes=(96, 192),
    ),
}

# Part 1's plain accuracies per version on all 500 scenes (team repo analysis/stats/swap_qwen8b_objects.md), the
# fallback cross-run check of README note 6 when the per-picture Part 1 answers are not available
PART1_ACCURACY = {
    "qwen8b": {"clean": 98.2, "random_objects": 92.8, "lookalikes": 35.4, "text_traps": 79.8, "everything": 22.8},
}
PART1_TOLERANCE_POINTS = 1.0

# context for "why did one model gain more": plain accuracies (%) and Part 1's share of the clean gap won back by
# restoring the untouched squares, all 500 scenes (team repo: analysis/stats/swap_qwen8b_objects.md, and for 4B
# part2/analysis/checks/kaggle_ceiling_01.md and MEMORY.md section 5.3)
PART1_CONTEXT = {
    "qwen4b": {"clean": 97.2, "random_objects": 89.6, "lookalikes": 31.0, "text_traps": 57.0, "everything": 12.4, "B_share": 57.5},
    "qwen8b": {"clean": 98.2, "random_objects": 92.8, "lookalikes": 35.4, "text_traps": 79.8, "everything": 22.8, "B_share": 67.9},
}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    hf_repo: str
    folder: str
    prefill: str
    classes: tuple[str, ...]
    versions: tuple[str, ...]
    # md5 of metadata.csv and sha256 of all image bytes in metadata order: these bind the data, whatever the revision
    metadata_md5: str
    images_sha256: str
    # sha256 of every image's decoded RGB pixels in metadata order: binds a rebuilt copy, whose PNG compression can
    # differ with the zlib that Pillow was built with (Kaggle's Linux wheel and the Windows wheel compress differently)
    pixels_sha256: str | None = None
    # set once the first download resolves it; None means the latest revision, which the hashes must still match
    hf_revision: str | None = None

    @property
    def archive(self) -> str:
        return f"{self.folder}.zip"


OBJECTS = DatasetSpec(
    name="objects",
    hf_repo="atml-shapes-vqa/objects-vqa",
    folder="objects_vqa",
    prefill="apple:",
    classes=("apple", "cat", "dog", "car"),
    versions=("clean", "random_objects", "lookalikes", "text_traps", "everything"),
    metadata_md5="65431e98ba8ffef8f1adeee0658965fe",
    images_sha256="56ad0544bd8a10e280f72c7ee68689a3c1b880a07d0b5bf1e238b501ea5251b5",
    # from the build whose bytes match images_sha256; Kaggle's rebuild gives the same pixels (checked 2026-12-08)
    pixels_sha256="d599b0193d3839be40d467d4a1774752258f9845a626b9650f37ccbd42711b81",
)


@dataclass(frozen=True)
class ScorerSpec:
    # the dataset's official scorer; both sources must give exactly these bytes
    sha256: str = "f221f5483ea7ef6fd8a70b22f957e8186621e9e216d5fbdf031dafec26d652b0"
    hf_filename: str = "vqa_scoring.py"
    mirror_url: str = f"https://raw.githubusercontent.com/{TEAM_REPO}/{TEAM_COMMIT}/scripts/vqa_scoring.py"


SCORER = ScorerSpec()


@dataclass(frozen=True)
class GeneratorSpec:
    # the dataset's own generator and font at the pinned team commit; its output must match the dataset's pinned hashes
    script_url: str = f"https://raw.githubusercontent.com/{TEAM_REPO}/{TEAM_COMMIT}/scripts/generate_objects_dataset.py"
    script_sha256: str = "4b377d3d6750982e6ad45ccdc66476e63f7501364742fe6829aee45d131b5666"
    font_url: str = f"https://raw.githubusercontent.com/{TEAM_REPO}/{TEAM_COMMIT}/assets/noto-emoji/NotoColorEmoji.ttf"
    font_sha256: str = "15671215ab769fdc7162a045d56fd7d7e477c51b04e6b3c761d914d8fdd6cc44"
    seed: int = 42
    scenes: int = 500


GENERATOR = GeneratorSpec()

# picture geometry: Qwen3-VL turns a 512 px picture into a 16 x 16 grid of image tokens, one per 32 px square
IMAGE_SIZE = 512
SQUARE = 32
GRID = IMAGE_SIZE // SQUARE
TOKENS = GRID * GRID
PATCH = 16

DTYPE = os.environ.get("UQ8_DTYPE", "float16")
MAX_NEW_TOKENS = 64


def _int_env(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


@dataclass(frozen=True)
class Protocol:
    seed: int = 0
    chunk: int = 20
    # 10,000 bootstrap resamples over scenes for every 95% range
    boot: int = 10_000
    folds: int = 5
    fold_seed: int = 0
    # pictures per run that get the engine and hook checks
    check_pictures: int = 20

    # stage 1a: clean notes at one layer only; the layer rule of README note 2
    sweep_layers: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 16, 20, 24, 28)
    layer_share_floor: float = 0.90

    # README note 4: cached log p against a full forward pass on the GPU, and on the CPU in fp32
    engine_max_gap: float = 0.05
    engine_mean_gap: float = 0.005
    engine_cpu_gap: float = 1e-5

    # rule 9.5: cheap editors
    ablate_k: tuple[int, ...] = (1, 4, 16, 64)
    ridge_ranks: tuple[int, ...] = (16, 64, 256)
    ridge_strengths: tuple[float, ...] = (1e-3, 1e-2, 1e-1)
    mlp_hidden: int = 2048
    mlp_lr: float = 1e-4
    batch: int = 4096
    max_epochs: int = 50
    patience: int = 3
    # rule 9.4: a quiet editor's mean edit on clean tokens stays below this share of the background leak
    quiet: float = 0.05

    # rule 9.6: autoencoders (task sizes come from the ModelSpec)
    sae_k: int = 32
    sae_lr: float = 2e-4
    clutter_sizes: tuple[int, ...] = (128, 256)
    l1_grid: tuple[float, ...] = (3e-4, 1e-3, 3e-3)
    lambda_inv: float = 1.0
    lambda_aux: float = 1 / 32
    aux_k: int = 512
    dead_steps: int = 100
    inv_warmup: float = 0.1

    # rules 9.7 and 9.8: ranking and the sweep
    rank_check: int = 16
    sweep_k: tuple[int | str, ...] = (1, 4, 16, 64, "all")
    sweep_alpha: tuple[float, ...] = (0.0, 0.5, -0.5)

    # Kaggle stops a session at 12 h: no new stage after the first limit, no new chunk after the second
    stage_deadline_h: float = 10.0
    chunk_deadline_h: float = 11.0


def protocol() -> Protocol:
    """The protocol with the few values the CPU tests are allowed to shrink (the tiny model has 6 layers)."""
    base = Protocol()
    layers = os.environ.get("UQ8_SWEEP_LAYERS")
    return Protocol(
        chunk=_int_env("UQ8_CHUNK", base.chunk),
        max_epochs=_int_env("UQ8_MAX_EPOCHS", base.max_epochs),
        boot=_int_env("UQ8_BOOT", base.boot),
        check_pictures=_int_env("UQ8_CHECK_PICTURES", base.check_pictures),
        folds=_int_env("UQ8_FOLDS", base.folds),
        sweep_layers=tuple(int(v) for v in layers.split(",")) if layers else base.sweep_layers,
    )


PROTOCOL = protocol()


@dataclass(frozen=True)
class BridgeCriteria:
    """README note 5: what the bridge run on 4B must show against the team's stage 2 (validation scenes)."""

    # pictures: the plain rows and the oracle must land within this many pictures of the team's counts
    picture_slack: int = 3
    # or, when the team's per-picture answers are available, agree on at least this share of pictures
    answer_agreement: float = 0.99
    team_correct: tuple[tuple[str, int, int], ...] = (("clean", 74, 75), ("nothing", 145, 300), ("oracle", 295, 300))
    team_settings: tuple[tuple[str, str], ...] = (("lin_a", "k=1"), ("lin_b", "rank=16 strength=0.1"))
    # 95% ranges of the gain over A in accuracy points
    team_ranges: tuple[tuple[str, float, float], ...] = (("lin_a", -10.3, -4.3), ("lin_b", 1.3, 7.3), ("mlp", 29.7, 41.7))


BRIDGE = BridgeCriteria()
