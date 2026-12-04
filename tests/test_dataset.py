import dataclasses
import shutil

import numpy as np
import pytest

from untangle_qwen8b.data import dataset
from untangle_qwen8b.data.squares import square_masks


def test_scenes_have_clean_first_and_shared_answers(synthetic_data):
    root, spec = synthetic_data
    scenes = dataset.load_scenes(spec, root)
    assert [s.scene_id for s in scenes] == list(range(1, 7))
    for scene in scenes:
        assert [p.version for p in scene.pictures] == list(spec.versions)
        assert scene.clean.version == "clean" and len(scene.cluttered) == 4
        assert sum(scene.clean.counts.values()) == len(scene.clean.targets)
    assert len(dataset.load_scenes(spec, root, limit=2)) == 2


def test_verify_accepts_the_pinned_build_and_rejects_any_change(synthetic_data, tmp_path):
    root, spec = synthetic_data
    dataset.verify(spec, root)
    with pytest.raises(AssertionError, match="metadata"):
        dataset.verify(dataclasses.replace(spec, metadata_md5="0" * 32), root)
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    picture = dataset.load_scenes(spec, copy)[0].clean
    (copy / spec.folder / picture.file_name).write_bytes(b"not a png")
    with pytest.raises(AssertionError, match="image bytes"):
        dataset.verify(spec, copy)


def test_targets_are_untouched_in_every_version(synthetic_data):
    root, spec = synthetic_data
    for scene in dataset.load_scenes(spec, root):
        clean = dataset.load_image(scene.clean, spec, root)
        assert clean.shape == (512, 512, 3) and clean.dtype == np.uint8
        for picture in scene.cluttered:
            m = square_masks(clean, dataset.load_image(picture, spec, root), picture.objects)
            assert m.clutter.any() and m.object.any()
