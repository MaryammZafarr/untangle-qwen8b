import dataclasses
import hashlib
import shutil

import numpy as np
import pytest
from PIL import Image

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


def test_a_pinned_file_with_other_bytes_is_refused(tmp_path):
    source = tmp_path / "source.py"
    source.write_bytes(b"print('hello')\n")
    url = source.as_uri()
    good = hashlib.sha256(source.read_bytes()).hexdigest()
    assert dataset._pinned_file(url, good, tmp_path / "copy" / "ok.py").read_bytes() == source.read_bytes()
    with pytest.raises(AssertionError, match="not the pinned file"):
        dataset._pinned_file(url, "0" * 64, tmp_path / "copy" / "bad.py")


@pytest.mark.network
def test_the_team_generator_rebuilds_the_pinned_dataset(tmp_path):
    # the run's data source without Hugging Face: the seeded generator must give exactly the pinned bytes
    assert dataset.build(root=tmp_path).startswith("built by")


def test_a_recompressed_copy_passes_by_pixels_but_not_by_bytes(synthetic_data, tmp_path):
    root, spec = synthetic_data
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    picture = dataset.load_scenes(spec, copy)[0].cluttered[0]
    path = copy / spec.folder / picture.file_name
    with Image.open(path) as image:
        image.load()
        image.save(path, compress_level=1)
    with pytest.raises(AssertionError, match="image bytes"):
        dataset.verify(spec, copy)
    dataset.verify(spec, copy, by_pixels=True)
    # a changed pixel is still caught
    pixels = np.array(Image.open(path).convert("RGB"))
    pixels[0, 0] ^= 1
    Image.fromarray(pixels).save(path)
    with pytest.raises(AssertionError, match="image pixels"):
        dataset.verify(spec, copy, by_pixels=True)
