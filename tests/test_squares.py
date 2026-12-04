import numpy as np

from untangle_qwen8b.data.squares import BACKGROUND, CLUTTER, OBJECT, box_squares, changed_squares, square_masks
from untangle_qwen8b.settings import GRID


def squares(*cells: tuple[int, int]) -> set[int]:
    return {r * GRID + c for r, c in cells}


def blank() -> np.ndarray:
    return np.full((512, 512, 3), 255, np.uint8)


def test_one_changed_pixel_marks_exactly_its_square():
    clean = blank()
    image = clean.copy()
    image[300, 200, 1] = 0  # row 300 -> grid row 9, column 200 -> grid column 6
    assert set(np.flatnonzero(changed_squares(clean, image))) == squares((9, 6))


def test_box_edges_count_as_inside():
    # x from 40 to 64 and y from 40 to 64: the edge pixel 64 starts square 2, so squares 1 and 2 on both axes
    assert set(np.flatnonzero(box_squares([40, 40, 64, 64]))) == squares((1, 1), (1, 2), (2, 1), (2, 2))
    # a box ending at pixel 63 stays inside square 1
    assert set(np.flatnonzero(box_squares([40, 40, 63, 63]))) == squares((1, 1))


def test_masks_split_every_square_into_exactly_one_type():
    clean = blank()
    clean[40:64, 40:64] = (220, 30, 30)
    image = clean.copy()
    image[300:330, 200:230] = (0, 0, 0)
    target = {"role": "target", "bbox": [40, 40, 64, 64]}
    distractor = {"role": "distractor", "bbox": [200, 300, 230, 330]}
    m = square_masks(clean, image, [target, distractor])
    assert set(np.flatnonzero(m.clutter)) == squares((9, 6), (9, 7), (10, 6), (10, 7))
    assert set(np.flatnonzero(m.object)) == squares((1, 1), (1, 2), (2, 1), (2, 2))
    assert (m.object.astype(int) + m.background + m.clutter == 1).all()
    assert m.counts() == {"n_object": 4, "n_background": 248, "n_clutter": 4}
    types = m.types()
    assert (types[m.object] == OBJECT).all() and (types[m.clutter] == CLUTTER).all() and (types[m.background] == BACKGROUND).all()


def test_a_target_square_with_changed_pixels_is_clutter_not_object():
    clean = blank()
    image = clean.copy()
    image[45, 45] = 0
    m = square_masks(clean, image, [{"role": "target", "bbox": [40, 40, 50, 50]}])
    assert m.clutter[squares((1, 1)).pop()] and not m.object.any()


def test_clean_twin_has_no_clutter():
    clean = blank()
    m = square_masks(clean, clean, [{"role": "target", "bbox": [0, 0, 10, 10]}])
    assert not m.clutter.any() and m.untouched.all() and m.object.sum() == 1
