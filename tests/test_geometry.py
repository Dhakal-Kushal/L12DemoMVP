import cv2
import numpy as np
import pytest

from pipeline.geometry import (
    box_iou,
    compute_rotated_box_corners,
    nms_and_pad_boxes,
    suppress_duplicate_outlines,
    suppress_nested_outlines,
)


@pytest.mark.parametrize(("second", "expected"), [
    pytest.param([0, 0, 10, 10], 1, id="identical"),
    pytest.param([15, 0, 25, 10], 0, id="disjoint"),
    pytest.param([5, 5, 15, 15], 25 / 175, id="partial"),
    pytest.param([5, 2, 5, 8], 0, id="zero-width"),
    pytest.param([2, 2, 8, 8], 36 / 100, id="contained"),
])
def test_box_iou(second, expected):
    first = [0, 0, 10, 10]
    assert box_iou(first, second) == pytest.approx(expected)
    assert box_iou(second, first) == pytest.approx(expected)


def test_nms_pads_each_axis_by_its_own_extent():
    result = nms_and_pad_boxes([[50, 60, 90, 90]], [0.9], 200, 160, iou_threshold=0.5)
    assert result == [(0, [46, 57, 94, 93])]


@pytest.mark.parametrize(("scores", "winner"), [
    pytest.param([0.5, 0.9], 1, id="higher-score"),
    pytest.param([0.8, 0.8], 0, id="stable-tie"),
])
def test_nms_overlapping_boxes(scores, winner):
    boxes = [[20, 30, 60, 70], [22, 31, 62, 71]]
    result = nms_and_pad_boxes(boxes, scores, 200, 200, iou_threshold=0.5, pad_pct=0)
    assert result == [(winner, boxes[winner])]


@pytest.mark.parametrize(("width", "height"), [
    (24, 40), (40, 24), (25, 40), (40, 25),
    (71, 40), (40, 57), (70, 40), (40, 56),
])
def test_nms_filters_out_of_range_dimensions(width, height):
    assert nms_and_pad_boxes([[0, 0, width, height]], [1], 200, 160, iou_threshold=0.5) == []


def test_nms_clips_padding_at_all_image_edges():
    boxes = [[1, 1, 41, 31], [159, 129, 199, 159]]
    result = nms_and_pad_boxes(boxes, [1, 0.5], 200, 160, iou_threshold=0.5)
    assert result == [(0, [0, 0, 45, 34]), (1, [155, 126, 200, 160])]


def test_nms_requires_one_score_per_box():
    with pytest.raises(ValueError):
        nms_and_pad_boxes([[0, 0, 40, 40]], [], 200, 160, iou_threshold=0.5)


@pytest.mark.parametrize("threshold", [-0.01, 1.01])
def test_nms_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        nms_and_pad_boxes([], [], 200, 160, iou_threshold=threshold)


def outline(x1, y1, x2, y2, score):
    return {"score": score, "rotated_corners": [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]}


def test_disjoint_polygons_with_overlapping_bounds_are_retained():
    first = {"score": 0.8, "rotated_corners": [(0, 0), (20, 20), (18, 22), (-2, 2)]}
    second = {"score": 0.7, "rotated_corners": [(0, 6), (20, 26), (18, 28), (-2, 8)]}
    assert suppress_duplicate_outlines([second, first], 0.4) == [first, second]


def test_duplicate_outline_with_lower_score_is_dropped():
    weaker = outline(0, 0, 20, 20, 0.4)
    stronger = outline(1, 0, 21, 20, 0.8)
    assert suppress_duplicate_outlines([weaker, stronger], 0.7) == [stronger]


@pytest.mark.parametrize("threshold", [-0.01, 1.01])
def test_duplicate_outlines_reject_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        suppress_duplicate_outlines([], threshold)


def test_nested_outlines_drop_group_even_when_it_has_highest_score():
    group = outline(0, 0, 100, 50, 0.99)
    left = outline(5, 5, 35, 40, 0.8)
    right = outline(55, 5, 85, 40, 0.7)
    assert suppress_nested_outlines([group, left, right], 0.95) == [left, right]


@pytest.mark.parametrize("winner", [0, 1], ids=["outer-wins", "inner-wins"])
def test_nested_pair_keeps_higher_score(winner):
    boxes = [outline(0, 0, 100, 50, 0.6), outline(10, 10, 40, 40, 0.6)]
    boxes[winner]["score"] = 0.9
    assert suppress_nested_outlines(boxes, 0.95) == [boxes[winner]]


@pytest.mark.parametrize("threshold", [0, 1.01])
def test_nested_outlines_reject_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        suppress_nested_outlines([], threshold)


def test_tiny_crop_uses_box_corners():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[15:35, 12:21] = 255
    corners = compute_rotated_box_corners(image, [10, 10, 24, 40])
    np.testing.assert_array_equal(corners, [[10, 10], [24, 10], [24, 40], [10, 40]])


def test_uniform_crop_uses_box_corners():
    image = np.full((64, 80, 3), 128, dtype=np.uint8)
    corners = compute_rotated_box_corners(image, [12, 16, 60, 52])
    np.testing.assert_array_equal(corners, [[12, 16], [60, 16], [60, 52], [12, 52]])


def test_clear_rooftop_recovers_rotated_corners_in_scene_coordinates():
    image = np.zeros((120, 150, 3), dtype=np.uint8)
    roof = np.array([[50, 40], [90, 60], [80, 80], [40, 60]], dtype=np.int32)
    cv2.fillConvexPoly(image, roof, (255, 255, 255))
    corners = compute_rotated_box_corners(image, [25, 20, 110, 100])
    assert corners.shape == (4, 2)
    # OpenCV may start at any vertex. Allow a pixel of rasterization error.
    distances = np.linalg.norm(roof[:, None] - corners, axis=2)
    assert np.all(distances.min(axis=1) <= 1)


@pytest.mark.parametrize("aabb", [[0, 0, 20], [[0, 0], [20, 20]]])
def test_rotated_box_rejects_invalid_aabb_shape(aabb):
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        compute_rotated_box_corners(image, aabb)
