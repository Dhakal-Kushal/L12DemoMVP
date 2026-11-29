import numpy as np

from pipeline.heatmaps import project_anomaly


def test_scene_mask_uses_original_coordinates_and_overrides_polygon():
    scene = np.zeros((8, 12), dtype=np.float32)
    coverage = np.zeros_like(scene, dtype=bool)
    mask = coverage.copy()
    mask[3, 7] = True
    mask[0, 0] = True
    bounds = (4, 2, 10, 6)
    corners = [(4, 2), (9, 2), (9, 5), (4, 5)]
    kind = project_anomaly(scene, coverage, np.ones((2, 2)), bounds, corners, mask)
    expected = np.zeros_like(coverage)
    expected[3, 7] = True
    assert kind == "sam_mask"
    np.testing.assert_array_equal(coverage, expected)
    np.testing.assert_array_equal(scene, expected)


def test_crop_local_mask_resizes_with_nearest_neighbor():
    scene = np.zeros((6, 8), dtype=np.float32)
    coverage = np.zeros_like(scene, dtype=bool)
    project_anomaly(scene, coverage, np.ones((2, 2)), (2, 1, 6, 5),
                    mask=np.array([[True, False], [False, False]]))
    expected = np.zeros_like(coverage)
    expected[1:3, 2:4] = True
    np.testing.assert_array_equal(coverage, expected)
