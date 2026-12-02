import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(
    all(importlib.util.find_spec(package) for package in ("torch", "scipy")),
    "optional Torch and SciPy training environment required",
)
class RealDirectionTrainingTests(unittest.TestCase):
    def test_one_candidate_is_never_counted_twice(self):
        from tools.train_markerless_directions_real import matched_angles

        angles = np.deg2rad((0.0, 3.0, 8.0))
        truth = np.column_stack((np.sin(angles), np.zeros(3), np.cos(angles)))
        proposal = -truth[[0]]
        self.assertEqual(len(matched_angles(proposal, truth, 5)), 1)

    def test_angular_assignment_maximizes_coverage_before_minimizing_error(self):
        from tools.train_markerless_directions_real import matched_angles

        angles = np.deg2rad((0.0, 4.0, 1.0, -3.0))
        rays = np.column_stack((np.sin(angles), np.zeros(4), np.cos(angles)))
        np.testing.assert_allclose(sorted(matched_angles(rays[2:], rays[:2], 5)), [3, 3])
        self.assertEqual(len(matched_angles(rays[2:], rays[:2], 2)), 1)

    def test_scene_split_preserves_official_frame_eligibility_without_room_leakage(self):
        from tools.train_markerless_directions_real import split_nyu_rooms

        rooms = {
            100: "cross_all", 1000: "cross_all", 1224: "cross_all",
            200: "cross_train_val", 1001: "cross_train_val",
            201: "new_train", 202: "new_train", 203: "new_train", 204: "new_train",
            1002: "new_val", 1225: "new_test",
            205: "old_pilot_room", 1226: "old_pilot_room",
        }
        split = split_nyu_rooms(rooms, prior_indices={205}, max_frames_per_room=2, seed=51)
        self.assertEqual(split["validation"], [1001, 1002])
        self.assertEqual(split["test"], [1224, 1225])
        self.assertEqual(len(split["train"]), 3)
        self.assertIn(205, split["train"])
        self.assertTrue(set(split["train"]) <= {201, 202, 203, 204, 205})
        self.assertEqual(split, split_nyu_rooms(rooms, prior_indices={205}, max_frames_per_room=2, seed=51))

    def test_original_mat_frame_color_order_and_pixel_axes_are_preserved(self):
        from tools.train_markerless_directions_real import nyu_bgr_frame

        rgb = np.zeros((1, 3, 4, 3), dtype=np.uint8)
        rgb[0, :, 2, 1] = [23, 17, 91]
        image = nyu_bgr_frame(rgb, 0)
        self.assertEqual(image.shape, (3, 4, 3))
        np.testing.assert_array_equal(image[1, 2], [91, 17, 23])

    def test_extracted_archive_repetition_keeps_the_pinned_data_root(self):
        from tools.train_markerless_directions_real import _source_files

        with TemporaryDirectory() as directory:
            outer = Path(directory) / "nyu_vp-pinned"
            data = outer / outer.name / "data"
            data.mkdir(parents=True)
            (data / "vps_0000.csv").write_bytes(b"contents")
            with _source_files(outer, pinned_folder=outer.name) as (names, read):
                expected = "nyu_vp-pinned/data/vps_0000.csv"
                self.assertEqual(names, [expected])
                self.assertEqual(read(expected), b"contents")

    def test_nyu_sensor_borders_are_excluded_and_full_image_coordinates_preserved(self):
        import cv2

        from tools.train_markerless_directions_real import _project_lsd

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.line(frame, (1, 3), (638, 3), (255, 255, 255), 1)
        cv2.line(frame, (4, 10), (4, 470), (255, 255, 255), 1)
        cv2.line(frame, (180, 95), (460, 95), (255, 255, 255), 2)
        recovered = _project_lsd(frame, nyu_border=True) * 640 + [320, 240]
        self.assertGreater(len(recovered), 0)
        self.assertTrue(np.all(np.abs(recovered[:, :, 1] - 95) < 3))
        self.assertAlmostEqual(float(recovered[:, :, 0].max()), 460, delta=5)
