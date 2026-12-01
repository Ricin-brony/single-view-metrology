import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.markerless_edges import locate_measurement_edges


def polygon_scene(points):
    silhouette = np.zeros((260, 340), dtype=np.uint8)
    cv2.fillConvexPoly(silhouette, np.array(points, dtype=np.int32), 1)
    mask = silhouette.astype(bool)
    image = np.full((*mask.shape, 3), 218, dtype=np.uint8)
    image[mask] = (64, 100, 122)
    return image, mask


class MeasurementEdgeTests(unittest.TestCase):
    def assert_edge_endpoints(self, candidate, expected_pairs, tolerance=3.0):
        self.assertTrue(
            any(
                np.linalg.norm(np.asarray(candidate["top"]) - top) <= tolerance
                and np.linalg.norm(np.asarray(candidate["base"]) - base) <= tolerance
                for top, base in expected_pairs
            ),
            f"Unexpected top/base pair {candidate['top']}, {candidate['base']}",
        )

    def test_axial_edges_are_ranked_and_serializable(self):
        image, mask = polygon_scene(((80, 49), (230, 49), (230, 211), (80, 211)))
        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "ok", result["message"])
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(result["selected"], result["candidates"][0])
        expected = (((80, 49), (80, 211)), ((230, 49), (230, 211)))
        for candidate in result["candidates"]:
            self.assert_edge_endpoints(candidate, expected)
            self.assertIn("vertical_segment", candidate["evidence"])
            self.assertIn("top_boundary_segment", candidate["evidence"])
            self.assertIn("base_boundary_segment", candidate["evidence"])
        json.dumps(result, allow_nan=False)
        self.assertEqual(result, locate_measurement_edges(image, mask))

    def test_perspective_and_roll_preserve_the_common_physical_edge(self):
        scenes = (
            ((91, 48), (229, 63), (212, 212), (98, 228)),
            ((134, 32), (259, 109), (182, 233), (57, 156)),
        )
        for top_left, top_right, base_right, base_left in scenes:
            with self.subTest(top_left=top_left, top_right=top_right):
                image, mask = polygon_scene((top_left, top_right, base_right, base_left))
                result = locate_measurement_edges(image, mask)

                self.assertEqual(result["status"], "ok", result["message"])
                for candidate in result["candidates"]:
                    self.assert_edge_endpoints(candidate, ((top_left, base_left), (top_right, base_right)))

    def test_recovers_both_ends_of_an_edge_with_a_short_contrast_gap(self):
        image, mask = polygon_scene(((80, 49), (230, 49), (230, 211), (80, 211)))
        # A narrow reflection matches the background intensity and breaks the
        # image gradient along each side. The object silhouette stays intact.
        image[124:132, 80:231] = image[124, 79]

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "ok", result["message"])
        candidate = result["selected"]
        self.assert_edge_endpoints(candidate, (((80, 49), (80, 211)), ((230, 49), (230, 211))))
        self.assertEqual(len(candidate["evidence"]["vertical_segments"]), 2)

    def test_refuses_a_long_gap_between_collinear_fragments(self):
        image, mask = polygon_scene(((80, 49), (230, 49), (230, 211), (80, 211)))
        image[108:151, 80:231] = image[108, 79]

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "insufficient_edge_evidence")
        self.assertIsNone(result["selected"])

    def test_no_image_edge_cannot_be_recovered_from_the_mask(self):
        image, mask = polygon_scene(((80, 49), (230, 49), (230, 211), (80, 211)))
        image[:] = 128

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "insufficient_edge_evidence")
        self.assertEqual(result["candidates"], [])
        self.assertIsNone(result["selected"])

    def test_tracks_image_contrast_when_line_detector_cannot_link_the_contour(self):
        corners = ((80, 49), (230, 49), (230, 211), (80, 211))
        image, true_mask = polygon_scene(corners)
        image = cv2.GaussianBlur(image, (9, 9), 1.4)
        mask = cv2.dilate(true_mask.astype(np.uint8), None, iterations=3).astype(bool)
        with patch("src.markerless_edges.cv2.createLineSegmentDetector") as detector:
            detector.return_value.detect.return_value = (None, None, None, None)
            result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "ok", result["message"])
        for candidate in result["candidates"]:
            self.assert_edge_endpoints(candidate, ((corners[0], corners[3]), (corners[1], corners[2])))
            self.assertEqual(candidate["evidence"]["method"], "image_contrast_along_silhouette")

    def test_rounded_silhouette_has_no_supported_straight_measurement_edge(self):
        ellipse = np.zeros((260, 340), dtype=np.uint8)
        cv2.ellipse(ellipse, (165, 125), (65, 90), 0, 0, 360, 1, cv2.FILLED)
        mask = ellipse.astype(bool)
        image = np.full((*mask.shape, 3), 218, dtype=np.uint8)
        image[mask] = (64, 100, 122)

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "insufficient_edge_evidence")
        self.assertIsNone(result["selected"])

    def test_object_touching_the_photo_border_is_cropped(self):
        image, mask = polygon_scene(((80, 49), (230, 49), (230, 265), (80, 265)))

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "cropped_object")
        self.assertIsNone(result["selected"])

    def test_discarded_mask_border_cannot_produce_an_out_of_image_endpoint(self):
        image, mask = polygon_scene(((0, 48), (230, 58), (220, 211), (20, 211)))
        mask[:, 0] = False

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "ok", result["message"])
        for candidate in result["candidates"]:
            self.assert_edge_endpoints(candidate, (((230, 58), (220, 211)),))

    def test_bottom_occlusion_is_not_reported_as_a_floor_contact(self):
        image, mask = polygon_scene(((80, 49), (230, 49), (230, 211), (80, 211)))
        cv2.rectangle(image, (42, 171), (268, 232), (137, 156, 180), cv2.FILLED)
        visible_mask = mask.copy()
        visible_mask[171:] = False

        for object_mask in (mask, visible_mask):
            with self.subTest(mask_contains_hidden_extent=object_mask[211, 80]):
                result = locate_measurement_edges(image, object_mask)

                self.assertEqual(result["status"], "insufficient_edge_evidence")
                self.assertEqual(result["candidates"], [])
                self.assertIsNone(result["selected"])

    def test_refuses_a_transverse_occlusion_even_if_lsd_misses_its_extension(self):
        image, visible_mask = polygon_scene(((80, 49), (230, 49), (230, 211), (80, 211)))
        cv2.rectangle(image, (42, 171), (268, 232), (192, 192, 192), cv2.FILLED)
        visible_mask[171:] = False

        result = locate_measurement_edges(image, visible_mask)

        self.assertEqual(result["status"], "insufficient_edge_evidence")


if __name__ == "__main__":
    unittest.main()
