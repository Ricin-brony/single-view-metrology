import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.markerless_edges import _connected_boundary_arms, _image_gradient, _Segment, locate_measurement_edges


def polygon_scene(points):
    silhouette = np.zeros((260, 340), dtype=np.uint8)
    cv2.fillConvexPoly(silhouette, np.array(points, dtype=np.int32), 1)
    mask = silhouette.astype(bool)
    image = np.full((*mask.shape, 3), 218, dtype=np.uint8)
    image[mask] = (64, 100, 122)
    return image, mask


def interior_crease_scene(left_top_contrast=True):
    outline = np.zeros((400, 420), dtype=np.uint8)
    cv2.fillConvexPoly(outline, np.array(((92, 88), (186, 53), (291, 91), (298, 283),
                                         (199, 335), (102, 282)), dtype=np.int32), 1)
    image = np.full((*outline.shape, 3), 202, dtype=np.uint8)
    faces = (
        (((0, 142), (92, 88), (183, 142), (199, 335), (102, 282), (0, 282)), 91),
        (((183, 142), (291, 91), (419, 141), (419, 283), (298, 283), (199, 335)), 143),
        (((92, 88), (186, 53), (291, 91), (183, 142)), 168 if left_top_contrast else 91),
    )
    for vertices, level in faces:
        cv2.fillConvexPoly(image, np.array(vertices, dtype=np.int32), (level,) * 3)
    return image, outline.astype(bool)


def oblique_contact_scene(*, left_side_contrast=False):
    top, base = (196, 60), (150, 190)
    image, mask = polygon_scene(((175, 45), top, base, (100, 224), (76, 202), (120, 90)))
    for vertices, level in (
        (((175, 45), top, (134, 115), (120, 90)), 151),
        ((top, base, (100, 224), (134, 115)), 89),
        # The second side blends into its background in this view.
        (((120, 90), (134, 115), (100, 224), (76, 202)), 112 if left_side_contrast else 218),
    ):
        cv2.fillConvexPoly(image, np.array(vertices, dtype=np.int32), (level,) * 3)
    return image, mask, top, base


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

    def test_recovers_a_long_silhouette_with_a_foreshortened_base_corner(self):
        image, mask, top, base = oblique_contact_scene()

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "ok", result["message"])
        matching = [candidate for candidate in result["candidates"] if np.linalg.norm(candidate["top"] - np.asarray(top)) <= 3]
        self.assertTrue(matching, "The visible foreshortened corner was omitted")
        for candidate in matching:
            self.assert_edge_endpoints(candidate, ((top, base),))
            self.assertEqual(candidate["evidence"]["method"], "observed_acute_base_corner")

    def test_keeps_an_ordinary_edge_when_a_foreshortened_candidate_is_available(self):
        image, mask, _, _ = oblique_contact_scene(left_side_contrast=True)

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "ok", result["message"])
        self.assertTrue(result["candidates"])
        for candidate in result["candidates"]:
            self.assert_edge_endpoints(candidate, (((120, 90), (76, 202)),))

    def test_rejects_an_acute_occlusion_at_the_end_of_a_long_silhouette(self):
        image, mask, _, _ = oblique_contact_scene()
        ys, xs = np.ogrid[:mask.shape[0], :mask.shape[1]]
        occluder = ys >= 178 - 0.68 * (xs - 156)
        image[occluder] = 46

        result = locate_measurement_edges(image, mask & ~occluder)

        self.assertEqual(result["status"], "insufficient_edge_evidence")
        self.assertEqual(result["candidates"], [])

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

    def test_recovers_an_interior_crease_with_two_visible_top_rims(self):
        image, mask = interior_crease_scene()

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "ok", result["message"])
        self.assert_edge_endpoints(result["selected"], (((183, 142), (199, 335)),))
        self.assertIn("second_top_boundary_segment", result["selected"]["evidence"])

    def test_recovers_an_owned_crease_when_the_neighbor_contour_continues_below_it(self):
        image, mask = interior_crease_scene()
        neighbor = np.zeros_like(mask)
        neighbor[30:377, 27:138] = True
        image[neighbor] = 63
        mask &= ~neighbor

        result = locate_measurement_edges(image, mask, other_mask=neighbor)

        self.assertEqual(result["status"], "ok", result["message"])
        for candidate in result["candidates"]:
            self.assert_edge_endpoints(candidate, (((183, 142), (199, 335)),))

    def test_neighbor_contour_must_follow_both_the_shaft_and_its_extension(self):
        left_edge = ((80, 49), (80, 211))
        for first_row, last_row in ((49, 212), (214, 250)):
            with self.subTest(neighbor_rows=(first_row, last_row)):
                image, mask = polygon_scene(((80, 49), (230, 49), (230, 211), (80, 211)))
                neighbor = np.zeros_like(mask)
                neighbor[first_row:last_row, 30:80] = True

                result = locate_measurement_edges(image, mask, other_mask=neighbor)

                self.assertEqual(result["status"], "ok", result["message"])
                left_candidates = [candidate for candidate in result["candidates"] if candidate["top"][0] < 100]
                self.assertTrue(left_candidates)
                for candidate in left_candidates:
                    self.assert_edge_endpoints(candidate, (left_edge,))

    def test_exports_observed_arms_connected_to_the_same_base(self):
        image, mask = interior_crease_scene()

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "ok", result["message"])
        evidence = result["selected"]["evidence"]
        self.assertEqual(evidence["base_boundary_segments"][0], evidence["base_boundary_segment"])
        self.assertTrue(any(np.linalg.norm(np.asarray(arm[1]) - arm[0]) > 70
                            for arm in evidence["base_boundary_segments"][1:]))
        self.assertEqual(evidence["top_boundary_segments"][:2],
                         [evidence["top_boundary_segment"], evidence["second_top_boundary_segment"]])

    def test_a_coarse_top_arm_can_bridge_only_observed_image_contrast(self):
        mask = np.zeros((760, 1000), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.array(((180, 155), (782, 150), (950, 200), (890, 710), (200, 732))), 1)
        axis = _Segment(np.array((950, 200)), np.array((890, 710)))
        arm = _Segment(np.array((320, 175)), np.array((867, 197)))
        y, x = np.indices(mask.shape)
        upper = (y <= 200 + (x - 950) * 25 / 630) & (mask != 0)
        normal = np.full(mask.shape, 205, dtype=np.uint8)
        normal[mask != 0] = 87
        normal[upper] = 154

        for gap_visible in (True, False):
            with self.subTest(gap_visible=gap_visible):
                gray = normal.copy()
                if not gap_visible:
                    gray[upper & (x >= 867)] = 87
                candidates = list(_connected_boundary_arms(
                    axis, axis.start, (arm,), _image_gradient(gray, 2.5), mask, mask, mask,
                    16, 30, is_top=True, observe_top_gap=True,
                ))
                self.assertEqual(bool(candidates), gap_visible)
                if candidates:
                    self.assertGreater(candidates[0].length, arm.length)

    def test_supplemental_top_arm_distinguishes_neighbor_print_from_its_silhouette(self):
        mask = np.zeros((760, 1100), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.array(((180, 155), (782, 112), (950, 200), (890, 710), (200, 732))), 1)
        axis = _Segment(np.array((950, 200)), np.array((890, 710)))
        arm = _Segment(np.array((320, 175)), np.array((867, 197)))
        y, x = np.indices(mask.shape)
        above = y <= 200 + (x - 950) * 25 / 630
        neighbor = (x > 950) & (x < 1080) & (y > 150) & (y < 250)
        gray = np.full(mask.shape, 205, dtype=np.uint8)
        gray[mask != 0] = 87
        gray[above & (mask != 0)] = 154
        gray[neighbor] = 110
        gray[above & neighbor] = 235
        width_with_padding = 1015
        gradient = _image_gradient(gray[:, :width_with_padding], 2.5)

        for case, other_mask, expected in (
            ("separate interior stripe", neighbor, True),
            ("unassigned continuation", None, False),
            ("one-sided occluding silhouette", neighbor & ~above, False),
            ("overlapping source masks", neighbor | (mask != 0), False),
        ):
            with self.subTest(case=case):
                cropped_mask = mask[:, :width_with_padding]
                observed = list(_connected_boundary_arms(
                    axis, axis.start, (arm,), gradient, cropped_mask, cropped_mask, cropped_mask, 16, 30,
                    is_top=True, observe_top_gap=True,
                    other_mask=None if other_mask is None else other_mask[:, :width_with_padding],
                ))
                self.assertEqual(bool(observed), expected)

    def test_supplemental_top_arm_rejects_a_parallel_neighbor_silhouette(self):
        mask = np.zeros((760, 1015), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.array(((180, 155), (782, 112), (950, 200), (890, 710), (200, 732))), 1)
        axis = _Segment(np.array((950, 200)), np.array((890, 710)))
        arm = _Segment(np.array((320, 175)), np.array((867, 197)))
        y, x = np.indices(mask.shape)
        rim = 200 + (x - 950) * 25 / 630
        neighbor = (x > 950) & (y > 150) & (y <= rim + 10)
        outline = _Segment(np.array((952, 210)), np.array((1014, 212.5)))
        gray = np.full(mask.shape, 205, dtype=np.uint8)
        gray[mask != 0] = 87
        gray[(y <= rim) & (mask != 0)] = 154
        gray[neighbor] = 110

        arms = list(_connected_boundary_arms(
            axis, axis.start, (arm, outline), _image_gradient(gray, 2.5), mask, mask, mask, 16, 30,
            is_top=True, observe_top_gap=True, other_mask=neighbor,
        ))

        self.assertEqual(arms, [])

    def test_an_interior_crease_with_one_top_arm_lacks_a_complete_corner(self):
        image, mask = interior_crease_scene(left_top_contrast=False)

        result = locate_measurement_edges(image, mask)

        self.assertEqual(result["status"], "insufficient_edge_evidence")

    def test_printed_rims_cannot_end_a_crease_that_continues_above_them(self):
        image, mask = interior_crease_scene()
        false_junction = (188, 206)
        faces = (
            (((0, 142), (92, 88), false_junction, (199, 335), (102, 282), (0, 282)), 91),
            ((false_junction, (291, 91), (419, 141), (419, 283), (298, 283), (199, 335)), 143),
            (((92, 88), (183, 142), false_junction), 148),
            (((183, 142), (291, 91), false_junction), 188),
        )
        for vertices, level in faces:
            cv2.fillConvexPoly(image, np.array(vertices, dtype=np.int32), (level,) * 3)

        result = locate_measurement_edges(image, mask)

        for candidate in result["candidates"]:
            self.assert_edge_endpoints(candidate, (((183, 142), (199, 335)),))

    def test_exterior_edge_can_meet_an_observed_rim_below_a_low_contrast_top(self):
        silhouette = np.zeros((340, 420), dtype=np.uint8)
        cv2.fillConvexPoly(silhouette, np.array(((83, 62), (235, 63), (291, 111), (279, 273), (89, 273))), 1)
        image = np.full((*silhouette.shape, 3), 203, dtype=np.uint8)
        cv2.fillConvexPoly(image, np.array(((0, 111), (291, 111), (279, 273), (0, 273))), (90, 90, 90))

        result = locate_measurement_edges(image, silhouette.astype(bool))

        self.assertEqual(result["status"], "ok", result["message"])
        self.assert_edge_endpoints(result["selected"], (((291, 111), (279, 273)),))
        self.assertEqual(result["selected"]["evidence"]["method"], "observed_top_face_rim")

    def test_rear_corner_cannot_be_joined_to_a_front_base_on_one_image_line(self):
        outline = ((88, 50), (236, 55), (268, 106), (248, 242), (91, 242), (91, 110), (88, 107))
        image, silhouette = polygon_scene(outline)
        upper = np.array(((88, 50), (236, 55), (268, 106), (88, 107)))
        cv2.fillConvexPoly(image, upper, (160, 170, 177))

        result = locate_measurement_edges(image, silhouette)

        self.assertEqual(result["status"], "ok", result["message"])
        for candidate in result["candidates"]:
            self.assert_edge_endpoints(candidate, (((91, 107), (91, 242)), ((268, 106), (248, 242))))

    def test_an_opposite_outline_corner_alone_does_not_confirm_a_printed_rim(self):
        image, silhouette = polygon_scene(((80, 49), (195, 49), (230, 95), (230, 211), (80, 211)))
        image[silhouette] = 64
        image[silhouette & (np.indices(silhouette.shape)[0] >= 95)] = 110

        result = locate_measurement_edges(image, silhouette)

        self.assertTrue(all(candidate["evidence"].get("method") != "observed_front_face_rim"
                            for candidate in result["candidates"]))


if __name__ == "__main__":
    unittest.main()
