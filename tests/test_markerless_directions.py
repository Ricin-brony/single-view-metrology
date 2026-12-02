import json
import unittest

import cv2
import numpy as np

from src.geometry import ground_vanishing_line, line_through
from src.markerless_directions import (
    _fit_direction,
    _line_data,
    estimate_rectangular_support_horizon,
    estimate_scene_directions,
)


def manhattan_photo(yaw=28, pitch=-14, roll=6, *, include=(0, 1, 2)):
    width, height, focal = 960, 720, 700
    center = np.array((width / 2, height / 2))
    yaw, pitch, roll = np.deg2rad((yaw, pitch, roll))
    sy, cy = np.sin(yaw), np.cos(yaw)
    sp, cp = np.sin(pitch), np.cos(pitch)
    sr, cr = np.sin(roll), np.cos(roll)
    camera = np.array(((cr, -sr, 0), (sr, cr, 0), (0, 0, 1))) @ np.array((
        (1, 0, 0), (0, cp, -sp), (0, sp, cp),
    )) @ np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    anchors = (
        ((165, 100), (205, 185), (175, 285), (225, 419), (180, 563)),
        ((395, 130), (500, 219), (422, 353), (452, 478), (387, 588)),
        ((660, 103), (754, 207), (681, 332), (780, 462), (692, 573)),
    )
    image = np.full((height, width, 3), 44, dtype=np.uint8)
    segments = {}
    for index in include:
        segments[index] = []
        for anchor in anchors[index]:
            # Back-project a chosen pixel onto z=6. Project world-parallel
            # endpoints on either side of that 3-D point with the camera.
            ray = 6 * np.r_[(anchor - center) / focal, 1]
            half_length = 0.90 if index == 2 else 0.54
            points = [ray + side * half_length * camera[:, index] for side in (-1, 1)]
            coords = np.rint([focal * point[:2] / point[2] + center for point in points]).astype(int)
            cv2.line(image, tuple(coords[0]), tuple(coords[1]), (225, 225, 225), 1, cv2.LINE_AA)
            segments[index].append(coords.tolist())
    return image, camera, segments


def photo_with_upright_clutter(seed):
    image, camera, _ = manhattan_photo(yaw=13, pitch=-20, roll=0, include=())
    center = np.array((480, 360))
    rng = np.random.default_rng(seed)

    def segment(anchor, direction, half_length):
        ray = 6 * np.r_[(np.asarray(anchor) - center) / 700, 1]
        endpoints = ray + np.array((-1, 1))[:, None] * half_length * direction
        return 700 * endpoints[:, :2] / endpoints[:, 2:3] + center

    def draw(anchor, direction, half_length, intensity):
        start, end = np.rint(segment(anchor, direction, half_length)).astype(int)
        cv2.line(image, tuple(start), tuple(end), (intensity,) * 3, 1, cv2.LINE_AA)

    uprights = [(x, y) for x in (250, 480, 650, 830) for y in (115, 250, 415, 560)]
    anchors = (
        [(200, y) for y in range(100, 670, 95)],
        rng.permutation(uprights)[:12],
        [(410, 120), (530, 325), (730, 505)],
    )
    for index, family in enumerate(anchors):
        for anchor in family:
            draw(anchor, camera[:, index], 0.46 if index == 2 else 0.60, 225)
    # In a scene rich in upright detail, variants of a strong direction
    # can outrank the three independent edges of the quieter direction.
    for _ in range(24):
        anchor = rng.uniform((290, 70), (880, 630))
        direction = camera[:, 1] + rng.uniform(-0.20, 0.20, 3)
        draw(anchor, direction, rng.uniform(0.39, 0.65), 155)

    axes = [(segment(anchor, camera[:, 1], 0.50),) for anchor in ((170, 550), (800, 470))]
    return image, camera, axes


class SceneDirectionTests(unittest.TestCase):
    def assert_matches_camera(self, result, image, expected):
        self.assertEqual(result["status"], "ok", result["reason"])
        self.assertTrue(all(len(lines) >= 3 for lines in result["line_groups"].values()))
        for label, lines in result["line_groups"].items():
            self.assertEqual(result["diagnostics"]["line_counts"][label], len(lines))
            self.assertEqual(len(result["diagnostics"]["angular_residuals_deg"][label]), len(lines))
        height, width = image.shape[:2]
        points = result["geometry"]["vanishing_points"]
        rays = {}
        for label, (x, y, w) in points.items():
            ray = np.array(((x - width / 2 * w) / 700, (y - height / 2 * w) / 700, w))
            rays[label] = ray / np.linalg.norm(ray)
        self.assertGreater(abs(rays["v"] @ expected[:, 1]), np.cos(np.deg2rad(2)))
        self.assertAlmostEqual(
            max(abs(rays["h1"] @ expected[:, 0]), abs(rays["h2"] @ expected[:, 0])), 1, places=3,
        )
        self.assertAlmostEqual(
            max(abs(rays["h1"] @ expected[:, 2]), abs(rays["h2"] @ expected[:, 2])), 1, places=3,
        )

    def test_recovers_three_camera_directions_from_a_pitched_rolled_photo(self):
        image, camera, _ = manhattan_photo()
        for first, second in (((75, 665), (227, 630)), ((842, 63), (917, 130))):
            cv2.line(image, first, second, (163, 163, 163), 1, cv2.LINE_AA)

        result = estimate_scene_directions(image)

        self.assert_matches_camera(result, image, camera)
        self.assertGreater(result["geometry"]["focal_length_check"]["focal_length_px"], 0)
        self.assertEqual(result, estimate_scene_directions(image))
        json.dumps(result, allow_nan=False)

    def test_level_axis_aligned_camera_retains_directions_at_infinity(self):
        image, camera, _ = manhattan_photo(yaw=0, pitch=0, roll=0)

        result = estimate_scene_directions(image)

        self.assert_matches_camera(result, image, camera)
        points = result["geometry"]["vanishing_points"]
        self.assertEqual(points["v"][2], 0)
        self.assertIn(0, (points["h1"][2], points["h2"][2]))
        self.assertIsNone(result["geometry"]["focal_length_check"]["focal_length_px"])

    def test_two_directions_cannot_establish_a_scene_frame(self):
        image, _, _ = manhattan_photo(include=(0, 1))

        result = estimate_scene_directions(image)

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["geometry"])

    def test_exposes_admissible_alternatives_without_accepting_a_competing_frame(self):
        image = np.full((720, 960, 3), 44, dtype=np.uint8)
        # Two pitched camera frames share the four horizontal lines but
        # explain different remaining segments with similar support.
        lines = (
            ((564, 599), (414, 599)), ((281, 598), (131, 598)), ((410, 319), (260, 319)),
            ((807, 312), (658, 312)), ((519, 177), (517, 45)), ((680, 455), (670, 309)),
            ((345, 591), (352, 438)), ((343, 354), (311, 312)), ((225, 330), (166, 283)),
            ((273, 262), (225, 199)), ((675, 318), (671, 171)), ((468, 692), (469, 539)),
            ((839, 555), (832, 404)), ((509, 259), (516, 220)), ((244, 591), (188, 631)),
            ((491, 182), (494, 125)),
        )
        for start, end in lines:
            cv2.line(image, start, end, (225, 225, 225), 1, cv2.LINE_AA)

        baseline = estimate_scene_directions(image)
        inspected = estimate_scene_directions(image, include_competing_frames=True)

        self.assertEqual(baseline["status"], "rejected")
        self.assertIsNone(baseline["geometry"])
        alternatives = inspected.pop("competing_frames")
        self.assertEqual(inspected, baseline)
        self.assertGreaterEqual(len(alternatives), 2)
        strengths = [item["diagnostics"]["frame_strength"] for item in alternatives]
        self.assertEqual(strengths, sorted(strengths, reverse=True))
        for item in alternatives:
            self.assertEqual(set(item["geometry"]["vanishing_points"]), {"v", "h1", "h2"})
            self.assertTrue(all(len(group) >= 3 for group in item["line_groups"].values()))
            self.assertEqual(item["diagnostics"]["unexplained_direction_line_count"], 0)
        json.dumps(alternatives, allow_nan=False)

    def test_opt_in_does_not_expose_frames_without_genuine_competition(self):
        image, _, _ = manhattan_photo()
        unambiguous = estimate_scene_directions(image, include_competing_frames=True)
        too_few_lines = estimate_scene_directions(np.zeros_like(image), include_competing_frames=True)

        self.assertEqual(unambiguous["status"], "ok")
        self.assertEqual(unambiguous["competing_frames"], [])
        self.assertEqual(too_few_lines["competing_frames"], [])

    def test_collinear_fragments_do_not_count_as_independent_verticals(self):
        image, _, _ = manhattan_photo(yaw=0, pitch=0, roll=0, include=(0, 2))
        for top in (140, 290, 438):
            cv2.line(image, (425, top), (425, top + 82), (225, 225, 225), 1, cv2.LINE_AA)

        result = estimate_scene_directions(image)

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["geometry"])

    def test_refuses_a_frame_that_ignores_a_stronger_independent_direction(self):
        image, _, _ = manhattan_photo()
        for row in range(68, 646, 72):
            cv2.line(image, (30, row), (114, row + 57), (225, 225, 225), 1, cv2.LINE_AA)

        result = estimate_scene_directions(image)

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["geometry"])

    def test_differently_rotated_ground_lines_can_share_the_same_horizon(self):
        for rotation in (20, 40):
            with self.subTest(rotation=rotation):
                image, camera, _ = manhattan_photo()
                theta = np.deg2rad(rotation)
                direction = camera @ np.array((np.cos(theta), 0, np.sin(theta)))
                center = np.array((480, 360))
                for y in range(68, 646, 72):
                    ray = 6 * np.r_[(np.array((72, y)) - center) / 700, 1]
                    points = np.array([ray + sign * 0.50 * direction for sign in (-1, 1)])
                    start, end = np.rint(700 * points[:, :2] / points[:, 2:3] + center).astype(int)
                    cv2.line(image, start, end, (225, 225, 225), 1, cv2.LINE_AA)

                result = estimate_scene_directions(image)

                self.assertEqual(result["status"], "ok", result["reason"])
                a, b, c = result["geometry"]["ground_vanishing_line"]
                for x in (160, 800):
                    actual_y = -(a * x + c) / b
                    expected_y = 360 - (700 * camera[2, 1] + (x - 480) * camera[0, 1]) / camera[1, 1]
                    self.assertAlmostEqual(actual_y, expected_y, delta=23)

    def test_one_marginal_assignment_is_trimmed_before_refitting(self):
        pixels = np.array((
            ((123.844, 110.399), (210.156, 88.601)),
            ((162.188, 193.941), (251.812, 175.059)),
            ((133.058, 289.531), (219.942, 279.469)),
            ((181.004, 417.839), (272.996, 420.161)),
            ((138.129, 555.233), (225.871, 570.767)),
        ))
        normalized = (pixels - (480, 360)) / 960

        direction = _fit_direction(normalized, _line_data(normalized), np.arange(len(normalized)))

        self.assertIsNotNone(direction)
        self.assertEqual(direction.indices.tolist(), [1, 2, 3, 4])

    def test_excluded_object_axes_cannot_supply_vertical_corroboration(self):
        image, camera, segments = manhattan_photo()
        self.assert_matches_camera(estimate_scene_directions(image), image, camera)

        result = estimate_scene_directions(image, excluded_axes=segments[1])

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["geometry"])

    def test_required_roles_each_need_an_axis_compatible_with_the_scene_vertical(self):
        image, camera, _ = manhattan_photo(yaw=0, pitch=0, roll=0)
        first = ((300, 530), (300, 370))
        second = ((900, 550), (900, 345))
        horizontal = ((810, 545), (945, 545))

        matching = estimate_scene_directions(image, required_axis_groups=((first,), (horizontal, second)))
        incompatible = estimate_scene_directions(image, required_axis_groups=((first,), (horizontal,)))

        self.assert_matches_camera(matching, image, camera)
        self.assertEqual(incompatible["status"], "rejected")
        self.assertIsNone(incompatible["geometry"])

    def test_required_axes_still_cannot_supply_vanishing_evidence(self):
        image, _, segments = manhattan_photo()

        result = estimate_scene_directions(image, required_axis_groups=(segments[1][:2], segments[1][2:]))

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["geometry"])

    def test_role_axes_corroborate_a_frame_with_a_sparsely_observed_direction(self):
        image, camera, axes = photo_with_upright_clutter(25)

        result = estimate_scene_directions(image, required_axis_groups=axes)

        self.assertEqual(result["status"], "ok", result["reason"])
        points = result["geometry"]["vanishing_points"]
        ordered = (points["h1"], points["h2"], points["v"])
        fitted = np.array([((x - 480 * w) / 700, (y - 360 * w) / 700, w) for x, y, w in ordered])
        agreement = np.abs((fitted / np.linalg.norm(fitted, axis=1)[:, None]) @ camera)
        self.assertGreater(agreement[:2, 0].max(), np.cos(np.deg2rad(3)))
        self.assertGreater(agreement[:2, 2].max(), np.cos(np.deg2rad(3)))
        self.assertGreater(agreement[2, 1], np.cos(np.deg2rad(1)))

    def test_wider_search_does_not_accept_an_approximate_clutter_frame(self):
        image, _, axes = photo_with_upright_clutter(3)

        result = estimate_scene_directions(image, required_axis_groups=axes)

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["geometry"])

    def test_role_axes_can_corroborate_vertical_in_a_steep_rolled_view(self):
        image, camera, _ = manhattan_photo(yaw=20, pitch=42, roll=-25)
        center = np.array((480, 360))
        axis_groups = []
        for anchor in ((230, 480), (670, 541)):
            ray = 6 * np.r_[(np.asarray(anchor) - center) / 700, 1]
            points = np.array([ray + sign * 0.35 * camera[:, 1] for sign in (1, -1)])
            axis_groups.append([700 * points[:, :2] / points[:, 2:3] + center])

        result = estimate_scene_directions(image, required_axis_groups=axis_groups)

        self.assert_matches_camera(result, image, camera)
        self.assertTrue(all(residual < 2 for residual in result["diagnostics"]["role_vertical_residuals_deg"]))

    def test_verified_horizon_filters_a_scene_frame_without_supplying_lines(self):
        image, camera, _ = manhattan_photo()
        a, b = camera[:2, 1] / 700
        horizon = (a, b, camera[2, 1] - 480 * a - 360 * b)

        matching = estimate_scene_directions(image, required_horizon=horizon)
        incompatible = estimate_scene_directions(image, required_horizon=(a, b, horizon[2] + 0.25))
        blank = estimate_scene_directions(np.zeros_like(image), required_horizon=horizon)

        self.assert_matches_camera(matching, image, camera)
        self.assertIsNone(incompatible["geometry"])
        self.assertIsNone(blank["geometry"])

    def test_masked_lines_cannot_supply_a_scene_direction(self):
        image, _, segments = manhattan_photo()
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for first, second in segments[2]:
            cv2.line(mask, tuple(first), tuple(second), 1, 9)

        result = estimate_scene_directions(image, exclusion_masks=[mask.astype(bool)])

        self.assertEqual(result["status"], "rejected")
        self.assertGreater(result["diagnostics"]["excluded_line_count"], 0)


class RectangularSupportHorizonTests(unittest.TestCase):
    def board_photo(self, corners):
        mask = np.zeros((720, 960), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.asarray(corners, dtype=np.int32), 1)
        image = np.full((*mask.shape, 3), 72, dtype=np.uint8)
        image[mask > 0] = (221, 225, 229)
        return image, mask.astype(bool)

    def board_with_partial_bottom_edge(self, intervals):
        corners = ((200, 260), (760, 260), (850, 540), (110, 540))
        _, mask = self.board_photo(corners)
        rows, cols = np.ogrid[:720, :960]
        visible = np.zeros(960, dtype=bool)
        for left, right in intervals:
            visible |= (cols[0] >= left) & (cols[0] <= right)
        # Blend the background at the board boundary where no image edge
        # is observed, while keeping the support mask and geometry fixed.
        fade = np.clip((606 - rows) / 50, 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        apron = (rows >= 538) & (cols >= 108) & (cols <= 852) & ~visible
        values = np.where(apron, 62 + 158 * fade, 62)
        values[mask] = 220
        image = cv2.cvtColor(np.rint(values).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        return image, mask, corners

    def test_uses_observed_sides_when_a_rectangle_corner_is_outside_the_photo(self):
        corners = ((110, 295), (540, 160), (800, 361), (510, 776))
        image, mask = self.board_photo(corners)
        image[232:347, 392:520] = (51, 79, 177)
        mask[232:347, 392:520] = False

        result = estimate_rectangular_support_horizon(image, mask)

        self.assertEqual(result["status"], "ok", result["reason"])
        self.assertEqual(len(result["perimeter_lines"]), 4)
        lines = [line_through(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        expected = ground_vanishing_line(np.cross(lines[0], lines[2]), np.cross(lines[1], lines[3]))
        a, b, c = result["ground_vanishing_line"]
        for x in (170, 760):
            self.assertAlmostEqual(-(a * x + c) / b, -(expected[0] * x + expected[2]) / expected[1], delta=5)

    def test_a_photo_border_does_not_count_as_an_unobserved_board_side(self):
        image, mask = self.board_photo(((130, -80), (690, -70), (710, 520), (94, 470)))

        result = estimate_rectangular_support_horizon(image, mask)

        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["ground_vanishing_line"])

    def test_distinct_collinear_fragments_supply_measured_coverage_on_one_side(self):
        image, mask, corners = self.board_with_partial_bottom_edge(((180, 250), (570, 650)))

        result = estimate_rectangular_support_horizon(image, mask)

        self.assertEqual(result["status"], "ok", result["reason"])
        self.assertEqual(len(result["perimeter_lines"]), 4)
        self.assertEqual(len(result["perimeter_fragments"]), 1)
        self.assertAlmostEqual(result["perimeter_fragment_coverage"], 0.20, delta=0.01)
        lines = [line_through(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        expected = ground_vanishing_line(np.cross(lines[0], lines[2]), np.cross(lines[1], lines[3]))
        a, b, c = result["ground_vanishing_line"]
        for x in (170, 760):
            self.assertAlmostEqual(-(a * x + c) / b, -(expected[0] * x + expected[2]) / expected[1], delta=6)

    def test_unmeasured_gap_or_duplicate_fragment_does_not_supply_coverage(self):
        for intervals in (((180, 217), (570, 612)), ((180, 260),), ()):
            with self.subTest(intervals=intervals):
                image, mask, _ = self.board_with_partial_bottom_edge(intervals)

                result = estimate_rectangular_support_horizon(image, mask)

                self.assertEqual(result["status"], "rejected")
                self.assertIsNone(result["ground_vanishing_line"])


if __name__ == "__main__":
    unittest.main()
