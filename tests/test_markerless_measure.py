from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src import markerless_directions
from src.geometry import ground_vanishing_line, line_through
from src.markerless import Detection
from src.markerless_measure import measure_markerless
from src.metrology import main, measure_scene
from src.results import _overlay
from test_markerless_directions import manhattan_photo


class DetectedObjects:
    metadata = {"name": "fixture"}

    def detect(self, image, descriptions):
        return {
            "reference": [Detection((260, 315, 283, 342), 0.9, "cabinet")],
            "target": [Detection((364, 306, 389, 342), 0.8, "crate")],
        }

    def segment(self, image, box):
        left, top, right, bottom = box
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[top:bottom, left:right] = True
        return mask


class ProjectedObjects:
    def __init__(self, masks):
        self.detections = {}
        self.masks = {}
        for query, mask in masks.items():
            left, top, width, height = cv2.boundingRect(mask.astype(np.uint8))
            box = (left, top, left + width, top + height)
            self.detections[query] = Detection(box, 0.9, query)
            self.masks[box] = mask

    def detect(self, image, descriptions):
        return {role: [self.detections[query]] if query in self.detections else []
                for role, query in descriptions.items()}

    def segment(self, image, box):
        return self.masks[box]


def projected_scene(angles, target_depth, directions):
    image, rotation, _ = manhattan_photo(*angles, include=directions)

    def fill_projected(vertices):
        camera = (vertices - np.array((0, 1.45, 0))) * (1, -1, 1) @ rotation.T
        pixels = np.rint(camera[:, :2] * 700 / camera[:, 2:] + (480, 360)).astype(np.int32)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, pixels, 1)
        return mask.astype(bool)

    masks = {}
    for query, x, depth, height, color in (
        ("reference crate", 0.71, 5.0, 0.63, (143, 165, 72)),
        ("target crate", -0.94, target_depth, 0.94, (75, 150, 205)),
    ):
        masks[query] = fill_projected(np.array((
            (x, height, depth), (x + 0.40, height, depth), (x + 0.40, 0, depth), (x, 0, depth),
        )))
        image[masks[query]] = color
    floor = fill_projected(np.array(((-4, 0, 2.4), (4, 0, 2.4), (4, 0, 12), (-4, 0, 12))))
    masks["floor"] = floor & ~masks["reference crate"] & ~masks["target crate"]
    return image, ProjectedObjects(masks)


class MarkerlessMeasurementTests(unittest.TestCase):
    def setUp(self):
        working = TemporaryDirectory()
        self.addCleanup(working.cleanup)
        self.root = Path(working.name)
        self.image = self.root / "scene.png"
        image = np.full((480, 640, 3), 245, dtype=np.uint8)
        self.image.write_bytes(cv2.imencode(".png", image)[1].tobytes())
        self.output = self.root / "output"
        self.replay = self.root / "replay"
        (self.root / "truth.txt").write_text("invalid evaluation data\n", encoding="utf-8")
        self.points = {"reference": [[270, 340], [270, 320]], "target": [[370, 340], [370, 310]]}
        self.edges = [
            {"status": "ok", "message": "visible corner",
             "candidates": [{"base": base, "top": top}]}
            for base, top in self.points.values()
        ]
        self.line_groups = {
            "h1": [[[220, 340], [420, 340]], [[270, 290], [370, 290]]],
            "h2": [[[220, 340], [270, 290]], [[420, 340], [370, 290]]],
            "v": [[[180, 340], [180, 295]], [[460, 340], [460, 295]]],
        }
        self.directions = {
            "status": "ok", "reason": "consistent directions", "line_groups": self.line_groups,
            "geometry": {"vanishing_points": {"h1": [1, 0, 0], "h2": [320, 240, 1], "v": [0, 1, 0]},
                         "ground_vanishing_line": [0, -1, 240], "line_inliers": {},
                         "focal_length_check": {}},
            "diagnostics": {"independent_vertical_lines": 2},
        }

    def test_estimates_from_reference_scale_and_replays_without_target_truth(self):
        contacts = {"status": "ok", "reason": "observed_common_floor", "objects": self.points,
                    "diagnostics": {"support": "floor"}}
        with (
            patch("src.markerless_measure.locate_measurement_edges", side_effect=self.edges),
            patch("src.markerless_measure.estimate_scene_directions", return_value=self.directions) as directions,
            patch("src.markerless_measure.select_measurement_pair", return_value=contacts),
        ):
            result = measure_markerless(
                self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects(), debug_dir=self.replay,
            )
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["measurements"][0]["height_m"], 0.3)
        self.assertEqual(directions.call_args.kwargs["required_axis_groups"],
                         [[pair] for pair in self.points.values()])
        self.assertEqual(result, json.loads((self.output / "run.json").read_text(encoding="utf-8")))
        self.assertTrue((self.output / "overlay.png").is_file())
        replay = measure_scene(self.replay, self.root / "replay_output")
        self.assertAlmostEqual(replay["measurements"][0]["height_m"], 0.3)

    def test_unverified_contact_refuses_height_and_replay(self):
        contacts = {"status": "rejected", "reason": "uncertain_common_support", "objects": {},
                    "diagnostics": {}}
        with (
            patch("src.markerless_measure.locate_measurement_edges", side_effect=self.edges),
            patch("src.markerless_measure.estimate_scene_directions", return_value=self.directions),
            patch("src.markerless_measure.select_measurement_pair", return_value=contacts),
        ):
            result = measure_markerless(
                self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects(), debug_dir=self.replay,
            )
        self.assertEqual(result["status"], "rejected")
        self.assertIsNone(result["measurements"][0]["height_m"])
        self.assertIn("uncertain_common_support", result["measurements"][0]["reason"])
        self.assertIn("same flat surface", result["suggestion"])
        self.assertFalse(self.replay.exists())

    def test_known_rectangle_supplies_horizontal_directions_with_independent_uprights(self):
        image, _, lines = manhattan_photo()
        vertical_only, _, _ = manhattan_photo(include=(1,))
        perimeter = [lines[0][0], lines[2][0], lines[0][2], lines[2][2]]
        horizon = ground_vanishing_line(*[
            np.cross(*[line_through(start, end) for start, end in family])
            for family in (perimeter[::2], perimeter[1::2])
        ])
        role_axes = [[axis] for axis in lines[1][:2]]
        self.assertEqual(markerless_directions.estimate_scene_directions(vertical_only)["status"], "rejected")
        result = markerless_directions.fit_verified_support_directions(vertical_only, perimeter, role_axes, horizon)
        self.assertIsNotNone(result)
        self.assertEqual(result["line_groups"]["h1"], perimeter[::2])
        self.assertEqual(result["line_groups"]["h2"], perimeter[1::2])
        self.assertGreaterEqual(len(result["line_groups"]["v"]), 3)
        empty = np.full_like(image, 44)
        self.assertIsNone(markerless_directions.fit_verified_support_directions(empty, perimeter, role_axes, horizon))

        # The known perimeter cannot explain a stronger observed direction
        # away from its horizon and disjoint from the upright evidence.
        for index in range(7):
            x, y = 60 + 75 * index, 70 + 20 * index
            cv2.line(vertical_only, (x, y), (x + 170, y + 170), (230, 230, 230), 1, cv2.LINE_AA)
        self.assertIsNone(markerless_directions.fit_verified_support_directions(
            vertical_only, perimeter, role_axes, horizon,
        ))

    def test_rectangle_fit_requires_the_same_surface_in_the_final_contact_check(self):
        rejected = {"status": "rejected", "reason": "scene lines are unresolved", "diagnostics": {},
                    "geometry": None, "line_groups": {}}
        contacts = {"status": "rejected", "reason": "uncertain_common_support", "objects": {}, "diagnostics": {}}
        proposal = {"query": "white board", "support_type": "board", "candidate_index": 0,
                    "mask": np.ones((480, 640), dtype=bool)}
        horizon = self.directions["geometry"]["ground_vanishing_line"]
        perimeter = self.line_groups["h1"] + self.line_groups["h2"]
        fragments = [[[170, 340], [209, 340]]]

        def find_surfaces(*args, audit):
            audit["complete"] = True
            return [proposal]

        with (
            patch("src.markerless_measure.locate_measurement_edges", side_effect=self.edges),
            patch("src.markerless_measure.estimate_scene_directions", return_value=rejected) as scene,
            patch("src.markerless_measure.find_rectangular_support_candidates", side_effect=find_surfaces),
            patch("src.markerless_measure.estimate_rectangular_support_horizon", return_value={
                "status": "ok", "ground_vanishing_line": horizon, "perimeter_lines": perimeter,
                "perimeter_fragments": fragments}),
            patch("src.markerless_measure.fit_verified_support_directions", return_value=self.directions) as fit,
            patch("src.markerless_measure.select_measurement_pair", return_value=contacts) as support_check,
        ):
            result = measure_markerless(self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects())

        self.assertEqual(result["stage"], "support")
        self.assertEqual(scene.call_args.kwargs["excluded_axes"], perimeter + fragments)
        self.assertEqual(fit.call_args.args[1], perimeter)
        self.assertEqual(fit.call_args.kwargs["excluded_axes"], fragments)
        self.assertIs(support_check.call_args.kwargs["required_surface"], proposal)
        self.assertIsNone(result["measurements"][0]["height_m"])

    def test_competing_scene_fits_must_agree_on_support_endpoints_and_height(self):
        reference, target = self.points.values()
        target[:] = [[370, 360], [370, 325]]
        self.edges[1]["candidates"][0] = dict(zip(("base", "top"), target, strict=True))
        proposal = {"query": "white board", "support_type": "board", "candidate_index": 0,
                    "mask": np.ones((480, 640), dtype=bool)}
        contacts = {"status": "ok", "reason": "observed_common_board", "objects": self.points,
                    "diagnostics": {"support_type": "board"}}

        for horizon_y, alternative_contact, expected, checked_all_supports in (
            (244, contacts, "ok", True),
            (315, contacts, "rejected", True),
            (244, {"status": "rejected", "reason": "uncertain_common_support"}, "rejected", True),
            (244, {**contacts, "objects": {"reference": reference, "target": [[371, 360], [371, 325]]}},
             "rejected", True),
            (244, contacts, "rejected", False),
        ):
            with self.subTest(horizon_y=horizon_y, expected=expected, checked_all_supports=checked_all_supports):
                geometry = {**self.directions["geometry"], "ground_vanishing_line": [0, -1, horizon_y]}
                alternate = {**self.directions, "geometry": geometry}
                competing = {"status": "rejected", "reason": "Competing scene frames have similar line support.",
                             "diagnostics": {}, "geometry": None, "line_groups": {},
                             "competing_frames": [self.directions, alternate]}

                def find_surfaces(*args, audit=None):
                    if audit is not None:
                        audit["complete"] = checked_all_supports
                    return [proposal]

                with (
                    patch("src.markerless_measure.locate_measurement_edges", side_effect=self.edges),
                    patch("src.markerless_measure.estimate_scene_directions", return_value=competing),
                    patch("src.markerless_measure.find_rectangular_support_candidates", side_effect=find_surfaces),
                    patch("src.markerless_measure.estimate_rectangular_support_horizon", return_value={"status": "rejected"}),
                    patch("src.markerless_measure.select_measurement_pair",
                          side_effect=[contacts, alternative_contact]) as support_check,
                ):
                    result = measure_markerless(self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects())
                self.assertEqual(result["status"], expected)
                self.assertEqual(support_check.call_count, 2 if checked_all_supports else 0)
                for call in support_check.call_args_list:
                    self.assertIs(call.kwargs["required_surface"], proposal)
                agreement = result["scene_measurement_agreement"]
                self.assertEqual(agreement["status"], expected)
                if expected == "ok":
                    self.assertAlmostEqual(result["measurements"][0]["height_m"], 0.35 * 100 / 120)
                    self.assertLess(agreement["relative_spread"], 0.025)
                else:
                    self.assertIsNone(result["measurements"][0]["height_m"])

    def test_replay_preserves_a_direction_snapped_to_infinity(self):
        self.line_groups["v"][1][1][0] += 4
        self.points["target"] = [[430, 420], [430, 372]]
        self.edges[1]["candidates"][0] = dict(zip(("base", "top"), self.points["target"], strict=True))
        contacts = {"status": "ok", "reason": "observed_common_floor", "objects": self.points,
                    "diagnostics": {"support": "floor"}}
        with (
            patch("src.markerless_measure.locate_measurement_edges", side_effect=self.edges),
            patch("src.markerless_measure.estimate_scene_directions", return_value=self.directions),
            patch("src.markerless_measure.select_measurement_pair", return_value=contacts),
        ):
            result = measure_markerless(
                self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects(), debug_dir=self.replay,
            )
        replay = measure_scene(self.replay, self.root / "replay_output")
        self.assertEqual(replay["geometry"]["vanishing_points"]["v"], [0, 1, 0])
        self.assertEqual(result["measurements"], replay["measurements"])

        with (self.replay / "lines.txt").open("a", encoding="utf-8") as stream:
            stream.write("180 300 182 265 v\n")
        edited = measure_scene(self.replay, self.root / "edited_replay")
        self.assertNotEqual(edited["geometry"]["vanishing_points"]["v"], [0, 1, 0])

    def test_public_mode_accepts_photo_descriptions_and_reference_height(self):
        with redirect_stderr(io.StringIO()) as errors:
            status = main(
                ["--mode", "markerless", "--image", str(self.image), "--reference", "cabinet",
                 "--target", "crate", "--reference-height-m", "0.2", "--output", str(self.output)],
                markerless_backend_factory=lambda **kwargs: DetectedObjects(),
            )
        self.assertEqual(status, 1)
        self.assertIn("edge", errors.getvalue().lower())
        record = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["mode"], "markerless")
        self.assertIn("whole upright edge", record["suggestion"])
        self.assertIn(record["suggestion"], errors.getvalue())
        self.assertIsNone(record["measurements"][0]["height_m"])

    def test_runtime_error_is_distinct_from_an_evidence_rejection(self):
        for error, expected in ((cv2.error("Image processing failed"), "opencv_error"),
                                (OSError("Cannot read local model artifact"), "io_error")):
            with self.subTest(error=type(error).__name__):
                with patch("src.markerless_measure.locate_measurement_edges", side_effect=error):
                    record = measure_markerless(self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects())
                self.assertEqual(record["status"], "rejected")
                self.assertEqual(record["stage"], "edges")
                self.assertEqual(record["technical_failure"], expected)
                self.assertIsNone(record["measurements"][0]["height_m"])
                self.assertIsNone(record["suggestion"])

    def test_failed_support_search_is_retained_without_a_proposal(self):
        rejected = {"status": "rejected", "reason": "Scene directions are ambiguous.",
                    "diagnostics": {}, "geometry": None, "line_groups": {}}

        def failed_search(*args, audit=None):
            if audit is not None:
                audit.update(complete=False, unchecked=[{"query": "white board", "reason": "detection_failed"}])
            return []

        with (
            patch("src.markerless_measure.locate_measurement_edges", side_effect=self.edges),
            patch("src.markerless_measure.estimate_scene_directions", return_value=rejected),
            patch("src.markerless_measure.find_rectangular_support_candidates", side_effect=failed_search),
        ):
            record = measure_markerless(self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects())
        self.assertFalse(record["support_search"]["complete"])
        self.assertEqual(record["support_search"]["unchecked"][0]["reason"], "detection_failed")

    def test_output_paths_cannot_replace_an_input_or_claim_a_replay_directory(self):
        with self.assertRaisesRegex(ValueError, "overwrite the input image"):
            measure_markerless(self.output / "run.json", "cabinet", "crate", 0.2, self.output, DetectedObjects())
        with self.assertRaisesRegex(ValueError, "separate artifact paths"):
            measure_markerless(self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects(),
                               self.output / "overlay.png" / "replay")
        self.assertFalse(self.output.exists())

    def test_markerless_label_near_photo_edge_stays_inside_the_image(self):
        image = np.full((480, 640, 3), 245, dtype=np.uint8)
        record = {"mode": "markerless", "status": "ok", "geometry": None, "line_groups": {},
                  "reference": {"object_id": "reference", "height_m": 0.20}, "measurements": [],
                  "objects": {"reference": [[602, 415], [625, 12]]}}
        with patch("src.results._label") as label:
            _overlay(image, record)
        _, text, (x, y), _, scale = label.call_args_list[0].args
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, 3 * scale)
        self.assertLess(x + width, image.shape[1])
        self.assertGreater(y - height, 0)

    def test_projected_heights_with_finite_and_infinite_directions_and_swapped_depth(self):
        for angles in ((0, 0, 0), (16, 8, 2)):
            for depth in (4.0, 6.0):
                with self.subTest(angles=angles, target_depth=depth):
                    image, backend = projected_scene(angles, depth, (0, 1, 2))
                    self.image.write_bytes(cv2.imencode(".png", image)[1].tobytes())
                    result = measure_markerless(
                        self.image, "reference crate", "target crate", 0.63, self.output, backend,
                    )
                    (measurement,) = result["measurements"]
                    self.assertEqual(result["status"], "ok", measurement["reason"])
                    self.assertAlmostEqual(measurement["height_m"], 0.94, delta=0.02)
                    vanishing = result["geometry"]["vanishing_points"]
                    self.assertEqual(vanishing["v"][2] == 0, angles == (0, 0, 0))

    def test_projected_scene_without_independent_vertical_evidence_refuses_height(self):
        image, backend = projected_scene((0, 0, 0), 4.0, (0, 2))
        self.image.write_bytes(cv2.imencode(".png", image)[1].tobytes())
        result = measure_markerless(self.image, "reference crate", "target crate", 0.63, self.output, backend)

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["stage"], "scene_directions")
        self.assertIn("two floor directions", result["suggestion"])
        self.assertIsNone(result["measurements"][0]["height_m"])

    def test_later_rejection_does_not_replace_earlier_successful_replay(self):
        with (
            patch("src.markerless_measure.locate_measurement_edges", side_effect=self.edges),
            patch("src.markerless_measure.estimate_scene_directions", return_value=self.directions),
            patch("src.markerless_measure.select_measurement_pair", return_value={
                "status": "ok", "reason": "observed_common_floor", "objects": self.points, "diagnostics": {},
            }),
        ):
            measure_markerless(
                self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects(), debug_dir=self.replay,
            )
        saved = {path.name: path.read_bytes() for path in self.replay.iterdir()}
        self.assertIn("objects.txt", saved)
        measure_markerless(
            self.image, "cabinet", "crate", 0.2, self.output, DetectedObjects(), debug_dir=self.replay,
        )
        self.assertEqual({path.name: path.read_bytes() for path in self.replay.iterdir()}, saved)
