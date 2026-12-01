import unittest

import numpy as np

from src.markerless import BackendUnavailableError, Detection, observe_markerless


class FakeBackend:
    def __init__(self, detections, masks):
        self.detections = detections
        self.masks = masks

    def detect(self, image, descriptions):
        assert descriptions == {"reference": "short box", "target": "tall cabinet"}
        return self.detections

    def segment(self, image, box):
        return self.masks[box]


class MarkerlessObservationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((12, 20, 3), dtype=np.uint8)
        self.reference = Detection((0, 5, 6, 12), 0.92, "box")
        self.target = Detection((8.5, 1, 20, 12), 0.81, "cabinet")
        self.detections = {"reference": [self.reference], "target": [self.target]}
        reference_mask = np.zeros((12, 20), dtype=bool)
        reference_mask[5:12, 0:6] = True
        target_mask = np.zeros((12, 20), dtype=bool)
        target_mask[1:12, 9:20] = True
        self.masks = {self.reference.box: reference_mask, self.target.box: target_mask}

    def observe(self, height=0.42):
        backend = FakeBackend(self.detections, self.masks)
        return observe_markerless(self.image, " short box ", "tall cabinet", height, backend)

    def test_returns_pixel_observations_without_height_estimates(self):
        result = self.observe()

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reference.description, "short box")
        self.assertEqual(result.target.description, "tall cabinet")
        self.assertEqual(result.reference.box, (0, 5, 6, 12))
        self.assertEqual(result.target.score, 0.81)
        self.assertEqual(result.target.detection.label, "cabinet")
        self.assertEqual(result.reference.mask.dtype, np.bool_)
        self.assertEqual(result.reference.mask.shape, (12, 20))
        self.assertTrue(result.reference.mask[11, 0])
        self.assertFalse(result.reference.mask[4, 0])
        self.assertTrue(result.target.mask[11, 19])
        self.assertFalse(result.target.mask[0, 19])
        self.assertEqual(result.detections["reference"], (self.reference,))
        self.assertFalse(hasattr(result, "height_m"))
        self.assertFalse(hasattr(result.target, "height_m"))

    def test_keeps_both_ambiguous_candidates_instead_of_selecting_highest_score(self):
        other = Detection((13, 0, 19, 6), 0.99, "cabinet")
        self.detections["target"].append(other)
        self.masks.clear()

        result = self.observe()

        self.assertEqual(result.status, "ambiguous_object")
        self.assertIn("target", result.message)
        self.assertIsNone(result.target)
        self.assertEqual(result.detections["target"], (self.target, other))

    def test_reports_missing_role_with_the_other_role_candidates(self):
        self.detections.pop("reference")
        self.masks.clear()

        result = self.observe()

        self.assertEqual(result.status, "missing_object")
        self.assertIn("reference", result.message)
        self.assertEqual(result.detections, {"reference": (), "target": (self.target,)})

    def test_reports_missing_backend(self):
        result = observe_markerless(self.image, "box", "cabinet", 0.42)

        self.assertEqual(result.status, "backend_unavailable")
        self.assertIn("backend", result.message)

    def test_preserves_unavailable_model_reason(self):
        class UnavailableBackend(FakeBackend):
            def detect(self, image, descriptions):
                raise BackendUnavailableError("Local weights were not found")

        backend = UnavailableBackend(self.detections, self.masks)
        result = observe_markerless(self.image, "box", "cabinet", 0.42, backend)

        self.assertEqual(result.status, "backend_unavailable")
        self.assertIn("Local weights", result.message)

    def test_supplies_a_reason_when_backend_reports_unavailable_without_details(self):
        class DetectorUnavailable(FakeBackend):
            def detect(self, image, descriptions):
                raise BackendUnavailableError

        class SegmenterUnavailable(FakeBackend):
            def segment(self, image, box):
                raise BackendUnavailableError

        for backend_type, stage in ((DetectorUnavailable, "detector"), (SegmenterUnavailable, "segmenter")):
            with self.subTest(stage=stage):
                backend = backend_type(self.detections, self.masks)
                result = observe_markerless(self.image, "short box", "tall cabinet", 0.42, backend)

                self.assertEqual(result.status, "backend_unavailable")
                self.assertIn(stage, result.message)

    def test_returns_backend_inference_failure_with_context(self):
        class FailingBackend(FakeBackend):
            def segment(self, image, box):
                raise RuntimeError("Model ran out of memory")

        backend = FailingBackend(self.detections, self.masks)
        result = observe_markerless(self.image, "short box", "tall cabinet", 0.42, backend)

        self.assertEqual(result.status, "backend_error")
        self.assertIn("reference", result.message)
        self.assertIn("memory", result.message)
        self.assertEqual(result.detections["target"], (self.target,))

    def test_rejects_invalid_reference_height_before_running_detection(self):
        for height in (0, -1, float("nan"), float("inf"), "0.42", True):
            with self.subTest(height=height):
                result = observe_markerless(self.image, "box", "cabinet", height, object())

                self.assertEqual(result.status, "invalid_input")
                self.assertIn("height", result.message)

    def test_rejects_blank_description_and_empty_image(self):
        for image, description, diagnostic in (
            (self.image, "   ", "description"),
            (np.empty((0, 20, 3), dtype=np.uint8), "box", "image"),
        ):
            with self.subTest(diagnostic=diagnostic):
                result = observe_markerless(image, description, "cabinet", 0.42, object())

                self.assertEqual(result.status, "invalid_input")
                self.assertIn(diagnostic, result.message)

    def test_rejects_boxes_that_are_not_valid_full_image_coordinates(self):
        for box in ((0, 0, 21, 10), (-1, 0, 6, 6), (6, 0, 6, 4), (0, 0, float("nan"), 4)):
            with self.subTest(box=box):
                self.detections["target"] = [Detection(box, 0.71)]

                result = self.observe()

                self.assertEqual(result.status, "backend_error")
                self.assertIn("target", result.message)
                self.assertIn("box", result.message)

    def test_rejects_nonfinite_or_out_of_range_scores(self):
        for score in (float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(score=score):
                self.detections["target"] = [Detection(self.target.box, score)]

                result = self.observe()

                self.assertEqual(result.status, "backend_error")
                self.assertIn("score", result.message)

    def test_rejects_empty_wrong_size_or_wrong_type_masks(self):
        for mask in (
            np.zeros((12, 20), dtype=bool),
            np.ones((11, 20), dtype=bool),
            np.ones((12, 20), dtype=np.uint8),
        ):
            with self.subTest(shape=mask.shape, dtype=mask.dtype):
                self.masks[self.target.box] = mask

                result = self.observe()

                self.assertEqual(result.status, "invalid_mask")
                self.assertIn("target", result.message)

    def test_rejects_identical_boxes_or_masks_for_both_roles(self):
        other_box = (0, 5, 6.5, 12)
        self.detections["target"] = [Detection(other_box, 0.87)]
        self.masks[other_box] = self.masks[self.reference.box].copy()
        self.assertEqual(self.observe().status, "same_object")

        self.detections["target"] = [Detection(self.reference.box, 0.87)]
        self.masks.clear()
        result = self.observe()

        self.assertEqual(result.status, "same_object")
        self.assertIsNone(result.target)

    def test_rejects_nonempty_mask_entirely_outside_its_box(self):
        mask = np.zeros((12, 20), dtype=bool)
        mask[0, 0] = True
        self.masks[self.target.box] = mask

        result = self.observe()

        self.assertEqual(result.status, "invalid_mask")
        self.assertIn("target", result.message)
        self.assertIn("box", result.message)

    def test_rejects_near_identical_silhouettes_from_slightly_different_boxes(self):
        other_box = (0, 5, 6.5, 12)
        self.detections["target"] = [Detection(other_box, 0.87)]
        mask = self.masks[self.reference.box].copy()
        mask[5, 6] = True
        self.masks[other_box] = mask

        result = self.observe()

        self.assertEqual(result.status, "same_object")
        self.assertIsNone(result.reference)
        self.assertIsNone(result.target)

    def test_accepts_distinct_masks_with_some_overlap(self):
        other_box = (5.5, 5, 20, 12)
        self.detections["target"] = [Detection(other_box, 0.87)]
        mask = np.zeros((12, 20), dtype=bool)
        mask[5:12, 5:20] = True
        self.masks[other_box] = mask

        result = self.observe()

        self.assertEqual(result.status, "ok")
        self.assertTrue(result.reference.mask[11, 5])
        self.assertTrue(result.target.mask[11, 5])


if __name__ == "__main__":
    unittest.main()
