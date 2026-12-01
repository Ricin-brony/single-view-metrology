import unittest

import numpy as np

from src.markerless import BackendUnavailableError, Detection, SpatialView, observe_markerless


class FakeBackend:
    def __init__(self, detections, masks, descriptions=None):
        self.detections = detections
        self.masks = masks
        self.descriptions = descriptions or {"reference": "short box", "target": "tall cabinet"}

    def detect(self, image, descriptions):
        if descriptions != self.descriptions:
            return {}
        return self.detections

    def segment(self, image, box):
        return self.masks[box]


class ViewBackend(FakeBackend):
    def __init__(self, candidates, masks, views):
        super().__init__({"reference": candidates, "target": candidates}, masks,
                         {"reference": "chair", "target": "chair"})
        self.views = views

    def detect_spatial_views(self, image, description, direction):
        if description != "chair" or direction != "right":
            return []
        return [SpatialView(name, window, tuple(candidates)) for name, window, candidates in self.views]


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

    def observe_spatial(self, reference, target, reference_query, target_query):
        backend = FakeBackend(
            self.detections, self.masks, {"reference": reference_query, "target": target_query},
        )
        return observe_markerless(self.image, reference, target, 0.42, backend)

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

    def test_selects_same_phrase_by_side_despite_reversed_size_and_score(self):
        candidates = [self.target, self.reference]
        self.detections = {"reference": candidates, "target": candidates}

        for reference, target, reference_index, target_index in (
            ("left chair", "chair on the right", 1, 0),
            ("rightmost chair", "leftmost chair", 0, 1),
            ("画面左侧的 chair", "chair（右边）", 1, 0),
            ("左边椅子", "右边的椅子", 1, 0),
            ("椅子（右边）", "椅子在左侧", 0, 1),
        ):
            with self.subTest(reference=reference, target=target):
                result = self.observe_spatial(reference, target, "chair", "chair")

                self.assertEqual(result.status, "ok")
                self.assertEqual(result.reference.description, reference)
                self.assertEqual(result.target.description, target)
                self.assertEqual(result.reference.detection, candidates[reference_index])
                self.assertEqual(result.target.detection, candidates[target_index])
                self.assertEqual(result.detections["reference"], tuple(candidates))
                self.assertEqual(result.role_selections["reference"].detector_query, "chair")
                self.assertEqual(result.role_selections["reference"].reason, "spatial_order")
                self.assertEqual(result.role_selections["reference"].selected_candidate_index, reference_index)
                self.assertEqual(result.role_selections["target"].selected_candidate_index, target_index)

    def test_preserves_appearance_modifiers_in_spatial_query(self):
        result = self.observe_spatial("left short box", "tall cabinet", "short box", "tall cabinet")

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.role_selections["reference"].direction, "left")
        self.assertEqual(result.role_selections["reference"].reason, "spatial_side")
        self.assertEqual(result.role_selections["target"].reason, "unique_candidate")

    def test_translates_only_listed_chinese_object_phrases(self):
        for description, query in (
            ("椅子", "chair"), ("柜子", "cabinet"), ("箱子", "box"), ("纸箱", "cardboard box"),
            ("书架", "bookshelf"), ("冰箱", "refrigerator"), ("烤箱", "oven"), ("桌子", "table"),
            ("花瓶", "vase"), ("小柜", "small cabinet"), ("高柜", "tall cabinet"),
        ):
            with self.subTest(description=description):
                result = self.observe_spatial(description, "cabinet", query, "cabinet")

                self.assertEqual(result.status, "ok")
                self.assertEqual(result.reference.description, description)
                self.assertEqual(result.role_selections["reference"].detector_query, query)
                self.assertIsNone(result.role_selections["reference"].direction)

    def test_keeps_candidates_with_close_centers_unresolved(self):
        other = Detection((0, 0, 6.5, 5), 0.99, "box")
        self.detections["reference"].append(other)
        self.masks.clear()

        result = self.observe_spatial("left box", "cabinet", "box", "cabinet")

        self.assertEqual(result.status, "ambiguous_object")
        self.assertEqual(result.detections["reference"], (self.reference, other))
        self.assertEqual(result.role_selections["reference"].reason, "spatial_tie")
        self.assertIsNone(result.role_selections["reference"].selected_candidate_index)

    def test_keeps_weak_spatial_extreme_unresolved(self):
        left_chair = Detection(self.reference.box, 0.540, "chair")
        right_chair = Detection(self.target.box, 0.584, "chair")
        impostor = Detection((0, 0, 2, 4), 0.311, "chair")
        candidates = [right_chair, impostor, left_chair]
        self.detections = {"reference": candidates, "target": candidates}
        mask = np.zeros((12, 20), dtype=bool)
        mask[:4, :2] = True
        self.masks[impostor.box] = mask

        result = self.observe_spatial("left chair", "right chair", "chair", "chair")

        self.assertEqual(result.status, "ambiguous_object")
        self.assertEqual(result.detections["reference"], tuple(candidates))
        self.assertEqual(result.role_selections["reference"].reason, "spatial_low_support")
        self.assertIsNone(result.role_selections["reference"].selected_candidate_index)
        self.assertEqual(result.role_selections["target"].selected_candidate_index, 0)

    def test_allows_spatial_selection_at_score_gap_threshold(self):
        candidates = [Detection(self.reference.box, 0.70), Detection(self.target.box, 0.90)]
        self.detections = {"reference": candidates, "target": candidates}

        result = self.observe_spatial("left chair", "right chair", "chair", "chair")

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reference.detection, candidates[0])
        self.assertEqual(result.target.detection, candidates[1])

    def observe_pair_with_views(self, candidates, views):
        backend = ViewBackend(candidates, self.masks, views)
        return observe_markerless(self.image, "right chair", "left chair", 0.42, backend)

    def test_accepts_weak_initial_detection_corroborated_in_separate_views(self):
        weak = Detection(self.target.box, 0.31, "chair")
        alternate = Detection(self.target.box, 0.54, "chair")
        candidates = [self.reference, weak]

        result = self.observe_pair_with_views(candidates, (
            ("mirror", (0, 20), [alternate]), ("right crop", (4, 20), [alternate]),
        ))

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reference.detection, weak)
        self.assertEqual(result.target.detection, self.reference)
        self.assertEqual(result.detections["reference"], tuple(candidates))
        self.assertEqual(result.role_selections["reference"].reason, "spatial_joint_corroborated")
        self.assertEqual(result.role_selections["reference"].supporting_views, ["mirror", "right crop"])

    def test_recovers_a_second_instance_corroborated_in_overlapping_views(self):
        alternate = Detection(self.target.box, 0.64, "chair")

        result = self.observe_pair_with_views([self.reference], (
            ("mirror", (0, 20), [alternate]), ("right crop", (4, 20), [alternate]),
        ))

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reference.detection, alternate)
        self.assertEqual(result.target.detection, self.reference)
        self.assertEqual(result.role_selections["reference"].selected_candidate_index, 1)
        self.assertEqual(result.detections["reference"], (self.reference, alternate))
        self.assertEqual(result.role_selections["reference"].reason, "spatial_joint_recovered")

    def test_recovery_requires_more_than_one_crop_window(self):
        result = self.observe_pair_with_views([self.reference], (
            ("crop", (4, 20), [self.target]), ("mirrored crop", (4, 20), [self.target]),
        ))

        self.assertEqual(result.status, "ambiguous_object")
        self.assertEqual(result.detections["reference"], (self.reference,))

    def test_crop_seam_cannot_corroborate_a_full_image_candidate(self):
        alternate = Detection(self.target.box, 0.64, "chair")
        result = self.observe_pair_with_views([self.reference], (
            ("mirror", (0, 20), [alternate]), ("crop at seam", (8, 20), [alternate]),
        ))

        self.assertEqual(result.status, "ambiguous_object")
        self.assertEqual(result.detections["reference"], (self.reference,))

    def test_new_pair_candidate_requires_same_phrase_in_an_intact_view(self):
        alternate = Detection(self.target.box, 0.64, "chair")
        full_frame_unlabeled = Detection(self.target.box, 0.28)

        result = self.observe_pair_with_views([self.reference], (
            ("full mirror", (0, 20), [full_frame_unlabeled]),
            ("wider crop", (4, 20), [alternate]), ("narrower crop", (7, 20), [alternate]),
        ))

        self.assertEqual(result.status, "ambiguous_object")

    def test_new_pair_candidate_can_use_weak_intact_view_with_exact_phrase(self):
        alternate = Detection(self.target.box, 0.64, "chair")
        full_frame_weak = Detection(self.target.box, 0.253, "chair")

        result = self.observe_pair_with_views([self.reference], (
            ("full original", (0, 20), [full_frame_weak]),
            ("right crop", (4, 20), [alternate]),
        ))

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reference.detection, alternate)

    def test_two_intact_detections_can_use_crop_only_corroboration(self):
        weak = Detection(self.target.box, 0.31, "chair")
        alternate = Detection(self.target.box, 0.64, "chair")

        result = self.observe_pair_with_views([self.reference, weak], (
            ("wider crop", (4, 20), [alternate]), ("narrower crop", (7, 20), [alternate]),
        ))

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.reference.detection, weak)

    def test_recovery_rejects_competing_repeated_instances(self):
        alternatives = [Detection((8, 1, 12, 11), 0.65, "chair"), Detection((14, 2, 20, 11), 0.60, "chair")]

        result = self.observe_pair_with_views([self.reference], (
            ("mirror", (0, 20), alternatives), ("right crop", (4, 20), alternatives),
        ))

        self.assertEqual(result.status, "ambiguous_object")
        self.assertIsNone(result.reference)

    def test_recovery_vetoes_a_confident_farther_instance_seen_once(self):
        middle = Detection((9, 1, 12, 11), 0.48, "chair")
        farther = Detection((14, 2, 19, 11), 0.91, "chair")
        mask = np.zeros(self.image.shape[:2], dtype=bool)
        mask[1:11, 9:12] = True
        self.masks[middle.box] = mask

        result = self.observe_pair_with_views([self.reference], (
            ("mirror", (0, 20), [middle, farther]),
            ("right crop", (4, 20), [Detection(middle.box, 0.31, "chair")]),
        ))

        self.assertEqual(result.status, "ambiguous_object")
        self.assertIsNone(result.reference)

    def test_repeated_weak_views_do_not_resolve_a_missing_instance(self):
        weak = Detection(self.target.box, 0.38, "chair")

        result = self.observe_pair_with_views([self.reference], (
            ("mirror", (0, 20), [weak]), ("right crop", (4, 20), [weak]),
        ))

        self.assertEqual(result.status, "ambiguous_object")

    def test_recovered_pair_still_refuses_reused_instance_masks(self):
        mask = np.ones(self.image.shape[:2], dtype=bool)
        self.masks[self.reference.box] = mask
        self.masks[self.target.box] = mask
        alternate = Detection(self.target.box, 0.64, "chair")

        result = self.observe_pair_with_views([self.reference], (
            ("mirror", (0, 20), [alternate]), ("right crop", (4, 20), [alternate]),
        ))

        self.assertEqual(result.status, "same_object")

    def test_wrong_side_or_center_singleton_does_not_resolve_role(self):
        for box in ((0, 5, 6, 12), (7, 5, 13.5, 12)):
            with self.subTest(box=box):
                candidate = Detection(box, 0.99, "box")
                self.detections["reference"] = [candidate]
                self.masks.clear()

                result = self.observe_spatial("box on the right", "cabinet", "box", "cabinet")

                self.assertEqual(result.status, "ambiguous_object")
                self.assertIn("reference", result.message)
                self.assertEqual(result.detections["reference"], (candidate,))
                self.assertEqual(result.role_selections["reference"].reason, "spatial_side_unresolved")
                self.assertIsNone(result.role_selections["reference"].selected_candidate_index)

    def test_preserves_unsupported_or_conflicting_phrases_for_detector(self):
        self.detections["reference"].append(Detection((12, 2, 16, 5), 0.77))
        for description in (
            "left-facing box", "box on the right of the door", "left of the door", "left box on the right",
            "左侧的红椅子", "门旁高柜", "暖气片",
        ):
            with self.subTest(description=description):
                result = self.observe_spatial(description, "cabinet", description, "cabinet")

                self.assertEqual(result.status, "ambiguous_object")
                self.assertIn("reference", getattr(result, "role_selections", {}))
                selection = result.role_selections["reference"]
                self.assertEqual(selection.detector_query, description)
                self.assertIsNone(selection.direction)
                self.assertEqual(selection.reason, "multiple_candidates")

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

    def test_rejects_a_mask_containing_almost_all_of_the_other_mask(self):
        larger_box = (0, 1, 13, 12)
        self.detections["target"] = [Detection(larger_box, 0.87)]
        mask = np.zeros((12, 20), dtype=bool)
        mask[1:12, :13] = True
        mask[5, 0] = False
        self.masks[larger_box] = mask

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
