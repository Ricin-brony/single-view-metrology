import json
import unittest

import cv2
import numpy as np

from src.markerless import BackendUnavailableError, Detection, MarkerlessObservation, ObservedObject
from src.markerless_support import find_rectangular_support_candidates, select_measurement_pair


class FloorBackend:
    def __init__(self, floor, detections):
        self.floor = floor
        self.detections = detections

    def detect(self, image, descriptions):
        return {"reference": self.detections} if descriptions == {"reference": "floor"} else {}

    def segment(self, image, box):
        return self.floor


class SurfaceBackend:
    def __init__(self, surfaces):
        self.surfaces = {query: entries if isinstance(entries, list) else [entries] for query, entries in surfaces.items()}

    def detect(self, image, descriptions):
        return {
            role: [candidate for candidate, _ in self.surfaces.get(query, [])]
            for role, query in descriptions.items()
        }

    def segment(self, image, box):
        return next(mask for entries in self.surfaces.values() for detection, mask in entries if detection.box == box)


def edge(base, top, horizontal=None, score=0.90):
    def boundary(point):
        direction = np.array([1, 0]) if horizontal is None else np.asarray(horizontal) - point
        return [list(point), (point + direction * (22 / np.linalg.norm(direction))).tolist()]

    return {
        "base": list(base), "top": list(top), "score": score,
        "evidence": {"base_boundary_segment": boundary(base), "top_boundary_segment": boundary(top)},
    }


class MeasurementPairTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((120, 180, 3), dtype=np.uint8)
        self.floor_detections = [Detection((0, 76, 180, 120), 0.86, "floor")]
        self.geometry = {"vanishing_points": {"v": [0, 1, 0], "h1": [1, 0, 0], "h2": [90, 20, 1]}}
        self.reference = edge((26, 80), (26, 30))
        self.target = edge((111, 90), (111, 35))
        self.scene(self.reference, self.target)

    def scene(self, reference, target):
        self.edges = {
            "reference": {"status": "ok", "candidates": [reference]},
            "target": {"status": "ok", "candidates": [target]},
        }
        objects = {}
        for role, candidate in (("reference", reference), ("target", target)):
            evidence = candidate["evidence"]
            points = [*evidence["top_boundary_segment"], *reversed(evidence["base_boundary_segment"])]
            mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 1)
            x, y, width, height = cv2.boundingRect(mask)
            detection = Detection((x, y, x + width, y + height), 0.9, "box")
            objects[role] = ObservedObject("box", detection, mask.astype(bool))
        self.observation = MarkerlessObservation("ok", "segmented", **objects)
        self.floor = np.zeros(self.image.shape[:2], dtype=bool)
        self.floor[76:] = True
        self.floor &= ~(objects["reference"].mask | objects["target"].mask)

    def select(self, backend=None, **options):
        if backend is None:
            backend = FloorBackend(self.floor, self.floor_detections)
        return select_measurement_pair(self.image, self.observation, self.edges, self.geometry, backend, **options)

    def test_accepts_distinct_feet_neighboring_one_visible_floor_component(self):
        result = self.select()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["reason"], "observed_common_floor")
        self.assertEqual(result["objects"], {"reference": [[26, 80], [26, 30]], "target": [[111, 90], [111, 35]]})
        self.assertEqual(result["diagnostics"]["selected_candidate_indices"], {"reference": 0, "target": 0})
        self.assertIn("assumption", result["diagnostics"])
        json.dumps(result, allow_nan=False)

    def test_accepts_axes_and_boundaries_converging_to_finite_vanishing_points(self):
        self.geometry = {"vanishing_points": {"v": [90, 280, 1], "h1": [-170, 20, 1], "h2": [340, 20, 1]}}
        reference = edge((50, 81), (40, 31.25), horizontal=(340, 20))
        target = edge((120, 94), (127.5, 47.5), horizontal=(340, 20))
        self.scene(reference, target)

        result = self.select()

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["objects"]["target"], [[120, 94], [127.5, 47.5]])

    def test_rejects_disconnected_floor_patches_even_with_both_feet_adjacent(self):
        self.floor[:, 65:106] = False

        result = self.select()

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "uncertain_common_support")
        self.assertEqual(result["objects"], {})

    def rigid_surface(self, label, query):
        self.scene(edge((43, 82), (43, 30)), self.target)
        surface = np.zeros(self.image.shape[:2], dtype=np.uint8)
        # Side boundaries converge towards the depth vanishing point at (90, 20).
        contour = np.array([[48, 65], [128, 65], [169, 113], [3, 113]], dtype=np.int32)
        cv2.fillConvexPoly(surface, contour, 1)
        floor = np.zeros_like(self.floor)
        floor[101:] = True
        return {
            "floor": (Detection((0, 101, 180, 120), 0.86, "floor"), floor),
            query: (Detection((3, 65, 170, 114), 0.84, label), surface.astype(bool)
                    & ~self.observation.reference.mask & ~self.observation.target.mask),
        }

    def test_accepts_one_shared_board_above_the_floor(self):
        result = self.select(SurfaceBackend(self.rigid_surface("white board", "white board")))

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["reason"], "observed_common_board")
        self.assertEqual(result["diagnostics"]["support_type"], "board")
        json.dumps(result, allow_nan=False)

    def test_accepts_one_shared_rectangular_tabletop(self):
        result = self.select(SurfaceBackend(self.rigid_surface("tabletop", "tabletop")))

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["reason"], "observed_common_tabletop")
        self.assertEqual(result["diagnostics"]["support_type"], "tabletop")

    def test_point_prompts_can_recover_a_small_gap_in_a_single_contact_board(self):
        surfaces = self.rigid_surface("white board", "white board")
        detection, complete = surfaces["white board"]
        with_gap = complete.copy()
        with_gap[90:98, 108:116] = False
        surfaces["white board"] = detection, with_gap

        class PointBackend(SurfaceBackend):
            def segment_support(self, image, box, positive_points, negative_points):
                self.prompts = box, positive_points, negative_points
                return complete, ~complete

        initial = self.select(SurfaceBackend(surfaces))
        self.assertEqual(initial["reason"], "uncertain_common_support")
        backend = PointBackend(surfaces)
        result = self.select(backend)

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["objects"], {"reference": [[43, 82], [43, 30]], "target": [[111, 90], [111, 35]]})
        box, positives, negatives = backend.prompts
        self.assertEqual(box, detection.box)
        self.assertEqual(len(positives), 1)
        self.assertTrue(all(with_gap[y, x] and np.hypot(x - 111, y - 90) > 10 for x, y in positives))
        self.assertEqual(len(negatives), 2)
        for role, (x, y) in zip(("reference", "target"), negatives, strict=True):
            self.assertTrue(getattr(self.observation, role).mask[y, x])
        self.assertEqual(result["diagnostics"]["surface_refinement_attempts"][0]["reason"], "observed_common_board")

    def test_point_prompts_are_not_used_to_join_disconnected_supports(self):
        surfaces = self.rigid_surface("white board", "white board")
        surfaces["white board"][1][:, 65:105] = False

        class PointBackend(SurfaceBackend):
            def segment_support(self, image, box, positive_points, negative_points):
                raise AssertionError("two separate contacts are not a segmentation gap")

        self.assertEqual(self.select(PointBackend(surfaces))["status"], "rejected")

    def test_point_prompts_cannot_bridge_another_component_when_one_foot_has_a_gap(self):
        surfaces = self.rigid_surface("white board", "white board")
        detection, complete = surfaces["white board"]
        with_gap = complete.copy()
        with_gap[:, 75] = False
        with_gap[90:98, 108:116] = False
        surfaces["white board"] = detection, with_gap

        class PointBackend(SurfaceBackend):
            def segment_support(self, image, box, positive_points, negative_points):
                return (complete,)

        result = self.select(PointBackend(surfaces))
        self.assertEqual(result["reason"], "uncertain_common_support")
        self.assertFalse(result["objects"])

    def test_unavailable_point_backend_blocks_acceptance_of_a_competing_support(self):
        surfaces = self.rigid_surface("white board", "white board")
        detection, complete = surfaces["white board"]
        with_gap = complete.copy()
        with_gap[90:98, 108:116] = False
        surfaces["white board"] = detection, with_gap
        surfaces["tabletop"] = Detection((2, 64, 171, 115), 0.84, "tabletop"), with_gap

        class PointBackend(SurfaceBackend):
            def segment_support(self, image, box, positive_points, negative_points):
                if box == detection.box:
                    raise BackendUnavailableError("fixture did not finish the board prompt")
                return (complete,)

        result = self.select(PointBackend(surfaces))
        self.assertEqual(result["status"], "rejected")
        retries = result["diagnostics"]["surface_refinement_attempts"]
        self.assertEqual(retries[0]["reason"], "support_backend_unavailable")

    def test_identifies_board_when_floor_query_detects_the_same_mask(self):
        surfaces = self.rigid_surface("white board", "white board")
        board_detection, board_mask = surfaces["white board"]
        surfaces["floor"] = (Detection(board_detection.box, 0.88, "floor"), board_mask)

        result = self.select(SurfaceBackend(surfaces))

        self.assertEqual(result["reason"], "observed_common_board")

    def test_floor_fallback_cannot_bypass_failed_board_outline(self):
        self.scene(edge((43, 82), (43, 30)), edge((111, 82), (111, 35)))
        panel = np.zeros_like(self.floor)
        panel[83:113, 4:170] = True
        box = (4, 82, 170, 114)
        backend = SurfaceBackend({
            "white board": (Detection(box, 0.85, "white board"), panel),
            "floor": (Detection(box, 0.90, "floor"), panel),
        })

        result = self.select(backend)

        self.assertEqual(result["status"], "rejected")
        floor = next(entry for entry in result["diagnostics"]["surface_attempts"] if entry["query"] == "floor")
        self.assertEqual(floor["reason"], "conflicting_support_labels")

    def test_nearly_identical_segmentations_can_corroborate_one_board(self):
        surfaces = self.rigid_surface("white board", "white board")
        detection, mask = surfaces["white board"]
        surfaces["white board"] = [(detection, mask), (Detection((1, 61, 171, 117), 0.78, "white board"), mask)]

        result = self.select(SurfaceBackend(surfaces))

        self.assertEqual(result["reason"], "observed_common_board")
        attempt = result["diagnostics"]["surface_attempts"][0]
        self.assertEqual(attempt["verified_candidate_indices"], [0, 1])

    def test_distinct_verified_board_surfaces_remain_ambiguous(self):
        surfaces = self.rigid_surface("white board", "white board")
        detection, mask = surfaces["white board"]
        different = mask.copy()
        different[:75] = False
        surfaces["white board"] = [(detection, mask), (Detection((1, 75, 171, 117), 0.78, "white board"), different)]

        result = self.select(SurfaceBackend(surfaces))

        self.assertEqual(result["reason"], "ambiguous_support_detection")
        self.assertEqual(result["diagnostics"]["surface_attempts"][0]["verified_candidate_indices"], [0, 1])

    def test_proposes_a_contact_supported_mask_before_scene_directions(self):
        surfaces = self.rigid_surface("white board", "white board")

        candidates = find_rectangular_support_candidates(
            self.image, self.observation, self.edges, SurfaceBackend(surfaces),
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["support_type"], "board")
        self.assertEqual(candidates[0]["candidate_index"], 0)
        np.testing.assert_array_equal(candidates[0]["mask"], surfaces["white board"][1])

    def test_pre_geometry_proposal_refuses_disconnected_contact(self):
        surfaces = self.rigid_surface("white board", "white board")
        surfaces["white board"][1][:, 65:105] = False

        candidates = find_rectangular_support_candidates(
            self.image, self.observation, self.edges, SurfaceBackend(surfaces),
        )

        self.assertEqual(candidates, [])

    def test_proposal_audit_reports_an_unevaluated_tabletop(self):
        class UnavailableTabletop(SurfaceBackend):
            def detect(self, image, descriptions):
                if "tabletop" in descriptions.values():
                    raise BackendUnavailableError("Could not evaluate tabletop")
                return super().detect(image, descriptions)

        surfaces = self.rigid_surface("white board", "white board")
        audit = {}
        candidates = find_rectangular_support_candidates(
            self.image, self.observation, self.edges, UnavailableTabletop(surfaces), audit=audit,
        )

        self.assertEqual(len(candidates), 1)
        self.assertFalse(audit["complete"])
        self.assertEqual(audit["unchecked"], [{"query": "tabletop", "reason": "detection_failed"}])

    def test_final_check_can_require_previously_used_support_component(self):
        surfaces = self.rigid_surface("white board", "white board")
        first, mask = surfaces["white board"]
        surfaces["white board"] = [(first, mask), (Detection((1, 61, 171, 117), 0.91, "white board"), mask)]
        backend = SurfaceBackend(surfaces)
        proposal, = find_rectangular_support_candidates(
            self.image, self.observation, self.edges, backend,
        )

        result = self.select(backend, required_surface=proposal)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["diagnostics"]["support_query"], "white board")
        self.assertEqual(result["diagnostics"]["selected_surface_candidate_index"], 0)

    def test_final_check_rejects_changed_required_surface_mask(self):
        surfaces = self.rigid_surface("white board", "white board")
        backend = SurfaceBackend(surfaces)
        proposal, = find_rectangular_support_candidates(
            self.image, self.observation, self.edges, backend,
        )
        proposal["mask"] = np.roll(proposal["mask"], 30, axis=0)

        result = self.select(backend, required_surface=proposal)

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "required_support_changed")

    def test_rejects_bed_label_from_board_query_even_with_contact(self):
        result = self.select(SurfaceBackend(self.rigid_surface("bed", "white board")))

        self.assertEqual(result["status"], "rejected")
        attempt = next(entry for entry in result["diagnostics"]["surface_attempts"] if entry["query"] == "white board")
        self.assertFalse(attempt["candidates"][0]["qualifies"])

    def test_rejects_disconnected_board_even_when_both_feet_have_local_contact(self):
        surfaces = self.rigid_surface("white board", "white board")
        surfaces["white board"][1][:, 65:105] = False

        result = self.select(SurfaceBackend(surfaces))

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "uncertain_common_support")

    def test_rejects_upright_panel_mislabeled_as_board(self):
        self.scene(edge((43, 82), (43, 30)), edge((111, 82), (111, 35)))
        panel = np.zeros_like(self.floor)
        panel[83:113, 4:170] = True
        backend = SurfaceBackend({"white board": (Detection((4, 82, 170, 114), 0.9, "white board"), panel)})

        result = self.select(backend)

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "insufficient_support_outline")

    def test_rejects_elevated_or_wall_mounted_object_without_floor_contact(self):
        self.scene(self.reference, edge((111, 78), (111, 27)))
        self.floor[:, 94:] = False
        self.floor[92:, 94:] = True

        result = self.select()

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "uncertain_common_support")

    def test_rejects_floor_segmentation_covering_axis_interior(self):
        self.floor[:90, 108:116] = True

        result = self.select()

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "uncertain_common_support")

    def test_floor_visible_alongside_a_subpixel_outer_edge_does_not_cover_it(self):
        near_boundary = edge((110.3, 90), (110.3, 35))
        self.edges["target"]["candidates"] = [near_boundary]
        self.floor[66:] = True
        self.floor &= ~(self.observation.reference.mask | self.observation.target.mask)

        result = self.select()

        self.assertEqual(result["reason"], "observed_common_floor")

    def test_floor_visible_alongside_an_inset_endpoint_is_not_contact(self):
        self.edges["target"]["candidates"] = [edge((110.3, 82), (110.3, 35))]
        self.floor[66:] = True
        self.floor &= ~(self.observation.reference.mask | self.observation.target.mask)

        result = self.select()

        self.assertEqual(result["reason"], "uncertain_common_support")

    def test_rejects_a_low_confidence_floor_detection(self):
        self.floor_detections = [Detection((0, 76, 180, 120), 0.19, "floor")]

        result = self.select()

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "support_not_detected")

    def test_rejects_two_different_floor_detections_covering_both_feet(self):
        self.floor_detections.append(Detection((20, 74, 150, 114), 0.64, "floor"))

        result = self.select()

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "ambiguous_support_detection")

    def test_rejects_axes_inconsistent_with_global_geometry(self):
        self.edges["target"]["candidates"] = [edge((111, 90), (120, 35))]

        result = self.select()

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "inconsistent_edges")

    def test_accepts_a_horizontal_arm_traced_further_from_the_same_corner(self):
        evidence = self.edges["target"]["candidates"][0]["evidence"]
        horizontal = evidence["top_boundary_segment"]
        evidence["top_boundary_segment"] = [[111, 35], [125, 50]]
        evidence["top_boundary_segments"] = [evidence["top_boundary_segment"], horizontal]

        result = self.select()

        self.assertEqual(result["reason"], "observed_common_floor")

    def test_rejects_two_top_rims_pointing_along_the_same_ground_direction(self):
        evidence = self.edges["target"]["candidates"][0]["evidence"]
        evidence["second_top_boundary_segment"] = [[111, 35], [103, 35]]

        result = self.select()

        self.assertEqual(result["reason"], "inconsistent_edges")

    def test_accepts_top_rims_in_two_distinct_ground_directions(self):
        evidence = self.edges["target"]["candidates"][0]["evidence"]
        evidence["second_top_boundary_segment"] = [[111, 35], [97, 25]]

        result = self.select()

        self.assertEqual(result["reason"], "observed_common_floor")

    def test_prefers_floor_supported_candidate_over_higher_ranked_panel_edge(self):
        self.edges["target"]["candidates"].insert(0, edge((111, 82), (111, 35), score=0.98))

        result = self.select()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["objects"]["target"][0], [111, 90])
        self.assertEqual(result["diagnostics"]["selected_candidate_indices"]["target"], 1)

    def test_object_silhouette_check_allows_extrapolating_a_rounded_corner(self):
        self.edges["target"]["candidates"] = [edge((111, 90), (111, 30))]

        result = self.select()

        self.assertEqual(result["reason"], "observed_common_floor")
        self.assertEqual(result["objects"]["target"], [[111, 90], [111, 30]])

    def test_one_local_mask_indent_does_not_invalidate_an_observed_edge(self):
        self.observation.target.mask[42:51, 111:116] = False

        result = self.select()

        self.assertEqual(result["reason"], "observed_common_floor")
        self.assertEqual(result["objects"]["target"], [[111, 90], [111, 35]])

    def test_multiple_mask_indents_still_invalidate_the_shaft(self):
        self.observation.target.mask[42:58, 111:116] = False

        result = self.select()

        self.assertEqual(result["reason"], "inconsistent_edges")

    def test_allows_small_mask_boundary_uncertainty_in_high_resolution_photo(self):
        scale = 15
        self.image = np.zeros((120 * scale, 180 * scale, 3), dtype=np.uint8)
        self.geometry["vanishing_points"]["h2"] = [90 * scale, 20 * scale, 1]
        self.scene(edge((26 * scale, 80 * scale), (26 * scale, 30 * scale)),
                   edge((111 * scale, 90 * scale), (111 * scale, 35 * scale)))
        self.floor[:76 * scale] = False
        self.floor_detections = [Detection((0, 76 * scale, 180 * scale, 120 * scale), 0.86, "floor")]
        for bx, by in ((26 * scale, 80 * scale), (111 * scale, 90 * scale)):
            self.floor[by:by + 10, bx - 25:bx + 25] = False

        result = self.select()

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["reason"], "observed_common_floor")

    def test_cropped_mask_is_rejected_before_floor_inference(self):
        self.observation.target.mask[0, 111] = True
        self.floor_detections = []

        result = self.select()

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "cropped_object")

    def test_backend_unavailable_is_reported_by_stage(self):
        class UnavailableFloorBackend(FloorBackend):
            def segment(self, image, box):
                raise BackendUnavailableError("No segmenter weights")

        result = self.select(UnavailableFloorBackend(self.floor, self.floor_detections))

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "support_backend_unavailable")
        self.assertIn("No segmenter weights", result["message"])


if __name__ == "__main__":
    unittest.main()
