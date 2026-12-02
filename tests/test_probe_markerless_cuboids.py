from unittest import TestCase

from tools.probe_markerless_cuboids import TARGET_HEIGHT, audit_case, scene


class CuboidProjectionProbeTests(TestCase):
    def test_near_foot_and_far_roof_are_two_different_corners(self):
        case = {"id": "steep", "pitch_degrees": 42, "yaw_degrees": 16,
                "target_width_m": 0.052, "finish": "matte"}
        _, _, axes = scene(case)
        near, _, far = axes["reference"]
        target = axes["target"][0]
        selected = {"reference": [near["base"], far["top"]], "target": [target["base"], target["top"]]}

        audit = audit_case(case, axes, selected)

        self.assertTrue(audit["measured_points_error"]["reference"]["nearest_projected_corners_differ"])
        self.assertFalse(audit["measured_points_error"]["target"]["nearest_projected_corners_differ"])
        self.assertGreater(audit["automatic_points_and_projected_geometry"]["absolute_error_cm"], 3)
        self.assertAlmostEqual(audit["projected_points_and_geometry"]["height_m"], TARGET_HEIGHT, places=10)
