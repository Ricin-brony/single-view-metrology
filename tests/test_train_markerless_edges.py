import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the local training runtime")
class LearnedEdgeTrainingTests(unittest.TestCase):
    def test_crop_mapping_preserves_original_image_points(self):
        from tools.train_markerless_edges import _prepare_crop

        image = np.zeros((110, 165, 3), dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[40:90, 33:74] = True
        tensor, crop = _prepare_crop(image, mask)
        points = np.array([[44.5, 51.0], [51.0, 74.25]], dtype=np.float32)

        self.assertEqual(tensor.shape[0], 4)
        np.testing.assert_allclose(crop.from_unit(crop.to_unit(points)), points, atol=1e-5)

    def test_synthetic_fixture_is_seeded_and_has_visible_and_hidden_cases(self):
        from tools.train_markerless_edges import render_example

        first = render_example(7)
        again = render_example(7)
        for left, right in zip(first[:3], again[:3], strict=True):
            np.testing.assert_array_equal(left, right)
        self.assertEqual(first[3], again[3])
        labels = [render_example(seed)[3] for seed in range(20)]
        self.assertIn(True, labels)
        self.assertIn(False, labels)

    def test_v2_retains_measured_low_contrast_and_refuses_uniform_edges(self):
        from tools.train_markerless_edges import _physical_edge_visible, render_example

        weak = np.full((45, 45, 3), 116, dtype=np.uint8)
        weak[:, 20:] = 121
        start, stop = np.array(((19.5, 6), (19.5, 39)))

        self.assertTrue(_physical_edge_visible(weak, start, stop))
        self.assertFalse(_physical_edge_visible(np.full_like(weak, 116), start, stop))
        self.assertTrue(any(render_example(seed, variant="v2")[3] for seed in range(24)))
        self.assertTrue(any(not render_example(seed, variant="v2")[3] for seed in range(24)))

    def test_predictor_does_not_extend_a_cropped_object(self):
        from tools.train_markerless_edges import EdgePredictor

        image = np.zeros((30, 55, 3), dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[:20, 15:32] = True

        result = EdgePredictor(None, "cpu", 0.8).predict(image, mask)

        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["candidates"], [])


if __name__ == "__main__":
    unittest.main()
