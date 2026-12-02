import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional Torch training environment required")
class LearnedDirectionTrainingTests(unittest.TestCase):
    def test_synthetic_image_extraction_recovers_supervised_line_families(self):
        from tools.train_markerless_directions import generate_scene
        from src.markerless_directions import _line_data, _residuals

        scene = generate_scene(1128, "training")
        self.assertEqual(scene.segments.shape[1:], (2, 2))
        self.assertGreaterEqual(np.count_nonzero(scene.labels == 0), 3)
        self.assertGreaterEqual(np.count_nonzero(scene.labels == 1), 6)
        self.assertGreaterEqual(np.count_nonzero(scene.labels == 2), 3)
        equations, centers, _, lengths = _line_data(scene.segments)
        error = _residuals(scene.points, equations, centers, lengths)
        self.assertLess(np.median(error[scene.labels == 0, 2]), np.sin(np.deg2rad(1)))
        self.assertLess(np.median(error[scene.labels == 1, :2].min(axis=1)), np.sin(np.deg2rad(1)))

    def test_labeled_proposals_fit_independent_observed_lines(self):
        import torch

        from src.markerless_directions import _SIN_TOLERANCE, _line_data
        from tools.train_markerless_directions import DirectionModel, DirectionNetwork, generate_scene

        torch.manual_seed(1128)
        scene = generate_scene(201128, "test")
        model = DirectionModel(DirectionNetwork(), device="cpu")

        proposals = model.propose_labeled(scene.segments, _line_data(scene.segments), max_groups=7)

        self.assertLessEqual(len(proposals), 7)
        self.assertEqual({label for label, _ in proposals}, {"upright", "horizontal"})
        for _, direction in proposals:
            self.assertGreaterEqual(len(np.unique(direction.indices)), 3)
            self.assertTrue(np.all(direction.sine_residuals[direction.indices] <= _SIN_TOLERANCE))

    def test_nyuvp_enforces_the_official_split_before_reading_features(self):
        from tools.train_markerless_directions import _nyuvp_records

        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "source_manifest.json"
            exclusions = root / "exclusions.json"
            manifest.write_text(json.dumps({
                "dataset": "NYU-VP",
                "source": "https://github.com/fkluger/nyu_vp",
                "commit": "a" * 40,
                "cases": [{"id": 1228, "split": "train", "files": {}}],
            }), encoding="utf-8")
            exclusions.write_text(json.dumps({
                "cases": [{"sha256": f"{index:064x}"} for index in range(35)],
            }), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Wrong official split"):
                _nyuvp_records(manifest, exclusions)
