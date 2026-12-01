import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.markerless import BackendUnavailableError, Detection
from tools.inspect_markerless import main


class ExampleBackend:
    metadata = {"name": "example", "device": "cpu"}

    def detect(self, image, descriptions):
        return {
            "reference": [Detection((1, 1, 5, 8), 0.8, "cabinet")],
            "target": [Detection((6, 1, 10, 8), 0.7, "box")],
        }

    def segment(self, image, box):
        left, top, right, bottom = box
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[top:bottom, left:right] = True
        return mask


class UnavailableBackend(ExampleBackend):
    def detect(self, image, descriptions):
        raise BackendUnavailableError("Missing local checkpoint.")


class MarkerlessCommandTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.image = Path(temp.name) / "room.png"
        self.image.write_bytes(cv2.imencode(".png", np.zeros((12, 14, 3), dtype=np.uint8))[1].tobytes())
        self.output = Path(temp.name) / "result"
        self.args = [
            "--image", str(self.image), "--reference", "the wooden cabinet", "--target", "the cardboard box",
            "--reference-height-m", "0.45", "--output", str(self.output),
        ]

    def run_command(self, backend):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main(self.args, backend_factory=lambda **_: backend)
        record = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["stage"], "observation")
        self.assertEqual(record["reference"]["height_m"], 0.45)
        self.assertEqual(record["target"]["description"], "the cardboard box")
        self.assertEqual(record["interactions"], 0)
        self.assertTrue((self.output / "overlay.png").is_file())
        return code, record

    def test_success_writes_both_original_size_masks_and_candidates(self):
        code, record = self.run_command(ExampleBackend())
        self.assertEqual(code, 0)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["backend"], ExampleBackend.metadata)
        self.assertEqual(record["detections"]["reference"][0]["box"], [1, 1, 5, 8])
        self.assertEqual(record["role_selections"]["reference"]["selected_candidate_index"], 0)
        self.assertEqual(record["role_selections"]["reference"]["detector_query"], "the wooden cabinet")
        self.assertEqual(record["source"]["width"], 14)
        self.assertEqual(set(record["edge_observations"]), {"reference", "target"})
        for edge in record["edge_observations"].values():
            self.assertIsNone(edge["selected"])
            self.assertTrue(edge["message"])
        for role in ("reference", "target"):
            path = self.output / record[role]["mask"]
            mask = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(mask.shape, (12, 14))
            self.assertEqual(int(np.count_nonzero(mask)), 28)

    def test_unavailable_backend_keeps_reason_and_clears_previous_masks(self):
        self.run_command(ExampleBackend())
        code, record = self.run_command(UnavailableBackend())
        self.assertEqual(code, 1)
        self.assertEqual(record["status"], "backend_unavailable")
        self.assertIn("Missing local checkpoint.", record["message"])
        self.assertIsNone(record["reference"]["mask"])
        self.assertEqual(record["edge_observations"], {})
        self.assertEqual(list(self.output.glob("*-mask.png")), [])

    def test_serializes_each_visible_upright_edge_in_image_coordinates(self):
        class RectangularObjects(ExampleBackend):
            def detect(self, image, descriptions):
                return {
                    "reference": [Detection((24, 27, 91, 148), 0.8, "cabinet")],
                    "target": [Detection((123, 21, 208, 141), 0.7, "box")],
                }

        backend = RectangularObjects()
        image = np.full((180, 240, 3), 60, dtype=np.uint8)
        for detections in backend.detect(image, {}).values():
            image[backend.segment(image, detections[0].box)] = 220
        self.image.write_bytes(cv2.imencode(".png", image)[1].tobytes())
        code, record = self.run_command(backend)
        self.assertEqual(code, 0)
        for role, (left, top, right, bottom) in [
            ("reference", (24, 27, 91, 148)),
            ("target", (123, 21, 208, 141)),
        ]:
            result = record["edge_observations"][role]
            self.assertEqual(result["status"], "ok")
            candidate = result["selected"]
            self.assertAlmostEqual(candidate["top"][1], top, delta=2)
            self.assertAlmostEqual(candidate["base"][1], bottom, delta=2)
            self.assertAlmostEqual(candidate["base"][0], candidate["top"][0], delta=2)
            self.assertLess(min(abs(candidate["top"][0] - side) for side in (left, right)), 2)

    def test_rejects_output_path_that_would_overwrite_input_image(self):
        collision = self.output / "reference-mask.png"
        collision.parent.mkdir()
        original = self.image.read_bytes()
        collision.write_bytes(original)
        self.args[1] = str(collision)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            code = main(self.args, backend_factory=lambda **_: UnavailableBackend())
        self.assertEqual(code, 1)
        self.assertIn("input image", errors.getvalue())
        self.assertEqual(collision.read_bytes(), original)

    def test_failed_artifact_encoding_preserves_previous_observation(self):
        from tools.inspect_markerless import _write_png

        self.run_command(ExampleBackend())
        previous = {file.name: file.read_bytes() for file in self.output.iterdir()}

        def fail_overlay(path, image):
            if path.name == "overlay.png":
                raise ValueError("Cannot encode overlay.png.")
            _write_png(path, image)

        with patch("tools.inspect_markerless._write_png", side_effect=fail_overlay):
            code, _ = self.run_command(UnavailableBackend())
        self.assertEqual(code, 1)
        self.assertEqual({file.name: file.read_bytes() for file in self.output.iterdir()}, previous)
