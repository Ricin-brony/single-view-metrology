import csv
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.evaluate_markerless import evaluate_markerless, main
from test_markerless_measure import projected_scene


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class MarkerlessEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "manifest.json"
        self.output = self.root / "report"
        self.backend = object()

    def case(self, label, marker=0, *, image=None, expected="measure", setup="one", **overrides):
        pixels = np.zeros((16, 16, 3), dtype=np.uint8) if image is None else image.copy()
        pixels[0, 0] = marker
        photo = self.root / f"{label}.png"
        photo.write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
        values = {
            "id": label, "setup_id": setup, "photo": photo.name, "sha256": digest(photo),
            "reference_description": "reference crate", "target_description": "target crate",
            "reference_height_m": 0.63, "expected": expected, "pose": {"view": "oblique"},
        }
        if expected == "measure":
            values["target_truth_m"] = 0.94
        return values | overrides

    def save_manifest(self, cases):
        write_json(self.manifest, {"schema_version": 1, "cohort_id": "fixture", "cases": cases})

    def rows(self):
        with (self.output / "comparison.csv").open(newline="", encoding="utf-8") as stream:
            return {row["id"]: row for row in csv.DictReader(stream)}

    def test_development_runs_pipeline_and_exports_identical_endpoint_pixel_baseline(self):
        image, backend = projected_scene((16, 8, 2), 6.0, (0, 1, 2))
        accepted = self.case("valid", image=image)
        accepted.pop("sha256")
        rejected = self.case("no-target", 2, image=image, expected="reject", target_description="absent target")
        self.save_manifest([accepted, rejected])

        result = evaluate_markerless(self.manifest, self.output, backend, development=True)

        self.assertEqual(result["gate"]["status"], "development")
        report = self.rows()
        self.assertEqual(report["valid"]["status"], "ok")
        reference, target = json.loads((self.output / "runs/valid/run.json").read_text())["objects"].values()
        def length(points):
            return np.linalg.norm(np.asarray(points[0]) - points[1])
        self.assertAlmostEqual(float(report["valid"]["pixel_ratio_height_m"]), 0.63 * length(target) / length(reference))
        self.assertAlmostEqual(float(report["valid"]["height_m"]), 0.94, delta=0.035)
        self.assertNotEqual(report["valid"]["horizon_tilt_deg"], "")
        self.assertEqual(report["no-target"]["status"], "rejected")
        self.assertEqual(report["no-target"]["target_truth_m"], "")
        self.assertTrue((self.output / "runs/valid/replay/objects.txt").is_file())
        protocol = json.loads((self.output / "protocol.json").read_text())
        self.assertEqual(protocol["manifest_sha256"], digest(self.manifest))
        self.assertEqual(protocol["runs"]["valid"]["photo_sha256"], digest(self.root / "valid.png"))

    def test_formal_quota_and_integrity_are_checked_before_measurement(self):
        accepted = self.case("sample", 1)
        self.save_manifest([accepted])
        with patch("src.evaluate_markerless.measure_markerless") as measure:
            with self.assertRaisesRegex(ValueError, "24"):
                evaluate_markerless(self.manifest, self.output, self.backend)
            accepted["sha256"] = "0" * 64
            self.save_manifest([accepted])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                evaluate_markerless(self.manifest, self.output, self.backend, development=True)
            measure.assert_not_called()

    def test_rejects_duplicate_photo_bytes_path_escape_and_truth_for_reject(self):
        first = self.case("first", 1)
        second = self.case("second", 1)
        for cases, error in (
            ([first, second], "duplicate photo"),
            ([first | {"photo": "../outside.png"}], "relative"),
            ([first | {"expected": "reject"}], "target_truth_m"),
        ):
            with self.subTest(error=error):
                self.save_manifest(cases)
                with self.assertRaisesRegex(ValueError, error):
                    evaluate_markerless(self.manifest, self.output, self.backend, development=True)

    def make_formal_cases(self, valid=24, rejects=8):
        cases = [self.case(f"case-{index:02}", index, expected="measure" if index < valid else "reject",
                           setup=f"setup-{index % 3}", reference_height_m=0.2, **(
                               {"target_truth_m": 0.30} if index < valid else {}
                           )) for index in range(valid + rejects)]
        self.save_manifest(cases)
        return cases

    def fitted_measure(self, photo, reference, target, scale, output, backend, *, debug_dir):
        self.assertEqual((reference, target, scale), ("reference crate", "target crate", 0.2))
        self.assertIs(backend, self.backend)
        self.assertEqual(debug_dir, output / "replay")
        index = int(photo.stem.split("-")[1])
        accepted = index < 20 or index == 24
        result = {
            "mode": "markerless", "status": "ok" if accepted else "rejected",
            "stage": "height" if accepted else "edges",
            "source": {"sha256": digest(photo), "width": 16, "height": 16},
            "reference": {"description": reference, "height_m": scale}, "target": {"description": target},
            "interactions": 0,
            "measurements": [{"status": "ok" if accepted else "rejected", "height_m": 0.33 if accepted else None,
                              "reason": None if accepted else "Occluded foot"}],
            "objects": {"reference": [[3, 14], [3, 9]], "target": [[11, 14], [11, 4]]} if accepted else {},
            "geometry": None,
            "backend": {"name": "fitted-fixture", "detector": {"model": "local", "revision": "fixture-d"},
                        "segmenter": {"model": "local", "revision": "fixture-s"}},
        }
        output.mkdir(parents=True)
        write_json(output / "run.json", result)
        if accepted:
            (output / "overlay.png").write_bytes(photo.read_bytes())
        return result

    def formal_run(self):
        self.make_formal_cases()
        with patch("src.evaluate_markerless.measure_markerless", side_effect=self.fitted_measure):
            return evaluate_markerless(self.manifest, self.output, self.backend)

    def test_formal_gate_scales_to_larger_cohorts(self):
        self.make_formal_cases(valid=25, rejects=16)
        with patch("src.evaluate_markerless.measure_markerless", side_effect=self.fitted_measure):
            result = evaluate_markerless(self.manifest, self.output, self.backend)

        self.assertEqual(result["gate"]["minimum_correct_measurements"], 21)
        self.assertEqual(result["gate"]["maximum_false_accepts"], 2)

    def test_unavailable_detector_does_not_count_as_an_expected_rejection(self):
        self.make_formal_cases()

        def unavailable(photo, *args, **kwargs):
            record = self.fitted_measure(photo, *args, **kwargs)
            if photo.stem == "case-25":
                record["role_observation"] = {"status": "backend_unavailable"}
                record["stage"] = "objects"
                write_json(args[-2] / "run.json", record)
            return record

        with patch("src.evaluate_markerless.measure_markerless", side_effect=unavailable):
            result = evaluate_markerless(self.manifest, self.output, self.backend)

        self.assertEqual(result["gate"]["status"], "incomplete")
        self.assertEqual(result["true_rejections"], 6)
        self.assertEqual(result["technical_failures"], 1)

    def test_nested_and_structured_technical_failures_do_not_count_as_correct_rejections(self):
        self.make_formal_cases()
        updates = {
            "case-25": {"technical_failure": "opencv_error"},
            "case-26": {"scene_measurement_agreement": {"reason": "support_backend_error"}},
            "case-27": {"scene_measurement_agreement": {
                "reason": "support_search_incomplete", "support_search": {"unchecked": [{"reason": "detection_failed"}]},
            }},
            "case-28": {"support": {"reason": "uncertain_common_support", "diagnostics": {
                "surface_attempts": [{"reason": "support_backend_unavailable"}],
            }}},
            "case-29": {"scene_measurement_agreement": {
                "reason": "support_search_incomplete", "support_search": {"unchecked": [{"reason": "too_many_candidates"}]},
            }},
            "case-30": {"support_search": {"unchecked": [{"reason": "invalid_surface_mask"}]}},
        }

        def run(photo, *args, **kwargs):
            record = self.fitted_measure(photo, *args, **kwargs)
            if photo.stem in updates:
                record.update(updates[photo.stem])
                write_json(args[-2] / "run.json", record)
            return record

        with patch("src.evaluate_markerless.measure_markerless", side_effect=run):
            result = evaluate_markerless(self.manifest, self.output, self.backend)

        self.assertEqual(result["gate"]["status"], "incomplete")
        self.assertEqual(result["technical_failures"], 5)
        self.assertEqual(result["true_rejections"], 2)

    def test_paired_formal_gate_stays_pending_until_all_numeric_valid_shots_are_reviewed(self):
        report = self.formal_run()
        self.assertEqual(report["gate"]["status"], "pending_review")
        self.assertIsNone(report["correct_measurement_rate"])
        self.assertEqual(report["gate"]["minimum_correct_measurements"], 20)
        self.assertEqual(report["gate"]["maximum_false_accepts"], 1)
        self.assertEqual(report["false_accepts"], 1)
        self.assertEqual(report["paired_metrics"]["count"], 0)
        protocol = (self.output / "protocol.json").read_bytes()
        self.assertEqual(json.loads(protocol)["backend_profiles"][0]["detector"]["revision"], "fixture-d")
        template = json.loads((self.output / "review_template.json").read_text())
        overlay_sha = digest(self.output / "runs/case-00/overlay.png")
        self.assertEqual(json.loads(protocol)["runs"]["case-00"].get("overlay_sha256"), overlay_sha)
        self.assertEqual(template["cases"]["case-00"].get("overlay_sha256"), overlay_sha)
        review = self.root / "review.json"
        for entry in template["cases"].values():
            entry.update(roles_correct=True, endpoints_correct=True)
        write_json(review, template)

        with patch("src.evaluate_markerless.measure_markerless", side_effect=AssertionError("inference on stored results")):
            confirmed = evaluate_markerless(self.manifest, self.output, score_existing=True, review_path=review)

        self.assertEqual(confirmed["gate"]["status"], "passed")
        self.assertAlmostEqual(confirmed["correct_measurement_rate"], 20 / 24)
        self.assertEqual(confirmed["paired_metrics"]["count"], 20)
        self.assertAlmostEqual(confirmed["paired_metrics"]["markerless"]["median_absolute_relative_error"], 0.10)
        self.assertAlmostEqual(confirmed["paired_metrics"]["pixel_ratio"]["mean_absolute_error_m"], 0.10)
        self.assertEqual((self.output / "protocol.json").read_bytes(), protocol)
        audit = template["cases"]["case-19"]
        audit.update(roles_correct=False, endpoints_correct=None)
        write_json(review, template)
        failed = evaluate_markerless(self.manifest, self.output, score_existing=True, review_path=review)
        self.assertEqual(failed["gate"]["status"], "failed")
        self.assertEqual(failed["pending_reviews"], 0)
        self.assertEqual(failed["paired_metrics"]["count"], 19)

    def test_rescore_rejects_a_different_manifest_and_modified_run(self):
        self.formal_run()
        original = self.manifest.read_bytes()
        self.manifest.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
            evaluate_markerless(self.manifest, self.output, score_existing=True)
        self.manifest.write_bytes(original)
        run = self.output / "runs/case-00/run.json"
        run.write_bytes(run.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "run SHA-256"):
            evaluate_markerless(self.manifest, self.output, score_existing=True)

    def test_rescore_requires_review_overlay_hash_and_original_overlay_bytes(self):
        self.formal_run()
        review = self.root / "review.json"
        template = json.loads((self.output / "review_template.json").read_text())
        template["cases"]["case-00"].pop("overlay_sha256", None)
        write_json(review, template)
        with self.assertRaisesRegex(ValueError, "overlay SHA-256"):
            evaluate_markerless(self.manifest, self.output, score_existing=True, review_path=review)

        overlay = self.output / "runs/case-00/overlay.png"
        overlay.write_bytes(overlay.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "overlay SHA-256"):
            evaluate_markerless(self.manifest, self.output, score_existing=True)
        overlay.unlink()
        with self.assertRaisesRegex(ValueError, r"overlay\.png"):
            evaluate_markerless(self.manifest, self.output, score_existing=True)

    def test_source_identity_is_recorded_without_git_and_verified_on_rescore(self):
        with patch("src.evaluate_markerless._git_provenance", return_value={"revision": None, "dirty": None}):
            self.formal_run()

        protocol_path = self.output / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        files = protocol.get("source_files", {})
        self.assertEqual(files.get("before"), files.get("after"))
        root = Path(__file__).resolve().parents[1]
        for path in ("src/evaluate_markerless.py", "src/markerless_measure.py", "src/markerless_support.py"):
            self.assertEqual(files.get("before", {}).get(path), digest(root / path))
        self.assertTrue(all(path.startswith("src/") for path in files["before"]))
        files["after"]["src/markerless_measure.py"] = "invalid digest"
        write_json(protocol_path, protocol)
        with self.assertRaisesRegex(ValueError, "source file hashes"):
            evaluate_markerless(self.manifest, self.output, score_existing=True)

    def test_source_change_during_inference_does_not_publish_a_protocol(self):
        self.make_formal_cases()
        source_before = {"src/markerless_measure.py": "a" * 64}
        source_after = {"src/markerless_measure.py": "b" * 64}

        with (
            patch("src.evaluate_markerless.measure_markerless", side_effect=self.fitted_measure),
            patch("src.evaluate_markerless._source_hashes", create=True, side_effect=(source_before, source_after)),
        ):
            with self.assertRaisesRegex(ValueError, "Source files changed"):
                evaluate_markerless(self.manifest, self.output, self.backend)

        self.assertFalse((self.output / "protocol.json").exists())
        self.assertFalse((self.output / "runs").exists())

    def test_score_existing_cli_never_instantiates_model(self):
        self.formal_run()

        def missing_backend(**kwargs):
            self.fail("Existing-run review must never instantiate a model")

        with redirect_stdout(io.StringIO()):
            code = main(["--manifest", str(self.manifest), "--output", str(self.output), "--score-existing"],
                        backend_factory=missing_backend)
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
