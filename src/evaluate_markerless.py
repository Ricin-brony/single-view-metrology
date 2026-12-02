"""Freeze a markerless cohort, run automated measurements and score afterward."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from math import atan2, ceil, degrees, hypot, isclose, isfinite
from pathlib import Path, PureWindowsPath
import re
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory

from .markerless_hf import HuggingFaceBackend
from .markerless_measure import measure_markerless
from .metrology import _pixel_height


_SCHEMA_VERSION = 1
_PROTOCOL_VERSION = 2
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_MIN_VALID = 24
_MIN_REJECT = 8
_MIN_SETUPS = 3
_MAX_MEDIAN_ARE = 0.10
_ARTIFACTS = ("runs", "review_template.json", "comparison.csv", "summary.json", "protocol.json")
_SOURCE_FILES = (
    "src/__init__.py", "src/evaluate_markerless.py", "src/geometry.py", "src/markerless.py",
    "src/markerless_directions.py", "src/markerless_edges.py", "src/markerless_hf.py",
    "src/markerless_measure.py", "src/markerless_support.py", "src/markers.py", "src/metrology.py", "src/results.py",
)


@dataclass(frozen=True)
class _Case:
    id: str
    setup_id: str
    relative_photo: str
    photo: Path
    photo_sha256: str
    reference: str
    target: str
    reference_height_m: float
    expected: str
    target_truth_m: float | None
    expected_reject_reason: str | None
    pose: dict


def _hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: _hash_file(root / name) for name in _SOURCE_FILES}


def _validate_source_hashes(value):
    before = value.get("before") if isinstance(value, dict) else None
    if (not isinstance(before, dict) or set(before) != set(_SOURCE_FILES)
            or any(not isinstance(digest, str) or not _SHA256.fullmatch(digest) for digest in before.values())
            or value.get("after") != before):
        raise ValueError("Stored protocol needs matching source file hashes before and after inference.")


def _object_from_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key {key!r}.")
        value[key] = item
    return value


def _reject_nonfinite(token):
    raise ValueError(f"Invalid JSON value {token}.")


def _parse_float(token):
    value = float(token)
    if not isfinite(value):
        _reject_nonfinite(token)
    return value


def _read_json(path):
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_object_from_pairs,
                          parse_constant=_reject_nonfinite, parse_float=_parse_float)
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"Invalid JSON in {path.name}. {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} needs a JSON object.")
    return data, hashlib.sha256(raw).hexdigest()


def _finite(value):
    try:
        return type(value) in (float, int) and isfinite(value)
    except OverflowError:
        return False


def _positive(value):
    return _finite(value) and value > 0


def _case_from_manifest(row, root, development):
    if not isinstance(row, dict):
        raise ValueError("Each manifest case needs a JSON object.")
    label = row.get("id")
    setup = row.get("setup_id")
    if not isinstance(label, str) or not _ID.fullmatch(label) or PureWindowsPath(label).is_reserved():
        raise ValueError("Each case needs a filesystem-safe id using letters, digits, hyphens or underscores.")
    if not isinstance(setup, str) or not setup.strip():
        raise ValueError(f"Case {label} needs a setup_id.")
    photo_value = row.get("photo")
    if not isinstance(photo_value, str) or not photo_value.strip():
        raise ValueError(f"Case {label} needs a relative photo path.")
    relative = Path(photo_value)
    windows = PureWindowsPath(photo_value)
    if relative.anchor or windows.anchor or ".." in relative.parts or ".." in windows.parts:
        raise ValueError(f"Case {label} needs a photo path relative to the manifest folder.")
    photo = (root / relative).resolve(strict=True)
    if not photo.is_relative_to(root) or not photo.is_file():
        raise ValueError(f"Case {label} needs a relative photo file within the manifest folder.")
    photo_sha = _hash_file(photo)
    declared = row.get("sha256")
    if "sha256" in row or not development:
        if not isinstance(declared, str) or not _SHA256.fullmatch(declared):
            raise ValueError(f"Case {label} needs a 64-character SHA-256 for the photo.")
        if declared.lower() != photo_sha:
            raise ValueError(f"Photo SHA-256 mismatch for case {label}.")

    reference, target = row.get("reference_description"), row.get("target_description")
    if any(not isinstance(value, str) or not value.strip() for value in (reference, target)):
        raise ValueError(f"Case {label} needs reference_description and target_description.")
    height = row.get("reference_height_m")
    if not _positive(height):
        raise ValueError(f"Case {label} needs a finite positive reference_height_m.")
    expected = row.get("expected")
    if expected not in ("measure", "reject"):
        raise ValueError(f"Case {label} needs expected set to measure or reject.")
    truth = row.get("target_truth_m")
    if (expected == "measure" and not _positive(truth)) or (expected == "reject" and "target_truth_m" in row):
        raise ValueError(f"Case {label} requires a positive target_truth_m for measure cases only.")
    reason, pose = row.get("reject_reason"), row.get("pose", {})
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ValueError(f"Case {label} needs a text reject_reason when supplied.")
    if not isinstance(pose, dict):
        raise ValueError(f"Case {label} needs a pose object when supplied.")
    return _Case(label, setup.strip(), relative.as_posix(), photo, photo_sha, reference, target,
                 height, expected, truth, reason, pose)


def _load_manifest(path, development):
    document, checksum = _read_json(path)
    cohort = document.get("cohort_id")
    rows = document.get("cases")
    if type(document.get("schema_version")) is not int or document["schema_version"] != _SCHEMA_VERSION:
        raise ValueError("The manifest needs schema_version 1.")
    if not isinstance(cohort, str) or not cohort.strip() or not isinstance(rows, list) or not rows:
        raise ValueError("The manifest needs a cohort_id and at least one case.")
    cases = [_case_from_manifest(row, path.parent, development) for row in rows]
    identifiers = set()
    photos = set()
    hashes = set()
    for case in cases:
        if case.id.casefold() in identifiers:
            raise ValueError(f"Case {case.id} has a duplicate id.")
        if case.photo in photos or case.photo_sha256 in hashes:
            raise ValueError(f"Case {case.id} has a duplicate photo path or raw photo bytes.")
        identifiers.add(case.id.casefold())
        photos.add(case.photo)
        hashes.add(case.photo_sha256)
    valid = [case for case in cases if case.expected == "measure"]
    setups = {case.setup_id.casefold() for case in valid}
    if not development and (len(valid) < _MIN_VALID or len(cases) - len(valid) < _MIN_REJECT or len(setups) < _MIN_SETUPS):
        raise ValueError("Formal evaluation needs at least 24 measure photos across 3 setups and at least 8 reject photos.")
    return cohort.strip(), checksum, cases


def _git_provenance():
    root = Path(__file__).resolve().parents[1]
    git = ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root)]
    try:
        def query(*args):
            return subprocess.run([*git, *args], check=True, capture_output=True, timeout=5,
                                  encoding="utf-8", errors="replace").stdout.strip()
        return {"revision": query("rev-parse", "HEAD"), "dirty": bool(query("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}


def _backend_profiles(runs):
    profiles = []
    weights = {}
    for record, _, _ in runs.values():
        metadata = record.get("backend")
        if not isinstance(metadata, dict):
            continue
        profile = {key: value for key, value in metadata.items() if key != "cuda_peak_allocated_bytes"}
        for role in ("detector", "segmenter"):
            info = profile.get(role)
            if not isinstance(info, dict) or not isinstance(info.get("model"), str):
                continue
            checkpoint = Path(info["model"]) / "model.safetensors"
            if checkpoint.is_file():
                if checkpoint not in weights:
                    weights[checkpoint] = _hash_file(checkpoint)
                profile[role] = {**info, "checkpoint_sha256": weights[checkpoint]}
        if profile not in profiles:
            profiles.append(profile)
    return profiles


def _load_runs(folder, cases):
    archive = {}
    for case in cases:
        path = (folder / "runs" / case.id / "run.json").resolve(strict=True)
        if not path.is_relative_to(folder):
            raise ValueError(f"Case {case.id} needs a run record inside the output folder.")
        record, checksum = _read_json(path)
        source = record.get("source")
        if (source is None and record.get("stage") != "input") or (
            source is not None and (not isinstance(source, dict) or source.get("sha256") != case.photo_sha256)
        ):
            raise ValueError(f"Run photo SHA-256 differs for case {case.id}.")
        reference = record.get("reference", {})
        target = record.get("target", {})
        if (record.get("mode") != "markerless" or not isinstance(reference, dict) or not isinstance(target, dict)
                or reference.get("description") != case.reference
                or target.get("description") != case.target or reference.get("height_m") != case.reference_height_m):
            raise ValueError(f"Run measurement inputs differ for case {case.id}.")
        overlay_checksum = None
        if record.get("status") == "ok":
            overlay = path.with_name("overlay.png")
            if not overlay.is_file() or not overlay.resolve().is_relative_to(path.parent):
                raise ValueError(f"Accepted case {case.id} needs its overlay.png inside the run folder.")
            overlay_checksum = _hash_file(overlay)
        archive[case.id] = record, checksum, overlay_checksum
    return archive


def _run_evidence(cases, runs):
    return {
        case.id: {"photo_sha256": case.photo_sha256, "run_sha256": runs[case.id][1],
                  "overlay_sha256": runs[case.id][2]}
        for case in cases
    }


def _read_review(path, manifest_sha):
    if path is None:
        return {}, None
    report, checksum = _read_json(path)
    if report.get("manifest_sha256") != manifest_sha:
        raise ValueError("Review manifest SHA-256 differs from the evaluated manifest.")
    items = report.get("cases")
    if not isinstance(items, dict) or any(not isinstance(item, dict) for item in items.values()):
        raise ValueError("The review needs a cases object keyed by the evaluated case ids.")
    return items, checksum


def _pose_metrics(record):
    geometry = record.get("geometry") or {}
    focal = (geometry.get("focal_length_check") or {}).get("focal_length_px")
    source = record.get("source") or {}
    width = source.get("width")
    horizon_tilt = center_y = None
    line = geometry.get("ground_vanishing_line")
    if isinstance(line, list) and len(line) == 3 and all(map(_finite, line)):
        a, b, c = line
        if hypot(a, b) > 1e-12:
            horizon_tilt = (degrees(atan2(-a, b)) + 90) % 180 - 90
            if abs(b) > 1e-12 and _positive(width):
                center_y = -(a * width / 2 + c) / b
    return {"horizon_tilt_deg": horizon_tilt, "horizon_center_y_px": center_y, "focal_length_px": focal}


def _prediction(record, case):
    results = record.get("measurements")
    status = record.get("status")
    if (not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict)
            or status not in ("ok", "rejected") or results[0].get("status") != status):
        raise ValueError(f"Case {case.id} has an invalid single-target run result.")
    estimate = results[0]
    height = estimate.get("height_m")
    if (status == "ok" and not _positive(height)) or (status == "rejected" and height is not None):
        raise ValueError(f"Case {case.id} has an inconsistent run result height.")

    pixel = None
    if height is not None:
        try:
            objects = record["objects"]
            pixel = float(_pixel_height((*objects["reference"], case.reference_height_m), objects["target"]))
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Case {case.id} has unusable measured endpoints.") from error
        if not _positive(pixel):
            raise ValueError(f"Case {case.id} has a nonfinite pixel-ratio result.")
    return height, pixel, estimate.get("reason")


def _support_technical_failure(value):
    if isinstance(value, dict):
        reason = value.get("reason")
        if isinstance(reason, str) and (reason.startswith("support_backend_")
                or reason in {"detection_failed", "invalid_floor_mask", "invalid_surface_mask"}):
            return True
        return any(_support_technical_failure(entry) for entry in value.values())
    return isinstance(value, list) and any(_support_technical_failure(entry) for entry in value)


def _score_case(case, record, run_sha, overlay_sha, audit):
    height, pixel, reason = _prediction(record, case)
    role_status = (record.get("role_observation") or {}).get("status")
    technical = (bool(record.get("technical_failure")) or record.get("stage") == "input" or record.get("interactions") != 0
                 or role_status in {"backend_error", "backend_unavailable", "invalid_input", "invalid_mask"}
                 or any(_support_technical_failure(record.get(key))
                        for key in ("support", "support_search", "scene_measurement_agreement")))
    expected_valid = case.expected == "measure"
    review = "pending" if expected_valid and height is not None and not technical else "not_applicable"
    roles = endpoints = None
    if audit is not None:
        if review != "pending" or not isinstance(audit, dict) or audit.get("run_sha256") != run_sha:
            raise ValueError(f"Review run SHA-256 or eligibility differs for case {case.id}.")
        if audit.get("overlay_sha256") != overlay_sha:
            raise ValueError(f"Review overlay SHA-256 differs for case {case.id}.")
        roles, endpoints = audit.get("roles_correct"), audit.get("endpoints_correct")
        if any(value is not None and type(value) is not bool for value in (roles, endpoints)):
            raise ValueError(f"Visual review for case {case.id} needs boolean roles_correct and endpoints_correct.")
        if roles is False or endpoints is False:
            review = "incorrect"
        elif roles is True and endpoints is True:
            review = "confirmed"

    error = abs(height - case.target_truth_m) if height is not None and expected_valid else None
    pixel_error = abs(pixel - case.target_truth_m) if pixel is not None and expected_valid else None
    return {
        "id": case.id, "setup_id": case.setup_id, "photo": case.relative_photo, "photo_sha256": case.photo_sha256,
        "run_sha256": run_sha, "run": f"runs/{case.id}/run.json", "expected": case.expected,
        "overlay_sha256": overlay_sha, "overlay": f"runs/{case.id}/overlay.png" if overlay_sha is not None else None,
        "expected_reject_reason": case.expected_reject_reason, "status": record["status"],
        "stage": record.get("stage"), "reason": reason, "technical_failure": technical,
        "reference_description": case.reference, "target_description": case.target,
        "reference_height_m": case.reference_height_m, "target_truth_m": case.target_truth_m, "height_m": height,
        "absolute_error_m": error, "absolute_relative_error": error / case.target_truth_m if error is not None else None,
        "pixel_ratio_height_m": pixel, "pixel_ratio_absolute_error_m": pixel_error,
        "pixel_ratio_absolute_relative_error": pixel_error / case.target_truth_m if pixel_error is not None else None,
        "review_status": review, "roles_correct": roles, "endpoints_correct": endpoints,
        "interactions": record.get("interactions"), "pose": json.dumps(case.pose, ensure_ascii=False, sort_keys=True),
        **_pose_metrics(record),
    }


def _errors(rows, prefix=""):
    return {
        "mean_absolute_error_m": mean(row[f"{prefix}absolute_error_m"] for row in rows) if rows else None,
        "median_absolute_relative_error": median(row[f"{prefix}absolute_relative_error"] for row in rows) if rows else None,
    }


def _summarize(rows, mode):
    valid = [row for row in rows if row["expected"] == "measure"]
    rejects = [row for row in rows if row["expected"] == "reject"]
    numeric = [row for row in valid if row["height_m"] is not None and not row["technical_failure"]]
    confirmed = [row for row in numeric if row["review_status"] == "confirmed"]
    pending = sum(row["review_status"] == "pending" for row in numeric)
    technical = sum(row["technical_failure"] for row in rows)
    false_accepts = sum(row["status"] == "ok" for row in rejects)
    correct_rejects = sum(row["status"] == "rejected" and not row["technical_failure"] for row in rejects)
    minimum_correct = ceil(20 * len(valid) / 24)
    maximum_false = len(rejects) // 8
    markerless = _errors(confirmed)
    error = markerless["median_absolute_relative_error"]
    if mode == "development":
        gate = "development"
    elif technical:
        gate = "incomplete"
    elif len(confirmed) + pending < minimum_correct or false_accepts > maximum_false:
        gate = "failed"
    elif pending:
        gate = "pending_review"
    elif error is not None and (error <= _MAX_MEDIAN_ARE or isclose(error, _MAX_MEDIAN_ARE, rel_tol=0, abs_tol=1e-12)):
        gate = "passed"
    else:
        gate = "failed"
    return {
        "valid_count": len(valid), "expected_reject_count": len(rejects),
        "valid_setup_count": len({row["setup_id"].casefold() for row in valid}),
        "numeric_valid_measurements": len(numeric), "correct_measurements": len(confirmed),
        "correct_measurement_rate": len(confirmed) / len(valid) if valid and not pending and not technical else None,
        "pending_reviews": pending, "false_accepts": false_accepts, "true_rejections": correct_rejects,
        "technical_failures": technical, "numeric_valid_metrics": _errors(numeric),
        "paired_metrics": {"count": len(confirmed), "markerless": markerless, "pixel_ratio": _errors(confirmed, "pixel_ratio_")},
        "gate": {"status": gate, "minimum_correct_measurements": minimum_correct,
                 "maximum_false_accepts": maximum_false, "maximum_median_absolute_relative_error": _MAX_MEDIAN_ARE},
    }


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _write_scores(folder, cohort, manifest_sha, cases, runs, audits, review_sha, mode):
    if set(audits) - set(runs):
        raise ValueError("Review includes a case outside the evaluated manifest.")
    rows = [_score_case(case, *runs[case.id], audits.get(case.id)) for case in cases]
    summary = {"cohort_id": cohort, "mode": mode, "manifest_sha256": manifest_sha, "review_sha256": review_sha,
               **_summarize(rows, mode)}
    with (folder / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_json(folder / "summary.json", summary)
    return summary, rows


def evaluate_markerless(manifest_path, output_dir, backend=None, *, development=False, score_existing=False, review_path=None):
    """Run or rescore a fixed cohort. Target truth is read only by the evaluator."""
    manifest = Path(manifest_path).resolve(strict=True)
    output = Path(output_dir).resolve()
    cohort, manifest_sha, cases = _load_manifest(manifest, development)
    mode = "development" if development else "formal"
    audits, review_sha = _read_review(Path(review_path) if review_path is not None else None, manifest_sha)

    if score_existing:
        protocol, _ = _read_json(output / "protocol.json")
        if protocol.get("manifest_sha256") != manifest_sha:
            raise ValueError("Stored manifest SHA-256 differs from the evaluated manifest.")
        if (type(protocol.get("schema_version")) is not int or protocol["schema_version"] != _PROTOCOL_VERSION
                or protocol.get("mode") != mode or protocol.get("cohort_id") != cohort
                or not isinstance(protocol.get("git"), dict) or not isinstance(protocol.get("backend_profiles"), list)):
            raise ValueError("Stored protocol differs from the requested cohort or evaluation mode.")
        _validate_source_hashes(protocol.get("source_files"))
        runs = _load_runs(output, cases)
        if protocol.get("runs") != _run_evidence(cases, runs):
            raise ValueError("Stored run SHA-256, photo SHA-256 or overlay SHA-256 differs from the evaluation protocol.")
        with TemporaryDirectory(dir=output) as staging:
            folder = Path(staging).resolve()
            summary, _ = _write_scores(folder, cohort, manifest_sha, cases, runs, audits, review_sha, mode)
            for name in ("comparison.csv", "summary.json"):
                (folder / name).replace(output / name)
        return summary

    if backend is None:
        raise ValueError("Supply a markerless backend for a fresh evaluation.")
    if any((output / name).exists() or (output / name).is_symlink() for name in _ARTIFACTS):
        raise ValueError("Choose a fresh output directory or rescore the existing protocol with --score-existing.")
    provenance = _git_provenance()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        folder = Path(staging).resolve()
        source_before = _source_hashes()
        for case in cases:
            run_dir = folder / "runs" / case.id
            measure_markerless(case.photo, case.reference, case.target, case.reference_height_m,
                               run_dir, backend, debug_dir=run_dir / "replay")
        source_after = _source_hashes()
        if source_before != source_after:
            raise ValueError("Source files changed during inference. Run the evaluation again from stable source files.")
        runs = _load_runs(folder, cases)
        protocol = {"schema_version": _PROTOCOL_VERSION, "cohort_id": cohort, "mode": mode,
                    "manifest_sha256": manifest_sha, "git": provenance, "backend_profiles": _backend_profiles(runs),
                    "source_files": {"before": source_before, "after": source_after},
                    "runs": _run_evidence(cases, runs)}
        summary, rows = _write_scores(folder, cohort, manifest_sha, cases, runs, audits, review_sha, mode)
        _write_json(folder / "protocol.json", protocol)
        template = {
            "manifest_sha256": manifest_sha,
            "cases": {row["id"]: {"run_sha256": row["run_sha256"], "overlay_sha256": row["overlay_sha256"],
                                  "roles_correct": None, "endpoints_correct": None}
                      for row in rows if row["review_status"] != "not_applicable"},
        }
        _write_json(folder / "review_template.json", template)
        for name in _ARTIFACTS:
            (folder / name).replace(output / name)
    return summary


def main(argv=None, *, backend_factory=HuggingFaceBackend):
    parser = argparse.ArgumentParser(description="Evaluate a frozen markerless cohort using separate target truth.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", action="store_true", help="Allow a small development cohort.")
    parser.add_argument("--score-existing", action="store_true", help="Rescore the stored run files and protocol.")
    parser.add_argument("--review", type=Path, help="Visual audit JSON linked to the stored run hashes.")
    options = ("device", "detector_model", "detector_revision", "segmenter_model", "segmenter_revision")
    for option in options:
        parser.add_argument("--" + option.replace("_", "-"))
    args = parser.parse_args(argv)
    model_options = {name: getattr(args, name) for name in options if getattr(args, name) is not None}
    try:
        if args.score_existing and model_options:
            raise ValueError("Rescoring uses the stored backend metadata. Omit model options.")
        backend = None if args.score_existing else backend_factory(**model_options)
        summary = evaluate_markerless(args.manifest, args.output, backend, development=args.development,
                                      score_existing=args.score_existing, review_path=args.review)
    except (OSError, ValueError) as error:
        print(f"Evaluation could not run. {error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return int(summary["gate"]["status"] in ("failed", "incomplete"))


if __name__ == "__main__":
    raise SystemExit(main())
