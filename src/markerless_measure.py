"""Measure two described objects using natural edges and visible support evidence."""

from dataclasses import asdict
import hashlib
from math import isfinite
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .geometry import estimate_height
from .markerless import ROLES, observe_markerless
from .markerless_directions import (
    estimate_rectangular_support_horizon,
    estimate_scene_directions,
    fit_verified_support_directions,
)
from .markerless_edges import locate_measurement_edges
from .markerless_support import find_rectangular_support_candidates, select_measurement_pair
from .results import write_replay_annotations, write_results


_CAPTURE_SUGGESTIONS = {
    "edges": "Retake with a whole upright edge of each object visible from top to foot.",
    "scene_directions": "Retake with longer straight edges along the vertical and two floor directions.",
    "height": "Retake so the tops and feet separate clearly in the image, with both feet away from the horizon.",
}

_MAX_COMPETING_HEIGHT_SPREAD = 0.025


class _SupportObservations:
    """Reuse the detector boxes and masks while comparing fits on one image."""

    def __init__(self, backend):
        self.backend = backend
        self.detections = {}
        self.masks = {}

    def detect(self, image, descriptions):
        key = tuple(descriptions.items())
        if key not in self.detections:
            self.detections[key] = self.backend.detect(image, descriptions)
        return self.detections[key]

    def segment(self, image, box):
        if box not in self.masks:
            self.masks[box] = self.backend.segment(image, box)
        return self.masks[box]


def _measure_height(geometry, objects, reference_height_m):
    return estimate_height(
        geometry["vanishing_points"]["v"], geometry["ground_vanishing_line"],
        (*objects["reference"], reference_height_m), objects["target"],
    )


def _check_competing_measurements(frames, image, observation, edges, backend, surface, reference_height_m, audit):
    heights = []
    chosen = None
    audit.update(status="rejected", hypothesis_count=len(frames))
    for frame in frames:
        contacts = select_measurement_pair(image, observation, edges, frame["geometry"], backend,
                                           required_surface=surface)
        if contacts["status"] != "ok":
            audit["reason"] = contacts["reason"]
            return None
        if chosen is None:
            chosen = contacts
        elif contacts["objects"] != chosen["objects"]:
            audit["reason"] = "different_endpoints"
            return None
        try:
            height = _measure_height(frame["geometry"], contacts["objects"], reference_height_m)
        except ValueError:
            audit["reason"] = "unstable_height"
            return None
        heights.append(height)
    lower, upper = min(heights), max(heights)
    spread = (upper - lower) / heights[0]
    audit.update(height_range_m=[lower, upper], relative_spread=spread)
    if spread > _MAX_COMPETING_HEIGHT_SPREAD:
        audit["reason"] = "height_spread_exceeds_limit"
        return None
    audit.update(status="ok", reason="same_endpoints_and_support")
    return frames[0], chosen


def _suggestion(record):
    if record["stage"] == "objects":
        status = (record["role_observation"] or {}).get("status")
        if status in {"ambiguous_object", "missing_object", "same_object"}:
            return "Describe two distinct objects using their type, appearance, or left and right position."
    if record["stage"] == "support" and record["support"] is not None:
        reason = record["support"]["reason"]
        if reason == "inconsistent_edges":
            return "Retake with both the top and bottom edges of each upright face visible."
        if not reason.startswith("support_backend_"):
            return "Show both feet touching the same flat surface and leave some of that surface visible around them."
    return _CAPTURE_SUGGESTIONS.get(record["stage"])


def _check_destinations(image_path, folder, names):
    source = image_path.resolve()
    for name in names:
        destination = folder / name
        if destination.is_dir():
            raise ValueError(f"Output {name} is a directory.")
        if (destination.resolve() == source
                or destination.exists() and image_path.exists() and destination.samefile(image_path)):
            raise ValueError(f"Output {name} would overwrite the input image.")


def _publish_files(temporary, destination, names):
    for name in names:
        staged = temporary / name
        output = destination / name
        if staged.exists():
            staged.replace(output)
        else:
            output.unlink(missing_ok=True)


def _solve(image, record, reference_description, target_description, reference_height_m, backend):
    record["stage"] = "objects"
    observation = observe_markerless(image, reference_description, target_description, reference_height_m, backend)
    record["role_observation"] = {
        "status": observation.status, "message": observation.message,
        "detections": {
            role: [{"box": list(candidate.box), "score": candidate.score, "label": candidate.label}
                   for candidate in observation.detections.get(role, ())]
            for role in ROLES
        },
        "selections": {role: asdict(selection) for role, selection in observation.role_selections.items()},
    }
    if observation.status != "ok":
        raise ValueError(observation.message)

    record["stage"] = "edges"
    edges = {
        "reference": locate_measurement_edges(image, observation.reference.mask, other_mask=observation.target.mask),
        "target": locate_measurement_edges(image, observation.target.mask, other_mask=observation.reference.mask),
    }
    record["edge_observations"] = edges
    for role, evidence in edges.items():
        if not evidence["candidates"]:
            raise ValueError(f"Could not find a visible measurement edge for {role}. {evidence['message']}")

    record["stage"] = "scene_directions"
    axis_groups = [
        [[candidate["base"], candidate["top"]] for candidate in edges[role]["candidates"]]
        for role in ROLES
    ]
    directions = estimate_scene_directions(image, required_axis_groups=axis_groups, include_competing_frames=True)
    required_surface = None
    contacts = None
    if directions["status"] != "ok":
        alternatives = directions.get("competing_frames", ())
        support_backend = _SupportObservations(backend) if alternatives else backend
        surface_search = record["support_search"] = {}
        surfaces = find_rectangular_support_candidates(image, observation, edges, support_backend, audit=surface_search)
        board_frames = []
        for surface in surfaces:
            outline = estimate_rectangular_support_horizon(image, surface["mask"])
            record["support_horizon_checks"].append({
                "query": surface["query"], "candidate_index": surface["candidate_index"], **outline,
            })
            if outline["status"] == "ok":
                board_frames.append((surface, outline))
        if len(board_frames) == 1:
            required_surface, outline = board_frames[0]
            fragments = outline.get("perimeter_fragments", [])
            directions = estimate_scene_directions(
                image, excluded_axes=outline["perimeter_lines"] + fragments, required_axis_groups=axis_groups,
                required_horizon=outline["ground_vanishing_line"],
            )
            if (directions["status"] != "ok" and len(surfaces) == 1 and surface_search["complete"]
                    and not directions["diagnostics"].get("unexplained_direction_line_count")):
                support_directions = fit_verified_support_directions(
                    image, outline["perimeter_lines"], axis_groups, outline["ground_vanishing_line"],
                    excluded_axes=fragments,
                )
                if support_directions is not None:
                    directions = support_directions
        elif not board_frames and len(surfaces) == 1 and len(alternatives) > 1:
            agreement = record["scene_measurement_agreement"] = {"support_search": surface_search}
            if surface_search["complete"]:
                checked = _check_competing_measurements(alternatives, image, observation, edges, support_backend,
                                                        surfaces[0], reference_height_m, agreement)
                if checked is not None:
                    directions, contacts = checked
                    directions = {**directions, "status": "ok"}
            else:
                agreement.update(status="rejected", reason="support_search_incomplete")
    record["scene_directions"] = directions["diagnostics"]
    record["line_groups"] = directions["line_groups"]
    record["geometry"] = directions["geometry"]
    if directions["status"] != "ok":
        raise ValueError(f"Scene direction evidence is insufficient. {directions['reason']}")

    record["stage"] = "support"
    if contacts is None:
        contacts = select_measurement_pair(
            image, observation, edges, record["geometry"], backend, required_surface=required_surface,
        )
    record["support"] = {
        "status": contacts["status"], "reason": contacts["reason"], "diagnostics": contacts["diagnostics"],
    }
    if contacts["status"] != "ok":
        raise ValueError(f"Could not verify contact with a shared support surface ({contacts['reason']}).")

    record["stage"] = "height"
    record["objects"] = contacts["objects"]
    return _measure_height(record["geometry"], record["objects"], reference_height_m)


def measure_markerless(
    image_path, reference_description, target_description, reference_height_m, output_dir, backend, debug_dir=None,
):
    """Run markerless measurement. Target truth is never an input to this command."""
    image_path = Path(image_path)
    output = Path(output_dir)
    debug = Path(debug_dir) if debug_dir is not None else None
    result_names = ("overlay.png", "heights.csv", "run.json")
    replay_names = ("image.jpg", "reference.txt", "objects.txt", "lines.txt", "markerless_geometry.json")
    _check_destinations(image_path, output, result_names)
    if debug is not None:
        if (debug.resolve() == output.resolve()
                or any(debug.resolve().is_relative_to((output / name).resolve()) for name in result_names)
                or any(output.resolve().is_relative_to((debug / name).resolve()) for name in replay_names)):
            raise ValueError("Replay and output directories must have separate artifact paths.")
        _check_destinations(image_path, debug, replay_names)
    height_input = (
        float(reference_height_m)
        if isinstance(reference_height_m, Real) and not isinstance(reference_height_m, bool)
        and isfinite(reference_height_m)
        else None
    )
    record = {
        "mode": "markerless", "stage": "input", "status": "rejected", "source": None,
        "reference": {"object_id": "reference", "description": reference_description, "height_m": height_input},
        "target": {"object_id": "target", "description": target_description},
        "interactions": 0, "role_observation": None, "edge_observations": {},
        "scene_directions": None, "support_horizon_checks": [], "scene_measurement_agreement": None,
        "support_search": None, "support": None,
        "technical_failure": None,
        "objects": {}, "line_groups": {}, "geometry": None,
    }
    image = None
    result = {"object_id": "target", "height_m": None, "status": "rejected", "reason": None}
    try:
        data = image_path.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None:
            raise ValueError(f"Cannot decode {image_path.name}.")
        record["source"] = {
            "filename": image_path.name, "sha256": hashlib.sha256(data).hexdigest(),
            "width": image.shape[1], "height": image.shape[0],
        }
        result["height_m"] = _solve(
            image, record, reference_description, target_description, reference_height_m, backend,
        )
        result["status"] = record["status"] = "ok"
    except (OSError, ValueError, cv2.error) as error:
        result["reason"] = str(error)
        if isinstance(error, OSError):
            record["technical_failure"] = "io_error"
        elif isinstance(error, cv2.error):
            record["technical_failure"] = "opencv_error"
    record["suggestion"] = _suggestion(record) if record["status"] == "rejected" and not record["technical_failure"] else None
    record["measurements"] = [result]
    record["backend"] = getattr(backend, "metadata", None)
    if debug is not None and record["status"] == "ok":
        debug.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=debug) as temporary:
            stage = Path(temporary)
            (stage / "image.jpg").write_bytes(data)
            (stage / "reference.txt").write_text(f"reference {height_input:.17g}\n", encoding="utf-8")
            write_replay_annotations(stage, record)
            _publish_files(stage, debug, replay_names)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        write_results(stage, image, record)
        _publish_files(stage, output, result_names)
    return record
