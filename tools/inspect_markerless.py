"""Inspect object detection, masks, and candidate edges before height estimation."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from src.markerless import ROLES, observe_markerless
from src.markerless_edges import locate_measurement_edges
from src.markerless_hf import DETECTOR_MODEL, SEGMENTER_MODEL, HuggingFaceBackend


COLORS = {"reference": (80, 215, 80), "target": (220, 155, 50)}


def _write_png(path, image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"Cannot encode {path.name}.")
    path.write_bytes(encoded.tobytes())


def _draw_edges(canvas, edge_observations):
    for role, edges in edge_observations.items():
        selected = edges["selected"]
        for candidate in edges["candidates"]:
            base = tuple(round(value) for value in candidate["base"])
            top = tuple(round(value) for value in candidate["top"])
            if candidate == selected:
                cv2.line(canvas, base, top, (20, 20, 20), 5, cv2.LINE_AA)
            cv2.line(canvas, base, top, COLORS[role], 2, cv2.LINE_AA)
            for point in (base, top):
                cv2.circle(canvas, point, 4, COLORS[role], -1, cv2.LINE_AA)


def _write_observation(args, backend):
    output_names = ("overlay.png", "run.json", *(f"{role}-mask.png" for role in ROLES))
    for name in output_names:
        destination = args.output / name
        if destination.exists() and destination.samefile(args.image):
            raise ValueError(f"Output {name} would overwrite the input image.")
        if destination.is_dir():
            raise ValueError(f"Output {name} is a directory.")

    content = args.image.read_bytes()
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR) if content else None
    if image is None:
        raise ValueError(f"Cannot decode {args.image.name}.")

    started = perf_counter()
    observation = observe_markerless(
        image, args.reference, args.target, args.reference_height_m, backend,
    )
    edge_observations = {}
    for role, other_role in (ROLES, ROLES[::-1]):
        observed = getattr(observation, role)
        if observed is not None:
            other = getattr(observation, other_role)
            other_mask = None if other is None else other.mask
            edge_observations[role] = locate_measurement_edges(image, observed.mask, other_mask=other_mask)
    elapsed = perf_counter() - started
    height, width = image.shape[:2]
    record = {
        "mode": "markerless",
        "stage": "observation",
        "status": observation.status,
        "message": observation.message,
        "source": {
            "filename": args.image.name, "sha256": hashlib.sha256(content).hexdigest(),
            "width": width, "height": height,
        },
        "reference": {"description": args.reference, "height_m": args.reference_height_m},
        "target": {"description": args.target},
        "interactions": 0,
        "elapsed_seconds": elapsed,
        "backend": backend.metadata,
        "detections": {role: [asdict(item) for item in observation.detections.get(role, ())]
                       for role in ROLES},
        "role_selections": {role: asdict(selection) for role, selection in observation.role_selections.items()},
        "edge_observations": edge_observations,
    }
    # A rejected run can include an invalid number from the request.
    if not np.isfinite(args.reference_height_m):
        record["reference"]["height_m"] = None

    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        stage = Path(temporary)
        canvas = image.copy()
        for role in ROLES:
            color = COLORS[role]
            observed = getattr(observation, role)
            record[role]["mask"] = None
            if observed is not None:
                mask = observed.mask
                record[role]["mask"] = f"{role}-mask.png"
                _write_png(stage / record[role]["mask"], mask.astype(np.uint8) * 255)
                canvas[mask] = np.rint(canvas[mask] * 0.65 + np.array(color) * 0.35)
            selection = observation.role_selections.get(role)
            for index, candidate in enumerate(observation.detections.get(role, ())):
                chosen = selection is not None and index == selection.selected_candidate_index
                if observed is not None and not chosen:
                    continue
                left, top, right, bottom = (int(round(value)) for value in candidate.box)
                cv2.rectangle(canvas, (left, top), (right, bottom), color, 2 if chosen else 1)
                label = f"{role}{'*' if chosen else ''} {candidate.score:.2f}"
                cv2.putText(canvas, label, (left, max(top - 5, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        _draw_edges(canvas, edge_observations)
        _write_png(stage / "overlay.png", canvas)
        (stage / "run.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        # Publish complete files rather than writing through existing links.
        for name in (*output_names[2:], "overlay.png", "run.json"):
            prepared = stage / name
            destination = args.output / name
            if prepared.exists():
                prepared.replace(destination)
            else:
                destination.unlink(missing_ok=True)
    return observation


def main(argv=None, *, backend_factory=HuggingFaceBackend):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--reference", required=True, help="Description of the reference object.")
    parser.add_argument("--target", required=True, help="Description of the target object.")
    parser.add_argument("--reference-height-m", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--detector-model", default=DETECTOR_MODEL, help="Cached model ID or local checkpoint.")
    parser.add_argument("--detector-revision")
    parser.add_argument("--segmenter-model", default=SEGMENTER_MODEL, help="Cached model ID or local checkpoint.")
    parser.add_argument("--segmenter-revision")
    args = parser.parse_args(argv)
    try:
        backend = backend_factory(
            device=args.device, detector_model=args.detector_model, detector_revision=args.detector_revision,
            segmenter_model=args.segmenter_model, segmenter_revision=args.segmenter_revision,
        )
        observation = _write_observation(args, backend)
    except (OSError, ValueError, cv2.error) as error:
        print(f"Could not inspect the image: {error}", file=sys.stderr)
        return 1
    print(observation.message, file=sys.stdout if observation.status == "ok" else sys.stderr)
    return 0 if observation.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
