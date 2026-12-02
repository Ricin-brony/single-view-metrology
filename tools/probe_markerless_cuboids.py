"""Probe markerless geometry with precisely projected box corners and masks.

Run from the project root with ``python -m tools.probe_markerless_cuboids``.
The projection comparison uses the same cuboid arrangement in 12 rendered views.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from src.evaluate_markerless import _source_hashes
from src.geometry import ground_vanishing_line
from src.markerless import Detection
from src.markerless_measure import _measure_height, measure_markerless
from tools import generate_synthetic


DEFAULT_OUTPUT = Path("results/markerless-cuboid-probe")
SIZE = (1280, 900)
REFERENCE_HEIGHT = 0.2365
TARGET_HEIGHT = 0.1899
ROLE_DESCRIPTIONS = {"reference": "silver carton", "target": "red pencil carton"}
COLORS = {
    "matte": ((115, 125, 130), (164, 172, 175), (195, 200, 202)),
    "low_contrast": ((206, 211, 215), (211, 216, 220), (217, 222, 226)),
}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class RenderedMasks:
    metadata = {"name": "exact synthetic projection masks"}

    def __init__(self, masks):
        self.items = {}
        self.masks = {}
        for description, mask in masks.items():
            x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
            box = (x, y, x + width, y + height)
            self.items[description] = Detection(box, 1.0, description)
            self.masks[box] = mask

    def detect(self, image, descriptions):
        return {role: [self.items[query]] if query in self.items else []
                for role, query in descriptions.items()}

    def segment(self, image, box):
        return self.masks[box]


def corners(x, y, width, depth, base, height):
    footprint = [(x, y), (x + width, y), (x + width, y + depth), (x, y + depth)]
    return np.array([(u, v, z) for z in (base, base + height) for u, v in footprint])


def render_box(image, camera, vertices, face_colors):
    """Paint only faces visible to the camera and report visible upright axes."""
    faces = (
        ((4, 5, 6, 7), np.array([0, 0, 1]), face_colors[2]),
        ((0, 1, 5, 4), np.array([0, -1, 0]), face_colors[0]),
        ((1, 2, 6, 5), np.array([1, 0, 0]), face_colors[1]),
        ((2, 3, 7, 6), np.array([0, 1, 0]), face_colors[0]),
        ((3, 0, 4, 7), np.array([-1, 0, 0]), face_colors[1]),
    )
    pixels = generate_synthetic._project(vertices, camera)
    width, height = SIZE
    assert ((pixels > 2) & (pixels < np.array([width - 2, height - 2]))).all(), pixels
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    visible = set()
    for indices, normal, color in faces:
        face = vertices[list(indices)]
        if (np.asarray(camera["position_world_m"]) - face[0]) @ normal <= 0:
            continue
        polygon = np.rint(pixels[list(indices)]).astype(np.int32)
        cv2.fillConvexPoly(image, polygon, color, lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(mask, polygon, 1)
        if normal[2] == 0:
            visible.update(indices[:2])
    axes = [{"base": pixels[index].tolist(), "top": pixels[index + 4].tolist()}
            for index in sorted(visible)]
    return mask.astype(bool), axes


def scene_camera(case):
    pitch, yaw = case["pitch_degrees"], case["yaw_degrees"]
    camera = generate_synthetic._camera(pitch_degrees=pitch, yaw_degrees=yaw)
    depth_to_center = 0.95
    camera["position_world_m"] = [
        -depth_to_center * np.sin(np.deg2rad(yaw)),
        0.28 - depth_to_center * np.cos(np.deg2rad(yaw)),
        0.115 + depth_to_center * np.tan(np.deg2rad(pitch)),
    ]
    camera["intrinsic_matrix"] = [[910, 0, 640], [0, 910, 440], [0, 0, 1]]
    return camera


def scene(case):
    camera = scene_camera(case)
    image = np.full((SIZE[1], SIZE[0], 3), (156, 160, 163), dtype=np.uint8)
    board, _ = render_box(image, camera, corners(-0.35, 0.02, 0.70, 0.51, -0.012, 0.012),
                          ((180, 181, 185), (187, 189, 192), (226, 229, 231)))
    reference, ref_axes = render_box(
        image, camera, corners(-0.24, 0.27, 0.145, 0.085, 0, REFERENCE_HEIGHT), COLORS[case["finish"]])
    target, target_axes = render_box(
        image, camera, corners(0.10, 0.15, case["target_width_m"], 0.043, 0, TARGET_HEIGHT),
        ((67, 63, 176), (49, 46, 137), (95, 95, 202)))
    assert not np.any(reference & target)
    return image, {ROLE_DESCRIPTIONS["reference"]: reference,
                   ROLE_DESCRIPTIONS["target"]: target, "white board": board & ~(reference | target)}, {
        "reference": ref_axes, "target": target_axes,
    }


def _exact_geometry(camera):
    h1, h2, vertical = (np.asarray(camera["intrinsic_matrix"])
                        @ np.asarray(camera["world_to_camera_rotation"])).T
    return {"ground_vanishing_line": ground_vanishing_line(h1, h2).tolist(),
            "vanishing_points": {"v": vertical.tolist()}}


def _difference(first, second):
    return float(np.linalg.norm(np.subtract(first, second)))


def _best_axis_error(candidates, axes):
    return min((max(_difference(candidate[end], axis[end]) for end in ("top", "base"))
                for candidate in candidates for axis in axes), default=None)


def _evaluate(geometry, points):
    try:
        height = float(_measure_height(geometry, points, REFERENCE_HEIGHT))
    except ValueError as error:
        return {"reason": str(error), "height_m": None, "absolute_error_cm": None}
    return {"height_m": height, "absolute_error_cm": 100 * abs(height - TARGET_HEIGHT)}


def audit_case(case, axes, selected, estimated_geometry=None):
    """Match the selected foot and roof to independently projected physical corners."""
    exact_geometry = _exact_geometry(scene_camera(case))
    exact_points = {}
    observed_errors = {}
    for role, physical_axes in axes.items():
        if role in selected:
            base, top = selected[role]
            foot_corner = min(physical_axes, key=lambda axis: _difference(base, axis["base"]))
            roof_corner = min(physical_axes, key=lambda axis: _difference(top, axis["top"]))
            observed_errors[role] = {
                "base_position_error_px": _difference(base, foot_corner["base"]),
                "top_error_relative_to_same_corner_px": _difference(top, foot_corner["top"]),
                "top_position_error_to_any_corner_px": _difference(top, roof_corner["top"]),
                "nearest_projected_corners_differ": foot_corner != roof_corner,
            }
        else:
            foot_corner = physical_axes[0]
        exact_points[role] = [foot_corner["base"], foot_corner["top"]]
    exact = _evaluate(exact_geometry, exact_points)
    if exact["absolute_error_cm"] is None or exact["absolute_error_cm"] > 1e-7:
        raise RuntimeError(f"Projected ground truth did not reproduce the known height: {exact}")
    audit = {"projected_points_and_geometry": exact, "measured_points_error": observed_errors}
    if selected.keys() == exact_points.keys():
        audit["automatic_points_and_projected_geometry"] = _evaluate(exact_geometry, selected)
    if estimated_geometry is not None:
        audit["projected_points_and_estimated_geometry"] = _evaluate(estimated_geometry, exact_points)
    return audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    hashes = _source_hashes()
    generator_files = (Path(__file__), Path(generate_synthetic.__file__))
    generator_sha256 = {path.name: sha256(path.read_bytes()).hexdigest() for path in generator_files}
    cases = [
        {"id": f"p{pitch:02}-w{round(width * 1000):03}-{finish}", "pitch_degrees": pitch,
         "yaw_degrees": 16, "target_width_m": width, "finish": finish}
        for pitch in (14, 28, 42) for width in (0.052, 0.108) for finish in COLORS
    ]
    rows = []
    for case in cases:
        image, masks, axes = scene(case)
        folder = args.output / case["id"]
        folder.mkdir(exist_ok=True)
        photo = folder / "render.png"
        encoded, png = cv2.imencode(".png", image)
        if not encoded:
            raise RuntimeError(f"Could not encode {photo}")
        photo.write_bytes(png.tobytes())
        result = measure_markerless(photo, *ROLE_DESCRIPTIONS.values(), REFERENCE_HEIGHT,
                                    folder / "run", RenderedMasks(masks))
        if result["technical_failure"]:
            raise RuntimeError(result["technical_failure"])
        measurement = result["measurements"][0]
        height = measurement["height_m"]
        edges = result["edge_observations"]
        row = {**case, "sha256": result["source"]["sha256"], "status": result["status"],
               "stage": result["stage"], "reason": measurement["reason"], "height_m": height,
               "absolute_error_cm": None if height is None else 100 * abs(height - TARGET_HEIGHT),
               "candidate_count": {role: len(edge["candidates"]) for role, edge in edges.items()},
               "best_visible_axis_error_px": {role: _best_axis_error(edge["candidates"], axes[role])
                                               for role, edge in edges.items()},
               "projected_axes": axes,
               "endpoint_audit": audit_case(case, axes, result["objects"], result["geometry"])}
        rows.append(row)
        print(case["id"], row["stage"], row["height_m"], flush=True)
    if _source_hashes() != hashes:
        raise RuntimeError("Source files changed while the cases were running.")
    write_json(args.output / "summary.json", {
        "scope": "Rendered geometry with exact visible object and board masks. Detector and segmenter are bypassed.",
        "source_sha256": hashes, "generator_sha256": generator_sha256, "opencv_version": cv2.__version__,
        "reference_height_m": REFERENCE_HEIGHT, "target_truth_m": TARGET_HEIGHT,
        "cases": rows,
    })


if __name__ == "__main__":
    main()
