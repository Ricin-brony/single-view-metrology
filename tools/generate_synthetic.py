"""Render reproducible measurement scenes with an independent pinhole camera.

Run from the repository root with ``python -m tools.generate_synthetic --output
<directory>``. No measurement code or estimated height is used by this renderer.
All geometry is in meters, with world Z upward and camera depth positive.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = (2000, 1400)
DICTIONARY_NAME = "DICT_4X4_50"
GROUND_RECTANGLE = np.array([
    [-1.10, 1.90, 0.0],  # 0: rear left
    [1.00, 1.90, 0.0],   # 1: rear right
    [1.00, 0.40, 0.0],   # 2: front right
    [-1.10, 0.40, 0.0],  # 3: front left
])


def _camera(pitch_degrees=0.0, yaw_degrees=0.0, roll_degrees=0.0):
    pitch, yaw, roll = np.deg2rad([pitch_degrees, yaw_degrees, roll_degrees])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    forward = np.array([np.sin(yaw) * np.cos(pitch),
                        np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    down = np.cross(forward, right)
    rotation = np.array([np.cos(roll) * right + np.sin(roll) * down,
                         -np.sin(roll) * right + np.cos(roll) * down,
                         forward])
    return {
        "intrinsic_matrix": [[1600.0, 0.0, 1000.0],
                             [0.0, 1600.0, 650.0], [0.0, 0.0, 1.0]],
        "world_to_camera_rotation": rotation.tolist(),
        "position_world_m": [0.0, -2.8, 1.0],
        "pitch_degrees": pitch_degrees,
        "yaw_degrees": yaw_degrees,
        "roll_degrees": roll_degrees,
    }


def _project(points, camera):
    points = np.asarray(points, dtype=float)
    rotation = np.asarray(camera["world_to_camera_rotation"])
    position = np.asarray(camera["position_world_m"])
    intrinsic = np.asarray(camera["intrinsic_matrix"])
    camera_points = (rotation @ (points - position).T).T
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("The synthetic scene contains points behind the camera")
    homogeneous = (intrinsic @ camera_points.T).T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def _marker_corners(origin, right, down):
    """Return black-border corners in ArUco's canonical 0, 1, 2, 3 order."""
    origin, right, down = map(np.asarray, (origin, right, down))
    return np.array([origin, origin + right, origin + right + down, origin + down])


def _paint_marker(image, marker_id, world_corners, camera, dictionary):
    # Quiet white margins extend outside the coded square. Annotation endpoints
    # remain at the black-border corners, not at the paper edge or tag center.
    marker_pixels, quiet = 180, 24
    coded = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_pixels)
    paper = cv2.copyMakeBorder(coded, quiet, quiet, quiet, quiet,
                               cv2.BORDER_CONSTANT, value=255)
    paper = cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR)
    source = np.float32([[quiet, quiet], [quiet + marker_pixels - 1, quiet],
                         [quiet + marker_pixels - 1, quiet + marker_pixels - 1],
                         [quiet, quiet + marker_pixels - 1]])
    destination = _project(world_corners, camera).astype(np.float32)
    transform = cv2.getPerspectiveTransform(source, destination)
    size = (image.shape[1], image.shape[0])
    warped = cv2.warpPerspective(paper, transform, size, flags=cv2.INTER_NEAREST)
    mask = cv2.warpPerspective(np.full(paper.shape[:2], 255, dtype=np.uint8),
                               transform, size, flags=cv2.INTER_NEAREST)
    image[mask != 0] = warped[mask != 0]


def _write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_rig(scene_dir):
    _write_json(scene_dir / "rig.json", {
        "dictionary": DICTIONARY_NAME,
        "plane_tag_ids": [0, 1, 2, 3],
        "objects": [
            {"object_id": "reference", "base": {"id": 4, "corner": 0},
             "top": {"id": 5, "corner": 0}},
            {"object_id": "target", "base": {"id": 6, "corner": 0},
             "top": {"id": 7, "corner": 0}},
        ],
    })


def _write_measurement_files(scene_dir, image, image_objects, board_corners):
    encoded, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 98])
    if not encoded:
        raise RuntimeError("OpenCV could not encode the synthetic JPG")
    # Path.write_bytes also works with Chinese Windows output directory names.
    (scene_dir / "image.jpg").write_bytes(buffer.tobytes())
    (scene_dir / "reference.txt").write_text("reference 0.20\n", encoding="utf-8")
    (scene_dir / "truth.txt").write_text("target 0.30\n", encoding="utf-8")
    object_rows = [object_id + " " + " ".join(f"{value:.9f}" for value in points.ravel())
                   for object_id, points in image_objects.items()]
    (scene_dir / "objects.txt").write_text("\n".join(object_rows) + "\n", encoding="utf-8")

    lines = [(board_corners[[first, second]], label)
             for first, second, label in ((0, 1, "h1"), (3, 2, "h1"), (0, 3, "h2"), (1, 2, "h2"))]
    lines.extend((points, "v") for points in image_objects.values())
    line_rows = [" ".join(f"{value:.9f}" for value in points.ravel()) + " " + label
                 for points, label in lines]
    (scene_dir / "lines.txt").write_text("\n".join(line_rows) + "\n", encoding="utf-8")


def _write_scene(scene_dir, name, camera, target_depth, missing_ids=()):
    scene_dir.mkdir(parents=True, exist_ok=True)
    width, height = IMAGE_SIZE
    image = np.full((height, width, 3), (246, 244, 240), dtype=np.uint8)
    board_corners = _project(GROUND_RECTANGLE, camera)
    rectangle_pixels = np.rint(board_corners).astype(np.int32)
    cv2.fillConvexPoly(image, rectangle_pixels, (225, 232, 231))
    cv2.polylines(image, [rectangle_pixels], True, (155, 164, 163), 2, cv2.LINE_AA)

    world_objects = {
        "reference": [[-0.47, 0.85, 0.0], [-0.47, 0.85, 0.20]],
        "target": [[0.32, target_depth, 0.0], [0.32, target_depth, 0.30]],
    }
    image_objects = {object_id: _project(points, camera)
                     for object_id, points in world_objects.items()}
    for endpoints in image_objects.values():
        first, second = np.rint(endpoints).astype(int)
        cv2.line(image, tuple(first), tuple(second), (100, 108, 112), 3, cv2.LINE_AA)

    markers = {}
    ground_right, ground_down = np.array([0.20, 0.0, 0.0]), np.array([0.0, -0.20, 0.0])
    for marker_id, center in enumerate(GROUND_RECTANGLE):
        markers[marker_id] = _marker_corners(center - (ground_right + ground_down) / 2,
                                              ground_right, ground_down)
    for object_id, (base_id, top_id) in (("reference", (4, 5)), ("target", (6, 7))):
        base, top = world_objects[object_id]
        markers[base_id] = _marker_corners(base, [0.18, 0, 0], [0, -0.18, 0])
        markers[top_id] = _marker_corners(top, [0.12, 0, 0], [0, 0, -0.12])

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # Far surfaces are drawn first. All role markers have physically distinct
    # footprints, so the chosen measurement corners are not occluded.
    for marker_id in sorted(markers, key=lambda i: -np.mean(markers[i][:, 1])):
        if marker_id not in missing_ids:
            _paint_marker(image, marker_id, markers[marker_id], camera, dictionary)

    _write_measurement_files(scene_dir, image, image_objects, board_corners)
    _write_rig(scene_dir)
    _write_json(scene_dir / "scene.json", {
        "scene_id": name,
        "split": "synthetic",
        "source": "Deterministic independent pinhole-camera rendering with OpenCV ArUco tags",
        "attribution": "Generated by tools.generate_synthetic; no external photographs",
        "image_dimensions": {"width": width, "height": height},
        "orientation_history": [],
        "resize_history": [],
        "camera": camera,
        "world": {"ground_rectangle_m": GROUND_RECTANGLE.tolist(), "objects": world_objects},
        "rendered_marker_ids": [i for i in range(8) if i not in missing_ids],
        "expected_missing_ids": list(missing_ids),
        "reference_origin": "Known 0.20 m world-space vertical segment",
        "truth_origin": "Known 0.30 m world-space vertical segment; held out from measurement",
    })


def generate_manual_scene(output_dir):
    """Create a separate unmarked scene for clicking a board and two box edges."""
    scene_dir = Path(output_dir) / "manual_unmarked"
    scene_dir.mkdir(parents=True, exist_ok=True)
    width, height = 1600, 1040
    camera = _camera(22.0, 21.0, 1.5)
    camera["position_world_m"] = [-0.82, -1.55, 0.91]
    camera["intrinsic_matrix"] = [[1760.0, 0.0, width / 2],
                                  [0.0, 1760.0, 500.0], [0.0, 0.0, 1.0]]
    board = [[-0.86, 1.10, 0.0], [0.80, 1.10, 0.0],
             [0.80, 0.12, 0.0], [-0.86, 0.12, 0.0]]
    board_corners = _project(board, camera)
    board_pixels = np.rint(board_corners).astype(np.int32)
    image = np.full((height, width, 3), (240, 239, 233), dtype=np.uint8)
    cv2.fillConvexPoly(image, board_pixels, (189, 205, 195), cv2.LINE_AA)
    cv2.polylines(image, [board_pixels], True, (127, 147, 138), 3, cv2.LINE_AA)

    # The camera is ahead of and to the left of both boxes. The visible front,
    # left, and top faces share the front-left vertical measurement edge.
    boxes = {
        "reference": ((-0.56, -0.27), (0.33, 0.57), 0.20,
                      ((177, 112, 60), (136, 80, 42), (220, 164, 104))),
        "target": ((0.05, 0.34), (0.52, 0.81), 0.30,
                   ((79, 127, 208), (63, 95, 163), (132, 183, 239))),
    }
    faces = ([0, 2, 6, 4], [1, 0, 4, 5], [4, 6, 7, 5])
    image_objects, world_objects = {}, {}
    for role, (xs, ys, box_height, colors) in boxes.items():
        vertices = np.array([(x, y, z) for z in (0.0, box_height) for x in xs for y in ys])
        projected = _project(vertices, camera)
        pixels = np.rint(projected).astype(np.int32)
        for face, color in zip(faces, colors, strict=True):
            cv2.fillConvexPoly(image, pixels[face], color, cv2.LINE_AA)
        image_objects[role] = projected[[0, 4]]
        world_objects[role] = vertices[[0, 4]].tolist()

    _write_measurement_files(scene_dir, image, image_objects, board_corners)
    _write_json(scene_dir / "scene.json", {
        "scene_id": scene_dir.name,
        "split": "synthetic",
        "source": "Deterministic pinhole-camera rendering of two solid boxes and an unmarked board",
        "attribution": "Generated by tools.generate_synthetic; no external photographs",
        "image_dimensions": {"width": width, "height": height},
        "orientation_history": [],
        "resize_history": [],
        "camera": camera,
        "world": {"ground_rectangle_m": board, "objects": world_objects},
        "rendered_marker_ids": [],
        "reference_origin": "Known 0.20 m world-space vertical segment",
        "truth_origin": "Known 0.30 m world-space vertical segment; held out from measurement",
    })
    return scene_dir


def _fill_world_polygon(image, camera, points, color):
    pixels = np.rint(_project(points, camera)).astype(np.int32)
    cv2.fillConvexPoly(image, pixels, color, cv2.LINE_AA)


def _paint_book(image, camera, base, height):
    left, front, bottom = base
    right, back, top = left + 0.22, front + 0.064, bottom + height
    vertices = [(x, y, z) for z in (bottom, top) for x in (left, right) for y in (front, back)]
    for face, color in (([1, 0, 4, 5], (126, 102, 67)),
                        ([0, 2, 6, 4], (143, 104, 54)),
                        ([4, 6, 7, 5], (124, 97, 55))):
        _fill_world_polygon(image, camera, [vertices[index] for index in face], color)
    _fill_world_polygon(image, camera, [(left + 0.007, y, top) for y in (front + 0.005, back - 0.005)]
                        + [(right - 0.005, y, top) for y in (back - 0.005, front + 0.005)], (220, 231, 238))
    _fill_world_polygon(image, camera, [(left, y, z) for y, z in (
        (front + 0.005, bottom + 0.005), (back - 0.005, bottom + 0.005),
        (back - 0.005, top), (front + 0.005, top),
    )], (182, 201, 215))
    _fill_world_polygon(image, camera, [(x, front, z) for x, z in (
        (left + 0.15, bottom + 0.026), (right - 0.018, bottom + 0.026),
        (right - 0.018, bottom + 0.044), (left + 0.15, bottom + 0.044),
    )], (170, 187, 170))


def _cylinder_tangencies(center, radius, camera):
    offset = np.asarray(camera["position_world_m"][:2]) - center
    distance = np.linalg.norm(offset)
    toward_camera = offset / distance
    across = np.array((-toward_camera[1], toward_camera[0]))
    fraction = radius / distance
    return center + radius * (fraction * toward_camera
                              + np.array([[-1.0], [1.0]]) * np.sqrt(1 - fraction**2) * across)


def _paint_round_object(image, camera, center, rings, side_colors, cap_color):
    # Add the actual perspective tangency angles to each polygonal ring.
    # This puts the visible straight can edge on its annotated generator.
    direction = _cylinder_tangencies(center, rings[0][1], camera) - center
    tangent_angles = np.mod(np.arctan2(direction[:, 1], direction[:, 0]), 2 * np.pi)
    angles = np.sort(np.concatenate((np.linspace(0, 2 * np.pi, 72, endpoint=False), tangent_angles)))
    radial = np.column_stack((np.cos(angles), np.sin(angles)))
    world_rings = [np.column_stack((center + radius * radial, np.full(len(angles), height)))
                   for height, radius in rings]
    ring_pixels = np.rint(_project(np.concatenate(world_rings), camera)).astype(np.int32).reshape(len(rings), -1, 2)
    position = np.asarray(camera["position_world_m"])
    forward = np.asarray(camera["world_to_camera_rotation"][2])
    light = np.array((-0.6, -0.65, 0.47))
    faces = []
    for index, color in enumerate(side_colors):
        lower, upper = world_rings[index:index + 2]
        for first in range(len(angles)):
            second = (first + 1) % len(angles)
            points = np.array((lower[first], lower[second], upper[second], upper[first]))
            midpoint = points.mean(axis=0)
            normal = np.cross(points[1] - points[0], points[3] - points[0])
            if normal @ (position - midpoint) <= 0:
                continue
            brightness = 0.68 + 0.32 * max(0, normal @ light / np.linalg.norm(normal))
            pixels = np.array((ring_pixels[index, first], ring_pixels[index, second],
                               ring_pixels[index + 1, second], ring_pixels[index + 1, first]))
            faces.append((midpoint @ forward, pixels, tuple(round(value * brightness) for value in color)))
    for _, pixels, color in sorted(faces, key=lambda face: -face[0]):
        cv2.fillConvexPoly(image, pixels, color, cv2.LINE_AA)
    cv2.fillConvexPoly(image, ring_pixels[-1], cap_color, cv2.LINE_AA)


def _paint_plumb_stand(image, camera, axis, cap_contact):
    base, top = axis
    stem = [base + [-0.007, 0, 0], base + [0.007, 0, 0],
            top + [0.007, 0, 0], top + [-0.007, 0, 0]]
    _fill_world_polygon(image, camera, stem, (103, 111, 101))
    # The contact arm is horizontal, so tag corner 0 has the bottle cap's
    # height even though it sits on a separate plumb measurement axis.
    arm = [cap_contact, top, top - [0, 0, 0.008], cap_contact - [0, 0, 0.008]]
    _fill_world_polygon(image, camera, arm, (118, 134, 121))


def generate_mixed_object_scene(output_dir, *, tagged: bool) -> Path:
    """Render a measured book and either a tagged bottle or an unmarked can."""
    scene_dir = Path(output_dir) / ("aruco_book_bottle" if tagged else "manual_book_can")
    scene_dir.mkdir(parents=True, exist_ok=True)
    width, height = 1600, 1040
    camera = _camera(21.0, 18.0)
    camera["position_world_m"] = [-0.67, -1.47, 0.90]
    camera["intrinsic_matrix"] = [[1620.0, 0.0, width / 2],
                                  [0.0, 1620.0, 490.0], [0.0, 0.0, 1.0]]
    board = np.array([[-0.88, 1.14, 0], [0.90, 1.14, 0], [0.90, 0.12, 0], [-0.88, 0.12, 0]])
    image = np.full((height, width, 3), (242, 240, 235), dtype=np.uint8)
    _fill_world_polygon(image, camera, board, (198, 208, 197))
    board_pixels = np.rint(_project(board, camera)).astype(np.int32)
    cv2.polylines(image, [board_pixels], True, (129, 149, 137), 3, cv2.LINE_AA)

    reference = np.array([[-0.57, 0.51, 0.0], [-0.57, 0.51, 0.20]])
    _paint_book(image, camera, reference[0], reference[1, 2])
    center = np.array([0.16, 0.67])
    measurement_rectangle = board
    target_class, endpoint_kind = "can", "visible cylinder generator"
    if tagged:
        target_class, endpoint_kind = "bottle", "plumb stand and horizontal transfer arm"
        body, label, lid = (109, 172, 68), (195, 218, 205), (72, 110, 38)
        rings = [(0, 0.096), (0.066, 0.096), (0.156, 0.096), (0.212, 0.096),
                 (0.253, 0.038), (0.270, 0.038), (0.270, 0.047), (0.30, 0.047)]
        _paint_round_object(image, camera, center, rings, [body, label, body, body, body, lid, lid], (106, 149, 68))
        target = np.array([[0.46, center[1], 0], [0.46, center[1], 0.30]])
        cap_contact = np.array([center[0] + rings[-1][1], center[1], 0.30])
        _paint_plumb_stand(image, camera, target, cap_contact)
        measurement_rectangle = np.array([[-0.74, 1.00, 0], [0.76, 1.00, 0],
                                          [0.76, 0.24, 0], [-0.74, 0.24, 0]])
        markers = {marker_id: _marker_corners(point - [0.055, -0.055, 0], [0.11, 0, 0], [0, -0.11, 0])
                   for marker_id, point in enumerate(measurement_rectangle)}
        for base_id, axis in ((4, reference), (6, target)):
            markers[base_id] = _marker_corners(axis[0], [0.104, 0, 0], [0, -0.104, 0])
            markers[base_id + 1] = _marker_corners(axis[1], [0.104, 0, 0], [0, 0, -0.104])
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for marker_id, corners in markers.items():
            _paint_marker(image, marker_id, corners, camera, dictionary)
        _write_rig(scene_dir)
    else:
        radius = 0.105
        rings = [(z, radius) for z in (0, 0.012, 0.080, 0.19, 0.287, 0.30)]
        _paint_round_object(image, camera, center, rings,
                            [(183, 187, 186), (71, 99, 188), (151, 201, 234), (71, 99, 188), (183, 187, 186)],
                            (214, 219, 219))
        right_tangent = _cylinder_tangencies(center, radius, camera)[1]
        target = np.array([(*right_tangent, 0), (*right_tangent, 0.30)])

    world_objects = {"reference": reference.tolist(), "target": target.tolist()}
    image_objects = {object_id: _project(points, camera) for object_id, points in world_objects.items()}
    _write_measurement_files(scene_dir, image, image_objects, _project(measurement_rectangle, camera))
    _write_json(scene_dir / "scene.json", {
        "scene_id": scene_dir.name,
        "split": "synthetic",
        "source": "Deterministic pinhole-camera rendering of an upright book and a round object",
        "attribution": "Generated by tools.generate_synthetic; no external photographs",
        "image_dimensions": {"width": width, "height": height},
        "orientation_history": [],
        "resize_history": [],
        "camera": camera,
        "world": {"ground_rectangle_m": measurement_rectangle.tolist(), "objects": world_objects},
        "object_categories": {"reference": "book", "target": target_class},
        "target_endpoint_kind": endpoint_kind,
        "rendered_marker_ids": list(range(8)) if tagged else [],
        "reference_origin": "Known 0.20 m world-space vertical segment",
        "truth_origin": "Known 0.30 m world-space vertical segment; held out from measurement",
    })
    return scene_dir


def generate_scenes(output_dir):
    """Create three deterministic scene bundles and return their directory paths."""
    output_dir = Path(output_dir)
    scenes = {
        "level_equal_depth": (_camera(), 0.85, ()),
        "pitched_staggered": (_camera(8.0, 8.0, 3.0), 1.55, ()),
        "missing_marker": (_camera(8.0, 8.0, 3.0), 1.55, (7,)),
    }
    result = {}
    for name, (camera, target_depth, missing_ids) in scenes.items():
        result[name] = output_dir / name
        _write_scene(result[name], name, camera, target_depth, missing_ids)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Parent directory for scene bundles")
    arguments = parser.parse_args(argv)
    for name, directory in generate_scenes(arguments.output).items():
        print(f"Generated {name}: {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
