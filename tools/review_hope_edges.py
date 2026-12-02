"""Render independent RGB review sheets before any model is scored."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json

import cv2
import numpy as np

if __package__:
    from .prepare_hope_edges import BITS, EXPERIMENT, write_image, json_write
else:
    from prepare_hope_edges import BITS, EXPERIMENT, write_image, json_write


def review(candidates, dataset):
    by_scene = defaultdict(list)
    for row in candidates:
        by_scene[row["scene"]].append(row)
    atlas = dataset / "review"
    atlas.mkdir(exist_ok=True)
    columns = 2
    width, height = 510, 278
    half = width // 2
    positions = {}
    for scene, rows in by_scene.items():
        canvas = np.full((((len(rows) + columns - 1) // columns) * height, columns * width, 3), 34, np.uint8)
        for index, row in enumerate(rows):
            pixels = cv2.imdecode(np.frombuffer((dataset / row["image"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            points = np.array(row["projected_corners"])
            lo, hi = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - 12), np.minimum(
                np.array(pixels.shape[1::-1]), np.ceil(points.max(axis=0)).astype(int) + 12)
            image = pixels[lo[1]:hi[1], lo[0]:hi[0]]
            scale = min((half - 12) / image.shape[1], (height - 35) / image.shape[0])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            left, top = (index % columns) * width + 3, (index // columns) * height + 28
            canvas[top:top + len(image), left:left + image.shape[1]] = image
            second = image.copy()
            centered = np.rint((points - lo) * scale).astype(int)
            for first, last in combinations(range(8), 2):
                if sum(a != b for a, b in zip(BITS[first], BITS[last])) == 1:
                    cv2.line(second, centered[first], centered[last], (255, 205, 35), 1, cv2.LINE_AA)
            for i, point in enumerate(centered):
                cv2.circle(second, point, 3, (60, 215, 250), 1, cv2.LINE_AA)
                cv2.putText(second, str(i), point + (4, -1), 0, .52, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(second, str(i), point + (4, -1), 0, .52, (245, 245, 245), 1, cv2.LINE_AA)
            for c in row["verified_candidates"][:1]:
                t, f, a, b = np.rint((np.array(c["points_px"]) - lo) * scale).astype(int)
                for first, last in ((t, f), (t, a), (f, b)):
                    cv2.line(second, first, last, (76, 240, 84), 2, cv2.LINE_AA)
            canvas[top:top + len(second), left + half:left + half + second.shape[1]] = second
            cv2.putText(canvas, f"{row['id']} product {row['object_id']}  {row['label']}", (left + 1, top - 9),
                        0, .49, (245, 245, 245), 1, cv2.LINE_AA)
            positions[row["id"]] = {"atlas": scene, "raw_origin": [left, top], "local_image_origin": lo.tolist(),
                                    "scale": scale, "atlas_projected_corners": (centered + [left + half, top]).tolist()}
        write_image(atlas / f"scene-{scene}.jpg", canvas)
    json_write(atlas / "positions.json", positions)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=EXPERIMENT / "hope-labels")
    args = parser.parse_args()
    review(json.loads((args.labels / "candidate-audit.json").read_bytes())["rows"], args.labels)
