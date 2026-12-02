"""Append manually checked official Objectron train clips to the frozen HOPE split."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import md5, sha256
from pathlib import Path
import json
from shutil import copyfile
import sys

import cv2
import numpy as np


ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src/markerless_edges.py").is_file())
sys.path.insert(0, str(ROOT))

from src.markerless_hf import HuggingFaceBackend
from tools.objectron_edge_io import load_video_frames, project_pixels, projected_prompt_box, read_keypoint_sequence
from tools.prepare_hope_edges import EXPERIMENT, gradient_trace, json_write, nearest, write_image


OFFICIAL_TRAIN = {
    "14-36": ("cereal_box/batch-14/36", "d4c08f6b2c506b3c5d0bd6c348bbc07e"),
    "16-45": ("cereal_box/batch-16/45", "f7d9cc2e60914c15fca528f66fa26bb0"),
    "30-45": ("cereal_box/batch-30/45", "0f47c418dd7dc7e048b4048adb1ace3d"),
}
OFFICIAL_HOLDOUT = ("cereal_box/batch-21/27", "cereal_box/batch-26/22")
EXTERNAL = EXPERIMENT.parent.parent / "external"
DEFAULT_OUTPUT = EXPERIMENT / "objectron-expanded"
ORIGINAL_SPLIT_SHA256 = "91098ad0f27154aefb455c19575c60032d5490a9bed142bd82f5b57488306220"


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def _candidate_quality(mask, outline, points):
    inside = np.count_nonzero(mask & outline)
    iou = inside / max(1, np.count_nonzero(mask | outline))
    outside = np.count_nonzero(mask & ~outline) / max(1, np.count_nonzero(mask))
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    margin = float(np.clip(.012 * max(np.ptp(points, axis=0)), 5., 15.))
    endpoint_distance, valid = nearest(distance, points)
    exits = any(mask[axis].any() or mask[:, axis].any() for axis in (0, -1))
    if not np.all(valid) or exits or not mask.any():
        return None
    arms = ((0, 1), (0, 2), (1, 3))
    coverage = []
    for a, b in arms:
        distances, valid = nearest(distance, np.linspace(points[a], points[b], 29))
        coverage.append(float(np.mean(valid & (distances <= margin))))
    if iou < .68 or outside > .12 or max(endpoint_distance) > margin or min(coverage) < .83:
        return None
    return {"projection_mask_iou": iou, "mask_fraction_outside_projection": outside,
            "endpoint_distance_px": endpoint_distance.tolist(), "mask_near_shaft_and_arms": coverage}


def _clean_sam_mask(mask):
    """Drop small detached islands and fill small holes on an intact carton."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask, {"detached_pixels_removed": 0, "enclosed_pixels_filled": 0}
    sizes = stats[1:, cv2.CC_STAT_AREA]
    selected = int(np.argmax(sizes)) + 1
    removed = int(sizes.sum() - sizes.max())
    if removed > .04 * sizes.max():
        # Substantial disjoint foreground needs a better prompt, not cleanup.
        return mask, {"detached_pixels_removed": 0, "enclosed_pixels_filled": 0}
    main = labels == selected
    _, inverse, stats, _ = cv2.connectedComponentsWithStats((~main).astype(np.uint8), connectivity=4)
    border = set(np.concatenate((inverse[0], inverse[-1], inverse[:, 0], inverse[:, -1])).tolist())
    holes = [idx for idx, area in enumerate(stats[:, cv2.CC_STAT_AREA]) if idx > 0 and idx not in border
             and area <= .02 * sizes.max()]
    filled = int(stats[holes, cv2.CC_STAT_AREA].sum())
    if filled > .05 * sizes.max():
        return main, {"detached_pixels_removed": removed, "enclosed_pixels_filled": 0}
    return main | np.isin(inverse, holes), {"detached_pixels_removed": removed, "enclosed_pixels_filled": filled}


def _segment(sam, image, corners, points):
    outline = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(outline, cv2.convexHull(np.rint(corners[1:]).astype(np.int32)), 1)
    outline = outline.astype(bool)
    box = projected_prompt_box(corners, image.shape)
    baseline, cleanup = _clean_sam_mask(sam.segment(image, box))
    score = _candidate_quality(baseline, outline, points)
    if score is not None:
        return baseline, {"prompt": "official projected enclosing box", **score, **cleanup}
    # If the box-only prompt included neighboring product faces, a second
    # bounded prompt constrains the segmenter to the observed front panel.
    front = points.mean(axis=0)
    foreground = [tuple(front), tuple(.7 * front + .3 * corners[0])]
    masks = sam.segment_support(image, box, foreground, [])
    cleaned = [_clean_sam_mask(mask) for mask in masks]
    scored = [(mask, _candidate_quality(mask, outline, points), provenance) for mask, provenance in cleaned]
    results = [item for item in scored if item[1] is not None]
    if not results:
        return None, {"prompt": "no qualified visible mask"}
    mask, score, cleanup = max(results, key=lambda item: item[1]["projection_mask_iou"])
    return mask, {"prompt": "projected box and two inside-panel points", **score, **cleanup}


def _overlay(output, image, mask, points):
    canvas = image.copy()
    boundary = mask & ~cv2.erode(mask.astype(np.uint8), None).astype(bool)
    canvas[boundary] = (40, 230, 30)
    ints = np.rint(points).astype(int)
    for a, b, color in ((0, 1, (15, 215, 255)), (0, 2, (245, 120, 25)), (1, 3, (245, 120, 25))):
        cv2.line(canvas, ints[a], ints[b], (24, 24, 25), 6, cv2.LINE_AA)
        cv2.line(canvas, ints[a], ints[b], color, 3, cv2.LINE_AA)
    for idx, pt in enumerate(ints):
        cv2.circle(canvas, pt, 6, (255, 220, 125), 2, cv2.LINE_AA)
        cv2.putText(canvas, ("top", "base", "top rim", "base rim")[idx], pt + np.array((10, -5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .57, (245, 245, 245), 2, cv2.LINE_AA)
    scale = min(1, 920 / max(canvas.shape))
    write_image(output, cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))


def prepare(manifest, output):
    from torch import set_num_threads

    set_num_threads(3)
    cv2.setNumThreads(1)
    entries = json.loads(manifest.read_bytes())
    if set(entries) != set(OFFICIAL_TRAIN):
        raise ValueError("Require only the three reviewed official training clips")
    historical_paths = list((ROOT / "data/raw/markerless-acceptance").rglob("*.jpg"))
    historical = {digest(file) for file in historical_paths}
    if len(historical) != 35:
        raise ValueError("Frozen historical exclusion set has changed")
    historical_pixels = {sha256(cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR).tobytes()).hexdigest()
                         for file in historical_paths}
    assets, overlays = output / "labels/assets", output / "mask-review"
    assets.mkdir(parents=True, exist_ok=True)
    overlays.mkdir(exist_ok=True)
    sam = HuggingFaceBackend(device="cpu", segmenter_model=ROOT / "results/markerless-runtime/models/sam")
    clip_audit, rows, refused = {}, [], []
    for clip, reviews in entries.items():
        sequence, official_md5 = OFFICIAL_TRAIN[clip]
        movie = EXPERIMENT.parent / f"local/objectron/{clip} video.MOV"
        annotation = EXTERNAL / f"objectron-independent-clips/{clip}.pbdata"
        source = json.loads((EXPERIMENT / f"objectron-transfer/{clip}/source.json").read_bytes())
        movie_hash, annotation_hash = digest(movie), digest(annotation)
        if (md5(movie.read_bytes(), usedforsecurity=False).hexdigest() != official_md5
                or movie_hash != source["movie"]["sha256"] or annotation_hash != source["annotation_sha256"]):
            raise ValueError(f"Official media or annotation changed for {clip}")
        if len(reviews) > 3 or len(reviews) != len({item["frame"] for item in reviews}):
            raise ValueError(f"The training pilot requires at most three different frames per carton, {clip}")
        indices = {item["frame"] for item in reviews}
        if not indices <= {entry["id"] for entry in source["selected"]}:
            raise ValueError(f"A frame was not preselected for blind physical review in {clip}")
        images, frame_count = load_video_frames(movie, indices)
        objects, annotations = read_keypoint_sequence(annotation)
        if len(objects) != 1 or set(annotations) != set(range(frame_count)):
            raise ValueError("Objectron frame mapping has changed")
        object_id = next(iter(objects))
        clip_audit[clip] = {"official_split": "train", "sequence": sequence,
                            "source_video_sha256": movie_hash, "source_video_md5": official_md5,
                            "source_annotation_sha256": annotation_hash, "train_carton_identity": clip}
        for reviewed in reviews:
            index = reviewed["frame"]
            image = images[index]
            points = np.asarray(reviewed["points"], dtype=float)
            if (points.shape != (4, 2) or not np.all((points >= 1) & (points < np.array(image.shape[1::-1]) - 1))
                    or points[1, 1] - points[0, 1] < 15 or min(np.linalg.norm(points[0] - points[2]),
                                                              np.linalg.norm(points[1] - points[3])) < 12):
                raise ValueError(f"Invalid review point coordinates in {clip} frame {index}")
            corners = project_pixels(annotations[index][object_id], image.shape, reviewed["rotation"])
            identifier = f"objectron-{clip}-{index:04d}"
            mask, mask_details = _segment(sam, image, corners, points)
            if mask is None:
                refused.append({"id": identifier, "reason": "no_mask_supported_the_reviewed_edges"})
                continue
            image_file, mask_file = f"{identifier}.png", f"{identifier}-mask.png"
            write_image(assets / image_file, image)
            if digest(assets / image_file) in historical or sha256(image.tobytes()).hexdigest() in historical_pixels:
                raise ValueError("A historical acceptance image reached the training manifest")
            write_image(assets / mask_file, mask.astype(np.uint8) * 255)
            _overlay(overlays / f"{identifier}.jpg", image, mask, points)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            traces = [gradient_trace(gray, points[[a, b]]) for a, b in ((0, 1), (0, 2), (1, 3))]
            rows.append({"id": identifier, "dataset": "objectron", "scene": identifier.rsplit("-", 1)[0],
                         "object_id": f"objectron-{clip}", "label": "verified_positive", "partition": "train",
                         "novel_carton": False, "frame": index, "image": f"assets/{image_file}",
                         "image_sha256": digest(assets / image_file), "mask": f"assets/{mask_file}",
                         "mask_sha256": digest(assets / mask_file), "mask_evidence": mask_details,
                         "rotation": reviewed["rotation"], "review_note": reviewed["note"],
                         "verified_candidates": [{"points_px": points.tolist(), "independent_color_traces": traces}]})
            print(identifier, mask_details, flush=True)
    json_write(output / "objectron-training-candidates.json", {"clips": clip_audit, "rows": rows, "rejected": refused,
                  "review_manifest_sha256": digest(manifest), "official_held_out_sequences": OFFICIAL_HOLDOUT})


def freeze(output, reviewed_masks):
    base_path = EXPERIMENT / "frozen-hope-split.json"
    if digest(base_path) != ORIGINAL_SPLIT_SHA256:
        raise ValueError("The original HOPE split no longer matches its frozen checkpoint")
    baseline = json.loads(base_path.read_bytes())
    external_path = output / "objectron-training-candidates.json"
    external = json.loads(external_path.read_bytes())
    approvals = json.loads(reviewed_masks.read_bytes())
    inclusions = {row["id"]: row for row in external["rows"] if row["id"] in approvals}
    if set(approvals) - set(inclusions):
        raise ValueError("Review approved an unknown or rejected mask")
    counts = Counter(row["scene"] for row in inclusions.values())
    if len(counts) != len(OFFICIAL_TRAIN) or any(n < 1 or n > 3 for n in counts.values()):
        raise ValueError("Every independent carton needs at least one qualified image")
    root = output / "labels"
    assert all(row["partition"] == "train" for row in inclusions.values())
    baseline_hashes = {row["image_sha256"] for row in baseline["rows"]}
    added_hashes = {row["image_sha256"] for row in inclusions.values()}
    if len(added_hashes) != len(inclusions) or baseline_hashes & added_hashes:
        raise ValueError("A duplicate image crosses data groups")
    for row in baseline["rows"]:
        for field in ("image", "mask"):
            original = EXPERIMENT / "hope-labels" / row[field]
            dest = root / row[field]
            if dest.exists() and digest(dest) != digest(original):
                raise ValueError("Overwriting an unrelated asset")
            copyfile(original, dest)
    expanded = {**baseline, "rows": baseline["rows"] + list(inclusions.values()),
                "objectron_augmentation_lineage": {"source_split_sha256": ORIGINAL_SPLIT_SHA256,
                    "objectron_candidates_sha256": digest(external_path), "overlay_review_sha256": digest(reviewed_masks),
                    "reviewed_masks": approvals, "train_cartons": external["clips"],
                    "split_isolation": "HOPE scenes disjoint; held-out CAD product ID is withheld as labelled target only; it appears in other crops",
                    "official_held_out_sequences": OFFICIAL_HOLDOUT}}
    for partition in ("validation", "test"):
        assert [r for r in expanded["rows"] if r["partition"] == partition] == [r for r in baseline["rows"] if r["partition"] == partition]
    json_write(output / "frozen-hope-split.json", expanded)
    print(json.dumps({"new_train_rows": len(inclusions), "counts_by_carton": counts}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path)
    parser.add_argument("--reviewed-masks", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.points:
        prepare(args.points, args.output)
    if args.reviewed_masks:
        freeze(args.output, args.reviewed_masks)
