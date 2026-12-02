"""Prepare reviewed image-space edge labels from the official BOP HOPE RGB-D subset."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial import ConvexHull


HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "src/markerless_edges.py").is_file())
DATASET_INTAKE = ROOT / "results/markerless-acceptance/dataset-intake"
EXPERIMENT = DATASET_INTAKE / "edge-training"
INTAKE = DATASET_INTAKE / "local"
SIGNATURES = {
    "hope_models.zip": "b92d47db20fc98c8f54ea42754ca1b5db123f7ed99aa9b9aca3ed0409160385d",
    "hope_val_realsense.zip": "25c75bb2daad4ad7e143b3f8d5bdff793fadb65463492792e822dbb36245a49f",
}
BITS = tuple(product((0, 1), repeat=3))
PLY_TYPES = {"float": "<f4", "double": "<f8", "char": "i1", "uchar": "u1", "short": "<i2",
             "ushort": "<u2", "int": "<i4", "uint": "<u4", "float32": "<f4", "uint8": "u1"}


def json_member(archive, name):
    return json.loads(archive.read(name))


def decode(archive, name, flags):
    image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), flags)
    if image is None:
        raise ValueError(f"Could not decode {name}")
    return image


def write_image(path, pixels):
    ok, payload = cv2.imencode(path.suffix, pixels)
    if not ok:
        raise ValueError(f"Could not encode {path}")
    path.write_bytes(payload.tobytes())


def json_write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_archive(path, reference):
    with path.open("rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(1 << 22), b""):
            digest.update(block)
    if digest.hexdigest() != reference:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return digest.hexdigest()


class DirectoryPayload:
    """Use only copied, extracted release files and hash each file read."""

    def __init__(self, root):
        self.root = root
        self.members = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
        self.fingerprints = {}

    def namelist(self):
        return sorted(self.members)

    def read(self, name):
        content = self.members[name].read_bytes()
        self.fingerprints[name] = sha256(content).hexdigest()
        return content


def extracted_provenance(report_path):
    metadata = json.loads(report_path.read_bytes())
    rows = {item["name"]: item for item in metadata["files"] if item["status"] == "ok"}
    if any(rows.get(name, {}).get("sha256") != expected for name, expected in SIGNATURES.items()):
        raise ValueError("Historical intake report lacks the verified official archive hashes")
    return {"kind": "extracted_release_payload", "historical_archive_sha256": SIGNATURES,
            "intake_report_sha256": sha256(report_path.read_bytes()).hexdigest()}


def ply_vertices(data):
    end = data.index(b"end_header")
    stop = data.index(b"\n", end) + 1
    lines = [line.split() for line in data[:stop].decode("ascii").splitlines()]
    count = None
    properties = []
    in_vertex = False
    for row in lines:
        if row[:1] == ["element"]:
            in_vertex = row[1] == "vertex"
            if in_vertex:
                count = int(row[2])
        elif in_vertex and row[:1] == ["property"]:
            properties.append((row[2], PLY_TYPES[row[1]]))
    if count is None or count < 8:
        raise ValueError("PLY has too few vertices")
    kind = lines[1][1]
    if kind == "binary_little_endian":
        vertices = np.frombuffer(data, dtype=np.dtype(properties), count=count, offset=stop)
        return np.column_stack([vertices[key] for key in "xyz"]).astype(float)
    if kind == "ascii":
        indices = [next(i for i, entry in enumerate(properties) if entry[0] == key) for key in "xyz"]
        return np.loadtxt(data[stop:].splitlines()[:count], usecols=indices)
    raise ValueError(f"Unsupported PLY format {kind}")


def model_records(archive):
    info_path = min((name for name in archive.namelist() if name.endswith("/models_info.json")),
                    key=lambda name: ("models_eval" not in name, len(name)))
    prefix = info_path.rpartition("/")[0]
    records = {}
    for key, info in sorted(json_member(archive, info_path).items(), key=lambda item: int(item[0])):
        path = f"{prefix}/obj_{int(key):06d}.ply"
        mesh = ply_vertices(archive.read(path))
        lo, hi = mesh.min(axis=0), mesh.max(axis=0)
        dimensions = hi - lo
        corners = np.where(np.array(BITS), hi, lo)
        corner_distances = np.linalg.norm(mesh[:, None, :] - corners, axis=2).min(axis=0) / min(dimensions)
        boxity = ConvexHull(mesh).volume / np.prod(dimensions)
        records[int(key)] = {"file": path, "size_mm": dimensions.tolist(), "boxity": float(boxity),
                             "corner_deviation_min_dimension": corner_distances.tolist(),
                             "eligible": bool(boxity >= .90 and np.quantile(corner_distances, .75) <= .12),
                             "bounds_mm": [lo.tolist(), hi.tolist()],
                             "model_info_diameter_mm": info.get("diameter")}
    return records


def projection(points, rotation, shift, intrinsic):
    camera = np.asarray(points) @ rotation.T + shift
    homogeneous = camera @ intrinsic.T
    return homogeneous[:, :2] / homogeneous[:, 2:3], camera


def nearest(image, points):
    rounded = np.rint(points).astype(int)
    x, y = rounded.T
    inside = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
    return image[y.clip(0, image.shape[0] - 1), x.clip(0, image.shape[1] - 1)] * inside, inside


def visible_support_planes(bounds, rot, translation, K, depth_mm, occupied):
    # Sample a narrow metric ring on each possible base plane outside the
    # projected object. Depth near one face supplies an independent foot cue.
    low, high = bounds
    extent = high - low
    hits = []
    for axis, sign in product(range(3), range(2)):
        side = (low, high)[sign]
        a, b = [n for n in range(3) if n != axis]
        ring, arms = [], []
        for side_id, (c, t, scalar) in enumerate(((a, b, -.15), (a, b, 1.15), (b, a, -.15), (b, a, 1.15))):
            for fraction in np.linspace(.10, .90, 9):
                xyz = side.copy()
                xyz[c] = low[c] + extent[c] * scalar
                xyz[t] = low[t] + extent[t] * fraction
                ring.append(xyz)
                arms.append(side_id)
        pixels, metric = projection(ring, rot, translation, K)
        observed, in_image = nearest(depth_mm, pixels)
        covered, _ = nearest(occupied, pixels)
        usable = in_image & (observed > 0) & ~covered.astype(bool)
        difference = np.abs(observed - metric[:, 2])
        close = usable & (difference <= np.maximum(6, .009 * metric[:, 2]))
        if close.sum() >= 7 and close.sum() >= .55 * usable.sum() and len(set(np.array(arms)[close])) >= 2:
            hits.append({"axis": axis, "base_sign": sign, "hits": int(close.sum()), "available": int(usable.sum()),
                         "sides": sorted(set(np.array(arms)[close].tolist())), "median_depth_error_mm": float(np.median(difference[close]))})
    return sorted(hits, key=lambda row: (-row["hits"], row["median_depth_error_mm"]))


def _rim_visibility(distance, ends):
    points = np.linspace(*ends, 18)
    distances, inside = nearest(distance, points)
    return float(np.mean(inside & (distances <= 4.1)))


def gradient_trace(gray, ends):
    total = ends[1] - ends[0]
    length = np.linalg.norm(total)
    if length < 7:
        return None
    normal = total[::-1] * (-1, 1) / length
    positions = np.linspace(*ends, 25)[3:-3]
    shifts = np.arange(-4, 5, dtype=float)
    probes = positions[None, :, None, :] + (shifts[:, None] + np.array((-2, -1, 1, 2)))[..., None][:, None] * normal
    x = probes[..., 0].reshape(len(shifts), -1).astype(np.float32)
    y = probes[..., 1].reshape(len(shifts), -1).astype(np.float32)
    samples = cv2.remap(gray, x, y, cv2.INTER_LINEAR).reshape(len(shifts), len(positions), 4)
    difference = samples[..., 2:].mean(axis=-1) - samples[..., :2].mean(axis=-1)
    along = np.stack((np.mean(difference >= 3., axis=1), np.mean(difference <= -3., axis=1))).max(axis=0)
    idx = int(np.argmax(along - abs(shifts) * .018))
    if along[idx] < .73:
        return None
    return {"coverage": float(along[idx]), "shift_px": float(shifts[idx])}


def confirmed_edges(image, mask, complete_mask, bounds, pose, K, plane):
    """Return projected label candidates supported by actual visible mask and image traces."""
    y_axis, base_plane = plane["axis"], plane["base_sign"]
    rotation = np.reshape(pose["cam_R_m2c"], (3, 3))
    shift = np.array(pose["cam_t_m2c"])
    xy, xyz = projection(np.where(np.array(BITS), bounds[1], bounds[0]), rotation, shift, K)
    if np.any(xyz[:, 2] <= 0) or not np.isfinite(xy).all():
        return [], "invalid_projection"
    # Compare the rendered outer hull only with the complete silhouette given
    # by the pose dataset. Visible mask evidence is checked separately below.
    outline = cv2.convexHull(np.rint(xy).astype(np.int32))
    predicted = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillConvexPoly(predicted, outline, 1)
    if (np.count_nonzero(predicted & complete_mask) / max(1, np.count_nonzero(predicted | complete_mask))) < .78:
        return [], "projection_mask_disagreement"
    normal_visibility = {}
    camera_here = -rotation.T @ shift
    for ax in range(3):
        normal_visibility[ax] = (camera_here[ax] < bounds[0, ax] - 1, camera_here[ax] > bounds[1, ax] + 1)
    size = float(np.ptp(xy, axis=0).max())
    if size < 40 or not normal_visibility[y_axis][1 - base_plane]:
        return [], "small_or_hidden_top"
    if any(mask[axis].any() for axis in (0, -1)) or mask[:, 0].any() or mask[:, -1].any():
        return [], "cropped_mask"
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    columns = [n for n in range(3) if n != y_axis]
    arms_unseen = 0
    visible_rims = []
    shaft_options = 0
    for foot_bits in (bits for bits in BITS if bits[y_axis] == base_plane):
        if not any(normal_visibility[f][foot_bits[f]] for f in columns):
            continue
        top_bits = tuple(1 - b if ax == y_axis else b for ax, b in enumerate(foot_bits))
        base_id, top_id = BITS.index(foot_bits), BITS.index(top_bits)
        upper, lower = xy[[top_id, base_id]]
        if lower[1] - upper[1] < max(8, .08 * size):
            continue
        shaft_options += 1
        shaft_coverage = _rim_visibility(distance, (upper, lower))
        if shaft_coverage < .80:
            arms_unseen += 1
            continue
        shaft_trace = gradient_trace(gray, np.array((upper, lower)))
        if shaft_trace is None:
            continue
        for axis in columns:
            orthogonal = next(a for a in columns if a != axis)
            if not normal_visibility[orthogonal][foot_bits[orthogonal]]:
                continue
            end_foot = tuple(1 - b if ax == axis else b for ax, b in enumerate(foot_bits))
            end_top = tuple(1 - b if ax == axis else b for ax, b in enumerate(top_bits))
            a, b = xy[[BITS.index(end_top), BITS.index(end_foot)]]
            upper_rim, lower_rim = np.array((upper, a)), np.array((lower, b))
            if min(_rim_visibility(distance, upper_rim), _rim_visibility(distance, lower_rim)) < .83:
                continue
            rim_traces = [gradient_trace(gray, arm) for arm in (upper_rim, lower_rim)]
            if any(trace is None for trace in rim_traces):
                continue
            points = np.array((upper, lower, a, b))
            if not np.all((points >= 1) & (points < np.array(mask.shape[::-1]) - 1)):
                continue
            extent = min(np.linalg.norm(upper - a), np.linalg.norm(lower - b)) / size
            if extent < .09:
                continue
            quality = min(shaft_trace["coverage"], *(trace["coverage"] for trace in rim_traces))
            penalty = abs(shaft_trace["shift_px"]) + sum(abs(t["shift_px"]) for t in rim_traces)
            visible_rims.append({"points_px": points.tolist(), "shaft_visibility": shaft_coverage,
                                 "shafts_and_rim_pixel_traces": [shaft_trace, *rim_traces],
                                 "rank": float(quality + .14 * extent - .015 * penalty)})
    if visible_rims:
        return sorted(visible_rims, key=lambda row: -row["rank"]), "verified_positive"
    return [], "physical_axial_occlusion" if shaft_options and arms_unseen == shaft_options else "unresolved_visible_edge"


def group_partitions(rows):
    # Every lighting repeat of a scene travels together. Hold out a set of
    # carton mesh IDs as labeled targets. Background context can share IDs.
    positive = [row for row in rows if row["label"] == "verified_positive"]
    scene_ids = sorted({row["scene"] for row in rows})
    product_ids = sorted({row["object_id"] for row in positive})
    if len(scene_ids) < 3 or len(product_ids) < 3:
        raise ValueError("Too few verified scenes or distinct cartons for the frozen split")
    rng = np.random.default_rng(137071)
    selected = None
    configurations = [(val, test, novel) for val in scene_ids for test in combinations([s for s in scene_ids if s != val], 2)
                      for novel in combinations(product_ids, max(1, len(product_ids) // 4))]
    for index in rng.permutation(len(configurations)):
        val, test, novel = configurations[int(index)]
        val_scenes, test_scenes, novel = [val], list(test), list(novel)
        train_scenes = [scene for scene in scene_ids if scene not in val_scenes + test_scenes]
        train = [r for r in rows if r["scene"] in train_scenes and r["object_id"] not in novel]
        val = [r for r in rows if r["scene"] in val_scenes and r["object_id"] not in novel]
        test = [r for r in rows if r["scene"] in test_scenes]
        counts = [sum(r["label"] == "verified_positive" for r in part) for part in (train, val, test)]
        novel_test = sum(r["label"] == "verified_positive" and r["object_id"] in novel for r in test)
        negatives = [sum(r["label"] != "verified_positive" for r in part) for part in (train, val, test)]
        if min(counts) >= 2 and min(negatives) >= 1 and novel_test >= 1 and counts[0] >= 6:
            selected = (train, val, test, train_scenes, val_scenes, test_scenes, novel)
            break
    if selected is None:
        raise ValueError("Could not construct a group-disjoint split with positive support in every partition")
    train, val, test, train_scenes, val_scenes, test_scenes, novel = selected
    for label, group in (("train", train), ("validation", val), ("test", test)):
        for row in group:
            row["partition"] = label
            row["novel_carton"] = row["object_id"] in novel
    signatures = [{r["image_sha256"] for r in group} for group in (train, val, test)]
    if any(left & right for left, right in combinations(signatures, 2)):
        raise ValueError("An exact image is shared across HOPE partitions")
    return {"train_scenes": train_scenes, "validation_scenes": val_scenes, "test_scenes": test_scenes,
            "held_out_product_ids": novel, "rows": train + val + test}


def _excluded_hashes(manifest):
    if manifest is None:
        original = ROOT / "data/raw/markerless-acceptance"
        blocked = {sha256(path.read_bytes()).hexdigest() for path in original.rglob("*.jpg")}
    else:
        blocked = {entry["sha256"] for entry in json.loads(manifest.read_bytes())["cases"]}
    if len(blocked) != 35 or any(len(value) != 64 or set(value) - set("0123456789abcdef")
                                 for value in blocked):
        raise ValueError("Expected the fixed 35 excluded historical acceptance photos")
    return blocked


def prepare(rgbdata, models, output, provenance, exclusions=None):
    blocked = _excluded_hashes(exclusions)
    model_info = model_records(models)
    rgb_names = set(rgbdata.namelist())
    counts = Counter()
    by_scene = defaultdict(Counter)
    candidates = []
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    scenes = [name.rpartition("/")[0] for name in sorted(rgb_names) if name.endswith("/scene_gt.json")
              and set(name.split("/")).intersection({"val", "val_realsense", "hope_val_realsense"})]
    if len(scenes) != 10 or len(model_info) != 28:
        raise ValueError(f"Unexpected HOPE release structure, scenes={len(scenes)} models={len(model_info)}")
    for scene in scenes:
        identifier = scene.rpartition("/")[-1]
        gt = json_member(rgbdata, f"{scene}/scene_gt.json")
        cameras = json_member(rgbdata, f"{scene}/scene_camera.json")
        info = json_member(rgbdata, f"{scene}/scene_gt_info.json")
        seen_pose = set()
        for frame, poses in sorted(gt.items(), key=lambda item: int(item[0])):
            camera = cameras[frame]
            pose_key = tuple((p["obj_id"], *np.rint(np.array(p["cam_R_m2c"]) * 30).astype(int),
                              *np.rint(np.array(p["cam_t_m2c"]) / 3).astype(int)) for p in poses)
            if pose_key in seen_pose:
                counts["same_scene_repeated_lighting_pose"] += 1
                continue
            seen_pose.add(pose_key)
            root = f"{scene}/rgb/{int(frame):06d}"
            img_path = next(root + ext for ext in (".jpg", ".png") if root + ext in rgb_names)
            rgb_raw = rgbdata.read(img_path)
            digest = sha256(rgb_raw).hexdigest()
            if digest in blocked:
                raise ValueError("Fixed historical image reached external data")
            image = cv2.imdecode(np.frombuffer(rgb_raw, np.uint8), cv2.IMREAD_COLOR)
            depth = decode(rgbdata, f"{scene}/depth/{int(frame):06d}.png", cv2.IMREAD_UNCHANGED) * camera["depth_scale"]
            K = np.reshape(camera["cam_K"], (3, 3))
            visible_masks = [decode(rgbdata, f"{scene}/mask_visib/{int(frame):06d}_{j:06d}.png", cv2.IMREAD_GRAYSCALE).astype(bool)
                             for j in range(len(poses))]
            occupied = np.logical_or.reduce(visible_masks)
            for j, (pose, mask) in enumerate(zip(poses, visible_masks, strict=True)):
                product_id = pose["obj_id"]
                model = model_info[product_id]
                label = None
                verified = []
                if not model["eligible"]:
                    label = "non_cuboid_mesh"
                elif mask.sum() < 360:
                    label = "insufficient_visible_mask"
                if label is None:
                    remaining = np.array(model["bounds_mm"])
                    candidates_for_base = visible_support_planes(remaining, np.reshape(pose["cam_R_m2c"], (3, 3)),
                                                                  np.array(pose["cam_t_m2c"]), K, depth, occupied)
                    if not candidates_for_base:
                        label = "unverified_base_depth"
                    elif len(candidates_for_base) > 1 and candidates_for_base[0]["hits"] < candidates_for_base[1]["hits"] + 4:
                        label = "competing_base_planes"
                    else:
                        best_base = candidates_for_base[0]
                        full = decode(rgbdata, f"{scene}/mask/{int(frame):06d}_{j:06d}.png", cv2.IMREAD_GRAYSCALE).astype(bool)
                        verified, label = confirmed_edges(image, mask, full, remaining, pose, K, best_base)
                counts[label] += 1
                by_scene[identifier][label] += 1
                if not model["eligible"] or mask.sum() < 360:
                    continue
                case_id = f"{identifier}-{int(frame):06d}-{j:02d}"
                image_name = f"{identifier}-{int(frame):06d}{Path(img_path).suffix}"
                if not (assets / image_name).exists():
                    (assets / image_name).write_bytes(rgb_raw)
                mask_name = f"{case_id}-mask.png"
                write_image(assets / mask_name, mask.astype(np.uint8) * 255)
                low, high = model["bounds_mm"]
                projected, _ = projection(np.where(np.array(BITS), high, low),
                                          np.reshape(pose["cam_R_m2c"], (3, 3)), np.array(pose["cam_t_m2c"]), K)
                candidates.append({"id": case_id, "scene": identifier, "frame": int(frame), "object_id": product_id,
                                   "source_path": img_path, "image_sha256": digest, "image": f"assets/{image_name}",
                                   "mask": f"assets/{mask_name}", "label": label, "verified_candidates": verified,
                                   "projected_corners": projected.tolist(),
                                   "base_plane_depth_evidence": candidates_for_base[0] if candidates_for_base else None,
                                   "visibility_fraction": info[frame][j]["visib_fract"]})
    if isinstance(rgbdata, DirectoryPayload):
        provenance["used_member_sha256"] = dict(sorted(rgbdata.fingerprints.items()))
    json_write(output / "candidate-audit.json", {"provenance": provenance, "excluded_35_history_hashes": sorted(blocked),
                "models": model_info, "label_counts": counts, "per_scene": by_scene, "rows": candidates})
    print(json.dumps({"scenes": len(scenes), "label_counts": counts, "candidate_count": len(candidates),
                     "eligible_meshes": [i for i, row in model_info.items() if row["eligible"]]}, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INTAKE)
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "hope-labels")
    parser.add_argument("--intake-report", type=Path, default=DATASET_INTAKE / "verification.json")
    parser.add_argument("--exclude-historical", type=Path, help="Verified manifest of the 35 excluded photo hashes")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    archives = {name: next(args.input.rglob(name), None) for name in SIGNATURES}
    if all(archives.values()):
        for name, value in archives.items():
            check_archive(value, SIGNATURES[name])
        with ZipFile(archives["hope_val_realsense.zip"]) as images, ZipFile(archives["hope_models.zip"]) as models:
            prepare(images, models, args.output, {"kind": "official_archives", "archive_sha256": SIGNATURES},
                    args.exclude_historical)
        return
    folder = args.input / "hope" if (args.input / "hope").is_dir() else args.input
    dataset = DirectoryPayload(folder)
    prepare(dataset, dataset, args.output, extracted_provenance(args.intake_report), args.exclude_historical)


if __name__ == "__main__":
    main()
