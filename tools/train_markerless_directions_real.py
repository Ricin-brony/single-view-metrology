"""Train and compare direction proposals on room-disjoint public RGB data."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn

from src.markerless_directions import _MIN_LINES, _direction_groups, _extract_lines, _line_data
from tools.train_markerless_directions import (
    DirectionModel, _NYU_CAMERA_INVERSE, _NYU_SPLITS, _NORMALIZE_NYU,
    _filter_observed_segments, _nyu_ranker_dataset, _nyuvp_records, _ranker, load_direction_model,
)


_REVISION = "5dadc1c1d28f3c28f266346ac537bc2f2ec59559"
_NYU_DIRECTORY = f"nyu_vp-{_REVISION}"
_ANGLES = (2, 5)
_BUDGET = 28
_LEARNED_BUDGET = 12


@dataclass(frozen=True)
class Frame:
    id: int | str
    room: str
    category: str
    segments: np.ndarray
    truth: np.ndarray
    inverse_camera: np.ndarray


def matched_angles(proposals, truth, tolerance):
    """Maximum-cardinality one-to-one match, then minimum camera-ray angle."""
    if not len(proposals) or not len(truth):
        return np.empty(0)
    angles = np.rad2deg(np.arccos(np.clip(np.abs(truth @ proposals.T), 0, 1)))
    unmatched = (len(truth) + 1) * tolerance + 1
    penalties = np.full((len(truth), len(truth)), unmatched)
    cost = np.hstack((np.where(angles <= tolerance, angles, unmatched + 1), penalties))
    rows, columns = linear_sum_assignment(cost)
    take = cost[rows, columns] < unmatched
    return angles[rows[take], columns[take]]


def split_nyu_rooms(rooms, *, prior_indices=(), max_frames_per_room=2, seed=14347):
    """Keep official frame eligibility and give each room to at most one split."""
    if max_frames_per_room < 1:
        raise ValueError("Need at least one allowed frame per room.")
    previous_rooms = {rooms[index] for index in prior_indices}
    chosen = set()
    output = {}
    rng = np.random.default_rng(seed)
    for split in ("test", "validation", "train"):
        eligible = {}
        for index, room in sorted(rooms.items()):
            if index not in _NYU_SPLITS[split] or room in chosen:
                continue
            if split == "test" and room in previous_rooms:
                continue
            eligible.setdefault(room, []).append(index)
        chosen.update(eligible)
        output[split] = sorted(
            int(index) for indices in eligible.values()
            for index in rng.choice(indices, min(len(indices), max_frames_per_room), replace=False)
        )
    return output


def nyu_bgr_frame(images, index):
    """Read MATLAB HDF5 image axes N×RGB×width×height as OpenCV BGR."""
    raw = np.asarray(images[index])
    if raw.ndim != 3 or raw.shape[0] != 3 or raw.dtype != np.uint8:
        raise ValueError(f"NYUv2 RGB frame {index} has unsupported shape or type.")
    return np.ascontiguousarray(raw[::-1].transpose(2, 1, 0))


def _sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _rays(points, inverse_camera):
    vectors = np.asarray(points).reshape(-1, 3) @ inverse_camera.T
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _project_lsd(image, *, nyu_border=False):
    height, width = image.shape[:2]
    origin = (0, 0)
    if nyu_border:
        # The author loader excludes the sensor's rectification border.
        image = np.ascontiguousarray(image[6:473, 7:631])
        origin = (7, 6)
    pixels = _extract_lines(image, (), (), max(width, height), {}).reshape(-1, 2, 2)
    return (pixels + origin - [width / 2, height / 2]) / max(width, height)


@contextmanager
def _source_files(path, *, pinned_folder=None):
    """Expose dataset members by portable relative name from a ZIP or extracted tree."""
    if not path.is_dir():
        with ZipFile(path) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate member names in {path.name}.")
            yield names, archive.read
        return
    folder = path
    if pinned_folder:
        matches = [entry for entry in (path, *path.rglob(pinned_folder))
                   if entry.name == pinned_folder and (entry / "data").is_dir()]
        if len(matches) != 1:
            raise ValueError(f"Expected one extracted {pinned_folder} directory at {path}.")
        folder = matches[0].parent
        members = matches[0].rglob("*")
    else:
        members = folder.rglob("*")
    files = {member.relative_to(folder).as_posix(): member for member in members if member.is_file()}
    yield list(files), lambda key: files[key].read_bytes()


def _matrix_text(read, name, columns):
    return np.loadtxt(io.BytesIO(read(name)), usecols=columns, skiprows=1, ndmin=2)


def _mat_text(mat, name):
    return [
        "".join(map(chr, np.asarray(mat[ref], dtype=np.uint16).ravel())).strip("\x00")
        for ref in mat[name][:].ravel()
    ]


def _historical_pixels(exclusions):
    index = json.loads(exclusions.read_text(encoding="utf-8"))["cases"]
    if len(index) != 35 or len({row["sha256"] for row in index}) != 35:
        raise ValueError("The exact 35 historical acceptance photo exclusions are required.")
    by_sha = {row["sha256"] for row in index}
    image_folders = {Path(row["manifest"]).parent for row in index}
    data_root = Path(__file__).resolve().parents[1]
    pixels = {}
    for folder in image_folders:
        for path in (data_root / folder).iterdir():
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            raw = path.read_bytes()
            digest = sha256(raw).hexdigest()
            if digest in by_sha:
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Cannot decode historical exclusion image {path.name}.")
                pixels[digest] = sha256(image.tobytes()).hexdigest()
    if set(pixels) != by_sha:
        raise ValueError("Could not verify all 35 historical exclusion photos against source bytes.")
    return set(pixels.values())


def load_nyu(archive_path, mat_path, prior_indices, excluded_pixels, room_cap, seed):
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("Install optional h5py to read original NYUv2 MATLAB 7.3 data.") from exc
    prefix = f"{_NYU_DIRECTORY}/data/"
    with _source_files(archive_path, pinned_folder=_NYU_DIRECTORY) as (names, read), h5py.File(mat_path, "r") as mat:
        required = {
            f"{prefix}{stem}_{index:04d}.csv"
            for stem in ("vps", "lsd_lines", "labelled_lines") for index in range(1449)
        }
        if not required <= set(names):
            raise ValueError("NYU-VP archive must contain a unique complete set of pinned annotations.")
        csv_hashes = {name: sha256(read(name)).hexdigest() for name in sorted(required)}
        scenes, kinds, raw_names = (_mat_text(mat, name) for name in ("scenes", "sceneTypes", "rawRgbFilenames"))
        if any(len(values) != 1449 or not all(values) for values in (scenes, kinds, raw_names)):
            raise ValueError("NYUv2 metadata is incomplete or does not align with NYU-VP indices.")
        if len(set(zip(scenes, raw_names))) != 1449:
            raise ValueError("NYUv2 image names are not unique within scene.")
        if mat["images"].shape != (1449, 3, 640, 480):
            raise ValueError("Unexpected labeled NYUv2 RGB image layout.")
        splits = split_nyu_rooms(dict(enumerate(scenes)), prior_indices=prior_indices,
                                 max_frames_per_room=room_cap, seed=seed)
        if any(not ids for ids in splits.values()):
            raise ValueError("Insufficient room-disjoint official NYU-VP splits.")
        rows, rgb, author = {}, {}, {}
        for split, ids in splits.items():
            print(f"Loading {len(ids)} NYU-VP {split} frames...", flush=True)
            rows[split], rgb[split], author[split] = [], [], []
            for index in ids:
                image = nyu_bgr_frame(mat["images"], index)
                digest = sha256(image.tobytes()).hexdigest()
                if digest in excluded_pixels:
                    raise ValueError(f"NYUv2 frame {index} matches a historical project photo.")
                vp = _matrix_text(read, f"{prefix}vps_{index:04d}.csv", (1, 2))
                lines = _matrix_text(read, f"{prefix}lsd_lines_{index:04d}.csv", (6, 7, 9, 10))
                if not len(vp) or not len(lines) or not np.isfinite(vp).all() or not np.isfinite(lines).all():
                    raise ValueError(f"Missing/non-finite NYU-VP observations at index {index}.")
                points = np.column_stack((vp, np.ones(len(vp)))) @ _NORMALIZE_NYU.T
                fields = (index, scenes[index], kinds[index])
                rgb[split].append(Frame(*fields, _project_lsd(image, nyu_border=True), points, _NYU_CAMERA_INVERSE))
                author[split].append(Frame(*fields, _filter_observed_segments(lines.reshape(-1, 2, 2)),
                                           points, _NYU_CAMERA_INVERSE))
                rows[split].append({"id": index, "scene": scenes[index], "scene_type": kinds[index],
                                    "raw_rgb_name": raw_names[index], "bgr_sha256": digest})
        all_hashes = [row["bgr_sha256"] for group in rows.values() for row in group]
        if len(set(all_hashes)) != len(all_hashes):
            raise ValueError("Duplicate decoded RGB data in the selected NYUv2 split.")
        return rows, rgb, author, csv_hashes


def _matching_scores(groups, targets, inverse_camera):
    proposals = _rays([group.point for group in groups], inverse_camera)
    return {
        str(tolerance): matched_angles(proposals, targets, tolerance).tolist()
        for tolerance in _ANGLES
    }


def evaluate(frames, models):
    cases = []
    for frame in frames:
        counts = {"id": frame.id, "scene": frame.room, "category": frame.category,
                  "lines": len(frame.segments), "truth": len(frame.truth), "methods": {}}
        targets = _rays(frame.truth, frame.inverse_camera)
        data = _line_data(frame.segments) if len(frame.segments) >= _MIN_LINES else None
        geo = _direction_groups(frame.segments, data, max_groups=_BUDGET) if data is not None else []
        proposals = {"geometry": geo}
        for label, model in models.items():
            learned = model.propose(frame.segments, data, max_groups=_LEARNED_BUDGET) if data is not None else []
            proposals[label] = geo[:_BUDGET - _LEARNED_BUDGET] + learned
        for method, groups in proposals.items():
            counts["methods"][method] = {
                "proposals": len(groups), "error_degrees": _matching_scores(groups, targets, frame.inverse_camera),
            }
        cases.append(counts)

    def summarize(subset):
        rooms = {row["scene"] for row in subset}
        truth_count = sum(row["truth"] for row in subset)
        summary = {"frames": len(subset), "rooms": len(rooms), "annotated_vps": truth_count, "methods": {}}
        for method in ("geometry", *models):
            result = {"proposals": sum(row["methods"][method]["proposals"] for row in subset)}
            for tolerance in map(str, _ANGLES):
                by_room = defaultdict(list)
                for row in subset:
                    scores = row["methods"][method]["error_degrees"][tolerance]
                    by_room[row["scene"]].append((len(scores), row["truth"]))
                matched, complete = 0, 0
                macro = []
                errors = []
                for views in by_room.values():
                    room_matched = sum(count for count, _ in views)
                    matched += room_matched
                    complete += sum(count == truth for count, truth in views)
                    macro.append(room_matched / sum(truth for _, truth in views))
                for row in subset:
                    errors.extend(row["methods"][method]["error_degrees"][tolerance])
                result[tolerance] = {"matched": matched, "recall": matched / truth_count if truth_count else None,
                                     "room_macro_recall": float(np.mean(macro)) if macro else None,
                                     "complete_frames": complete,
                                     "median_error_degrees": float(np.median(errors)) if errors else None}
            summary["methods"][method] = result
        return summary

    totals = summarize(cases)
    categories = {row["category"] for row in cases}
    return {**totals, "by_category": {
        category: summarize([row for row in cases if row["category"] == category])
        for category in sorted(categories)
    }, "cases": cases}


def _validation_retrieval(model, frames):
    scores = defaultdict(list)
    for frame in frames:
        if len(frame.segments) >= _MIN_LINES:
            data = _line_data(frame.segments)
            proposals = model.propose(frame.segments, data, max_groups=_LEARNED_BUDGET)
        else:
            proposals = []
        targets = _rays(frame.truth, frame.inverse_camera)
        matched = _matching_scores(proposals, targets, frame.inverse_camera)
        scores[frame.room].append((len(matched["5"]), len(matched["2"]), len(frame.truth)))
    totals = np.stack([np.sum(rows, axis=0) for rows in scores.values()])
    return dict(zip(("room_macro_recall_5", "room_macro_recall_2"),
                    np.mean(totals[:, :2] / totals[:, 2:], axis=0).tolist()))


def train_ranker(parent_checkpoint, frames, output, seed, epochs):
    torch.manual_seed(seed)
    source = load_direction_model(parent_checkpoint)
    observations = [(frame.id, frame.segments, frame.truth) for frame in frames["train"]]
    features, labels = _nyu_ranker_dataset(source, observations)
    head = _ranker(features.shape[1], outputs=1)
    adapted = DirectionModel(source.network, "cpu", source.ranker, head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    positive_weight = ((len(labels) - labels.sum()) / labels.sum()).sqrt()
    tracked_epochs = {1, epochs, *range(5, epochs, 5)}
    best, history = None, []
    for epoch in range(1, epochs + 1):
        head.train()
        for indices in torch.randperm(len(features)).split(128):
            logits = head(features[indices])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[indices], pos_weight=positive_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch not in tracked_epochs:
            continue
        head.eval()
        validation = _validation_retrieval(adapted, frames["validation"])
        history.append({"epoch": epoch, **validation})
        print(f"Validation epoch {epoch}: {validation}", flush=True)
        score = validation["room_macro_recall_5"], validation["room_macro_recall_2"]
        if best is None or score > best[0]:
            best = score, epoch, {name: value.detach().clone() for name, value in head.state_dict().items()}
    _, epoch, state = best
    contents = torch.load(parent_checkpoint, map_location="cpu", weights_only=True)
    checkpoint = output / "direction_model.pt"
    torch.save({**contents, "observation_ranker_feature_count": features.shape[1],
                "observation_ranker_state_dict": state}, checkpoint)
    return checkpoint, {
        "training_candidates": len(features), "training_positive_candidates": int(labels.sum()),
        "best_epoch": epoch, "history": history, "checkpoint_sha256": _sha(checkpoint),
    }


def load_york(path, excluded_pixels, domains=None):
    with _source_files(path) as (names, read):
        files = {}
        for name in names:
            filename = Path(name).name
            if filename.startswith("._"):
                continue
            if filename in files and (filename.startswith("P") or filename == "cameraParameters.mat"):
                raise ValueError(f"Duplicate York benchmark name {filename}.")
            files[filename] = name
        images = sorted(name for name in files if name.startswith("P") and name.lower().endswith(".jpg"))
        if len(images) != 102:
            raise ValueError("York archive must contain 102 benchmark JPEGs.")
        if domains is not None and (
            set(domains) != {Path(name).stem for name in images}
            or set(domains.values()) != {"indoor", "outdoor"}
        ):
            raise ValueError("York domain labels must cover each benchmark image and use indoor/outdoor.")
        hashes = {}

        def verified(filename):
            name = files[filename]
            content = read(name)
            hashes[name] = sha256(content).hexdigest()
            return content

        camera = loadmat(io.BytesIO(verified("cameraParameters.mat")))
        f = float(camera["focal"].item() / camera["pixelSize"].item())
        # York documents the top-left principal point with one-based pixel coordinates.
        x, y = np.asarray(camera["pp"], dtype=float).ravel() - 1
        calibration = np.array(((f, 0., x), (0., f, y), (0., 0., 1.)))
        normalized = _NORMALIZE_NYU @ calibration
        inverse = np.linalg.inv(normalized)
        frames = []
        for name in images:
            ident = Path(name).stem
            image = cv2.imdecode(np.frombuffer(verified(name), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (480, 640, 3):
                raise ValueError(f"Unexpected York image geometry for {name}.")
            if sha256(image.tobytes()).hexdigest() in excluded_pixels:
                raise ValueError(f"York image {name} matches a historical acceptance photo.")
            filename = ident + "GroundTruthVP_Orthogonal_CamParams.mat"
            data = loadmat(io.BytesIO(verified(filename)))
            truth = np.asarray(data["vp_orthogonal"], dtype=float).T
            if truth.shape != (3, 3) or not np.isfinite(truth).all():
                raise ValueError(f"Invalid York VP annotations for {name}.")
            truth[:, 1] *= -1
            frames.append(Frame(ident, ident, domains[ident] if domains else "all",
                                _project_lsd(image), truth @ normalized.T, inverse))
        return frames, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nyu-vp", type=Path, help="Pinned NYU-VP source ZIP or its extracted directory")
    parser.add_argument("--nyu-mat", type=Path, help="Original labeled NYUv2 MATLAB 7.3")
    parser.add_argument("--york", type=Path, help="York Urban Database ZIP or extracted directory for external test")
    parser.add_argument("--york-domains", type=Path, help="Optional audited indoor/outdoor labels by York image ID")
    parser.add_argument("--synthetic", type=Path, required=True, help="Frozen synthetic hypothesis checkpoint")
    parser.add_argument("--pilot", type=Path, required=True, help="Prior small NYU-VP adaptation checkpoint")
    parser.add_argument("--pilot-manifest", type=Path, required=True, help="Prior official source manifest")
    parser.add_argument("--exclude-historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=14347)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-frames-per-room", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Evaluate existing pilot CSV test data without training")
    args = parser.parse_args()
    if not args.smoke and any(value is None for value in (args.nyu_vp, args.nyu_mat, args.york)):
        parser.error("Full run requires --nyu-vp, --nyu-mat, and --york.")
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be empty to preserve earlier checkpoints and reports.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    started = time.perf_counter()
    models = {"synthetic_hybrid": load_direction_model(args.synthetic),
              "pilot_hybrid": load_direction_model(args.pilot)}
    provenance = {
        label: {"path": str(path), "sha256": _sha(path)}
        for label, path in {
            "synthetic_checkpoint": args.synthetic, "pilot_checkpoint": args.pilot,
            "pilot_manifest": args.pilot_manifest, "historical_photo_manifest": args.exclude_historical,
        }.items()
    }
    settings = {"proposal_budget": _BUDGET, "hybrid_geometric_slots": _BUDGET - _LEARNED_BUDGET,
                "hybrid_learned_slots": _LEARNED_BUDGET, "tolerances_degrees": list(_ANGLES),
                "provenance": provenance, "seed": args.seed, "torch_version": torch.__version__,
                "opencv_version": cv2.__version__, "numpy_version": np.__version__,
                "nyu_project_lsd_valid_sensor_bounds_xyxy": [7, 6, 631, 473],
                "nyu_vp_coordinate_basis": "full image after restoring crop offset"}
    datasets = {}
    if args.smoke:
        source = _nyuvp_records(args.pilot_manifest, args.exclude_historical)
        datasets["pilot_author_lsd"] = [
            Frame(index, str(index), "pilot", segments, truth, _NYU_CAMERA_INVERSE)
            for index, segments, truth in source["test"]
        ]
    else:
        paths = {"nyuvp": args.nyu_vp, "nyuv2": args.nyu_mat, "york": args.york}
        if args.york_domains:
            paths["york_domains"] = args.york_domains
        for label, path in paths.items():
            provenance[label] = {"path": str(path), "format": "directory" if path.is_dir() else "file"}
            if path.is_file():
                provenance[label]["sha256"] = _sha(path)
        excluded_pixels = _historical_pixels(args.exclude_historical)
        pilot_rows = json.loads(args.pilot_manifest.read_text(encoding="utf-8"))["cases"]
        pilot_ids = {row["id"] for row in pilot_rows}
        domains = json.loads(args.york_domains.read_text(encoding="utf-8"))["domains"] if args.york_domains else None
        rows, rgb, author, nyu_hashes = load_nyu(args.nyu_vp, args.nyu_mat, pilot_ids, excluded_pixels,
                                                 args.max_frames_per_room, args.seed)
        for row in pilot_rows:
            for record in row.get("files", {}).values():
                if nyu_hashes[f"{_NYU_DIRECTORY}/data/{record['file']}"] != record["sha256"]:
                    raise ValueError("Extracted annotations differ from the independently retrieved pinned pilot.")
        york, york_hashes = load_york(args.york, excluded_pixels, domains)
        source_hashes = args.output / "dataset_file_hashes.json"
        _write_json(source_hashes, {"nyuvp": nyu_hashes, "york": york_hashes})
        settings["dataset_file_hashes_sha256"] = _sha(source_hashes)
        manifest = args.output / "split_manifest.json"
        _write_json(manifest, {**settings, "nyu_vp_revision": _REVISION,
                              "max_frames_per_room": args.max_frames_per_room,
                              "excluded_historical_rgb_images": len(excluded_pixels),
                              "nyu_previous_pilot_indices": sorted(pilot_ids), "nyu": rows,
                              "york_test": {frame.id: frame.category for frame in york}})
        settings["split_manifest_sha256"] = _sha(manifest)
        settings["splits"] = {name: {"frames": len(group), "rooms": len({row["scene"] for row in group})}
                              for name, group in rows.items()}
        checkpoint, settings["training"] = train_ranker(args.synthetic, rgb, args.output, args.seed, args.epochs)
        models["scaled_hybrid"] = load_direction_model(checkpoint)
        datasets = {"nyu_rgb_lsd": rgb["test"], "nyu_author_lsd": author["test"], "york_rgb_lsd": york}
    for name, frames in datasets.items():
        print(f"Evaluating {name}: {len(frames)} frames", flush=True)
        report = evaluate(frames, models)
        _write_json(args.output / f"{name}.json", {**settings, **report})
        print(json.dumps(report["methods"], allow_nan=False), flush=True)
    _write_json(args.output / "run.json", {**settings, "evaluations": list(datasets),
                                          "wall_seconds": time.perf_counter() - started})


if __name__ == "__main__":
    main()
