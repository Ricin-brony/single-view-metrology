"""Train a small line-set classifier and propose measured vanishing directions."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import re
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn

from src.markerless_directions import (
    _MIN_LINES,
    _SIN_TOLERANCE,
    _direction_groups,
    _extract_lines,
    _fit_direction,
    _line_data,
    _residuals,
)


_WIDTH, _HEIGHT = 640, 480
_CENTER = np.array((_WIDTH / 2, _HEIGHT / 2))
_CLASSES = ("upright", "horizontal", "clutter")
_FEATURES = 7
_FORMAT = 1
_NYU_SPLITS = {"train": range(0, 1000), "validation": range(1000, 1224), "test": range(1224, 1449)}
_NYU_SOURCE = "https://github.com/fkluger/nyu_vp"
_NYU_RAW = "https://raw.githubusercontent.com/fkluger/nyu_vp"
_NYU_CAMERA = np.array(((518.857901, 0, 325.582449), (0, 519.469611, 253.736166), (0, 0, 1)))
_NORMALIZE_NYU = np.array(((1 / 640, 0, -0.5), (0, 1 / 640, -0.375), (0, 0, 1)))
_NYU_CAMERA_INVERSE = np.linalg.inv(_NORMALIZE_NYU @ _NYU_CAMERA)


@dataclass
class Scene:
    segments: np.ndarray
    labels: np.ndarray
    points: np.ndarray
    focal: float
    pitch: float


def _camera(yaw, pitch, roll):
    sy, sp, sr = np.sin(np.radians((yaw, pitch, roll)))
    cy, cp, cr = np.cos(np.radians((yaw, pitch, roll)))
    orient_y = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    orient_x = np.array(((1, 0, 0), (0, cp, -sp), (0, sp, cp)))
    orient_z = np.array(((cr, -sr, 0), (sr, cr, 0), (0, 0, 1)))
    return orient_z @ orient_x @ orient_y


def _anchors(rng, split, count):
    if split == "training":
        points = rng.uniform((45, 42), (595, 438), size=(count, 2))
        if rng.random() < 0.50:
            points = np.round(points / (104, 90)) * (104, 90) + rng.normal(0, 18, (count, 2))
    elif split == "validation":
        centers = np.array(((165, 140), (410, 275), (485, 115), (225, 370)))
        points = centers[rng.integers(len(centers), size=count)] + rng.normal(0, (54, 43), (count, 2))
    elif split in ("test", "challenge", "ranker"):
        points = rng.uniform((45, 42), (595, 438), size=(count, 2))
        points[:, 1] = rng.choice((103, 225, 357), size=count) + rng.normal(0, 23, count)
        points[::3, 0] = rng.choice((145, 322, 480), size=len(points[::3])) + rng.normal(0, 20, len(points[::3]))
    else:
        raise ValueError(f"Unknown synthetic split {split!r}")
    return np.clip(points, (35, 34), (605, 446))


def _semantic_labels(measured, drawn, labels):
    """Match LSD segments to directly rendered edges with endpoint and angle checks."""
    if not len(measured):
        return np.empty(0, dtype=np.int64)
    equations, _, units, lengths = _line_data(drawn)
    unit_measured = _line_data(measured)[2]
    offsets = measured[:, :, None, :] - drawn[None, None, :, 0]
    projected = np.sum(offsets * units[None, None, :, :], axis=-1)
    distance = np.max(np.abs(measured @ equations[:, :2].T + equations[:, 2]), axis=1)
    overlap = np.minimum(projected.max(axis=1), lengths) - np.maximum(projected.min(axis=1), 0)
    extent = np.ptp(projected, axis=1)
    agreement = np.abs(unit_measured @ units.T)
    eligible = (distance <= 3.4) & (agreement >= np.cos(np.deg2rad(4))) & (overlap >= 0.75 * extent)
    cost = np.where(eligible, distance + 14 * (1 - agreement), np.inf)
    match = np.argmin(cost, axis=1)
    return np.where(eligible.any(axis=1), labels[match], 2)


def generate_scene(seed, split):
    """Draw independent projected parallel segments and extract them with the photo path."""
    rng = np.random.default_rng(seed)
    high_pitch = rng.random() < (0.50 if split == "test" else 0.36)
    pitch = rng.uniform(42, 66) if high_pitch else rng.uniform(-15, 41)
    yaw, roll = rng.uniform(-47, 47), rng.uniform(-26, 26)
    cam = _camera(yaw, pitch, roll)
    focal = float(rng.uniform(0.54, 0.94))
    gray = np.clip(rng.normal(rng.uniform(35, 140), 2.5, (_HEIGHT, _WIDTH)), 0, 255).astype(np.uint8)
    drawn, labels = [], []

    def draw(coords, label):
        ends = np.rint(coords).astype(int)
        visible, first, last = cv2.clipLine((0, 0, _WIDTH, _HEIGHT), tuple(ends[0]), tuple(ends[1]))
        if not visible or np.linalg.norm(np.subtract(first, last)) < 11:
            return
        shade = int(rng.uniform(160, 246))
        cv2.line(gray, first, last, shade, int(rng.choice((1, 1, 2))), cv2.LINE_AA)
        drawn.append((first, last))
        labels.append(label)

    def project(anchor, direction, label):
        ray = 5.2 * np.r_[(anchor - _CENTER) / (_WIDTH * focal), 1.0]
        half = rng.uniform(0.38, 1.12)
        points = ray + np.array((-half, half))[:, None] * direction
        draw(_WIDTH * focal * points[:, :2] / points[:, 2:3] + _CENTER, label)

    for axis in (0, 2, 1):
        count = int(rng.integers(4, 7)) if split in ("challenge", "ranker") and axis == 2 else int(rng.integers(7, 15))
        for anchor in _anchors(rng, split, count):
            project(anchor, cam[:, axis], 0 if axis == 1 else 1)
    for anchor in _anchors(rng, split, int(rng.integers(10, 25))):
        angle = rng.uniform(0, np.pi)
        if rng.random() < 0.38:
            angle = np.pi / 2 + rng.normal(0, 0.35)
        radius = rng.uniform(14, 91)
        vector = radius * np.array((np.cos(angle), np.sin(angle)))
        draw(np.array((anchor - vector, anchor + vector)), 2)
    if split in ("challenge", "ranker"):
        # Slanted braces and angled surfaces create coherent clutter groups.
        # The smaller true depth family competes with these denser groups.
        for _ in range(5):
            direction = rng.uniform(-1, 1, 3)
            direction = cam @ (direction / np.linalg.norm(direction))
            for anchor in _anchors(rng, split, int(rng.integers(4, 9))):
                project(anchor, direction, 2)

    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    pixels = _extract_lines(image, (), (), _WIDTH, {}).reshape(-1, 2, 2)
    labels = _semantic_labels(pixels, np.asarray(drawn, dtype=float), np.asarray(labels, dtype=np.int64))
    points = cam[:, (0, 2, 1)].T * (focal, focal, 1)
    points /= np.linalg.norm(points, axis=1)[:, None]
    return Scene((pixels - _CENTER) / _WIDTH, labels, points, focal, float(pitch))


def _features(data):
    _, center, direction, length = data
    u, v = direction.T
    x, y = center.T
    # Undirected orientations are represented without a segment-order discontinuity.
    crossing_x = np.divide(x * v - y * u, v, out=np.zeros_like(x), where=np.abs(v) > 0.06)
    crossing_y = np.divide(y * u - x * v, u, out=np.zeros_like(y), where=np.abs(u) > 0.06)
    return np.column_stack((x, y, u * u - v * v, 2 * u * v, length,
                            np.clip(crossing_x, -3, 3), np.clip(crossing_y, -3, 3))).astype(np.float32)


class DirectionNetwork(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(_FEATURES, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.predict = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU(), nn.Linear(width, len(_CLASSES)))

    def forward(self, features, valid):
        lines = self.encode(features)
        keep = valid[..., None]
        average = (lines * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1)
        maximum = lines.masked_fill(~keep, 0).amax(1, keepdim=True)
        context = torch.cat((average, maximum), dim=-1).expand(-1, lines.shape[1], -1)
        return self.predict(torch.cat((lines, context), dim=-1))


def _proposal_arrays(data):
    equations, midpoints, units, lengths = data
    first, second = np.triu_indices(len(equations), k=1)
    pairs = np.cross(equations[first], equations[second])
    norm = np.linalg.norm(pairs, axis=1)
    hypotheses = np.vstack((pairs[norm > 1e-8] / norm[norm > 1e-8, None],
                            np.column_stack((units, np.zeros(len(units))))))
    sine = _residuals(hypotheses, equations, midpoints, lengths)
    inliers = sine <= _SIN_TOLERANCE
    keep = inliers.sum(axis=0) >= _MIN_LINES
    return hypotheses[keep], inliers[:, keep], sine[:, keep]


def _proposal_features(data, probabilities, hypotheses, inliers, sine):
    _, centers, units, lengths = data
    count = inliers.sum(axis=0)
    stats = np.column_stack((centers, centers ** 2, np.abs(units[:, 1]), lengths, probabilities))
    means = (inliers.T @ stats) / count[:, None]
    residual = np.sum(np.where(inliers, sine, 0), axis=0) / count
    x, y, w = hypotheses.T
    return np.column_stack((np.abs(hypotheses), x * y, x * w, y * w, np.log1p(count),
                            count / len(centers), means, residual / _SIN_TOLERANCE)).astype(np.float32)


def _ranker(features, outputs=3):
    return nn.Sequential(nn.Linear(features, 40), nn.ReLU(), nn.Linear(40, 24), nn.ReLU(), nn.Linear(24, outputs))


class DirectionModel:
    def __init__(self, network, device, ranker=None, observation_ranker=None):
        self.network = network.to(device).eval()
        self.ranker = ranker.to(device).eval() if ranker is not None else None
        self.observation_ranker = observation_ranker.to(device).eval() if observation_ranker is not None else None
        self.device = torch.device(device)

    def probabilities(self, data):
        features = torch.from_numpy(_features(data)).to(self.device)[None]
        valid = torch.ones(features.shape[:2], dtype=torch.bool, device=self.device)
        with torch.inference_mode():
            return self.network(features, valid)[0].softmax(-1).cpu().numpy()

    def propose(self, segments, data, *, max_groups=12):
        """Return independently fitted line proposals from existing normalized LSD segments."""
        return [group for _, group in self.propose_labeled(segments, data, max_groups=max_groups)]

    def propose_labeled(self, segments, data, *, max_groups=12):
        """Expose each proposal's learned upright or horizontal preference."""
        if len(segments) < _MIN_LINES or max_groups < 1:
            return []
        _, _, _, lengths = data
        hypotheses, inliers, sine = _proposal_arrays(data)
        confidence = self.probabilities(data)
        proposal_confidence = observation_confidence = None
        if (self.ranker is not None or self.observation_ranker is not None) and len(hypotheses):
            features = torch.from_numpy(_proposal_features(data, confidence, hypotheses, inliers, sine)).to(self.device)
            with torch.inference_mode():
                if self.ranker is not None:
                    proposal_confidence = self.ranker(features).softmax(-1).cpu().numpy()
                if self.observation_ranker is not None:
                    observation_confidence = self.observation_ranker(features)[:, 0].sigmoid().cpu().numpy()
        groups, seen = [], set()
        for label, quota in ((0, (max_groups + 1) // 2), (1, max_groups // 2)):
            weights = confidence[:, label] ** 2 * (1 + np.minimum(lengths, 0.25))
            strength = inliers.T @ weights if proposal_confidence is None else proposal_confidence[:, label]
            if observation_confidence is not None:
                strength = strength * (0.25 + 0.75 * observation_confidence)
            class_groups = []
            for rank in np.argsort(-strength, kind="stable"):
                if len(class_groups) >= quota:
                    break
                indices = np.flatnonzero(inliers[:, rank])
                if any(len(np.intersect1d(indices, group.indices)) >= 0.75 * min(len(indices), len(group.indices))
                       for group in class_groups):
                    continue
                proposal = _fit_direction(segments, data, indices)
                if proposal is None or tuple(proposal.indices) in seen:
                    continue
                if proposal_confidence is not None and any(
                    abs(proposal.point @ other.point) >= np.cos(np.deg2rad(4)) for other in class_groups
                ):
                    continue
                class_groups.append(proposal)
                seen.add(tuple(proposal.indices))
            groups.extend((_CLASSES[label], group) for group in class_groups)
        return groups


def load_direction_model(checkpoint, device="cpu"):
    """Load the learned proposal scorer from a local checkpoint."""
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if model["format"] != _FORMAT:
        raise ValueError("Unsupported learned scene direction checkpoint format")
    network = DirectionNetwork(model["width"])
    network.load_state_dict(model["state_dict"])
    ranker = None
    if "ranker_state_dict" in model:
        ranker = _ranker(model["ranker_feature_count"])
        ranker.load_state_dict(model["ranker_state_dict"])
    observed = None
    if "observation_ranker_state_dict" in model:
        observed = _ranker(model["observation_ranker_feature_count"], outputs=1)
        observed.load_state_dict(model["observation_ranker_state_dict"])
    return DirectionModel(network, device, ranker, observed)


def _batch(scenes):
    maximum = max(len(scene.labels) for scene in scenes)
    features = np.zeros((len(scenes), maximum, _FEATURES), dtype=np.float32)
    labels = np.full((len(scenes), maximum), -100, dtype=np.int64)
    for index, scene in enumerate(scenes):
        count = len(scene.labels)
        features[index, :count] = _features(_line_data(scene.segments))
        labels[index, :count] = scene.labels
    return torch.from_numpy(features), torch.from_numpy(labels)


def _classification(network, batch):
    features, labels = batch
    with torch.inference_mode():
        predicted = network(features, labels != -100).argmax(-1)
    confusion = np.zeros((len(_CLASSES), len(_CLASSES)), dtype=int)
    keep = labels != -100
    np.add.at(confusion, (labels[keep].numpy(), predicted[keep].numpy()), 1)
    correct = np.diag(confusion)
    recall = correct / np.maximum(confusion.sum(axis=1), 1)
    precision = correct / np.maximum(confusion.sum(axis=0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-10)
    return {
        "accuracy": float(correct.sum() / confusion.sum()),
        "macro_f1": float(f1.mean()),
        "recall_by_class": dict(zip(_CLASSES, recall.tolist(), strict=True)),
        "confusion_matrix_actual_by_predicted": confusion.tolist(),
    }


def _proposal_report(model, scenes):
    counts = {name: np.zeros(3, dtype=int) for name in (
        "baseline", "baseline_same_budget", "baseline_expanded", "learned", "union",
    )}
    complete = dict.fromkeys(counts, 0)
    observed = sum(abs(scene.pitch) >= 42 for scene in scenes)
    available = np.zeros(3, dtype=int)
    cos_tolerance = np.cos(np.deg2rad(5))
    for scene in scenes:
        data = _line_data(scene.segments)
        equations, midpoints, _, lengths = data
        compatible = _residuals(scene.points, equations, midpoints, lengths) <= _SIN_TOLERANCE
        compatible[:, :2] &= (scene.labels == 1)[:, None]
        compatible[:, 2] &= scene.labels == 0
        available += compatible.sum(axis=0) >= _MIN_LINES
        expanded = _direction_groups(scene.segments, data, max_groups=48)
        baseline = expanded[:16]
        learned = model.propose(scene.segments, data)
        choices = {
            "baseline": baseline, "baseline_same_budget": expanded[:28], "baseline_expanded": expanded,
            "learned": learned, "union": baseline + learned,
        }
        for name, proposals in choices.items():
            if not proposals:
                continue
            intrinsic_inverse = np.array((1 / scene.focal, 1 / scene.focal, 1))
            rays = np.array([group.point for group in proposals]) * intrinsic_inverse
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            targets = scene.points * intrinsic_inverse
            targets /= np.linalg.norm(targets, axis=1)[:, None]
            matches = np.max(np.abs(rays @ targets.T), axis=0) >= cos_tolerance
            counts[name] += matches
            complete[name] += int(matches.all())
    return {"scenes": len(scenes), "high_pitch_scenes": observed, "angle_tolerance_deg": 5,
            "proposal_budgets": {"baseline": 16, "baseline_same_budget": 28, "baseline_expanded": 48, "learned": 12,
                                 "union": 28},
            "observed_axes_with_at_least_three_labelled_lines_h1_h2_v": available.tolist(),
            "matched_scenes_by_axis_h1_h2_v": {name: value.tolist() for name, value in counts.items()},
            "scenes_with_all_three_axis_proposals": complete}


def _filter_observed_segments(lines):
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    ordered = lines[np.argsort(-lengths, kind="stable")]
    kept = []
    for segment in ordered:
        delta = segment[1] - segment[0]
        length = np.linalg.norm(delta)
        if length < 0.027 * _WIDTH:
            break
        normal = np.array((-delta[1], delta[0])) / length
        if kept:
            previous = np.asarray(kept)
            offsets = previous - segment[0]
            directions = previous[:, 1] - previous[:, 0]
            parallel = np.abs(directions @ normal) <= 0.025 * np.linalg.norm(directions, axis=1)
            duplicate = np.max(np.abs(offsets @ normal), axis=1) <= 2.5
            if np.any(parallel & duplicate):
                continue
        kept.append(segment)
        if len(kept) == 96:
            break
    return (np.asarray(kept).reshape(-1, 2, 2) - _CENTER) / _WIDTH


def _nyuvp_records(manifest, exclusions):
    """Read only pinned NYU-VP CSV groups and enforce original official split indices."""
    dataset = json.loads(manifest.read_bytes())
    if dataset["dataset"] != "NYU-VP" or dataset["source"] != _NYU_SOURCE:
        raise ValueError("Expected the authors' original NYU-VP annotation source.")
    revision = dataset["commit"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a pinned source commit for the NYU-VP CSVs.")
    excluded = {row["sha256"] for row in json.loads(exclusions.read_bytes())["cases"]}
    if len(excluded) != 35 or any(not re.fullmatch("[0-9a-f]{64}", value) for value in excluded):
        raise ValueError("The exact 35 historical photo exclusions are required.")
    observed, seen = {name: [] for name in _NYU_SPLITS}, set()
    for row in dataset["cases"]:
        index, split = row["id"], row["split"]
        if split not in _NYU_SPLITS or index not in _NYU_SPLITS[split] or index in seen:
            raise ValueError(f"Wrong official split or duplicate NYU-VP index {index}.")
        seen.add(index)
        if "failure" in row:
            continue
        sources = {}
        for prefix in ("vps", "lsd_lines", "labelled_lines"):
            name = f"{prefix}_{index:04d}.csv"
            file_record = row["files"][prefix]
            if file_record["file"] != name or file_record["source"] != f"{_NYU_RAW}/{revision}/data/{name}":
                raise ValueError(f"Unexpected source for NYU-VP sample {index}.")
            content = (manifest.parent / name).read_bytes()
            digest = sha256(content).hexdigest()
            if digest != file_record["sha256"] or digest in excluded or len(content) != file_record["bytes"]:
                raise ValueError(f"Wrong hash or byte count for {name}.")
            sources[prefix] = content
        points = np.loadtxt(io.BytesIO(sources["vps"]), usecols=(1, 2), skiprows=1, ndmin=2)
        lines = np.loadtxt(io.BytesIO(sources["lsd_lines"]), usecols=(6, 7, 9, 10), skiprows=1, ndmin=2)
        if not len(points) or not len(lines) or not np.isfinite(points).all() or not np.isfinite(lines).all():
            raise ValueError(f"Empty or non-finite line geometry in NYU-VP {index}.")
        points = (_NORMALIZE_NYU @ np.column_stack((points, np.ones(len(points)))).T).T
        observed[split].append((index, _filter_observed_segments(lines.reshape(-1, 2, 2)), points))
    return observed


def _nyu_rays(points):
    vectors = points @ _NYU_CAMERA_INVERSE.T
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _nyu_proposal_report(model, scenes):
    summary = {}
    cases = []
    minimum = np.cos(np.deg2rad(5))
    for index, segments, points in scenes:
        data = _line_data(segments) if len(segments) else None
        geometric = _direction_groups(segments, data, max_groups=48) if len(segments) >= _MIN_LINES else []
        learned = model.propose(segments, data) if len(segments) else []
        methods = {"geometric16": geometric[:16], "geometric28": geometric[:28], "geometric48": geometric,
                   "learned12": learned, "combined28": geometric[:16] + learned}
        targets = _nyu_rays(points)
        scene = {"id": index, "lsd_lines": len(segments), "annotated_vps": len(points), "methods": {}}
        for name, proposals in methods.items():
            found = 0
            if proposals:
                rays = _nyu_rays(np.array([proposal.point for proposal in proposals]))
                found = int(np.count_nonzero(np.max(np.abs(rays @ targets.T), axis=0) >= minimum))
            scene["methods"][name] = {"proposals": len(proposals), "matched_vps": found}
            counts = summary.setdefault(name, {"proposals": 0, "matched_vps": 0, "scenes_all_annotated_vps": 0})
            counts["proposals"] += len(proposals)
            counts["matched_vps"] += found
            counts["scenes_all_annotated_vps"] += int(found == len(points))
        cases.append(scene)
    return {"scenes": len(scenes), "annotated_vps": sum(row["annotated_vps"] for row in cases),
            "angular_tolerance_degrees": 5, "methods": summary, "cases": cases}


def evaluate_nyuvp(checkpoint, output, manifest, exclusions):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    observations = _nyuvp_records(manifest, exclusions)
    if not observations["test"]:
        raise ValueError("No completed official test observations are available.")
    report = {
        "source": _NYU_SOURCE, "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "scope": "Frozen model on official test LSD and human-derived VP labels. No RGB or local benchmark input.",
        "available_cases_per_official_split": {name: len(items) for name, items in observations.items()},
        **_nyu_proposal_report(load_direction_model(checkpoint), observations["test"]),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "nyuvp_frozen_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps({name: value for name, value in report.items() if name != "cases"}, indent=2))


def _nyu_ranker_dataset(model, observations):
    all_features, all_labels = [], []
    minimum = np.cos(np.deg2rad(5))
    for index, segments, points in observations:
        if len(segments) < _MIN_LINES:
            continue
        data = _line_data(segments)
        hypotheses, inliers, sine = _proposal_arrays(data)
        if not len(hypotheses):
            continue
        features = _proposal_features(data, model.probabilities(data), hypotheses, inliers, sine)
        labels = np.max(np.abs(_nyu_rays(hypotheses) @ _nyu_rays(points).T), axis=1) >= minimum
        rng = np.random.default_rng(14731 + index)
        classes = (np.flatnonzero(labels), np.flatnonzero(~labels))
        selection = np.concatenate([rng.choice(rows, min(len(rows), 220), replace=False) for rows in classes])
        all_features.append(features[selection])
        all_labels.append(labels[selection])
    if not all_features or len(np.unique(np.concatenate(all_labels))) != 2:
        raise ValueError("NYU-VP split has insufficient confirmed and unmatched proposals.")
    return torch.from_numpy(np.concatenate(all_features)), torch.from_numpy(np.concatenate(all_labels)).float()


def train_nyuvp_ranker(checkpoint, output, manifest, exclusions, seed, epochs):
    """Train a generic proposal-confidence head from official real annotated VPs."""
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model_path = output / "direction_model.pt"
    if model_path.resolve() == checkpoint.resolve():
        raise ValueError("Choose a fresh output directory to preserve the frozen checkpoint.")
    data = _nyuvp_records(manifest, exclusions)
    pretrained = load_direction_model(checkpoint)
    features, labels = _nyu_ranker_dataset(pretrained, data["train"])
    validation, expected = _nyu_ranker_dataset(pretrained, data["validation"])
    ranker = _ranker(features.shape[1], outputs=1)
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=0.001)
    positive_weight = ((len(labels) - labels.sum()) / labels.sum()).sqrt()
    best = None
    started = time.perf_counter()
    for epoch in range(epochs):
        ranker.train()
        for indices in torch.randperm(len(features)).split(128):
            logits = ranker(features[indices])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[indices], pos_weight=positive_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        ranker.eval()
        with torch.inference_mode():
            binary = ranker(validation)[:, 0] >= 0
        recall = float((binary[expected == 1]).float().mean())
        specificity = float((~binary[expected == 0]).float().mean())
        balanced = 0.5 * (recall + specificity)
        if best is None or balanced > best[0]:
            best = balanced, epoch + 1, {name: value.detach().clone() for name, value in ranker.state_dict().items()}
    balanced, epoch, state = best
    output.mkdir(parents=True, exist_ok=True)
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.save({**source, "observation_ranker_feature_count": features.shape[1],
                "observation_ranker_state_dict": state}, model_path)
    adapted = load_direction_model(model_path)
    report = {
        "source": _NYU_SOURCE, "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
        "parent_checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "scope": "Only the NYU-VP training subset updates weights. Official validation selects the epoch, "
                 "and official test is read for retrieval evaluation. The generic head does not infer upright semantics.",
        "split_ids": {name: [index for index, _, _ in rows] for name, rows in data.items()},
        "training_candidates": len(features), "validation_candidates": len(validation),
        "validation_balanced_accuracy": balanced, "best_epoch": epoch,
        "frozen_test": _nyu_proposal_report(pretrained, data["test"]),
        "adapted_test": _nyu_proposal_report(adapted, data["test"]),
        "wall_seconds": time.perf_counter() - started,
    }
    (output / "nyuvp_finetune_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    for variant in ("frozen_test", "adapted_test"):
        print(variant, json.dumps(report[variant]["methods"]), flush=True)


def evaluate_challenge(checkpoint, output, seed, count):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    first_seed = seed + 300_000
    items = [generate_scene(first_seed + offset, "challenge") for offset in range(count)]
    checkpoint = Path(checkpoint)
    model = load_direction_model(checkpoint)
    report = {"checkpoint": str(checkpoint), "seed_start": first_seed,
              "input": "Projected holdout with a sparse depth direction and coherent slanted clutter",
              **_proposal_report(model, items)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "challenge_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(report, indent=2), flush=True)


def _ranker_dataset(model, first_seed, count):
    feature_parts, classes = [], []
    for seed in range(first_seed, first_seed + count):
        scene = generate_scene(seed, "ranker")
        data = _line_data(scene.segments)
        hypotheses, inliers, sine = _proposal_arrays(data)
        features = _proposal_features(data, model.probabilities(data), hypotheses, inliers, sine)
        scale = np.array((1 / scene.focal, 1 / scene.focal, 1))
        rays, targets = hypotheses * scale, scene.points * scale
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        targets /= np.linalg.norm(targets, axis=1)[:, None]
        agreement = np.abs(rays @ targets.T)
        labels = np.where(agreement.argmax(axis=1) == 2, 0, 1)
        labels[agreement.max(axis=1) < np.cos(np.deg2rad(5))] = 2
        rng = np.random.default_rng(seed)
        groups = [np.flatnonzero(labels == label) for label in range(len(_CLASSES))]
        subset = np.concatenate([rng.choice(g, min(len(g), 220), replace=False) for g in groups])
        feature_parts.append(features[subset])
        classes.append(labels[subset])
    return torch.from_numpy(np.concatenate(feature_parts)), torch.from_numpy(np.concatenate(classes))


def train_ranker(checkpoint, output, seed, epochs):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    original = load_direction_model(checkpoint)
    started = time.perf_counter()
    train_seed, val_seed, test_seed = seed + 400_000, seed + 500_000, seed + 600_000
    training, target = _ranker_dataset(original, train_seed, 160)
    validation, expected = _ranker_dataset(original, val_seed, 42)
    network = _ranker(training.shape[1])
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002)
    weights = (target.numel() / torch.bincount(target, minlength=3).clamp_min(1)).sqrt()
    best = None
    for epoch in range(epochs):
        network.train()
        for indices in torch.randperm(len(training)).split(512):
            loss = nn.functional.cross_entropy(network(training[indices]), target[indices], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.inference_mode():
            result = network(validation).argmax(-1)
        macro_recall = float(np.mean([float((result[expected == k] == k).float().mean()) for k in range(3)]))
        if best is None or macro_recall > best[0]:
            best = macro_recall, epoch + 1, {key: value.detach().clone() for key, value in network.state_dict().items()}
    macro_recall, best_epoch, state = best
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "direction_model.pt"
    if model_path.resolve() == Path(checkpoint).resolve():
        raise ValueError("Save the experimental ranker to a different directory.")
    base = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.save({**base, "ranker_state_dict": state, "ranker_feature_count": training.shape[1]}, model_path)
    print(f"Saved separate proposal ranker {model_path} after epoch {best_epoch}", flush=True)
    ranked = load_direction_model(model_path)
    test = [generate_scene(test_seed + index, "challenge") for index in range(60)]
    report = {"device": "cpu", "train_seed_start_and_count": [train_seed, 160],
              "validation_seed_start_and_count": [val_seed, 42], "challenge_seed_start": test_seed,
              "validation_macro_recall": macro_recall, "best_epoch": best_epoch,
              "original": _proposal_report(original, test), "ranked": _proposal_report(ranked, test),
              "wall_seconds": time.perf_counter() - started}
    (output / "ranker_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def train(output, seed, train_scenes, validation_scenes, test_scenes, epochs):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    started = time.perf_counter()
    splits = {"training": (seed, train_scenes), "validation": (seed + 100_000, validation_scenes),
              "test": (seed + 200_000, test_scenes)}
    scenes = {split: [generate_scene(first + offset, split) for offset in range(count)]
              for split, (first, count) in splits.items()}
    print("Generated independent synthetic splits", {name: len(items) for name, items in scenes.items()}, flush=True)
    batches = {name: _batch(items) for name, items in scenes.items()}
    training, labels = batches["training"]
    counts = torch.bincount(labels[labels >= 0], minlength=len(_CLASSES))
    weights = (counts.sum() / counts.clamp_min(1)).sqrt()
    network = DirectionNetwork()
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.003)
    best = None
    history = []
    for epoch in range(epochs):
        network.train()
        losses = []
        for indices in torch.randperm(len(training)).split(16):
            target = labels[indices]
            logits = network(training[indices], target != -100)
            loss = nn.functional.cross_entropy(logits.transpose(1, 2), target, weight=weights, ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        network.eval()
        validation = _classification(network, batches["validation"])
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "validation_macro_f1": validation["macro_f1"]})
        if best is None or validation["macro_f1"] > best[0]:
            best = validation["macro_f1"], epoch + 1, {key: value.detach().clone() for key, value in network.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(history[-1], flush=True)
    _, best_epoch, state = best
    network.load_state_dict(state)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "direction_model.pt"
    torch.save({"format": _FORMAT, "width": 48, "state_dict": state}, checkpoint)
    print(f"Saved {checkpoint} at validation-selected epoch {best_epoch}", flush=True)
    model = load_direction_model(checkpoint)
    report = {
        "split_seed_start_and_count": splits,
        "labels": _CLASSES,
        "input": "LSD segments extracted from projected synthetic images",
        "device": "cpu", "torch": torch.__version__, "opencv": cv2.__version__,
        "parameter_count": sum(parameter.numel() for parameter in network.parameters()),
        "best_epoch": best_epoch, "history": history,
        "validation": _classification(network, batches["validation"]),
        "test": _classification(network, batches["test"]),
        "test_proposals": _proposal_report(model, scenes["test"]),
        "wall_seconds": time.perf_counter() - started,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("test", "test_proposals", "wall_seconds")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1128)
    parser.add_argument("--train-scenes", type=int, default=400)
    parser.add_argument("--validation-scenes", type=int, default=72)
    parser.add_argument("--test-scenes", type=int, default=72)
    parser.add_argument("--epochs", type=int, default=20)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--challenge-checkpoint", type=Path, help="Evaluate an existing checkpoint on the harder split.")
    modes.add_argument("--ranker-checkpoint", type=Path, help="Train a proposal ranker around an existing checkpoint.")
    modes.add_argument("--nyuvp-checkpoint", type=Path, help="Evaluate a frozen checkpoint on original NYU-VP line data.")
    modes.add_argument("--nyuvp-finetune-checkpoint", type=Path,
                       help="Fit a generic observation ranker around a frozen checkpoint.")
    parser.add_argument("--nyuvp-manifest", type=Path)
    parser.add_argument("--exclude-historical", type=Path)
    parser.add_argument("--challenge-scenes", type=int, default=60)
    args = parser.parse_args()
    if min(args.train_scenes, args.validation_scenes, args.test_scenes, args.challenge_scenes, args.epochs) < 1:
        parser.error("Scene and epoch counts must be positive.")
    if max(args.train_scenes, args.validation_scenes, args.test_scenes, args.challenge_scenes) >= 100_000:
        parser.error("Use fewer than 100000 scenes per split to preserve seed separation.")
    if args.challenge_checkpoint:
        evaluate_challenge(args.challenge_checkpoint, args.output, args.seed, args.challenge_scenes)
    elif args.ranker_checkpoint:
        train_ranker(args.ranker_checkpoint, args.output, args.seed, args.epochs)
    elif args.nyuvp_checkpoint:
        if args.nyuvp_manifest is None or args.exclude_historical is None:
            parser.error("NYU-VP evaluation requires --nyuvp-manifest and --exclude-historical.")
        evaluate_nyuvp(args.nyuvp_checkpoint, args.output, args.nyuvp_manifest, args.exclude_historical)
    elif args.nyuvp_finetune_checkpoint:
        if args.nyuvp_manifest is None or args.exclude_historical is None:
            parser.error("NYU-VP fine-tuning requires --nyuvp-manifest and --exclude-historical.")
        train_nyuvp_ranker(args.nyuvp_finetune_checkpoint, args.output, args.nyuvp_manifest,
                           args.exclude_historical, args.seed, args.epochs)
    else:
        train(args.output, args.seed, args.train_scenes, args.validation_scenes, args.test_scenes, args.epochs)


if __name__ == "__main__":
    main()
