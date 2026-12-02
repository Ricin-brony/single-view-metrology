"""Train a local cuboid edge proposal model on procedurally rendered images."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


INPUT_SIZE = 128
MAP_SIZE = 32
FORMAT = "markerless-cuboid-edge-proposal-v1"
KEYPOINTS = ("top", "base", "top_rim_end", "base_rim_end")
DEFAULT_OUTPUT = Path("results/markerless-acceptance/learned-models/edges")


@dataclass(frozen=True)
class Crop:
    origin: np.ndarray
    side: int

    def to_unit(self, points):
        return (points - self.origin + 0.5) / self.side

    def from_unit(self, points):
        return points * self.side + self.origin - 0.5


def _prepare_crop(image, mask):
    left, top, width, height = cv2.boundingRect(mask.astype(np.uint8))
    side = max(2, int(np.ceil(1.25 * max(width, height))))
    x = left + (width - side) // 2
    y = top + (height - side) // 2
    right, bottom = x + side, y + side
    height, width = mask.shape
    a, b, c, d = max(0, x), max(0, y), min(right, width), min(bottom, height)
    border = (b - y, bottom - d, a - x, right - c)
    region = cv2.copyMakeBorder(image[b:d, a:c], *border, cv2.BORDER_REPLICATE)
    foreground = cv2.copyMakeBorder(mask[b:d, a:c].astype(np.uint8), *border, cv2.BORDER_CONSTANT)
    color = cv2.resize(region, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    silhouette = cv2.resize(foreground, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST) * 255
    return np.ascontiguousarray(np.dstack((color, silhouette)).transpose(2, 0, 1)), Crop(np.array((x, y)), side)


def _scene_geometry(random, variant):
    if variant == "v2":
        angle = random.uniform(3, 23) if random.random() < 0.45 else random.uniform(23, 87)
        yaw = angle if random.random() < 0.5 else 90 - angle
        yaw = random.choice((-1, 1)) * yaw
        pitch = random.uniform(49, 78) if random.random() < 0.55 else random.uniform(21, 54)
        roll = random.uniform(-32, 32)
    else:
        yaw = random.choice((-1, 1)) * random.uniform(18, 66)
        pitch, roll = random.uniform(17, 63), random.uniform(-23, 23)
    yaw, pitch, roll = np.radians((yaw, pitch, roll))
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    rotation = (np.array(((cr, -sr, 0), (sr, cr, 0), (0, 0, 1)))
                @ np.array(((1, 0, 0), (0, cp, -sp), (0, sp, cp)))
                @ np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))))
    shape = int(random.integers(3)) if variant == "v2" else 0
    if shape == 1:
        w, h, d = random.uniform((0.55, 0.85, 3.1), (1.8, 2.5, 5.35)) / 2
        if random.random() < 0.5:
            w, d = d, w
    elif shape == 2:
        w, h, d = random.uniform((0.45, 2.05, 0.45), (1.45, 4.15, 1.45)) / 2
    else:
        w, h, d = random.uniform((0.8, 1.5, 0.8), (2.9, 3.5, 2.9)) / 2
    vertices = np.array(((-w, h, -d), (w, h, -d), (w, h, d), (-w, h, d),
                         (-w, -h, -d), (w, -h, -d), (w, -h, d), (-w, -h, d)))
    shift = np.array((0, 0, 6.7))
    camera = -rotation.T @ shift
    faces = [(4, 5, 6, 7)]
    if variant == "v1" or abs(camera[2]) > d:
        faces.append((0, 1, 5, 4) if camera[2] < 0 else (2, 3, 7, 6))
    if variant == "v1" or abs(camera[0]) > w:
        faces.append((0, 3, 7, 4) if camera[0] < 0 else (1, 2, 6, 5))
    camera_points = vertices @ rotation.T + shift
    points = camera_points[:, :2] / camera_points[:, 2:3] * random.uniform(102, 145)
    points += np.array((80, 80)) - (points.min(axis=0) + points.max(axis=0)) / 2 + random.uniform(-17, 17, 2)
    if len(faces) == 3:
        common, = set(faces[1][:2]) & set(faces[2][:2])
        other_ends = sorted((set(faces[1][:2]) | set(faces[2][:2])) - {common})
    else:
        extent = faces[1][:2] if len(faces) == 2 else (0, 1)
        common = max(extent, key=lambda corner: points[corner, 0])
        other_ends = [corner for corner in extent if corner != common]
    arm = min(other_ends, key=lambda corner: points[corner, 0])
    if variant == "v2":
        lengths = {tip: min(np.linalg.norm(points[tip] - points[common]),
                            np.linalg.norm(points[tip + 4] - points[common + 4])) for tip in other_ends}
        if lengths[arm] < max(5, 0.28 * max(lengths.values())):
            arm = max(lengths, key=lengths.get)
    flap = None
    if shape == 2 and random.random() < 0.28:
        rear = min((edge for edge in ((0, 1), (1, 2), (2, 3), (3, 0)) if common not in edge),
                   key=lambda edge: -camera_points[list(edge), 2].mean())
        feet = points[list(rear)]
        hinge = points[np.array(rear) + 4]
        tip = hinge + (hinge - feet) * random.uniform(0.13, 0.31)
        flap = np.vstack((hinge, tip[::-1])).astype(np.float32)
    return points.astype(np.float32), faces, (common + 4, common, arm + 4, arm), flap


def _polygon(size, points):
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(points * 16).astype(np.int32), 1, shift=4)
    return mask.astype(bool)


def _texture(random, size):
    low = random.normal(0, 1, (9, 9)).astype(np.float32)
    return cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)


def _physical_edge_visible(image, start, stop):
    direction = stop - start
    length = np.linalg.norm(direction)
    if length < 5:
        return False
    samples = start + np.linspace(.16, .84, 14)[:, None] * direction
    normal = direction[::-1] * np.array((-1, 1)) / length
    probes = samples[:, None, :] + np.array((-2.2, -1.35, 1.35, 2.2))[None, :, None] * normal
    if not np.all((probes >= 0) & (probes < np.array(image.shape[1::-1]) - 1)):
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    samples = cv2.remap(gray, probes[..., 0].astype(np.float32), probes[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    differences = samples[:, 2:].mean(axis=1) - samples[:, :2].mean(axis=1)
    return max(np.mean(differences >= 1.6), np.mean(differences <= -1.6)) >= 0.71


def render_example(seed, *, variant="v1"):
    """Return BGR, visible object mask, original-pixel keypoints and observability."""
    random = np.random.default_rng(seed)
    size = 160
    points, faces, indices, flap = _scene_geometry(random, variant)
    if variant == "v2":
        mode = random.choice(("clear", "subtle", "covered", "cropped", "weak"), p=(.52, .25, .13, .05, .05))
    else:
        mode = random.choice(("clear", "covered", "cropped", "weak"), p=(0.72, 0.15, 0.07, 0.06))
    if mode == "cropped":
        flap = None
        coordinate = int(random.integers(2))
        if random.random() < 0.5:
            points[:, coordinate] -= points[:, coordinate].min() + random.uniform(2, 14)
        else:
            points[:, coordinate] += size - points[:, coordinate].max() + random.uniform(1, 14)
    corners = points[list(indices)]
    y, x = np.ogrid[:size, :size]
    background = random.uniform(54, 201, 3)
    pixels = (background + random.uniform(4, 25) * _texture(random, size)[..., None]
              + random.uniform(-0.28, 0.28) * x[..., None] + random.uniform(-0.28, 0.28) * y[..., None])
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    for _ in range(int(random.integers(0, 8))):
        a, b = random.integers(0, size, (2, 2))
        color = tuple(int(value) for value in np.clip(background + random.uniform(-44, 44, 3), 0, 255))
        cv2.line(pixels, a, b, color, int(random.integers(1, 5)), cv2.LINE_AA)

    regions = [_polygon(size, points[list(face)]) for face in faces]
    mask = np.logical_or.reduce(regions)
    shadow = np.roll(mask.astype(np.float32), (4, int(random.integers(-6, 7))), axis=(0, 1))
    shadow = cv2.GaussianBlur(shadow, (0, 0), random.uniform(2, 5))
    pixels = np.clip(pixels - shadow[..., None] * random.uniform(2, 38), 0, 255)
    material = random.uniform(39, 214, 3)
    if flap is not None:
        tab = _polygon(size, flap) & ~mask
        pixels[tab] = material + random.uniform(-45, 26)
        mask |= tab
    if mode == "weak":
        shades = random.uniform(-1, 1, 3)
        face_texture = _texture(random, size) * 2
    else:
        variation = random.uniform(3, 19) if mode == "subtle" else random.uniform(25, 56)
        shades = np.array((variation, 0.14 * variation, -0.76 * variation))
        if random.random() < 0.5:
            shades[1:] = shades[1:][::-1]
        face_texture = _texture(random, size) * random.uniform(1, 8)
    if variant == "v2":
        reflection = x * random.uniform(-0.7, 0.9) + y * random.uniform(-0.7, 0.9) - random.uniform(-48, 85)
        face_texture += np.exp(-(reflection / random.uniform(6, 34)) ** 2) * random.uniform(-53, 68)
    for region, shade in zip(regions, shades[:len(regions)], strict=True):
        pixels[region] = material + shade + face_texture[region, None]
    if mode != "weak" and random.random() < 0.55:
        decals = np.zeros_like(mask, dtype=np.uint8)
        for _ in range(2):
            dx, dy = random.integers(2, size - 10, 2)
            cv2.putText(decals, str(random.integers(10, 99)), (int(dx), int(dy)), cv2.FONT_HERSHEY_SIMPLEX,
                        random.uniform(0.3, 0.6), 1, 1)
        on_face = mask & (decals != 0)
        pixels[on_face] += random.uniform(-62, 62)
    if mode == "covered":
        chosen = (corners[0], corners[1], (corners[0] + corners[1]) / 2)[int(random.integers(3))]
        center = chosen + random.uniform(-4, 4, 2)
        extent = tuple(random.uniform(13, 37, 2))
        polygon = cv2.boxPoints((tuple(center), extent, float(random.uniform(0, 180))))
        occlusion = _polygon(size, polygon)
        pixels[occlusion] = random.uniform(25, 232, 3) + _texture(random, size)[occlusion, None] * 9
        mask &= ~occlusion
    pixels += random.normal(0, random.uniform(0.6, 4.2), (size, size, 1))
    image = np.clip(pixels, 0, 255).astype(np.uint8)
    if random.random() < 0.7:
        image = cv2.GaussianBlur(image, (0, 0), random.uniform(0.35, 1.05))
    reaches_border = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    visible = bool(mode == "clear" and not reaches_border)
    if variant == "v2":
        top, base, top_arm, base_arm = corners
        visible = bool(mode not in {"covered", "cropped"} and not reaches_border and len(faces) > 1
                       and base[1] - top[1] > 6
                       and all(_physical_edge_visible(image, a, b) for a, b in
                               ((top, base), (top, top_arm), (base, base_arm))))
    return image, mask, corners, visible


def _stage(in_channels, out_channels, stride):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.SiLU())


class EdgeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(_stage(4, 16, 2), _stage(16, 24, 2))
        self.context = nn.Sequential(_stage(24, 32, 2), _stage(32, 48, 2), _stage(48, 64, 1), _stage(64, 64, 1))
        self.maps = nn.Sequential(_stage(24 + 64, 32, 1), nn.Conv2d(32, len(KEYPOINTS), 1))
        self.visibility = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(64 * 4, 1))

    def forward(self, image):
        local = self.local(image)
        context = self.context(local)
        wide = F.interpolate(context, size=local.shape[-2:], mode="bilinear", align_corners=False)
        return self.maps(torch.cat((local, wide), dim=1)), self.visibility(context).squeeze(1)


def _score_map(maps):
    # Decode the cluster around the best peak without averaging competing corners.
    device = maps.device
    axis = torch.arange(MAP_SIZE, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((x, y), dim=-1).reshape(-1, 2)
    scores = maps.flatten(2)
    peak = grid[scores.argmax(dim=-1)]
    near = (grid - peak[..., None, :]).abs().amax(dim=-1) <= 2
    weights = scores.masked_fill(~near, -torch.inf).softmax(dim=-1)
    return (weights @ grid.to(weights.dtype) + 0.5) / MAP_SIZE


class EdgePredictor:
    def __init__(self, model, device, threshold):
        self.model = model
        self.device = device
        self.threshold = threshold

    @torch.inference_mode()
    def predict(self, image, object_mask):
        """Propose a same-shaft top/base and observed-rim hypotheses in original pixels."""
        result = {"status": "rejected", "message": "No confident visible cuboid shaft proposal.",
                  "candidates": [], "selected": None}
        if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
                or not isinstance(object_mask, np.ndarray) or object_mask.dtype != np.bool_
                or object_mask.shape != image.shape[:2] or not object_mask.any()):
            result["message"] = "Provide a uint8 BGR image and its nonempty boolean object mask."
            return result
        if (object_mask[0].any() or object_mask[-1].any()
                or object_mask[:, 0].any() or object_mask[:, -1].any()):
            result["message"] = "The object mask reaches an image border."
            return result
        tile, crop = _prepare_crop(image, object_mask)
        maps, logits = self.model(torch.from_numpy(tile[None]).to(self.device).float() / 255)
        score = float(logits.sigmoid().item())
        result["confidence"] = score
        if score < self.threshold:
            return result
        points = crop.from_unit(_score_map(maps)[0].cpu().numpy())
        top, base, top_arm, base_arm = points
        extent = np.array(object_mask.shape[::-1])
        length = np.linalg.norm(base - top)
        if (not np.all((points >= 0) & (points < extent)) or base[1] - top[1] <= max(8, 0.08 * crop.side)
                or min(np.linalg.norm(top_arm - top), np.linalg.norm(base_arm - base)) <= max(2, 0.04 * crop.side)):
            return result
        shaft, upper, lower = [top.tolist(), base.tolist()], [top.tolist(), top_arm.tolist()], [base.tolist(), base_arm.tolist()]
        candidate = {"top": shaft[0], "base": shaft[1], "direction": ((base - top) / length).tolist(), "score": score,
                     "evidence": {"method": "learned_cuboid_proposal", "vertical_segment": shaft,
                                  "vertical_segments": [shaft], "top_boundary_segment": upper,
                                  "base_boundary_segment": lower, "top_boundary_segments": [upper],
                                  "base_boundary_segments": [lower]}}
        result.update(status="ok", message="Cuboid model proposal requires independent image and contact checks.",
                      candidates=[candidate], selected=candidate)
        return result


def load_edge_model(checkpoint, device="cpu"):
    """Load the local state dict and return an object exposing ``predict``."""
    state = torch.load(Path(checkpoint), map_location=device, weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError("Incompatible markerless edge model checkpoint")
    model = EdgeNet().to(device)
    model.load_state_dict(state["model_state"])
    model.eval()
    return EdgePredictor(model, device, float(state["visibility_threshold"]))


def _dataset(seed, size, variant):
    inputs = np.empty((size, 4, INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
    targets = np.empty((size, len(KEYPOINTS), 2), dtype=np.float32)
    visible = np.empty(size, dtype=np.float32)
    for i, sample_seed in enumerate(np.random.SeedSequence(seed).spawn(size)):
        image, mask, points, accepted = render_example(sample_seed, variant=variant)
        inputs[i], crop = _prepare_crop(image, mask)
        targets[i] = crop.to_unit(points)
        visible[i] = accepted
    return TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets), torch.from_numpy(visible))


def _loss(maps, logits, targets, visible):
    axis = (torch.arange(MAP_SIZE, device=maps.device) + 0.5) / MAP_SIZE
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    distance = (torch.stack((x, y), dim=-1) - targets[..., None, None, :]).square().sum(-1)
    distributions = (-distance.flatten(2) / (2 * (1.15 / MAP_SIZE) ** 2)).softmax(dim=-1)
    cross_entropy = -(distributions * maps.flatten(2).log_softmax(-1)).sum(-1).mean(-1)
    locations = (cross_entropy * visible).sum() / visible.sum().clamp_min(1)
    return locations + F.binary_cross_entropy_with_logits(logits, visible, pos_weight=logits.new_tensor(0.8))


@torch.inference_mode()
def _evaluate(model, loader, device, threshold):
    model.eval()
    loss_total, batches = 0., 0
    scores, target_visibility, distances = [], [], []
    for images, targets, visible in loader:
        targets, visible = targets.to(device), visible.to(device)
        maps, logits = model(images.to(device).float() / 255)
        loss_total += float(_loss(maps, logits, targets, visible))
        batches += 1
        scores.append(logits.sigmoid().cpu().numpy())
        target_visibility.append(visible.bool().cpu().numpy())
        distances.append((_score_map(maps) - targets).norm(dim=-1).cpu().numpy())
    scores = np.concatenate(scores)
    visible = np.concatenate(target_visibility)
    distances = np.concatenate(distances)
    accepted = scores >= threshold
    accepted_visible = visible & accepted
    shaft_error = distances[visible, :2].max(axis=1)
    shaft_error_accepted = distances[accepted_visible, :2].max(axis=1)
    return {"count": int(len(scores)), "visible_count": int(visible.sum()), "loss": loss_total / batches,
            "visibility_threshold": threshold, "visible_recall": float(accepted[visible].mean()),
            "invisible_false_proposal_rate": float(accepted[~visible].mean()),
            "endpoint_median_crop_fraction": float(np.median(shaft_error)),
            "accepted_endpoint_median_crop_fraction": float(np.median(shaft_error_accepted)) if accepted_visible.any() else None,
            "both_endpoints_within_0.05_crop": float((shaft_error <= .05).mean()),
            "both_endpoints_within_0.05_crop_among_visible_proposals":
                float((shaft_error_accepted <= .05).mean()) if accepted_visible.any() else None,
            "rim_endpoint_median_crop_fraction": float(np.median(distances[visible, 2:]))}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--variant", choices=("v1", "v2"), default="v1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-size", type=int, default=3000)
    parser.add_argument("--val-size", type=int, default=384)
    parser.add_argument("--test-size", type=int, default=448)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()
    if min(args.train_size, args.val_size, args.test_size) < 24 or min(args.epochs, args.batch_size) < 1:
        parser.error("Split sizes must be at least 24. Epochs and batch size must be positive.")
    if not 0 < args.threshold < 1:
        parser.error("Visibility threshold must be between zero and one.")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(139)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        capacity = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., (940 * 1024 ** 2) / capacity), device)
    seeds = ({"train": 1974937, "validation": 2636081, "holdout": 4850791} if args.variant == "v2"
             else {"train": 281015, "validation": 84399, "holdout": 768301})
    sizes = {"train": args.train_size, "validation": args.val_size, "holdout": args.test_size}
    began = perf_counter()
    loaders = {name: DataLoader(_dataset(seed, sizes[name], args.variant), batch_size=args.batch_size,
                                shuffle=name == "train") for name, seed in seeds.items()}
    print("Generated independent synthetic splits", sizes, flush=True)
    model = EdgeNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00015)
    if args.variant == "v2" and args.output == DEFAULT_OUTPUT:
        args.output /= "v2"
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "edge-proposal.pt"
    best, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.
        for images, targets, visible in loaders["train"]:
            maps, logits = model(images.to(device).float() / 255)
            loss = _loss(maps, logits, targets.to(device), visible.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
        scheduler.step()
        validation = _evaluate(model, loaders["validation"], device, args.threshold)
        history.append({"epoch": epoch, "train_loss": running / len(loaders["train"]), "validation": validation})
        print(json.dumps(history[-1], allow_nan=False), flush=True)
        if validation["loss"] < best:
            best, best_epoch = validation["loss"], epoch
            torch.save({"format": FORMAT, "model_state": model.state_dict(), "visibility_threshold": args.threshold}, checkpoint)
    predictor = load_edge_model(checkpoint, device)
    report = {"format": FORMAT, "variant": args.variant, "split_seeds": seeds, "split_sizes": sizes, "batch_size": args.batch_size,
              "torch_seed": 139, "epochs": args.epochs, "checkpoint": checkpoint.name, "selected_epoch": best_epoch,
              "selection_metric": "synthetic validation loss", "parameter_count": sum(p.numel() for p in model.parameters()),
              "device": str(device), "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024 ** 2
              if device.type == "cuda" else None, "elapsed_seconds": perf_counter() - began,
              "training_origin": "procedurally rendered cuboids with no source photos or external height labels",
              "history": history, "holdout": _evaluate(predictor.model, loaders["holdout"], device, args.threshold)}
    (args.output / "training-report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint": str(checkpoint), "selected_epoch": best_epoch, "holdout": report["holdout"]}), flush=True)


if __name__ == "__main__":
    main()
