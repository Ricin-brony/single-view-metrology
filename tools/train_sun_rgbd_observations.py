"""Train and evaluate RGB observations on visible SUN RGB-D instance labels."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re

import cv2
import numpy as np
from scipy.io import loadmat


CLASSES = ("chair", "sofa", "table", "cabinet", "garbage_bin")
CATEGORY_IDS = {name: index for index, name in enumerate(CLASSES)}
CATEGORY_IDS.update(sofa_chair=0, recycle_bin=4)


def _room_key(sequence):
    parts = PurePosixPath(str(sequence)).parts
    if len(parts) < 5 or parts[:3] != ("SUNRGBD", "xtion", "sun3ddata"):
        return None
    return re.sub(r"[_-]\d{1,3}$", "", parts[3].lower())


def _visible_floor_contact(mask, floor):
    x = np.flatnonzero(mask.any(axis=0))
    if len(x) < 4:
        return None
    y = mask.shape[0] - 1 - np.argmax(mask[::-1, x], axis=0)
    near_floor = np.zeros(len(x), dtype=bool)
    for distance in (1, 2, 3):
        inside = y + distance < floor.shape[0]
        near_floor[inside] |= floor[y[inside] + distance, x[inside]]
    confirmed = near_floor & (y >= np.quantile(y, 0.55))
    if np.count_nonzero(confirmed) < 4:
        return None
    observed = np.column_stack((x[confirmed], y[confirmed]))
    center = np.median(observed, axis=0)
    return observed[np.sum((observed-center)**2, axis=1).argmin()]


def _crop(rgb, instance, floor, size):
    x, y, w, h = cv2.boundingRect(instance.astype(np.uint8))
    if min(w, h) < 20 or np.count_nonzero(instance) < 320:
        return None
    margin = max(6, int(max(w, h) * 0.14))
    left, right = max(0, x-margin), min(rgb.shape[1], x+w+margin)
    top, bottom = max(0, y-margin), min(rgb.shape[0], y+h+margin)
    region = np.s_[top:bottom, left:right]
    shape = (size, size)
    pixels = cv2.resize(rgb[region], shape, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(instance[region].astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST)
    # The ground-truth box is an input prompt for this component experiment.
    prompt = np.zeros((bottom-top, right-left), dtype=np.uint8)
    prompt[y-top:y+h-top, x-left:x+w-left] = 1
    prompt = cv2.resize(prompt, shape, interpolation=cv2.INTER_NEAREST)
    contact = _visible_floor_contact(instance, floor)
    visible = contact is not None
    if visible:
        point = (contact - (left, top)) / (right-left-1, bottom-top-1)
    else:
        point = np.zeros(2)
    bounds = {"crop": [left, top, right, bottom], "prompt": [x, y, x+w, y+h]}
    return np.dstack((pixels, prompt * 255)), mask, int(visible), point.astype(np.float32), bounds


def _prepare(root, metadata, size, seed, maximum):
    flags = {"squeeze_me": True, "struct_as_record": False}
    indexed = defaultdict(list)
    rows = np.atleast_1d(loadmat(metadata, **flags)["SUNRGBDMeta"])
    for entry in rows:
        room = _room_key(entry.sequenceName)
        if room is not None:
            indexed[room].append(entry)
    rng = np.random.default_rng(seed)
    groups = sorted(indexed)
    rng.shuffle(groups)
    cutoff = (int(len(groups)*0.70), int(len(groups)*0.85))
    split_groups = dict(zip(
        ("train", "validation", "test"),
        (groups[:cutoff[0]], groups[cutoff[0]:cutoff[1]], groups[cutoff[1]:]),
    ))
    splits, manifest = {}, {}
    encountered = set()
    for split, rooms in split_groups.items():
        crops, masks, categories, visible, points = [], [], [], [], []
        manifest[split] = []
        scene_count = 0
        # Interleave rooms so a cap cannot select only the first few rooms.
        for offset in range(max(map(lambda room: len(indexed[room]), rooms))):
            for room in rooms:
                if maximum and scene_count >= maximum:
                    break
                if offset >= len(indexed[room]):
                    continue
                entry = indexed[room][offset]
                relative = Path(*PurePosixPath(entry.sequenceName).parts[1:])
                label_file = root / relative / "seg.mat"
                rgb_file = root / relative / "image" / entry.rgbname
                if not label_file.is_file() or not rgb_file.is_file():
                    continue
                label_bytes = label_file.read_bytes()
                labels_mat = loadmat(BytesIO(label_bytes), **flags)
                labels = labels_mat["seglabel"]
                names = [str(name).lower() for name in np.atleast_1d(labels_mat["names"])]
                object_ids = [(index, CATEGORY_IDS[name]) for index, name in enumerate(names, 1)
                              if name in CATEGORY_IDS]
                if not object_ids or labels.ndim != 2 or labels.max() > len(names):
                    continue
                rgb_bytes = rgb_file.read_bytes()
                key = sha256(rgb_bytes).hexdigest()
                if key in encountered:
                    continue
                encountered.add(key)
                rgb = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if rgb is None or rgb.shape[:2] != labels.shape:
                    continue
                floor = np.isin(labels, [index for index, name in enumerate(names, 1) if name == "floor"])
                instances = []
                for index, category in object_ids:
                    sample = _crop(rgb, labels == index, floor, size)
                    if sample is None:
                        continue
                    crop, mask, present, point, bounds = sample
                    crops.append(crop)
                    masks.append(mask)
                    categories.append(category)
                    visible.append(present)
                    points.append(point)
                    instances.append({"label_id": index, "category": CLASSES[category], **bounds})
                if instances:
                    scene_count += 1
                    manifest[split].append({"room": room, "image": (relative / "image" / entry.rgbname).as_posix(),
                                            "sha256": key, "labels_sha256": sha256(label_bytes).hexdigest(),
                                            "crops": len(instances), "instances": instances})
            if maximum and scene_count >= maximum:
                break
        if not crops or len(set(categories)) != len(CLASSES) or len(set(visible)) != 2:
            raise ValueError(f"{split} lacks class or floor-contact coverage")
        splits[split] = tuple(np.stack(values) for values in (crops, masks, categories, visible, points))
        print(f"{split}: {scene_count} images, {len(crops)} crops, {len(set(row['room'] for row in manifest[split]))} rooms",
              f"classes={dict(Counter(categories))} floor={sum(visible)}", flush=True)
    return splits, manifest


def _model():
    import torch
    from torch import nn
    from torch.nn import functional as F

    def block(inputs, outputs):
        return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                             nn.BatchNorm2d(outputs), nn.SiLU())

    class Observations(nn.Module):
        def __init__(self):
            super().__init__()
            self.detail = nn.Sequential(block(4, 16), block(16, 16))
            self.middle = nn.Sequential(nn.MaxPool2d(2), block(16, 32), block(32, 32))
            self.context = nn.Sequential(nn.MaxPool2d(2), block(32, 48), block(48, 48))
            self.decode = nn.Sequential(block(96, 24), nn.Conv2d(24, 1, 1))
            self.summary = nn.Sequential(nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                                         nn.Linear(48*9, 64), nn.SiLU(),
                                         nn.Linear(64, len(CLASSES)+3))

        def forward(self, image):
            detail = self.detail(image)
            middle = self.middle(detail)
            context = self.context(middle)
            steps = [detail, F.interpolate(middle, size=detail.shape[-2:], mode="nearest"),
                     F.interpolate(context, size=detail.shape[-2:], mode="nearest")]
            observations = self.summary(context)
            return self.decode(torch.cat(steps, dim=1))[:, 0], observations[:, :len(CLASSES)], observations[:, -3:]

    return Observations()


def _score_predictions(mask, category, geometry, data, threshold):
    _, masks, classes, contact, points = data
    intersection = (mask & masks.astype(bool)).sum(axis=(1, 2))
    union = (mask | masks.astype(bool)).sum(axis=(1, 2)).clip(min=1)
    by_class = {name: float((category[classes==index] == index).mean())
                for index, name in enumerate(CLASSES)}
    pred_contact = geometry[:, 0] >= threshold
    present = contact.astype(bool)
    true_recall = float(pred_contact[present].mean())
    true_specificity = float((~pred_contact[~present]).mean())
    error = np.linalg.norm(geometry[present, 1:] - points[present], axis=1)
    return {"mask_iou": float((intersection/union).mean()), "category_accuracy": float((category==classes).mean()),
            "class_accuracy": by_class, "macro_category_accuracy": float(np.mean(list(by_class.values()))),
            "floor_recall": true_recall, "floor_specificity": true_specificity,
            "floor_balanced_accuracy": (true_recall+true_specificity)/2,
            "floor_endpoint_median_error_crop": float(np.median(error)),
            "floor_threshold": float(threshold)}


def _grabcut(data):
    crops, masks, _, _, _ = data
    overlaps = []
    failures = 0
    cv2.setRNGSeed(51)
    for crop, truth in zip(crops, masks):
        rect = cv2.boundingRect(np.ascontiguousarray(crop[..., 3]))
        lower, upper = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cut = np.zeros(crop.shape[:2], dtype=np.uint8)
        try:
            cv2.grabCut(np.ascontiguousarray(crop[..., :3]), cut, rect, lower, upper, 1, cv2.GC_INIT_WITH_RECT)
            prediction = (cut & 1) != 0
        except cv2.error:
            prediction = crop[..., 3] != 0
            failures += 1
        overlaps.append((prediction & truth).sum() / max(1, (prediction | truth).sum()))
    return float(np.mean(overlaps)), failures


def train(args):
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    data, manifest = _prepare(args.dataset_root, args.metadata, args.size, args.seed, args.max_images_per_split)
    report_path = args.output / "metrics.json"
    split_path = args.output / "split.json"
    split_path.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
    checkpoint = args.output / "sun_rgbd_observations.pt"

    def loader(name, shuffle=False):
        return DataLoader(TensorDataset(*(torch.from_numpy(value) for value in data[name])),
                          batch_size=args.batch_size, shuffle=shuffle)

    def images(value):
        return value.to(args.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255

    model = _model().to(args.device)
    if args.warm_start:
        if args.warm_start.resolve() == checkpoint.resolve():
            raise ValueError("Warm start requires a separate output directory")
        previous = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        if previous["classes"] != CLASSES or previous["input_size"] != args.size:
            raise ValueError("Warm start requires matching classes and crop size")
        model.load_state_dict(previous["weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006 if args.warm_start else 0.0015)
    weight = torch.as_tensor(np.bincount(data["train"][2]) ** -0.5, dtype=torch.float32, device=args.device)
    weight /= weight.mean()
    floor_weight = torch.as_tensor(np.count_nonzero(data["train"][3] == 0) / data["train"][3].sum(),
                                   dtype=torch.float32, device=args.device)
    training, validation, testing = loader("train", True), loader("validation"), loader("test")

    def predict(batches):
        rows = ([], [], [])
        model.eval()
        with torch.inference_mode():
            for value, *_ in batches:
                mask, classes, foot = model(images(value))
                for row, output in zip(rows, (mask > 0, classes.argmax(dim=1), foot.sigmoid())):
                    row.append(output.cpu().numpy())
        return tuple(np.concatenate(row) for row in rows)

    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for value, mask, category, contact, points in training:
            inputs = images(value)
            mask, category, contact, points = [tensor.to(args.device) for tensor in (mask, category, contact, points)]
            if torch.rand(()) < 0.5:
                inputs, mask = inputs.flip(-1), mask.flip(-1)
                points[:, 0] = 1 - points[:, 0]
            logits, classes, foot = model(inputs)
            probable = logits.sigmoid()
            dice = 1 - ((2*(probable*mask).sum((1, 2))+1) / (probable.sum((1, 2))+mask.sum((1, 2))+1)).mean()
            present = contact.to(torch.float32)
            xy_error = (foot[:, 1:].sigmoid()-points).abs().mean(dim=1)
            loss = (F.binary_cross_entropy_with_logits(logits, mask.float()) + dice
                    + 0.6*F.cross_entropy(classes, category, weight=weight)
                    + 0.6*F.binary_cross_entropy_with_logits(foot[:, 0], present, pos_weight=floor_weight)
                    + 1.2*(xy_error*present).sum() / present.sum().clamp(min=1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        outputs = predict(validation)
        scores = max((_score_predictions(*outputs, data["validation"], t) for t in np.linspace(0.25, 0.75, 21)),
                     key=lambda row: row["floor_balanced_accuracy"])
        value = scores["mask_iou"] + scores["macro_category_accuracy"] + scores["floor_balanced_accuracy"]
        if best is None or value > best[0]:
            best = value, epoch, scores, {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        history.append(dict(epoch=epoch, **scores))
        print(f"epoch {epoch:2}: val IoU {scores['mask_iou']:.3f}, category macro {scores['macro_category_accuracy']:.3f}, "
              f"floor balanced {scores['floor_balanced_accuracy']:.3f}", flush=True)
    _, epoch, validation_scores, state = best
    model.load_state_dict(state)
    tested = data["test"]
    scores = _score_predictions(*predict(testing), tested, validation_scores["floor_threshold"])
    base_mask = tested[0][..., 3] != 0
    base_class = np.full_like(tested[2], np.bincount(data["train"][2]).argmax())
    base_geometry = np.tile((1.0, 0.5, 0.5), (len(tested[2]), 1))
    for index, mask in enumerate(base_mask):
        x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
        denom = args.size - 1
        base_geometry[index, 1:] = ((x + (width-1)/2)/denom, (y+height-1)/denom)
    baseline = _score_predictions(base_mask, base_class, base_geometry, tested, 0.5)
    baseline["grabcut_mask_iou"], baseline["grabcut_bbox_fallbacks"] = _grabcut(tested)
    torch.save({"weights": state, "classes": CLASSES, "input_size": args.size,
                "input_channels": ["blue", "green", "red", "box"], "input_divisor": 255,
                "floor_threshold": validation_scores["floor_threshold"], "best_epoch": epoch}, checkpoint)
    report = {"dataset": "SUN RGB-D, xtion/sun3ddata RGB and seg.mat",
              "scope": "Category and visible instance mask given an annotation box. Floor outputs are image-plane adjacency "
                       "proxies, not physical contact, depth, detection, or metric height.",
              "held_out": {split: {"images": len(rows), "rooms": len({row["room"] for row in rows}),
                                   "crops": len(data[split][2]), "class_crops": dict(Counter(map(int, data[split][2]))),
                                   "visible_floor_crops": int(data[split][3].sum())}
                           for split, rows in manifest.items()},
              "seed": args.seed, "max_images_per_split": args.max_images_per_split,
              "best_epoch": epoch, "validation": validation_scores, "history": history,
              "metadata_sha256": sha256(args.metadata.read_bytes()).hexdigest(),
              "split_sha256": sha256(split_path.read_bytes()).hexdigest(),
              "warm_start_sha256": sha256(args.warm_start.read_bytes()).hexdigest() if args.warm_start else None,
              "baseline_test": baseline, "trained_test": scores,
              "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest()}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--size", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=92041)
    parser.add_argument("--max-images-per-split", type=int, default=0)
    parser.add_argument("--warm-start", type=Path, help="A matching experimental checkpoint to fine-tune")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args)


if __name__ == "__main__":
    main()
