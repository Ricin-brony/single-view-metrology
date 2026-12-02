"""Fine-tune the frozen V2 edge proposal model on reviewed disjoint HOPE images."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

if __package__:
    from .prepare_hope_edges import EXPERIMENT, ROOT, group_partitions, json_write, nearest
else:
    from prepare_hope_edges import EXPERIMENT, ROOT, group_partitions, json_write, nearest


sys.path.insert(0, str(ROOT))

from src.markerless_edges import locate_measurement_edges
from tools.train_markerless_edges import FORMAT, INPUT_SIZE, _dataset, _evaluate, _loss, _prepare_crop, load_edge_model


BASE = ROOT / "results/markerless-acceptance/learned-models/edges/v2/edge-proposal.pt"
BASE_HASH = "79114cbea62bb74452573496f4fb9c7764b0f2b3565725e66c65c446bb06dea1"
THRESHOLD = .8


def _read(path, flags):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)


def image_mask(row, labels):
    file = labels / row["image"]
    if sha256(file.read_bytes()).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Source image bytes changed for {row['id']}")
    img = _read(file, cv2.IMREAD_COLOR)
    mask_file = labels / row["mask"]
    if "mask_sha256" in row and sha256(mask_file.read_bytes()).hexdigest() != row["mask_sha256"]:
        raise ValueError(f"Source mask bytes changed for {row['id']}")
    mask = _read(mask_file, cv2.IMREAD_GRAYSCALE).astype(bool)
    return img, mask


def curate(review_file, labels, experiment):
    audit_path = labels / "candidate-audit.json"
    audit = json.loads(audit_path.read_bytes())
    atlas = json.loads((labels / "review/positions.json").read_bytes())
    provided = json.loads(review_file.read_bytes())
    by_id = {row["id"]: row for row in audit["rows"]}
    rows = []
    for ident, decision in provided.items():
        row = by_id[ident]
        record = {**row, "review_note": decision["note"]}
        _, mask = image_mask(row, labels)
        if decision.get("auto"):
            if row["label"] != "verified_positive" or not row["verified_candidates"]:
                raise ValueError(f"No partially independent positive exists for {ident}")
        elif "points" in decision:
            uv = atlas[ident]
            points = (np.array(decision["points"], dtype=float) - uv["raw_origin"]) / uv["scale"] + uv["local_image_origin"]
            top, base, top_arm, base_arm = points
            dimensions = np.array(mask.shape[::-1])
            if not np.all((points >= 1) & (points < dimensions - 1)) or base[1] - top[1] < 5:
                raise ValueError(f"Incomplete reviewed endpoints for {ident}")
            distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
            margins, _ = nearest(distance, points)
            if np.max(margins) > max(4, .07 * np.ptp(row["projected_corners"], axis=0).max()):
                raise ValueError(f"A marked endpoint lands outside the visible mask for {ident}: {margins}")
            support = []
            for a, b in ((top, base), (top, top_arm), (base, base_arm)):
                if np.linalg.norm(a - b) < 5:
                    raise ValueError(f"An edge has less than five original pixels for {ident}")
                values, valid = nearest(distance, np.linspace(a, b, 16))
                support.append(float(np.mean(valid & (values <= 4))))
            if min(support) < .75:
                raise ValueError(f"A marked edge arm crosses unobserved area for {ident}: {support}")
            record.update(label="verified_positive", verified_candidates=[{"points_px": points.tolist(),
                          "manual_mask_proximity": support, "endpoint_distances_to_visible_mask_px": margins.tolist()}])
        elif decision.get("occluded"):
            record.update(label="physical_axial_occlusion", verified_candidates=[])
        else:
            raise ValueError(f"Unrecognized review for {ident}")
        rows.append(record)
    partitions = group_partitions(rows)
    report = {"source_candidate_audit_sha256": sha256(audit_path.read_bytes()).hexdigest(),
              "manual_atlas_notes_sha256": sha256(review_file.read_bytes()).hexdigest(),
              "source_provenance": audit["provenance"], **partitions}
    experiment.mkdir(parents=True, exist_ok=True)
    json_write(experiment / "frozen-hope-split.json", report)
    print(json.dumps({name: dict(Counter(row["label"] for row in report["rows"] if row["partition"] == name))
                      for name in ("train", "validation", "test")}, indent=2), flush=True)


def _examples(rows, labels):
    examples = []
    for row in rows:
        image, mask = image_mask(row, labels)
        tile, crop = _prepare_crop(image, mask)
        visible = row["label"] == "verified_positive"
        full = [np.array(candidate["points_px"]) for candidate in row["verified_candidates"]]
        targets = crop.to_unit(full[0]) if visible else np.zeros((4, 2))
        examples.append((row, image, mask, tile, targets.astype(np.float32), visible, crop.side, full))
    return examples


def _augment(tile, points, rng):
    # Photometry and mask-preserving affine jitter. Original labels are not
    # used to extrapolate through a synthetic occluder.
    canvas = tile.transpose(1, 2, 0)
    affine = cv2.getRotationMatrix2D((INPUT_SIZE / 2, INPUT_SIZE / 2), rng.uniform(-5, 5), rng.uniform(.91, 1.02))
    affine[:, 2] += rng.uniform(-4, 4, 2)
    color = cv2.warpAffine(canvas[..., :3], affine, (INPUT_SIZE, INPUT_SIZE), borderMode=cv2.BORDER_REFLECT_101)
    color = np.clip(color.astype(np.float32) * rng.uniform(.75, 1.25) + rng.uniform(-14, 14), 0, 255).astype(np.uint8)
    silhouette = cv2.warpAffine(canvas[..., 3], affine, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_NEAREST)
    uv = ((points * INPUT_SIZE - .5) @ affine[:, :2].T + affine[:, 2] + .5) / INPUT_SIZE
    images = np.dstack((color, silhouette))
    if rng.random() < .5:
        images = images[:, ::-1]
        uv[:, 0] = 1 - uv[:, 0]
    return np.ascontiguousarray(images.transpose(2, 0, 1)), uv.astype(np.float32)


def evaluate(examples, predictor):
    scores = []
    for row, image, mask, _, _, visible, side, expected in examples:
        result = predictor(image, mask)
        proposals = result["candidates"]
        top_error, tips = None, None
        if proposals:
            proposal = proposals[0]
            tips = [proposal["top"], proposal["base"]]
            if visible:
                top_error = min(np.linalg.norm(np.asarray(tips) - truth[:2], axis=1).max() for truth in expected) / side
        scores.append({"id": row["id"], "label_visible": visible, "novel_carton": row["novel_carton"],
                       "proposed": bool(proposals), "status": result["status"], "confidence": result.get("confidence"),
                       "points_top_base_px": tips, "worst_endpoint_crop_fraction": top_error,
                       "within_5pct": bool(top_error is not None and top_error <= .05)})
    visible = [item for item in scores if item["label_visible"]]
    unseen = [item for item in scores if not item["label_visible"]]
    proposed = [item for item in visible if item["proposed"]]
    errors = [item["worst_endpoint_crop_fraction"] for item in proposed]
    return {"visible": len(visible), "nonvisible": len(unseen), "visible_proposals": len(proposed),
            "correct_within_5pct": sum(item["within_5pct"] for item in visible),
            "novel_carton_visible": sum(item["novel_carton"] for item in visible),
            "novel_carton_within_5pct": sum(item["novel_carton"] and item["within_5pct"] for item in visible),
            "invalid_proposals": sum(item["proposed"] for item in unseen),
            "median_proposed_worst_crop_fraction": float(np.median(errors)) if errors else None, "rows": scores}


def _validate_split(rows):
    partitions = set()
    owners = {}
    identities = set()
    for row in rows:
        partition = row["partition"]
        partitions.add(partition)
        if row["id"] in identities:
            raise ValueError(f"Duplicate reviewed instance: {row['id']}")
        identities.add(row["id"])
        scene = (row.get("dataset", "hope"), row["scene"])
        for key in (("scene", scene), ("image", row["image_sha256"])):
            if owners.setdefault(key, partition) != partition:
                raise ValueError(f"Shared {key[0]} across partitions: {key[1]}")
    if partitions != {"train", "validation", "test"}:
        raise ValueError("The split must contain training, validation, and test examples")


def fit(device, epochs, labels, experiment, base=BASE):
    report_path = experiment / "frozen-hope-split.json"
    partition = json.loads(report_path.read_bytes())
    _validate_split(partition["rows"])
    examples = {name: _examples([r for r in partition["rows"] if r["partition"] == name], labels)
                for name in ("train", "validation", "test")}
    if sha256(base.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Frozen V2 checksum changed")
    torch.manual_seed(89003)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        limit = min(1., (640 * 1024 ** 2) / torch.cuda.get_device_properties(device).total_memory)
        torch.cuda.set_per_process_memory_fraction(limit, device)
    rng = np.random.default_rng(5092)
    checkpoint = experiment / "edge-hope-pilot.pt"
    original = load_edge_model(base, device)
    learner = load_edge_model(base, device)
    model = learner.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=.001)
    replay = _dataset(9351081, 640, "v2")
    synthetic_test = torch.utils.data.DataLoader(_dataset(4850791, 544, "v2"), batch_size=24)
    source_baseline = _evaluate(original.model, synthetic_test, device, THRESHOLD)
    real_counts = Counter(example[5] for example in examples["train"])
    if not real_counts[True] or not real_counts[False]:
        raise ValueError("The real training split needs visible and fully occluded cases")
    began, history, best = perf_counter(), [], None
    for epoch in range(1, epochs + 1):
        running = []
        model.train()
        for index in rng.permutation(len(replay)).reshape(-1, 16):
            synth_images, synth_targets, synth_visible = [field[index] for field in replay.tensors]
            chosen = rng.choice(len(examples["train"]), size=8, replace=True)
            augmentations = []
            viz = []
            for idx in chosen:
                sample = examples["train"][int(idx)]
                augmentations.append(_augment(sample[3], sample[4], rng))
                viz.append(sample[5])
            real_images, real_targets = zip(*augmentations, strict=True)
            images = torch.cat((synth_images, torch.from_numpy(np.stack(real_images))))
            points = torch.cat((synth_targets, torch.from_numpy(np.stack(real_targets))))
            flags = torch.cat((synth_visible, torch.tensor(viz, dtype=torch.float32)))
            maps, score = model(images.to(device).float() / 255)
            loss = _loss(maps, score, points.to(device), flags.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running.append(float(loss.detach()))
        model.eval()
        validation = evaluate(examples["validation"], learner.predict)
        # Keep the same synthetic guard split as a training-independent
        # reference. Epoch selection itself sees only the real validation set.
        selection = (-validation["invalid_proposals"], validation["correct_within_5pct"],
                     -(validation["median_proposed_worst_crop_fraction"] if
                       validation["median_proposed_worst_crop_fraction"] is not None else 1.0))
        history.append({"epoch": epoch, "train_loss": float(np.mean(running)),
                        "validation": {k: v for k, v in validation.items() if k != "rows"}})
        print(json.dumps(history[-1], allow_nan=False), flush=True)
        if best is None or selection > best:
            best, best_epoch = selection, epoch
            torch.save({"format": FORMAT, "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                        "visibility_threshold": THRESHOLD}, checkpoint)
    final = load_edge_model(checkpoint, device)
    synthetic_after = _evaluate(final.model, synthetic_test, device, THRESHOLD)
    held_out = examples["test"]
    outcomes = {"stock": evaluate(held_out, locate_measurement_edges),
                "v2": evaluate(held_out, original.predict), "fine_tuned": evaluate(held_out, final.predict)}
    training_sources = Counter(example[0].get("dataset", "hope") for example in examples["train"])
    report = {"status": "trained", "scope": "Visible-mask conditioned edge proposals without measured heights",
              "split_scope": "Scene-disjoint. Held-out carton IDs are excluded as labeled targets; visibility in "
                             "training and validation background depends on the frozen split.",
              "split_sha256": sha256(report_path.read_bytes()).hexdigest(), "v2_sha256": BASE_HASH,
              "new_checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(), "device": str(device),
              "distinct_real_train_rows": len(examples["train"]), "real_training_sources": dict(training_sources),
              "objectron_training_lineage": partition.get("objectron_augmentation_lineage"),
              "training_steps": epochs * 40,
              "synthetic_samples_per_epoch": 640, "augmented_real_draws_per_epoch": 320,
              "selected_epoch": best_epoch, "visibility_threshold": THRESHOLD, "history": history,
              "held_out_real": outcomes, "synthetic_guard": {"v2": source_baseline, "fine_tuned": synthetic_after},
              "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None,
              "elapsed_seconds": perf_counter() - began}
    json_write(experiment / "finished-hope-edge-training.json", report)
    print(json.dumps({name: {k: v for k, v in values.items() if k != "rows"} for name, values in outcomes.items()},
                     indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--curation", type=Path)
    parser.add_argument("--labels", type=Path, default=EXPERIMENT / "hope-labels")
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--base-checkpoint", type=Path, default=BASE, help="Path to the frozen V2 weights")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.curation:
        curate(args.curation, args.labels, args.experiment)
    if args.train:
        fit(torch.device(args.device), args.epochs, args.labels, args.experiment, args.base_checkpoint)
