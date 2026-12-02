"""Score the experimental SUN mask head and the project SAM 2 on identical crops."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from src.markerless_hf import HuggingFaceBackend
from tools.train_sun_rgbd_observations import CLASSES, _model, _prepare


def main():
    import torch

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--segmenter-model", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = _model().to(args.device)
    model_path = args.run / "sun_rgbd_observations.pt"
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    training = json.loads((args.run / "metrics.json").read_bytes())
    model_sha = sha256(model_path.read_bytes()).hexdigest()
    if model_sha != training["checkpoint_sha256"]:
        raise ValueError("Checkpoint does not match the training report")
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    data, manifest = _prepare(args.dataset_root, args.metadata, checkpoint["input_size"],
                              training["seed"], training.get("max_images_per_split", 0))
    if manifest != json.loads((args.run / "split.json").read_bytes()):
        raise ValueError("Rebuilt labels, image hashes or crops do not match the frozen training split")
    crops, masks, categories, *_ = data["test"]
    instance_sources = [
        {"image": row["image"], "image_sha256": row["sha256"], "labels_sha256": row["labels_sha256"], **instance}
        for row in manifest["test"] for instance in row["instances"]
    ]
    rng = np.random.default_rng(410)
    groups = [np.flatnonzero(categories == index) for index in range(len(CLASSES))]
    indices = np.concatenate([rng.choice(group, min(len(group), 12), replace=False) for group in groups])
    with torch.inference_mode():
        inputs = torch.from_numpy(crops[indices]).to(args.device, torch.float32).permute(0, 3, 1, 2) / 255
        trained = (model(inputs)[0] > 0).cpu().numpy()
    backend = HuggingFaceBackend(device=args.device, segmenter_model=args.segmenter_model)
    measurements = []
    for index, prediction in zip(indices, trained):
        crop, target = crops[index], masks[index].astype(bool)
        x, y, width, height = cv2.boundingRect(np.ascontiguousarray(crop[..., 3]))
        stock = backend.segment(np.ascontiguousarray(crop[..., :3]), (x, y, x+width, y+height))
        measurements.append({
            "test_index": int(index), **instance_sources[index],
            "sun_model_iou": float((prediction & target).sum() / (prediction | target).sum()),
            "sam2_iou": float((stock & target).sum() / (stock | target).sum()),
        })
    averages = {key: float(np.mean([row[key] for row in measurements]))
                for key in ("sun_model_iou", "sam2_iou")}
    report = {"scope": "Fixed balanced SUN holdout subset. Both models use identical resized RGB crops and box prompts.",
              **averages, "checkpoint_sha256": model_sha, "segmenter": backend.metadata["segmenter"],
              "seed": 410, "cases": measurements}
    (args.run / "sam2-comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(averages, flush=True)


if __name__ == "__main__":
    main()
