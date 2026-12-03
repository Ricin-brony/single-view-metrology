"""Prepare opt-in real photos and portable synthetic examples for the local app."""

import argparse
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from tools.generate_synthetic import generate_scenes


DEFAULT_OUTPUT = Path("results/classroom-demo/app-samples")


def scene_height_cm(scene, name):
    _, height = (scene / name).read_text(encoding="utf-8").split()
    centimeters = float(height) * 100
    if not math.isfinite(centimeters) or centimeters <= 0:
        raise ValueError(f"Invalid measured height in {scene / name}")
    return round(centimeters, 8)


def sample(output, scene, identifier, title, mode, description, *, filename=None):
    filename = filename or f"{identifier}.jpg"
    photo = output / filename
    copyfile(scene / "image.jpg", photo)
    return {
        "id": identifier,
        "filename": filename,
        "title": title,
        "mode": mode,
        "reference_height_cm": scene_height_cm(scene, "reference.txt"),
        "truth_height_cm": scene_height_cm(scene, "truth.txt"),
        "description": description,
    }


def prepare_samples(output, captured_root=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    if captured_root is not None:
        captured_root = Path(captured_root)
        captures = (
            ("a4", "real-aligned", "实拍 · 前脸对齐", "两箱前脸对齐，作为深度对照。"),
            ("a5", "real-near", "实拍 · 目标更近", "目标箱比对齐位置约向前 3.9 cm。"),
            ("a6", "real-far", "实拍 · 目标更远", "目标箱比对齐位置约向后 4.4 cm。"),
            ("a2", "real-missing", "实拍 · 纸标拒测", "参考箱脚标 ID 4 未被检出，用于展示拒测。"),
        )
        for folder, identifier, title, description in captures:
            entries.append(sample(output, captured_root / folder, identifier, title, "aruco", description))
        entries.append(sample(output, captured_root / "a4", "real-manual", "实拍 · 人工点选",
                              "manual", "可依次点四个平铺纸标的中心，再点两件箱子的同一竖棱顶脚。",
                              filename="real-aligned.jpg"))

    with TemporaryDirectory(prefix="measurement-samples-") as directory:
        scenes = generate_scenes(directory)
        synthetic = (
            ("level_equal_depth", "synthetic-aligned", "合成 · 水平同深", "aruco", "两个测量轴处于同一深度。"),
            ("pitched_staggered", "synthetic-perspective", "合成 · 俯拍错位", "aruco", "目标在较远位置，透视会压缩像素高度。"),
            ("missing_marker", "synthetic-missing", "合成 · 缺失顶标", "aruco", "目标顶标 ID 7 缺失，程序应拒测。"),
            ("pitched_staggered", "synthetic-manual", "合成 · 人工点选", "manual", "可点四个平铺纸标的中心，以及顶脚小纸标的测量角。"),
        )
        for scene, identifier, title, mode, description in synthetic:
            entries.append(sample(output, scenes[scene], identifier, title, mode, description,
                                  filename="synthetic-perspective.jpg" if mode == "manual" else None))

    manifest = output / "manifest.json"
    manifest.write_bytes((json.dumps({"samples": entries}, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--captured-root", type=Path, help="Optional local a2/a4/a5/a6 scene bundle directory")
    args = parser.parse_args(argv)
    manifest = prepare_samples(args.output, args.captured_root)
    print(f"Prepared example photos in {manifest.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
