"""Prepare opt-in real photos and portable synthetic examples for the local app."""

import argparse
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from tools.generate_synthetic import generate_manual_scene, generate_mixed_object_scene, generate_scenes


DEFAULT_OUTPUT = Path("results/classroom-demo/app-samples")


def scene_height_cm(scene, name):
    _, height = (scene / name).read_text(encoding="utf-8").split()
    centimeters = float(height) * 100
    if not math.isfinite(centimeters) or centimeters <= 0:
        raise ValueError(f"Invalid measured height in {scene / name}")
    return round(centimeters, 8)


def require_unmarked(photo):
    image = cv2.imdecode(np.frombuffer(photo.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode the sample photo: {photo}")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    _, marker_ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    if marker_ids is not None and marker_ids.size:
        raise ValueError(f"Expected an unmarked sample but found ArUco markers: {photo}")


def sample(output, scene, identifier, title, mode, description, *, reference_cm=None, truth_cm=None):
    filename = f"{identifier}.jpg"
    photo = scene / "image.jpg"
    if mode != "aruco":
        require_unmarked(photo)
    copyfile(photo, output / filename)
    record = {
        "id": identifier,
        "filename": filename,
        "title": title,
        "mode": mode,
        "reference_height_cm": scene_height_cm(scene, "reference.txt") if reference_cm is None else reference_cm,
        "truth_height_cm": scene_height_cm(scene, "truth.txt") if truth_cm is None else truth_cm,
        "description": description,
    }
    if mode == "markerless":
        record.update(reference="right cardboard box", target="left cardboard box")
    return record


def prepare_samples(output, captured_root=None, markerless_root=None):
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

    if markerless_root is not None:
        markerless_root = Path(markerless_root)
        # These three unmarked captures use the same 20.58 cm right box and 30.76 cm left box.
        unmarked_captures = (
            ("take-07", "manual-box-top", "实拍 · 用箱顶四角标注", "manual",
             "先顺时针点左侧大箱的顶面四角，再点右侧参考箱、左侧目标箱各自的脚和顶。"),
            ("take-02", "markerless-oblique", "实拍 · 斜视白板纸箱", "markerless",
             "右侧小箱为参考物，左侧大箱为目标物。已填写可区分两箱的描述。"),
            ("take-06", "markerless-front", "实拍 · 正面白板纸箱", "markerless",
             "用自动识别测另一拍摄视角的纸箱。右侧小箱为参考，左侧大箱为目标。"),
        )
        for folder, identifier, title, mode, description in unmarked_captures:
            entries.append(sample(output, markerless_root / folder, identifier, title, mode, description,
                                  reference_cm=20.58, truth_cm=30.76))

    with TemporaryDirectory(prefix="measurement-samples-") as directory:
        scenes = generate_scenes(directory)
        synthetic = (
            ("level_equal_depth", "synthetic-aligned", "合成 · 水平同深", "两个测量轴处于同一深度。"),
            ("pitched_staggered", "synthetic-perspective", "合成 · 俯拍错位", "目标在较远位置，透视会压缩像素高度。"),
            ("missing_marker", "synthetic-missing", "合成 · 缺失顶标", "目标顶标 ID 7 缺失，程序应拒测。"),
        )
        for scene, identifier, title, description in synthetic:
            entries.append(sample(output, scenes[scene], identifier, title, "aruco", description))
        manual = generate_manual_scene(directory)
        entries.append(sample(output, manual, "synthetic-manual", "合成 · 无纸标两箱", "manual",
                              "顺时针点底板的四个角。左箱为参考，右箱为目标，各点一条竖棱的脚和顶。"))
        tagged_objects = generate_mixed_object_scene(directory, tagged=True)
        entries.append(sample(output, tagged_objects, "synthetic-aruco-book-bottle", "合成 · 立放书本与瓶子", "aruco",
                              "用 20 cm 的书作参考。瓶旁的竖直标架与瓶盖顶等高，脚标和顶标的取点竖直对齐。"))
        manual_objects = generate_mixed_object_scene(directory, tagged=False)
        entries.append(sample(output, manual_objects, "synthetic-manual-book-can", "合成 · 立放书本与直壁圆罐", "manual",
                              "顺时针点底板四角。参考书取同一条外棱的底和顶，目标圆罐取同一侧直线轮廓的底和顶。"))

    manifest = output / "manifest.json"
    manifest.write_bytes((json.dumps({"samples": entries}, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--captured-root", type=Path, help="Optional local a2/a4/a5/a6 scene bundle directory")
    parser.add_argument("--markerless-root", type=Path, help="Optional local unmarked white-board takes 02/06/07")
    args = parser.parse_args(argv)
    manifest = prepare_samples(args.output, args.captured_root, args.markerless_root)
    print(f"Prepared example photos in {manifest.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
