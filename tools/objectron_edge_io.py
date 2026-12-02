"""Read the Objectron Sequence fields used by the local edge-label experiment."""

from collections import defaultdict
import os
import struct

import cv2
import numpy as np


def _varint(blob, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(blob):
            raise ValueError("Truncated Objectron varint")
        byte = blob[offset]
        offset += 1
        value |= (byte & 0x7f) << shift
        if not byte & 0x80:
            return value, offset
    raise ValueError("Invalid Objectron varint")


def _fields(blob):
    output = defaultdict(list)
    offset = 0
    while offset < len(blob):
        tag, offset = _varint(blob, offset)
        number, wire = divmod(tag, 8)
        if not number:
            raise ValueError("Invalid Objectron field number")
        if wire == 0:
            value, offset = _varint(blob, offset)
        else:
            if wire == 2:
                size, offset = _varint(blob, offset)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError(f"Unexpected Objectron wire type {wire}")
            if offset + size > len(blob):
                raise ValueError("Truncated Objectron message")
            value = blob[offset:offset + size]
            offset += size
            if wire in (1, 5):
                value, = struct.unpack("<d" if wire == 1 else "<f", value)
        output[number].append(value)
    return output


def _one(fields, number, default=None):
    return fields[number][0] if fields.get(number) else default


def read_keypoint_sequence(path):
    """Parse projected cuboid points by video frame according to the official schema."""
    root = _fields(path.read_bytes())
    instances = {_one(_fields(raw), 1, 0) for raw in root[1]}
    photos = {}
    for frame_data in root[2]:
        fields = _fields(frame_data)
        identifier = _one(fields, 1, 0)
        if identifier in photos:
            raise ValueError("Duplicate Objectron frame number")
        photos[identifier] = {}
        for instance_data in fields.get(2, ()):
            instance = _fields(instance_data)
            points = {}
            for value in instance.get(2, ()):
                keypoint = _fields(value)
                xy = _fields(_one(keypoint, 3, b""))
                points[_one(keypoint, 1, 0)] = [_one(xy, 1, 0.), _one(xy, 2, 0.)]
            photos[identifier][_one(instance, 1, 0)] = points
    if not instances or not photos:
        raise ValueError("Objectron Sequence has no objects or frames")
    return instances, photos


def project_pixels(points, shape, rotation):
    if set(points) != set(range(9)):
        raise ValueError("Projected cuboid needs all eight corners and its center")
    u, v = np.array([points[index] for index in range(9)]).T
    uv = {"identity": (u, v), "cw": (1 - v, u), "ccw": (v, 1 - u), "180": (1 - u, 1 - v)}[rotation]
    return np.array(uv).T * np.array(shape[1::-1])


def projected_prompt_box(points, image_shape):
    corners = points[1:]
    margin = np.maximum(3, .025 * np.ptp(corners, axis=0))
    extent = np.array(image_shape[1::-1])
    return tuple(np.r_[np.maximum(0, corners.min(axis=0) - margin),
                       np.minimum(extent, corners.max(axis=0) + margin)].tolist())


def load_video_frames(path, numbers):
    """Decode original video pixels in order using the clip's orientation metadata."""
    if not numbers or min(numbers) < 0:
        raise ValueError("Select at least one nonnegative video frame")
    video = cv2.VideoCapture(os.path.relpath(path))
    if not video.isOpened():
        raise ValueError(f"Could not open Objectron movie {path.name}")
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = {}
    try:
        for index in range(max(numbers) + 1):
            ok, image = video.read()
            if not ok:
                raise ValueError(f"Objectron decode stopped at frame {index}")
            if index in numbers:
                frames[index] = image
    finally:
        video.release()
    return frames, count
