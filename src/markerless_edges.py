"""Find plausible tip/base pairs on visible, approximately vertical object edges."""

from dataclasses import dataclass, field
from itertools import combinations
from math import ceil

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class _Segment:
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    direction: NDArray[np.float64] = field(init=False)
    length: float = field(init=False)

    def __post_init__(self):
        delta = self.end - self.start
        length = float(np.linalg.norm(delta))
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "direction", delta / length)

    def points(self, positions):
        return self.start + np.asarray(positions)[..., None] * self.direction


@dataclass(frozen=True, eq=False)
class _Junction:
    point: NDArray[np.float64]
    boundary: _Segment
    mask_support: float
    score: float


def _cross(first, second):
    return first[0] * second[1] - first[1] * second[0]


def _sample(mask, points):
    x, y = np.rint(points).astype(int).T
    height, width = mask.shape
    valid = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    return valid & mask[y.clip(0, height - 1), x.clip(0, width - 1)].astype(bool)


def _upright_axes(segments, near_boundary, tolerance, height):
    upright = sorted(
        (segment for segment in segments if segment.direction[1] >= 0.70),
        key=lambda segment: segment.start[1],
    )
    for segment in upright:
        yield segment, (segment,)

    # A short loss of image contrast on the same visible contour can split a
    # line in two. Keep both observed fragments and require silhouette support
    # for the entire joined axis, including the gap.
    maximum_gap = min(12, 0.075 * height)
    maximum_offset = min(2.5, tolerance / 2)
    for upper, lower in combinations(upright, 2):
        if not 0 <= lower.start[1] - upper.end[1] <= maximum_gap:
            continue
        if abs(_cross(upper.direction, lower.direction)) > 0.05:
            continue
        axis = _Segment(upper.start, lower.end)
        if not 0 <= (lower.start - upper.end) @ axis.direction <= maximum_gap:
            continue
        if max(abs(_cross(point - axis.start, axis.direction)) for point in (upper.end, lower.start)) > maximum_offset:
            continue
        samples = axis.points(np.concatenate((
            np.linspace(0, axis.length, 24),
            np.linspace((upper.end - axis.start) @ axis.direction, (lower.start - axis.start) @ axis.direction, 8),
        )))
        if _sample(near_boundary, samples).all():
            yield axis, (upper, lower)


def _continues_outside(point, outward, segments, foreground, tolerance, minimum_arm):
    samples = point + np.linspace(tolerance, minimum_arm, 8)[:, None] * outward
    if np.mean(~_sample(foreground, samples)) < 0.75:
        return False
    for segment in segments:
        if abs(_cross(segment.direction, outward)) > 0.12:
            continue
        if abs(_cross(segment.start - point, segment.direction)) > tolerance:
            continue
        first, last = sorted(((segment.start - point) @ outward, (segment.end - point) @ outward))
        if first <= tolerance and last >= minimum_arm:
            return True
    return False


def _find_junction(vertical, boundaries, foreground, near_boundary, tolerance, minimum_arm, *, is_top):
    inward = vertical.direction if is_top else -vertical.direction
    endpoint_position = 0 if is_top else vertical.length
    best = None
    for boundary in boundaries:
        cross = _cross(vertical.direction, boundary.direction)
        if abs(cross) < 0.75:
            continue
        offset = boundary.start - vertical.start
        position = _cross(offset, boundary.direction) / cross
        distance = abs(position - endpoint_position)
        if distance > 2 * tolerance:
            continue
        boundary_position = _cross(offset, vertical.direction) / cross
        if not -tolerance <= boundary_position <= boundary.length + tolerance:
            continue

        point = vertical.points(position)
        for direction, reach in ((-1, boundary_position), (1, boundary.length - boundary_position)):
            if reach < minimum_arm:
                continue
            # Look away from the corner where a second mask edge could affect the samples.
            arm = min(reach, 2 * minimum_arm)
            samples = boundary.points(boundary_position + direction * np.linspace(0.3 * arm, arm, 12))
            probe = inward * (2 * tolerance + 1)
            mask_support = float(np.mean(
                _sample(near_boundary, samples)
                & _sample(foreground, samples + probe)
                & ~_sample(foreground, samples - probe)
            ))
            if mask_support < 0.75:
                continue

            # A T-junction can indicate an occlusion. The line detector may
            # split its transverse edge at the mask because contrast changes.
            if _continues_outside(
                point, -direction * boundary.direction, boundaries, foreground, tolerance, minimum_arm,
            ):
                continue

            score = mask_support * (1 - distance / (4 * tolerance))
            if best is None or score > best.score:
                best = _Junction(point, boundary, mask_support, score)
    return best


def _failure(status, message):
    return {"status": status, "message": message, "candidates": [], "selected": None}


def _segment_coordinates(segment, origin):
    return [(segment.start + origin).tolist(), (segment.end + origin).tolist()]


def locate_measurement_edges(image: NDArray[np.uint8], mask: NDArray[np.bool_]) -> dict:
    """Return ranked line intersections in full-image coordinates as JSON data.

    The input is a BGR image and the full-image mask for one object. Each
    candidate joins a supported top and base of a common image line. The
    evidence retains the observed image segment or its two collinear fragments.
    `selected` is the first ranked candidate. A global vertical direction and
    a common supporting plane still need to be checked before using the pair.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or image.size == 0 or not isinstance(mask, np.ndarray)
            or mask.shape != image.shape[:2] or mask.dtype != np.bool_):
        return _failure("invalid_input", "Provide a uint8 BGR image and a matching boolean object mask.")
    if not mask.any():
        return _failure("insufficient_edge_evidence", "The object mask contains no foreground.")

    foreground = mask.astype(np.uint8)
    left, top, width, height = cv2.boundingRect(foreground)
    image_height, image_width = mask.shape
    if left == 0 or top == 0 or left + width == image_width or top + height == image_height:
        return _failure("cropped_object", "The object mask reaches the image border. An endpoint may be cropped.")

    scale = min(width, height)
    tolerance = float(np.clip(0.022 * scale, 3, 16))
    minimum_arm = float(np.clip(0.08 * scale, 8, 30))
    padding = ceil(max(4 * tolerance, 2 * minimum_arm))
    x0, y0 = max(0, left - padding), max(0, top - padding)
    x1, y1 = min(image_width, left + width + padding), min(image_height, top + height + padding)
    foreground = foreground[y0:y1, x0:x1]
    origin = np.array((x0, y0))
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    detected, *_ = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)
    segments = []
    if detected is not None:
        for points in detected.reshape(-1, 2, 2).astype(np.float64):
            start, end = points if points[0, 1] <= points[1, 1] else points[::-1]
            if np.linalg.norm(end - start) >= minimum_arm:
                segments.append(_Segment(start, end))

    radius = ceil(tolerance)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    near_foreground = cv2.dilate(foreground, kernel)
    silhouette = foreground - cv2.erode(foreground, None)
    near_boundary = cv2.dilate(silhouette, kernel)

    candidates = []
    for vertical, fragments in _upright_axes(segments, near_boundary, tolerance, height):
        if vertical.end[1] - vertical.start[1] < max(16, 0.40 * height):
            continue
        samples = vertical.points(np.linspace(0, vertical.length, 24))
        if (vertical_support := float(np.mean(_sample(near_foreground, samples)))) < 0.92:
            continue
        top_junction = _find_junction(
            vertical, segments, foreground, near_boundary, tolerance, minimum_arm, is_top=True,
        )
        base_junction = _find_junction(
            vertical, segments, foreground, near_boundary, tolerance, minimum_arm, is_top=False,
        )
        if top_junction is None or base_junction is None:
            continue
        endpoints = np.array((top_junction.point, base_junction.point)) + origin
        if not np.all((endpoints >= 0) & (endpoints < (image_width, image_height))):
            continue
        span = base_junction.point[1] - top_junction.point[1]
        if span < max(16, 0.40 * height):
            continue
        boundary_support = float(np.mean(_sample(near_boundary, samples)))
        score = (top_junction.score + base_junction.score + min(1, span / height) + boundary_support) / 4
        observed_fraction = min(1, sum(fragment.length for fragment in fragments) / vertical.length)
        candidates.append({
            "top": endpoints[0].tolist(),
            "base": endpoints[1].tolist(),
            "direction": vertical.direction.tolist(),
            "score": float(score * observed_fraction),
            "evidence": {
                "vertical_segment": _segment_coordinates(vertical, origin),
                "vertical_segments": [_segment_coordinates(fragment, origin) for fragment in fragments],
                "top_boundary_segment": _segment_coordinates(top_junction.boundary, origin),
                "base_boundary_segment": _segment_coordinates(base_junction.boundary, origin),
                "vertical_mask_support": vertical_support,
                "top_boundary_mask_support": top_junction.mask_support,
                "base_boundary_mask_support": base_junction.mask_support,
            },
        })

    candidates.sort(key=lambda candidate: (-candidate["score"], candidate["base"], candidate["top"]))
    if not candidates:
        return _failure(
            "insufficient_edge_evidence",
            "No visible upright image segment has independently supported top and base boundary intersections.",
        )
    return {
        "status": "ok",
        "message": "Found plausible measurement edges. The vertical direction and support plane need verification.",
        "candidates": candidates,
        "selected": candidates[0],
    }
