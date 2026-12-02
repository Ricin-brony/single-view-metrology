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
    second_boundary: _Segment | None = None


def _cross(first, second):
    return first[0] * second[1] - first[1] * second[0]


def _sample(mask, points):
    x, y = np.rint(points).astype(int).T
    height, width = mask.shape
    valid = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    return valid & mask[y.clip(0, height - 1), x.clip(0, width - 1)].astype(bool)


def _detect_segments(gray, minimum_length, *, sampling_step=1):
    height, width = gray.shape
    if sampling_step == 1:
        sampled = gray
    else:
        size = (ceil(width / sampling_step), ceil(height / sampling_step))
        sampled = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    if min(sampled.shape) < 8:
        return []
    detected, *_ = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(sampled)
    if detected is None:
        return []
    scale = np.array((width / sampled.shape[1], height / sampled.shape[0]))
    segments = []
    for points in detected.reshape(-1, 2, 2).astype(float) * scale:
        start, end = points if points[0, 1] <= points[1, 1] else points[::-1]
        if np.linalg.norm(end - start) >= minimum_length:
            segments.append(_Segment(start, end))
    return segments


def _image_gradient(gray, sigma):
    softened = cv2.GaussianBlur(gray, (0, 0), sigma)
    scale = 0.125 * sigma / 1.15
    return np.stack((cv2.Sobel(softened, cv2.CV_32F, 1, 0, scale=scale),
                     cv2.Sobel(softened, cv2.CV_32F, 0, 1, scale=scale)), axis=-1)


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


def _joined_axes(segments, tolerance, height):
    upright = [line for line in segments if line.direction[1] >= 0.70 and line.length >= 0.06 * height]
    maximum_gap = float(np.clip(0.020 * height, 10, 28))
    maximum_offset = float(np.clip(0.50 * tolerance, 1.5, 8))
    emitted = set()
    for seed in sorted(upright, key=lambda line: -line.length):
        intervals = []
        for line in upright:
            if abs(_cross(seed.direction, line.direction)) > 0.05:
                continue
            offsets = np.array((line.start, line.end)) - seed.start
            if max(abs(_cross(point, seed.direction)) for point in offsets) > maximum_offset:
                continue
            start, end = offsets @ seed.direction
            intervals.append((start, end, line))
        intervals.sort(key=lambda interval: interval[0])
        run = []
        end = -np.inf
        for first, last, line in intervals:
            if first - end > maximum_gap:
                if any(item[2] is seed for item in run):
                    break
                run = []
            run.append((first, last, line))
            end = max(end, last)
        if len(run) < 2:
            continue
        fragments = tuple(item[2] for item in run)
        identity = frozenset(fragments)
        if identity in emitted:
            continue
        emitted.add(identity)
        axis = _Segment(run[0][2].start, max(run, key=lambda item: item[1])[2].end)
        if max(abs(_cross(point - axis.start, axis.direction)) for line in fragments
               for point in (line.start, line.end)) > maximum_offset:
            continue
        yield axis, fragments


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


def _find_junction(vertical, boundaries, gradient, foreground, near_boundary, tolerance, minimum_arm, *, is_top,
                   acute_base=False):
    inward = vertical.direction if is_top else -vertical.direction
    endpoint_position = 0 if is_top else vertical.length
    best = None
    for boundary in boundaries:
        cross = _cross(vertical.direction, boundary.direction)
        acute = abs(cross) < 0.75
        if acute and (not acute_base or abs(cross) < 0.55):
            continue
        offset = boundary.start - vertical.start
        position = _cross(offset, boundary.direction) / cross
        distance = abs(position - endpoint_position)
        if distance > 2 * tolerance:
            continue
        boundary_position = _cross(offset, vertical.direction) / cross
        if not -tolerance <= boundary_position <= boundary.length + tolerance:
            continue
        if acute and (distance > tolerance
                      or min(abs(boundary_position), abs(boundary_position - boundary.length)) > tolerance):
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
            if mask_support < (0.90 if acute else 0.75):
                continue

            # A T-junction can indicate an occlusion. The line detector may
            # split its transverse edge at the mask because contrast changes.
            outward = -direction * boundary.direction
            if (_continues_outside(point, outward, boundaries, foreground, tolerance, minimum_arm)
                    or _contrast_continues_outside(point, outward, gradient, foreground, tolerance, minimum_arm)):
                continue

            score = mask_support * (1 - distance / (4 * tolerance))
            if best is None or score > best.score:
                best = _Junction(point, boundary, mask_support, score)
    return best


def _failure(status, message):
    return {"status": status, "message": message, "candidates": [], "selected": None}


def _segment_coordinates(segment, origin):
    return [(segment.start + origin).tolist(), (segment.end + origin).tolist()]


def _contrast_edge(side, gradient, foreground, near_boundary, tolerance):
    normal = np.array((-side.direction[1], side.direction[0]))
    samples = side.points(np.linspace(0.10, 0.90, 40) * side.length)
    offsets = np.arange(-ceil(tolerance), ceil(tolerance) + 1)
    probes = samples[:, None, :] + offsets[None, :, None] * normal
    height, width = foreground.shape
    x = np.rint(probes[..., 0]).astype(int).clip(0, width - 1)
    y = np.rint(probes[..., 1]).astype(int).clip(0, height - 1)
    contrast = gradient[y, x] @ normal
    # Follow a coherent intensity transition along the mask boundary. Text,
    # disconnected strokes and nearly uniform image regions should not trace it.
    weights = 1 - 0.45 * abs(offsets) / max(abs(offsets))
    columns = np.argmax(abs(contrast) * weights, axis=1)
    strengths = contrast[np.arange(samples.shape[0]), columns]
    strong = abs(strengths) >= 2.5
    locations = probes[np.arange(samples.shape[0]), columns]
    if np.count_nonzero(strong) < 0.80 * len(samples):
        return None
    dx, dy, px, py = cv2.fitLine(locations[strong].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    direction = np.array((dx, dy))
    if direction @ side.direction < 0:
        direction = -direction
    if abs(_cross(direction, side.direction)) > 0.08:
        return None
    anchor = np.array((px, py))
    residuals = abs((locations - anchor) @ np.array((-direction[1], direction[0])))
    inliers = strong & (residuals <= max(1.5, 0.32 * tolerance))
    if np.count_nonzero(inliers) < 0.75 * len(samples):
        return None
    if any(not np.any(group) for group in np.array_split(inliers, 8)):
        return None
    start, end = anchor + ((np.array((side.start, side.end)) - anchor) @ direction)[:, None] * direction
    fitted = _Segment(start, end)
    if np.mean(_sample(near_boundary, fitted.points(np.linspace(0.15, 0.85, 16) * fitted.length))) < 0.90:
        return None
    return fitted, float(np.mean(inliers))


def _contrast_continues_outside(point, outward, gradient, foreground, tolerance, minimum_arm):
    samples = point + np.linspace(tolerance, 2 * minimum_arm, 16)[:, None] * outward
    if np.mean(~_sample(foreground, samples)) < 0.85:
        return False
    normal = np.array((-outward[1], outward[0]))
    offsets = np.arange(-2, 3)
    probes = samples[:, None, :] + offsets[None, :, None] * normal
    height, width = foreground.shape
    x = np.rint(probes[..., 0]).astype(int)
    y = np.rint(probes[..., 1]).astype(int)
    valid = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    responses = (gradient[y.clip(0, height - 1), x.clip(0, width - 1)] @ normal) * valid
    return any(np.any(np.mean(sign * responses >= 2.5, axis=0) >= 0.85) for sign in (-1, 1))


def _crease_continues_above(axis, point, gradient, foreground, tolerance):
    distances = np.linspace(max(3, 0.70 * tolerance), max(9, 2.8 * tolerance), 16)
    samples = point - distances[:, None] * axis.direction
    if np.mean(_sample(foreground, samples)) < 0.85:
        return False
    normal = np.array((-axis.direction[1], axis.direction[0]))
    radius = max(2, ceil(0.40 * tolerance))
    probes = samples[:, None, :] + np.arange(-radius, radius + 1)[None, :, None] * normal
    height, width = foreground.shape
    x, y = np.rint(probes).astype(int).transpose(2, 0, 1)
    responses = gradient[y.clip(0, height - 1), x.clip(0, width - 1)] @ normal
    return any(np.any(np.mean(sign * responses >= 2.5, axis=0) >= 0.80) for sign in (-1, 1))


def _contour_junction(axial, tip, index, step, sides, supported, segments, gradient, foreground, near_boundary,
                      winding, tolerance, minimum_arm):
    for distance in range(1, len(sides)):
        neighbor_index = (index + step * distance) % len(sides)
        contour_side = sides[neighbor_index]
        near_tip = contour_side.start if step > 0 else contour_side.end
        if np.linalg.norm(near_tip - tip) > 5 * tolerance:
            break
        if supported[neighbor_index] is None:
            continue
        boundary, support = supported[neighbor_index]
        cross = _cross(axial.direction, boundary.direction)
        if step * cross * winding < 0.75:
            continue
        offset = _cross(boundary.start - axial.start, boundary.direction) / cross
        point = axial.points(offset)
        along_boundary = (point - boundary.start) @ boundary.direction
        boundary_tip = boundary.start if step > 0 else boundary.end
        away = step * boundary.direction
        if (np.linalg.norm(point - tip) > 2.5 * tolerance
                or not -5 * tolerance <= along_boundary <= boundary.length + 5 * tolerance
                or not _sample(near_boundary, point[None, :])[0]
                or _continues_outside(point, -away, segments, foreground, tolerance, minimum_arm)
                or _contrast_continues_outside(point, -away, gradient, foreground, tolerance, minimum_arm)):
            continue
        gap = np.linspace(point, boundary_tip, 10)
        if np.mean(_sample(near_boundary, gap)) >= 0.90:
            return point, boundary, support
    return None


def _contour_edges(gradient, foreground, near_boundary, segments, origin, tolerance, minimum_arm, height):
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(contour, 1.8 * tolerance, True).reshape(-1, 2).astype(float)
    if len(polygon) < 4:
        return []
    sides = [_Segment(start, end) for start, end in zip(polygon, np.roll(polygon, -1, axis=0), strict=True)]
    supported = [
        _contrast_edge(side, gradient, foreground, near_boundary, tolerance) if side.length >= minimum_arm else None
        for side in sides
    ]
    winding = np.sign(cv2.contourArea(contour, oriented=True))
    candidates = []
    for index, support in enumerate(supported):
        if support is None:
            continue
        axial, vertical_support = support
        if abs(axial.direction[1]) < 0.70 or abs(axial.end[1] - axial.start[1]) < max(16, 0.40 * height):
            continue
        junctions = []
        descending = axial.direction[1] > 0
        vertical = axial if descending else _Segment(axial.end, axial.start)
        for step, tip in ((-1, axial.start), (1, axial.end)):
            found = _find_junction(vertical, segments, gradient, foreground, near_boundary, tolerance, minimum_arm,
                                   is_top=(step < 0) == descending)
            if found is not None:
                junctions.append((found.point, found.boundary, found.mask_support))
                continue
            found = _contour_junction(axial, tip, index, step, sides, supported, segments, gradient, foreground,
                                      near_boundary, winding, tolerance, minimum_arm)
            if found is not None:
                junctions.append(found)
        if len(junctions) != 2:
            continue
        top, base = sorted(junctions, key=lambda junction: junction[0][1])
        candidates.append({
            "top": (top[0] + origin).tolist(),
            "base": (base[0] + origin).tolist(),
            "direction": (axial.direction * np.sign(axial.direction[1])).tolist(),
            "score": 0.85 * min(vertical_support, top[2], base[2]),
            "evidence": {
                "method": "image_contrast_along_silhouette",
                "vertical_segment": _segment_coordinates(axial, origin),
                "vertical_segments": [_segment_coordinates(axial, origin)],
                "top_boundary_segment": _segment_coordinates(top[1], origin),
                "base_boundary_segment": _segment_coordinates(base[1], origin),
                "vertical_mask_support": vertical_support,
                "top_boundary_mask_support": top[2],
                "base_boundary_mask_support": base[2],
            },
        })
    return candidates


def _top_rims(axis, segments, foreground, near_foreground, gradient, tolerance, minimum_arm):
    for boundary in segments:
        cross = _cross(axis.direction, boundary.direction)
        if abs(cross) < 0.20:
            continue
        offset = boundary.start - axis.start
        position = _cross(offset, boundary.direction) / cross
        along_boundary = _cross(offset, axis.direction) / cross
        maximum_gap = 4 * tolerance
        if abs(position) > 2.75 * tolerance or not -maximum_gap <= along_boundary <= boundary.length + maximum_gap:
            continue
        point = axis.points(position)
        for sign, reach in ((1, boundary.length - along_boundary), (-1, along_boundary)):
            if reach < 2 * minimum_arm or boundary.length - reach > minimum_arm:
                continue
            outward = sign * boundary.direction
            gap = max(0, reach - boundary.length)
            observed = boundary
            arm_point = point
            if gap > 2.75 * tolerance:
                traced = _contrast_edge(_Segment(point, point + reach * outward), gradient, foreground,
                                        near_foreground, tolerance)
                if traced is None:
                    continue
                observed, _ = traced
                cross = _cross(axis.direction, observed.direction)
                if abs(cross) < 0.20:
                    continue
                observed_position = _cross(observed.start - axis.start, observed.direction) / cross
                if abs(observed_position - position) > tolerance:
                    continue
                arm_point = axis.points(observed_position)
                outward = observed.direction
            steps = np.linspace(max(gap, 1.5 * tolerance), min(reach, 4 * minimum_arm), 16)
            samples = arm_point + steps[:, None] * outward
            support = float(np.mean(_sample(near_foreground, samples)
                                    & _sample(foreground, samples + axis.direction * (2 * tolerance + 1))))
            if support < 0.85:
                continue
            if (_continues_outside(arm_point, -outward, segments, foreground, tolerance, minimum_arm)
                    or _contrast_continues_outside(arm_point, -outward, gradient, foreground, tolerance, minimum_arm)):
                continue
            yield arm_point, observed, outward, support


def _top_face_junction(axis, segments, outline, gradient, foreground, near_boundary, near_foreground,
                       tolerance, minimum_arm):
    axis_boundary = _sample(near_boundary, axis.points(np.linspace(0.10, 0.85, 20) * axis.length)).mean() >= 0.90
    best = None
    for point, boundary, outward, support in _top_rims(
        axis, segments, foreground, near_foreground, gradient, tolerance, minimum_arm,
    ):
        if abs(_cross(axis.direction, outward)) < 0.60:
            continue
        above = point - np.linspace(1.5 * tolerance, 3.5 * tolerance, 8)[:, None] * axis.direction
        if (axis_boundary and _sample(near_boundary, point[None, :])[0]
                and np.mean(~_sample(near_boundary, above)) >= 0.75):
            junction = _Junction(point, boundary, support, 0.82 * support)
            if best is None or junction.score > best.score:
                best = junction
            continue
        # A front crease inside the mask needs a second observed rim. A mask
        # vertex proposes its direction, but the photo must support that rim
        # between the silhouette and the crease.
        for vertex in outline:
            arm = vertex - point
            length = np.linalg.norm(arm)
            if length < 3 * minimum_arm or arm @ axis.direction > 0.16 * axis.length:
                continue
            direction = arm / length
            if (_cross(axis.direction, direction) * _cross(axis.direction, outward) > -0.10
                    or abs(_cross(direction, outward)) < 0.25):
                continue
            tracked = _contrast_edge(_Segment(point, vertex), gradient, foreground, near_foreground, tolerance)
            if tracked is None:
                continue
            second, second_support = tracked
            cross = _cross(axis.direction, second.direction)
            offset = _cross(second.start - axis.start, second.direction) / cross
            common = axis.points(offset)
            error = np.linalg.norm(common - point)
            if error > 1.25 * tolerance or not _sample(near_boundary, second.end[None, :])[0]:
                continue
            joined = (point + common) / 2
            if _crease_continues_above(axis, joined, gradient, foreground, tolerance):
                continue
            extent = min(1, min(boundary.length, second.length) / (0.30 * axis.length))
            score = 0.90 * min(support, second_support) * (1 - error / (4 * tolerance)) + 0.08 * extent
            junction = _Junction(joined, boundary, min(support, second_support), score, second)
            if best is None or junction.score > best.score:
                best = junction
    return best


def _line_candidates(axes, segments, gradient, foreground, near_boundary, near_foreground, origin, tolerance,
                     minimum_arm, height, *, outline=None, recover_acute_base=False):
    candidates = []
    for vertical, fragments in axes:
        axial_span = vertical.end[1] - vertical.start[1]
        if vertical.direction[1] < 0.70 or axial_span < max(16, 0.40 * height):
            continue
        samples = vertical.points(np.linspace(0, vertical.length, 24))
        if (vertical_support := float(np.mean(_sample(near_foreground, samples)))) < 0.92:
            continue
        base = _find_junction(vertical, segments, gradient, foreground, near_boundary, tolerance, minimum_arm,
                              is_top=False)
        # At strong oblique views the visible bottom rim can project at an
        # acute angle to the upright. Recover it only for a long silhouette
        # with an independently located ordinary top junction.
        boundary_support = float(np.mean(_sample(near_boundary, samples)))
        if base is None and not (recover_acute_base and axial_span >= 0.65 * height and boundary_support >= 0.92):
            continue
        top = _find_junction(vertical, segments, gradient, foreground, near_boundary, tolerance, minimum_arm,
                             is_top=True)
        acute_base = base is None
        if acute_base:
            if top is None:
                continue
            base = _find_junction(vertical, segments, gradient, foreground, near_boundary, tolerance, minimum_arm,
                                  is_top=False, acute_base=True)
            if base is None:
                continue
        top_face = top is None and outline is not None
        if top_face:
            top = _top_face_junction(vertical, segments, outline, gradient, foreground, near_boundary,
                                     near_foreground, tolerance, minimum_arm)
        if top is None:
            continue
        span = base.point[1] - top.point[1]
        if span < max(16, 0.40 * height):
            continue
        score = (top.score + base.score + min(1, span / height) + boundary_support) / 4
        observed_fraction = min(1, sum(fragment.length for fragment in fragments) / vertical.length)
        evidence = {
            "vertical_segment": _segment_coordinates(vertical, origin),
            "vertical_segments": [_segment_coordinates(fragment, origin) for fragment in fragments],
            "top_boundary_segment": _segment_coordinates(top.boundary, origin),
            "base_boundary_segment": _segment_coordinates(base.boundary, origin),
            "vertical_mask_support": vertical_support,
            "top_boundary_mask_support": top.mask_support,
            "base_boundary_mask_support": base.mask_support,
        }
        if acute_base:
            evidence["method"] = "observed_acute_base_corner"
        if top_face:
            evidence["method"] = "observed_top_face_rim"
        if top.second_boundary is not None:
            evidence["method"] = "observed_top_face_corner"
            evidence["second_top_boundary_segment"] = _segment_coordinates(top.second_boundary, origin)
        candidates.append({
            "top": (top.point + origin).tolist(),
            "base": (base.point + origin).tolist(),
            "direction": vertical.direction.tolist(),
            "score": float(score * observed_fraction),
            "evidence": evidence,
        })
    return candidates


def _recover_lines(gray, segments, foreground, near_boundary, near_foreground, origin, tolerance, minimum_arm, height,
                   *, recover_acute_base, owned_candidates):
    coarse = _detect_segments(gray, minimum_arm, sampling_step=2)
    detected = segments + coarse
    gradient = _image_gradient(gray, float(np.clip(0.003 * height, 1.45, 2.5)))
    contour_candidates = owned_candidates(_contour_edges(
        gradient, foreground, near_boundary, detected, origin, tolerance, minimum_arm, height,
    ))
    if contour_candidates:
        return contour_candidates, detected
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    outline = cv2.approxPolyDP(contour, 1.8 * tolerance, True).reshape(-1, 2).astype(float)
    tracked = []
    for start, end in zip(outline, np.roll(outline, -1, axis=0), strict=True):
        if np.linalg.norm(end - start) < minimum_arm:
            continue
        axis = _Segment(start, end) if start[1] <= end[1] else _Segment(end, start)
        boundary = _contrast_edge(axis, gradient, foreground, near_boundary, tolerance)
        if boundary is not None:
            tracked.append(boundary[0])
    axes = [(line, (line,)) for line in detected + tracked]
    axes.extend(_joined_axes(detected, tolerance, height))
    candidates = owned_candidates(_line_candidates(
        axes, detected + tracked, gradient, foreground, near_boundary, near_foreground,
        origin, tolerance, minimum_arm, height, outline=outline,
    ))
    if not candidates and recover_acute_base:
        candidates = owned_candidates(_line_candidates(
            axes, detected + tracked, gradient, foreground, near_boundary, near_foreground,
            origin, tolerance, minimum_arm, height, recover_acute_base=True,
        ))
    return candidates, detected


def _borrowed_outline(candidate, near_neighbor_boundary, neighbor_origin, tolerance):
    top = np.asarray(candidate["top"]) - neighbor_origin
    base = np.asarray(candidate["base"]) - neighbor_origin
    axis = base - top
    length = np.linalg.norm(axis)
    # Leave room for uncertainty around a real common endpoint. A short
    # coincident boundary or an adjacent object alone cannot veto the edge.
    start = max(0.04 * length, 1.5 * tolerance)
    end = 0.20 * length
    if end - start < tolerance:
        return False
    shaft = top + np.linspace(0.05, 0.95, 33)[:, None] * axis
    if np.mean(_sample(near_neighbor_boundary, shaft)) < 0.85:
        return False
    extension = base + np.linspace(start, end, 33)[:, None] * (axis / length)
    return np.mean(_sample(near_neighbor_boundary, extension)) >= 0.85


def _valid_candidates(candidates, image_bounds):
    valid = []
    for candidate in candidates:
        points = np.array((candidate["top"], candidate["base"]))
        if np.all((points >= 0) & (points < image_bounds)):
            valid.append(candidate)
    return valid


def _opposite_front_corners(axis, outline, minimum_width):
    for index, corner in enumerate(outline):
        offset = corner - axis.start
        if abs(_cross(offset, axis.direction)) < minimum_width:
            continue
        if not 0.12 * axis.length <= offset @ axis.direction <= 0.48 * axis.length:
            continue
        previous = outline[index - 1] - corner
        following = outline[(index + 1) % len(outline)] - corner
        for lower, upper in ((previous, following), (following, previous)):
            if lower @ axis.direction < 0.35 * axis.length or upper @ axis.direction >= 0:
                continue
            if (abs(_cross(lower / np.linalg.norm(lower), axis.direction)) < 0.35
                    and abs(_cross(upper / np.linalg.norm(upper), axis.direction)) > 0.25):
                yield corner
                break


def _supported_front_rims(axis, corners, segments, foreground, tolerance):
    for corner in corners:
        for rim in segments:
            cross = _cross(axis.direction, rim.direction)
            if abs(cross) < 0.65 or abs(_cross(corner - rim.start, rim.direction)) > tolerance:
                continue
            position = _cross(rim.start - axis.start, rim.direction) / cross
            if not 0.12 * axis.length <= position <= 0.48 * axis.length:
                continue
            point = axis.points(position)
            projection = (np.array((point, corner)) - rim.start) @ rim.direction
            first, last = sorted(projection)
            if abs(first) > 2.5 * tolerance or abs(last - rim.length) > 2.5 * tolerance:
                continue
            probes = np.linspace(point, corner, 14)[2:-2] + axis.direction * (2 * tolerance)
            support = float(np.mean(_sample(foreground, probes)))
            if support >= 0.90:
                yield point, rim, support


def _silhouette_shifts_at(axis, point, gradient, tolerance):
    normal = np.array((-axis.direction[1], axis.direction[0]))
    distances = np.linspace(1.05 * tolerance, 3.5 * tolerance, 16)
    radius = ceil(1.25 * tolerance)
    offsets = np.arange(-radius, radius + 1)
    positions = []
    height, width = gradient.shape[:2]
    for direction in (-1, 1):
        samples = point + direction * distances[:, None] * axis.direction
        probes = samples[:, None, :] + offsets[None, :, None] * normal
        x, y = np.rint(probes).astype(int).transpose(2, 0, 1)
        responses = abs(gradient[y.clip(0, height - 1), x.clip(0, width - 1)] @ normal)
        strongest = np.argmax(responses, axis=1)
        if np.mean(responses[np.arange(len(samples)), strongest] >= 2.5) < 0.8:
            return False
        locations = offsets[strongest]
        if np.ptp(np.percentile(locations, (25, 75))) > max(1.5, 0.40 * tolerance):
            return False
        positions.append(float(np.median(locations)))
    return abs(positions[0] - positions[1]) >= max(2, 0.36 * tolerance)


def _reconcile_overlapping_corners(candidates, segments, gradient, foreground, near_boundary, origin, tolerance, width):
    """Separate a rear top from a front base when both project onto one axis."""
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    outline = cv2.approxPolyDP(contour, 1.8 * tolerance, True).reshape(-1, 2).astype(float)
    corrected = []
    ambiguous = False
    for candidate in candidates:
        start, end = np.asarray((candidate["top"], candidate["base"])) - origin
        axis = _Segment(start, end)
        middle = axis.points(np.linspace(0.08, 0.85, 24) * axis.length)
        if np.mean(_sample(near_boundary, middle)) < 0.90:
            corrected.append(candidate)
            continue
        corners = _opposite_front_corners(axis, outline, 0.30 * width)
        rims = list(_supported_front_rims(axis, corners, segments, foreground, tolerance))
        if not rims:
            corrected.append(candidate)
            continue
        point, rim, support = max(rims, key=lambda entry: entry[1].length)
        if (max(np.linalg.norm(other - point) for other, _, _ in rims) > 2 * tolerance
                or not _silhouette_shifts_at(axis, point, gradient, tolerance)):
            ambiguous = True
            continue

        # The rim joins the front face to its opposite exterior corner, so its
        # crossing with the upright is the front top. Keep the old point for audit.
        evidence = dict(candidate["evidence"])
        retained = []
        for fragment in evidence["vertical_segments"]:
            points = np.asarray(fragment, dtype=float) - origin
            if points[1, 1] < points[0, 1]:
                points = points[::-1].copy()
            if points[1, 1] <= point[1]:
                continue
            if points[0, 1] < point[1]:
                fraction = (point[1] - points[0, 1]) / (points[1, 1] - points[0, 1])
                points[0] += fraction * (points[1] - points[0])
            retained.append((points + origin).tolist())
        if not retained:
            ambiguous = True
            continue
        evidence.update({
            "method": "observed_front_face_rim",
            "rear_top_corner": candidate["top"],
            "vertical_segment": [(point + origin).tolist(), candidate["base"]],
            "vertical_segments": retained,
            "top_boundary_segment": _segment_coordinates(rim, origin),
            "top_boundary_mask_support": support,
        })
        corrected.append(dict(candidate, top=(point + origin).tolist(), evidence=evidence))
    return corrected, ambiguous


def _observed_arm_gap(arm, gap, gradient, tolerance):
    """Check the part missed by the segment detector separately from the full trace."""
    normal = np.array((-arm.direction[1], arm.direction[0]))
    samples = arm.points(np.linspace(0.18, 0.93, 16) * gap)
    radius = max(2, ceil(0.45 * tolerance))
    offsets = np.arange(-radius, radius + 1)
    points = samples[:, None, :] + offsets[None, :, None] * normal
    x, y = np.rint(points).astype(int).transpose(2, 0, 1)
    height, width = gradient.shape[:2]
    valid = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    response = gradient[y.clip(0, height - 1), x.clip(0, width - 1)] @ normal
    return any(np.any(np.mean(valid & (sign * response >= 2.5), axis=0) >= 0.80) for sign in (-1, 1))


def _continuation_inside_other_object(point, away, foreground, other_mask, tolerance, minimum_arm):
    """Corroborate exclusive mask ownership on both sides of each image arm."""
    normal = np.array((-away[1], away[0]))
    radius = float(np.clip(0.5 * tolerance, 3, 8))
    probes = np.array((-radius, 0, radius))[:, None] * normal
    # Stay within the same extent examined by the contrast continuation test.
    distances = np.linspace(1.5 * tolerance, 2 * minimum_arm, 16)
    for sign, own, neighbor in ((1, foreground, other_mask), (-1, other_mask, foreground)):
        centers = point + sign * distances[:, None] * away
        samples = (centers[:, None, :] + probes[None, :, :]).reshape(-1, 2)
        if not np.all(_sample(own, samples) & ~_sample(neighbor, samples)):
            return False
    return True


def _connected_boundary_arms(axis, endpoint, segments, gradient, foreground, near_boundary, near_foreground,
                             tolerance, minimum_arm, *, is_top, observe_top_gap=False, other_mask=None):
    inward = axis.direction if is_top else -axis.direction
    direct_gap = 2.5 * tolerance
    maximum_gap = max(direct_gap, 0.065 * axis.length) if is_top else direct_gap
    if observe_top_gap:
        maximum_gap = max(direct_gap, 0.18 * axis.length)
    for segment in segments:
        cross = _cross(axis.direction, segment.direction)
        if abs(cross) < 0.55 or segment.length < 1.5 * minimum_arm:
            continue
        delta = segment.start - endpoint
        offset = _cross(delta, segment.direction) / cross
        position = _cross(delta, axis.direction) / cross
        if abs(offset) > 1.1 * tolerance or not -maximum_gap <= position <= segment.length + maximum_gap:
            continue
        point = endpoint + offset * axis.direction
        reach, far = max(((position, segment.start), (segment.length - position, segment.end)), key=lambda arm: arm[0])
        if reach < 1.5 * minimum_arm:
            continue
        gap = max(0, reach - segment.length)
        if observe_top_gap and (segment.length < max(2 * minimum_arm, 0.12 * axis.length)
                                or gap > 0.25 * segment.length):
            continue
        if gap > (0.45 * tolerance if observe_top_gap else direct_gap):
            traced = _contrast_edge(_Segment(point, far), gradient, foreground, near_foreground, tolerance)
            if traced is None or abs(_cross(endpoint - traced[0].start, traced[0].direction)) > tolerance:
                continue
            segment = traced[0]
            if observe_top_gap and not _observed_arm_gap(segment, gap, gradient, tolerance):
                continue
            far = segment.end
        away = (far - point) / np.linalg.norm(far - point)
        samples = point + np.linspace(0.35, 0.92, 12)[:, None] * min(reach, 4 * minimum_arm) * away
        probe = inward * (1.75 * tolerance + 1)
        support = _sample(near_foreground, samples) & _sample(foreground, samples + probe)
        if not is_top:
            support &= _sample(near_boundary, samples) & ~_sample(foreground, samples - probe)
        if np.mean(support) < 0.82:
            continue
        aligned_contrast = _contrast_continues_outside(point, -away, gradient, foreground, tolerance, minimum_arm)
        if aligned_contrast or _continues_outside(point, -away, segments, foreground, tolerance, minimum_arm):
            # A nearby parallel line alone can be the other object's silhouette.
            # Require contrast along the extrapolated arm before checking mask ownership there.
            if not (is_top and observe_top_gap and other_mask is not None and aligned_contrast
                    and _continuation_inside_other_object(point, away, foreground, other_mask, tolerance, minimum_arm)):
                continue
        yield segment


def _record_boundary_arms(candidate, segments, gradient, foreground, near_boundary, near_foreground, origin,
                          tolerance, minimum_arm, coarse_segments, coarse_gradient, other_mask):
    evidence = candidate["evidence"]
    axis = _Segment(np.asarray(candidate["top"]) - origin, np.asarray(candidate["base"]) - origin)
    for side, endpoint in (("top", axis.start), ("base", axis.end)):
        arms = [evidence[f"{side}_boundary_segment"]]
        if side == "top" and "second_top_boundary_segment" in evidence:
            arms.append(evidence["second_top_boundary_segment"])
        else:
            observed = _connected_boundary_arms(axis, endpoint, segments, gradient, foreground, near_boundary,
                                                near_foreground, tolerance, minimum_arm, is_top=side == "top")
            directions = [_Segment(*np.asarray(arms[0])).direction]
            for arm in sorted(observed, key=lambda segment: -segment.length):
                if any(abs(_cross(direction, arm.direction)) < 0.04 for direction in directions):
                    continue
                directions.append(arm.direction)
                arms.append(_segment_coordinates(arm, origin))
                if len(arms) == 4:
                    break
            longest_arm = max(np.linalg.norm(np.subtract(points[1], points[0])) for points in arms)
            if (side == "top" and coarse_segments and longest_arm < 0.30 * axis.length
                    and _sample(near_boundary, endpoint[None, :])[0]):
                outline_samples = axis.points(np.linspace(0.10, 0.90, 20) * axis.length)
                exterior_axis = np.mean(_sample(near_boundary, outline_samples)) >= 0.90
                observed = _connected_boundary_arms(
                    axis, endpoint, coarse_segments, coarse_gradient, foreground, near_boundary, near_foreground,
                    tolerance, minimum_arm, is_top=True, observe_top_gap=True,
                    other_mask=other_mask if exterior_axis else None,
                )
                for arm in sorted(observed, key=lambda segment: -segment.length):
                    if any(abs(_cross(direction, arm.direction)) < 0.04 for direction in directions):
                        continue
                    directions.append(arm.direction)
                    arms.append(_segment_coordinates(arm, origin))
                    if len(arms) >= 6:
                        break
        evidence[f"{side}_boundary_segments"] = arms


def locate_measurement_edges(
    image: NDArray[np.uint8], mask: NDArray[np.bool_], *, other_mask: NDArray[np.bool_] | None = None,
) -> dict:
    """Return ranked line intersections in full-image coordinates as JSON data.

    The input is a BGR image and the full-image mask for one object. Each
    candidate joins a supported top and base of a common image line. The
    evidence retains the observed image segments or fitted contrast traces.
    An optional mask of a separate observed object helps identify borrowed
    silhouettes and corroborate ownership when collecting supplemental top arms.
    `selected` is the first ranked candidate. A global vertical direction and
    a common supporting plane still need to be checked before using the pair.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or image.size == 0 or not isinstance(mask, np.ndarray)
            or mask.shape != image.shape[:2] or mask.dtype != np.bool_):
        return _failure("invalid_input", "Provide a uint8 BGR image and a matching boolean object mask.")
    if other_mask is not None and (not isinstance(other_mask, np.ndarray) or other_mask.shape != mask.shape
                                   or other_mask.dtype != np.bool_):
        return _failure("invalid_input", "Provide a matching boolean mask for the other object.")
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
    other_foreground = None if other_mask is None else other_mask[y0:y1, x0:x1]
    origin = np.array((x0, y0))
    near_neighbor_boundary = None
    if other_mask is not None:
        extension = ceil(0.20 * height)
        neighbor_left = max(0, x0 - extension)
        neighbor_right = min(image_width, x1 + extension)
        neighbor_bottom = min(image_height, y1 + extension)
        neighbor = other_mask[y0:neighbor_bottom, neighbor_left:neighbor_right].astype(np.uint8)
        if neighbor.any():
            neighbor_origin = np.array((neighbor_left, y0))
            neighbor_boundary = neighbor - cv2.erode(neighbor, None)
            near_neighbor_boundary = cv2.distanceTransform(1 - neighbor_boundary, cv2.DIST_L2, 5) <= tolerance

    def owned_candidates(candidates):
        if near_neighbor_boundary is None:
            return candidates
        return [candidate for candidate in candidates
                if not _borrowed_outline(candidate, near_neighbor_boundary, neighbor_origin, tolerance)]

    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    segments = _detect_segments(gray, minimum_arm)

    radius = ceil(tolerance)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    near_foreground = cv2.dilate(foreground, kernel)
    silhouette = foreground - cv2.erode(foreground, None)
    near_boundary = cv2.dilate(silhouette, kernel)
    gradient = _image_gradient(gray, 1.15)
    axes = _upright_axes(segments, near_boundary, tolerance, height)
    image_bounds = np.array((image_width, image_height))
    candidates = _line_candidates(axes, segments, gradient, foreground, near_boundary, near_foreground,
                                  origin, tolerance, minimum_arm, height)
    candidates = owned_candidates(_valid_candidates(candidates, image_bounds))
    if not candidates:
        candidates = _contour_edges(gradient, foreground, near_boundary, segments, origin, tolerance, minimum_arm, height)
        candidates = owned_candidates(_valid_candidates(candidates, image_bounds))
    maximum_span = max((candidate["base"][1] - candidate["top"][1] for candidate in candidates), default=0)
    if not candidates or (height >= 400 and maximum_span < 0.55 * height):
        recovered, segments = _recover_lines(gray, segments, foreground, near_boundary, near_foreground, origin,
                                             tolerance, minimum_arm, height, recover_acute_base=not candidates,
                                             owned_candidates=owned_candidates)
        recovered = _valid_candidates(recovered, image_bounds)
        if candidates:
            # Short initial edges can arise where another object covers a
            # corner. Keep a materially longer observed alternative for the
            # independent contact and vertical-direction checks.
            recovered = [candidate for candidate in recovered
                         if candidate["base"][1] - candidate["top"][1] >= maximum_span + 0.13 * height]
        candidates.extend(recovered)
    if not candidates:
        return _failure(
            "insufficient_edge_evidence",
            "No visible upright image segment has independently supported top and base boundary intersections.",
        )
    candidates, ambiguous = _reconcile_overlapping_corners(candidates, segments, gradient, foreground, near_boundary,
                                                          origin, tolerance, width)
    candidates = owned_candidates(candidates)
    if not candidates:
        return _failure("insufficient_edge_evidence", "The photo does not resolve the front top and base of one edge.")
    candidates.sort(key=lambda candidate: (-candidate["score"], candidate["base"], candidate["top"]))
    distinct = []
    points = []
    coarse_segments = []
    coarse_gradient = gradient
    if min(gray.shape) >= 480 and any("second_top_boundary_segment" not in c["evidence"] for c in candidates):
        coarse_segments = _detect_segments(gray, 2 * minimum_arm, sampling_step=4)
        if coarse_segments:
            coarse_gradient = _image_gradient(gray, 2.5)
    separation = max(2, 0.30 * tolerance)
    for candidate in candidates:
        pair = np.array((candidate["top"], candidate["base"]))
        if any(np.max(np.linalg.norm(previous - pair, axis=1)) <= separation for previous in points):
            continue
        _record_boundary_arms(candidate, segments, gradient, foreground, near_boundary, near_foreground,
                              origin, tolerance, minimum_arm, coarse_segments, coarse_gradient, other_foreground)
        distinct.append(candidate)
        points.append(pair)
    return {
        "status": "ok",
        "message": ("Found plausible measurement edges. A separate overlapping-corner axis was ambiguous."
                    if ambiguous else
                    "Found plausible measurement edges. The vertical direction and support plane need verification."),
        "candidates": distinct,
        "selected": distinct[0],
    }
