"""Recover an approximately Manhattan scene frame from independent photo lines."""

from dataclasses import dataclass
from itertools import combinations
import math

import cv2
import numpy as np

from .geometry import estimate_vanishing_point, focal_length_check, ground_vanishing_line


_LABELS = ("h1", "h2", "v")
_MIN_LINES = 3
_MAX_LINES = 96
_MAX_GROUPS = 16
_MAX_ROLE_GROUPS = 3 * _MAX_GROUPS
_SIN_TOLERANCE = math.sin(math.radians(1.35))
_SIN_AXIS_TOLERANCE = math.sin(math.radians(2))
_COS_GEOMETRY_AGREEMENT = math.cos(math.radians(2.5))
_COS_SUPPORT_HORIZON_AGREEMENT = math.cos(math.radians(1.5))
_MIN_SUPPORT_SIDE_COVERAGE = 0.14


@dataclass(frozen=True, eq=False)
class _Direction:
    point: np.ndarray
    indices: np.ndarray
    sine_residuals: np.ndarray


def _cross2(first, second):
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _axis_overlap(segments, axes, margin):
    keep = np.ones(len(segments), dtype=bool)
    for start, end in axes:
        delta = end - start
        length = np.linalg.norm(delta)
        direction = delta / length
        offsets = segments - start
        nearby = np.max(np.abs(_cross2(offsets, direction)), axis=1) <= margin
        positions = offsets @ direction
        local = (positions.max(axis=1) >= -2 * margin) & (positions.min(axis=1) <= length + 2 * margin)
        keep &= ~(nearby & local)
    return keep


def _measured_lines(image, scale):
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale > 1400:
        size = (max(1, round(1400 * width / scale)), max(1, round(1400 * height / scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    if min(gray.shape) < 8:
        return np.empty((0, 2, 2))
    raw, *_ = cv2.createLineSegmentDetector().detect(gray)
    if raw is None:
        return np.empty((0, 2, 2))
    segments = raw.reshape(-1, 2, 2).astype(float) * (width / gray.shape[1], height / gray.shape[0])
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    eligible = np.flatnonzero(lengths >= max(14, 0.027 * scale))
    return segments[eligible[np.argsort(-lengths[eligible], kind="stable")]]


def _extract_lines(image, axes, masks, scale, diagnostics):
    height, width = image.shape[:2]
    segments = _measured_lines(image, scale)
    diagnostics["detected_line_count"] = len(segments)
    margin = max(2.5, 0.0035 * scale)
    keep = _axis_overlap(segments, axes, margin)
    if masks:
        foreground = np.logical_or.reduce(masks).astype(np.uint8)
        radius = math.ceil(margin)
        foreground = cv2.dilate(foreground, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
        samples = np.rint(segments[:, :1] + np.linspace(0, 1, 15)[None, :, None]
                          * (segments[:, 1:] - segments[:, :1])).astype(int)
        inside = foreground[samples[:, :, 1].clip(0, height - 1), samples[:, :, 0].clip(0, width - 1)]
        keep &= np.mean(inside, axis=1) < 0.60
    diagnostics["excluded_line_count"] = int(np.count_nonzero(~keep))
    independent = []
    for segment in segments[keep]:
        delta = segment[1] - segment[0]
        unit = delta / np.linalg.norm(delta)
        # Collinear fragments and the two sides of a narrow image stroke
        # supply one observed supporting line. Retain measured endpoints.
        if independent:
            previous = np.asarray(independent)
            previous_delta = previous[:, 1] - previous[:, 0]
            parallel = np.abs(_cross2(previous_delta, unit)) <= 0.025 * np.linalg.norm(previous_delta, axis=1)
            distance = np.max(np.abs(_cross2(previous - segment[0], unit)), axis=1)
            if np.any(parallel & (distance <= margin)):
                continue
        independent.append(segment)
        if len(independent) == _MAX_LINES:
            break
    diagnostics["independent_line_count"] = len(independent)
    return np.asarray(independent)


def _line_data(segments):
    midpoints = np.mean(segments, axis=1)
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    units = delta / lengths[:, None]
    normals = np.column_stack((-units[:, 1], units[:, 0]))
    equations = np.column_stack((normals, -np.sum(normals * midpoints, axis=1)))
    return equations, midpoints, units, lengths


def _residuals(points, equations, midpoints, lengths):
    offsets = points[None, :, :2] - midpoints[:, None, :] * points[None, :, 2:3]
    distance = np.linalg.norm(offsets, axis=2)
    # A hypothesis sitting on the detected segment does not explain its
    # visible extent as a ray towards a vanishing point.
    visible = distance > 0.56 * lengths[:, None] * np.abs(points[None, :, 2])
    sine = np.ones_like(distance)
    np.divide(np.abs(equations @ points.T), distance, out=sine, where=visible & (distance > 1e-12))
    return np.clip(sine, 0, 1)


def _fit_direction(segments, data, indices):
    equations, midpoints, units, lengths = data
    minimum_retained = max(_MIN_LINES, len(indices) - max(1, len(indices) // 5))
    for _ in range(3):
        if len(indices) < minimum_retained or np.linalg.norm(np.ptp(midpoints[indices], axis=0)) < 0.09:
            return None
        try:
            point, _ = estimate_vanishing_point(segments[indices])
        except ValueError:
            return None
        # Broadly spaced image lines that remain parallel within the decoder's
        # angular precision support an explicit point at infinity.
        aligned = units[indices] * np.where(units[indices] @ units[indices[0]] >= 0, 1, -1)[:, None]
        parallel = np.mean(aligned, axis=0)
        parallel /= np.linalg.norm(parallel)
        if abs(point[2]) <= 0.055 and np.max(np.abs(_cross2(aligned, parallel))) <= math.sin(math.radians(0.35)):
            point = np.r_[parallel, 0.0]
        sine = _residuals(point[None, :], equations, midpoints, lengths)[:, 0]
        keep = sine[indices] <= _SIN_TOLERANCE
        if keep.all():
            return _Direction(point, indices, sine)
        # Reassignment to nearby groups can admit a marginal line. Remove
        # only a small fraction and retain the original residual bound.
        indices = indices[keep]
    return None


def _direction_groups(segments, data, *, max_groups=_MAX_GROUPS):
    equations, midpoints, units, lengths = data
    first, second = np.triu_indices(len(segments), k=1)
    pair_points = np.cross(equations[first], equations[second])
    norm = np.linalg.norm(pair_points, axis=1)
    pair_points = pair_points[norm > 1e-8] / norm[norm > 1e-8, None]
    hypotheses = np.vstack((pair_points, np.column_stack((units, np.zeros(len(units))))))
    sine = _residuals(hypotheses, equations, midpoints, lengths)
    inliers = sine <= _SIN_TOLERANCE
    # Counts are the main evidence. Length breaks ties after collinear dedup.
    strength = inliers.T @ (1 + np.minimum(lengths, 0.25))
    groups = []
    for index in np.argsort(-strength, kind="stable"):
        if strength[index] < _MIN_LINES:
            break
        indices = np.flatnonzero(inliers[:, index])
        if any(len(np.intersect1d(indices, group.indices)) >= 0.75 * min(len(indices), len(group.indices))
               for group in groups):
            continue
        group = _fit_direction(segments, data, indices)
        if group is None:
            continue
        refined = np.flatnonzero(group.sine_residuals <= _SIN_TOLERANCE)
        if len(refined) > len(indices):
            group = _fit_direction(segments, data, refined) or group
        groups.append(group)
        if len(groups) == max_groups:
            break
    return groups


def _compatible_rays(groups, minimum_vertical_y=0.66):
    points = np.array([group.point for group in groups])
    first, second = [0, 0, 1], [1, 2, 2]
    products = points[first, 2] * points[second, 2]
    dot_xy = np.sum(points[first, :2] * points[second, :2], axis=1)
    # For a centered, square-pixel camera, orthogonal directions share
    # dot_xy + focal**2 * product_of_homogeneous_weights == 0.
    if np.linalg.norm(products) >= 0.025:
        squared_focal = -float(products @ dot_xy) / float(products @ products)
        focal = math.sqrt(float(np.clip(squared_focal, 0.28**2, 3.0**2)))
    else:
        focal = 0.70  # Only checks angular compatibility when focal is unobservable.
    rays = points * (1, 1, focal)
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    mismatch = float(np.max(np.abs(np.sum(rays[first] * rays[second], axis=1))))
    if mismatch > math.sin(math.radians(7)) or abs(rays[2, 1]) < minimum_vertical_y:
        return None
    horizon = np.cross(points[0], points[1])
    if np.linalg.norm(horizon[:2]) > 1e-6 and abs(horizon[1]) < 0.77 * np.linalg.norm(horizon[:2]):
        return None
    return rays, mismatch


def _role_vertical_residuals(point, groups):
    errors = []
    for axes in groups:
        span = axes[:, 1] - axes[:, 0]
        direction = point[:2] - point[2] * axes[:, 0]
        denominator = np.linalg.norm(direction, axis=1) * np.linalg.norm(span, axis=1)
        sine = np.divide(np.abs(_cross2(span, direction)), denominator,
                         out=np.ones(len(axes)), where=denominator > 1e-12)
        errors.append(float(np.min(sine)))
    return errors


def _unit_horizon(frame):
    horizon = np.cross(frame[0].point, frame[1].point)
    return horizon / np.linalg.norm(horizon)


def _find_frame(groups, segments, data, role_axes, support_horizon):
    _, _, units, lengths = data
    frames = []
    minimum_vertical_y = 0.55 if role_axes else 0.66
    for vertical in groups:
        if np.median(np.abs(units[vertical.indices, 1])) < 0.72:
            continue
        others = [group for group in groups if group is not vertical]
        for first, second in combinations(others, 2):
            trial = (first, second, vertical)
            if _compatible_rays(trial, minimum_vertical_y) is None:
                continue
            residuals = np.array([group.sine_residuals for group in trial])
            labels = np.argmin(residuals, axis=0)
            independent = [np.flatnonzero((labels == i) & (residuals[i] <= _SIN_TOLERANCE)) for i in range(3)]
            if min(map(len, independent)) < _MIN_LINES:
                continue
            refined = tuple(_fit_direction(segments, data, indices) for indices in independent)
            if any(group is None for group in refined):
                continue
            compatibility = _compatible_rays(refined, minimum_vertical_y)
            if compatibility is None:
                continue
            if any(error > _SIN_AXIS_TOLERANCE for error in _role_vertical_residuals(refined[2].point, role_axes)):
                continue
            if support_horizon is not None and abs(_unit_horizon(refined) @ support_horizon) < _COS_SUPPORT_HORIZON_AGREEMENT:
                continue
            _, mismatch = compatibility
            count = sum(min(10, len(group.indices)) for group in refined)
            median_residual = np.mean([np.median(group.sine_residuals[group.indices]) for group in refined])
            extent = sum(np.sum(np.minimum(lengths[group.indices], 0.18)) for group in refined)
            strength = count + 0.6 * extent - 10 * median_residual - 2 * mismatch
            frames.append((strength, refined, mismatch))
    if not frames:
        return None, (), 0
    frames.sort(key=lambda frame: -frame[0])
    viable = []
    strongest_unexplained = 0
    for candidate in frames:
        strength, frame, _ = candidate
        if strength < 0.91 * frames[0][0]:
            break
        unexplained = _unexplained_direction_count(frame, groups, lengths)
        if unexplained:
            strongest_unexplained = max(strongest_unexplained, unexplained)
        else:
            viable.append(candidate)
    if not viable:
        return None, (), strongest_unexplained
    _, best, mismatch = viable[0]
    best_horizon = _unit_horizon(best)
    for _, alternate, _ in viable[1:]:
        # In-plane rotations can support distinct horizontal directions yet
        # imply the same horizon and vertical vanishing point for metrology.
        horizon_agreement = abs(best_horizon @ _unit_horizon(alternate))
        vertical_agreement = abs(best[2].point @ alternate[2].point)
        if min(horizon_agreement, vertical_agreement) < _COS_GEOMETRY_AGREEMENT:
            return None, viable, 0
    return (best, mismatch), (), 0


def _unexplained_direction_count(frame, proposals, lengths, *, evidence_groups=None):
    used = np.unique(np.concatenate([group.indices for group in frame]))
    evidence = frame if evidence_groups is None else evidence_groups
    minimum_count = max(4, math.ceil(1.25 * min(len(group.indices) for group in evidence)))
    minimum_length = 0.70 * min(np.sum(lengths[group.indices]) for group in evidence)
    horizon = _unit_horizon(frame)
    unexplained = [np.setdiff1d(group.indices, used) for group in proposals
                   if abs(horizon @ group.point) > _SIN_AXIS_TOLERANCE]
    return max((len(indices) for indices in unexplained
                if len(indices) >= minimum_count and np.sum(lengths[indices]) >= minimum_length), default=0)


def _describe_frame(frame, orthogonality_error, pixels, image_shape, normalized_axes, support_horizon, diagnostics):
    height, width = image_shape[:2]
    scale = max(height, width)
    center = np.array((width / 2, height / 2))
    points = {}
    line_groups = {}
    details = dict(diagnostics, line_counts={}, angular_residuals_deg={})
    for label, group in zip(_LABELS, frame):
        point = np.r_[group.point[:2] * scale + center * group.point[2], group.point[2]]
        points[label] = point / np.linalg.norm(point)
        line_groups[label] = pixels[group.indices].tolist()
        details["line_counts"][label] = len(group.indices)
        details["angular_residuals_deg"][label] = np.degrees(np.arcsin(group.sine_residuals[group.indices])).tolist()
    details["max_orthogonality_error_deg"] = math.degrees(math.asin(orthogonality_error))
    details["role_vertical_residuals_deg"] = [math.degrees(math.asin(error))
                                                for error in _role_vertical_residuals(frame[2].point, normalized_axes)]
    if support_horizon is not None:
        agreement = np.clip(abs(_unit_horizon(frame) @ support_horizon), 0, 1)
        details["support_horizon_error_deg"] = math.degrees(math.acos(agreement))
    focal, raw_dot = focal_length_check(points["h1"], points["h2"], image_shape)
    geometry = {
        "vanishing_points": {label: point.tolist() for label, point in points.items()},
        "ground_vanishing_line": ground_vanishing_line(points["h1"], points["h2"]).tolist(),
        "line_inliers": {label: [True] * len(lines) for label, lines in line_groups.items()},
        "focal_length_check": {"focal_length_px": focal, "raw_dot_product": raw_dot},
    }
    return {"geometry": geometry, "line_groups": line_groups, "diagnostics": details}


def estimate_scene_directions(
    image, excluded_axes=(), exclusion_masks=(), *, required_axis_groups=(), required_horizon=None,
    include_competing_frames=False,
):
    """Estimate two ground directions and an upright direction from a BGR photo.

    Excluded axes are pixel endpoint pairs and masks are full-image boolean
    silhouettes. They remove evidence and never contribute vanishing lines.
    If supplied, required_axis_groups holds one nonempty sequence of alternate
    (base, top) axis pairs per object. They are also excluded as evidence, and
    each group needs a pair within two degrees of the independent vertical.
    A required horizon corroborates the fitted ground plane in homogeneous
    pixel coordinates. It does not supply line measurements.
    Each reported line is an actual image segment, with collinear fragments
    counted once. Directions alone cannot establish object floor contact.
    Opting into competing frames exposes the distinct admissible hypotheses
    in support order only on a competition rejection. The rejection remains.
    """
    diagnostics = {"detected_line_count": 0, "excluded_line_count": 0, "independent_line_count": 0,
                   "line_counts": dict.fromkeys(_LABELS, 0), "angular_residuals_deg": {}}
    result = {"status": "rejected", "reason": None, "line_groups": {label: [] for label in _LABELS},
              "geometry": None, "diagnostics": diagnostics}
    if include_competing_frames:
        result["competing_frames"] = []
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or min(image.shape[:2]) < 8):
        return dict(result, reason="Provide a uint8 BGR scene photo.")
    try:
        axes = np.asarray(excluded_axes, dtype=float).reshape(-1, 2, 2)
        role_axes = tuple(np.asarray(group, dtype=float).reshape(-1, 2, 2) for group in required_axis_groups)
        masks = tuple(np.asarray(mask) for mask in exclusion_masks)
    except (TypeError, ValueError):
        return dict(result, reason="Provide excluded axes as pixel endpoint pairs and masks as boolean image arrays.")
    axes = np.concatenate((axes, *role_axes))
    if (any(len(group) == 0 for group in role_axes)
            or not np.isfinite(axes).all() or np.any(np.linalg.norm(axes[:, 1] - axes[:, 0], axis=1) <= 1e-9)
            or any(mask.shape != image.shape[:2] or mask.dtype != np.bool_ for mask in masks)):
        return dict(result, reason="The excluded axes or masks do not match the scene photo.")

    height, width = image.shape[:2]
    scale = max(height, width)
    center = np.array((width / 2, height / 2))
    support_horizon = None
    if required_horizon is not None:
        try:
            horizon = np.asarray(required_horizon, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return dict(result, reason="Provide a finite nonzero support horizon in homogeneous pixels.")
        if horizon.shape != (3,) or not np.isfinite(horizon).all() or not np.any(horizon):
            return dict(result, reason="Provide a finite nonzero support horizon in homogeneous pixels.")
        horizon = horizon / np.max(np.abs(horizon))
        horizon = np.r_[scale * horizon[:2], horizon[:2] @ center + horizon[2]]
        support_horizon = horizon / np.linalg.norm(horizon)
    pixels = _extract_lines(image, axes, masks, scale, diagnostics)
    if len(pixels) < 3 * _MIN_LINES:
        return dict(result, reason="Too few independent scene lines to corroborate three directions.")
    segments = (pixels - center) / scale
    data = _line_data(segments)
    proposals = _direction_groups(segments, data)
    diagnostics["direction_proposal_count"] = len(proposals)
    normalized_axes = tuple((group - center) / scale for group in role_axes)
    selected, competing, unexplained = _find_frame(proposals, segments, data, normalized_axes, support_horizon)
    if (selected is None and not competing and not unexplained and len(normalized_axes) >= 2
            and support_horizon is None and len(proposals) == _MAX_GROUPS):
        # Similar proposals for a strongly observed direction can fill the
        # first shortlist. Only rescue a frame whose camera model and both
        # observed axes agree within the line fitting tolerance.
        proposals = _direction_groups(segments, data, max_groups=_MAX_ROLE_GROUPS)
        diagnostics["direction_proposal_count"] = len(proposals)
        retried, _, unexplained = _find_frame(proposals, segments, data, normalized_axes, support_horizon)
        if retried is not None:
            frame, orthogonality_error = retried
            axis_errors = _role_vertical_residuals(frame[2].point, normalized_axes)
            if max(orthogonality_error, *axis_errors) <= _SIN_TOLERANCE:
                selected = retried
    diagnostics["unexplained_direction_line_count"] = unexplained
    if unexplained:
        return dict(result, reason="A separate strongly supported direction is unexplained by the proposed scene frame.")
    if selected is None:
        if include_competing_frames and competing:
            seen = set()
            for strength, frame, mismatch in competing:
                horizontal = sorted(tuple(group.indices) for group in frame[:2])
                key = (*horizontal, tuple(frame[2].indices))
                if key in seen:
                    continue
                seen.add(key)
                proposal = _describe_frame(frame, mismatch, pixels, image.shape, normalized_axes, support_horizon, diagnostics)
                proposal["diagnostics"]["frame_strength"] = float(strength)
                result["competing_frames"].append(proposal)
        reason = ("Competing scene frames have similar line support." if competing else
                  "Could not corroborate two orthogonal ground directions and one upright direction with scene lines.")
        if role_axes and not competing:
            reason += " Each object needs an axis compatible with the independent upright direction."
        if support_horizon is not None and not competing:
            reason += " A frame must also agree with the observed support horizon."
        return dict(result, reason=reason)
    frame, orthogonality_error = selected
    evidence = _describe_frame(
        frame, orthogonality_error, pixels, image.shape, normalized_axes, support_horizon, diagnostics,
    )
    return dict(result, **evidence, status="ok", reason="Independent scene lines corroborate three vanishing directions.")


def _mask_samples(mask, points, scale):
    x, y = np.rint(points * scale).astype(int).T
    height, width = mask.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return inside & mask[y.clip(0, height - 1), x.clip(0, width - 1)].astype(bool)


def _support_boundary_witnesses(mask):
    height, width = mask.shape
    scale = max(height, width)
    downsample = min(1, 1024 / scale)
    size = (max(1, round(downsample * width)), max(1, round(downsample * height)))
    foreground = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_AREA)
    factors = np.array(size) / (width, height)
    y, x = np.nonzero(foreground[::4, ::4])
    board = np.column_stack((x, y)) * 4 / factors
    if not len(board):
        return None
    radius = math.ceil(0.007 * max(size))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    boundary = cv2.dilate(foreground - cv2.erode(foreground, None), kernel)
    return foreground, factors, board, board.mean(axis=0), boundary


def _observed_support_line(segment, witnesses, image_shape):
    foreground, factors, board, center, boundary = witnesses
    height, width = image_shape[:2]
    scale = max(height, width)
    margin = max(3, 0.0045 * scale)
    far_border = np.array((width, height)) - margin
    if np.any(np.all(segment < margin, axis=0)) or np.any(np.all(segment > far_border, axis=0)):
        return None
    start, end = segment
    delta = end - start
    normal = np.array((-delta[1], delta[0])) / np.linalg.norm(delta)
    if (center - start) @ normal < 0:
        normal = -normal
    samples = start + np.linspace(0.06, 0.94, 24)[:, None] * delta
    if np.mean(_mask_samples(boundary, samples, factors)) < 0.78:
        return None
    probe = normal * max(6, 0.0085 * scale)
    interior = _mask_samples(foreground, samples + probe, factors)
    exterior = ~_mask_samples(foreground, samples - probe, factors)
    if np.mean(interior & exterior) < 0.70:
        return None
    # Most board pixels must lie on the inner side even when this fragment
    # is local. This excludes lines made by foreground occluders.
    if np.mean((board - start) @ normal < -margin) > 0.022:
        return None
    return np.r_[normal, -start @ normal]


def _support_perimeter_lines(image, mask, *, witnesses=None):
    if witnesses is None:
        witnesses = _support_boundary_witnesses(mask)
    if witnesses is None:
        return []
    scale = max(image.shape[:2])
    margin = max(3, 0.0045 * scale)
    sides = []
    for segment in _extract_lines(image, (), (), scale, {}):
        line = _observed_support_line(segment, witnesses, image.shape)
        if line is None:
            continue
        duplicate = any(line[:2] @ previous[:2] > math.cos(math.radians(4))
                        and np.max(np.abs(segment @ previous[:2] + previous[2])) <= 2 * margin
                        for previous, _ in sides)
        if not duplicate:
            sides.append((line, segment))
    return sorted(sides, key=lambda side: math.atan2(side[0][1], side[0][0]))


def _covered_length(intervals):
    covered = 0.0
    rightmost = -math.inf
    for left, right in sorted(intervals):
        covered += max(0.0, right - max(left, rightmost))
        rightmost = max(rightmost, right)
    return covered


def _support_fragment_coverage(image, witnesses, sides, index, start, end):
    scale = max(image.shape[:2])
    corner_margin = max(3, 0.015 * scale)
    line_margin = max(2.5, 0.0035 * scale)
    length = float(np.linalg.norm(end - start))
    tangent = (end - start) / length
    equations = np.array([line for line, _ in sides])

    def bounded_interval(segment):
        left, right = np.sort((segment - start) @ tangent)
        if left < -corner_margin or right > length + corner_margin:
            return None
        left, right = max(0.0, float(left)), min(length, float(right))
        return (left, right) if right > left else None

    original = bounded_interval(sides[index][1])
    if original is None:
        return 0.0, []
    intervals = [original]
    fragments = []
    covered = _covered_length(intervals)
    # Scene line deduplication discards distant collinear fragments. Look
    # at raw segments here because each still needs its own mask evidence.
    for segment in _measured_lines(image, scale):
        delta = segment[1] - segment[0]
        unit = delta / np.linalg.norm(delta)
        distances = np.abs(segment @ equations[:, :2].T + equations[:, 2])
        matches = ((np.abs(equations[:, :2] @ unit) <= _SIN_TOLERANCE)
                   & (distances.max(axis=0) <= line_margin))
        if np.flatnonzero(matches).tolist() != [index]:
            continue
        interval = bounded_interval(segment)
        if interval is None or _observed_support_line(segment, witnesses, image.shape) is None:
            continue
        combined = _covered_length([*intervals, interval])
        if combined > covered + 1e-9:
            intervals.append(interval)
            fragments.append(segment.tolist())
            covered = combined
    return covered / length, fragments


def estimate_rectangular_support_horizon(image, support_mask):
    """Verify four distinct observed sides of a known rectangular support.

    The mask specifies the support whose rectangular shape is assumed. A
    clipped corner may be interpolated from the visible adjacent sides.
    The picture frame and entirely missing sides never supply measurements.
    A short side may qualify using the measured union of collinear fragments.
    """
    result = {"status": "rejected", "reason": None, "ground_vanishing_line": None, "perimeter_lines": []}
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or min(image.shape[:2]) < 8 or not isinstance(support_mask, np.ndarray)
            or support_mask.shape != image.shape[:2] or support_mask.dtype != np.bool_):
        return dict(result, reason="Provide a uint8 BGR image and a matching boolean support mask.")
    height, width = support_mask.shape
    witnesses = _support_boundary_witnesses(support_mask)
    sides = _support_perimeter_lines(image, support_mask, witnesses=witnesses)
    if len(sides) != 4:
        return dict(result, reason="Four distinct rectangular support sides need visible image and mask evidence.")

    equations = np.array([line for line, _ in sides])
    intersections = np.cross(equations, np.roll(equations, -1, axis=0))
    if np.any(np.abs(intersections[:, 2]) < 0.12):
        return dict(result, reason="The support perimeter has an ill-conditioned corner.")
    corners = (intersections[:, :2] / intersections[:, 2:3]).astype(np.float32)
    frame = np.array(((0, 0), (width, 0), (width, height), (0, height)), dtype=np.float32)
    if not cv2.isContourConvex(corners):
        return dict(result, reason="Observed support sides do not bound a single convex quadrilateral.")
    area, _ = cv2.intersectConvexConvex(corners, frame)
    if area <= 0 or not 0.60 <= np.count_nonzero(support_mask) / area <= 1.06:
        return dict(result, reason="The observed perimeter has insufficient overlap with the visible support.")
    margin = max(3, 0.015 * max(width, height))
    short_sides = []
    coverage_rejection = "An inferred support side is insufficiently observed between its corners."
    for index, (_, segment) in enumerate(sides):
        start, end = corners[index - 1], corners[index]
        length = float(np.linalg.norm(end - start))
        if length <= 0:
            return dict(result, reason="Two support perimeter corners coincide.")
        positions = (segment - start) @ ((end - start) / length)
        if positions.min() < -margin or positions.max() > length + margin:
            return dict(result, reason=coverage_rejection)
        if np.ptp(positions) < _MIN_SUPPORT_SIDE_COVERAGE * length:
            short_sides.append(index)
    if len(short_sides) > 1:
        return dict(result, reason=coverage_rejection)
    if short_sides:
        index = short_sides[0]
        coverage, fragments = _support_fragment_coverage(
            image, witnesses, sides, index, corners[index - 1], corners[index],
        )
        if coverage < _MIN_SUPPORT_SIDE_COVERAGE:
            return dict(result, reason=coverage_rejection)
        result.update(perimeter_fragments=fragments, perimeter_fragment_coverage=coverage)
    try:
        horizon = ground_vanishing_line(np.cross(equations[0], equations[2]), np.cross(equations[1], equations[3]))
    except ValueError:
        return dict(result, reason="The support sides do not define two distinct horizontal directions.")
    return dict(
        result, status="ok", reason="Four observed rectangle sides corroborate the support horizon.",
        ground_vanishing_line=horizon.tolist(), perimeter_lines=[segment.tolist() for _, segment in sides],
    )


def fit_verified_support_directions(image, perimeter, role_axes, horizon, *, excluded_axes=()):
    """Fit scene geometry from a verified rectangle and independent upright lines.

    The four observed sides must be in cyclic order. The caller verifies the
    rectangle and binds its support mask to the later contact check.
    Additional observed fragments are excluded from upright-line evidence.
    """
    height, width = image.shape[:2]
    scale = max(height, width)
    center = np.array((width / 2, height / 2))
    perimeter = np.asarray(perimeter, dtype=float)
    axes = tuple(np.asarray(group, dtype=float) for group in role_axes)
    diagnostics = {"horizontal_evidence": "verified_support_perimeter"}
    extra = np.asarray(excluded_axes, dtype=float).reshape(-1, 2, 2)
    pixels = _extract_lines(image, np.concatenate((perimeter, extra, *axes)), (), scale, diagnostics)
    if len(pixels) < _MIN_LINES:
        return None
    segments = (pixels - center) / scale
    data = _line_data(segments)
    proposals = _direction_groups(segments, data)
    normalized_axes = tuple((group - center) / scale for group in axes)

    all_pixels = np.concatenate((pixels, perimeter))
    equations, midpoints, _, lengths = _line_data((all_pixels - center) / scale)
    horizontal = []
    for index in range(2):
        indices = len(pixels) + np.array([index, index + 2])
        point = np.cross(*equations[indices])
        norm = np.linalg.norm(point)
        if norm <= 1e-8:
            return None
        point /= norm
        residuals = _residuals(point[None, :], equations, midpoints, lengths)[:, 0]
        horizontal.append(_Direction(point, indices, residuals))

    horizon = np.asarray(horizon, dtype=float)
    normalized_horizon = np.r_[scale * horizon[:2], horizon[:2] @ center + horizon[2]]
    normalized_horizon /= np.linalg.norm(normalized_horizon)
    if abs(_unit_horizon(horizontal) @ normalized_horizon) < _COS_SUPPORT_HORIZON_AGREEMENT:
        return None
    fits = []
    for vertical in proposals:
        if np.median(np.abs(data[2][vertical.indices, 1])) < 0.72:
            continue
        if any(error > _SIN_AXIS_TOLERANCE for error in _role_vertical_residuals(vertical.point, normalized_axes)):
            continue
        frame = (*horizontal, vertical)
        compatibility = _compatible_rays(frame, minimum_vertical_y=0.55)
        if compatibility is None or compatibility[1] > math.sin(math.radians(2.5)):
            continue
        fits.append((frame, compatibility[1]))
    if len(fits) != 1:
        return None
    frame, error = fits[0]
    # The verified rectangle has exactly two sides per direction. Judge
    # unrelated scene evidence against the independently inferred upright.
    unexplained = _unexplained_direction_count(frame, proposals, lengths, evidence_groups=(frame[2],))
    if unexplained:
        return None
    diagnostics["unexplained_direction_line_count"] = unexplained
    evidence = _describe_frame(frame, error, all_pixels, image.shape, normalized_axes, normalized_horizon, diagnostics)
    return dict(evidence, status="ok", reason="Verified support sides and independent upright lines corroborate the scene.")
