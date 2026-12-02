"""Qualify observed object axes using geometry and visible shared surface contact."""

from collections.abc import Mapping, Sequence
from math import asin, degrees

import cv2
import numpy as np

from .geometry import ground_vanishing_line
from .markerless import BackendUnavailableError, MarkerlessBackend, MarkerlessObservation, ROLES, _validated_detections


_MAX_VERTICAL_ANGLE = 2.0
_MAX_BOUNDARY_ANGLE = 8.0
_SURFACE_QUERIES = (("white board", "board"), ("tabletop", "tabletop"), ("floor", "floor"))
_SURFACE_LABELS = {"floor": {"floor", "ground"}, "board": {"board", "whiteboard"}, "tabletop": {"tabletop", "table"}}
_MIN_SURFACE_SCORE = 0.30
_MAX_RAISED_CANDIDATES = 3
_MAX_AXIS_SURFACE_FRACTION = 0.15
_MIN_SURFACE_COMPONENT_FRACTION = 0.005
_MIN_CONTACT_FRACTION = 0.25


def _result(reason, message, diagnostics, objects=None):
    return {
        "status": "rejected" if objects is None else "ok",
        "reason": reason,
        "message": message,
        "objects": {} if objects is None else objects,
        "diagnostics": diagnostics,
    }


def _scene_directions(geometry):
    raw = geometry["vanishing_points"]
    points = {name: np.asarray(raw[name], dtype=float) for name in ("v", "h1", "h2")}
    for name, point in points.items():
        if point.shape != (3,) or not np.isfinite(point).all() or not point.any():
            raise ValueError(f"The {name} vanishing point must be a nonzero finite three-vector.")
        points[name] = point / np.max(np.abs(point))
    horizon = ground_vanishing_line(points["h1"], points["h2"])
    if abs(horizon @ points["v"]) < 1e-9:
        raise ValueError("The vertical vanishing point lies on the ground horizon.")
    return points, horizon


def _angle(start, end, point, *, anchor):
    span = end - start
    ray = point[:2] - point[2] * anchor
    scale = np.linalg.norm(span) * np.linalg.norm(ray)
    if scale <= 1e-9:
        return None
    sine = abs(span[0] * ray[1] - span[1] * ray[0]) / scale
    return degrees(asin(min(1.0, sine)))


def _boundary_angle(segment, point):
    points = np.asarray(segment, dtype=float)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        return None
    start, end = points
    return _angle(start, end, point, anchor=(start + end) / 2)


def _boundary_residual(evidence, end, directions):
    primary = evidence[f"{end}_boundary_segment"]
    secondary = evidence.get("second_top_boundary_segment") if end == "top" else None
    first, second = directions["h1"], directions["h2"]
    if secondary is not None:
        # Two observed rims of an interior top-face corner must corroborate
        # distinct horizontal directions, even when either rim alone fits.
        assignments = [(_boundary_angle(primary, a), _boundary_angle(secondary, b))
                       for a, b in ((first, second), (second, first))]
        return min((max(a, b) for a, b in assignments if a is not None and b is not None), default=None)
    arms = (primary, *evidence.get(f"{end}_boundary_segments", ()))
    return min((angle for arm in arms for direction in (first, second)
                if (angle := _boundary_angle(arm, direction)) is not None), default=None)


def _axis_data(candidate, mask, directions, horizon, record):
    """Return validated edge data while annotating its reason and angular residuals."""
    try:
        ends = np.asarray([candidate["base"], candidate["top"]], dtype=float)
        score = float(candidate["score"])
        bounds = np.array(mask.shape[::-1]) - 1
        if (ends.shape != (2, 2) or not np.isfinite(ends).all()
                or not ((ends > 0) & (ends < bounds)).all() or not 0 <= score <= 1):
            return None
        base, top = ends
        if base[1] - top[1] < 12:
            return None
        # The visible shaft should follow this object; rounding at a physical
        # corner can leave its extrapolated intersection just outside the mask.
        samples = top + np.linspace(0.10, 0.90, 9)[:, None] * (base - top)
        height, width = mask.shape
        radius = int(np.clip(np.ceil(np.linalg.norm(base - top) * 0.012), 3, 14))
        pixels = np.rint(samples).astype(int)

        def near_mask(point, distance):
            x, y = point
            return mask[max(0, y - distance):min(height, y + distance + 1),
                        max(0, x - distance):min(width, x + distance + 1)].any()

        missed = [index for index, point in enumerate(pixels) if not near_mask(point, radius)]
        # One shallow indent may be a local segmentation error. Longer gaps,
        # displaced endpoints, and edges outside the mask remain unsupported.
        if missed and (len(missed) > 1 or missed[0] in (0, len(pixels) - 1)
                       or not near_mask(pixels[missed[0]], min(18, int(np.ceil(1.6 * radius))))):
            record["reason"] = "shaft_outside_object_mask"
            return None
        if directions is None:
            return base, top, score, None
        evidence = candidate["evidence"]
        sign = float(horizon @ np.r_[base, 1.0])
        if abs(sign) < 1e-6:
            return None
        vertical = _angle(base, top, directions["v"], anchor=base)
        top_residual = _boundary_residual(evidence, "top", directions)
        base_residual = _boundary_residual(evidence, "base", directions)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None

    record["angles_degrees"] = {"axis": vertical, "top_boundary": top_residual, "base_boundary": base_residual}
    if vertical is None or vertical > _MAX_VERTICAL_ANGLE:
        record["reason"] = "vertical_mismatch"
        return None
    if any(residual is None or residual > _MAX_BOUNDARY_ANGLE for residual in (top_residual, base_residual)):
        record["reason"] = "horizontal_boundary_mismatch"
        return None
    record["reason"] = "surface_contact_pending"
    return base, top, score, sign


def _contact_tolerance(shape, length):
    # Full-resolution masks have larger pixel uncertainty, but a gap should
    # remain small compared with the object's projected edge.
    return float(np.clip(min(0.004 * max(shape), 0.025 * length), 3.5, 16))


def _surface_contacts(labels, areas, base, top):
    """Probe just below a foot along the projected downward axis."""
    span = base - top
    length = np.linalg.norm(span)
    downward = span / length
    radius = int(np.clip(np.ceil(length * 0.055), 3, 32))
    contact_distance = _contact_tolerance(labels.shape, length)
    height, width = labels.shape
    x, y = np.rint(base).astype(int)
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dx, dy = xx - base[0], yy - base[1]
    below = dx * downward[0] + dy * downward[1]
    sideways = dx * downward[1] - dy * downward[0]
    probe = (below >= 0.5) & (below <= radius) & (abs(sideways) <= radius)
    if not probe.any():
        return {}

    nearby = labels[y0:y1, x0:x1][probe]
    distances = np.hypot(dx, dy)[probe]
    axis_strip = abs(sideways[probe]) <= np.clip(length * 0.002, 0.75, 2.5)
    min_area = max(16, _MIN_SURFACE_COMPONENT_FRACTION * labels.size)
    contacts = {}
    for component in np.unique(nearby):
        if component == 0 or areas[component] < min_area:
            continue
        pixels = nearby == component
        directly_below = pixels & axis_strip
        if not directly_below.any():
            continue
        fraction = float(np.mean(pixels))
        closest = float(np.min(distances[directly_below]))
        if fraction >= _MIN_CONTACT_FRACTION and closest <= contact_distance:
            contacts[int(component)] = {
                "local_surface_fraction": fraction, "closest_surface_px": closest, "area_px": int(areas[component]),
                "contact_tolerance_px": contact_distance,
            }
    return contacts


def _box_neighbors_foot(box, base, pad):
    left, top, right, bottom = box
    x, y = base
    return left - pad <= x <= right + pad and top - pad <= y <= bottom + pad


def _surface_outline(component, object_mask, directions):
    """Find silhouette boundaries along both horizontal scene directions."""
    height, width = component.shape
    scale = min(1, 1000 / max(height, width))
    size = (round(width * scale), round(height * scale))
    surface = cv2.resize(component.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    objects = cv2.resize(object_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    near_objects = cv2.dilate(objects, np.ones((5, 5), dtype=np.uint8))
    contours, _ = cv2.findContours(surface, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {}
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, max(0.9, 0.0025 * perimeter), True).reshape(-1, 2)
    evidence = {}
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        length = float(np.linalg.norm(end - start))
        if length < max(8, 0.035 * max(size)):
            continue
        if any((point <= 2).all() or (point >= edge - 3).all()
               for point, edge in zip(np.stack((start, end)).T, size)):
            continue
        x, y = np.rint(np.linspace(start, end, 13)).astype(int).T
        if np.mean(near_objects[y, x]) > 0.45:
            continue
        first, last = start / scale, end / scale
        midpoint = (first + last) / 2
        residuals = {
            key: residual for key, point in directions.items()
            if (residual := _angle(first, last, point, anchor=midpoint)) is not None
        }
        if not residuals:
            continue
        key = min(residuals, key=residuals.get)
        if key == "v" or residuals[key] > _MAX_BOUNDARY_ANGLE:
            continue
        if key not in evidence or length / scale > evidence[key]["length_px"]:
            evidence[key] = {
                "segment": [first.tolist(), last.tolist()], "angle_degrees": residuals[key], "length_px": length / scale,
            }
    return evidence


def _axis_overlap_fraction(surface, object_mask, base, top):
    points = base + np.linspace(0.15, 0.85, 15)[:, None] * (top - base)
    height, width = surface.shape
    radius = int(np.clip(np.ceil(np.linalg.norm(base - top) * 0.007), 2, 8))
    inside = covered = 0
    for x, y in np.rint(points).astype(int):
        patch = np.s_[max(0, y - radius):min(height, y + radius + 1),
                      max(0, x - radius):min(width, x + radius + 1)]
        foreground = object_mask[patch]
        inside += np.count_nonzero(foreground)
        covered += np.count_nonzero(foreground & surface[patch])
    # A projected edge can be just outside its rasterized silhouette, where
    # the floor is visible alongside the object. Only count interior overlap.
    return float(covered / inside) if inside else 0.0


def _object_continues_below(mask, base, top):
    span = base - top
    length = np.linalg.norm(span)
    downward = span / length
    sideways = np.array([downward[1], -downward[0]])
    margin = _contact_tolerance(mask.shape, length)
    offsets = np.linspace(-1.0, 1.0, 9) * np.clip(0.007 * length, 2.0, 6.0)
    depths = margin + np.linspace(1.0, np.clip(0.015 * length, 3.0, 10.0), 4)
    column_starts = base + offsets[:, None] * sideways
    height, width = mask.shape

    def foreground(direction):
        points = column_starts[:, None, :] + direction * depths[None, :, None] * downward
        x, y = np.moveaxis(np.rint(points).astype(int), -1, 0)
        valid = (0 <= x) & (x < width) & (0 <= y) & (y < height)
        return valid & mask[y.clip(0, height - 1), x.clip(0, width - 1)]

    # A nearby continuous object column indicates a shaft or panel ending
    # above the physical foot, even if the surface is visible beside it.
    return bool(np.any(np.all(foreground(-1) & foreground(1), axis=1)))


def _same_support(first, second):
    intersection = np.count_nonzero(first & second)
    union = np.count_nonzero(first) + np.count_nonzero(second) - intersection
    return intersection >= 0.95 * union


def _assess_surface(image, backend, query, kind, detection, masks, eligible, directions, pad, *, refine=False):
    try:
        surface = backend.segment(image, detection.box)
    except BackendUnavailableError as error:
        return _result("support_backend_unavailable", f"Surface segmentation is unavailable. {error}", {}), None
    except (RuntimeError, ValueError) as error:
        return _result("support_backend_error", f"Surface segmentation failed. {error}", {}), None
    result = _assess_surface_mask(surface, query, kind, detection, masks, eligible, directions, pad)
    if refine and result[0]["reason"] == "uncertain_common_support":
        repaired = _refine_surface(image, backend, query, kind, detection, masks, eligible, directions, pad,
                                   surface, result[0]["diagnostics"]["roles"])
        if repaired is not None:
            return repaired
    return result


def _usable_surface(surface, shape):
    return isinstance(surface, np.ndarray) and surface.shape == shape and surface.dtype == np.bool_ and surface.any()


def _visible_components(surface, object_mask):
    visible = surface & ~object_mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(visible.astype(np.uint8), connectivity=4)
    return labels, stats[:, cv2.CC_STAT_AREA]


def _assess_surface_mask(surface, query, kind, detection, masks, eligible, directions, pad):
    diagnostics = {}
    if not _usable_surface(surface, masks["reference"].shape):
        reason = "invalid_floor_mask" if kind == "floor" else "invalid_surface_mask"
        return _result(reason, "The segmenter returned no usable support mask.", diagnostics), None

    object_mask = masks["reference"] | masks["target"]
    labels, areas = _visible_components(surface, object_mask)
    supported = {role: {} for role in ROLES}
    diagnostics["roles"] = {role: {} for role in ROLES}
    for role, axes in eligible.items():
        for axis, source in sorted(axes, key=lambda item: -item[0][2]):
            record = dict(source)
            diagnostics["roles"][role][record["index"]] = record
            base, top, _, _ = axis
            fraction = _axis_overlap_fraction(surface, masks[role], base, top)
            record["axis_surface_fraction"] = fraction
            if fraction > _MAX_AXIS_SURFACE_FRACTION:
                record["reason"] = "surface_overlaps_axis"
                continue
            if _object_continues_below(masks[role], base, top):
                record["reason"] = "object_continues_below_base"
                continue
            if not _box_neighbors_foot(detection.box, base, pad):
                record["reason"] = "outside_detected_surface_box"
                continue
            contacts = _surface_contacts(labels, areas, base, top)
            record["contacts"] = [{"component": label, **evidence} for label, evidence in contacts.items()]
            record["reason"] = "surface_contact" if contacts else "no_surface_contact"
            for label in contacts:
                supported[role].setdefault(label, (axis, record["index"]))

    common = supported["reference"].keys() & supported["target"].keys()
    if len(common) != 1:
        return _result(
            "uncertain_common_support", "One continuous visible support region must reach both feet.", diagnostics,
        ), None
    component = next(iter(common))
    component_mask = labels == component
    if kind != "floor" and directions is not None:
        outline = _surface_outline(component_mask, object_mask, directions)
        diagnostics["outline"] = outline
        if len(outline) != 2:
            return _result(
                "insufficient_support_outline", f"The {query} needs visible borders along two horizontal directions.",
                diagnostics,
            ), component_mask

    pair = {role: supported[role][component] for role in ROLES}
    base_r, _, _, side_r = pair["reference"][0]
    base_t, _, _, side_t = pair["target"][0]
    if np.linalg.norm(base_r - base_t) < 2 or (side_r is not None and np.sign(side_r) != np.sign(side_t)):
        return _result(
            "inconsistent_edges", "Support contacts need distinct feet on the same side of the horizon.", diagnostics,
        ), None
    diagnostics["shared_surface_component"] = component
    diagnostics["selected_candidate_indices"] = {role: pair[role][1] for role in ROLES}
    endpoints = {role: [point.tolist() for point in pair[role][0][:2]] for role in ROLES}
    return _result(
        f"observed_common_{kind}", f"One connected visible {query} region reaches both feet.", diagnostics, endpoints,
    ), component_mask


def _interior_point(mask):
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    _, radius, _, point = cv2.minMaxLoc(distance)
    return point if radius >= 3 else None


def _refine_surface(image, backend, query, kind, detection, masks, eligible, directions, pad, original, roles):
    reasons = [{axis["reason"] for axis in roles[role].values()} for role in ROLES]
    touching = ["surface_contact" in evidence for evidence in reasons]
    if sum(touching) != 1 or "no_surface_contact" not in reasons[touching.index(False)]:
        return None

    contacts = {contact["component"] for axes in roles.values() for axis in axes.values()
                for contact in axis.get("contacts", ())}
    if len(contacts) != 1:
        return None
    component_id, = contacts
    labels, areas = _visible_components(original, masks["reference"] | masks["target"])
    witnessed = labels == component_id
    other = areas >= max(16, _MIN_SURFACE_COMPONENT_FRACTION * labels.size)
    other[[0, component_id]] = False
    other_supports = other[labels]

    # Prompt from the original contact component, away from its boundary
    # and independent of the disputed foot. Never bridge another component.
    positive = _interior_point(witnessed)
    negatives = tuple(_interior_point(masks[role]) for role in ROLES)
    if positive is None or not _box_neighbors_foot(detection.box, positive, 0) or None in negatives:
        return None
    try:
        predictions = backend.segment_support(image, detection.box, (positive,), negatives)
    except BackendUnavailableError as error:
        return _result("support_backend_unavailable", f"Surface refinement is unavailable. {error}", {}), None
    except (RuntimeError, TypeError, ValueError) as error:
        return _result("support_backend_error", f"Surface refinement failed. {error}", {}), None
    if not isinstance(predictions, (tuple, list)):
        return _result("support_backend_error", "Surface refinement returned no usable mask candidates.", {}), None
    verified = []
    for surface in predictions[:3]:
        if not _usable_surface(surface, original.shape) or not _same_support(original, surface):
            continue
        result, component = _assess_surface_mask(surface, query, kind, detection, masks, eligible, directions, pad)
        if (result["status"] == "ok" and _same_support(component, witnessed)
                and not np.any(component & other_supports)):
            verified.append((result, component))
    if not verified:
        return None
    result, component = verified[0]
    if any(other["objects"] != result["objects"] or not _same_support(component, mask) for other, mask in verified[1:]):
        diagnostics = {"verified_hypothesis_count": len(verified)}
        return _result("ambiguous_support_detection", "Point-prompted support masks disagree.", diagnostics), None
    result["diagnostics"]["support_mask_source"] = "box_and_points"
    return result, component


def _surface_detections(image, backend, query, kind, eligible, pad):
    raw = backend.detect(image, {"reference": query})
    detections = _validated_detections(raw, image.shape[:2])["reference"]
    records = []
    plausible = []
    for index, candidate in enumerate(detections):
        covers_feet = all(any(_box_neighbors_foot(candidate.box, axis[0], pad) for axis, _ in axes)
                          for axes in eligible.values())
        label_terms = candidate.label.casefold().split()
        matches_surface = not label_terms or any(term in _SURFACE_LABELS[kind] for term in label_terms)
        qualifies = candidate.score >= _MIN_SURFACE_SCORE and covers_feet and matches_surface
        records.append({
            "box": [float(value) for value in candidate.box], "score": float(candidate.score),
            "label": candidate.label, "neighbors_both_roles": covers_feet, "matches_surface": matches_surface,
            "qualifies": qualifies,
        })
        if qualifies:
            plausible.append((index, candidate))
    return records, plausible


def _measure_surface(image, backend, query, kind, masks, eligible, directions, uncertain_high_surfaces, required,
                     *, refine=False):
    diagnostics = {"query": query, "support_type": kind, "candidates": []}
    pad = float(np.clip(0.006 * max(image.shape[:2]), 5, 26))
    try:
        diagnostics["candidates"], plausible = _surface_detections(image, backend, query, kind, eligible, pad)
    except BackendUnavailableError as error:
        return _result("support_backend_unavailable", f"Surface detection is unavailable. {error}", diagnostics)
    except (RuntimeError, ValueError) as error:
        return _result("support_backend_error", f"Surface detection failed. {error}", diagnostics)
    if required is not None:
        plausible = [entry for entry in plausible if entry[0] == required["candidate_index"]]
    if not plausible:
        return _result("support_not_detected", f"No {query} detection reaches viable feet for both roles.", diagnostics)
    if len(plausible) > (1 if kind == "floor" else _MAX_RAISED_CANDIDATES):
        return _result("ambiguous_support_detection", f"Multiple {query} detections reach both roles.", diagnostics)

    diagnostics["candidate_attempts"] = []
    outcomes = []
    verified = []
    for index, detection in sorted(plausible, key=lambda entry: -entry[1].score):
        result, component = _assess_surface(image, backend, query, kind, detection, masks, eligible, directions, pad,
                                            refine=refine)
        if result["reason"].startswith("support_backend_"):
            return dict(result, diagnostics=diagnostics)
        if result["reason"] == "ambiguous_support_detection":
            return dict(result, diagnostics={**diagnostics, **result["diagnostics"]})
        if result["reason"] == "insufficient_support_outline":
            uncertain_high_surfaces.append(component)
        if result["status"] == "ok":
            if required is not None and not _same_support(component, required["mask"]):
                result = _result(
                    "required_support_changed", "The validated surface differs from the scene geometry proposal.",
                    result["diagnostics"],
                )
            elif kind == "floor" and any(_same_support(component, other) for other in uncertain_high_surfaces):
                result = _result(
                    "conflicting_support_labels", "The floor query matched an unresolved raised support surface.",
                    result["diagnostics"],
                )
            else:
                verified.append((index, result, component))
        diagnostics["candidate_attempts"].append({"index": index, "status": result["status"], "reason": result["reason"]})
        outcomes.append((index, result))

    if verified:
        diagnostics["verified_candidate_indices"] = sorted(index for index, _, _ in verified)
        index, result, component = verified[0]
        if any(other["objects"] != result["objects"] or not _same_support(component, mask)
               for _, other, mask in verified[1:]):
            return _result("ambiguous_support_detection", "Distinct verified surfaces reach both feet.", diagnostics)
    else:
        index, result = outcomes[0]
    diagnostics.update(result["diagnostics"], selected_surface_candidate_index=index)
    return dict(result, diagnostics=diagnostics)


def _retry_surface_masks(image, backend, masks, eligible, directions, attempts):
    outcomes = []
    for initial in attempts:
        kind, query = initial["support_type"], initial["query"]
        if kind != "floor" and initial["reason"] == "uncertain_common_support":
            outcomes.append(_measure_surface(image, backend, query, kind, masks, eligible, directions, [], None,
                                             refine=True))
    verified = [result for result in outcomes if result["status"] == "ok"]
    unresolved = any(result["reason"] == "ambiguous_support_detection" or result["reason"].startswith("support_backend_")
                     for result in outcomes)
    return verified[0] if len(verified) == 1 and not unresolved else None, outcomes


def _support_inputs(image, observation, edge_observations):
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or image.size == 0 or not isinstance(observation, MarkerlessObservation)
            or observation.status != "ok" or not isinstance(edge_observations, Mapping)):
        return None, ("invalid_input", "Provide an image, segmented objects and their edge observations.")

    objects = {role: getattr(observation, role) for role in ROLES}
    masks = {}
    for role, observed in objects.items():
        mask = getattr(observed, "mask", None)
        if (not isinstance(mask, np.ndarray) or mask.shape != image.shape[:2]
                or mask.dtype != np.bool_ or not mask.any()):
            return None, ("invalid_input", f"The {role} needs a nonempty full-image mask.")
        edges = edge_observations.get(role, {})
        if (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
                or (isinstance(edges, Mapping) and edges.get("status") == "cropped_object")):
            return None, ("cropped_object", f"The {role} reaches the image border.")
        candidates = edges.get("candidates") if isinstance(edges, Mapping) else None
        if (not isinstance(candidates, Sequence) or not candidates or edges.get("status") != "ok"):
            return None, ("insufficient_edge_evidence", f"The {role} needs a visible top and base edge.")
        masks[role] = mask
    return masks, None


def _eligible_axes(edge_observations, masks, directions=None, horizon=None):
    eligible = {role: [] for role in ROLES}
    roles = {role: [] for role in ROLES}
    for role in ROLES:
        for index, candidate in enumerate(edge_observations[role]["candidates"]):
            record = {"index": index, "reason": "invalid_edge"}
            roles[role].append(record)
            axis = _axis_data(candidate, masks[role], directions, horizon, record)
            if axis is not None:
                eligible[role].append((axis, record))
    return eligible, roles


def find_rectangular_support_candidates(
    image: np.ndarray,
    observation: MarkerlessObservation,
    edge_observations: Mapping[str, Mapping],
    backend: MarkerlessBackend | None,
    *,
    audit: dict | None = None,
) -> list[dict]:
    """Propose in-memory masks for board or tabletop perimeter analysis.

    Each mask is one visible component with directly witnessed contact beside
    both roles. The perimeter shape and scene geometry still need validation.
    The optional audit distinguishes a complete search from unevaluated alternatives.
    """
    unchecked = []
    if audit is not None:
        audit.update(complete=False, unchecked=unchecked)
    masks, failure = _support_inputs(image, observation, edge_observations)
    if failure or backend is None:
        return []
    eligible, _ = _eligible_axes(edge_observations, masks)
    if not all(eligible.values()):
        return []

    proposals = []
    pad = float(np.clip(0.006 * max(image.shape[:2]), 5, 26))
    for query, kind in _SURFACE_QUERIES:
        if kind == "floor":
            continue
        try:
            _, plausible = _surface_detections(image, backend, query, kind, eligible, pad)
        except (RuntimeError, ValueError):
            unchecked.append({"query": query, "reason": "detection_failed"})
            continue
        if len(plausible) > _MAX_RAISED_CANDIDATES:
            unchecked.append({"query": query, "reason": "too_many_candidates"})
            continue
        for index, detection in plausible:
            result, mask = _assess_surface(image, backend, query, kind, detection, masks, eligible, None, pad)
            if result["reason"].startswith("support_backend_") or result["reason"] == "invalid_surface_mask":
                unchecked.append({"query": query, "candidate_index": index, "reason": result["reason"]})
            if result["status"] == "ok" and not any(_same_support(mask, prior["mask"]) for prior in proposals):
                proposals.append({"query": query, "support_type": kind, "candidate_index": index, "mask": mask})
    if audit is not None:
        audit["complete"] = not unchecked
    return proposals


def select_measurement_pair(
    image: np.ndarray,
    observation: MarkerlessObservation,
    edge_observations: Mapping[str, Mapping],
    geometry: Mapping,
    backend: MarkerlessBackend | None,
    *,
    required_surface: Mapping | None = None,
) -> dict:
    """Select [base, top] for each role if visible support evidence reaches both.

    The input edge dictionaries come from `locate_measurement_edges`. The scene
    geometry provides homogeneous v, h1 and h2 vanishing points. A qualifying
    floor, board or tabletop must provide one connected visible region adjacent
    to both feet. Elevated surfaces also need a visible outline compatible with
    two horizontal scene directions. Contact is evidence for the same-plane assumption.
    Pass the support proposal used for scene geometry as `required_surface` to
    require the same detected surface and visible component in the final check.
    """
    diagnostics = {
        "floor_candidates": [], "roles": {}, "surface_attempts": [],
        "assumption": "The two feet stand on the same physical plane; contact is inferred from visible surface evidence.",
    }
    masks, failure = _support_inputs(image, observation, edge_observations)
    if failure:
        reason, message = failure
        return _result(reason, message, diagnostics)
    try:
        directions, horizon = _scene_directions(geometry)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return _result("invalid_scene_geometry", f"The scene needs independent vanishing directions. {error}", diagnostics)

    eligible, diagnostics["roles"] = _eligible_axes(edge_observations, masks, directions, horizon)
    if not all(eligible.values()):
        return _result("inconsistent_edges", "Each object needs an edge aligned with the recovered scene directions.", diagnostics)

    if backend is None:
        return _result("support_backend_unavailable", "The support surface backend is unavailable.", diagnostics)

    queries = _SURFACE_QUERIES
    if required_surface is not None:
        required = required_surface if isinstance(required_surface, Mapping) else {}
        queries = tuple((query, kind) for query, kind in _SURFACE_QUERIES
                        if query == required.get("query") and kind == required.get("support_type") and kind != "floor")
        index, mask = required.get("candidate_index"), required.get("mask")
        if (not queries or type(index) is not int or index < 0 or not isinstance(mask, np.ndarray)
                or mask.shape != image.shape[:2] or mask.dtype != np.bool_ or not mask.any()):
            return _result("invalid_required_surface", "Provide a board or tabletop proposal from this image.", diagnostics)

    best = None
    uncertain_high_surfaces = []
    for query, kind in queries:
        attempt = _measure_surface(
            image, backend, query, kind, masks, eligible, directions, uncertain_high_surfaces, required_surface,
        )
        details = attempt["diagnostics"]
        diagnostics["surface_attempts"].append({
            "status": attempt["status"], "reason": attempt["reason"],
            **{key: value for key, value in details.items() if key != "roles"},
        })
        if kind == "floor":
            diagnostics["floor_candidates"] = details["candidates"]
            if "selected_surface_candidate_index" in details:
                diagnostics["selected_floor_candidate_index"] = details["selected_surface_candidate_index"]
        if (attempt["status"] == "ok" or attempt["reason"].startswith("support_backend_")
                or attempt["reason"] == "ambiguous_support_detection" and details.get("verified_candidate_indices")):
            best = attempt
            break
        if best is None or best["reason"] == "support_not_detected":
            best = attempt

    if (required_surface is None and best["reason"] == "uncertain_common_support"
            and callable(getattr(backend, "segment_support", None))
            and not any(attempt["reason"] == "ambiguous_support_detection" for attempt in diagnostics["surface_attempts"])):
        recovered, outcomes = _retry_surface_masks(
            image, backend, masks, eligible, directions, diagnostics["surface_attempts"],
        )
        diagnostics["surface_refinement_attempts"] = [
            {"query": attempt["diagnostics"]["query"], "status": attempt["status"], "reason": attempt["reason"],
             "message": attempt["message"]}
            for attempt in outcomes
        ]
        if recovered is not None:
            best = recovered

    details = best["diagnostics"]
    for role, indexed in details.get("roles", {}).items():
        roles = diagnostics["roles"][role]
        diagnostics["roles"][role] = [indexed.get(record["index"], record) for record in roles]
    if best["status"] == "ok":
        diagnostics["support_type"] = details["support_type"]
        diagnostics["support_query"] = details["query"]
        diagnostics["selected_surface_candidate_index"] = details["selected_surface_candidate_index"]
        diagnostics["shared_surface_component"] = details["shared_surface_component"]
        diagnostics["selected_candidate_indices"] = details["selected_candidate_indices"]
        if "support_mask_source" in details:
            diagnostics["support_mask_source"] = details["support_mask_source"]
        if details["support_type"] == "floor":
            diagnostics["shared_floor_component"] = details["shared_surface_component"]
    return dict(best, diagnostics=diagnostics)
