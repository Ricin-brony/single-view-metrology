"""Observe two described objects in an unmarked image before solving geometry."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil, floor, inf, isclose
from numbers import Real
import re
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray


Box = tuple[float, float, float, float]
Status = Literal[
    "ok", "invalid_input", "backend_unavailable", "backend_error", "missing_object",
    "ambiguous_object", "invalid_mask", "same_object",
]
Direction = Literal["left", "right"]
SelectionReason = Literal[
    "no_candidates", "unique_candidate", "multiple_candidates", "spatial_order",
    "spatial_side", "spatial_tie", "spatial_side_unresolved", "spatial_low_support",
    "spatial_joint_corroborated", "spatial_joint_recovered",
]
ROLES = ("reference", "target")
_SAME_OBJECT_MASK_CONTAINMENT = 0.95
_SPATIAL_MARGIN_FRACTION = 0.03
_SPATIAL_MAX_SCORE_GAP = 0.20
_SPATIAL_VIEW_MIN_SCORE = 0.42
_SPATIAL_VIEW_MIN_IOU = 0.75
_SPATIAL_VIEW_CONFLICT_SCORE = 0.60
_SPATIAL_CONTEXT_MIN_SCORE = 0.25
_CHINESE_QUERIES = {
    "椅子": "chair",
    "柜子": "cabinet",
    "箱子": "box",
    "纸箱": "cardboard box",
    "书架": "bookshelf",
    "冰箱": "refrigerator",
    "烤箱": "oven",
    "桌子": "table",
    "花瓶": "vase",
    "小柜": "small cabinet",
    "高柜": "tall cabinet",
}
_HAN_CHARACTER = re.compile(r"[\u3400-\u9fff]")
_SPATIAL_PATTERNS = (
    re.compile(
        r"(?P<side>left|right)(?:most)?\s+"
        r"(?P<query>(?!(?:of|facing|handed)\b|side\s+of\b)\S.*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?P<query>.+?)\s+on\s+(?:the\s+)?(?P<side>left|right)(?:\s+side)?",
        re.IGNORECASE,
    ),
    re.compile(r"(?:画面|畫面)?最?(?P<side>[左右])[边邊侧側]的?\s*(?P<query>\S.*)"),
    re.compile(r"(?P<query>.+?)\s*在\s*(?:画面|畫面)?最?(?P<side>[左右])[边邊侧側]"),
    re.compile(r"(?P<query>.+?)\s*[（(]\s*(?P<side>[左右])[边邊侧側]\s*[）)]"),
)


class BackendUnavailableError(RuntimeError):
    """The configured model backend or its weights could not be loaded."""


@dataclass(frozen=True)
class Detection:
    """A detector candidate and its confidence score in the interval [0, 1].

    The box is (x_min, y_min, x_max, y_max) in full-image pixels. Each extent
    is positive and bounded by [0, width] and [0, height], respectively.
    The optional label is the phrase reported by the detector.
    """

    box: Box
    score: float
    label: str = ""


@dataclass(frozen=True)
class SpatialView:
    """Detections from a reprocessed image window, in full-image coordinates."""

    name: str
    window: tuple[int, int]
    candidates: tuple[Detection, ...]


class MarkerlessBackend(Protocol):
    """Models operating on the same uint8 BGR image of shape (H, W, 3).

    Raise BackendUnavailableError when models cannot load and RuntimeError
    when inference fails.

    A backend may also provide detect_spatial_views(image, description,
    direction), returning SpatialView records for a bounded spatial retry.
    """

    def detect(
        self, image: NDArray[np.uint8], descriptions: Mapping[str, str],
    ) -> Mapping[str, Sequence[Detection]]:
        """Return all qualifying candidates by role, 'reference' or 'target'."""

    def segment(self, image: NDArray[np.uint8], box: Box) -> NDArray[np.bool_]:
        """Segment one box as an (H, W) bool mask in full-image coordinates."""


@dataclass(frozen=True, eq=False)
class ObservedObject:
    description: str
    detection: Detection
    mask: NDArray[np.bool_]

    @property
    def box(self) -> Box:
        return self.detection.box

    @property
    def score(self) -> float:
        return self.detection.score


@dataclass(frozen=True)
class RoleSelection:
    """Role resolution evidence, with a zero-based index into the detector's candidates."""

    detector_query: str
    direction: Direction | None
    selected_candidate_index: int | None
    reason: SelectionReason
    supporting_views: list[str] = field(default_factory=list, hash=False)
    selected_view: str | None = None


@dataclass(frozen=True, eq=False)
class MarkerlessObservation:
    """Observation with the detector's role candidates and selection diagnostics.

    On success both objects include full-image masks. After successful detection,
    both role keys remain available for inspecting later failures or ambiguity.
    """

    status: Status
    message: str
    detections: dict[str, tuple[Detection, ...]] = field(default_factory=dict)
    reference: ObservedObject | None = None
    target: ObservedObject | None = None
    role_selections: dict[str, RoleSelection] = field(default_factory=dict)


def _is_real(value):
    return isinstance(value, Real) and not isinstance(value, bool)


def _valid_box(box, height, width):
    if not isinstance(box, tuple) or len(box) != 4 or not all(map(_is_real, box)):
        return False
    left, top, right, bottom = box
    return 0 <= left < right <= width and 0 <= top < bottom <= height


def _validated_detections(raw, shape):
    if not isinstance(raw, Mapping):
        raise ValueError("Detector must return candidates keyed by role.")
    detections = {}
    for role in ROLES:
        candidates = raw.get(role, ())
        if not isinstance(candidates, Sequence):
            raise ValueError(f"Detector must return a sequence of candidates for {role}.")
        for candidate in candidates:
            if not isinstance(candidate, Detection):
                raise ValueError(f"Detector returned an invalid candidate for {role}.")
            if not _valid_box(candidate.box, *shape):
                raise ValueError(f"Detector returned an invalid full-image box for {role}.")
            if not _is_real(candidate.score) or not 0 <= candidate.score <= 1:
                raise ValueError(f"Detector returned an invalid confidence score for {role}.")
            if not isinstance(candidate.label, str):
                raise ValueError(f"Detector returned an invalid label for {role}.")
        detections[role] = tuple(candidates)
    return detections


def _detector_query(description: str) -> tuple[str, Direction | None]:
    """Extract one spatial wrapper, e.g. 'left chair' or 'chair on the right'.

    Prefixes also accept 'leftmost' and 'rightmost'. Chinese wrappers include
    '左边的椅子', 'chair 在右边' and 'chair（右侧）'. The exact Chinese base
    phrases translated with or without a wrapper are 椅子、柜子、箱子、纸箱、书架、
    冰箱、烤箱、桌子、花瓶、小柜 and 高柜. Other wording is passed to the detector.
    """
    phrase = description.rstrip(".。!?！？").rstrip()
    if phrase in _CHINESE_QUERIES:
        return _CHINESE_QUERIES[phrase], None
    matches = [match for pattern in _SPATIAL_PATTERNS if (match := pattern.fullmatch(phrase))]
    if len(matches) != 1:
        return description, None
    match = matches[0]
    query = match["query"].strip()
    query = _CHINESE_QUERIES.get(query, query)
    if _HAN_CHARACTER.search(query):
        return description, None
    direction = "left" if match["side"].casefold() in ("left", "左") else "right"
    return query, direction


def _select_role(
    query: str, direction: Direction | None, candidates: tuple[Detection, ...], width: int,
) -> RoleSelection:
    if not candidates:
        return RoleSelection(query, direction, None, "no_candidates")
    if direction is None:
        if len(candidates) == 1:
            return RoleSelection(query, None, 0, "unique_candidate")
        return RoleSelection(query, None, None, "multiple_candidates")

    margin = width * _SPATIAL_MARGIN_FRACTION
    wants_right = direction == "right"
    centers = [(candidate.box[0] + candidate.box[2]) / 2 for candidate in candidates]
    if len(centers) == 1:
        offset = centers[0] - width / 2
        if (offset if wants_right else -offset) < margin:
            return RoleSelection(query, direction, None, "spatial_side_unresolved")
        return RoleSelection(query, direction, 0, "spatial_side")

    order = sorted(range(len(centers)), key=centers.__getitem__, reverse=wants_right)
    index = order[0]
    if abs(centers[index] - centers[order[1]]) < margin:
        return RoleSelection(query, direction, None, "spatial_tie")

    strongest_score = max(candidate.score for candidate in candidates)
    score_gap = strongest_score - candidates[index].score
    if score_gap > _SPATIAL_MAX_SCORE_GAP and not isclose(score_gap, _SPATIAL_MAX_SCORE_GAP, abs_tol=1e-12, rel_tol=0):
        return RoleSelection(query, direction, None, "spatial_low_support")
    return RoleSelection(query, direction, index, "spatial_order")


def _box_area(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _box_intersection(first: Box, second: Box) -> float:
    return (max(0, min(first[2], second[2]) - max(first[0], second[0]))
            * max(0, min(first[3], second[3]) - max(first[1], second[1])))


def _same_view_box(first: Box, second: Box) -> bool:
    intersection = _box_intersection(first, second)
    return intersection >= _SPATIAL_VIEW_MIN_IOU * (_box_area(first) + _box_area(second) - intersection)


def _distinct_view_boxes(first: Box, second: Box) -> bool:
    return _box_intersection(first, second) < 0.90 * min(_box_area(first), _box_area(second))


def _normalized_phrase(phrase: str) -> str:
    return " ".join(phrase.casefold().split()).rstrip(".").strip()


def _matching_view_candidate(views, shape, anchor, direction, expected, phrase):
    """Require one distinct box repeated in image windows of different extents."""
    width = shape[1]
    anchor_center = (anchor.box[0] + anchor.box[2]) / 2
    sign = 1 if direction == "right" else -1
    observations = []
    for view in views:
        if (not isinstance(view, SpatialView) or not isinstance(view.name, str) or not view.name
                or not isinstance(view.window, tuple) or len(view.window) != 2
                or not 0 <= view.window[0] < view.window[1] <= width):
            raise ValueError("Spatial views must retain their original image windows.")
        start, end = view.window
        seam_margin = max(1.0, 0.012 * (end - start))
        detections = _validated_detections({"reference": view.candidates}, shape)["reference"]
        for candidate in detections:
            left, _, right, _ = candidate.box
            if left < start or right > end:
                raise ValueError("Spatial-view detection lies outside its window.")
            if (start > 0 and left - start < seam_margin) or (end < width and end - right < seam_margin):
                continue
            center_delta = (left + right) / 2 - anchor_center
            if sign * center_delta < _SPATIAL_MARGIN_FRACTION * width:
                continue
            if not _distinct_view_boxes(anchor.box, candidate.box):
                continue
            observations.append((view, candidate))

    verified = []
    for view, candidate in observations:
        if candidate.score < _SPATIAL_VIEW_MIN_SCORE:
            continue
        matching = [(other, evidence) for other, evidence in observations if _same_view_box(candidate.box, evidence.box)]
        if expected is None and not any(
            other.window == (0, width) and evidence.score >= _SPATIAL_CONTEXT_MIN_SCORE
            and _normalized_phrase(evidence.label) == phrase
            for other, evidence in matching
        ):
            continue
        if any(max(abs(a - b) for a, b in zip(view.window, other.window)) >= _SPATIAL_MARGIN_FRACTION * width
               for other, _ in matching):
            verified.append((view, candidate, list(dict.fromkeys(other.name for other, _ in matching))))

    if not verified:
        return None
    view, candidate, names = max(verified, key=lambda item: item[1].score)
    if any(not _same_view_box(candidate.box, other.box) for _, other, _ in verified):
        return None
    if expected is not None and not _same_view_box(candidate.box, expected.box):
        return None
    # A distinct, strong match farther in the requested direction can still
    # be the requested object when it is visible in only one retry window.
    selected_center = (candidate.box[0] + candidate.box[2]) / 2
    if any(other.score >= _SPATIAL_VIEW_CONFLICT_SCORE
           and sign * ((other.box[0] + other.box[2]) / 2 - selected_center) >= _SPATIAL_MARGIN_FRACTION * width
           and _distinct_view_boxes(candidate.box, other.box)
           and not _same_view_box(candidate.box, other.box)
           for _, other in observations):
        return None
    return candidate, view.name, names


def _retry_spatial_pair(backend, image, detections, selections):
    retry = getattr(backend, "detect_spatial_views", None)
    first, second = (selections[role] for role in ROLES)
    queries = {_normalized_phrase(selection.detector_query) for selection in selections.values()}
    candidates = detections["reference"]
    if (not callable(retry) or {first.direction, second.direction} != {"left", "right"}
            or len(queries) != 1 or candidates != detections["target"] or len(candidates) not in (1, 2)):
        return detections, selections

    failed = [role for role in ROLES if selections[role].selected_candidate_index is None]
    if len(failed) != 1:
        return detections, selections
    role = failed[0]
    missing = selections[role]
    if missing.reason not in ("spatial_low_support", "spatial_side_unresolved"):
        return detections, selections
    other = next(other for other in ROLES if other != role)
    anchor_index = selections[other].selected_candidate_index
    anchor = candidates[anchor_index]
    expected_index = 1 - anchor_index
    expected = candidates[expected_index] if len(candidates) == 2 else None
    try:
        views = retry(image, missing.detector_query, missing.direction)
        recovered = _matching_view_candidate(
            views, image.shape[:2], anchor, missing.direction, expected, next(iter(queries)),
        )
    except (RuntimeError, TypeError, ValueError):
        return detections, selections
    if recovered is None:
        return detections, selections

    revised, source, names = recovered
    if expected is None:
        detections = {item: pair + (revised,) for item, pair in detections.items()}
    selections = dict(selections)
    selections[role] = RoleSelection(
        missing.detector_query, missing.direction, expected_index,
        "spatial_joint_recovered" if expected is None else "spatial_joint_corroborated", names,
        source if expected is None else None,
    )
    return detections, selections


def _ambiguity_message(role: str, selection: RoleSelection) -> str:
    if selection.reason == "spatial_tie":
        return f"The {role} candidates are too close horizontally to identify the {selection.direction} object."
    if selection.reason == "spatial_side_unresolved":
        return f"The only {role} candidate is not clearly on the {selection.direction} side of the image."
    if selection.reason == "spatial_low_support":
        return f"The {selection.direction}most {role} candidate has much weaker detector support than another match."
    return f"Multiple objects matched {role}."


def observe_markerless(
    image: NDArray[np.uint8],
    reference_description: str,
    target_description: str,
    reference_height_m: float,
    backend: MarkerlessBackend | None = None,
) -> MarkerlessObservation:
    """Validate the photo, role descriptions and positive reference height in meters.

    A spatial qualifier is resolved by horizontal box centers. The selected center
    must lead the next candidate by at least 3% of image width, or sit at least 3%
    into the requested image half when there is a single candidate. A spatial
    extreme with a score more than 0.20 below the strongest match for its query
    needs independent corroboration. Opposite sides of one phrase can form a
    pair when a local backend finds the entire unresolved candidate across
    distinct image windows with a single consistent placement beside the other role.
    The boxes must agree at 0.75 IoU and one repeat must score at least 0.42.
    A distinct farther match with a score of at least 0.60 leaves the pair unresolved.
    A newly introduced object must also match the full phrase in an intact
    image view at a score of at least 0.25.
    Other phrases require a unique candidate. Each
    mask must have foreground inside its box. Identical boxes or at least 95%
    overlap relative to the smaller mask indicate possible instance or part
    reuse. This step uses no target height or annotation data.
    """
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or image.size == 0):
        return MarkerlessObservation("invalid_input", "Provide a nonempty uint8 BGR image.")
    descriptions = {"reference": reference_description, "target": target_description}
    for role, description in descriptions.items():
        if not isinstance(description, str) or not description.strip():
            return MarkerlessObservation("invalid_input", f"Provide a description for the {role} object.")
        descriptions[role] = description.strip()
    if not _is_real(reference_height_m) or not 0 < reference_height_m < inf:
        return MarkerlessObservation("invalid_input", "Provide a finite positive reference height in meters.")
    if backend is None:
        return MarkerlessObservation("backend_unavailable", "Configure the markerless detector and segmenter backend.")

    queries = {role: _detector_query(description) for role, description in descriptions.items()}
    try:
        raw = backend.detect(image, {role: query for role, (query, _) in queries.items()})
        detections = _validated_detections(raw, image.shape[:2])
    except BackendUnavailableError as error:
        message = str(error).strip() or "The markerless detector is unavailable. Check its installed model files."
        return MarkerlessObservation("backend_unavailable", message)
    except (RuntimeError, ValueError) as error:
        return MarkerlessObservation("backend_error", f"Object detection failed. {error}")

    selections = {
        role: _select_role(query, direction, detections[role], image.shape[1])
        for role, (query, direction) in queries.items()
    }
    detections, selections = _retry_spatial_pair(backend, image, detections, selections)
    diagnostics = {"detections": detections, "role_selections": selections}
    missing = [role for role in ROLES if not detections[role]]
    if missing:
        return MarkerlessObservation(
            "missing_object",
            f"No object matched {', '.join(missing)}. Update the description or check object visibility.",
            **diagnostics,
        )
    ambiguous = [
        _ambiguity_message(role, selection)
        for role, selection in selections.items()
        if selection.selected_candidate_index is None
    ]
    if ambiguous:
        return MarkerlessObservation(
            "ambiguous_object",
            " ".join(ambiguous) + " Add details to identify a unique object.",
            **diagnostics,
        )

    selected = {
        role: detections[role][index] for role, selection in selections.items()
        if (index := selection.selected_candidate_index) is not None
    }
    same_object = MarkerlessObservation(
        "same_object",
        "Both descriptions appear to match the same object or one of its parts. Describe two distinct objects.",
        **diagnostics,
    )
    if selected["reference"].box == selected["target"].box:
        return same_object

    objects = {}
    for role, candidate in selected.items():
        try:
            mask = backend.segment(image, candidate.box)
        except BackendUnavailableError as error:
            message = str(error).strip() or (
                f"The markerless segmenter is unavailable for {role}. Check its installed model files."
            )
            return MarkerlessObservation("backend_unavailable", message, **diagnostics)
        except (RuntimeError, ValueError) as error:
            return MarkerlessObservation("backend_error", f"Segmentation failed for {role}. {error}", **diagnostics)
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                or mask.shape != image.shape[:2]):
            return MarkerlessObservation(
                "invalid_mask", f"Segmentation returned no valid full-image mask for {role}.", **diagnostics,
            )
        left, top, right, bottom = candidate.box
        if not mask[floor(top):ceil(bottom), floor(left):ceil(right)].any():
            return MarkerlessObservation(
                "invalid_mask", f"The mask for {role} has no foreground inside its detector box.", **diagnostics,
            )
        objects[role] = ObservedObject(descriptions[role], candidate, mask.copy())

    reference_mask = objects["reference"].mask
    target_mask = objects["target"].mask
    intersection = np.count_nonzero(reference_mask & target_mask)
    smaller_area = min(np.count_nonzero(reference_mask), np.count_nonzero(target_mask))
    if intersection >= _SAME_OBJECT_MASK_CONTAINMENT * smaller_area:
        return same_object
    return MarkerlessObservation("ok", "Both objects localized and segmented.", **diagnostics, **objects)
