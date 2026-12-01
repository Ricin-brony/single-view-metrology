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
]
ROLES = ("reference", "target")
_SAME_OBJECT_MASK_CONTAINMENT = 0.95
_SPATIAL_MARGIN_FRACTION = 0.03
_SPATIAL_MAX_SCORE_GAP = 0.20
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


class MarkerlessBackend(Protocol):
    """Models operating on the same uint8 BGR image of shape (H, W, 3).

    Raise BackendUnavailableError when models cannot load and RuntimeError
    when inference fails.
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
    leaves the role unresolved. Other phrases require a unique candidate. Each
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
