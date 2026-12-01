"""Observe two described objects in an unmarked image before solving geometry."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil, floor, inf
from numbers import Real
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray


Box = tuple[float, float, float, float]
Status = Literal[
    "ok", "invalid_input", "backend_unavailable", "backend_error", "missing_object",
    "ambiguous_object", "invalid_mask", "same_object",
]
ROLES = ("reference", "target")
_SAME_OBJECT_MASK_IOU = 0.95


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


@dataclass(frozen=True, eq=False)
class MarkerlessObservation:
    """Observation with a diagnostic message and the detector's role candidates.

    On success both objects include full-image masks. After successful detection,
    both role keys remain available for inspecting later failures or ambiguity.
    """

    status: Status
    message: str
    detections: dict[str, tuple[Detection, ...]] = field(default_factory=dict)
    reference: ObservedObject | None = None
    target: ObservedObject | None = None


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


def observe_markerless(
    image: NDArray[np.uint8],
    reference_description: str,
    target_description: str,
    reference_height_m: float,
    backend: MarkerlessBackend | None = None,
) -> MarkerlessObservation:
    """Validate the photo, role descriptions and positive reference height in meters.

    A role is matched only if exactly one detector candidate qualifies. The backend
    owns scoring and thresholds. Each mask must have foreground inside its detector
    box. Identical boxes or a mask intersection over union of at least 0.95 are
    treated as evidence that both descriptions match the same instance. This step
    returns pixel observations for later geometry and uses no target height or
    annotation data.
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

    try:
        raw = backend.detect(image, descriptions)
        detections = _validated_detections(raw, image.shape[:2])
    except BackendUnavailableError as error:
        message = str(error).strip() or "The markerless detector is unavailable. Check its installed model files."
        return MarkerlessObservation("backend_unavailable", message)
    except (RuntimeError, ValueError) as error:
        return MarkerlessObservation("backend_error", f"Object detection failed. {error}")

    missing = [role for role in ROLES if not detections[role]]
    if missing:
        return MarkerlessObservation(
            "missing_object",
            f"No object matched {', '.join(missing)}. Update the description or check object visibility.",
            detections,
        )
    ambiguous = [role for role in ROLES if len(detections[role]) > 1]
    if ambiguous:
        return MarkerlessObservation(
            "ambiguous_object",
            f"Multiple objects matched {', '.join(ambiguous)}. Add details to identify a unique object.",
            detections,
        )

    same_object = MarkerlessObservation(
        "same_object", "Both descriptions appear to match the same object. Describe two distinct objects.",
        detections,
    )
    if detections["reference"][0].box == detections["target"][0].box:
        return same_object

    objects = {}
    for role in ROLES:
        candidate = detections[role][0]
        try:
            mask = backend.segment(image, candidate.box)
        except BackendUnavailableError as error:
            message = str(error).strip() or (
                f"The markerless segmenter is unavailable for {role}. Check its installed model files."
            )
            return MarkerlessObservation("backend_unavailable", message, detections)
        except (RuntimeError, ValueError) as error:
            return MarkerlessObservation("backend_error", f"Segmentation failed for {role}. {error}", detections)
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                or mask.shape != image.shape[:2]):
            return MarkerlessObservation(
                "invalid_mask", f"Segmentation returned no valid full-image mask for {role}.", detections,
            )
        left, top, right, bottom = candidate.box
        if not mask[floor(top):ceil(bottom), floor(left):ceil(right)].any():
            return MarkerlessObservation(
                "invalid_mask", f"The mask for {role} has no foreground inside its detector box.", detections,
            )
        objects[role] = ObservedObject(descriptions[role], candidate, mask.copy())

    reference_mask = objects["reference"].mask
    target_mask = objects["target"].mask
    intersection = np.count_nonzero(reference_mask & target_mask)
    union = np.count_nonzero(reference_mask | target_mask)
    if intersection / union >= _SAME_OBJECT_MASK_IOU:
        return same_object
    return MarkerlessObservation("ok", "Both objects localized and segmented.", detections, **objects)
