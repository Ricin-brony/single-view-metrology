"""Local Grounding DINO and SAM 2 inference for markerless measurement."""

from collections.abc import Mapping

import cv2
import numpy as np

from .markerless import BackendUnavailableError, Box, Detection, Direction, SpatialView, _SPATIAL_CONTEXT_MIN_SCORE


DETECTOR_MODEL = "IDEA-Research/grounding-dino-tiny"
DETECTOR_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
SEGMENTER_MODEL = "facebook/sam2.1-hiera-tiny"
SEGMENTER_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"


class HuggingFaceBackend:
    """Use local checkpoint files to locate and segment objects in BGR images."""

    def __init__(
        self,
        *,
        device="auto",
        detector_model=DETECTOR_MODEL,
        detector_revision=None,
        segmenter_model=SEGMENTER_MODEL,
        segmenter_revision=None,
        box_threshold=0.30,
        text_threshold=0.25,
    ):
        if not isinstance(device, str) or (
            device not in ("auto", "cpu", "cuda") and
            not (device.startswith("cuda:") and device[5:].isdecimal())
        ):
            raise ValueError("Markerless device must be auto, cpu, cuda, or cuda:N")
        if not 0 < box_threshold <= 1 or not 0 < text_threshold <= 1:
            raise ValueError("Markerless confidence thresholds must be in (0, 1]")
        self._device = device
        self._detector_model = str(detector_model)
        self._detector_revision = detector_revision or (
            DETECTOR_REVISION if self._detector_model == DETECTOR_MODEL else None
        )
        self._segmenter_model = str(segmenter_model)
        self._segmenter_revision = segmenter_revision or (
            SEGMENTER_REVISION if self._segmenter_model == SEGMENTER_MODEL else None
        )
        self._box_threshold = box_threshold
        self._text_threshold = text_threshold
        self._torch = None
        self._transformers = None
        self._detector = None
        self._segmenter = None

    @property
    def metadata(self):
        """Describe the local model choices and the resolved inference device."""
        metadata = {
            "name": "huggingface",
            "device": self._device,
            "detector": {"model": self._detector_model, "revision": self._detector_revision},
            "segmenter": {"model": self._segmenter_model, "revision": self._segmenter_revision},
            "box_threshold": self._box_threshold,
            "text_threshold": self._text_threshold,
        }
        if self._torch is not None:
            metadata["torch"] = self._torch.__version__
            metadata["transformers"] = self._transformers.__version__
            if self._device.startswith("cuda:"):
                metadata["cuda_peak_allocated_bytes"] = self._torch.cuda.max_memory_allocated(self._device)
        return metadata

    def _load_runtime(self):
        if self._torch is not None:
            return
        try:
            import torch
            import transformers
        except (ImportError, OSError, RuntimeError) as error:
            raise BackendUnavailableError(
                "Install compatible PyTorch, TorchVision, and Transformers (4.57.3 or later) "
                f"for local markerless inference: {error}"
            ) from error
        if self._device == "auto":
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self._device.startswith("cuda"):
            index = int(self._device.partition(":")[2] or "0")
            if index >= torch.cuda.device_count():
                raise BackendUnavailableError(
                    f"Requested markerless device {self._device} is unavailable. "
                    "Select cpu or install a CUDA-enabled PyTorch build."
                )
            self._device = f"cuda:{index}"
        self._torch, self._transformers = torch, transformers

    def _load_pair(self, model_id, revision, processor_class, model_class, **model_options):
        self._load_runtime()
        try:
            processor_type = getattr(self._transformers, processor_class)
            model_type = getattr(self._transformers, model_class)
        except (AttributeError, ImportError, OSError, RuntimeError) as error:
            raise BackendUnavailableError(
                f"Cannot import {processor_class} and {model_class}. "
                f"Check the TorchVision and Transformers installation: {error}"
            ) from error
        local_options = {"local_files_only": True}
        if revision is not None:
            local_options["revision"] = revision
        try:
            processor = processor_type.from_pretrained(model_id, **local_options)
            model = model_type.from_pretrained(
                model_id, use_safetensors=True, **local_options, **model_options,
            )
        except (OSError, ValueError) as error:
            requested_revision = f" at revision {revision}" if revision else ""
            revision_flag = f" --revision {revision}" if revision else ""
            raise BackendUnavailableError(
                f"Cannot load local model {model_id!r}{requested_revision}. "
                "Supply a complete local checkpoint directory or populate the Hugging Face cache with "
                f"`hf download {model_id}{revision_flag} --include '*.json' '*.txt' model.safetensors`: {error}"
            ) from error
        return processor, model.to(self._device).eval()

    def detect(self, image: np.ndarray, descriptions: Mapping[str, str]) -> dict[str, list[Detection]]:
        """Return candidates in original image coordinates, grouped by prompt role."""
        return self._detect(image, descriptions, box_threshold=self._box_threshold)

    def _detect(
        self, image: np.ndarray, descriptions: Mapping[str, str], *, box_threshold: float,
    ) -> dict[str, list[Detection]]:
        if not descriptions:
            return {}
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        if self._detector is None:
            self._detector = self._load_pair(
                self._detector_model, self._detector_revision, "AutoProcessor",
                "AutoModelForZeroShotObjectDetection", disable_custom_kernels=True,
            )
        processor, model = self._detector
        candidates_by_prompt = {}
        results_by_role = {}
        # A pass per distinct phrase keeps roles independent of the decoded token labels.
        for role, description in descriptions.items():
            prompt = description.strip().lower().rstrip(".") + "."
            if prompt not in candidates_by_prompt:
                inputs = processor(images=rgb, text=prompt, return_tensors="pt").to(self._device)
                with self._torch.inference_mode():
                    outputs = model(**inputs)
                    result = processor.post_process_grounded_object_detection(
                        outputs, inputs["input_ids"], threshold=box_threshold,
                        text_threshold=self._text_threshold, target_sizes=[(height, width)],
                    )[0]
                candidates = []
                for box, score, label in zip(
                    result["boxes"].tolist(), result["scores"].tolist(), result["text_labels"],
                    strict=True,
                ):
                    if not np.all(np.isfinite(box)) or not 0 <= score <= 1:
                        continue
                    x1, y1, x2, y2 = np.clip(box, 0, (width, height, width, height)).tolist()
                    if x1 < x2 and y1 < y2:
                        candidates.append(Detection((x1, y1, x2, y2), score, label))
                candidates_by_prompt[prompt] = candidates
            results_by_role[role] = list(candidates_by_prompt[prompt])
        return results_by_role

    def segment(self, image: np.ndarray, box: Box) -> np.ndarray:
        """Return one boolean object mask at the full resolution of the BGR image."""
        return self._segment_masks(image, box, multimask_output=False)[0]

    def segment_support(self, image: np.ndarray, box: Box, positive_points, negative_points) -> tuple[np.ndarray, ...]:
        """Return up to three masks from one box and foreground/background pixel points."""
        try:
            bounds = np.asarray(box, dtype=float)
            positive, negative = tuple(positive_points), tuple(negative_points)
            points = np.asarray(positive + negative, dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Provide a support box and sequences of xy points.") from error
        size = np.array(image.shape[:2][::-1])
        if (bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[:2] < 0)
                or np.any(bounds[2:] > size) or np.any(bounds[:2] >= bounds[2:])):
            raise ValueError("The support box must be an ordered xyxy rectangle in the scene photo.")
        if (not positive or points.shape != (len(positive) + len(negative), 2)
                or not np.isfinite(points).all() or np.any(points < 0) or np.any(points >= size)):
            raise ValueError("Provide at least one positive support point and keep all xy points in the scene photo.")
        foreground = points[:len(positive)]
        if np.any(foreground < bounds[:2]) or np.any(foreground > bounds[2:]):
            raise ValueError("Positive support points must be inside the support box.")
        labels = [1] * len(positive) + [0] * len(negative)
        masks = self._segment_masks(
            image, tuple(bounds.tolist()), multimask_output=True,
            input_points=[[points.tolist()]], input_labels=[[labels]],
        )
        return tuple(masks[:3])

    def _segment_masks(self, image, box, *, multimask_output, **point_prompt):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self._segmenter is None:
            self._segmenter = self._load_pair(
                self._segmenter_model, self._segmenter_revision, "Sam2Processor", "Sam2Model",
            )
        processor, model = self._segmenter
        inputs = processor(
            images=rgb, input_boxes=[[list(box)]], return_tensors="pt", **point_prompt,
        ).to(self._device)
        with self._torch.inference_mode():
            outputs = model(**inputs, multimask_output=multimask_output)
            masks = processor.post_process_masks(
                outputs.pred_masks.cpu(), inputs["original_sizes"].cpu().tolist(), binarize=True,
            )
        masks = masks[0].cpu().numpy() if len(masks) == 1 else None
        if (masks is None or masks.ndim != 4 or masks.shape[0] != 1 or masks.shape[1] == 0
                or masks.shape[2:] != image.shape[:2] or masks.dtype != np.bool_):
            raise RuntimeError("SAM 2 returned a mask with an unexpected size or data type")
        return masks[0]

    def detect_spatial_views(self, image: np.ndarray, description: str, direction: Direction) -> list[SpatialView]:
        """Redetect one phrase in intact images and overlapping side windows."""
        width = image.shape[1]
        windows = [("full original", 0, width, False), ("full mirror", 0, width, True)]
        for percent in (72, 60, 54):
            extent = round(width * percent / 100)
            if not 0 < extent < width:
                continue
            start, end = (0, extent) if direction == "left" else (width - extent, width)
            name = f"{direction} {percent}%"
            windows.extend(((name, start, end, False), (f"{name} mirror", start, end, True)))

        views = []
        for name, start, end, mirrored in windows:
            section = image[:, start:end]
            if mirrored:
                section = cv2.flip(section, 1)
            candidates = []
            threshold = min(self._box_threshold, _SPATIAL_CONTEXT_MIN_SCORE) if end - start == width else self._box_threshold
            for detection in self._detect(section, {"reference": description}, box_threshold=threshold)["reference"]:
                left, top, right, bottom = detection.box
                if mirrored:
                    left, right = end - start - right, end - start - left
                candidates.append(Detection((start + left, top, start + right, bottom), detection.score, detection.label))
            views.append(SpatialView(name, (start, end), tuple(candidates)))
        return views
