import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.markerless import BackendUnavailableError, Detection
from src.markerless_hf import HuggingFaceBackend


class HuggingFaceBackendTests(unittest.TestCase):
    def setUp(self):
        self.backend = HuggingFaceBackend(
            device="cpu", detector_revision="test-dino", segmenter_revision="test-sam",
        )
        self.image = np.zeros((7, 11, 3), dtype=np.uint8)
        self.image[0, 0] = [12, 34, 56]
        self.torch = SimpleNamespace(inference_mode=nullcontext, __version__="test")
        self.modules = {"torch": self.torch}

    def test_detection_returns_candidates_in_full_photo_coordinates(self):
        processor = Mock()
        processor.return_value.to.return_value = {"input_ids": None}
        # Grounding DINO returns one result dictionary per processed image.
        processor.post_process_grounded_object_detection.side_effect = [
            [{"boxes": np.array([[-2, 1, 12, 6], [30, 1, 40, 2]]),
              "scores": np.array([0.92, 0.83]), "text_labels": ["red box", "red box"]}],
            [{"boxes": np.array([[1, 0, 7, 7]]), "scores": np.array([0.71]),
              "text_labels": ["blue box"]}],
        ]
        transformer = SimpleNamespace(
            AutoProcessor=Mock(), AutoModelForZeroShotObjectDetection=Mock(), __version__="test",
        )
        transformer.AutoProcessor.from_pretrained.return_value = processor
        self.modules["transformers"] = transformer
        with patch.dict(sys.modules, self.modules):
            detections = self.backend.detect(self.image, {"reference": "Red box", "target": "blue box"})

        self.assertEqual([candidate.box for candidate in detections["reference"]], [(0, 1, 11, 6)])
        self.assertEqual(detections["reference"][0].label, "red box")
        self.assertAlmostEqual(detections["reference"][0].score, 0.92)
        self.assertEqual(detections["target"][0].box, (1, 0, 7, 7))
        calls = processor.call_args_list
        self.assertEqual([call.kwargs["text"] for call in calls], ["red box.", "blue box."])
        np.testing.assert_array_equal(calls[0].kwargs["images"][0, 0], [56, 34, 12])
        self.assertEqual(processor.post_process_grounded_object_detection.call_args.kwargs["target_sizes"], [(7, 11)])

    def _mock_sam(self, masks):
        processor, model_loader = Mock(), Mock()
        inputs = {"original_sizes": Mock()}
        inputs["original_sizes"].cpu.return_value.tolist.return_value = [[7, 11]]
        processor.return_value.to.return_value = inputs
        processed = Mock()
        processed.cpu.return_value.numpy.return_value = masks
        processor.post_process_masks.return_value = [processed]
        transformer = SimpleNamespace(
            Sam2Processor=Mock(), Sam2Model=model_loader, __version__="test",
        )
        transformer.Sam2Processor.from_pretrained.return_value = processor
        self.modules["transformers"] = transformer
        return processor, model_loader

    def test_segmentation_uses_the_local_revision_and_returns_a_full_size_mask(self):
        mask = np.zeros((7, 11), dtype=bool)
        mask[2, 8] = True
        processor, model_loader = self._mock_sam(mask[None, None])
        with patch.dict(sys.modules, self.modules):
            observed = self.backend.segment(self.image, (1, 2, 10, 6))

        np.testing.assert_array_equal(observed, mask)
        self.assertEqual(observed.dtype, np.bool_)
        self.assertEqual(processor.call_args.kwargs["input_boxes"], [[[1, 2, 10, 6]]])
        self.assertNotIn("input_points", processor.call_args.kwargs)
        model = model_loader.from_pretrained.return_value.to.return_value.eval.return_value
        self.assertFalse(model.call_args.kwargs["multimask_output"])
        self.assertTrue(model_loader.from_pretrained.call_args.kwargs["local_files_only"])
        self.assertTrue(model_loader.from_pretrained.call_args.kwargs["use_safetensors"])
        self.assertEqual(model_loader.from_pretrained.call_args.kwargs["revision"], "test-sam")
        self.assertEqual(self.backend.metadata["device"], "cpu")

    def test_support_masks_use_one_box_and_signed_pixel_prompts(self):
        masks = np.zeros((3, 7, 11), dtype=bool)
        masks[:, 3, 5] = True
        masks[1:, 4, 7] = True
        masks[2, 4, 8] = True
        processor, loader = self._mock_sam(masks[None])

        with patch.dict(sys.modules, self.modules):
            observed = self.backend.segment_support(
                self.image, (1, 2, 10, 6), np.array(((5.5, 3), (9, 4))), ((0, 1),),
            )

        self.assertIsInstance(observed, tuple)
        self.assertEqual(len(observed), 3)
        for actual, expected in zip(observed, masks, strict=True):
            self.assertEqual(actual.dtype, np.bool_)
            np.testing.assert_array_equal(actual, expected)
        prompt = processor.call_args.kwargs
        self.assertEqual(prompt["input_boxes"], [[[1, 2, 10, 6]]])
        self.assertEqual(prompt["input_points"], [[[[5.5, 3.0], [9.0, 4.0], [0.0, 1.0]]]])
        self.assertTrue(all(type(value) is float for point in prompt["input_points"][0][0] for value in point))
        self.assertEqual(prompt["input_labels"], [[[1, 1, 0]]])
        self.assertTrue(all(type(label) is int for label in prompt["input_labels"][0][0]))
        model = loader.from_pretrained.return_value.to.return_value.eval.return_value
        self.assertTrue(model.call_args.kwargs["multimask_output"])

    def test_support_segmentation_rejects_an_invalid_prompt_before_model_loading(self):
        for positive, negative in (((), ()), (((5, 3),), ((11, 2),)), (((0, 1),), ())):
            with self.subTest(positive=positive, negative=negative):
                with self.assertRaises(ValueError):
                    self.backend.segment_support(self.image, (1, 2, 10, 6), positive, negative)

    def test_support_segmentation_reports_malformed_predictions(self):
        for shape, dtype in (((1, 3, 7, 11), float), ((1, 3, 11, 7), bool)):
            with self.subTest(shape=shape, dtype=dtype):
                self._mock_sam(np.zeros(shape, dtype=dtype))
                with patch.dict(sys.modules, self.modules):
                    backend = HuggingFaceBackend(device="cpu")
                    with self.assertRaisesRegex(RuntimeError, "unexpected size or data type"):
                        backend.segment_support(self.image, (1, 2, 10, 6), ((5, 3),), ())

    def test_spatial_views_map_cropped_and_mirrored_boxes_to_original_pixels(self):
        image = np.zeros((7, 20, 3), dtype=np.uint8)
        image[0, 0] = 31
        image[0, -1] = 19
        with patch.object(self.backend, "_detect", return_value={"reference": [Detection((1, 1, 3, 6), 0.74)]}) as detect:
            views = self.backend.detect_spatial_views(image, "chair", "right")

        self.assertEqual(views[0].window, (0, 20))
        self.assertEqual(views[0].candidates[0].box, (1, 1, 3, 6))
        self.assertEqual(views[1].window, (0, 20))
        self.assertEqual(views[1].candidates[0].box, (17, 1, 19, 6))
        self.assertEqual(views[2].window, (6, 20))
        self.assertEqual(views[2].candidates[0].box, (7, 1, 9, 6))
        self.assertEqual(views[3].window, (6, 20))
        self.assertEqual(views[3].candidates[0].box, (17, 1, 19, 6))
        self.assertEqual(detect.call_args_list[1].args[0][0, 0, 0], 19)
        self.assertEqual([call.kwargs["box_threshold"] for call in detect.call_args_list[:3]], [0.25, 0.25, 0.30])

    def test_missing_dependencies_and_weights_explain_how_to_continue(self):
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(RuntimeError, "[Pp]yTorch.*[Tt]ransformers"):
                self.backend.segment(self.image, (1, 2, 10, 6))

        self.modules["transformers"] = SimpleNamespace(Sam2Processor=Mock(), Sam2Model=Mock(), __version__="test")
        self.modules["transformers"].Sam2Processor.from_pretrained.side_effect = OSError("missing")
        with patch.dict(sys.modules, self.modules):
            with self.assertRaisesRegex(BackendUnavailableError, "sam2.1-hiera-tiny.*test-sam.*hf download"):
                self.backend.segment(self.image, (1, 2, 10, 6))
            with self.assertRaises(BackendUnavailableError):
                self.backend.segment_support(self.image, (1, 2, 10, 6), ((5, 3),), ())


if __name__ == "__main__":
    unittest.main()
