from importlib.util import find_spec
import unittest

if find_spec("torch") is None:
    raise unittest.SkipTest("HOPE fitting uses optional PyTorch")

from tools.fit_hope_edges import _validate_split


def row(identity, group, scene, signature):
    return {"id": identity, "partition": group, "scene": scene, "image_sha256": signature}


class HopeSplitTests(unittest.TestCase):
    def test_two_objects_in_one_training_scene_are_allowed(self):
        _validate_split([
            row("a", "train", "scene1", "hash1"),
            row("b", "train", "scene1", "hash1"),
            row("c", "validation", "scene2", "hash2"),
            row("d", "test", "scene3", "hash3"),
        ])

    def test_rejects_shared_scene_and_duplicate_photo(self):
        training = row("a", "train", "scene1", "hash1")
        validation = row("b", "validation", "scene2", "hash2")
        for test in (row("c", "test", "scene1", "hash3"), row("c", "test", "scene3", "hash1")):
            with self.subTest(test=test), self.assertRaises(ValueError):
                _validate_split([training, validation, test])
