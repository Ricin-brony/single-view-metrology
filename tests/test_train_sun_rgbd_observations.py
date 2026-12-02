import unittest

import numpy as np

from tools.train_sun_rgbd_observations import _room_key, _visible_floor_contact


class SUNRGBDObservationTests(unittest.TestCase):
    def test_group_keeps_related_routes_together_and_excludes_nyu(self):
        self.assertEqual(
            _room_key("SUNRGBD/xtion/sun3ddata/brown_bm_1/route_a/frame"),
            _room_key("SUNRGBD/xtion/sun3ddata/brown_bm_2/route_b/frame2"),
        )
        self.assertIsNone(_room_key("SUNRGBD/kv1/NYUdata/NYU0054"))

    def test_contact_requires_floor_below_the_visible_boundary(self):
        object_mask = np.zeros((30, 30), dtype=bool)
        object_mask[5:21, 9:20] = True
        floor = np.zeros_like(object_mask)
        floor[21:24, 9:20] = True
        np.testing.assert_allclose(_visible_floor_contact(object_mask, floor), [14, 20])
        floor[:] = False
        floor[2:5, 9:20] = True
        self.assertIsNone(_visible_floor_contact(object_mask, floor))

    def test_floor_separated_by_occlusion_gets_no_contact_target(self):
        object_mask = np.zeros((30, 30), dtype=bool)
        object_mask[5:21, 9:20] = True
        floor = np.zeros_like(object_mask)
        floor[26:, :] = True
        self.assertIsNone(_visible_floor_contact(object_mask, floor))

    def test_floor_target_stays_on_one_visible_leg(self):
        object_mask = np.zeros((30, 30), dtype=bool)
        object_mask[6:12, 7:23] = True
        object_mask[12:21, 7:10] = True
        object_mask[12:21, 20:23] = True
        floor = np.zeros_like(object_mask)
        floor[21:, :] = True
        x, y = _visible_floor_contact(object_mask, floor).astype(int)
        self.assertTrue(object_mask[y, x])
        self.assertTrue(floor[y+1, x])
