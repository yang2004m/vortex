import inspect
import unittest

import _bootstrap

import torch

from extract_four_maps import (
    build_four_maps_20,
    extract_four_maps_single_forward,
    resize_maps,
    select_saf_by_predicted_class,
)


class MapSourceTests(unittest.TestCase):
    def test_saf_gather_is_per_batch_and_keeps_fixed_shape(self):
        saf_all = torch.arange(2 * 3 * 20 * 20, dtype=torch.float32).reshape(2, 3, 20, 20)
        pred_cls = torch.tensor([2, 0], dtype=torch.long)
        selected = select_saf_by_predicted_class(saf_all, pred_cls)
        self.assertEqual(tuple(selected.shape), (2, 1, 20, 20))
        self.assertTrue(torch.equal(selected[0, 0], saf_all[0, 2]))
        self.assertTrue(torch.equal(selected[1, 0], saf_all[1, 0]))

    def test_four_map_formulas_share_the_same_saf(self):
        saf = torch.full((1, 1, 20, 20), 2.0)
        sa = torch.full((1, 1, 20, 20), 3.0)
        psa = torch.full((1, 1, 20, 20), 5.0)
        maps = build_four_maps_20(saf, sa, psa)
        self.assertTrue(torch.all(maps["M0_SAF_only"] == 2.0))
        self.assertTrue(torch.all(maps["M1_SA_x_SAF"] == 6.0))
        self.assertTrue(torch.all(maps["M2_PSA_only"] == 5.0))
        self.assertTrue(torch.all(maps["M3_PSA_x_SAF"] == 10.0))
        resized = resize_maps(maps)
        self.assertEqual(tuple(resized["M3_PSA_x_SAF"].shape), (1, 1, 440, 440))

    def test_extractor_contains_exactly_one_forward_features_call(self):
        source = inspect.getsource(extract_four_maps_single_forward)
        self.assertEqual(source.count("model.forward_features("), 1)
        self.assertNotIn("model.forward(", source)

    def test_selection_uses_torch_gather(self):
        source = inspect.getsource(select_saf_by_predicted_class)
        self.assertIn("torch.gather", source)


if __name__ == "__main__":
    unittest.main()

