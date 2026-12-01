"""CPU behavioral checks. Run: python -B -m unittest test_structure_supervision -v."""
from __future__ import annotations

import unittest
from pathlib import Path

import torch

from structure_supervision import FrozenDinoTeacher, ridge_target, soft_cldice, soft_skeleton


class SoftClDiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    @staticmethod
    def path():
        target = torch.zeros(1, 1, 33, 33)
        target[:, :, 16, 4:29] = 1.0
        return target

    def test_restoring_broken_path_improves_loss(self):
        target = self.path()
        broken = target.clone()
        broken[:, :, 16, 14:19] = 0
        repaired = broken.clone()
        repaired[:, :, 16, 14:19] = 0.8
        self.assertGreater(soft_cldice(broken, target).item(), soft_cldice(repaired, target).item())
        self.assertAlmostEqual(soft_cldice(target, target).item(), 0.0, places=6)
        self.assertGreater(soft_cldice(broken, target).item(), 0.05)

    def test_all_empty_is_finite_graph_zero_without_background_topology(self):
        prediction = torch.full((2, 1, 17, 17), 0.6, requires_grad=True)
        empty = torch.zeros_like(prediction)
        loss = soft_cldice(prediction, empty)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(torch.count_nonzero(prediction.grad).item(), 0)

    def test_empty_prediction_on_nonempty_path_has_finite_large_loss(self):
        prediction = torch.zeros_like(self.path(), requires_grad=True)
        loss = soft_cldice(prediction, self.path())
        self.assertGreater(loss.item(), 0.99)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertGreater(prediction.grad.abs().sum().item(), 0)

    def test_empty_sample_does_not_dilute_foreground_sample(self):
        target = self.path()
        broken = target.clone()
        broken[:, :, 16, 14:19] = 0
        batched_loss = soft_cldice(torch.cat([broken, torch.ones_like(broken)]),
                                   torch.cat([target, torch.zeros_like(target)]))
        self.assertAlmostEqual(batched_loss.item(), soft_cldice(broken, target).item(), places=6)

    def test_finite_nonzero_gradient_and_detached_target(self):
        logits = torch.full((1, 1, 33, 33), -1.0, requires_grad=True)
        target = self.path().requires_grad_()
        loss = soft_cldice(logits.sigmoid(), target)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        self.assertIsNone(target.grad)

    def test_soft_skeleton_preserves_single_pixel_path(self):
        path = self.path()
        torch.testing.assert_close(soft_skeleton(path), path)
        self.assertEqual(torch.count_nonzero(soft_skeleton(torch.zeros_like(path))).item(), 0)
        self.assertEqual(torch.count_nonzero(soft_skeleton(torch.ones_like(path))).item(), 0)

    def test_rejects_logits_nan_shape_and_invalid_hyperparameters(self):
        target = self.path()
        for wrong in (target + 2, target * float("nan")):
            with self.assertRaises(ValueError):
                soft_cldice(wrong, target)
        with self.assertRaises(ValueError):
            soft_cldice(target, target[:, :, :-1])
        for kwargs in ({"iterations": -1}, {"iterations": True}, {"smooth": 0}, {"smooth": float("nan")}):
            with self.assertRaises(ValueError):
                soft_cldice(target, target, **kwargs)


class RidgeAndTeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_ridge_target_is_80px_detached_not_per_image_rescaled(self):
        # A uniform bright image must stay zero, not acquire pseudo ridges.
        target = ridge_target(torch.ones(1, 1, 440, 440, requires_grad=True))
        self.assertEqual(tuple(target.shape), (1, 1, 80, 80))
        self.assertEqual(target.dtype, torch.float32)
        self.assertFalse(target.requires_grad)
        self.assertTrue(torch.isfinite(target).all())
        self.assertEqual(target.abs().max().item(), 0.0)

    def test_teacher_is_lazy_and_stays_eval(self):
        teacher = FrozenDinoTeacher(asset_root=Path("not_accessed_at_construction"), device="cpu", image_size=280)
        self.assertIsNone(teacher.teacher)
        teacher.train()
        self.assertFalse(teacher.training)
        self.assertIsNone(teacher.teacher)

    def test_teacher_rejects_non_patch_divisible_resolution(self):
        with self.assertRaises(ValueError):
            FrozenDinoTeacher(image_size=281)


if __name__ == "__main__":
    unittest.main(verbosity=2)
