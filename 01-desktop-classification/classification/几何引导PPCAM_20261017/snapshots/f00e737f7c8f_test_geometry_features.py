"""CPU-only contract/symmetry tests for label-free auroral geometry hints.

Run directly with the existing environment; no test framework or data is needed.
Tests use known analytic line directions and transformations, not a duplicate
implementation of the Hessian algorithm.  Runtime is printed, not asserted,
because workstation load and CPU thread configuration vary.
"""

import math
import time
import unittest

import torch
from torch.nn import functional as F

from geometry_features import CHANNEL_NAMES, build_connection_bias, compute_geometry


def synthetic_line(angle: float, size: int = 128, contrast: float = 0.8) -> torch.Tensor:
    coordinates = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    distance = -math.sin(angle) * x + math.cos(angle) * y
    intensity = 0.05 + contrast * torch.exp(-0.5 * (distance / 2.5).square())
    return (2 * intensity - 1)[None, None]


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.manual_seed(20261017)

    def test_shape_range_finite_pooling_and_detach(self):
        inputs = synthetic_line(math.pi / 6).requires_grad_()
        result = compute_geometry(inputs, patch_size=8)
        self.assertEqual(CHANNEL_NAMES[1:3], ("ridge_cos2t", "ridge_sin2t"))
        self.assertEqual(tuple(result["full"].shape), (1, 5, 128, 128))
        self.assertEqual(tuple(result["grid"].shape), (1, 5, 16, 16))
        self.assertEqual(result["full"].dtype, torch.float32)
        self.assertFalse(result["full"].requires_grad)
        self.assertTrue(torch.isfinite(result["full"]).all())
        self.assertLessEqual(result["full"].abs().max().item(), 1.0)
        self.assertGreaterEqual(result["full"][:, (0, 3, 4)].min().item(), 0.0)
        torch.testing.assert_close(result["grid"], F.avg_pool2d(result["full"], 8, 8))

    def test_constant_fields_have_no_evidence(self):
        for level in (-1.0, 0.0, 1.0, 0.234):
            result = compute_geometry(torch.full((1, 1, 64, 64), level), 8)
            self.assertEqual(torch.count_nonzero(result["full"]).item(), 0)
            self.assertEqual(torch.count_nonzero(build_connection_bias(result["grid"])).item(), 0)

    def test_outer_autocast_does_not_change_fp32_hints(self):
        inputs = synthetic_line(math.pi / 6)
        reference = compute_geometry(inputs, 8)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            mixed_precision = compute_geometry(inputs, 8)
            bias = build_connection_bias(mixed_precision["grid"])
        self.assertEqual(mixed_precision["full"].dtype, torch.float32)
        self.assertEqual(bias.dtype, torch.float32)
        torch.testing.assert_close(mixed_precision["full"], reference["full"], atol=0, rtol=0)

    def test_known_tangent_directions(self):
        for angle in (0.0, math.pi / 2, math.pi / 4, -math.pi / 4):
            result = compute_geometry(synthetic_line(angle), 8)["full"]
            core = result[..., 28:-28, 28:-28]
            mask = core[:, 0:1] > 0.65
            self.assertGreater(mask.sum().item(), 50)
            cos_value = (core[:, 1:2] / core[:, 0:1].clamp_min(1e-8))[mask].mean().item()
            sin_value = (core[:, 2:3] / core[:, 0:1].clamp_min(1e-8))[mask].mean().item()
            self.assertAlmostEqual(cos_value, math.cos(2 * angle), delta=0.025)
            self.assertAlmostEqual(sin_value, math.sin(2 * angle), delta=0.025)

    def test_flip_has_axial_sine_sign_change(self):
        image = synthetic_line(math.pi / 6)
        original = compute_geometry(image, 8)["full"]
        flipped = compute_geometry(image.flip(-1), 8)["full"].flip(-1)
        expected = original.clone()
        expected[:, 2] *= -1
        # Gaussian filtering is reflection-equivariant; tolerate FP32 reduction
        # order differences where curvature differentiates local direction.
        torch.testing.assert_close(flipped, expected, atol=4e-4, rtol=3e-3)

    def test_interior_translation(self):
        image = synthetic_line(math.pi / 6)
        shifted = torch.full_like(image, -0.9)
        shifted[..., 8:, 8:] = image[..., :-8, :-8]
        original = compute_geometry(image, 8)["full"]
        translated = compute_geometry(shifted, 8)["full"]
        torch.testing.assert_close(
            translated[..., 40:-32, 40:-32], original[..., 32:-40, 32:-40],
            atol=2e-5, rtol=1e-3,
        )

    def test_very_weak_signal_is_not_stretched(self):
        strong = compute_geometry(synthetic_line(0.0), 8)["full"][:, 0]
        weak = compute_geometry(synthetic_line(0.0, contrast=0.001), 8)["full"][:, 0]
        noise = -0.9 + 0.002 * torch.randn((1, 1, 128, 128))
        noise_ridge = compute_geometry(noise, 8)["full"][:, 0]
        self.assertGreater(strong.max().item(), 0.9)
        self.assertLess(weak.max().item(), 0.001)
        self.assertLess(noise_ridge.max().item(), 0.001)

    def test_step_boundaries_are_not_bright_ridges(self):
        coordinates = torch.arange(128, dtype=torch.float32) - 63.5
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        radius = torch.sqrt(x.square() + y.square())
        cases = (
            ((x >= 0), (x.abs() < 15) & (y.abs() < 30)),
            ((x.abs() < 40) & (y.abs() < 40), ((x.abs() - 40).abs() < 15) & (y.abs() < 25)),
            ((radius < 42), (radius - 42).abs() < 15),
        )
        for plateau, boundary_band in cases:
            image = (2 * (0.05 + 0.8 * plateau.float()) - 1)[None, None]
            ridge = compute_geometry(image, 8)["full"][:, 0]
            # Corners are a separate local geometry; the flat/radial step
            # boundaries must have negligible total support rather than be
            # advertised as an accurately detected auroral arc.
            self.assertLess(ridge[:, boundary_band].mean().item(), 0.005)
            self.assertLess(ridge[:, boundary_band].max().item(), 0.08)

    def test_real_ridge_near_image_border_is_not_hard_masked(self):
        coordinates = torch.arange(128, dtype=torch.float32) - 63.5
        y, _ = torch.meshgrid(coordinates, coordinates, indexing="ij")
        image = 0.05 + 0.8 * torch.exp(-0.5 * ((y + 58) / 2.5).square())
        ridge = compute_geometry((2 * image - 1)[None, None], 8)["full"][:, 0]
        self.assertGreater(ridge[..., :12, 32:-32].max().item(), 0.7)

    def test_curved_ridge_has_soft_bending(self):
        coordinates = torch.arange(128, dtype=torch.float32) - 63.5
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        ring = 0.05 + 0.8 * torch.exp(-0.5 * ((torch.sqrt(x.square() + y.square()) - 32) / 2.5).square())
        curved = compute_geometry((2 * ring - 1)[None, None], 8)["full"]
        straight = compute_geometry(synthetic_line(0.0), 8)["full"]
        arc_core = (curved[:, 0] > 0.7) & (x.abs() < 45) & (y.abs() < 45)
        line_core = (straight[:, 0] > 0.7) & (x.abs() < 35)
        curved_bend = curved[:, 4][arc_core].mean().item()
        straight_bend = straight[:, 4][line_core].mean().item()
        self.assertGreater(curved_bend, 0.05)
        self.assertLess(straight_bend, 1e-4)

    def test_bias_symmetry_radius_cls_diagonal_and_direction(self):
        grid = torch.zeros((1, 5, 4, 4))
        grid[:, 0] = 1.0
        grid[:, 1] = 1.0  # horizontal tangents
        grid[:, 3] = 1.0
        bias = build_connection_bias(grid)
        self.assertEqual(tuple(bias.shape), (1, 1, 17, 17))
        self.assertTrue(torch.isfinite(bias).all())
        self.assertGreaterEqual(bias.min().item(), 0.0)
        self.assertLessEqual(bias.max().item(), 1.0)
        self.assertEqual(torch.count_nonzero(bias[:, :, 0, :]).item(), 0)
        self.assertEqual(torch.count_nonzero(bias[:, :, :, 0]).item(), 0)
        self.assertEqual(torch.count_nonzero(bias.diagonal(dim1=-2, dim2=-1)).item(), 0)
        torch.testing.assert_close(bias, bias.transpose(-2, -1))
        self.assertEqual(bias[0, 0, 1, 16].item(), 0.0)  # distant corner
        self.assertGreater(bias[0, 0, 1, 2].item(), 5 * bias[0, 0, 1, 5].item())
        torch.testing.assert_close(build_connection_bias(grid, include_cls=False), bias[:, :, 1:, 1:])
        grid[:, 0, 0, 0] = 0
        self.assertEqual(torch.count_nonzero(build_connection_bias(grid)[0, 0, 1]).item(), 0)

    def test_invalid_contract_is_rejected(self):
        for image, patch in ((torch.zeros(1, 3, 64, 64), 8), (torch.zeros(1, 1, 63, 64), 8)):
            with self.assertRaises(ValueError):
                compute_geometry(image, patch)
        with self.assertRaises(ValueError):
            compute_geometry(torch.full((1, 1, 64, 64), float("nan")), 8)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GeometryTests)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if outcome.wasSuccessful():
        image = synthetic_line(math.pi / 6, size=440).expand(2, -1, -1, -1).contiguous()
        compute_geometry(image)
        started = time.perf_counter()
        for _ in range(3):
            result = compute_geometry(image)
            build_connection_bias(result["grid"])
        print(f"CPU smoke: B=2, 440x440, threads={torch.get_num_threads()}, "
              f"geometry+bias mean {(time.perf_counter() - started) / 3:.3f} s")
    raise SystemExit(0 if outcome.wasSuccessful() else 1)
