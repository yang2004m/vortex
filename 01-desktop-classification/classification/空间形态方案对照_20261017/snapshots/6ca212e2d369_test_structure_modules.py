"""CPU unit checks for independent spatial structure modules.

Run: D:\\CodexEnvs\\classification\\python.exe -m unittest -v test_structure_modules.py
Tests use deterministic synthetic features; no data, downloads or GPU are used.
"""

import copy
import math
import unittest

import torch
from torch.nn import functional as F

from structure_modules import (
    C4EquivariantBlock,
    C4GroupConv2d,
    C4LiftingConv2d,
    DynamicSnakeBlock,
    DynamicSnakeConv2d,
    SoftGridGraph,
    bilinear_sample_border,
    deterministic_adaptive_avg_pool2d,
    deterministic_bilinear_resize,
)


def regular_rotate(x, r):
    return torch.rot90(torch.roll(x, shifts=r, dims=2), r, (-2, -1))


class StructureTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(20261017)

    def assertFiniteBackward(self, module, x):
        output = module(x)
        self.assertTrue(torch.isfinite(output).all())
        (output.square().mean() + 0.1 * output.mean()).backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        for name, parameter in module.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        return output


class TestDegenerateSpatialGrid(StructureTestCase):
    def test_single_pixel_blocks_have_finite_gradients(self):
        for cls in (DynamicSnakeBlock, C4EquivariantBlock, SoftGridGraph):
            for channels in (1, 4, 8):
                with self.subTest(module=cls.__name__, channels=channels):
                    module = cls(1, channels).double()
                    x = torch.randn(1, 1, 1, 1, dtype=torch.float64, requires_grad=True)
                    output = self.assertFiniteBackward(module, x)
                    self.assertEqual(output.shape, (1, channels, 1, 1))


class TestDeterministicSampling(StructureTestCase):
    @staticmethod
    def reference_sample(x, coordinates):
        scale = x.new_tensor((x.shape[-1], x.shape[-2]))
        normalized = 2.0 * (coordinates + 0.5) / scale - 1.0
        return F.grid_sample(x, normalized, mode="bilinear", padding_mode="border", align_corners=False)

    def test_sampler_matches_grid_sample_values_input_and_coordinate_gradients(self):
        for dtype in (torch.float64, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.randn(2, 3, 5, 7, dtype=dtype, requires_grad=True)
                positions = torch.rand(2, 4, 6, 2, dtype=dtype) * torch.tensor((10, 8), dtype=dtype) - 2
                positions.requires_grad_()
                x_ref = x.detach().clone().requires_grad_()
                positions_ref = positions.detach().clone().requires_grad_()
                actual = bilinear_sample_border(x, positions)
                expected = self.reference_sample(x_ref, positions_ref)
                grad = torch.randn_like(actual)
                actual.backward(grad)
                expected.backward(grad)
                tolerance = 1e-11 if dtype == torch.float64 else 2e-5
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                torch.testing.assert_close(x.grad, x_ref.grad, atol=tolerance, rtol=tolerance)
                torch.testing.assert_close(positions.grad, positions_ref.grad, atol=tolerance, rtol=tolerance)

    def test_exact_border_coordinate_gradients_are_zero(self):
        x = torch.randn(1, 2, 5, 7, dtype=torch.float64, requires_grad=True)
        positions = torch.tensor(
            [[[-1, 1.4], [0, 1.4], [6, 1.4]], [[7, 1.4], [1.4, 0], [1.4, 4]]],
            dtype=torch.float64,
        ).unsqueeze(0).requires_grad_()
        result = bilinear_sample_border(x, positions)
        expected = self.reference_sample(x.detach(), positions.detach())
        torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)
        result.sum().backward()
        self.assertTrue(torch.equal(positions.grad[0, 0, :, 0], torch.zeros(3, dtype=torch.float64)))
        self.assertEqual(positions.grad[0, 1, 0, 0].item(), 0)
        self.assertTrue(torch.equal(positions.grad[0, 1, 1:, 1], torch.zeros(2, dtype=torch.float64)))
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_sampler_singleton_spatial_shapes(self):
        for shape in ((1, 1), (1, 7), (5, 1)):
            with self.subTest(shape=shape):
                x = torch.randn(1, 2, *shape, dtype=torch.float64, requires_grad=True)
                reference_x = x.detach().clone().requires_grad_()
                positions = torch.randn(1, 4, 6, 2, dtype=torch.float64) * 4
                actual = bilinear_sample_border(x, positions)
                expected = self.reference_sample(reference_x, positions)
                gradient = torch.randn_like(actual)
                actual.backward(gradient)
                expected.backward(gradient)
                torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
                torch.testing.assert_close(x.grad, reference_x.grad, atol=1e-11, rtol=1e-11)

    def test_sampler_gradcheck_away_from_piecewise_boundaries(self):
        x = torch.randn(1, 2, 4, 5, dtype=torch.float64, requires_grad=True)
        positions = torch.tensor([[[[1.2, 1.4], [2.3, 2.1]], [[0.7, 1.6], [3.2, 0.8]]]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(bilinear_sample_border, (x, positions), atol=1e-5, rtol=1e-4))

    def test_resize_matches_interpolate_values_and_gradients(self):
        for size in ((11, 13), (3, 4), (5, 7), (1, 1)):
            with self.subTest(size=size):
                x = torch.randn(2, 3, 5, 7, dtype=torch.float64, requires_grad=True)
                reference_x = x.detach().clone().requires_grad_()
                actual = deterministic_bilinear_resize(x, size)
                expected = F.interpolate(reference_x, size=size, mode="bilinear", align_corners=False)
                gradient = torch.randn_like(actual)
                actual.backward(gradient)
                expected.backward(gradient)
                torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
                torch.testing.assert_close(x.grad, reference_x.grad, atol=1e-11, rtol=1e-11)

    def test_pool_matches_adaptive_values_and_gradients_for_arbitrary_bins(self):
        for shape, size in (((20, 28), (5, 7)), ((7, 11), (5, 4)), ((2, 3), (5, 7)), ((1, 1), (20, 20))):
            with self.subTest(shape=shape, size=size):
                x = torch.randn(2, 3, *shape, dtype=torch.float64, requires_grad=True)
                reference_x = x.detach().clone().requires_grad_()
                actual = deterministic_adaptive_avg_pool2d(x, size)
                expected = F.adaptive_avg_pool2d(reference_x, size)
                gradient = torch.randn_like(actual)
                actual.backward(gradient)
                expected.backward(gradient)
                torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
                torch.testing.assert_close(x.grad, reference_x.grad, atol=1e-11, rtol=1e-11)

    def test_strict_deterministic_repeated_block_gradients(self):
        was_enabled = torch.are_deterministic_algorithms_enabled()
        was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for cls in (DynamicSnakeBlock, C4EquivariantBlock, SoftGridGraph):
                with self.subTest(module=cls.__name__):
                    module = cls(2, 4).double()
                    x = torch.randn(1, 2, 7, 9, dtype=torch.float64, requires_grad=True)
                    first = self.assertFiniteBackward(module, x)
                    input_gradient = x.grad.clone()
                    gradients = {name: p.grad.clone() for name, p in module.named_parameters()}
                    module.zero_grad(set_to_none=True)
                    x.grad = None
                    second = self.assertFiniteBackward(module, x)
                    torch.testing.assert_close(first, second, atol=0, rtol=0)
                    torch.testing.assert_close(input_gradient, x.grad, atol=0, rtol=0)
                    for name, parameter in module.named_parameters():
                        torch.testing.assert_close(gradients[name], parameter.grad, atol=0, rtol=0)
        finally:
            torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)


class TestDynamicSnake(StructureTestCase):
    def test_center_out_known_offsets_and_derivatives(self):
        snake = DynamicSnakeConv2d(1, 1, 7)
        steps = torch.tensor([0.1, 0.2, 0.3, -0.4, 0.5, -0.6], dtype=torch.float64)
        steps = steps.reshape(1, 6, 1, 1).requires_grad_()
        offsets = snake.accumulate_offsets(steps)
        torch.testing.assert_close(
            offsets.flatten(), torch.tensor([0.6, 0.5, 0.3, 0, -0.4, 0.1, -0.5], dtype=torch.float64)
        )
        offsets.sum().backward()
        torch.testing.assert_close(
            steps.grad.flatten(), torch.tensor([1, 2, 3, 3, 2, 1], dtype=torch.float64)
        )

    def test_predicted_offsets_are_bounded_continuous_and_center_fixed(self):
        snake = DynamicSnakeConv2d(2, 3, 7).double()
        with torch.no_grad():
            snake.offset_conv.weight.normal_(std=3)
            snake.offset_conv.bias.normal_(std=5)
        x = torch.randn(2, 2, 6, 9, dtype=torch.float64)
        offsets = snake.predict_offsets(x)
        self.assertTrue(torch.equal(offsets[:, 3], torch.zeros_like(offsets[:, 3])))
        self.assertLessEqual((offsets[:, 1:] - offsets[:, :-1]).abs().max().item(), 1.0 + 1e-12)
        radii = torch.tensor([3, 2, 1, 0, 1, 2, 3], dtype=torch.float64).view(1, 7, 1, 1)
        self.assertTrue((offsets.abs() <= radii + 1e-12).all())
        for axis in ("horizontal", "vertical"):
            snake.axis = axis
            coordinates = snake.sampling_coordinates(x, offsets)
            yy, xx = torch.meshgrid(torch.arange(6), torch.arange(9), indexing="ij")
            torch.testing.assert_close(coordinates[:, 3, :, :, 0], xx.double().expand(2, -1, -1))
            torch.testing.assert_close(coordinates[:, 3, :, :, 1], yy.double().expand(2, -1, -1))

    def test_zero_offsets_equal_border_padded_line_convolution(self):
        for axis in ("horizontal", "vertical"):
            with self.subTest(axis=axis):
                snake = DynamicSnakeConv2d(2, 3, 7, axis).double().eval()
                x = torch.randn(2, 2, 8, 11, dtype=torch.float64)
                if axis == "horizontal":
                    padded = F.pad(x, (3, 3, 0, 0), mode="replicate")
                    weight = snake.weight.unsqueeze(-2)
                else:
                    padded = F.pad(x, (0, 0, 3, 3), mode="replicate")
                    weight = snake.weight.unsqueeze(-1)
                reference = F.conv2d(padded, weight, snake.bias)
                torch.testing.assert_close(snake(x), reference, atol=1e-12, rtol=1e-12)

    def test_fractional_coordinate_order_and_border_handling(self):
        yy, xx = torch.meshgrid(torch.arange(4), torch.arange(6), indexing="ij")
        x = (10 * yy + xx).double()[None, None]
        for axis in ("horizontal", "vertical"):
            with self.subTest(axis=axis):
                snake = DynamicSnakeConv2d(1, 1, 3, axis).double().eval()
                with torch.no_grad():
                    snake.weight.zero_()
                    snake.weight[0, 0, 2] = 1
                    snake.offset_conv.bias[:] = torch.tensor([0.0, math.atanh(0.5)])
                if axis == "horizontal":
                    expected = 10 * (yy.double() + 0.5).clamp(max=3) + (xx + 1).clamp(max=5)
                else:
                    expected = 10 * (yy + 1).clamp(max=3) + (xx.double() + 0.5).clamp(max=5)
                torch.testing.assert_close(snake(x)[0, 0], expected, atol=1e-7, rtol=1e-7)

    def test_singleton_spatial_dimensions(self):
        for shape in ((1, 1), (1, 9), (9, 1)):
            for axis in ("horizontal", "vertical"):
                with self.subTest(shape=shape, axis=axis):
                    snake = DynamicSnakeConv2d(1, 1, 3, axis).double().eval()
                    x = torch.randn(1, 1, *shape, dtype=torch.float64)
                    pad = (1, 1, 0, 0) if axis == "horizontal" else (0, 0, 1, 1)
                    weight = snake.weight.unsqueeze(-2 if axis == "horizontal" else -1)
                    expected = F.conv2d(F.pad(x, pad, mode="replicate"), weight, snake.bias)
                    torch.testing.assert_close(snake(x), expected, atol=1e-12, rtol=1e-12)

    def test_recomputation_matches_eager_forward_and_backward(self):
        eager = DynamicSnakeConv2d(2, 3, 3, memory_efficient=False).double()
        recomputed = copy.deepcopy(eager)
        recomputed.memory_efficient = True
        x = torch.randn(2, 2, 5, 7, dtype=torch.float64, requires_grad=True)
        x_recomputed = x.detach().clone().requires_grad_()
        y, y_recomputed = eager(x), recomputed(x_recomputed)
        torch.testing.assert_close(y, y_recomputed)
        y.square().sum().backward()
        y_recomputed.square().sum().backward()
        torch.testing.assert_close(x.grad, x_recomputed.grad)
        for (_, p), (_, q) in zip(eager.named_parameters(), recomputed.named_parameters()):
            torch.testing.assert_close(p.grad, q.grad)
        self.assertGreater(eager.offset_conv.weight.grad.abs().sum().item(), 0)

    def test_block_shape_and_finite_gradients(self):
        block = DynamicSnakeBlock(3, 8, kernel_size=7)
        x = torch.randn(2, 3, 13, 17, requires_grad=True)
        output = self.assertFiniteBackward(block, x)
        self.assertEqual(output.shape, (2, 8, 13, 17))


class TestC4Equivariance(StructureTestCase):
    def test_lift_regular_action_all_rotations_and_boundaries(self):
        lift = C4LiftingConv2d(2, 3).double()
        for shape in ((17, 17), (15, 22), (16, 21)):
            x = torch.randn(2, 2, *shape, dtype=torch.float64)
            reference = lift(x)
            for r in range(4):
                with self.subTest(shape=shape, rotation=r):
                    actual = lift(torch.rot90(x, r, (-2, -1)))
                    torch.testing.assert_close(actual, regular_rotate(reference, r), atol=1e-11, rtol=1e-11)

    def test_group_convolution_on_distinct_random_orientations(self):
        group = C4GroupConv2d(2, 3).double()
        x = torch.randn(2, 2, 4, 15, 22, dtype=torch.float64)
        reference = group(x)
        for r in range(4):
            with self.subTest(rotation=r):
                torch.testing.assert_close(
                    group(regular_rotate(x, r)), regular_rotate(reference, r), atol=1e-11, rtol=1e-11
                )

    def test_orientation_channel_order_with_one_hot_inputs(self):
        group = C4GroupConv2d(2, 2, kernel_size=1).double()
        with torch.no_grad():
            group.weight.copy_(torch.arange(16).reshape(2, 2, 4, 1, 1))
        for channel in range(2):
            for h in range(4):
                x = torch.zeros(1, 2, 4, 3, 5, dtype=torch.float64)
                x[:, channel, h] = 1
                output = group(x)
                for g in range(4):
                    expected = group.weight[:, channel, (h - g) % 4, 0, 0]
                    torch.testing.assert_close(output[0, :, g], expected[:, None, None].expand(-1, 3, 5))

    def test_full_block_regular_and_scalar_fields(self):
        block = C4EquivariantBlock(3, 12).double().eval()
        for shape in ((17, 17), (15, 22), (16, 21)):
            x = torch.randn(2, 3, *shape, dtype=torch.float64)
            scalar = block(x)
            regular = block.forward_regular(x)
            self.assertEqual(scalar.shape, (2, 12, *shape))
            for r in range(4):
                with self.subTest(shape=shape, rotation=r):
                    rotated = torch.rot90(x, r, (-2, -1))
                    torch.testing.assert_close(block(rotated), torch.rot90(scalar, r, (-2, -1)), atol=2e-10, rtol=2e-10)
                    torch.testing.assert_close(block.forward_regular(rotated), regular_rotate(regular, r), atol=2e-10, rtol=2e-10)

    def test_training_float32_equivariance_and_finite_gradients(self):
        block = C4EquivariantBlock(3, 8).train()
        x = torch.randn(2, 3, 13, 18, requires_grad=True)
        reference = block(x)
        for r in (1, 2, 3):
            torch.testing.assert_close(
                block(torch.rot90(x, r, (-2, -1))), torch.rot90(reference, r, (-2, -1)), atol=2e-5, rtol=2e-5
            )
        self.assertFiniteBackward(block, x)

    def test_scalar_output_keeps_spatial_layout(self):
        block = C4EquivariantBlock(1, 4).eval()
        x = torch.zeros(1, 1, 17, 17)
        x[:, :, 3, 6] = 1
        output = block(x)
        rotated = block(torch.rot90(x, 1, (-2, -1)))
        self.assertGreater((output - rotated).abs().max().item(), 1e-3)
        torch.testing.assert_close(rotated, torch.rot90(output, 1, (-2, -1)), atol=2e-5, rtol=2e-5)


class TestSoftGridGraph(StructureTestCase):
    def test_uniform_aggregation_has_correct_corner_edge_and_center_degrees(self):
        graph = SoftGridGraph(1, 1)
        with torch.no_grad():
            graph.query.weight.zero_()
            graph.key.weight.zero_()
            for parameter in graph.edge_compatibility.parameters():
                parameter.zero_()
        nodes = torch.arange(9, dtype=torch.float32).reshape(1, 1, 3, 3)
        weights = graph.neighbor_attention(nodes)
        torch.testing.assert_close(weights.sum(1), torch.ones(1, 3, 3))
        self.assertEqual(torch.count_nonzero(weights[0, :, 0, 0]).item(), 4)
        self.assertEqual(torch.count_nonzero(weights[0, :, 0, 1]).item(), 6)
        self.assertEqual(torch.count_nonzero(weights[0, :, 1, 1]).item(), 9)
        actual = graph.aggregate_neighbors(nodes)
        self.assertAlmostEqual(actual[0, 0, 0, 0].item(), 2.0)
        self.assertAlmostEqual(actual[0, 0, 0, 1].item(), 2.5)
        self.assertAlmostEqual(actual[0, 0, 1, 1].item(), 4.0)
        self.assertEqual(weights[0, 0, 0, 0].item(), 0.0)

    def test_constant_values_preserved_including_boundaries(self):
        graph = SoftGridGraph(2, 4, steps=2).double()
        nodes = torch.randn(2, 4, 5, 7, dtype=torch.float64)
        constants = torch.tensor([0.5, -1.0, 2.0, 3.0], dtype=torch.float64).view(1, 4, 1, 1)
        values = constants.expand_as(nodes)
        torch.testing.assert_close(graph.aggregate_neighbors(nodes, values), values, atol=1e-12, rtol=1e-12)
        x = torch.tensor([0.2, -0.7], dtype=torch.float64).reshape(1, 2, 1, 1).expand(1, 2, 29, 37)
        output = graph(x)
        torch.testing.assert_close(output, output[..., :1, :1].expand_as(output), atol=1e-12, rtol=1e-12)

    def test_geometry_features_and_direction_dependent_compatibility(self):
        graph = SoftGridGraph(1, 1).double()
        torch.testing.assert_close(graph.relative_features[4], torch.zeros(3, dtype=torch.float64))
        self.assertAlmostEqual(graph.relative_features[1, 2].item(), 1 / math.sqrt(2), places=6)
        self.assertAlmostEqual(graph.relative_features[0, 2].item(), 1.0)
        with torch.no_grad():
            graph.query.weight.zero_()
            graph.key.weight.zero_()
            for parameter in graph.edge_compatibility.parameters():
                parameter.zero_()
            graph.edge_compatibility[0].weight[0, 0] = 1  # unit dx
            graph.edge_compatibility[2].weight[0, 0] = 3
        attention = graph.neighbor_attention(torch.zeros(1, 1, 3, 3, dtype=torch.float64))
        self.assertGreater(attention[0, 5, 1, 1].item(), attention[0, 3, 1, 1].item())

    def test_only_neighbors_receive_one_step_impulse(self):
        graph = SoftGridGraph(1, 1)
        with torch.no_grad():
            graph.query.weight.zero_()
            graph.key.weight.zero_()
            for parameter in graph.edge_compatibility.parameters():
                parameter.zero_()
        nodes = torch.zeros(1, 1, 7, 7)
        nodes[0, 0, 3, 3] = 1
        aggregated = graph.aggregate_neighbors(nodes)
        self.assertEqual(torch.count_nonzero(aggregated).item(), 9)
        torch.testing.assert_close(aggregated[0, 0, 2:5, 2:5], torch.full((3, 3), 1 / 9))

    def test_node_grid_shape_determinism_and_gradients(self):
        graph = SoftGridGraph(3, 8, steps=2)
        seen_shapes = []
        handle = graph.query.register_forward_pre_hook(lambda _module, args: seen_shapes.append(tuple(args[0].shape)))
        x = torch.randn(2, 3, 31, 47, requires_grad=True)
        first = graph(x)
        second = graph(x)
        handle.remove()
        self.assertEqual(first.shape, (2, 8, 31, 47))
        self.assertEqual(seen_shapes, [(2, 8, 20, 20)] * 4)
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        self.assertFiniteBackward(graph, x)
        self.assertGreater(sum(p.grad.abs().sum().item() for p in graph.edge_compatibility.parameters()), 0)

    def test_zero_steps_is_exact_spatial_projection(self):
        graph = SoftGridGraph(2, 3, steps=0)
        x = torch.randn(2, 2, 7, 11)
        torch.testing.assert_close(graph(x), graph.input_proj(x), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
