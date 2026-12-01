from __future__ import print_function

import copy
import unittest

import torch

from model_ablation import (
    A0_ARM,
    A0_DISPLAY_NAME,
    A1_ARM,
    EXPECTED_A0_KEYS,
    EXPECTED_A0_PARAMETERS,
    EXPECTED_A1_KEYS,
    EXPECTED_A1_PARAMETERS,
    EXPECTED_CHANNEL_KEYS,
    ClassificationBlock2,
    build_arm_from_canonical,
    build_canonical_state,
    build_original_p2,
    channel_specific_keys,
    parameter_count,
)
from training_engine import _gradients_are_finite


class ModelAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.canonical = build_canonical_state(26)

    def test_mandated_a0_name(self):
        self.assertEqual(
            A0_DISPLAY_NAME,
            "Channel-disabled Block2 (Spatial-only under the Block2 topology)",
        )

    def test_parameter_and_state_key_counts(self):
        a0 = build_arm_from_canonical(A0_ARM, self.canonical)
        a1 = build_arm_from_canonical(A1_ARM, self.canonical)
        self.assertEqual(parameter_count(a0)["total"], EXPECTED_A0_PARAMETERS)
        self.assertEqual(parameter_count(a1)["total"], EXPECTED_A1_PARAMETERS)
        self.assertEqual(parameter_count(a0)["trainable"], EXPECTED_A0_PARAMETERS)
        self.assertEqual(parameter_count(a1)["trainable"], EXPECTED_A1_PARAMETERS)
        self.assertEqual(len(a0.state_dict()), EXPECTED_A0_KEYS)
        self.assertEqual(len(a1.state_dict()), EXPECTED_A1_KEYS)
        self.assertEqual(len(set(a1.state_dict()) - set(a0.state_dict())), EXPECTED_CHANNEL_KEYS)
        self.assertEqual(
            sorted(set(a1.state_dict()) - set(a0.state_dict())),
            channel_specific_keys(a1.state_dict()),
        )

    def test_a0_module_tree_physically_lacks_channel_branch(self):
        a0 = build_arm_from_canonical(A0_ARM, self.canonical)
        names = [name for name, _module in a0.named_modules()]
        self.assertFalse(any(name.endswith("norm3") for name in names))
        self.assertFalse(any("attn_chan" in name for name in names))

    def test_geometry_and_head_are_shared(self):
        a0 = build_arm_from_canonical(A0_ARM, self.canonical)
        a1 = build_arm_from_canonical(A1_ARM, self.canonical)
        for model in (a0, a1):
            self.assertEqual(model.embed_dim, 512)
            self.assertEqual(len(model.blocks), 8)
            self.assertEqual(model.patch_embed.patch_size, (22, 22))
            self.assertEqual(model.patch_embed.num_patches, 400)
            self.assertEqual(model.blocks[0].attn.num_heads, 8)
            self.assertEqual(tuple(model.head.weight.shape), (2, 512, 3, 3))

    def test_independent_a1_block_matches_source_block2(self):
        from VIT.models.Deit import Block2

        torch.manual_seed(11)
        source = Block2(
            dim=32,
            num_heads=4,
            mlp_ratio=4,
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
        )
        independent = ClassificationBlock2(copy.deepcopy(source), True)
        source.train()
        independent.train()
        x = torch.linspace(-1.0, 1.0, steps=3 * 17 * 32).reshape(3, 17, 32)
        with torch.no_grad():
            expected = source(x)
            actual = independent(x)
        self.assertTrue(torch.equal(expected, actual))

    def test_a0_equals_zero_channel_block2_oracle(self):
        from VIT.models.Deit import Block2

        torch.manual_seed(17)
        source = Block2(
            dim=32,
            num_heads=4,
            mlp_ratio=4,
            qkv_bias=True,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0,
        )
        a0 = ClassificationBlock2(copy.deepcopy(source), False)
        oracle = ClassificationBlock2(copy.deepcopy(source), True)
        with torch.no_grad():
            for parameter in oracle.attn_chan.parameters():
                parameter.zero_()
        a0.train()
        oracle.train()
        x = torch.randn(2, 13, 32)
        with torch.no_grad():
            left = a0(x)
            right = oracle(x)
        self.assertTrue(torch.equal(left, right))

    def test_batched_gradient_finite_gate(self):
        module = torch.nn.Linear(3, 2)
        output = module(torch.ones(1, 3)).sum()
        output.backward()
        self.assertEqual(_gradients_are_finite(module), (True, None))
        with torch.no_grad():
            module.weight.grad[0, 0] = float("inf")
        finite, name = _gradients_are_finite(module)
        self.assertFalse(finite)
        self.assertEqual(name, "weight")


if __name__ == "__main__":
    unittest.main()
