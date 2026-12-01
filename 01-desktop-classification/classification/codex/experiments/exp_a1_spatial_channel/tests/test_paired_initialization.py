from __future__ import print_function

import unittest

import torch

from model_ablation import (
    A0_ARM,
    A1_ARM,
    EXPECTED_CHANNEL_KEYS,
    build_arm_from_canonical,
    build_canonical_state,
    channel_specific_keys,
    filter_channel_state,
    shared_initialization_report,
    state_sha256,
)


class PairedInitializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.canonical = build_canonical_state(26)

    def test_seed_26_canonical_is_reproducible(self):
        second = build_canonical_state(26)
        self.assertEqual(state_sha256(self.canonical), state_sha256(second))
        self.assertEqual(set(self.canonical), set(second))
        self.assertTrue(
            all(torch.equal(self.canonical[key], second[key]) for key in self.canonical)
        )

    def test_filter_is_exact_and_does_not_mutate_canonical(self):
        before = state_sha256(self.canonical)
        filtered = filter_channel_state(self.canonical)
        self.assertEqual(len(channel_specific_keys(self.canonical)), EXPECTED_CHANNEL_KEYS)
        self.assertEqual(set(self.canonical) - set(filtered), set(channel_specific_keys(self.canonical)))
        self.assertEqual(before, state_sha256(self.canonical))

    def test_104_shared_tensors_are_bitwise_equal(self):
        a0 = build_arm_from_canonical(A0_ARM, self.canonical)
        a1 = build_arm_from_canonical(A1_ARM, self.canonical)
        report = shared_initialization_report(a0, a1)
        self.assertEqual(report["shared_tensor_count"], 104)
        self.assertEqual(report["channel_only_key_count"], 48)
        self.assertTrue(report["all_shared_bitwise_equal"])

    def test_models_and_canonical_do_not_share_storage(self):
        a0 = build_arm_from_canonical(A0_ARM, self.canonical)
        a1 = build_arm_from_canonical(A1_ARM, self.canonical)
        key = "cls_token"
        canonical_before = self.canonical[key].clone()
        a1_before = a1.state_dict()[key].clone()
        with torch.no_grad():
            a0.cls_token.add_(1.0)
        self.assertTrue(torch.equal(self.canonical[key], canonical_before))
        self.assertTrue(torch.equal(a1.state_dict()[key], a1_before))


if __name__ == "__main__":
    unittest.main()

