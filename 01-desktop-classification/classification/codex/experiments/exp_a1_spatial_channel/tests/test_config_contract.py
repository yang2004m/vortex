from __future__ import print_function

import unittest
from pathlib import Path

from integrity import EXPERIMENT_ROOT, load_merged_config
from model_ablation import A0_ARM, A0_DISPLAY_NAME, A1_ARM
from run_exp_a1 import validate_config


class ConfigContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_merged_config(EXPERIMENT_ROOT / "configs" / "scheme_a.json")

    def test_exact_authorized_plan(self):
        validate_config(self.config)
        self.assertEqual(self.config["scheme"], "A")
        self.assertEqual(self.config["seeds"], [26])
        self.assertEqual(self.config["total_training_runs"], 2)
        self.assertEqual(
            [row["arm"] for row in self.config["run_order"]], [A0_ARM, A1_ARM]
        )
        self.assertEqual(self.config["run_order"][0]["display_name"], A0_DISPLAY_NAME)

    def test_training_and_scope_are_frozen(self):
        self.assertEqual(self.config["training"]["epochs"], 100)
        self.assertEqual(self.config["training"]["batch_size"], 8)
        self.assertFalse(self.config["training"]["drop_last"])
        self.assertEqual(self.config["training"]["grad_scaler"]["init_scale"], 65536.0)
        self.assertEqual(
            self.config["training"]["grad_scaler"]["max_consecutive_skipped_steps"],
            8,
        )
        self.assertFalse(self.config["model"]["pretrained"])
        self.assertIsNone(self.config["model"]["input_checkpoint"])
        self.assertFalse(self.config["scope"]["allow_scheme_b"])
        self.assertFalse(self.config["scope"]["allow_localization"])
        self.assertFalse(self.config["scope"]["allow_resplit"])
        self.assertFalse(self.config["scope"]["allow_automatic_retry"])

    def test_loc_paths_do_not_appear_in_config(self):
        serialized = str(self.config).lower()
        self.assertNotIn("loc_test", serialized.replace("forbid_loc_test", ""))
        self.assertNotIn("box.txt", serialized.replace("forbid_box_txt", ""))


if __name__ == "__main__":
    unittest.main()
