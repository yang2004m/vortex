import unittest

import _bootstrap

import numpy as np

from localization_protocol import connected_component_boxes, minmax_normalize


class PostprocessTests(unittest.TestCase):
    def test_constant_map_becomes_zero_without_failure(self):
        normalized, metadata = minmax_normalize(np.full((4, 4), 7.0, dtype=np.float32))
        self.assertTrue(metadata["constant"])
        self.assertTrue(np.array_equal(normalized, np.zeros((4, 4), dtype=np.float32)))

    def test_minmax_is_exact(self):
        normalized, metadata = minmax_normalize(np.array([[2.0, 4.0], [6.0, 10.0]], dtype=np.float32))
        self.assertFalse(metadata["constant"])
        self.assertAlmostEqual(float(normalized.min()), 0.0)
        self.assertAlmostEqual(float(normalized.max()), 1.0)

    def test_eight_connectivity_and_all_components(self):
        value = np.zeros((8, 8), dtype=np.float32)
        value[1, 1] = 0.2
        value[2, 2] = 0.9  # diagonally connected to (1,1)
        value[6, 6] = 1.0  # separate component
        binary, predictions, _ = connected_component_boxes(value, threshold=0.2)
        self.assertEqual(int(binary.sum()), 3)
        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[0]["box"], [1.0, 1.0, 3.0, 3.0])
        self.assertEqual(predictions[1]["box"], [6.0, 6.0, 7.0, 7.0])


if __name__ == "__main__":
    unittest.main()

