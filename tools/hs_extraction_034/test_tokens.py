# SPDX-License-Identifier: Apache-2.0
import unittest

from paired_tokens import compare


class TokenTest(unittest.TestCase):
    def test_arrival_order_and_missing_scores(self):
        a = [{"index": i, "input_digest": str(i), "output_id": 100 + i} for i in range(3)]
        b = [a[2], dict(a[1], output_id=12, candidates=[12, 101]), a[0]]
        result = compare(a, b)
        self.assertEqual(result["equal"], 2)
        self.assertEqual(result["changed"], [{"index": 1, "ids": [101, 12], "candidates": [None, [12, 101]]}])
        for invalid in (a[:1], [*a, a[0]], [a[0], a[1], dict(a[2], input_digest="mismatch")]):
            with self.assertRaises(ValueError):
                compare(a, invalid)
