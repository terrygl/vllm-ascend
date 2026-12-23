# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from prefix_cosine import compare_prefix
from test_files import fixture


class PrefixTest(unittest.TestCase):
    def test_minimum_and_invalid_input(self):
        one = 0x3F80
        with TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            fixture(a, [[one, 0], [one, 0]])
            fixture(b, [[one, 0], [0, one], [one, 0]])
            result = compare_prefix(a, b, [58], 1024)[0]
            self.assertEqual(result, dict(layer=58, position=1, sample_count=2, minimum=0.0, mean=0.5))
            fixture(a, [[one, 0]], first=7)
            with self.assertRaisesRegex(ValueError, "Prefix IDs"):
                compare_prefix(a, b, [58], 1)
            for bad in (0, 0x7FC0):
                fixture(a, [[bad, 0]])
                with self.assertRaisesRegex(ValueError, "row 0, layer 58"):
                    compare_prefix(a, b, [58], 1)
