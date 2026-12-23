# SPDX-License-Identifier: Apache-2.0
import unittest

from repair_pp import repair


class RepairTest(unittest.TestCase):
    def test_reject_drift(self):
        for src in (b"", b"@@ -1552,8 +1552,15 @@\n", b"unrelated diff"):
            with self.assertRaises(ValueError):
                repair(src)
