# SPDX-License-Identifier: Apache-2.0
"""Execute the added gather loop with small metadata objects, without a device."""

import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

PATCH = Path(__file__).with_name("03-device-chunks.patch")


class Buffer:
    def __getitem__(self, key):
        return self

    def copy_(self, obj):
        return self


class SegmentTest(unittest.TestCase):
    def test_partial_and_full_slices(self):
        added = "\n".join(
            s[1:] for s in PATCH.read_text("utf-8").splitlines() if s.startswith("+ ") and s.strip() != "+"
        )
        code = textwrap.dedent(added)
        cache = NS(shape=(1, 6, 128, 6144), dtype="bf16", element_size=lambda: 2)
        for n, tail in ((0, 0), (1, 1), (7280, 7280), (7281, 7281), (7282, 1), (131072, 14)):
            seen = []
            slots = range(1, n * 2 + 1, 2)

            def gather(tensor, keys, count, seen=seen):
                self.assertEqual(count, len(keys))
                self.assertLessEqual(count, 7281)
                seen.append(keys)
                return Buffer()

            env = dict(
                self=NS(_kv_cache=cache),
                torch=NS(empty=lambda *a, **kw: Buffer()),
                extract_from_kv_cache=gather,
                num_tokens=n,
                slot_mapping_gpu=slots,
            )
            exec(code, env)
            self.assertEqual([slot for part in seen for slot in part], list(slots))
            self.assertEqual(len(seen[-1]) if seen else 0, tail)
            self.assertEqual(len(seen), (n + 7280) // 7281)
