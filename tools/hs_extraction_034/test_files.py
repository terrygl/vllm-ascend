# SPDX-License-Identifier: Apache-2.0
import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from check_files import compare_files


def fixture(path, rows, first=1, extra=0):
    ids = struct.pack("<" + "i" * len(rows), *range(first, first + len(rows)))
    data = b"".join(struct.pack("<H", v) for row in rows for v in row)
    header = {
        "token_ids": {"shape": [len(rows)], "dtype": "I32", "data_offsets": [0, len(ids)]},
        "hidden_states": {
            "shape": [len(rows), 1, 2],
            "dtype": "BF16",
            "data_offsets": [len(ids), len(ids) + len(data)],
        },
    }
    raw = json.dumps(header).encode()
    raw += b" " * ((-len(raw) % 8) + extra * 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + ids + data)


class FilesTest(unittest.TestCase):
    def test_offsets_and_header(self):
        with TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            fixture(a, [[4, 5], [6, 7]])
            fixture(b, [[4, 5], [6, 7]], extra=1)
            r = compare_files(a, b)
            self.assertFalse(r["header_equal"])
            self.assertIsNone(r["hidden_states_first_byte"])
            fixture(b, [[4, 5], [6, 9]], first=3)
            r = compare_files(a, b)
            self.assertEqual(r["token_ids_first_byte"], 0)
            self.assertEqual(r["first_bf16_coordinate"], [1, 0, 1])
            b.write_bytes(b.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                compare_files(a, b)
