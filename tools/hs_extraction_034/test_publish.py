# SPDX-License-Identifier: Apache-2.0
"""Check the added file helpers without importing the accelerator runtime."""

import json
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

PATCH = Path(__file__).with_name("05-async-publish.patch")


def helpers(write):
    added = "\n".join(line[1:] for line in PATCH.read_text("utf-8").splitlines() if line.startswith("+ "))
    start = added.index("    @staticmethod")
    end = added.index("    def _hs_publish", start)
    env = {"os": NS(write=write)}
    exec(textwrap.dedent(added[start:end].replace("    @staticmethod\n", "")), env)
    return env["_hs_header"], env["_hs_write_all"]


class PublishTest(unittest.TestCase):
    def test_header_layout(self):
        header, _ = helpers(None)
        for rows in (0, 1, 3639, 3640, 3641, 131072):
            for width in (4, 8):
                data = header(rows, (6, 6144), width)
                self.assertEqual(len(data) % 8, 0)
                self.assertEqual(int.from_bytes(data[:8], "little"), len(data) - 8)
                fields = json.loads(data[8:])
                self.assertEqual(fields["token_ids"]["data_offsets"], [0, width * rows])
                hs = fields["hidden_states"]
                self.assertEqual(hs["shape"], [rows, 6, 6144])
                self.assertEqual(hs["data_offsets"], [width * rows, rows * (width + 6 * 6144 * 2)])

    def test_short_write(self):
        buf = bytearray()

        def write(fd, data):
            buf.extend(data[:3])
            return min(3, len(data))

        _, write_all = helpers(write)
        write_all(1, b"01234567")
        self.assertEqual(buf, b"01234567")

    def test_stalled_write(self):
        _, write_all = helpers(lambda fd, data: 0)
        with self.assertRaises(OSError):
            write_all(1, b"data")
