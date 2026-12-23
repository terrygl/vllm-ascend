# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from overlay import build, safe_path


class OverlayTest(unittest.TestCase):
    def test_reject_paths(self):
        for name in ("../foo", "vllm/../evil", "/etc/test", "other/code.py"):
            with self.assertRaises(ValueError):
                safe_path(name)

    def test_no_overwrite(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(ValueError, "new output"):
                build(root, root, root, 1)

    def test_refuse_source_drift(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            file = root / "vllm/config/model.py"
            file.parent.mkdir(parents=True)
            file.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "Baseline mismatch"):
                build(root, root, root / "copy", 1)
            self.assertEqual(file.read_bytes(), b"unrelated")
