# SPDX-License-Identifier: Apache-2.0
"""Test the conditional in the queue diff, including non-extraction methods."""

import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

PATCH = Path(__file__).with_name("04-queue-trial.patch")


class QueueTest(unittest.TestCase):
    def test_scope(self):
        lines = PATCH.read_text("utf-8").splitlines()
        post = "\n".join(line[1:] for line in lines if line.startswith((" ", "+ ")))
        code = "def limit(self, pp_size):\n" + textwrap.indent(textwrap.dedent(post), "    ") + "\n"
        env = {}
        exec(code, env)
        for method in ("extract_hidden_states", "mtp", "eagle3", "dspark", "dflash", None):
            for pp in (1, 4):
                for async_mode in (False, True):
                    config = NS(
                        scheduler_config=NS(async_scheduling=async_mode),
                        speculative_config=NS(method=method) if method else None,
                    )
                    expected = pp + int(async_mode)
                    if pp > 1 and method not in ("extract_hidden_states", None):
                        expected = 1
                    self.assertEqual(env["limit"](config, pp), expected)
