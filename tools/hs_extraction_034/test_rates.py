# SPDX-License-Identifier: Apache-2.0
import unittest

from paired_rates import summarize


class RatesTest(unittest.TestCase):
    def test_paired(self):
        run = dict(queue=1, concurrency=8, input_digest="same", tokens=100, ready_s=2, hits=0, preemptions=0)
        other = dict(run, queue=5, ready_s=2.5)
        self.assertFalse(summarize([[run, other]])["repeated"])
        summary = summarize([[run, other], [other, run]])
        self.assertAlmostEqual(summary["median_pct"], -20)
        for changes in ({"hits": 1}, {"tokens": 99}, {"input_digest": "other"}, {"ready_s": 0}, {"preemptions": 1}):
            with self.assertRaises(ValueError):
                summarize([[run, dict(other, **changes)]])
        with self.assertRaises(ValueError):
            summarize([[run, other], [run, other]])
