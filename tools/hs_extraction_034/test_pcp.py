# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the added PCP slot and writer selection code."""

import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

PATCH = Path(__file__).with_name("02-pcp-hs.patch")
ADDED = "\n".join(
    line[1:] for line in PATCH.read_text("utf-8").splitlines() if line.startswith("+") and not line.startswith("+++")
)


class SlotTable:
    def __getitem__(self, item):
        index, span = item
        return [[101, 102, 103, -1], [17, 28, 39, -1]][index][span]


class PcpTest(unittest.TestCase):
    def test_global_slots_exclude_padding(self):
        start = ADDED.index("        if self.pcp_manager")
        end = ADDED.index("        if self._vllm_config", start)
        code = textwrap.dedent(ADDED[start:end])
        groups = [NS(layer_names=["target"]), NS(layer_names=["aux"])]
        model = NS(
            pcp_manager=NS(_global_batch_slot_mappings=SlotTable()),
            kv_cache_config=NS(kv_cache_groups=groups),
            draft_attn_layer_names={"aux"},
        )
        batch = NS(num_tokens=3, is_dummy=False)
        env = dict(self=model, input_batch=batch, num_tokens=3, draft_slot_mappings={})
        exec(code, env)
        self.assertEqual(env["draft_slot_mappings"], {"aux": [17, 28, 39]})
        batch.is_dummy = True
        env["draft_slot_mappings"] = {}
        exec(code, env)
        self.assertEqual(env["draft_slot_mappings"], {})
        batch.is_dummy = False
        model.draft_attn_layer_names.add("target")
        with self.assertRaises(ValueError):
            exec(code, env)

    def test_writer_selection(self):
        statement = next(s.strip() for s in ADDED.splitlines() if "_is_tp_rank_zero &=" in s)
        writers = []
        for tp in range(2):
            for pcp in range(4):
                state = NS(_is_tp_rank_zero=tp == 0)
                exec(statement, {"self": state, "get_pcp_group": lambda rank=pcp: NS(rank_in_group=rank)})
                if state._is_tp_rank_zero:
                    writers.append((tp, pcp))
        self.assertEqual(writers, [(0, 0)])
