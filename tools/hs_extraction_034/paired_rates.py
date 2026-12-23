# SPDX-License-Identifier: Apache-2.0
"""Read a JSON list of paired rounds, one concurrency and prompt set per file.

Each round contains two runs in execution order. Each run needs the keys
queue, concurrency, input_digest, tokens, ready_s, hits and preemptions.
Use total input tokens and seconds to the last readable file.
"""

import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(rounds):
    if not rounds:
        raise ValueError("No paired rounds")
    identity = None
    previous = None
    deltas = []
    for pair in rounds:
        if len(pair) != 2 or {r["queue"] for r in pair} != {1, 5}:
            raise ValueError("Each round needs both queue limits")
        if pair[0]["queue"] == previous:
            raise ValueError("Alternate the run order")
        previous = pair[0]["queue"]
        rates = {}
        for run in pair:
            group = (run["concurrency"], run["input_digest"], run["tokens"])
            if identity is None:
                identity = group
            if group != identity or not group[1] or group[0] < 1 or group[2] < 1:
                raise ValueError("Mismatched or invalid workload")
            if run["hits"] or run["preemptions"]:
                raise ValueError("Cache hits or preemptions detected")
            seconds = run["ready_s"]
            if not (math.isfinite(seconds) and seconds > 0):
                raise ValueError("Invalid readable time")
            rates[run["queue"]] = group[2] / seconds
        deltas.append((rates[5] / rates[1] - 1) * 100)
    return {
        "rounds": len(deltas),
        "delta_pct": deltas,
        "median_pct": statistics.median(deltas),
        "min_pct": min(deltas),
        "max_pct": max(deltas),
        "repeated": len(deltas) > 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rounds", type=Path)
    print(json.dumps(summarize(json.loads(parser.parse_args().rounds.read_bytes())), indent=2))
