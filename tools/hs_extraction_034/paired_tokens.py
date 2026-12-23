# SPDX-License-Identifier: Apache-2.0
"""Compare two JSONL response traces by index and input_digest.

Each row needs index, input_digest and output_id. Optional candidates
are retained for divergent rows. Use local traces without raw prompts.
"""

import argparse
import json
from pathlib import Path


def index_rows(rows):
    indexed = {}
    for r in rows:
        key = r["index"]
        if type(key) is not int or key < 0 or key in indexed or not r["input_digest"]:
            raise ValueError("Invalid or duplicate request")
        if type(r["output_id"]) is not int or r["output_id"] < 0:
            raise ValueError("Invalid output ID")
        indexed[key] = r
    if not indexed:
        raise ValueError("No requests")
    return indexed


def compare(first, second):
    a, b = index_rows(first), index_rows(second)
    if a.keys() != b.keys():
        raise ValueError("Request indices differ")
    changed = []
    for key in sorted(a):
        x, y = a[key], b[key]
        if x["input_digest"] != y["input_digest"]:
            raise ValueError(f"Input mismatch at request {key}")
        if x["output_id"] != y["output_id"]:
            changed.append(
                {
                    "index": key,
                    "ids": [x["output_id"], y["output_id"]],
                    "candidates": [x.get("candidates"), y.get("candidates")],
                }
            )
    return {"requests": len(a), "equal": len(a) - len(changed), "changed": changed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=2, type=Path)
    traces = [[json.loads(line) for line in f.read_text("utf-8").splitlines()] for f in parser.parse_args().files]
    print(json.dumps(compare(*traces), indent=2))
