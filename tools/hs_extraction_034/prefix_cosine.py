# SPDX-License-Identifier: Apache-2.0
"""Locate per-layer minima in two local six-layer BF16 exports. Requires NumPy."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_files import first_difference, read_layout


def compare_prefix(short, long, labels, samples):
    with short.open("rb") as a, long.open("rb") as b:
        _, sa = read_layout(a)
        _, sb = read_layout(b)
        oa, _, shape, _ = sa["hidden_states"]
        ob, _, other, _ = sb["hidden_states"]
        n, layers, width = shape
        if (
            n > other[0]
            or shape[1:] != other[1:]
            or samples <= 0
            or len(labels) != layers
            or len(set(labels)) != layers
        ):
            raise ValueError("Check export lengths, layers, width and sample count")
        x, y = sa["token_ids"], sb["token_ids"]
        if x[3] != y[3] or first_difference(a, b, x[0], y[0], x[1]) is not None:
            raise ValueError("Prefix IDs or ID types differ")
        rows = np.linspace(0, n - 1, num=min(samples, n), dtype=np.int64)
        rowbytes = layers * width * 2

        def load(file, offset, row):
            file.seek(offset + int(row) * rowbytes)
            v = np.frombuffer(file.read(rowbytes), dtype="<u2").astype("<u4")
            return (v << 16).view("<f4").reshape(layers, width)

        scores = []
        for row in rows:
            u, v = load(a, oa, row), load(b, ob, row)
            den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            invalid = np.flatnonzero((den == 0) | ~np.isfinite(den))
            if invalid.size:
                raise ValueError(f"Zero or nonfinite norm at row {row}, layer {labels[invalid[0]]}")
            scores.append(np.sum(u * v, axis=1) / den)
        values = np.array(scores)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite cosine")
        return [
            {
                "layer": label,
                "sample_count": len(rows),
                "position": int(rows[col.argmin()]),
                "minimum": float(col.min()),
                "mean": float(col.mean(dtype=np.float64)),
            }
            for label, col in zip(labels, values.T)
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short", type=Path)
    parser.add_argument("long", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, required=True, help="Layer IDs in file order")
    parser.add_argument("--samples", type=int, default=1024)
    args = parser.parse_args()
    print(json.dumps(compare_prefix(args.short, args.long, args.layers, args.samples), indent=2))
