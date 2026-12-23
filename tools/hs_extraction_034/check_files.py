# SPDX-License-Identifier: Apache-2.0
"""Compare two local BF16 safetensors exports without loading the entire file."""

import argparse
import json
import math
from pathlib import Path

CHUNK = 1 << 20
HEADER_LIMIT = 16 << 20


def read_layout(f):
    size = int.from_bytes(f.read(8), "little")
    if size <= 0 or size > HEADER_LIMIT:
        raise ValueError("Invalid header size")
    raw = f.read(size)
    header = json.loads(raw.decode("utf-8"))
    entries = {}
    for name, types, dims in (("token_ids", {"I32": 4, "I64": 8}, 1), ("hidden_states", {"BF16": 2}, 3)):
        spec = header[name]
        shape = spec["shape"]
        if len(shape) != dims or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError(f"Invalid {name} shape")
        start, stop = spec["data_offsets"]
        if spec["dtype"] not in types or type(start) is not int or type(stop) is not int or start < 0:
            raise ValueError(f"Invalid {name} layout")
        if stop - start != types[spec["dtype"]] * math.prod(shape):
            raise ValueError(f"Invalid {name} size")
        entries[name] = (size + 8 + start, stop - start, shape, spec["dtype"])
    (a, n, sa, _), (b, m, sb, _) = sorted(entries.values())
    if a != 8 + size or a + n != b or b + m != f.seek(0, 2) or sa[0] != sb[0]:
        raise ValueError("Noncontiguous, truncated or inconsistent export")
    return raw, entries


def first_difference(a, b, offset_a, offset_b, size):
    a.seek(offset_a)
    b.seek(offset_b)
    for start in range(0, size, CHUNK):
        count = min(size - start, CHUNK)
        x, y = a.read(count), b.read(count)
        if len(x) != count or len(y) != count:
            raise ValueError("Unexpected end of file")
        if x != y:
            return start + next(i for i, (u, v) in enumerate(zip(x, y)) if u != v)
    return None


def compare_files(left, right):
    with left.open("rb") as a, right.open("rb") as b:
        ha, sa = read_layout(a)
        hb, sb = read_layout(b)
        result = {"header_equal": ha == hb}
        for name, (offset, size, shape, _) in sa.items():
            if sa[name][1:] != sb[name][1:]:
                raise ValueError(f"Cannot compare different {name} layouts")
            pos = first_difference(a, b, offset, sb[name][0], size)
            result[name + "_first_byte"] = pos
            if name == "hidden_states" and pos is not None:
                row, rest = divmod(pos // 2, shape[1] * shape[2])
                layer, col = divmod(rest, shape[2])
                result["first_bf16_coordinate"] = [row, layer, col]
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=2, type=Path)
    print(json.dumps(compare_files(*parser.parse_args().files), indent=2))
