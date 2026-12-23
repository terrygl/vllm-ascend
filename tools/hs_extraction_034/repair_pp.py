# SPDX-License-Identifier: Apache-2.0
"""Normalize only the documented malformed PP diff. Never edit the input."""

import argparse
import hashlib
import subprocess
from pathlib import Path

ORIGINAL = "24448677c4853e73c63dd20cc0e6027775d8083bab1f5b8bd9800b8fe9c820c5"
REPAIRED = "9e094db0cb0cf55639a8d8ef1d8023213fa7641ff1f6d4a04c853aa72630ab4c"


def repair(data):
    if hashlib.sha256(data).hexdigest() != ORIGINAL:
        raise ValueError("Unexpected source diff. Re-export it from the matching checkout.")
    lines = data.splitlines()
    old = b"@@ -1552,8 +1552,15 @@"
    new = b"@@ -1552,7 +1552,14 @@"
    result = b"\n".join(line.replace(old, new) or b" " for line in lines) + b"\n"
    if hashlib.sha256(result).hexdigest() != REPAIRED:
        raise ValueError("Unexpected normalized diff")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = repair(args.source.read_bytes())
    subprocess.run(["git", "apply", "--stat", "-"], input=data, check=True)
    with args.output.open("xb") as out:
        out.write(data)


if __name__ == "__main__":
    main()
