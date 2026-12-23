# SPDX-License-Identifier: Apache-2.0
"""Build a version-pinned source overlay without modifying either source tree."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def safe_path(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] not in {"vllm", "vllm_ascend"}:
        raise ValueError(f"Unexpected target {name}")
    return path


def build(vllm, ascend, output, through):
    if output.exists() or output.is_symlink() or any((p / ".git").exists() for p in output.resolve().parents):
        raise ValueError("Use a new output directory outside any Git checkout")
    patches = sorted(HERE.glob("[0-9][0-9]-*.patch"))
    if not 1 <= through <= len(patches):
        raise ValueError(f"Select stages 1 through {len(patches)}")
    output.mkdir(mode=0o700)
    for stage, patch in enumerate(patches[:through], 1):
        if int(patch.name[:2]) != stage:
            raise ValueError("Gap in patch series")
        manifest = json.loads(patch.with_suffix(".patch.json").read_bytes())
        paths = [line[6:] for line in patch.read_text("utf-8").splitlines() if line.startswith("+++ b/")]
        if sorted(paths) != sorted(manifest):
            raise ValueError("Unrecognized patch targets")
        for name, expected in manifest.items():
            target = output / safe_path(name)
            if not target.exists():
                source = (vllm if name.startswith("vllm/") else ascend) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Baseline mismatch before stage {stage}: {name}")
        for mode in (["--check"], [], ["--reverse", "--check"]):
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", *mode, str(patch)], cwd=output, check=True)
        for name in manifest:
            compile((output / name).read_bytes(), name, "exec")
        print(f"Verified {patch.name} ({len(paths)} files)")
    raw = {
        p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.rglob("*.py"))
    }
    (output / "verified.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("vllm", "ascend", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--through", type=int, required=True, help="Last stage to apply, starting at 1")
    build(**vars(parser.parse_args()))
