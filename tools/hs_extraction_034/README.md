# Hidden-state extraction on the 0.34 baseline

This fork keeps the experiment in an opt-in overlay. Importing the plugin
does not activate any patch. The source roots must use LF endings.

- vLLM tag `v0.34.0`
- vLLM Ascend commit `351396afb941fd4d8b957d96af3069bb9e3065a6`
- Python 3.12 and Git

Run this from `tools/hs_extraction_034`. The output directory must be new
and outside any Git checkout.

```sh
python overlay.py "$VLLM_SRC" "$ASCEND_SRC" "$OUTPUT" --through 1
python -m unittest discover -v
```

The first stage aligns the PP patch with the scheduling branch and the
import list of this exact release. Each subsequent numbered patch contains
one step in the review series. Pass its number to include all earlier steps.
The JSON sidecars pin the input files for each step. Review only a directory
with a final `verified.json` and a successful command exit. The tool copies
individual source files, checks forward and reverse application and compiles
the result. It does not install files, launch services or import model code.

If you received the original malformed diff, run
`python repair_pp.py ORIGINAL NEW_FILE` from outside any Git checkout for
format diagnostics. Stage 1 already has the corrected header and updated
source context. Do not apply both.

These patches are for comparing specific historical configurations.
Retire each step when the corresponding native support passes the same
checks. Roll back by using the original source trees without the overlay.
