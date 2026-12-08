#!/usr/bin/env python3
"""Check docs/validation-roles.json against the code's own constraints.

A role is not a label a report can choose: it is forced by whether the
architecture is supported and whether the tokenizer model can be loaded. This
script re-derives the role from those two facts and refuses to accept the file
if it disagrees, so editing the JSON cannot upgrade a decode-only checkpoint
into an end-to-end one.

Python standard library only; no model files and no network are needed.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def supported_architectures():
    """Read supported_architectures() rather than restating it here."""
    source = (ROOT / "crates/rci-model/src/compatibility.rs").read_text()
    match = re.search(r"pub fn supported_architectures\(&self\) -> &\[&str\] \{\s*&\[(.*?)\]",
                      source, re.S)
    if not match:
        raise SystemExit("could not locate supported_architectures()")
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def expected_role(entry, supported):
    """end_to_end requires both a supported architecture and a loadable tokenizer."""
    if entry["architecture"] not in supported:
        return "decode_only", f"architecture {entry['architecture']!r} is not in supported_architectures()"
    if entry["tokenizer_gguf_model"] != "llama":
        return "decode_only", (f"tokenizer.ggml.model is {entry['tokenizer_gguf_model']!r}; "
                               "load_llama_spm only accepts 'llama'")
    return "end_to_end", "architecture supported and tokenizer model loadable"


def main():
    supported = supported_architectures()
    roles = json.loads((ROOT / "docs/validation-roles.json").read_text())
    entries = roles["roles"]

    failures = []
    end_to_end = [e["id"] for e in entries if e["role"] == "end_to_end"]

    # The plan's central guarantee: exactly one clean end-to-end target, so a
    # decode-only pass is never reported as loader support.
    if len(end_to_end) != 1:
        failures.append(f"expected exactly one end_to_end checkpoint, found {end_to_end}")

    for entry in entries:
        want, why = expected_role(entry, supported)
        if entry["role"] != want:
            failures.append(f"{entry['id']}: claims {entry['role']!r} but is {want!r} ({why})")
            continue
        if entry["role"] == "decode_only":
            # A decode-only entry must say why, or the reason rots silently.
            if not entry.get("why"):
                failures.append(f"{entry['id']}: decode_only without a stated reason")
            if "loader" in entry.get("validates", "").lower():
                failures.append(f"{entry['id']}: decode_only must not claim loader validation")
        print(f"OK {entry['id']:42} {entry['role']:12} ({entry['architecture']}/{entry['tokenizer_gguf_model']})")

    # Every Q4_K_M checkpoint must be present; three were qualified, and a
    # silently dropped one would overstate coverage.
    if len(entries) != 3:
        failures.append(f"expected 3 qualified checkpoints, found {len(entries)}")

    for failure in failures:
        print("FAIL", failure, file=sys.stderr)
    if failures:
        return 1
    print("\nVALIDATION ROLES: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
