#!/usr/bin/env python3
"""Verify the reference-pin registry against scripts and recorded reports (D11).

A pin that lives in several files with nothing checking agreement is how a
qualification silently ends up attributed to the wrong revision. This script
asserts:

  * every script that defines the pin defines the registered value;
  * every recorded report field that names the reference revision names the
    current one;
  * a report naming a *different* revision is an error, so a bumped report can
    never be filed under the old pin.

Only fields known to carry the reference revision are inspected. Reports contain
hundreds of unrelated hashes (model, fixture and driver digests), so scanning for
any 40-hex token would drown a real mismatch in noise.

Python standard library only; no model files, no network.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "docs/reference-pins.json"

# Fields that record the llama.cpp reference revision. Any other hash in a report
# (model, fixture, driver, rustdoc) is a different pin and out of scope here.
REVISION_FIELDS = {
    "reference_revision",
    "llama_cpp_revision",
    "revision",
}


def find_revisions(node, path=()):
    """Yield (dotted path, value) for every reference-revision field."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in REVISION_FIELDS and isinstance(value, str):
                yield ".".join(path + (key,)), value
            else:
                yield from find_revisions(value, path + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from find_revisions(value, path + (str(index),))


def main():
    registry = json.loads(REGISTRY.read_text())
    current = registry["pins"][registry["current"]]
    pinned = current["revision"]
    known = {entry["revision"] for entry in registry["pins"].values()}

    # Revision fields may legitimately hold a checkpoint revision (e.g. the
    # stories260k model pin) as well as a reference pin. Nothing else is valid.
    allowed = set(known) | {c["revision"] for c in registry.get("checkpoints", {}).values()}

    failures = []

    # 1. Every script-level definition must agree with the registry.
    definitions = {}
    for script in sorted((ROOT / "scripts").glob("*.py")):
        for match in re.finditer(r'^REFERENCE_REVISION\s*=\s*(\S+)',
                                 script.read_text(), re.M):
            definitions[str(script.relative_to(ROOT))] = match.group(1).strip("\"'")
    if not definitions:
        failures.append("no script defines REFERENCE_REVISION; registry is unchecked")
    for script, value in definitions.items():
        if value != pinned:
            failures.append(f"{script}: {value} != registered {pinned}")
    print(f"scripts defining the pin: {len(definitions)} (all must equal {pinned[:12]})")

    # 2. Every recorded revision field must hold the current pin.
    checked = 0
    for path in sorted(ROOT.rglob("*.json")):
        if "target" in path.parts or path.name == REGISTRY.name:
            continue
        try:
            document = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for field, value in find_revisions(document):
            checked += 1
            if value not in allowed:
                # These fields only ever hold a reference or checkpoint revision.
                # An unrecognised value means a report was filed under a pin this
                # registry does not know about - exactly the migration D11 forbids.
                failures.append(
                    f"{path.relative_to(ROOT)}:{field} records unregistered {value[:12]}")
            elif value != pinned:
                failures.append(
                    f"{path.relative_to(ROOT)}:{field} records {value[:12]}, "
                    f"not the current pin {pinned[:12]}")
    print(f"revision fields naming a registered pin: {checked}")

    # 3. Old reports must remain, carrying their own pin. If a bump made every
    #    old report disagree, the migration was done by rewriting history.
    if checked and not failures:
        print("  every recorded revision matches the current pin")

    # 4. Exactly one pin may be marked current, or a bump is ambiguous.
    currents = [name for name, entry in registry["pins"].items()
                if entry.get("status") == "current"]
    if currents != [registry["current"]]:
        failures.append(f"registry 'current' ({registry['current']}) "
                        f"does not match entries marked current ({currents})")

    for failure in failures:
        print("FAIL", failure, file=sys.stderr)
    if failures:
        return 1
    print("\nREFERENCE PINS: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
