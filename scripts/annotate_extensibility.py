"""Add the classification doc comment the enum-extensibility policy requires.

Policy: "Every new public enum must document its classification in a `///`
comment." An annotated enum must state *why* it is extensible.

Derives the comment from the committed inventory's `class` field so the comment
and the inventory cannot drift. Idempotent by construction: it scans the whole
attribute/doc block preceding each `pub enum` for the sentinel "Extensible:" and
skips the enum if already present.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATTR = "#[non_exhaustive]"
SENTINEL = "Extensible: annotated"

REASON = {
    "format": "quantization/tensor formats grow as new encodings are added",
    "architecture": "model architectures and their policies grow over time",
    "capability": "runtime capabilities and backends grow as support is added",
}


def block_start(lines, enum_idx):
    """Index of the first line of the contiguous attribute/doc block above enum."""
    j = enum_idx - 1
    while j >= 0:
        s = lines[j].strip()
        if s.startswith("///") or s.startswith("#[") or s.startswith("#!["):
            j -= 1
            continue
        break
    return j + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    rows = json.loads(subprocess.run(
        [sys.executable, str(ROOT / "scripts/audit_public_enums.py"), "--json"],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True,
    ).stdout)
    targets = [r for r in rows if r["tier"] in ("1", "2")]

    by_file = {}
    for r in targets:
        by_file.setdefault(r["file"], []).append(r)

    added = skipped = 0
    for rel, items in sorted(by_file.items()):
        path = ROOT / rel
        lines = path.read_text().splitlines(keepends=True)

        # Locate each enum by NAME + attribute, not by recorded line number:
        # line numbers from the inventory are only valid for the state it was
        # generated from, so trusting them breaks on a second pass.
        anchors = []
        for r in items:
            found = None
            for i, ln in enumerate(lines):
                # Generic enums are declared `pub enum Name<'a>` with no space
                # before `<`, so match the name boundary explicitly either way.
                if (ln.lstrip().startswith(f"pub enum {r['name']} ")
                        or ln.lstrip().startswith(f"pub enum {r['name']}<")):
                    # Confirm the attribute belongs to this declaration.
                    start = block_start(lines, i)
                    if any(lines[k].strip() == ATTR for k in range(start, i)):
                        found = i
                        break
            if found is None:
                print(f"SKIP {rel} {r['name']}: annotated declaration not found",
                      file=sys.stderr)
                continue
            anchors.append((found, r))

        for enum_idx, r in sorted(anchors, key=lambda x: -x[0]):
            start = block_start(lines, enum_idx)
            if any(SENTINEL in lines[k] for k in range(start, enum_idx)):
                skipped += 1
                continue
            reason = REASON[r["class"]]
            indent = lines[enum_idx][:len(lines[enum_idx]) - len(lines[enum_idx].lstrip())]
            comment = (
                f"{indent}/// {SENTINEL} `#[non_exhaustive]` because {reason}.\n"
                f"{indent}/// See `docs/API_POLICY.md` enum-extensibility rule.\n"
            )
            lines.insert(start, comment)
            added += 1

        if not args.check and added:
            path.write_text("".join(lines))

    verb = "would add" if args.check else "added"
    print(f"classification comments {verb}: {added}   already present: {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
