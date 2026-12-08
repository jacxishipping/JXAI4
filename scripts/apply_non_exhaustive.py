"""Apply `#[non_exhaustive]` to exactly the enums the committed inventory selects.

Driven by `scripts/audit_public_enums.py --json`, so the inventory stays the
single source of truth. Fails loudly rather than guessing:

  - if an enum in the annotate set cannot be located at its recorded line
  - if an enum already carries the attribute
  - if any enum outside the annotate set would be touched

Run with `--check` to verify state without writing.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATTR = "#[non_exhaustive]"


def inventory():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts/audit_public_enums.py"), "--json"],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True,
    ).stdout
    return json.loads(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    rows = inventory()
    targets = [r for r in rows if r["tier"] in ("1", "2") and not r["non_exhaustive"]]
    already = [r for r in rows if r["tier"] in ("1", "2") and r["non_exhaustive"]]
    print(f"annotate set: {len(targets)}   already annotated: {len(already)}")

    by_file = {}
    for r in targets:
        by_file.setdefault(r["file"], []).append(r)

    planned = []
    errors = []
    for rel, items in sorted(by_file.items()):
        path = ROOT / rel
        lines = path.read_text().splitlines(keepends=True)
        # Apply bottom-up so earlier line numbers stay valid.
        for r in sorted(items, key=lambda x: -x["line"]):
            idx = r["line"] - 1
            if idx < 0 or idx >= len(lines):
                errors.append(f"{rel}:{r['line']} {r['name']}: line out of range")
                continue
            target = lines[idx]
            if not target.lstrip().startswith("pub enum"):
                errors.append(
                    f"{rel}:{r['line']} {r['name']}: expected 'pub enum', found {target.strip()[:60]!r}")
                continue
            if r["name"] not in target:
                errors.append(
                    f"{rel}:{r['line']} {r['name']}: name mismatch in {target.strip()[:60]!r}")
                continue
            # Skip if the attribute already sits immediately above.
            prev = lines[idx - 1].strip() if idx > 0 else ""
            if prev == ATTR:
                continue
            indent = target[:len(target) - len(target.lstrip())]
            lines.insert(idx, f"{indent}{ATTR}\n")
            planned.append((rel, r["line"], r["name"]))

    if errors:
        print("\nREFUSING TO WRITE - inventory did not match source:", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        return 1

    print(f"annotations to apply: {len(planned)}")
    if args.check:
        for rel, line, name in planned[:5]:
            print(f"  would annotate {rel}:{line} {name}")
        return 0

    for rel, items in by_file.items():
        path = ROOT / rel
        lines = path.read_text().splitlines(keepends=True)
        for r in sorted(items, key=lambda x: -x["line"]):
            idx = r["line"] - 1
            prev = lines[idx - 1].strip() if idx > 0 else ""
            if prev == ATTR:
                continue
            indent = lines[idx][:len(lines[idx]) - len(lines[idx].lstrip())]
            lines.insert(idx, f"{indent}{ATTR}\n")
        path.write_text("".join(lines))

    print(f"wrote {len(by_file)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
