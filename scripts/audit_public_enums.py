"""Reproducible public-enum inventory for the V3 `#[non_exhaustive]` decision.

Read-only. Emits facts, never edits source.

WHAT THIS MEASURES
------------------
1. Every `pub enum` in `crates/*/src` and its `#[non_exhaustive]` status.
2. For each enum, its variants and the files that mention it.
3. "Match blocks referencing an enum variant with no wildcard arm" - see LIMIT.

LIMIT (important, do not over-read)
-----------------------------------
Rust source alone cannot type a `match` scrutinee. So a "match block" here is a
`match` expression whose body mentions `EnumName::` at least once. That is a
SUPERSET of the matches that will actually break when the enum grows: a block
may mention an enum only to construct a variant, or match on a different value
and happen to reference the enum.

The precise break set is what the compiler reports after the annotation is
applied. That is P0-3's job. This inventory bounds the work; it does not
replace the compiler.

WILDCARD DETECTION
------------------
A wildcard arm is an arm whose pattern is `_` (optionally with `if`). Nested
`_` inside a variant pattern (`Foo::Bar(_)`) is NOT a wildcard arm and is
correctly excluded, because such a match is still exhaustive over `Foo`.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Classification rules, applied to the enum NAME. Ordered; first match wins.
# Derived directly from the owner's rule (2026-12-08):
#   "Public enums representing extensible formats, architectures, backends, or
#    runtime capabilities should use #[non_exhaustive]. Closed-domain enums
#    should remain exhaustive."
#
# Error enums are deliberately EXCLUDED from annotation. They are the single
# largest group, they grow often, but annotating them would break every caller
# that matches them exhaustively while buying little: real callers already use a
# catch-all arm for errors. This is recorded as an open question, not decided
# silently.
EXTENSIBLE_FORMAT = [
    "QuantFormat", "QuantizationFormat", "MatrixFormat", "DType", "TensorType",
    "MetadataValue",
]
EXTENSIBLE_ARCH = [
    "ArchitectureId", "TokenizerProfile", "AttentionPolicy",
]
EXTENSIBLE_CAPABILITY = [
    "DecoderWeight", "Backend", "AttentionBackend", "KernelPolicy", "Operation",
    "QuantizedOperation", "LayoutSupport", "Fallback", "RopeLayout",
    "RopePositions", "BinaryOp", "NumaPolicy", "WorkerPlacement", "Operator",
    "Rejection", "LogitsMode", "Precision", "Request", "Architecture",
]
CLOSED_FIXED_VOCAB = [
    "SpmTokenKind", "BpeTokenKind", "Layout", "Threading", "StopReason",
    "StreamStop", "SessionState", "BiasOperation", "GemmaOperation",
    "BenchOperation",
    # P0-4: exactly two answers to "does this profile read a sidecar asset".
    # A third would be a design change, not a new variant.
    "ProfileKind",
    # P0-5A: same category as SpmTokenKind/BpeTokenKind. Three structural token
    # roles (Normal, Control, Unknown) that the HF BPE engine branches on; a fourth
    # would mean a new kind of token, not a new variant of an existing kind.
    "HfTokenKind",
    # P0-5B: the shapes of the HF pipeline this engine implements. Both are closed
    # sets: a new normalizer or prepend scheme is a new capability that changes
    # token ids, so it must be an explicit, reviewed addition - never a wildcard
    # match silently taking a default.
    "HfNormalizer", "HfPrependScheme",
]

# Tier 1 = this release's gates (A1/A2/A3) force these open. Tier 2 = the
# documented rule selects them; annotating now is near-free because 3.0.0 is
# already a major bump, whereas deferring them means paying another major later.
TIER1 = {
    "TokenizerProfile", "QuantFormat", "ArchitectureId", "DecoderWeight",
}

RULES = (
    [(n, "format", "extensible model/quantization format") for n in EXTENSIBLE_FORMAT]
    + [(n, "architecture", "extensible architecture/tokenizer identity") for n in EXTENSIBLE_ARCH]
    + [(n, "capability", "extensible backend or runtime capability") for n in EXTENSIBLE_CAPABILITY]
    + [(n, "closed-vocab", "fixed vocabulary or state enumeration") for n in CLOSED_FIXED_VOCAB]
)


def strip_strings_and_comments(text):
    """Blank out string/char literals and comments, preserving byte offsets.

    Keeps line numbering valid so reported lines stay accurate.
    """
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and depth:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    out[i] = out[i + 1] = " "
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    out[i] = out[i + 1] = " "
                    i += 2
                else:
                    if text[i] != "\n":
                        out[i] = " "
                    i += 1
        elif c == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\":
                    out[i] = " "
                    i += 1
                    if i < n:
                        out[i] = " "
                        i += 1
                    continue
                if text[i] != "\n":
                    out[i] = " "
                i += 1
            i += 1
        elif c == "'":
            # char literal or lifetime; only blank single-char literals
            if i + 2 < n and text[i + 2] == "'":
                out[i + 1] = " "
                i += 3
            else:
                i += 1
        else:
            i += 1
    return "".join(out)


def line_of(text, offset):
    return text.count("\n", 0, offset) + 1


def find_enums(path, text):
    """Yield (name, line, is_non_exhaustive, variant_names)."""
    clean = strip_strings_and_comments(text)
    for m in re.finditer(r"\bpub enum\s+(\w+)", clean):
        name = m.group(1)
        line = line_of(clean, m.start())
        # attributes directly above (walk back to previous non-attribute line)
        attrs = []
        pos = m.start()
        head = clean[:pos].rstrip()
        while head.endswith("]"):
            open_at = head.rfind("[")
            if open_at < 0:
                break
            attr = head[open_at:]
            if not attr.startswith("[") or "#" not in head[max(0, open_at - 1):open_at]:
                break
            attrs.append(attr)
            head = head[:max(0, open_at - 1)].rstrip()
            if not head.endswith("#"):
                # attribute without leading '#' on this line: stop
                pass
        non_ex = any("non_exhaustive" in a for a in attrs)
        # variants: from '{' to matching '}'
        brace = clean.find("{", m.end())
        variants = []
        if brace >= 0:
            depth = 0
            end = brace
            for i in range(brace, len(clean)):
                if clean[i] == "{":
                    depth += 1
                elif clean[i] == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            body = clean[brace + 1:end]
            depth = 0
            cur = ""
            for ch in body:
                if ch in "([{<":
                    depth += 1
                elif ch in ")]}>":
                    depth -= 1
                if ch == "," and depth == 0:
                    cur = ""
                    continue
                cur += ch
                if depth == 0 and ch not in " ":
                    pass
            # simpler: split top-level by comma
            variants = []
            depth = 0
            token = ""
            for ch in body:
                if ch in "([{<":
                    depth += 1
                elif ch in ")]}>":
                    depth -= 1
                if ch == "," and depth == 0:
                    v = token.strip()
                    if v:
                        variants.append(v)
                    token = ""
                    continue
                token += ch
            v = token.strip()
            if v:
                variants.append(v)
        yield name, line, non_ex, variants


def find_matches(path, text):
    """Yield (line, enum_names_referenced, has_wildcard_arm)."""
    clean = strip_strings_and_comments(text)
    for m in re.finditer(r"\bmatch\b", clean):
        open_brace = clean.find("{", m.end())
        if open_brace < 0:
            continue
        depth = 0
        end = open_brace
        for i in range(open_brace, len(clean)):
            if clean[i] == "{":
                depth += 1
            elif clean[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        body = clean[open_brace + 1:end]
        enums = set(re.findall(r"\b([A-Z]\w*)::", body))
        if not enums:
            continue
        # wildcard arm: at arm position, pattern is exactly '_' possibly with guard
        has_wild = bool(re.search(r"(?:^|,|\{)\s*_\s*(?:if\b[^=]*)?=>", body))
        yield line_of(clean, m.start()), enums, has_wild


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = ap.parse_args()

    src_files = sorted(p for p in (ROOT / "crates").glob("*/src/**/*.rs"))
    all_files = sorted(
        list((ROOT / "crates").glob("*/src/**/*.rs"))
        + list((ROOT / "crates").glob("*/tests/**/*.rs"))
        + list((ROOT / "crates").glob("*/examples/**/*.rs"))
    )

    enums = {}
    for path in src_files:
        text = path.read_text()
        crate = path.parts[len(ROOT.parts) + 1]
        rel = str(path.relative_to(ROOT))
        for name, line, non_ex, variants in find_enums(path, text):
            # Key by path, not crate: rci-kernels defines two distinct `Request`
            # enums in different modules (quantized.rs:8, registry.rs:48).
            # Deduplicating by crate::name silently merged them.
            key = f"{rel}::{name}"
            enums[key] = {
                "key": key, "name": name, "crate": crate, "file": rel,
                "line": line, "non_exhaustive": non_ex, "variants": variants,
            }

    # match scan
    matches = []
    for path in all_files:
        rel = str(path.relative_to(ROOT))
        text = path.read_text()
        for line, referenced, wild in find_matches(path, text):
            for e in referenced:
                if any(k.endswith("::" + e) for k in enums):
                    matches.append({"file": rel, "line": line,
                                    "enum": e, "wildcard": wild})

    def classify(key, name):
        if name.endswith("Error"):
            return "closed-error", "error enum; annotating breaks callers, see open question"
        for enum_name, cls, reason in RULES:
            if enum_name == name:
                return cls, reason
        return "UNCLASSIFIED", "no rule matched; triage by hand"

    rows = []
    from collections import Counter
    name_counts = Counter(e["name"] for e in enums.values())
    for key, e in sorted(enums.items()):
        cls, reason = classify(key, e["name"])
        tier = "1" if e["name"] in TIER1 else ("2" if cls in
               ("format", "architecture", "capability") else "-")
        ambiguous = name_counts[e["name"]] > 1
        if ambiguous:
            # Two "Request" enums cannot be told apart by name alone, so a
            # workspace-wide count would double-count. Count only this enum's
            # own defining file and say so explicitly.
            rel_matches = [m for m in matches
                           if m["enum"] == e["name"] and m["file"] == e["file"]]
        else:
            rel_matches = [m for m in matches if m["enum"] == e["name"]]
        no_wild = [m for m in rel_matches if not m["wildcard"]]
        rows.append({
            **e,
            "class": cls,
            "reason": reason,
            "tier": tier,
            "name_ambiguous": ambiguous,
            "match_sites_referencing": len(rel_matches),
            "no_wildcard_upper_bound": len(no_wild),
            "no_wildcard_sites": [f"{m['file']}:{m['line']}" for m in no_wild],
        })

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    total = len(rows)
    annotated = sum(1 for r in rows if r["non_exhaustive"])
    print(f"public enums: {total}   #[non_exhaustive]: {annotated}")
    amb = [r for r in rows if r["name_ambiguous"]]
    if amb:
        print(f"NOTE: {len(amb)} enum name(s) defined more than once; their match "
              f"counts cover the defining file only: "
              f"{', '.join(sorted({r['name'] for r in amb}))}")
    print()
    print(f"{'enum':58} {'NE':3} {'class':13} {'match':>6} {'noW':>4}")
    print("-" * 90)
    for r in rows:
        print(f"{r['key']:58} {'Y' if r['non_exhaustive'] else 'n':3} "
              f"{r['class']:13} {r['match_sites_referencing']:>6} "
              f"{r['no_wildcard_upper_bound']:>4}")
    print()
    unclassified = [r for r in rows if r["class"] == "UNCLASSIFIED"]
    print(f"UNCLASSIFIED (needs triage): {len(unclassified)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
