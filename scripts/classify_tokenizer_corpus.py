#!/usr/bin/env python3
"""Classify every row of `audit/tokenizer_diff_results.json` by provenance.

P0-5A criterion 6: the 4 genuine corpus rows must remain identified as genuine,
and the other 80 must never be represented as actual corpus observations.

The source file mixed both kinds of row with no per-row marker, which is exactly
the "silently promote reconstructed data into a compatibility baseline" hazard the
owner ruled out. This script adds an explicit `provenance` to every row and a
`corpus_classification` summary, changing no existing field and inventing no data.

The genuine rows are identified by equality against the table quoted from
`docs/W2_RESEARCH.md:288-291`, not by position or index: a row only earns
`genuine` by matching the quoted id sequences exactly on both sides.

Read-only with respect to everything except its `--write` target.
"""
import argparse
import json
import pathlib
import sys

TARGET = pathlib.Path("audit/tokenizer_diff_results.json")
RESEARCH = pathlib.Path("docs/W2_RESEARCH.md")

# Quoted verbatim from docs/W2_RESEARCH.md:288-291. A row must match one of these
# exactly, on both id sequences, to be classified genuine.
GENUINE = [
    ("The quick brown fox", [415, 2936, 9060, 285, 1142], [415, 2936, 9060, 12459, 28744]),
    ("antidisestablishmentarianism", [2725, 313, 278, 374, 27753, 466, 9459, 1443],
     [6891, 2021, 9221, 1231, 12243, 9459, 1443]),
    ("  hello  ", [259, 6312, 28709, 259], [2287, 21558, 259]),
    ("\u2581high", [28705, 1486], [259, 9301]),
]


def classify(row):
    """Return `genuine` only on an exact match to a quoted row, else `reconstructed`."""
    for text, hf_ids, llama_ids in GENUINE:
        if (
            row.get("text") == text
            and row.get("hf_tokenizers_ids") == hf_ids
            and row.get("llama_cpp_ids") == llama_ids
        ):
            return "genuine"
    return "reconstructed"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true",
                        help="rewrite the audit file in place with the classification")
    parser.add_argument("--check", action="store_true",
                        help="exit non-zero if the file is not fully classified")
    args = parser.parse_args()

    if not TARGET.exists():
        print(f"missing {TARGET}", file=sys.stderr)
        return 2
    data = json.loads(TARGET.read_text())
    rows = data.get("results", [])

    genuine = 0
    for row in rows:
        verdict = classify(row)
        row["provenance"] = verdict
        if verdict == "genuine":
            genuine += 1

    reconstructed = len(rows) - genuine
    data["corpus_classification"] = {
        "genuine": genuine,
        "reconstructed": reconstructed,
        "genuine_source": "docs/W2_RESEARCH.md:288-291 (quoted table, matched exactly)",
        "reconstructed_source": (
            "derived/reconstructed rows; NOT corpus observations and must not be "
            "cited as a compatibility baseline"
        ),
        "note": (
            "Only `genuine` rows may be described as corpus observations. "
            "Reconstructed rows illustrate the segmentation fork; they are not "
            "measurements."
        ),
    }

    # The quoted disagreements are the genuine rows that disagree.
    genuine_rows = [r for r in rows if r.get("provenance") == "genuine"]
    data["corpus_classification"]["genuine_mismatch"] = sum(
        1 for r in genuine_rows if not r.get("agree")
    )

    if args.check:
        problems = []
        if genuine != 4:
            problems.append(f"expected exactly 4 genuine rows, found {genuine}")
        unclassified = [i for i, r in enumerate(rows) if "provenance" not in r]
        if unclassified:
            problems.append(f"{len(unclassified)} rows have no provenance")
        if not RESEARCH.exists():
            problems.append(f"missing {RESEARCH}, cannot cite the genuine source")
        for problem in problems:
            print(f"FAIL {problem}", file=sys.stderr)
        if problems:
            return 1
        print(f"OK   {genuine} genuine, {reconstructed} reconstructed, "
              f"{data['corpus_classification']['genuine_mismatch']} genuine mismatches")
        return 0

    if args.write:
        TARGET.write_text(json.dumps(data, indent=2) + "\n")
        print(f"wrote {TARGET}: {genuine} genuine, {reconstructed} reconstructed")
    else:
        print(json.dumps(data["corpus_classification"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
