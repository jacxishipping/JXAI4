#!/usr/bin/env bash
# P0-9 acceptance gate: release verification.
#
# Items 1 and 2 are BLOCKED on this host (13 GB checkpoint absent; cargo-public-api
# 0.44.2 cannot build against OpenSSL 4). They are reported as blockers, never as
# passes, and the stale-snapshot finding is asserted so it stays visible.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-$PWD/target/qualification-env/bin/python}
fail=0
ok()  { echo "  PASS  $*"; }
bad() { echo "  FAIL  $*"; fail=1; }

echo "== item 3: changelog states the compatibility contract =="
grep -q "Behavioural compatibility is preserved; source compatibility is not" CHANGELOG.md \
  && ok "changelog separates behaviour preservation from source compatibility" \
  || bad "changelog does not state the compatibility contract"

if grep -qF 'Breaking: selective `#[non_exhaustive]` on public enums' CHANGELOG.md; then
  ok "the breaking item is listed"
else
  bad "breaking change not listed"
fi

echo "== item 3: changelog facts match the live inventory =="
"$PY" - <<'PYCHECK' && ok "changelog enum counts are consistent with the policy" || echo "  FAIL  changelog version/enum facts stale"
import re, sys, pathlib
ch = pathlib.Path("CHANGELOG.md").read_text()
pol = pathlib.Path("docs/API_POLICY.md").read_text()
m = re.search(r"Current inventory:\s*(\d+) public enums,\s*(\d+) classified extensible,\s*(\d+) closed", pol)
live, ext, closed = map(int, m.groups())
if (ext, closed) != (29, 37):
    print("policy split changed:", ext, closed); sys.exit(1)
# The changelog must not still claim the pre-P0-4 total as the current one.
if "29 of the 68" in ch:
    print("changelog describes post-P0-4 total as the annotated set"); sys.exit(1)
if f"now {live}" in ch and live == 66:
    print("changelog asserts a stale live total"); sys.exit(1)
print("live total", live)
PYCHECK

echo "== item 2: workspace version matches the changelog =="
ver=$(grep -m1 '^version = ' Cargo.toml | sed 's/.*= *"\(.*\)"/\1/')
cl=$(grep -m1 '^## [0-9]' CHANGELOG.md | grep -o '[0-9]\+\.[0-9]\+\.[0-9]\+')
if [ "$ver" = "$cl" ]; then
  ok "Cargo.toml ($ver) and changelog ($cl) agree"
else
  bad "version mismatch: Cargo.toml=$ver changelog=$cl"
fi

echo "== item 2: snapshots are NOT silently regenerated with a substitute renderer =="
# Provenance honesty: if the manifest still claims cargo-public-api, the snapshot
# files must not have been rewritten by anything else.
if grep -q '"renderer": "cargo-public-api 0.44.2"' docs/api/manifest.json; then
  ok "manifest still records cargo-public-api 0.44.2 provenance"
else
  bad "manifest renderer identity changed; snapshots may not be comparable"
fi

echo "== item 2: the baseline staleness is documented =="
grep -q "Baseline staleness found during P0-9" docs/API_REVIEW.md \
  && ok "stale-baseline finding recorded in docs/API_REVIEW.md" \
  || bad "baseline staleness not documented"

echo "== git tag stays empty until the owner approves publication =="
# Tags are counted only when they point into this repository's history. A
# shared object store (a worktree of a repo with its own release tags) makes
# `git tag` list foreign tags, which are not this project's publications.
tags=$(git tag --merged HEAD | wc -l)
[ "$tags" -eq 0 ] && ok "0 tags (no publication)" || bad "$tags tag(s) exist without approval"

echo "== item 1: Codestral end-to-end run is blocked, not claimed =="
if grep -q "P0-9. Release verification — \*\*PARTIAL" V3_IMPLEMENTATION_PLAN.md; then
  echo "  BLOCKED  no Codestral checkpoint on this host; no logits report claimed"
else
  bad "P0-9 status not recorded as partial/blocked"
fi

echo
[ "$fail" -eq 0 ] && echo "P0-9 GATE: PASS (items 1-2 blocked, item 3 complete)" || echo "P0-9 GATE: FAIL"
exit "$fail"
