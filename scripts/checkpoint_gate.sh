#!/usr/bin/env bash
# Engineering checkpoint verifier for the pre-validation release state.
#
# Purpose: future validation work (P0-5B real-corpus parity, Codestral logits)
# must be comparable against one documented state. This asserts that state is
# intact. It deliberately does NOT assert that the release is validated: the two
# evidence gaps are reported as PENDING, never as PASS.
#
# A git tag would be the obvious checkpoint mechanism, but the owner has kept
# 3.0.0 untagged until publication is authorized, so the checkpoint is recorded
# as data (docs/ENGINEERING_CHECKPOINT.md) and verified here instead.
#
# Design note: this does NOT pin exact HEAD. A checkpoint that breaks the moment
# the checkpoint itself is committed is useless. What must not change is the stuff
# the pending validation work depends on: Rust sources, manifests, and the three
# API baselines. Documentation and scripts may advance freely.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
fail=0
ok()  { echo "  PASS  $*"; }
bad() { echo "  FAIL  $*"; fail=1; }
pend(){ echo "  PENDING  $*"; }

CHECKPOINT_COMMIT="55281bd50e5ae9b50b19fbcf1459241f101c09f0"
CHECKPOINT_TREE="4bc0ad631cf60895c791b8f3b447ea606244103b"
SOURCE_FP="4f7a6a96ed1d0ebdee02571d9852a8443713fa21b29d3cb8b8796665c5e4146d"
V3_AGG="6a30823fdbf1b92aa7937e8c97d470f92e399c1cbeb15f06c785e7e0bcd924d6"

echo "== checkpoint commit exists in this history =="
if git cat-file -e "${CHECKPOINT_COMMIT}^{commit}" 2>/dev/null; then
  ok "checkpoint commit ${CHECKPOINT_COMMIT:0:7} present"
else
  bad "checkpoint commit ${CHECKPOINT_COMMIT:0:7} missing from this history"
fi
[ "$(git rev-parse "${CHECKPOINT_COMMIT}^{tree}")" = "$CHECKPOINT_TREE" ] \
  && ok "checkpoint tree ${CHECKPOINT_TREE:0:7} matches" \
  || bad "checkpoint tree hash mismatch"

echo "== no validation-relevant change since the checkpoint =="
# Paths the two pending validations read from. A diff here invalidates the
# comparison and must be recorded as a NEW checkpoint, not waved through.
guard=(crates Cargo.toml Cargo.lock rust-toolchain.toml docs/api docs/api-v2 docs/api-v3)
drift="$(git diff --name-only "$CHECKPOINT_COMMIT" HEAD -- "${guard[@]}" 2>/dev/null)"
if [ -z "$drift" ]; then
  ok "sources, manifests and all three API baselines unchanged since ${CHECKPOINT_COMMIT:0:7}"
else
  bad "validation-relevant paths changed since the checkpoint:"
  echo "$drift" | sed 's/^/        /'
fi

actual_fp="$(python3 -c "import sys; sys.path.insert(0,'scripts'); from track_performance import source_sha; from pathlib import Path; print(source_sha(Path('.')))")"
[ "$actual_fp" = "$SOURCE_FP" ] \
  && ok "Rust source fingerprint unchanged ($SOURCE_FP)" \
  || bad "Rust source fingerprint changed: $actual_fp"

if [ -n "$(git status --porcelain)" ]; then
  bad "working tree is dirty ($(git status --porcelain | wc -l) entries); the checkpoint is a clean-tree state"
else
  ok "working tree clean"
fi

echo "== v3 baseline integrity =="
n=$(find docs/api-v3 -name '*.txt' | wc -l)
[ "$n" -eq 26 ] && ok "26 v3 snapshot files" || bad "expected 26 v3 snapshots, found $n"
agg=$(find docs/api-v3 -name '*.txt' | sort | xargs cat | sha256sum | cut -d' ' -f1)
[ "$agg" = "$V3_AGG" ] \
  && ok "v3 snapshot bytes match the recorded aggregate" \
  || bad "v3 snapshot bytes changed: $agg"

echo "== historical baselines preserved untouched =="
for d in docs/api docs/api-v2; do
  c=$(find "$d" -name '*.txt' | wc -l)
  [ "$c" -eq 26 ] && ok "$d intact ($c files)" || bad "$d expected 26 files, found $c"
done
# Count only tags pointing into this repository's history: a shared object
# store can expose another repository's release tags, which are not ours.
[ "$(git tag --merged HEAD | wc -l)" -eq 0 ] \
  && ok "0 tags (3.0.0 untagged, release gate closed)" \
  || bad "tags exist; publication requires explicit authorization"

echo "== the outstanding evidence gaps are still classified honestly =="
# Assert the negative: nobody may promote either gap to Validated without evidence.
# P0-5B is Failed (asset obtained, implementation gap measured) - not Deferred, and
# emphatically not Validated. Codestral is still blocked on assets.
grep -qE 'P0-5B \| \*\*Failed\*\*' docs/API_BASELINE_PROVENANCE.md \
  && ok "P0-5B recorded as Failed (not Validated)" \
  || bad "P0-5B is no longer recorded as Failed"
grep -qE 'Codestral.*[Dd]eferred' docs/API_BASELINE_PROVENANCE.md \
  && ok "Codestral logits recorded as Deferred" \
  || bad "Codestral logits no longer recorded as Deferred"
# The P0-5B record must still carry its measured numbers, so the failure cannot be
# softened into a vague note later.
grep -qE '50/84|50-51 of 84' docs/P0_5B_TOKENIZER_PARITY.md \
  && ok "P0-5B record retains its measured parity numbers" \
  || bad "docs/P0_5B_TOKENIZER_PARITY.md is missing the measured parity numbers"
pend "P0-5B real Mistral corpus parity: FAILED - engine reproduces 50-51/84; see docs/P0_5B_TOKENIZER_PARITY.md"

echo
echo "== aarch64 emulation is not promoted to hardware validation =="
# Emulation executing the suite is real evidence, but it must never be recorded as
# ARM-hardware validation. Both halves are asserted so the claim cannot drift
# upward OR silently revert to the now-false "nothing aarch64 executed".
grep -qE 'aarch64 execution .*qemu-user emulation' docs/API_BASELINE_PROVENANCE.md \
  && ok "aarch64 recorded as emulation-executed" \
  || bad "aarch64 is no longer recorded as emulation-executed"
grep -qiE 'aarch64.*(ARM.hardware validated|hardware validated)' docs/API_BASELINE_PROVENANCE.md \
  && grep -qE 'aarch64 execution .*\*\*not\*\* ARM-hardware validated' docs/API_BASELINE_PROVENANCE.md \
  && ok "aarch64 still explicitly NOT ARM-hardware validated" \
  || bad "aarch64 emulation may have been promoted to hardware validation"
grep -rqi "no aarch64 hardware executed anything" docs/ \
  && bad "stale claim present: 'no aarch64 hardware executed anything' contradicts the emulation run" \
  || ok "no stale 'nothing executed' aarch64 claim remains"
grep -qE '461/461' docs/AARCH64_QEMU_EXECUTION.md \
  && ok "aarch64 parity numbers retained" \
  || bad "docs/AARCH64_QEMU_EXECUTION.md missing its parity numbers"
pend "Codestral logits: no pinned checkpoint; no suitable host"

echo
if [ "$fail" -ne 0 ]; then
  echo "CHECKPOINT GATE: FAIL"
  exit 1
fi
echo "CHECKPOINT GATE: PASS (P0-5B FAILED, Codestral PENDING; release not validated)"
