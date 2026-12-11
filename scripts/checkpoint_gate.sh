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

CHECKPOINT_COMMIT="d1f65137dba7134c74f327833f6910378032adb2"
CHECKPOINT_TREE="a689b1d30a6c1cf377013b0eb8d3f9c73fba4d8b"
SOURCE_FP="869a0e156e1b33afe32b1a23aec7610baa390124c26590ba5eac9c4f74877d7c"
V3_AGG="8effac1c12f70be64be7fb6a1c062d7621a9e34a78ccce451ef003a7b136cfe8"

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
# Assert the classification is honest. P0-5B is Verified (84/84 against the
# pinned asset), never Validated: the corpus is partly reconstructed and the
# asset is not committed. Codestral is still blocked on assets.
grep -qE 'P0-5B \| \*\*Verified\*\*' docs/API_BASELINE_PROVENANCE.md \
  && ok "P0-5B recorded as Verified (not Validated)" \
  || bad "P0-5B is no longer recorded as Verified"
grep -qE 'Codestral.*[Dd]eferred' docs/API_BASELINE_PROVENANCE.md \
  && ok "Codestral logits recorded as Deferred" \
  || bad "Codestral logits no longer recorded as Deferred"
# The P0-5B record must keep both the historical failure numbers and the measured
# closure, so neither the failure nor the fix can be softened into a vague note.
grep -qE '50/84|50-51 of 84' docs/P0_5B_TOKENIZER_PARITY.md \
  && ok "P0-5B record retains its historical failure numbers" \
  || bad "docs/P0_5B_TOKENIZER_PARITY.md is missing the historical failure numbers"
grep -qE '84/84' docs/P0_5B_TOKENIZER_PARITY.md \
  && ok "P0-5B record carries the measured 84/84 closure" \
  || bad "docs/P0_5B_TOKENIZER_PARITY.md is missing the 84/84 measurement"
pend "P0-5B real Mistral corpus parity: VERIFIED 84/84 (not Validated); see docs/P0_5B_TOKENIZER_PARITY.md"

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
echo "CHECKPOINT GATE: PASS (P0-5B VERIFIED, Codestral PENDING; release not validated)"
