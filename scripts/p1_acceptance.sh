#!/usr/bin/env bash
# P1 acceptance gate: documentation corrections with verifiable claims.
#
# P1-1  docs/V3.md no longer labels Mistral "SentencePiece".
# P1-2  docs/reference-pins.json is the single registry, and
#       scripts/verify_reference_pins.py fails closed on drift.
# P1-3  docs/TOLERANCE_POLICY.md separates bit-exact surfaces from tolerated
#       ones and cites a measured basis for every tolerance.
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
pass() { printf '  PASS  %s\n' "$1"; }
bad()  { printf '  FAIL  %s\n' "$1"; fail=1; }

echo "== P1-1 Mistral is labelled BPE, not SentencePiece =="
if grep -q "Mistral (SentencePiece)" docs/V3.md; then
  bad "docs/V3.md still labels Mistral as SentencePiece"
else
  pass "no 'Mistral (SentencePiece)' label"
fi
if grep -q "Mistral's artifact is \*\*BPE\*\* with SPM-style" docs/V3.md; then
  pass "Mistral relabelled as BPE with SPM-style pre-tokenization"
else
  bad "BPE relabel sentence missing"
fi
# The supporting evidence must be cited, not merely asserted.
q=$(grep -c "58,980 entries" docs/V3.md)
if [ "$q" -ge 1 ] && grep -q "W2_RESEARCH.md:250-256" docs/V3.md; then
  pass "58,980 merges claim carries its W2_RESEARCH citation"
else
  bad "BPE claim lacks the 58,980-merge evidence citation"
fi

echo "== P1-2 pin registry =="
python3 scripts/verify_reference_pins.py >/dev/null 2>&1 \
  && pass "registry, scripts and 21 recorded revision fields agree" \
  || bad "verify_reference_pins.py reports drift"

# Negative 1: a script that drifts from the registry must be caught.
cp scripts/qualify_llama.py /tmp/p1_ql.bak
sed -i 's/REFERENCE_REVISION = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"/REFERENCE_REVISION = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"/' scripts/qualify_llama.py
if python3 scripts/verify_reference_pins.py >/dev/null 2>&1; then
  bad "script drift was NOT detected"
else
  pass "script drift rejected"
fi
cp /tmp/p1_ql.bak scripts/qualify_llama.py

# Negative 2: a report re-filed under an unregistered pin must be caught.
cp docs/qualification/stories260k-f32.json /tmp/p1_s260.bak
sed -i 's/59b716523f1ba73be12a9f0f51eb4c072b7fa523/cccccccccccccccccccccccccccccccccccccccc/' docs/qualification/stories260k-f32.json
if python3 scripts/verify_reference_pins.py >/dev/null 2>&1; then
  bad "report under an unregistered pin was NOT detected"
else
  pass "unregistered report pin rejected"
fi
cp /tmp/p1_s260.bak docs/qualification/stories260k-f32.json

git diff --quiet -- scripts/qualify_llama.py docs/qualification/stories260k-f32.json \
  && pass "negative tests restored both files byte-identically" \
  || bad "negative test left a modification behind"

echo "== P1-3 tolerance policy =="
for surface in "Quantized weight decoding" "Token ids" "Mistral GGUF" "Gemma 3"; do
  grep -q "$surface" docs/TOLERANCE_POLICY.md \
    && pass "covers $surface" || bad "missing surface: $surface"
done
grep -q "Bit-exact" docs/TOLERANCE_POLICY.md && pass "bit-exact class stated" || bad "no bit-exact class"
# A tolerance must never be offered for token ids.
if grep -E "^\| Token ids.*\| \*\*Bit-exact\*\*" docs/TOLERANCE_POLICY.md >/dev/null; then
  pass "token ids are bit-exact, never tolerated"
else
  bad "token ids are not pinned to bit-exact"
fi
# Every quoted tolerance must match a recorded measurement.
grep -q "3.2071e-7" docs/TOLERANCE_POLICY.md && grep -q "3.2071e-7" docs/IMPLEMENTATION_STATUS.md \
  && pass "Gemma tolerance matches the measured value" || bad "Gemma tolerance not traceable"
grep -q "1.3228e-4" docs/TOLERANCE_POLICY.md && grep -q "0.00013228" docs/IMPLEMENTATION_STATUS.md \
  && pass "GELU difference matches the measured value" || bad "GELU value not traceable"
grep -q "32,005" docs/TOLERANCE_POLICY.md && grep -q "32,005" docs/MISTRAL_GGUF.md \
  && pass "Mistral vocabulary size matches the source" || bad "Mistral vocab size not traceable"
# The unset end-to-end row must stay absent, not guessed.
grep -q "not yet set" docs/TOLERANCE_POLICY.md \
  && pass "Codestral tolerance left unset rather than invented" \
  || bad "Codestral tolerance appears to be set without a run"
grep -q "13 GB" docs/TOLERANCE_POLICY.md \
  && pass "missing-checkpoint blocker is documented" || bad "blocker missing"

echo
[ "$fail" -eq 0 ] && echo "P1 GATE: PASS" || echo "P1 GATE: FAIL"
exit "$fail"
