#!/usr/bin/env bash
# P0-5A acceptance gate.
#
# Checks the six criteria the owner approved for the re-scope, plus the
# release-classification rule. It fails closed: a missing artifact or an
# unparseable file is a failure, never a skip.
#
# What this gate does NOT check is Mistral real-corpus parity. That is P0-5B:
# measured FAILED at 50-51/84, then fixed and Verified at 84/84 against the
# pinned asset (not Validated - see docs/P0_5B_TOKENIZER_PARITY.md). A claim of
# *validated* real-world tokenizer parity remains out of scope and would be false.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

fail=0
ok()   { echo "  PASS     $*"; }
bad()  { echo "  FAIL     $*"; fail=$((fail+1)); }
info() { echo "  INFO     $*"; }

echo "== P0-5A acceptance =="

echo
echo "-- 1. sidecar presence never selects the tokenizer --"
if cargo test -q -p rci-runtime --test hf_sidecar_acceptance sidecar_presence_does_not_select_the_profile 2>/tmp/p5a_c1.err | grep -q "test result: ok"; then
  ok "a present, verifiable sidecar leaves GgufOnly on its own tokenizer"
else
  bad "presence-selects-profile test failed: $(tail -3 /tmp/p5a_c1.err)"
fi

echo
echo "-- 2. explicit profile selection is mandatory --"
if cargo test -q -p rci-runtime --test hf_sidecar_acceptance requires_sidecar_without_a_declared_asset 2>/tmp/p5a_c2.err | grep -q "test result: ok"; then
  ok "RequiresSidecar with no declared asset is a named NotDeclared error"
else
  bad "mandatory-selection test failed: $(tail -3 /tmp/p5a_c2.err)"
fi
# The mapping must not default an unknown profile to "no sidecar".
if grep -q 'refusing to guess its sidecar requirement' crates/rci-runtime/src/tokenizer_sidecar.rs; then
  ok "unrecognised TokenizerProfile panics instead of defaulting to GgufOnly"
else
  bad "profile_kind has no loud unknown arm; a new profile could silently skip its sidecar"
fi

echo
echo "-- 3. missing assets produce deterministic errors --"
if cargo test -q -p rci-runtime --test hf_sidecar_acceptance missing_and_corrupt_sidecars_are_named_errors 2>/tmp/p5a_c3.err | grep -q "test result: ok"; then
  ok "missing / wrong-length / wrong-digest each yield a distinct named error"
else
  bad "missing-asset test failed: $(tail -3 /tmp/p5a_c3.err)"
fi
if cargo test -q -p rci-runtime --test hf_sidecar_acceptance unsupported_constructs_are_refused_by_name 2>/tmp/p5a_c3b.err | grep -q "test result: ok"; then
  ok "ByteLevel / Sequence / Unigram / normalizer refused by name, not approximated"
else
  bad "strictness test failed: $(tail -3 /tmp/p5a_c3b.err)"
fi

echo
echo "-- 4. token ids are reproducible --"
if cargo test -q -p rci-runtime --test hf_sidecar_acceptance verified_sidecar_loads_and_reproduces_captured_ids 2>/tmp/p5a_c4.err | grep -q "test result: ok"; then
  ok "verify -> load -> encode reproduces the captured ids deterministically"
else
  bad "reproducibility test failed: $(tail -3 /tmp/p5a_c4.err)"
fi
if cargo test -q -p rci-tokenizer --test hf_sidecar reproduces_hf_captured_ids 2>/tmp/p5a_c4b.err | grep -q "test result: ok"; then
  ok "engine matches every id captured from HF tokenizers 0.22.2"
else
  bad "engine-vs-capture test failed: $(tail -3 /tmp/p5a_c4b.err)"
fi

echo
echo "-- 5. synthetic tests distinguished from real corpus tests --"
prov=$(python3 - <<'PY'
import json
try:
    d = json.load(open('crates/rci-tokenizer/tests/fixtures/hf-bpe-cases.json'))
    p = d.get('provenance', {})
    print(f"{p.get('kind','')}|{p.get('generator','')}|{p.get('generator_version','')}")
except Exception:
    print("unreadable||")
PY
)
kind=${prov%%|*}
rest=${prov#*|}
gen=${rest%%|*}
ver=${rest#*|}
if [ "$kind" = "captured" ] && [ "$gen" = "huggingface/tokenizers" ] && [ -n "$ver" ]; then
  ok "fixture labelled captured, generator $gen $ver"
else
  bad "fixture provenance is not a named capture: $prov"
fi
# The fixture must not claim parity it has not earned.
if python3 - <<'PY'
import json,sys
d=json.load(open('crates/rci-tokenizer/tests/fixtures/hf-bpe-cases.json'))
scope=(d.get('provenance',{}).get('scope') or '')
sys.exit(0 if ('not a claim' in scope.lower()) else 1)
PY
then
  ok "fixture scope disclaims real-corpus parity in writing"
else
  bad "fixture scope does not disclaim real-corpus parity"
fi

echo
echo "-- 6. genuine rows stay genuine; reconstructed rows never become observations --"
if python3 scripts/classify_tokenizer_corpus.py --check >/tmp/p5a_c6.out 2>&1; then
  ok "$(tail -1 /tmp/p5a_c6.out)"
else
  bad "corpus classification failed: $(tail -3 /tmp/p5a_c6.out)"
fi
# Exactly four rows may be described as observations.
genuine=$(python3 - <<'PY'
import json
d=json.load(open('audit/tokenizer_diff_results.json'))
print(d.get('corpus_classification',{}).get('genuine','-'))
PY
)
if [ "$genuine" = "4" ]; then
  ok "4 rows are genuine corpus observations, matched to docs/W2_RESEARCH.md:288-291"
else
  bad "expected 4 genuine rows, found $genuine"
fi
# The P0-8 blocker must still fire, proving nothing promoted the corpus.
if bash -c 'grep -q "corpus_classification" audit/tokenizer_diff_results.json' && \
   grep -q "reconstruction" <<<"$(python3 -c "
import json;print(json.load(open('audit/tokenizer_diff_results.json'))['corpus_provenance'])")"; then
  ok "raw corpus_provenance still reports reconstruction, so no silent promotion"
else
  bad "corpus_provenance no longer marks the reconstruction"
fi

echo
echo "-- release classification: no validated real-world parity claim in the tree --"
# Verified (84/84 against the pinned asset) is recorded; Validated is not, because
# the corpus is partly reconstructed and the asset is not committed.
if grep -rniE "mistral (tokenizer )?parity (is )?(achieved|validated)" docs/ crates/ 2>/dev/null | grep -v "not " | grep -q .; then
  bad "a file claims validated Mistral tokenizer parity; P0-5B is Verified, not Validated"
else
  ok "no validated real-corpus parity claim present"
fi

echo
echo "-- P0-5B is Verified, with the failure kept on record --"
if grep -qi "P0-5B" V3_IMPLEMENTATION_PLAN.md; then
  ok "plan records the P0-5B split"
else
  bad "plan does not mention P0-5B"
fi
# The failure must stay on record with its measurement, so a later pass of this
# gate cannot read as the failure having been erased. The closure is asserted
# separately and only as Verified.
if grep -qE 'P0-5B.*(FAILED|Failed)' docs/P0_5B_TOKENIZER_PARITY.md 2>/dev/null; then
  ok "historical P0-5B failure record retained"
else
  bad "docs/P0_5B_TOKENIZER_PARITY.md no longer records the historical failure"
fi
if grep -qE '84/84' docs/P0_5B_TOKENIZER_PARITY.md 2>/dev/null; then
  ok "P0-5B closure measured at 84/84"
else
  bad "P0-5B closure measurement missing"
fi
if grep -qE 'P0-5B \| \*\*Verified\*\*' docs/API_BASELINE_PROVENANCE.md 2>/dev/null \
   && ! grep -qE 'P0-5B \| \*\*Validated\*\*' docs/API_BASELINE_PROVENANCE.md 2>/dev/null; then
  ok "P0-5B classified Verified, not Validated"
else
  bad "P0-5B classification is not Verified-only"
fi

echo
if [ "$fail" -eq 0 ]; then
  echo "P0-5A GATE: PASS (6/6 criteria; real-corpus parity is P0-5B, VERIFIED 84/84, not Validated)"
else
  echo "P0-5A GATE: FAIL ($fail check(s) failed)"
fi
exit "$fail"
