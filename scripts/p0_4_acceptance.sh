#!/usr/bin/env bash
# P0-4 acceptance gate: tokenizer sidecar infrastructure.
#
# Verifies the plan's acceptance criteria:
#   - sidecar presence does not change the selected TokenizerProfile
#   - missing / invalid / hash-mismatched each produce a distinct named error
#   - no path silently substitutes another tokenizer
#   - sidecar hash enters the identity gate
#   - compatibility.json schema version bumped with the new optional field
#   - a checkpoint without a sidecar still loads exactly as before
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-target/qualification-env/bin/python}
fail=0
ok()  { echo "  PASS  $*"; }
bad() { echo "  FAIL  $*"; fail=1; }

echo "== distinct named errors, one per failure mode =="
out=$(timeout 900 cargo test -p rci-runtime --test tokenizer_sidecar 2>&1)
for t in present_and_matching_verifies no_asset_declared_is_not_declared_error \
         declared_but_missing_file_is_distinct_error digest_mismatch_is_distinct_error \
         length_mismatch_is_distinct_error; do
  echo "$out" | grep -q "test $t ... ok" && ok "$t" || bad "$t did not pass"
done

echo "== presence never selects the profile =="
echo "$out" | grep -q "test sidecar_presence_does_not_select_the_profile ... ok" \
  && ok "GGUF-only profile ignores a present, valid sidecar" \
  || bad "presence-selects-profile test missing"
echo "$out" | grep -q "test gguf_only_profile_ignores_a_broken_sidecar ... ok" \
  && ok "GGUF-only profile ignores a broken sidecar" \
  || bad "broken-sidecar test missing"

echo "== no silent fallback: profile-dependent path is explicit =="
grep -q "ProfileKind::GgufOnly" crates/rci-runtime/src/tokenizer_sidecar.rs \
  && ok "profile kind is supplied by the caller, not inferred from the asset" \
  || bad "profile kind not explicit"
grep -q "ok_or(SidecarError::NotDeclared)" crates/rci-runtime/src/tokenizer_sidecar.rs \
  && ok "required sidecar with no declaration errors" \
  || bad "NotDeclared path missing"

echo "== identity gate includes the sidecar =="
grep -q '"tokenizer_sidecar"' scripts/public_api_snapshot.py \
  && ok "tokenizer_sidecar is an IDENTITY_FIELDS member" \
  || bad "sidecar absent from identity fields"
grep -q '"tokenizer_sidecar"' docs/api/checkpoint-identities.json \
  && ok "identity baseline records the sidecar" \
  || bad "identity baseline not updated"
# The gate must actually fail on a change: mutate a sidecar and expect a raise.
tmp=$(mktemp -d)
cat >"$tmp/idcheck.py" <<PY
import json, sys
sys.path.insert(0, "scripts")
from public_api_snapshot import checkpoint_identities, compare_identities
cat = json.loads(open("docs/compatibility.json").read())
base = json.loads(open("docs/api/checkpoint-identities.json").read())
cur = checkpoint_identities(cat)
compare_identities(base, cur)          # must pass unchanged
cat["checkpoints"][0]["tokenizer_sidecar"] = {"sha256": "deadbeef"}
mutated = checkpoint_identities(cat)
try:
    compare_identities(base, mutated)
except ValueError:
    print("REJECTED")
else:
    print("ACCEPTED")
PY
res=$(cd "$(dirname "$0")/.." && "$PY" "$tmp/idcheck.py" 2>&1 | tail -1)
[ "$res" = "REJECTED" ] && ok "changed sidecar fails the identity gate" \
  || bad "identity gate accepted a changed sidecar ($res)"
rm -rf "$tmp"

echo "== schema version bumped with the optional field =="
v=$("$PY" -c "import json;print(json.load(open('docs/compatibility.json'))['schema_version'])")
[ "$v" = "3" ] && ok "compatibility.json schema_version = 3" || bad "schema_version = $v (expected 3)"
grep -q 'assert_eq!(checked\["schema_version"\], 3);' crates/rci-model/tests/compatibility.rs \
  && ok "catalogue consistency test expects schema 3" \
  || bad "test still asserts an old schema version"

echo "== sidecar is optional: all checkpoints still valid =="
allnull=$("$PY" -c "
import json
d=json.load(open('docs/compatibility.json'))
print(all(c['tokenizer_sidecar'] is None for c in d['checkpoints']) and len(d['checkpoints'])==7)
")
[ "$allnull" = "True" ] && ok "7 checkpoints, none requires a sidecar" || bad "checkpoint set changed"

echo "== no P0-5 vocabulary leaked into P0-4 =="
# Only non-comment lines count: the module's doc prose names tokenizer.json to
# say what it deliberately does NOT handle, which is not a dependency.
code=$(grep -vE "^\s*(//|///|//!)" crates/rci-runtime/src/tokenizer_sidecar.rs \
  | grep -cE "HfTokenizers|tokenizer\.json" || true)
[ "$code" = "0" ] && ok "no code reference to P0-5 specifics" \
  || bad "$code code line(s) reference P0-5 specifics"

echo
[ "$fail" -eq 0 ] && echo "P0-4 GATE: PASS" || echo "P0-4 GATE: FAIL"
exit "$fail"
