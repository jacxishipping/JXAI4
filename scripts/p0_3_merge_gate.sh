#!/usr/bin/env bash
# P0-3 merge gate. Verifies the owner's five required conditions before merge,
# plus the scope constraints that must not be violated.
#
#   1. All 29 annotations match the inventory.
#   2. All affected workspace crates compile.
#   3. No accidental public enum changes occurred.
#   4. The analyzer produces identical output on repeated runs.
#   5. The API compatibility policy matches the actual implementation.
#
# Also asserts: 27 error enums untouched, 10 closed vocabularies untouched,
# QuantizationFormat divergence preserved, no Qwen3 architecture support.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-target/qualification-env/bin/python}
fail=0
ok()   { echo "  PASS  $*"; }
bad()  { echo "  FAIL  $*"; fail=1; }

echo "== 1. annotations match the inventory =="
if "$PY" scripts/apply_non_exhaustive.py --check >/dev/null 2>&1; then
  ok "every inventory-selected enum is annotated; nothing pending"
else
  # --check reports pending work; re-read its count instead of failing blindly.
  pending=$("$PY" scripts/apply_non_exhaustive.py --check 2>&1 | grep -oE "annotations to apply: [0-9]+" | grep -oE "[0-9]+$")
  [ "${pending:-1}" = "0" ] && ok "no pending annotations" || bad "pending annotations: ${pending:-unknown}"
fi
count=$("$PY" scripts/audit_public_enums.py | grep -oE '#\[non_exhaustive\]: [0-9]+' | grep -oE '[0-9]+$')
[ "$count" = "29" ] && ok "annotated count = 29" || bad "annotated count = $count (expected 29)"
comments=$(grep -rh "Extensible: annotated" crates/*/src/*.rs | wc -l)
[ "$comments" = "29" ] && ok "classification comments = 29" || bad "classification comments = $comments (expected 29)"

echo "== 2. workspace compiles =="
if timeout 1200 cargo build --workspace --quiet 2>/dev/null; then ok "cargo build --workspace"; else bad "workspace build failed"; fi
if timeout 1200 cargo build --workspace --all-targets --quiet 2>/dev/null; then ok "cargo build --all-targets"; else bad "all-targets build failed"; fi

echo "== 3. no accidental public enum changes =="
# The count is not frozen: later tasks may add enums. What must hold is that no
# pre-existing enum changed, so compare against the P0-3 baseline count and
# require every addition to be classified and documented.
total=$(grep -rn "^pub enum" crates/*/src | wc -l)
base=66
if [ "$total" -lt "$base" ]; then
  bad "public enum count = $total, below the P0-3 baseline of $base (enums removed)"
else
  ok "public enum count = $total (>= P0-3 baseline $base; additions only)"
fi
unclassified=$("$PY" scripts/audit_public_enums.py --json | "$PY" -c "
import json,sys
print(len([r for r in json.load(sys.stdin) if r['class']=='UNCLASSIFIED']))")
[ "$unclassified" = "0" ] && ok "every public enum is classified" \
  || bad "$unclassified unclassified public enum(s)"
undoc=$("$PY" scripts/audit_public_enums.py --json | "$PY" -c "
import json,sys,pathlib
rows=json.load(sys.stdin)
missing=[]
for r in rows:
    # Requirement is scoped to enums the release actually opened. A closed enum
    # needs no marker: writing one would mean editing the 27 error enums, which
    # is explicitly out of P0-3 scope.
    if not r['non_exhaustive']:
        continue
    src=pathlib.Path(r['file']).read_text().splitlines()
    i=r['line']-1
    if i<0 or i>=len(src) or not src[i].lstrip().startswith('pub enum'): continue
    j=i-1
    block=[]
    while j>=0 and (src[j].strip().startswith('///') or src[j].strip().startswith('#[') or src[j].strip().startswith('#![')):
        block.append(src[j]); j-=1
    text=' '.join(block).lower()
    if 'extensible:' not in text:
        missing.append(r['name'])
print(len(missing))
for m in sorted(set(missing)): print('   undocumented extensible enum:', m, file=sys.stderr)
")
if [ "$undoc" = "0" ]; then
  ok "every #[non_exhaustive] enum documents why it is extensible"
else
  bad "$undoc non_exhaustive enum(s) lack an Extensible: rationale"
fi
# Enumerated additions are allowed when an owner-approved task names them. The
# list is explicit on purpose: a variant appearing without being added here is
# exactly the accidental public-API change this check exists to catch.
# Q4_K/Q6_K: P0-6 quantization formats. HfSidecar: P0-5A, an owner-approved
# re-scope that adds an explicit HF tokenizer profile (TokenizerProfile is
# #[non_exhaustive], so the addition is non-breaking).
ALLOWED_ADDED_VARIANTS="Q4_K Q6_K HfSidecar"
added_lines=$(git diff crates/ | grep -E "^\+" | grep -vE "^\+\+\+" \
  | grep -E "^\+[[:space:]]+[A-Z][A-Za-z0-9_]*(\(|\{)?[,(\{]?[[:space:]]*$" | grep -v non_exhaustive)
unexpected=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  name=$(printf '%s' "$line" | sed -E 's/^\+[[:space:]]+([A-Z][A-Za-z0-9_]*).*/\1/')
  allowed=0
  for ok_name in $ALLOWED_ADDED_VARIANTS; do
    [ "$name" = "$ok_name" ] && allowed=1
  done
  if [ "$allowed" -eq 0 ]; then
    unexpected=$((unexpected + 1))
    echo "   unexpected added variant: $name" >&2
  fi
done <<EOF
$added_lines
EOF
[ "$unexpected" = "0" ] \
  && ok "only approved variants added ($ALLOWED_ADDED_VARIANTS)" \
  || bad "$unexpected unapproved added variant line(s)"
removed=$(git diff crates/ | grep -E "^-[[:space:]]+[A-Z][A-Za-z0-9_]*(\(|\{)?[,({]?[[:space:]]*$" | wc -l)
[ "$removed" = "0" ] && ok "no enum variants removed" || bad "$removed suspicious removed variant line(s)"

echo "== 4. analyzer determinism =="
a=$("$PY" scripts/audit_public_enums.py --json | sha256sum | cut -d' ' -f1)
b=$("$PY" scripts/audit_public_enums.py --json | sha256sum | cut -d' ' -f1)
c=$("$PY" scripts/audit_public_enums.py --json | sha256sum | cut -d' ' -f1)
[ "$a" = "$b" ] && [ "$b" = "$c" ] && ok "three runs identical (${a:0:12})" || bad "analyzer output not reproducible"

echo "== 5. policy matches implementation =="
# Assert the invariant the policy must keep true, not a fixed sentence: the
# annotated count and the closed count, which no later task may change silently.
policy=$("$PY" -c "
import re, pathlib
text = pathlib.Path('docs/API_POLICY.md').read_text()
m = re.search(r'Current inventory:\s*(\d+) public enums,\s*(\d+) classified extensible,\s*(\d+) closed', text)
if not m:
    print('MISSING'); raise SystemExit
live, ext, closed = map(int, m.groups())
# The 29 extensible enums from P0-3 must survive unchanged. The closed count may
# grow with classified additions from later tasks (the audit script is the
# classifier), but may never shrink: that would mean an enum was removed or
# reclassified as extensible without review.
print('OK' if ext == 29 and closed >= 37 else f'MISMATCH {ext}/{closed}')
")
[ "$policy" = "OK" ] && ok "policy states the 29/37 split (live total may grow)" \
  || bad "policy inventory line missing/stale ($policy)"
grep -q "all 27 error enums remain exhaustive" docs/API_POLICY.md \
  && ok "policy records the error-enum decision" || bad "error-enum decision not recorded"
grep -q "3.0.0" CHANGELOG.md && ok "changelog documents 3.0.0" || bad "changelog lacks 3.0.0"

echo "== scope constraints =="
err_ann=$("$PY" scripts/audit_public_enums.py --json | "$PY" -c "
import json,sys
rows=json.load(sys.stdin)
print(len([r for r in rows if r['class']=='closed-error' and r['non_exhaustive']]))")
[ "$err_ann" = "0" ] && ok "0 of 27 error enums annotated" || bad "$err_ann error enums annotated"
closed_ann=$("$PY" scripts/audit_public_enums.py --json | "$PY" -c "
import json,sys
rows=json.load(sys.stdin)
print(len([r for r in rows if r['tier']=='-' and r['non_exhaustive']]))")
[ "$closed_ann" = "0" ] && ok "0 of 37 closed enums annotated" || bad "$closed_ann closed enums annotated"

if git diff crates/ | awk '/pub enum RegistryError/,/^ }/' | grep -qE "^[+-][^+-]"; then
  bad "RegistryError definition changed"
else
  ok "RegistryError definition untouched"
fi

if grep -rq "ArchitectureId::Qwen3" crates/ 2>/dev/null; then
  bad "Qwen3 architecture support was added"
else
  ok "no Qwen3 architecture variant"
fi

git diff crates/rci-tensor/src/metadata.rs | grep -qE "^\+[[:space:]]+(Q4_K|Q6_K)" \
  && bad "QuantizationFormat variants were mirrored" || ok "QuantizationFormat divergence preserved"

echo
[ "$fail" -eq 0 ] && echo "MERGE GATE: PASS" || echo "MERGE GATE: FAIL"
exit "$fail"
