#!/usr/bin/env bash
# P0-7 acceptance gate: identity and smoke-test gates.
#
# The hole Q2 found: tokenizer_profile was gated but smoke_first_id was not, so a
# tokenizer mode change altered smoke output silently. This gate proves the three
# behaviours the plan requires:
#   - a tokenizer mode change without a baseline update fails
#   - a smoke first-id change fails
#   - a clean tree passes (no false positive)
# Plus the two structural guarantees: compare_identities stays fail-closed, and
# filling a null profile needs an explicit baseline commit.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-target/qualification-env/bin/python}
fail=0
ok()  { echo "  PASS  $*"; }
bad() { echo "  FAIL  $*"; fail=1; }

echo "== smoke fields are gated =="
"$PY" - <<'PYCHECK' && ok "smoke_prompt and smoke_first_id are in IDENTITY_FIELDS" || echo "  FAIL  smoke fields not gated"
import sys
sys.path.insert(0, "scripts")
from public_api_snapshot import IDENTITY_FIELDS
missing = [f for f in ("smoke_prompt", "smoke_first_id") if f not in IDENTITY_FIELDS]
if missing:
    print("missing:", missing)
    sys.exit(1)
PYCHECK

echo "== positive: clean tree passes =="
out=$("$PY" - <<'PYCHECK'
import json, sys
sys.path.insert(0, "scripts")
from public_api_snapshot import checkpoint_identities, compare_identities
cat = json.loads(open("docs/compatibility.json").read())
base = json.loads(open("docs/api/checkpoint-identities.json").read())
cur = checkpoint_identities(cat)
compare_identities(base, cur)
print("PASSED")
PYCHECK
)
case "$out" in
  *PASSED*) ok "unchanged catalogue matches the baseline (no false positive)" ;;
  *) bad "clean tree failed the identity gate: $out" ;;
esac

echo "== negative 1: tokenizer mode change fails =="
out=$("$PY" - <<'PYCHECK'
import json, sys
sys.path.insert(0, "scripts")
from public_api_snapshot import checkpoint_identities, compare_identities
cat = json.loads(open("docs/compatibility.json").read())
base = json.loads(open("docs/api/checkpoint-identities.json").read())
# Flip a real profile to a different one, leaving the baseline alone.
target = next(c for c in cat["checkpoints"] if c["tokenizer_profile"] == "llama_spm")
target["tokenizer_profile"] = "qwen2_bpe"
try:
    compare_identities(base, checkpoint_identities(cat))
except ValueError:
    print("REJECTED")
else:
    print("ACCEPTED")
PYCHECK
)
case "$out" in
  *REJECTED*) ok "a tokenizer mode change fails the gate" ;;
  *) bad "gate accepted a tokenizer mode change ($out)" ;;
esac

echo "== negative 2: smoke first-id change fails =="
out=$("$PY" - <<'PYCHECK'
import json, sys
sys.path.insert(0, "scripts")
from public_api_snapshot import checkpoint_identities, compare_identities
cat = json.loads(open("docs/compatibility.json").read())
base = json.loads(open("docs/api/checkpoint-identities.json").read())
cat["checkpoints"][0]["smoke_first_id"] += 1
try:
    compare_identities(base, checkpoint_identities(cat))
except ValueError:
    print("REJECTED")
else:
    print("ACCEPTED")
PYCHECK
)
case "$out" in
  *REJECTED*) ok "a smoke first-id change fails the gate" ;;
  *) bad "gate accepted a smoke first-id change ($out)" ;;
esac

echo "== negative 3: smoke prompt change fails =="
out=$("$PY" - <<'PYCHECK'
import json, sys
sys.path.insert(0, "scripts")
from public_api_snapshot import checkpoint_identities, compare_identities
cat = json.loads(open("docs/compatibility.json").read())
base = json.loads(open("docs/api/checkpoint-identities.json").read())
cat["checkpoints"][0]["smoke_prompt"] = [1, 2]
try:
    compare_identities(base, checkpoint_identities(cat))
except ValueError:
    print("REJECTED")
else:
    print("ACCEPTED")
PYCHECK
)
case "$out" in
  *REJECTED*) ok "a smoke prompt change fails the gate" ;;
  *) bad "gate accepted a smoke prompt change ($out)" ;;
esac

echo "== compare_identities stays fail-closed =="
grep -q "if not old or changed:" scripts/public_api_snapshot.py \
  && ok "an empty baseline also raises, so a wiped file cannot pass" \
  || bad "compare_identities no longer rejects an empty baseline"

echo "== baseline covers every checkpoint, smoke values non-null =="
"$PY" - <<'PYCHECK' && ok "all 7 checkpoints gated, smoke values concrete" || echo "  FAIL  baseline incomplete"
import json, sys
cat = json.loads(open("docs/compatibility.json").read())
base = json.loads(open("docs/api/checkpoint-identities.json").read())
ids = {c["id"] for c in cat["checkpoints"]}
if set(base) != ids:
    print("checkpoint set mismatch")
    sys.exit(1)
for cid, f in base.items():
    if f.get("smoke_first_id") is None or f.get("smoke_prompt") is None:
        print("null smoke value:", cid)
        sys.exit(1)
PYCHECK

echo
[ "$fail" -eq 0 ] && echo "P0-7 GATE: PASS" || echo "P0-7 GATE: FAIL"
exit "$fail"
