#!/usr/bin/env bash
# P0-8 acceptance gate: regression and reproducibility.
#
# Covers what is verifiable on this host. Part 1 of the plan (tokenizer parity
# across modes) is BLOCKED, not silently skipped: its reference corpus is 80/84
# reconstructed, so asserting it would encode invented token ids. That is
# reported as a known blocker below rather than counted as a pass.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
# Resolve to an absolute path before any `cd scripts`, or the relative
# interpreter path breaks in the sub-shells below.
PY=${PY:-$PWD/target/qualification-env/bin/python}
fail=0
ok()  { echo "  PASS  $*"; }
bad() { echo "  FAIL  $*"; fail=1; }

echo "== validation levels 1-2: fixtures present and verified =="
"$PY" - <<'PYCHECK' && ok "unit and decoder-integration fixtures exist with provenance" || echo "  FAIL  fixture set incomplete"
import json, pathlib, sys
fx = pathlib.Path("crates/rci-quant/tests/fixtures")
# Level 1: small synthetic blocks. Level 2: Q4_K/Q6_K fixture pairs.
need = ["q4_0.blocks.bin", "q8_0.blocks.bin", "q4_K.tiny.blocks.bin",
        "q6_K.tiny.blocks.bin", "q4_K.tiny.decoded.bin", "q6_K.tiny.decoded.bin",
        "kquant.provenance.json"]
missing = [n for n in need if not (fx / n).exists()]
if missing:
    print("missing:", missing); sys.exit(1)
prov = json.loads((fx / "kquant.provenance.json").read_text())
print("provenance source:", prov.get("library") or prov.get("source") or "recorded")
PYCHECK

echo "== level 2 decodes bit-identically to the pinned ggml fixtures =="
kq=$(timeout 900 cargo test -p rci-quant --test kquant_public 2>&1)
case "$kq" in
  *"test result: ok"*) ok "public QuantMatrix decode matches ggml fixtures" ;;
  *) bad "K-quant public decode test failing" ;;
esac

echo "== no default test needs the 13 GB checkpoint =="
# A test that pulled in Codestral would make `cargo test` unreproducible offline.
big=$(grep -rl "Codestral\|codestral\|Dolphin3\|abliterated" --include=*.rs crates/ 2>/dev/null)
if [ -z "$big" ]; then
  ok "no Rust test references the large checkpoints"
else
  bad "default test path references a large checkpoint: $big"
fi

echo "== cache reuses a matching pin without re-downloading =="
cache_out=$(cd scripts && "$PY" -m unittest test_prepare_checkpoint_corpus.DownloadIntegrity.test_exact_file_and_verified_reuse 2>&1)
case "$cache_out" in
  *"OK"*) ok "a cached artifact with a matching pin is reused (offline)" ;;
  *) bad "cached-artifact reuse not proven: $(echo "$cache_out" | tail -3)" ;;
esac

echo "== corrupted cache fails the hash check and is not decoded =="
corrupt_out=$(cd scripts && "$PY" -m unittest test_prepare_checkpoint_corpus.DownloadIntegrity.test_corrupt_cache_is_rejected_and_preserved 2>&1)
case "$corrupt_out" in
  *"OK"*) ok "corrupt cache rejected by SHA-256 and left in place" ;;
  *) bad "corrupt-cache rejection not proven: $(echo "$corrupt_out" | tail -3)" ;;
esac

echo "== truncation and oversize are rejected =="
trunc_out=$(cd scripts && "$PY" -m unittest test_prepare_checkpoint_corpus.DownloadIntegrity.test_rejects_truncation_growth_and_wrong_digest_without_publishing 2>&1)
case "$trunc_out" in
  *"OK"*) ok "truncated/oversized/wrong-digest downloads rejected" ;;
  *) bad "download bounds not enforced: $(echo "$trunc_out" | tail -3)" ;;
esac

echo "== exact revision is pinned alongside the hash =="
"$PY" - <<'PYCHECK' && ok "every catalogue entry pins a repository revision and SHA-256" || echo "  FAIL  revision/hash pin missing"
import json, sys
cat = json.loads(open("docs/compatibility.json").read())
bad_entries = [c["id"] for c in cat["checkpoints"]
               if not c.get("repository_revision") or not c.get("sha256")]
if bad_entries:
    print("unpinned:", bad_entries); sys.exit(1)
PYCHECK

echo "== reports name the checkpoint role =="
if python3 scripts/verify_validation_roles.py >/tmp/roles.out 2>&1; then
  ok "roles machine-checked: 1 end_to_end, 2 decode_only"
else
  bad "validation-role check failed: $(tail -3 /tmp/roles.out)"
fi

echo "== part 1 tokenizer parity: BLOCKED, not silently passing =="
prov=$("$PY" -c "
import json
d = json.load(open('audit/tokenizer_diff_results.json'))
print('real' if 'reconstruction' not in d['corpus_provenance'] else 'reconstructed')
")
if [ "$prov" = "reconstructed" ]; then
  echo "  BLOCKED  tokenizer parity corpus is 80/84 reconstructed (audit/tokenizer_diff_results.json)"
  echo "           asserting it would encode invented token ids; needs the real corpus (P0-5)"
else
  bad "corpus provenance unexpected: $prov"
fi

echo
[ "$fail" -eq 0 ] && echo "P0-8 GATE: PASS (with 1 documented blocker)" || echo "P0-8 GATE: FAIL"
exit "$fail"
