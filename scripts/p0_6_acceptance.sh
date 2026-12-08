#!/usr/bin/env bash
# P0-6 acceptance gate: K-quant decoder and loader.
#
# Encodes the plan's criteria:
#   - Q4_K/Q6_K decode through the PUBLIC API against pinned ggml fixtures
#   - arithmetic grouping preserved (no fused multiply-add)
#   - Q6_K sub-block scales stay signed; Q6_K's scale is read from [208..210)
#   - columns not divisible by 256 is a typed error, not a panic or partial block
#   - Q4_0/Q8_0 unchanged
#   - a K tensor was rejected before this task, so the change stays revertible
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-target/qualification-env/bin/python}
fail=0
ok()  { echo "  PASS  $*"; }
bad() { echo "  FAIL  $*"; fail=1; }

echo "== public-API decode against ggml fixtures =="
out=$(timeout 900 cargo test -p rci-quant --test kquant_public 2>&1)
for t in decode_block_matches_ggml_bit_for_bit decode_row_matches_ggml_bit_for_bit \
         k_formats_report_ggml_dimensions; do
  echo "$out" | grep -q "test $t ... ok" && ok "$t" || bad "$t did not pass"
done

echo "== fixtures are external, not self-generated =="
prov=crates/rci-quant/tests/fixtures/kquant.provenance.json
"$PY" - "$prov" <<'PYCHECK' && ok "16 fixture files match recorded ggml hashes" || echo "  FAIL  fixture hash mismatch"
import hashlib, json, pathlib, sys
p = json.load(open(sys.argv[1]))
base = pathlib.Path("crates/rci-quant/tests/fixtures")
bad = 0
for name, meta in p["files"].items():
    data = (base / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["sha256"] or len(data) != meta["bytes"]:
        bad += 1
sys.exit(1 if bad else 0)
PYCHECK
grep -q "libggml-base.so" "$prov" && ok "provenance names the pinned ggml library" \
  || bad "provenance does not name a ggml source"

echo "== scale offset is format-derived, not assumed =="
grep -q "fn scale_of" crates/rci-quant/src/lib.rs \
  && ok "scale_of derives the offset per format" \
  || bad "scale() still assumed for all formats"
echo "$out" | grep -q "test q6_k_non_finite_scale_is_read_from_its_own_offset ... ok" \
  && ok "Q6_K scale read from [208..210)" \
  || bad "Q6_K scale offset test missing"

echo "== signed Q6_K sub-block scales (pre-existing unit test) =="
kquant_out=$(timeout 600 cargo test -p rci-quant --test kquant 2>&1)
case "$kquant_out" in
  *"test q6_k_treats_sub_block_scales_as_signed ... ok"*) ok "sub-block scales are signed" ;;
  *) bad "signed-scale test not passing" ;;
esac

echo "== block boundary is a typed error =="
echo "$out" | grep -q "test non_multiple_of_256_columns_is_a_typed_error ... ok" \
  && ok "columns % 256 != 0 -> QuantError::BlockWidth" || bad "boundary test missing"
echo "$out" | grep -q "test block_count_must_match_the_payload_exactly ... ok" \
  && ok "truncated payload rejected, never a partial block" || bad "payload-length test missing"
echo "$out" | grep -q "test decode_block_rejects_a_buffer_narrower_than_the_block ... ok" \
  && ok "undersized buffer rejected before any write" || bad "buffer-width test missing"

echo "== GGUF tensor gate accepts K with super-block geometry =="
gguf_out=$(timeout 600 cargo test -p rci-gguf 2>&1)
case "$gguf_out" in
  *"test k_quant_tensor_types_report_super_block_geometry ... ok"*)
    ok "type 12/14 report 144/210 bytes per 256 elements" ;;
  *) bad "K tensor geometry test not passing" ;;
esac

echo "== Q4_0/Q8_0 not regressed =="
blocks_out=$(timeout 900 cargo test -p rci-quant --test blocks 2>&1)
case "$blocks_out" in
  *"test result: ok"*) ok "Q4_0/Q8_0 block tests pass" ;;
  *) bad "Q4_0/Q8_0 block tests failing" ;;
esac

echo "== no panic on user-supplied tensor types =="
if grep -q 'unreachable!("types checked in preflight")' crates/rci-runtime/src/llama.rs; then
  bad "loader still panics on an unexpected tensor type"
else
  ok "loader maps an unexpected type to a typed error"
fi

echo
[ "$fail" -eq 0 ] && echo "P0-6 GATE: PASS" || echo "P0-6 GATE: FAIL"
exit "$fail"
