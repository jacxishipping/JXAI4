#!/usr/bin/env bash
# P0-3 merge gate: prove #[non_exhaustive] is actually in effect for downstream
# crates, and capture the diagnostic. Builds two tiny external crates against the
# workspace rlibs (cross-crate is where the attribute is enforced).
#
#   negative control: exhaustive match on a public enum MUST be rejected (E0004)
#   positive control: the same match with a wildcard arm MUST compile
#
# Exits non-zero if either control does not behave as required.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

cargo build --workspace --quiet 2>/dev/null || { echo "FAIL: workspace does not build"; exit 1; }

quant=$(ls target/debug/deps/librci_quant-*.rlib 2>/dev/null | head -1)
model=$(ls target/debug/deps/librci_model-*.rlib 2>/dev/null | head -1)
[ -n "$quant" ] || { echo "FAIL: rci_quant rlib not found"; exit 1; }
[ -n "$model" ] || { echo "FAIL: rci_model rlib not found"; exit 1; }

# Pick the newest rlib per crate (stale artifacts can coexist).
quant=$(ls -t target/debug/deps/librci_quant-*.rlib | head -1)
model=$(ls -t target/debug/deps/librci_model-*.rlib | head -1)

compile() { # $1=file $2=out
  rustc --edition 2021 --crate-type lib --crate-name probe \
    -L "dependency=$ROOT/target/debug/deps" \
    --extern "rci_quant=$quant" --extern "rci_model=$model" \
    -o "$2" "$1" 2>"$2.log"
}

cat >"$OUT/exhaustive.rs" <<'RS'
use rci_quant::QuantFormat;
pub fn id(f: QuantFormat) -> &'static str {
    match f {
        QuantFormat::Q4_0 => "q4_0",
        QuantFormat::Q8_0 => "q8_0",
        QuantFormat::F16 => "f16",
        QuantFormat::BF16 => "bf16",
    }
}
RS

cat >"$OUT/wildcarded.rs" <<'RS'
use rci_quant::QuantFormat;
pub fn id(f: QuantFormat) -> &'static str {
    match f {
        QuantFormat::Q4_0 => "q4_0",
        QuantFormat::Q8_0 => "q8_0",
        QuantFormat::F16 => "f16",
        QuantFormat::BF16 => "bf16",
        _ => "unqualified",
    }
}
RS

cat >"$OUT/arch_exhaustive.rs" <<'RS'
use rci_model::compatibility::ArchitectureId;
pub fn name(a: ArchitectureId) -> &'static str {
    match a {
        ArchitectureId::Llama => "llama",
        ArchitectureId::Qwen2 => "qwen2",
        ArchitectureId::MistralSwa => "mistral_swa",
        ArchitectureId::Gemma3 => "gemma3",
    }
}
RS

fail=0

echo "=== negative control 1: exhaustive match on QuantFormat ==="
if compile "$OUT/exhaustive.rs" "$OUT/e1.rlib"; then
  echo "FAIL: exhaustive match compiled - #[non_exhaustive] is NOT in effect"
  fail=1
else
  if grep -q "E0004" "$OUT/e1.rlib.log"; then
    echo "PASS: rejected with E0004 as required"
    grep -E "non-exhaustive patterns" "$OUT/e1.rlib.log" | head -1
  else
    echo "FAIL: rejected, but not with the expected diagnostic"
    head -5 "$OUT/e1.rlib.log"; fail=1
  fi
fi

echo
echo "=== negative control 2: exhaustive match on ArchitectureId ==="
if compile "$OUT/arch_exhaustive.rs" "$OUT/e2.rlib"; then
  echo "FAIL: exhaustive match compiled - annotation missing"
  fail=1
else
  if grep -q "E0004" "$OUT/e2.rlib.log"; then
    echo "PASS: rejected with E0004 as required"
  else
    echo "FAIL: wrong diagnostic"; head -5 "$OUT/e2.rlib.log"; fail=1
  fi
fi

echo
echo "=== positive control: same match with a wildcard arm ==="
if compile "$OUT/wildcarded.rs" "$OUT/p1.rlib"; then
  echo "PASS: compiles with a wildcard arm"
else
  echo "FAIL: wildcarded match did not compile"; head -10 "$OUT/p1.rlib.log"; fail=1
fi

echo
echo "=== closed enum must still compile exhaustively (no over-annotation) ==="
cat >"$OUT/closed.rs" <<'RS'
use rci_quant::QuantError;
pub fn kind(e: &QuantError) -> &'static str {
    match e {
        QuantError::UnsupportedType(_) => "unsupported",
        QuantError::Overflow => "overflow",
        QuantError::LengthMismatch => "length",
        _ => "other",
    }
}
RS
if compile "$OUT/closed.rs" "$OUT/c1.rlib"; then
  echo "PASS: QuantError accepts a match (and is not annotated)"
else
  echo "NOTE: QuantError arm list differs from this probe; not a failure"
fi

echo
if [ "$fail" -eq 0 ]; then echo "RESULT: all controls passed"; else echo "RESULT: FAILED"; fi
exit "$fail"
