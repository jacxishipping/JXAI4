#![no_main]
#![deny(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use rci_quant::{kquant, OwnedQuantMatrix, QuantFormat, QuantMatrix};

// Fuzz retained weight decoding, the path an untrusted checkpoint reaches.
//
// Two properties matter most and neither is obvious from reading the code:
//
//  1. Validation must reject before writing. A quantized block's FP16 scale can
//     be arbitrary bytes, so non-finite scales must be caught at construction
//     rather than producing NaN weights that silently poison the rest of a
//     forward pass.
//  2. The length arithmetic must not overflow. Row bytes are a product of
//     dimensions and block size, and a crafted header can ask for sizes that
//     wrap usize.
//
// The K-quant decoders take a fixed 256-element output and index by constant, so
// they are fuzzed for absence of panics on arbitrary 144/210-byte blocks.
fuzz_target!(|data: &[u8]| {
    if data.len() > 65_536 {
        return;
    }
    // --- K-quant super-block decoders -------------------------------------
    // These are total functions over an exactly-sized slice: any byte pattern
    // must decode without panicking. Dimensions come from the format, not the
    // input, so there is no length arithmetic to get wrong.
    if data.len() >= kquant::Q4_K_BLOCK_BYTES {
        let mut out = [0f32; kquant::SUPER_BLOCK_ELEMENTS];
        kquant::decode_q4_k(&data[..kquant::Q4_K_BLOCK_BYTES], &mut out);
    }
    if data.len() >= kquant::Q6_K_BLOCK_BYTES {
        let mut out = [0f32; kquant::SUPER_BLOCK_ELEMENTS];
        kquant::decode_q6_k(&data[..kquant::Q6_K_BLOCK_BYTES], &mut out);
    }
    // --- Retained matrix validation ---------------------------------------
    // Derive dimensions from the input so the fuzzer can explore the length
    // arithmetic rather than only the payload.
    let columns = (data.len() % 512) as usize;
    let rows = ((data.len() / 512) % 8) as usize;
    for format in [
        QuantFormat::Q4_0,
        QuantFormat::Q8_0,
        QuantFormat::F16,
        QuantFormat::BF16,
    ] {
        match QuantMatrix::new(format, rows, columns, data) {
            Ok(matrix) => {
                // A matrix that validates must be internally consistent: every
                // row payload must be exactly row_bytes long, so block
                // arithmetic cannot run past the retained bytes.
                let mut row = vec![0f32; matrix.columns()];
                for index in 0..matrix.rows() {
                    let payload = matrix
                        .row_payload(index)
                        .expect("validated row index must resolve");
                    assert_eq!(
                        payload.len(),
                        format.row_bytes(matrix.columns()).expect("validated width"),
                        "row payload length disagrees with row_bytes"
                    );
                    matrix
                        .decode_row(index, &mut row)
                        .expect("validated row must decode");
                }
                // Out-of-range access must be an error, never a panic from
                // slicing.
                assert!(matrix.row_payload(rows).is_err());
                assert!(matrix.decode_row(rows, &mut row).is_err());
                // Embeddings must validate the whole token list before writing.
                let tokens: Vec<u32> = data
                    .iter()
                    .take(4)
                    .map(|&b| u32::from(b))
                    .collect();
                let mut embedding = vec![0f32; tokens.len() * matrix.columns()];
                let _ = matrix.embedding(&tokens, &mut embedding);
            }
            Err(_) => continue,
        }
    }
    // --- Ownership path with a payload budget ------------------------------
    // Admission must be enforced on the real allocation, so a rejected budget
    // must never yield a matrix.
    let budget = u64::try_from(data.len() / 2).unwrap_or(0);
    let _ = OwnedQuantMatrix::from_vec(QuantFormat::Q8_0, rows, columns, data.to_vec(), budget);
});
