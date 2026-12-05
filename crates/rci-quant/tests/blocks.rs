use rci_quant::{QuantFormat, QuantMatrix};

#[test]
fn block_decoding_matches_rows_and_rejects_indices_without_writes() {
    for (format, block_bytes) in [(QuantFormat::Q4_0, 18), (QuantFormat::Q8_0, 34)] {
        let mut bytes = vec![0u8; 4 * block_bytes];
        for block in bytes.chunks_exact_mut(block_bytes) {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[2..].fill(0x21);
        }
        let matrix = QuantMatrix::new(format, 2, 64, &bytes).unwrap();
        let mut row = [0.; 64];
        matrix.decode_row(1, &mut row).unwrap();
        let mut decoded = [7.; 32];
        matrix.decode_block(1, 1, &mut decoded).unwrap();
        assert_eq!(decoded, row[32..]);
        assert!(matrix.decode_block(2, 0, &mut decoded).is_err());
        assert!(matrix.decode_block(0, 2, &mut decoded).is_err());
        assert_eq!(decoded, row[32..]);
    }
}
