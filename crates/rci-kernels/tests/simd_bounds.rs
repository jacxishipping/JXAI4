//! Guard-page proof that the SIMD row dots stay inside their payload.
//!
//! The NEON Q8_0 kernel once read 4 bytes past the last block of the last row:
//! a loop strided 4 lanes but `vld1_s8` loads 8 bytes. Every value-comparison
//! test passed anyway, because the surplus bytes were loaded and discarded —
//! they never reached the result. Neither native execution nor qemu-user faults
//! on a heap over-read, so the bug was invisible to both.
//!
//! This test places the payload so its last byte is the last byte of a page,
//! with the next page mapped `PROT_NONE`. Any read past the end faults, and the
//! fault is the assertion. It therefore tests a property the differential tests
//! structurally cannot: that the loads never leave the payload.

use rci_kernels::simd;

/// One read-guarded buffer: `len` bytes ending exactly at a page boundary, with
/// the following page unmapped for reads.
struct Guarded {
    base: *mut u8,
    len: usize,
    region: usize,
}

impl Guarded {
    fn new(len: usize) -> Self {
        // SAFETY: standard mmap/mprotect use. The mapping is anonymous, private
        // and sized to whole pages, with a trailing guard page made unreadable.
        // The returned pointer is owned by this struct and freed on drop.
        unsafe {
            let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
            assert!(len > 0, "guard test needs a non-empty payload");
            // Round the payload up to whole pages, then add one guard page.
            let data_pages = len.div_ceil(page);
            let data_bytes = data_pages * page;
            let region = data_bytes + page;
            let base = libc::mmap(
                std::ptr::null_mut(),
                region,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(base, libc::MAP_FAILED, "mmap failed");
            let base = base as *mut u8;
            // The page after the payload becomes a guard page: any access faults.
            assert_eq!(
                libc::mprotect(
                    base.add(data_bytes) as *mut libc::c_void,
                    page,
                    libc::PROT_NONE
                ),
                0,
                "mprotect failed"
            );
            // Payload sits flush against the guard page, so its last byte is the
            // last readable byte before the barrier.
            let start = base.add(data_bytes - len);
            std::ptr::write_bytes(start, 0, len);
            Self {
                base: start,
                len,
                region,
            }
        }
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: points at `len` initialised bytes inside a live mapping.
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` excludes concurrent aliasing.
        unsafe { std::slice::from_raw_parts_mut(self.base, self.len) }
    }
}

impl Drop for Guarded {
    fn drop(&mut self) {
        // SAFETY: unmaps the exact region created in `new`, recovered from the
        // payload pointer and the known length.
        unsafe {
            libc::munmap(self.base as *mut libc::c_void, self.region);
        }
    }
}

/// Fill `payload` with the given format's blocks and a varying scale, then time
/// nothing — the point is that reading it must not fault.
fn q8_payload(bytes: &mut [u8]) {
    for (index, block) in bytes.chunks_exact_mut(34).enumerate() {
        block[..2].copy_from_slice(&[0x00, if index % 2 == 0 { 0x38 } else { 0xb4 }]);
        for (offset, value) in block[2..].iter_mut().enumerate() {
            *value = (index * 37 + offset * 13) as u8;
        }
    }
}

fn q4_payload(bytes: &mut [u8]) {
    for (index, block) in bytes.chunks_exact_mut(18).enumerate() {
        block[..2].copy_from_slice(&[0x00, if index % 2 == 0 { 0x38 } else { 0xb4 }]);
        for (offset, value) in block[2..].iter_mut().enumerate() {
            *value = (index * 37 + offset * 13) as u8;
        }
    }
}

#[test]
fn q8_row_dot_reads_stay_inside_the_payload() {
    if !simd::available() {
        return;
    }
    // Several widths so the last block is not always at the same page offset.
    for columns in [32usize, 64, 96, 896, 4864] {
        let len = columns / 32 * 34;
        let mut guarded = Guarded::new(len);
        q8_payload(guarded.as_mut_slice());
        let activations: Vec<f32> = (0..columns).map(|i| (i % 17) as f32 / 8.).collect();
        // Reaching the assertion at all means no load crossed the guard page.
        let value = simd::q8_row_dot(guarded.as_slice(), &activations).unwrap();
        assert!(value.is_finite(), "columns {columns}: {value}");
    }
}

#[test]
fn q4_row_dot_reads_stay_inside_the_payload() {
    if !simd::available() {
        return;
    }
    for columns in [32usize, 64, 96, 896, 4864] {
        let len = columns / 32 * 18;
        let mut guarded = Guarded::new(len);
        q4_payload(guarded.as_mut_slice());
        let activations: Vec<f32> = (0..columns).map(|i| (i % 17) as f32 / 8.).collect();
        let value = simd::q4_row_dot(guarded.as_slice(), &activations).unwrap();
        assert!(value.is_finite(), "columns {columns}: {value}");
    }
}

/// The activation slice is the other allocation the kernels read. Guard its end
/// too, since an 8-lane load on a 4-lane stride would over-read there instead.
#[test]
fn row_dot_activation_reads_stay_inside_the_slice() {
    if !simd::available() {
        return;
    }
    for columns in [32usize, 96, 896] {
        let payload_len = columns / 32 * 34;
        let mut payload = vec![0u8; payload_len];
        q8_payload(&mut payload);
        // Activations flush against a guard page, exactly `columns` f32 wide.
        let byte_len = columns * std::mem::size_of::<f32>();
        let mut guarded = Guarded::new(byte_len);
        {
            let bytes = guarded.as_mut_slice();
            for (index, lane) in bytes.chunks_exact_mut(4).enumerate() {
                let value = (index % 17) as f32 / 8.;
                lane.copy_from_slice(&value.to_ne_bytes());
            }
        }
        // SAFETY: the mapping holds exactly `columns` f32 values, 4-byte aligned
        // because the payload is placed at a page offset divisible by 4.
        let activations: &[f32] = unsafe {
            std::slice::from_raw_parts(guarded.as_slice().as_ptr() as *const f32, columns)
        };
        let value = simd::q8_row_dot(&payload, activations).unwrap();
        assert!(value.is_finite(), "columns {columns}: {value}");
    }
}
