use std::slice::{from_raw_parts, from_raw_parts_mut};

// Only vectorize across rows to preserve each dot product's reduction order.
fn linear<const FUSED: bool>(samples: &[f64], weights: &[f64], out: &mut [f64]) {
    const BLOCK: usize = 32;
    let stop = out.len() / BLOCK * BLOCK;
    let mut blocks = out.chunks_exact_mut(BLOCK);
    for (i, dst) in (&mut blocks).enumerate() {
        let mut sums = [0.; BLOCK];
        for (src, &w) in samples[i * BLOCK..].windows(BLOCK).zip(weights) {
            for j in 0..BLOCK {
                sums[j] = if FUSED {
                    src[j].mul_add(w, sums[j])
                } else {
                    sums[j] + src[j] * w
                };
            }
        }
        dst.copy_from_slice(&sums);
    }
    for (dst, src) in blocks
        .into_remainder()
        .iter_mut()
        .zip(samples[stop..].windows(weights.len()))
    {
        *dst = src.iter().zip(weights).fold(
            0.,
            |s, (&x, &w)| if FUSED { x.mul_add(w, s) } else { s + x * w },
        );
    }
}

/// # Safety
/// Caller provides aligned, valid slices. The output must be disjoint from both inputs.
#[no_mangle]
pub unsafe extern "C" fn pimf_linear(
    samples: *const f64,
    sample_len: usize,
    weights: *const f64,
    width: usize,
    fused: u32,
    out: *mut f64,
    rows: usize,
) -> i32 {
    if fused > 1
        || rows == 0
        || width & 1 == 0
        || sample_len > isize::MAX as usize / 8
        || rows.checked_add(width - 1) != Some(sample_len)
        || samples.is_null()
        || weights.is_null()
        || out.is_null()
    {
        return 0;
    }
    let samples = unsafe { from_raw_parts(samples, sample_len) };
    let weights = unsafe { from_raw_parts(weights, width) };
    let out = unsafe { from_raw_parts_mut(out, rows) };
    if fused == 1 {
        linear::<true>(samples, weights, out);
    } else {
        linear::<false>(samples, weights, out);
    }
    1
}

#[test]
fn blocks_and_tails_follow_the_selected_rounding() {
    // The second product rounds to one before addition only without fusion.
    let samples: Vec<_> = [-1.0, 3.0, 0.0].into_iter().cycle().take(69).collect();
    let weights = [1.0, 1.0 / 3.0, 0.0];
    for n in [1, 31, 32, 33, 64, 67] {
        let mut out = vec![0.0; n];
        for fused in [false, true] {
            if fused {
                linear::<true>(&samples[..n + 2], &weights, &mut out);
            } else {
                linear::<false>(&samples[..n + 2], &weights, &mut out);
            }
            let first = if fused { -2.0_f64.powi(-54) } else { 0.0 };
            for (i, &x) in out.iter().enumerate() {
                assert_eq!(x.to_bits(), [first, 3.0, -1.0 / 3.0][i % 3].to_bits());
            }
        }
    }
}
