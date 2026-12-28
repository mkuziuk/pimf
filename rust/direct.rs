use std::f64::consts::{FRAC_2_PI, SQRT_2};
use std::{mem::size_of, slice};

// Abramowitz–Stegun 7.1.26, in the same operation order as pimf._erf.
pub(super) fn evaluate<const SLOPE: bool>(r: f64, h: f64) -> (f64, f64) {
    let x = r / (SQRT_2 * h);
    let ax = x.abs();
    let z = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * z - 1.453152027) * z + 1.421413741) * z - 0.284496736) * z
        + 0.254829592)
        * z;
    let score = if x == 0.0 {
        0.0
    } else {
        x.signum() * (1.0 - poly * (-(ax * ax)).exp())
    };
    let slope = if SLOPE {
        let u = r / h;
        (FRAC_2_PI.sqrt() * (-0.5 * (u * u)).exp()) / h
    } else {
        0.0
    };
    (score, slope)
}

/// # Safety
/// All buffers must be aligned and valid for their declared lengths in doubles.
/// The two output buffers must be writable and disjoint from all other buffers.
#[no_mangle]
pub unsafe extern "C" fn pimf_direct(
    residuals: *const f64,
    n: usize,
    h: f64,
    scores: *mut f64,
    nscores: usize,
    slopes: *mut f64,
    nslopes: usize,
) -> i32 {
    if residuals.is_null()
        || scores.is_null()
        || slopes.is_null()
        || n != nscores
        || n != nslopes
        || n > isize::MAX as usize / size_of::<f64>()
        || !h.is_finite()
        || h <= 0.0
    {
        return 0;
    }
    let residuals = unsafe { slice::from_raw_parts(residuals, n) };
    let scores = unsafe { slice::from_raw_parts_mut(scores, n) };
    let slopes = unsafe { slice::from_raw_parts_mut(slopes, n) };
    for (i, &r) in residuals.iter().enumerate() {
        (scores[i], slopes[i]) = evaluate::<true>(r, h);
    }
    1
}

#[test]
fn direct_score_is_odd_and_zero_at_the_origin() {
    assert_eq!(evaluate::<true>(0.0, 0.2).0, 0.0);
    for r in [1e-12, 0.1, 0.2, 1e30] {
        let (score, slope) = evaluate::<true>(r, 0.2);
        assert_eq!(evaluate::<true>(-r, 0.2), (-score, slope));
        assert_eq!(evaluate::<false>(r, 0.2).0, score);
    }
}
