//! Linear and robust IMF fits. Python owns the buffers and the research table.

mod direct;
mod linear;
mod newton;

use std::{mem::size_of, slice};

const GRID: usize = 4097;
type Table = [[f64; 3]; GRID];

struct Fit<'a> {
    weights: &'a [f64],
    table: Option<&'a Table>,
    h: f64,
    max_iter: u64,
    tol: f64,
}

#[derive(Default)]
struct Stats {
    iterations: u64,
    delta: f64,
    unfinished: usize,
    fallbacks: u64,
    score: f64,
}

// NumPy's contiguous float64 reduction order matters when a score rounds to zero.
fn pairwise(row: &[f64], weights: &[f64], term: &impl Fn(f64, f64) -> (f64, f64)) -> (f64, f64) {
    if row.len() > 128 {
        let half = (row.len() / 2) & !7;
        let (a, b) = pairwise(&row[..half], &weights[..half], term);
        let (c, d) = pairwise(&row[half..], &weights[half..], term);
        return (a + c, b + d);
    }
    let mut sums = [0.0; 8];
    let mut slopes = [0.0; 8];
    let (rows, tail) = row.as_chunks::<8>();
    let (blocks, tail_w) = weights.as_chunks::<8>();
    for (ys, ws) in rows.iter().zip(blocks) {
        for j in 0..8 {
            let (s, g) = term(ys[j], ws[j]);
            sums[j] += s;
            slopes[j] += g;
        }
    }
    let reduce = |v: [f64; 8]| ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    let (mut s, mut g) = (reduce(sums), reduce(slopes));
    for (&y, &w) in tail.iter().zip(tail_w) {
        let (a, b) = term(y, w);
        s += a;
        g += b;
    }
    (s, g)
}

impl Fit<'_> {
    fn evaluate<const SLOPE: bool>(&self, row: &[f64], x: f64) -> (f64, f64) {
        let Some(table) = self.table else {
            return pairwise(row, self.weights, &|y, w| {
                let (score, slope) = direct::evaluate::<SLOPE>(y - x, self.h);
                (w * score, if SLOPE { w * slope } else { 0.0 })
            });
        };
        pairwise(row, self.weights, &|y, w| {
            let r = y - x;
            let position = ((r / self.h + 8.0).max(0.0) * 256.0).min(4096.0);
            // The integer bound lets LLVM vectorize without per-lane bounds traps.
            let j = (position as usize).min(GRID - 1);
            let [base, delta, slope] = table[j];
            let score = base + (position - j as f64) * delta;
            let derivative = if SLOPE && r.abs() <= 8.0 * self.h {
                w * slope
            } else {
                0.0
            };
            (w * score, derivative)
        })
    }

    fn gd(&self, samples: &[f64], stride: usize, step: f64, out: &mut [f64], stats: &mut Stats) {
        let width = self.weights.len();
        let windows = samples.windows(width).step_by(stride);
        let mut scratch = vec![0.0; width];
        let mut limits = Vec::with_capacity(out.len());
        for (i, (row, x)) in windows.clone().zip(out.iter_mut()).enumerate() {
            if i == 0 || stride != 1 {
                scratch.copy_from_slice(row);
                scratch.sort_unstable_by(f64::total_cmp);
            } else {
                // A sliding window changes just one entry of the sorted sample.
                let old = samples[i - 1];
                let new = row[width - 1];
                scratch.remove(scratch.partition_point(|&v| v < old));
                scratch.insert(scratch.partition_point(|&v| v < new), new);
            }
            *x = scratch[width / 2];
            limits.push((scratch[0], scratch[width - 1]));
        }
        let mut changes = vec![0.0; out.len()];
        for iteration in 1..=self.max_iter {
            let mut largest: f64 = 0.0;
            stats.iterations = iteration;
            stats.delta = 0.0;
            stats.score = 0.0;
            for (i, row) in windows.clone().enumerate() {
                let x = out[i];
                let score = self.evaluate::<false>(row, x).0;
                let next = (x + step * score).clamp(limits[i].0, limits[i].1);
                changes[i] = (next - x).abs();
                stats.delta = stats.delta.max(changes[i]);
                stats.score = stats.score.max(score.abs());
                largest = largest.max(next.abs());
                out[i] = next;
            }
            // Research GD stops the whole chunk at one shared threshold.
            let threshold = self.tol * (1.0 + largest);
            if stats.delta <= threshold || iteration == self.max_iter {
                stats.unfinished = changes.iter().filter(|&&d| d > threshold).count();
                break;
            }
        }
    }
}

/// Solver 0 uses GD, solver 1 Newton. Weights are normalized by the caller.
/// The table holds interleaved scores, differences and slopes, or is empty for direct fits.
///
/// # Safety
/// All buffers must be aligned and valid for their declared lengths in doubles.
/// The two output buffers must be writable and disjoint from all other buffers.
#[no_mangle]
pub unsafe extern "C" fn pimf_fit(
    samples: *const f64,
    sample_len: usize,
    stride: u64,
    weights: *const f64,
    width: usize,
    table: *const f64,
    table_len: usize,
    h: f64,
    step: f64,
    max_iter: u64,
    tol: f64,
    solver: u32,
    out: *mut f64,
    rows: usize,
    stats: *mut f64,
    stats_len: usize,
) -> i32 {
    let Ok(stride) = usize::try_from(stride) else {
        return 0;
    };
    if samples.is_null()
        || weights.is_null()
        || table.is_null()
        || out.is_null()
        || stats.is_null()
        || rows == 0
        || width == 0
        || stride == 0
        || stats_len != 5
        || (table_len != 0 && table_len != GRID * 3)
        || sample_len > isize::MAX as usize / size_of::<f64>()
        || (rows - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(width))
            != Some(sample_len)
        || solver > 1
        || (solver == 0 && (width & 1 == 0 || step <= 0.0))
        || max_iter == 0
        || !h.is_finite()
        || h <= 0.0
        || !tol.is_finite()
        || tol <= 0.0
    {
        return 0;
    }
    let (samples, weights, table, out, stats) = unsafe {
        (
            slice::from_raw_parts(samples, sample_len),
            slice::from_raw_parts(weights, width),
            (table_len != 0).then(|| &*table.cast::<Table>()),
            slice::from_raw_parts_mut(out, rows),
            slice::from_raw_parts_mut(stats, 5),
        )
    };
    if !samples.iter().all(|v| v.is_finite())
        || !weights.iter().all(|w| w.is_finite())
        || !step.is_finite()
        || (table.is_none() && !(std::f64::consts::SQRT_2 * h).is_finite())
    {
        return -1;
    }
    let fit = Fit {
        weights,
        table,
        h,
        max_iter,
        tol,
    };
    let mut result = Stats::default();
    if solver == 0 {
        fit.gd(samples, stride, step, out, &mut result);
    } else {
        for (row, x) in samples.windows(width).step_by(stride).zip(out.iter_mut()) {
            let Some(root) = fit.newton(row, &mut result) else {
                return -1;
            };
            *x = root;
        }
    }
    if !out.iter().all(|v| v.is_finite()) || !result.delta.is_finite() || !result.score.is_finite()
    {
        return -1;
    }
    stats.copy_from_slice(&[
        result.iterations as f64,
        result.delta,
        result.unfinished as f64,
        result.fallbacks as f64,
        result.score,
    ]);
    1
}

#[test]
fn eight_lane_reduction_keeps_the_recursive_split_and_tail() {
    let mut row = [0.0; 129];
    row[0] = 1e20;
    row[1] = 1.0;
    row[8] = -1e20;
    row[64] = 1e20;
    row[128] = -1e20;
    let (sum, count) = pairwise(&row, &[1.0; 129], &|y, w| (y, w));
    assert_eq!((sum, count), (1.0, 129.0));
}
