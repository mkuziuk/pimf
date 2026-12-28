use super::{pairwise, Fit, Stats};

fn middle(lo: f64, hi: f64) -> f64 {
    if hi - lo <= 2.0 * (1.0 + lo.abs().min(hi.abs())) && lo.is_finite() && hi.is_finite() {
        return 0.5 * lo + 0.5 * hi;
    }
    // Halve float64 ranks for brackets spanning many orders of magnitude.
    let rank = |bits: i64| if bits < 0 { i64::MIN - bits } else { bits };
    let a = rank(lo.to_bits() as i64);
    let b = rank(hi.to_bits() as i64);
    let m = (a >> 1) + (b >> 1) + (a & b & 1);
    f64::from_bits(rank(m) as u64)
}

impl Fit<'_> {
    fn weighted_median(&self, row: &[f64]) -> Option<f64> {
        let mut ordered: Vec<_> = row
            .iter()
            .copied()
            .zip(self.weights.iter().copied())
            .collect();
        // Partial selection is faster for wide windows. Near an exact half,
        // rounding can affect the decision, so reproduce the sorted sum below.
        let margin = 2.0 * row.len() as f64 * f64::EPSILON;
        let mut target = 0.5;
        let mut rest = ordered.as_mut_slice();
        while !rest.is_empty() {
            let (left, pivot, right) =
                rest.select_nth_unstable_by(rest.len() / 2, |a, b| a.0.total_cmp(&b.0));
            let (y, w) = *pivot;
            let below: f64 = left.iter().map(|p| p.1).sum();
            if (target - below).abs() <= margin || (target - below - w).abs() <= margin {
                break;
            }
            if target < below {
                rest = left;
            } else if target < below + w {
                return Some(y);
            } else {
                target -= below + w;
                rest = right;
            }
        }
        ordered.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut mass = 0.0;
        let mut tied = false;
        for pair in ordered.windows(2) {
            let (y, weight) = pair[0];
            mass += weight;
            if y == pair[1].0 {
                tied |= weight != pair[1].1;
            } else if tied && (mass - 0.5).abs() <= row.len() as f64 * f64::EPSILON {
                // NumPy's argsort can reorder tied weights and round across 1/2.
                return None;
            } else if mass >= 0.5 {
                return Some(y);
            }
        }
        Some(ordered.last()?.0)
    }

    pub(super) fn newton(&self, row: &[f64], stats: &mut Stats) -> Option<f64> {
        let (mut lo, mut hi) = row
            .iter()
            .fold((row[0], row[0]), |(lo, hi), &y| (lo.min(y), hi.max(y)));
        if lo == hi {
            return Some(lo);
        }
        let mut x = pairwise(row, self.weights, &|y, w| (y * w, 0.0))
            .0
            .clamp(lo, hi);
        if !x.is_finite() {
            x = self.weighted_median(row)?;
        }
        let score_at = |v| self.evaluate::<false>(row, v).0;
        let (mut previous, mut older) = (hi - lo, hi - lo);
        let mut delta = 0.0;
        let mut done = false;
        let mut known = None;
        let mut iterations = 0;
        while !done && iterations < self.max_iter {
            iterations += 1;
            let (mut score, mut slope) = self.evaluate::<true>(row, x);
            if score == 0.0 {
                delta = 0.0;
                let eps = self.tol * (1.0 + x.abs());
                let left = score_at(x - eps);
                let right = score_at(x + eps);
                if lo >= hi || (left != 0.0 && right != 0.0) {
                    done = true;
                    known = Some(score);
                    break;
                }
                // Both edges of a zero interval share the original iteration cap.
                let (mut zl, mut zr) = (x, x);
                loop {
                    let left = middle(lo, zl);
                    let right = middle(zr, hi);
                    if score_at(left) > 0.0 {
                        lo = left;
                    } else {
                        zl = left;
                    }
                    if score_at(right) < 0.0 {
                        hi = right;
                    } else {
                        zr = right;
                    }
                    let next = 0.5 * zl + 0.5 * zr;
                    delta = (next - x).abs();
                    x = next;
                    stats.fallbacks += 2;
                    done = (zl - lo).max(hi - zr) <= self.tol * (1.0 + zl.abs().max(zr.abs()));
                    if done || iterations == self.max_iter {
                        break;
                    }
                    iterations += 1;
                }
                break;
            }
            if iterations == 1 && slope == 0.0 {
                x = self.weighted_median(row)?;
                (score, slope) = self.evaluate::<true>(row, x);
            }
            if score > 0.0 {
                lo = x;
            } else if score < 0.0 {
                hi = x;
            }
            let step = if slope > 0.0 && slope.is_finite() {
                score / slope
            } else {
                f64::INFINITY
            };
            let mut next = x + step;
            done = hi - lo <= self.tol * (1.0 + lo.abs().max(hi.abs()))
                && lo.is_finite()
                && hi.is_finite();
            if done {
                next = 0.5 * lo + 0.5 * hi;
            } else if !next.is_finite() || next < lo || next > hi || step.abs() >= 0.5 * older {
                next = middle(lo, hi);
                stats.fallbacks += 1;
            }
            let eps = self.tol * (1.0 + next.abs());
            if !done && (next - x).abs() <= eps {
                let left = next - eps;
                let right = next + eps;
                // Only lookup scores are nonincreasing even after rounding.
                let at_next = self.table.map(|_| score_at(next));
                let (ls, rs) = if let Some(s) = at_next {
                    let ls = if left.is_finite() && (s > 0.0 || (score > 0.0 && left <= x)) {
                        1.0
                    } else {
                        score_at(left)
                    };
                    let rs = if right.is_finite() && (s < 0.0 || (score < 0.0 && right >= x)) {
                        -1.0
                    } else {
                        score_at(right)
                    };
                    (ls, rs)
                } else {
                    (score_at(left), score_at(right))
                };
                if ls > 0.0 && rs < 0.0 {
                    known = at_next;
                    done = true;
                } else {
                    if rs > 0.0 {
                        lo = lo.max(right);
                    } else if ls > 0.0 {
                        lo = lo.max(left);
                    }
                    if ls < 0.0 {
                        hi = hi.min(left);
                    } else if rs < 0.0 {
                        hi = hi.min(right);
                    }
                    next = if ls == 0.0 {
                        left
                    } else if rs == 0.0 {
                        right
                    } else {
                        stats.fallbacks += 1;
                        middle(lo, hi)
                    };
                }
            }
            delta = (next - x).abs();
            older = previous;
            previous = delta;
            x = next;
        }
        stats.iterations = stats.iterations.max(iterations);
        stats.delta = stats.delta.max(delta);
        stats.unfinished += usize::from(!done);
        stats.score = stats.score.max(known.unwrap_or_else(|| score_at(x)).abs());
        Some(x)
    }
}

#[test]
fn wide_brackets_split_by_rank() {
    let largest = f64::MAX;
    assert_eq!(middle(-largest, largest), 0.0);
    assert_eq!(middle(0.0, largest).to_bits(), largest.to_bits() >> 1);
    assert_eq!(middle(-1.0, 0.5), -0.25);
}

#[test]
fn median_uses_sorted_weights_near_half_and_defers_ambiguous_ties() {
    let median = |row: [f64; 4], weights: [f64; 4]| {
        let fit = Fit {
            weights: &weights,
            table: None,
            h: 1.0,
            max_iter: 100,
            tol: 1e-12,
        };
        fit.weighted_median(&row)
    };
    assert_eq!(
        median([0.0, 1e30, -0.5, 0.25], [0.3, 0.15, 0.2, 0.35]),
        Some(0.0)
    );
    let y = [0.0, 0.0, 0.0, 1e30];
    assert_eq!(median(y, [0.1, 0.15, 0.25, 0.5]), None);
    assert_eq!(median(y, [0.1, 0.2, 0.3, 0.4]), Some(0.0));
    assert_eq!(median(y, [0.25; 4]), Some(0.0));
}
