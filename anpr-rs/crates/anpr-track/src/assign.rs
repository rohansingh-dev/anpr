//! Minimum-cost bipartite assignment in which rows and columns may stay unmatched.
//!
//! A pair is matched only when its cost is below the caller's `limit`, and the solver
//! minimises `Σ (cost - limit)` over the matched pairs. Unlike a solver that first
//! maximises the number of matches, it never gives up one good match for two mediocre
//! ones, which in a tracker would swap two identities (a new vehicle entering next to a
//! tracked one taking that track, while the tracked vehicle's detection takes a stale
//! one). The Hungarian algorithm (potentials, `O(n² m)`, on the matrix extended with one
//! "unmatched" column per row) solves problems up to [`HUNGARIAN_MAX_CELLS`] cells;
//! larger ones (hostile input, never a real road scene) fall back to greedy-by-cost. Pairs
//! costing [`FORBIDDEN`] are never matched. Buffers are reused between calls, so a steady
//! state allocates nothing.

/// Cost of a pair that must never be matched (also used for every non-finite cost).
pub(crate) const FORBIDDEN: f32 = 1.0e6;

/// Largest `rows x cols` solved with the Hungarian algorithm.
const HUNGARIAN_MAX_CELLS: usize = 40_000;

/// Reusable assignment solver.
#[derive(Debug, Default)]
pub(crate) struct Assigner {
    rows: usize,
    cols: usize,
    /// Row-major `rows x cols` costs.
    costs: Vec<f32>,
    u: Vec<f64>,
    v: Vec<f64>,
    p: Vec<usize>,
    way: Vec<usize>,
    minv: Vec<f64>,
    used: Vec<bool>,
    pairs: Vec<(f32, usize, usize)>,
    row_used: Vec<bool>,
    col_used: Vec<bool>,
}

/// Maps a cost into `0..=FORBIDDEN`; NaN and infinities become [`FORBIDDEN`].
fn clean(cost: f32) -> f32 {
    if cost.is_finite() { cost.clamp(0.0, FORBIDDEN) } else { FORBIDDEN }
}

impl Assigner {
    /// Starts a `rows x cols` problem in which every pair is forbidden.
    pub(crate) fn reset(&mut self, rows: usize, cols: usize) {
        self.rows = rows;
        self.cols = cols;
        self.costs.clear();
        self.costs.resize(rows.saturating_mul(cols), FORBIDDEN);
    }

    /// Allows pair `(row, col)` at `cost` (out-of-range pairs are ignored).
    pub(crate) fn set(&mut self, row: usize, col: usize, cost: f32) {
        if row < self.rows && col < self.cols {
            if let Some(slot) = self.costs.get_mut(row * self.cols + col) {
                *slot = clean(cost);
            }
        }
    }

    fn cost(&self, row: usize, col: usize) -> f32 {
        if row < self.rows && col < self.cols {
            self.costs.get(row * self.cols + col).copied().unwrap_or(FORBIDDEN)
        } else {
            FORBIDDEN
        }
    }

    /// Solves the current problem into `out` as `(row, col)` pairs, sorted by row: each
    /// row and each column at most once, only pairs costing less than `limit`, with the
    /// lowest `Σ (cost - limit)`.
    pub(crate) fn solve(&mut self, limit: f32, out: &mut Vec<(usize, usize)>) {
        out.clear();
        if self.rows == 0 || self.cols == 0 {
            return;
        }
        let limit = if limit.is_finite() { limit.clamp(0.0, FORBIDDEN / 2.0) } else { 0.0 };
        if self.rows.saturating_mul(self.cols) <= HUNGARIAN_MAX_CELLS {
            if !self.hungarian(limit, out) {
                out.clear();
                self.greedy(limit, out);
            }
        } else {
            self.greedy(limit, out);
        }
        out.sort_unstable();
    }

    /// Hungarian algorithm on the (transposed if needed) `n x m` matrix, `n <= m`, extended
    /// with `n` columns costing `limit` (row left unmatched). Returns `false` if the
    /// defensive no-progress check trips (cannot happen with finite costs; the caller then
    /// uses greedy).
    fn hungarian(&mut self, limit: f32, out: &mut Vec<(usize, usize)>) -> bool {
        let transpose = self.rows > self.cols;
        let (n, m) = if transpose { (self.cols, self.rows) } else { (self.rows, self.cols) };
        let width = m + n;
        let cell = |s: &Self, i: usize, j: usize| -> f64 {
            f64::from(if j >= m {
                limit
            } else if transpose {
                s.cost(j, i)
            } else {
                s.cost(i, j)
            })
        };
        reset(&mut self.u, n + 1, 0.0);
        reset(&mut self.v, width + 1, 0.0);
        reset(&mut self.p, width + 1, 0);
        reset(&mut self.way, width + 1, 0);
        for i in 1..=n {
            self.p[0] = i;
            let mut j0 = 0usize;
            reset(&mut self.minv, width + 1, f64::INFINITY);
            reset(&mut self.used, width + 1, false);
            loop {
                self.used[j0] = true;
                let i0 = self.p[j0];
                let mut delta = f64::INFINITY;
                let mut j1 = 0usize;
                for j in 1..=width {
                    if self.used[j] {
                        continue;
                    }
                    let cur = cell(self, i0 - 1, j - 1) - self.u[i0] - self.v[j];
                    if cur < self.minv[j] {
                        self.minv[j] = cur;
                        self.way[j] = j0;
                    }
                    if self.minv[j] < delta {
                        delta = self.minv[j];
                        j1 = j;
                    }
                }
                if j1 == 0 || !delta.is_finite() {
                    return false;
                }
                for j in 0..=width {
                    if self.used[j] {
                        let row = self.p[j];
                        self.u[row] += delta;
                        self.v[j] -= delta;
                    } else {
                        self.minv[j] -= delta;
                    }
                }
                j0 = j1;
                if self.p[j0] == 0 {
                    break;
                }
            }
            loop {
                let j1 = self.way[j0];
                self.p[j0] = self.p[j1];
                j0 = j1;
                if j0 == 0 {
                    break;
                }
            }
        }
        for j in 1..=m {
            let i = self.p[j];
            if i == 0 {
                continue;
            }
            let (row, col) = if transpose { (j - 1, i - 1) } else { (i - 1, j - 1) };
            let c = self.cost(row, col);
            if c < FORBIDDEN && c < limit {
                out.push((row, col));
            }
        }
        true
    }

    /// Greedy: cheapest pair below `limit` first.
    fn greedy(&mut self, limit: f32, out: &mut Vec<(usize, usize)>) {
        self.pairs.clear();
        for row in 0..self.rows {
            for col in 0..self.cols {
                let c = self.cost(row, col);
                if c < FORBIDDEN && c < limit {
                    self.pairs.push((c, row, col));
                }
            }
        }
        self.pairs
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        reset(&mut self.row_used, self.rows, false);
        reset(&mut self.col_used, self.cols, false);
        for &(_, row, col) in &self.pairs {
            let (Some(r), Some(c)) = (self.row_used.get(row), self.col_used.get(col)) else {
                continue;
            };
            if *r || *c {
                continue;
            }
            self.row_used[row] = true;
            self.col_used[col] = true;
            out.push((row, col));
        }
    }
}

/// Clears `buf` and refills it with `len` copies of `value` (keeps the allocation).
fn reset<T: Clone>(buf: &mut Vec<T>, len: usize, value: T) {
    buf.clear();
    buf.resize(len, value);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic PRNG (SplitMix64).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    const LIMIT: f32 = 1.0;

    /// Lowest `Σ (cost - LIMIT)` over valid matchings (exhaustive).
    fn brute(costs: &[Vec<f32>], row: usize, used: &mut Vec<bool>) -> f32 {
        if row == costs.len() {
            return 0.0;
        }
        let mut best = brute(costs, row + 1, used); // row unmatched
        for col in 0..used.len() {
            let c = costs[row][col];
            if used[col] || c >= FORBIDDEN || c >= LIMIT {
                continue;
            }
            used[col] = true;
            let total = c - LIMIT + brute(costs, row + 1, used);
            used[col] = false;
            best = best.min(total);
        }
        best
    }

    fn solve(costs: &[Vec<f32>]) -> Vec<(usize, usize)> {
        let rows = costs.len();
        let cols = costs.first().map_or(0, Vec::len);
        let mut a = Assigner::default();
        a.reset(rows, cols);
        for (r, row) in costs.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                a.set(r, c, v);
            }
        }
        let mut out = Vec::new();
        a.solve(LIMIT, &mut out);
        out
    }

    /// Checks the matching and returns its `Σ (cost - LIMIT)`.
    fn check_valid(costs: &[Vec<f32>], out: &[(usize, usize)]) -> f32 {
        let mut rows = std::collections::HashSet::new();
        let mut cols = std::collections::HashSet::new();
        let mut total = 0.0;
        for &(r, c) in out {
            assert!(rows.insert(r) && cols.insert(c), "duplicate in {out:?}");
            assert!(costs[r][c] < FORBIDDEN && costs[r][c] < LIMIT, "disallowed pair returned");
            total += costs[r][c] - LIMIT;
        }
        total
    }

    #[test]
    fn hungarian_is_optimal_on_random_small_problems() {
        let mut rng = Rng(7);
        for _ in 0..400 {
            let rows = rng.below(6) as usize;
            let cols = rng.below(6) as usize;
            // Costs up to 1.3: some pairs are allowed by the gate but not worth matching.
            let costs: Vec<Vec<f32>> = (0..rows)
                .map(|_| {
                    (0..cols)
                        .map(|_| if rng.below(3) == 0 { FORBIDDEN } else { 1.3 * rng.unit() })
                        .collect()
                })
                .collect();
            let out = solve(&costs);
            let got = check_valid(&costs, &out);
            let want = brute(&costs, 0, &mut vec![false; cols]);
            assert!((got - want).abs() < 1e-4, "{costs:?} -> {out:?}: {got} vs {want}");
        }
    }

    #[test]
    fn a_good_match_is_not_traded_for_two_mediocre_ones() {
        // Track 0 fits detection 0 well; matching both detections would need the swap
        // (0,1) + (1,0). Maximising the number of matches would pick it; this does not.
        let costs = vec![vec![0.1, 0.7], vec![0.75, FORBIDDEN]];
        assert_eq!(solve(&costs), vec![(0, 0)]);
        // When the alternative pairs are good too, both are matched.
        let costs = vec![vec![0.1, 0.3], vec![0.35, FORBIDDEN]];
        assert_eq!(solve(&costs), vec![(0, 1), (1, 0)]);
        // Pairs at or above the limit are never matched.
        assert!(solve(&[vec![1.0, 1.2]]).is_empty());
    }

    #[test]
    fn global_optimum_beats_greedy_choice() {
        // Greedy would take (0,0)=0.1 and then be forced into (1,1)=0.9; optimum is 0.4+0.3.
        let costs = vec![vec![0.1, 0.4], vec![0.3, 0.9]];
        assert_eq!(solve(&costs), vec![(0, 1), (1, 0)]);
    }

    #[test]
    fn non_finite_costs_are_forbidden() {
        let costs = vec![vec![f32::NAN, 0.5], vec![f32::INFINITY, -3.0]];
        let mut a = Assigner::default();
        a.reset(2, 2);
        for (r, row) in costs.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                a.set(r, c, v);
            }
        }
        a.set(9, 9, 0.0); // out of range: ignored
        let mut out = Vec::new();
        a.solve(LIMIT, &mut out);
        // Only column 1 is usable; the negative cost is clamped to 0 and wins.
        assert_eq!(out, vec![(1, 1)]);
    }

    #[test]
    fn empty_and_rectangular_problems() {
        assert!(solve(&[]).is_empty());
        assert!(solve(&[vec![], vec![]]).is_empty());
        let wide = vec![vec![0.9, 0.2, 0.5]];
        assert_eq!(solve(&wide), vec![(0, 1)]);
        let tall = vec![vec![0.9], vec![0.2], vec![0.5]];
        assert_eq!(solve(&tall), vec![(1, 0)]);
    }

    #[test]
    fn large_problems_use_greedy_and_stay_valid() {
        let n = 260; // 67600 cells > HUNGARIAN_MAX_CELLS
        let mut rng = Rng(11);
        let costs: Vec<Vec<f32>> = (0..n)
            .map(|_| (0..n).map(|_| if rng.below(4) == 0 { rng.unit() } else { FORBIDDEN }).collect())
            .collect();
        let out = solve(&costs);
        check_valid(&costs, &out);
        assert!(!out.is_empty());
        // Diagonal-only problem: greedy finds the perfect matching.
        let diag: Vec<Vec<f32>> = (0..n)
            .map(|r| (0..n).map(|c| if r == c { 0.5 } else { FORBIDDEN }).collect())
            .collect();
        assert_eq!(solve(&diag).len(), n);
    }
}
