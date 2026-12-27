//! Exponential reconnect backoff with jitter.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::time::Duration;

/// Exponential backoff with "equal jitter", used between reconnect attempts.
///
/// Attempt `n` (0-based, counted since the last [`reset`](Backoff::reset)) waits a uniformly
/// random time in `[c/2, c]` where `c = min(max, initial * 2^n)`. The random half spreads
/// reconnects of many cameras that lost the network at the same moment (no thundering herd at
/// the NVR), the deterministic half guarantees a minimum pause. Delays never exceed `max`.
#[derive(Debug, Clone)]
pub struct Backoff {
    initial_ms: u64,
    max_ms: u64,
    attempt: u32,
    rng: u64,
}

impl Backoff {
    /// Smallest accepted initial delay; smaller values (including 0) are raised to this so a
    /// misconfiguration can never turn the reconnect loop into a busy loop.
    pub const MIN_INITIAL_MS: u64 = 100;

    /// Backoff starting at `initial_ms` and capped at `max_ms`, seeded randomly.
    pub fn new(initial_ms: u64, max_ms: u64) -> Self {
        Self::with_seed(initial_ms, max_ms, random_seed())
    }

    /// Like [`new`](Backoff::new) with a fixed jitter seed (reproducible delays, for tests).
    pub fn with_seed(initial_ms: u64, max_ms: u64, seed: u64) -> Self {
        let initial_ms = initial_ms.max(Self::MIN_INITIAL_MS);
        Self {
            initial_ms,
            max_ms: max_ms.max(initial_ms),
            attempt: 0,
            rng: seed,
        }
    }

    /// Upper bound of the delay of attempt `attempt`: `min(max, initial * 2^attempt)`.
    pub fn ceiling_ms(&self, attempt: u32) -> u64 {
        let factor = 1u64.checked_shl(attempt.min(63)).unwrap_or(u64::MAX);
        self.initial_ms.saturating_mul(factor).min(self.max_ms)
    }

    /// Delay before the next attempt; advances the attempt counter.
    pub fn next_delay(&mut self) -> Duration {
        let ceiling = self.ceiling_ms(self.attempt);
        self.attempt = self.attempt.saturating_add(1);
        let floor = ceiling / 2;
        let span = ceiling - floor + 1;
        Duration::from_millis(floor + self.next_u64() % span)
    }

    /// Starts over at the initial delay (call after a healthy session).
    pub fn reset(&mut self) {
        self.attempt = 0;
    }

    /// Number of delays handed out since the last reset.
    pub fn attempt(&self) -> u32 {
        self.attempt
    }

    /// SplitMix64: tiny, fast, statistically good enough for jitter.
    fn next_u64(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Per-process random seed without an RNG dependency: std's `RandomState` keys are random
/// and every instance gets distinct keys.
fn random_seed() -> u64 {
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(0x5EED);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delays_grow_exponentially_within_equal_jitter_bounds() {
        let mut b = Backoff::with_seed(1000, 30_000, 42);
        let expected_ceilings = [1000, 2000, 4000, 8000, 16_000, 30_000, 30_000, 30_000];
        for (n, &ceiling) in expected_ceilings.iter().enumerate() {
            assert_eq!(b.ceiling_ms(n as u32), ceiling);
            let d = b.next_delay().as_millis() as u64;
            assert!(d >= ceiling / 2 && d <= ceiling, "attempt {n}: {d} not in [{}, {ceiling}]", ceiling / 2);
        }
        assert_eq!(b.attempt(), expected_ceilings.len() as u32);
    }

    #[test]
    fn never_exceeds_max_even_after_many_attempts() {
        let mut b = Backoff::with_seed(500, 7_000, 7);
        for _ in 0..200 {
            assert!(b.next_delay() <= Duration::from_millis(7_000));
        }
        assert_eq!(b.ceiling_ms(u32::MAX), 7_000);
    }

    #[test]
    fn reset_starts_over() {
        let mut b = Backoff::with_seed(1000, 30_000, 1);
        for _ in 0..6 {
            b.next_delay();
        }
        b.reset();
        assert_eq!(b.attempt(), 0);
        assert!(b.next_delay() <= Duration::from_millis(1000));
    }

    #[test]
    fn zero_or_inverted_bounds_are_sanitised() {
        let mut b = Backoff::with_seed(0, 0, 3);
        let d = b.next_delay();
        assert!(d >= Duration::from_millis(Backoff::MIN_INITIAL_MS / 2));
        assert!(d <= Duration::from_millis(Backoff::MIN_INITIAL_MS));
        let mut inverted = Backoff::with_seed(5000, 10, 3);
        assert!(inverted.next_delay() <= Duration::from_millis(5000));
        assert_eq!(inverted.ceiling_ms(10), 5000);
    }

    #[test]
    fn jitter_varies_and_is_reproducible_per_seed() {
        let delays = |seed| {
            let mut b = Backoff::with_seed(10_000, 10_000, seed);
            (0..32).map(|_| b.next_delay()).collect::<Vec<_>>()
        };
        let a = delays(99);
        assert_eq!(a, delays(99));
        assert_ne!(a, delays(100));
        let distinct: std::collections::HashSet<_> = a.iter().collect();
        assert!(distinct.len() > 16, "jitter should spread delays: {distinct:?}");
    }

    #[test]
    fn random_seeds_differ() {
        assert_ne!(random_seed(), random_seed());
    }
}
