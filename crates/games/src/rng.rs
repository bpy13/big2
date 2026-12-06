//! Random numbers that are the same on every platform (plan Task 72).
//!
//! The server replays a phone's rated deal to check it, so a seed must give the same
//! bot moves on a phone (32-bit WebAssembly) and on the server (64-bit). Two things in
//! `rand` 0.8 break that: `SmallRng` is xoshiro256++ on 64-bit targets but
//! xoshiro128++ on 32-bit ones, and `gen_range` over `usize` draws 64 bits on 64-bit
//! targets but 32 bits on 32-bit ones. [`PortableRng`] and [`random_index`] are the
//! 64-bit behaviour on every target, so native play draws exactly what it drew before.

use rand::Rng;
use rand_core::impls::fill_bytes_via_next;
use rand_core::le::read_u64_into;
use rand_core::{Error, RngCore, SeedableRng};

/// xoshiro256++ (Blackman and Vigna), the generator behind `rand` 0.8's `SmallRng` on
/// 64-bit targets: same seeding (`seed_from_u64` and `from_seed`), same stream. Use it
/// wherever a draw can reach a bot's move; `SmallRng` differs on wasm32.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortableRng {
    s: [u64; 4],
}

impl SeedableRng for PortableRng {
    type Seed = [u8; 32];

    fn from_seed(seed: [u8; 32]) -> PortableRng {
        if seed.iter().all(|&x| x == 0) {
            return splitmix_seeded(0);
        }
        let mut s = [0; 4];
        read_u64_into(&seed, &mut s);
        PortableRng { s }
    }
    // `seed_from_u64` is rand_core's default (PCG32 into `from_seed`), as `SmallRng`'s.
}

/// The all-zero seed's replacement, as `rand` 0.8's xoshiro256++ (SplitMix64).
fn splitmix_seeded(mut state: u64) -> PortableRng {
    const PHI: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut s = [0; 4];
    for x in &mut s {
        state = state.wrapping_add(PHI);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        *x = z ^ (z >> 31);
    }
    PortableRng { s }
}

impl RngCore for PortableRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        fill_bytes_via_next(self, dest);
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Error> {
        self.fill_bytes(dest);
        Ok(())
    }
}

/// A uniform index in `0..n` (`n > 0`), drawn as 64 bits on every target: the same
/// number `rng.gen_range(0..n)` gives on a 64-bit target. (`slice.choose` and
/// `shuffle` are portable already: they draw 32 bits everywhere.)
#[inline]
pub fn random_index<R: Rng + ?Sized>(rng: &mut R, n: usize) -> usize {
    rng.gen_range(0..n as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;

    /// On this (64-bit) target the stream is `SmallRng`'s, so native play is unchanged.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn same_stream_as_small_rng_on_64_bit() {
        for seed in [0, 1, 7, 0xB3_11EF, u64::MAX] {
            let mut a = PortableRng::seed_from_u64(seed);
            let mut b = SmallRng::seed_from_u64(seed);
            for n in 1..200usize {
                assert_eq!(a.next_u64(), b.next_u64());
                assert_eq!(a.next_u32(), b.next_u32());
                assert_eq!(random_index(&mut a, n), b.gen_range(0..n));
                assert_eq!(a.gen::<f64>(), b.gen::<f64>());
            }
        }
        assert_eq!(
            PortableRng::from_seed([0; 32]).next_u64(),
            SmallRng::from_seed([0; 32]).next_u64()
        );
    }

    /// The xoshiro256++ reference values (`rand` 0.8's own test).
    #[test]
    fn reference_values() {
        let mut seed = [0u8; 32];
        for (i, v) in [1u8, 2, 3, 4].iter().enumerate() {
            seed[i * 8] = *v;
        }
        let mut rng = PortableRng::from_seed(seed);
        for e in [41943041u64, 58720359, 3588806011781223, 3591011842654386] {
            assert_eq!(rng.next_u64(), e);
        }
    }
}
