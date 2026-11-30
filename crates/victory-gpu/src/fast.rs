//! A cheap hash for the maps and sets on the paths every draw and every
//! step of a submission takes.
//!
//! The standard library's maps hash with SipHash, which stands up to keys
//! chosen by an attacker and costs some twenty nanoseconds for a dozen
//! bytes. The keys here are our own: view records, addresses, slot
//! numbers. A sampling profile of the world found four to five percent of
//! each recording thread's time in that hash (`VICTORY_PROFILE`).
//!
//! This is the multiply-and-rotate hash compilers use for the same job
//! (FxHash): a word at a time, rotated in and multiplied by a constant,
//! with one more mixing step at the end so that every bit of the result
//! depends on every word of the key.

use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub(crate) struct Fx(u64);

const K: u64 = 0x517c_c1b7_2722_0a95;

impl Fx {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(K);
    }
}

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            self.add(u64::from_le_bytes([word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7]]));
        }
        let rest = words.remainder();
        if !rest.is_empty() {
            let mut word = [0u8; 8];
            word[..rest.len()].copy_from_slice(rest);
            // (With the length: "ab" and "ab\0" differ.)
            self.add(u64::from_le_bytes(word) ^ (rest.len() as u64) << 56);
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(u64::from(n));
    }

    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.add(u64::from(n));
    }

    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.add(u64::from(n));
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.add(n);
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        // A last mix: after the multiplications alone a key's high words
        // reach only the result's high bits, and a table indexes by the
        // low ones.
        let h = self.0 ^ self.0 >> 33;
        let h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^ h >> 33
    }
}

pub(crate) type Build = BuildHasherDefault<Fx>;
pub(crate) type Map<K, V> = std::collections::HashMap<K, V, Build>;
#[cfg(windows)]
pub(crate) type Set<K> = std::collections::HashSet<K, Build>;

#[cfg(test)]
mod tests {
    use super::Map;
    use std::hash::{BuildHasher, Hash, Hasher};

    /// Keys of the kinds the maps hold spread over a table: records that
    /// differ in one word, addresses a page apart, small numbers.
    #[test]
    fn like_keys_spread() {
        let hash = |key: &dyn Fn(&mut super::Fx)| {
            let mut h = super::Build::default().build_hasher();
            key(&mut h);
            h.finish()
        };
        for shift in [0u32, 7, 16, 32, 57] {
            let mut slots = std::collections::HashSet::new();
            for i in 0..4096u32 {
                let record = [0x4549_5676u32, i, 1];
                let h = hash(&|h| record.hash(h));
                slots.insert((h >> shift) & 0xfff);
            }
            // (4,096 keys into 4,096 slots fill about 63 % of them at
            // random; from bit 57 on there are 128 values to take.)
            let enough = if shift == 57 { 120 } else { 2000 };
            assert!(slots.len() > enough, "records, bits from {shift}: {}", slots.len());
            let mut slots = std::collections::HashSet::new();
            for i in 0..4096usize {
                let key = (0x7ff6_0000_0000usize + i * 0x1_0000, 0x40usize, 0usize);
                let h = hash(&|h| key.hash(h));
                slots.insert((h >> shift) & 0xfff);
            }
            assert!(slots.len() > enough, "addresses, bits from {shift}: {}", slots.len());
        }
    }

    /// The maps and sets behave as the standard ones.
    #[test]
    fn maps_and_sets_hold_what_they_are_given() {
        let mut map: Map<[u32; 3], usize> = Map::default();
        let mut set: std::collections::HashSet<(usize, usize, usize), super::Build> = Default::default();
        for i in 0..10_000u32 {
            map.insert([7, i, i / 3], i as usize);
            set.insert((i as usize * 4096, 16, 3));
        }
        assert_eq!(map.len(), 10_000);
        assert_eq!(set.len(), 10_000);
        for i in 0..10_000u32 {
            assert_eq!(map.get(&[7, i, i / 3]), Some(&(i as usize)));
            assert!(set.contains(&(i as usize * 4096, 16, 3)));
        }
        assert!(!map.contains_key(&[8, 0, 0]));
        // A string's bytes with a remainder, and the same with a zero byte more.
        let h = |bytes: &[u8]| {
            let mut h = super::Build::default().build_hasher();
            h.write(bytes);
            h.finish()
        };
        assert_ne!(h(b"abc"), h(b"abc\0"));
    }
}
