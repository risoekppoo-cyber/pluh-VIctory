//! The rounds of [`super::wide`] on AVX2, for processors without AVX-512
//! (most of the slower ones): the 16 lanes are two registers of eight
//! 32-bit elements, the masks are bits in a `u16` as there, and the bucket
//! search, 16-bit reciprocal division and symbol delivery all run across
//! all 16 lanes in a single 256-bit register (in `_mm256_packus_epi32` lane
//! order). Before this such processors ran [`super::lanes`], one lane step
//! at a time, at a fifth to a tenth of the speed.
//!
//! The same rounds as [`super::lanes`], step for step: the same records,
//! the same bytes taken, the same error at the same round. On by
//! `VICTORY_BCPACK_FAST=1` ([`super::fast::unpack`]).

use std::arch::x86_64::*;

use super::wide::each;
use super::{BUCKETS, Error, LOW, ROUND_BYTES, Tables};

/// Whether this processor has what [`lanes`] needs.
pub(super) fn available() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| is_x86_feature_detected!("avx2"))
}

/// [`super::lanes`] with input `src`, if this processor has AVX2. `records`
/// arrive zeroed (records are written ahead of being whole; on an error what
/// is left is what [`super::lanes`] leaves in zeroed records).
pub(super) fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Option<Result<(), Error>> {
    if !available()
        || widths.len() > 16
        || !matches!(per, 1 | 2)
        || records.len() != blocks * widths.len() * per
    {
        return None;
    }
    // SAFETY: the processor has the features (`available`).
    Some(unsafe { run(t, widths, per, blocks, src, records) })
}

/// Sixteen 32-bit lanes: 0-7, then 8-15.
#[derive(Clone, Copy)]
struct V(__m256i, __m256i);

/// Element-wise operations on both halves.
macro_rules! both {
    ($(fn $name:ident($($arg:ident),*) = $op:ident;)*) => {$(
        #[inline]
        #[target_feature(enable = "avx2")]
        fn $name($($arg: V),*) -> V {
            V($op($($arg.0),*), $op($($arg.1),*))
        }
    )*};
}

both! {
    fn add(a, b) = _mm256_add_epi32;
    fn and(a, b) = _mm256_and_si256;
    fn or(a, b) = _mm256_or_si256;
    fn eq(a, b) = _mm256_cmpeq_epi32;
    fn max_u(a, b) = _mm256_max_epu32;
}

#[inline]
#[target_feature(enable = "avx2")]
fn splat(v: u32) -> V {
    let v = _mm256_set1_epi32(v as i32);
    V(v, v)
}

#[inline]
#[target_feature(enable = "avx2")]
fn shr16(a: V) -> V {
    V(_mm256_srli_epi32::<16>(a.0), _mm256_srli_epi32::<16>(a.1))
}

#[inline]
#[target_feature(enable = "avx2")]
fn shr24(a: V) -> V {
    V(_mm256_srli_epi32::<24>(a.0), _mm256_srli_epi32::<24>(a.1))
}

#[inline]
#[target_feature(enable = "avx2")]
fn shl8(a: V) -> V {
    V(_mm256_slli_epi32::<8>(a.0), _mm256_slli_epi32::<8>(a.1))
}

/// `b` in the lanes `m` (all ones) holds, `a` in the others.
#[inline]
#[target_feature(enable = "avx2")]
fn blend(a: V, b: V, m: V) -> V {
    V(
        _mm256_blendv_epi8(a.0, b.0, m.0),
        _mm256_blendv_epi8(a.1, b.1, m.1),
    )
}

/// `a` where `m` is clear, zero where it is set.
#[inline]
#[target_feature(enable = "avx2")]
fn clear(m: V, a: V) -> V {
    V(_mm256_andnot_si256(m.0, a.0), _mm256_andnot_si256(m.1, a.1))
}

/// Precomputed 8-lane 32-bit masks for every 8-bit bitmask (`spread` becomes
/// two L1 loads instead of six vector ALU ops).
#[repr(C, align(32))]
struct SpreadTable([[u32; 8]; 256]);

const SPREAD: SpreadTable = {
    let mut table = [[0u32; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut j = 0usize;
        while j < 8 {
            table[m][j] = if (m >> j) & 1 != 0 { u32::MAX } else { 0 };
            j += 1;
        }
        m += 1;
    }
    SpreadTable(table)
};

/// A bit a lane: all ones in a lane whose bit is set.
#[inline]
#[target_feature(enable = "avx2")]
fn spread(m: u16) -> V {
    // SAFETY: 32-byte aligned, indexed by `u8` in `0..256`.
    unsafe {
        V(
            _mm256_load_si256(SPREAD.0.as_ptr().add(usize::from(m & 0xff)).cast()),
            _mm256_load_si256(SPREAD.0.as_ptr().add(usize::from(m >> 8)).cast()),
        )
    }
}

/// The lanes whose element is all ones (the top bit decides), a bit a lane.
#[inline]
#[target_feature(enable = "avx2")]
fn mask(v: V) -> u16 {
    let lo = _mm256_movemask_ps(_mm256_castsi256_ps(v.0)) as u16;
    let hi = _mm256_movemask_ps(_mm256_castsi256_ps(v.1)) as u16;
    lo | hi << 8
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(row: &[u32; 16]) -> V {
    // SAFETY: 16 elements, read as two halves of eight.
    unsafe {
        V(
            _mm256_loadu_si256(row.as_ptr().cast()),
            _mm256_loadu_si256(row.as_ptr().add(8).cast()),
        )
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn store(v: V) -> [u32; 16] {
    let mut row = [0u32; 16];
    // SAFETY: 16 elements, written as two halves of eight.
    unsafe {
        _mm256_storeu_si256(row.as_mut_ptr().cast(), v.0);
        _mm256_storeu_si256(row.as_mut_ptr().add(8).cast(), v.1);
    }
    row
}

/// Per mask of eight lanes, the byte each takes of the round's bytes: the
/// lanes set take them in order, the others none (0x80, which a shuffle
/// makes zero).
const EXPAND: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut m = 0;
    while m < 256 {
        let (mut word, mut k, mut j) = (0u64, 0u64, 0);
        while j < 8 {
            let byte = if m & 1 << j != 0 {
                k += 1;
                k - 1
            } else {
                0x80
            };
            word |= byte << (8 * j);
            j += 1;
        }
        table[m] = word;
        m += 1;
    }
    table
};

/// Precomputed 8-lane byte masks (`0x00` or `0xff` per lane) for every 8-bit
/// bitmask: builds a 16-byte mask for `_mm_blendv_epi8` in two scalar loads.
const SPREAD8: [u64; 256] = {
    let mut table = [0u64; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut word = 0u64;
        let mut j = 0usize;
        while j < 8 {
            if (m >> j) & 1 != 0 {
                word |= 0xffu64 << (8 * j);
            }
            j += 1;
        }
        table[m] = word;
        m += 1;
    }
    table
};

/// Sixteen byte masks (`0x00` or `0xff`) for `_mm_blendv_epi8`.
#[inline]
#[target_feature(enable = "avx2")]
fn spread_u8(m: u16) -> __m128i {
    _mm_set_epi64x(
        SPREAD8[usize::from(m >> 8)] as i64,
        SPREAD8[usize::from(m & 0xff)] as i64,
    )
}

/// The first bytes of `src`, one to each lane of `got` in order (as
/// AVX-512's expanding load), zero in the others, packed into 16 bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn expand_bytes(src: &[u8], got: u16) -> __m128i {
    let word = if src.len() >= 8 {
        // SAFETY: `src.len() >= 8`.
        unsafe { std::ptr::read_unaligned(src.as_ptr().cast::<u64>()) }
    } else {
        let mut eight = [0u8; 8];
        eight[..src.len()].copy_from_slice(src);
        u64::from_le_bytes(eight)
    };
    let bytes = _mm_cvtsi64_si128(word as i64);
    // The upper lanes' bytes come after those of the lower ones (adding
    // to 0x80 keeps the top bit that makes a byte zero).
    let before = u64::from((got & 0xff).count_ones()) * 0x0101_0101_0101_0101;
    let control = _mm_set_epi64x(
        EXPAND[usize::from(got >> 8)].wrapping_add(before) as i64,
        EXPAND[usize::from(got & 0xff)] as i64,
    );
    _mm_shuffle_epi8(bytes, control)
}

/// Widens 16 unsigned bytes in an XMM register to two 8-lane `u32` YMMs.
#[inline]
#[target_feature(enable = "avx2")]
fn widen_u8(bytes: __m128i) -> V {
    V(
        _mm256_cvtepu8_epi32(bytes),
        _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(bytes)),
    )
}

/// Per lane, its model's buckets in 16 bits, the lanes in the order
/// `_mm256_packus_epi32` leaves two registers of 32-bit lanes in (0-3, 8-11,
/// 4-7, 12-15), so that a slot of each lane is compared and divided in one
/// register:
/// - `below[k]`: bucket `k + 1`'s first slot less one, top bit flipped
///   (65535 for a bucket the model lacks: no slot reaches it);
/// - `start[k]`: bucket `k + 1`'s first slot (0 where unused: never taken);
/// - `freq[k]`: bucket `k`'s frequency (bucket 0's less one);
/// - `recip[k]`: 16-bit unsigned reciprocal of `freq[k + 1]` (`0xffff` when
///   `freq == 1`, else `65536 / freq`), for exact 16-bit division via
///   `_mm256_mulhi_epu16` plus one conditional correction step.
#[derive(Default)]
#[repr(C, align(32))]
struct Columns {
    below: [[u16; 16]; BUCKETS - 1],
    start: [[u16; 16]; BUCKETS - 1],
    freq: [[u16; 16]; BUCKETS],
    recip: [[u16; 16]; BUCKETS - 1],
}

impl Columns {
    fn set(&mut self, j: usize, t: &Tables, model: u8) {
        let m = usize::from(model);
        // Where `packus` puts lane j.
        let at = (j & 3) | (j & 4) << 1 | (j & 8) >> 1;
        self.freq[0][at] = t.freq[m][0].wrapping_sub(1) as u16;
        for k in 1..BUCKETS {
            let start = t.start[m][k];
            let freq = t.freq[m][k];
            self.below[k - 1][at] = ((start - 1) as u16) ^ 0x8000;
            self.start[k - 1][at] = start as u16;
            self.freq[k][at] = freq as u16;
            self.recip[k - 1][at] = if freq <= 1 {
                0xffff
            } else {
                (65536 / freq) as u16
            };
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load16(row: &[u16; 16]) -> __m256i {
    // SAFETY: 32-byte aligned array of 16 `u16` elements.
    unsafe { _mm256_load_si256(row.as_ptr().cast()) }
}

/// 16-bit lanes in `packus` order with explicit upper 16-bit words (`hi`) back
/// to two registers of 32-bit lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn widen_with_hi(lo: __m256i, hi: __m256i) -> V {
    V(_mm256_unpacklo_epi16(lo, hi), _mm256_unpackhi_epi16(lo, hi))
}

/// Exact 16-bit × 16-bit -> 32-bit unsigned multiply across all 16 lanes in
/// `packus` order, returning two 32-bit registers in natural lane order
/// (0-7, 8-15). Replaces two slow 32-bit `_mm256_mullo_epi32` calls.
#[inline]
#[target_feature(enable = "avx2")]
fn mul_u16_to_u32(a16: __m256i, b16: __m256i) -> V {
    let lo16 = _mm256_mullo_epi16(a16, b16);
    let hi16 = _mm256_mulhi_epu16(a16, b16);
    V(
        _mm256_unpacklo_epi16(lo16, hi16),
        _mm256_unpackhi_epi16(lo16, hi16),
    )
}

/// The lowest `n` bits set in `mask` (what `_pdep_u32((1 << n) - 1, mask)`
/// gives, without BMI2's PDEP, which some of these processors run in
/// microcode).
#[inline]
fn lowest(mask: u16, n: u32) -> u16 {
    // (n is 8 but at the stream's end: a loop the branch predictor learns.)
    let mut rest = mask;
    for _ in 0..n {
        rest &= rest.wrapping_sub(1);
    }
    mask & !rest
}

/// Sixteen 16-bit symbols (below 256) in `packus` order -> 16 bytes in
/// natural lane order (0..15).
#[inline]
#[target_feature(enable = "avx2")]
fn bytes16(v: __m256i) -> __m128i {
    let words = _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
    _mm_packus_epi16(
        _mm256_castsi256_si128(words),
        _mm256_extracti128_si256::<1>(words),
    )
}

/// Writes block `block`'s record: `first` the symbols of each lane as 16
/// bytes in natural lane order (and with two a block, `second` after each),
/// the `n` lanes' of them; the bytes after the record (the next one's,
/// written later) may be written too.
#[inline]
#[target_feature(enable = "avx2")]
fn put_bytes(records: &mut [u8], block: usize, n: usize, first: __m128i, second: Option<__m128i>) {
    let ptr = records.as_mut_ptr();
    let len = records.len();
    match second {
        None => {
            let at = block * n;
            if at + 16 <= len {
                // SAFETY: `at + 16 <= records.len()`.
                unsafe { _mm_storeu_si128(ptr.add(at).cast(), first) };
            } else {
                let mut row = [0u8; 16];
                // SAFETY: 16 bytes.
                unsafe { _mm_storeu_si128(row.as_mut_ptr().cast(), first) };
                records[at..at + n].copy_from_slice(&row[..n]);
            }
        }
        Some(second) => {
            let (lo, hi) = (
                _mm_unpacklo_epi8(first, second),
                _mm_unpackhi_epi8(first, second),
            );
            let at = block * 2 * n;
            if at + 32 <= len {
                // SAFETY: `at + 32 <= records.len()`.
                unsafe {
                    _mm_storeu_si128(ptr.add(at).cast(), lo);
                    _mm_storeu_si128(ptr.add(at + 16).cast(), hi);
                }
            } else {
                let mut row = [0u8; 32];
                // SAFETY: 32 bytes.
                unsafe {
                    _mm_storeu_si128(row.as_mut_ptr().cast(), lo);
                    _mm_storeu_si128(row.as_mut_ptr().add(16).cast(), hi);
                }
                records[at..at + 2 * n].copy_from_slice(&row[..2 * n]);
            }
        }
    }
}

#[target_feature(enable = "avx2")]
fn run(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    if per == 1 {
        run_per::<1>(t, widths, blocks, src, records)
    } else {
        run_per::<2>(t, widths, blocks, src, records)
    }
}

#[target_feature(enable = "avx2")]
fn run_per<const PER: usize>(
    t: &Tables,
    widths: &[u8],
    blocks: usize,
    src: &[u8],
    records: &mut [u8],
) -> Result<(), Error> {
    let n = widths.len();
    let valid = ((1u32 << n) - 1) as u16;
    let stride = n * PER;
    // Header state, per lane.
    let mut phase = [0u8; 16];
    let mut width = [0u8; 16];
    width[..n].copy_from_slice(widths);
    let (mut long, mut reset, mut payload) = (0u16, 0u16, 0u16);
    let mut columns = Columns::default();
    for j in 0..16 {
        columns.set(j, t, 0);
    }
    // The rest, as vectors and masks (a bit a lane).
    let zero = splat(0);
    let zero16 = _mm256_setzero_si256();
    let all_ones16 = _mm256_cmpeq_epi16(zero16, zero16);
    let above = splat(LOW + 1);
    let slots = splat(0xffff);
    let sign16 = _mm256_set1_epi16(i16::MIN);
    // Bucket `b` -> base symbol (`0` for bucket 0, `2^(b-1)` for `1..=8`).
    let base_lut = _mm256_setr_epi8(
        0, 1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, -128, 0,
        0, 0, 0, 0, 0, 0,
    );
    let (mut x, mut left) = (zero, zero);
    let mut latch = _mm_setzero_si128();
    // Delivered and held symbols stay packed as 16 bytes in natural lane order
    // (128-bit XMM registers, zero `spread16`/`bytes16(row16)` overhead).
    let (mut out_b, mut row_b, mut pair_b) = (
        _mm_setzero_si128(),
        _mm_setzero_si128(),
        _mm_setzero_si128(),
    );
    let (mut latched, mut held, mut need, mut stalled, mut done) = (0u16, 0u16, valid, 0u16, 0u16);
    let (mut taken_all, mut pos, mut idle) = (0usize, 0usize, 0u32);
    while pos < blocks * PER {
        let active = !stalled & valid;
        // Lanes in a fragment's payload; the others take header bytes.
        let stepping = active & payload;
        let headers = active & !payload & latched;
        if headers != 0 {
            let mut bytes = [0u8; 16];
            // SAFETY: 16 bytes.
            unsafe { _mm_storeu_si128(bytes.as_mut_ptr().cast(), latch) };
            let mut lefts = store(left);
            for j in each(headers) {
                let bit = 1u16 << j;
                let b = bytes[j];
                latched &= !bit;
                need |= bit;
                match phase[j] {
                    0 => {
                        // The top two bits shrink the alphabet; width >= 3.
                        let group = width[j] - (b >> 6);
                        columns.set(j, t, group * 16 + (b & 15));
                        reset = if b & 0x10 != 0 {
                            reset | bit
                        } else {
                            reset & !bit
                        };
                        long = if b & 0x20 != 0 {
                            long | bit
                        } else {
                            long & !bit
                        };
                        lefts[j] = 0;
                        phase[j] = 1;
                    }
                    1 if long & bit != 0 => {
                        lefts[j] = b.into();
                        phase[j] = 2;
                    }
                    1 => {
                        lefts[j] = u32::from(b) + 1;
                        phase[j] = 3;
                        payload |= bit;
                    }
                    _ => {
                        lefts[j] = (u32::from(b) << 8 | lefts[j]) + 257;
                        phase[j] = 3;
                        payload |= bit;
                    }
                }
            }
            left = load(&lefts);
        }
        // Payload steps: read the latched byte below 2^24, decode above it.
        let step = spread(stepping);
        let reading = and(spread(stepping & latched), eq(shr24(x), zero));
        let read = mask(reading);
        let xr = blend(x, or(shl8(x), widen_u8(latch)), reading);
        // (All ones is -1.)
        left = add(left, reading);
        latched &= !read;
        let more_lanes = clear(eq(left, zero), splat(u32::MAX));
        let more = mask(more_lanes);
        need = (need & !stepping) | (stepping & more & !latched);
        let decoded = and(step, eq(max_u(xr, above), xr));
        let decoding = mask(decoded);

        // Bucket search, exact 16-bit reciprocal division, and symbol decode
        // across all 16 lanes in one 256-bit register. Split into low (0..4)
        // and high (4..8) halves so YMM register pressure stays <= 16 (zero
        // stack spills) and rounds where no lane reaches bucket 5 skip the
        // upper half altogether.
        let slot_raw16 = {
            let s = and(xr, slots);
            _mm256_packus_epi32(s.0, s.1)
        };
        let slot16 = _mm256_xor_si256(slot_raw16, sign16);
        let r0 = _mm256_cmpgt_epi16(slot16, load16(&columns.below[0]));
        let r1 = _mm256_cmpgt_epi16(slot16, load16(&columns.below[1]));
        let r2 = _mm256_cmpgt_epi16(slot16, load16(&columns.below[2]));
        let r3 = _mm256_cmpgt_epi16(slot16, load16(&columns.below[3]));
        let any16 = r0;
        let mut f16 = _mm256_blendv_epi8(
            _mm256_blendv_epi8(load16(&columns.freq[0]), load16(&columns.freq[1]), r0),
            _mm256_blendv_epi8(load16(&columns.freq[2]), load16(&columns.freq[3]), r2),
            r1,
        );
        let mut r16 = _mm256_blendv_epi8(
            _mm256_and_si256(load16(&columns.recip[0]), r0),
            _mm256_blendv_epi8(load16(&columns.recip[1]), load16(&columns.recip[2]), r2),
            r1,
        );
        let mut first16 = _mm256_blendv_epi8(
            _mm256_and_si256(load16(&columns.start[0]), r0),
            _mm256_blendv_epi8(load16(&columns.start[1]), load16(&columns.start[2]), r2),
            r1,
        );
        let mut neg_b = _mm256_add_epi16(_mm256_add_epi16(r0, r1), _mm256_add_epi16(r2, r3));
        if _mm256_testz_si256(r3, r3) == 0 {
            let r4 = _mm256_cmpgt_epi16(slot16, load16(&columns.below[4]));
            let r5 = _mm256_cmpgt_epi16(slot16, load16(&columns.below[5]));
            let r6 = _mm256_cmpgt_epi16(slot16, load16(&columns.below[6]));
            let r7 = _mm256_cmpgt_epi16(slot16, load16(&columns.below[7]));
            let f_hi = _mm256_blendv_epi8(
                _mm256_blendv_epi8(
                    _mm256_blendv_epi8(load16(&columns.freq[4]), load16(&columns.freq[5]), r4),
                    _mm256_blendv_epi8(load16(&columns.freq[6]), load16(&columns.freq[7]), r6),
                    r5,
                ),
                load16(&columns.freq[8]),
                r7,
            );
            let r_hi = _mm256_blendv_epi8(
                _mm256_blendv_epi8(
                    _mm256_blendv_epi8(load16(&columns.recip[3]), load16(&columns.recip[4]), r4),
                    _mm256_blendv_epi8(load16(&columns.recip[5]), load16(&columns.recip[6]), r6),
                    r5,
                ),
                load16(&columns.recip[7]),
                r7,
            );
            let s_hi = _mm256_blendv_epi8(
                _mm256_blendv_epi8(
                    _mm256_blendv_epi8(load16(&columns.start[3]), load16(&columns.start[4]), r4),
                    _mm256_blendv_epi8(load16(&columns.start[5]), load16(&columns.start[6]), r6),
                    r5,
                ),
                load16(&columns.start[7]),
                r7,
            );
            f16 = _mm256_blendv_epi8(f16, f_hi, r3);
            r16 = _mm256_blendv_epi8(r16, r_hi, r3);
            first16 = _mm256_blendv_epi8(first16, s_hi, r3);
            neg_b = _mm256_add_epi16(
                neg_b,
                _mm256_add_epi16(_mm256_add_epi16(r4, r5), _mm256_add_epi16(r6, r7)),
            );
        }
        let bucket16 = _mm256_sub_epi16(zero16, neg_b);

        // Exact unsigned `offset / f` in 16-bit via `mulhi_epu16` + 1-step
        // remainder correction (zero `vdivps`, zero 32-bit `vpmulld`).
        let offset16 = _mm256_sub_epi16(slot_raw16, first16);
        let q0 = _mm256_mulhi_epu16(offset16, r16);
        let rem0 = _mm256_sub_epi16(offset16, _mm256_mullo_epi16(q0, f16));
        let ge = _mm256_cmpeq_epi16(_mm256_min_epu16(rem0, f16), f16);
        let q16 = _mm256_sub_epi16(q0, ge);
        let rem16 = _mm256_sub_epi16(rem0, _mm256_and_si256(ge, f16));
        let base16 = _mm256_shuffle_epi8(base_lut, bucket16);
        let sym16 = _mm256_and_si256(any16, _mm256_add_epi16(base16, q16));

        // `(xr >> 16) * f + rem` using 16x16->32 multiply; blend bucket-0
        // `slot - 1` and bucket-1..8 `rem16` in 16-bit before widening.
        let xr_hi = shr16(xr);
        let xr_hi16 = _mm256_packus_epi32(xr_hi.0, xr_hi.1);
        let prod = mul_u16_to_u32(xr_hi16, f16);
        let rem_b0 = _mm256_add_epi16(slot_raw16, all_ones16);
        let rem_lo16 = _mm256_blendv_epi8(rem_b0, rem16, any16);
        let rem_hi16 = _mm256_andnot_si256(any16, _mm256_cmpeq_epi16(slot_raw16, zero16));
        let next = add(prod, widen_with_hi(rem_lo16, rem_hi16));

        // At exactly 2^24 with bytes left the lane neither reads nor decodes.
        x = blend(x, xr, and(clear(decoded, step), more_lanes));
        x = blend(x, next, decoded);
        out_b = _mm_blendv_epi8(out_b, bytes16(sym16), spread_u8(decoding));
        held |= decoding;
        let ended = stepping & !decoding & !more;
        if ended != 0 {
            // The fragment ends; a byte read in this step does not reach
            // the carried state.
            payload &= !ended;
            for j in each(ended) {
                phase[j] = 0;
            }
            need = (need & !ended) | (ended & !latched);
            x = clear(spread(ended & reset), x);
        }
        // The round's bytes, to the lanes that ask, in lane order.
        let waiting = held & done;
        let asking = need & !waiting & valid;
        let room = (src.len() - taken_all).min(ROUND_BYTES) as u32;
        let got = lowest(asking, room);
        let taken = got.count_ones() as usize;
        if taken != 0 {
            latch = _mm_blendv_epi8(latch, expand_bytes(&src[taken_all..], got), spread_u8(got));
            latched |= got;
            taken_all += taken;
        }
        // A lane that asked after the round's 8 bytes were gone waits.
        let full = u16::from(taken == ROUND_BYTES).wrapping_neg();
        let late = full & !((2u32 << (15 - (got | 1).leading_zeros())) - 1) as u16;
        stalled = ((need & late) | waiting) & valid;
        // The symbols delivered wait in `row_b` (and, the first of a block of
        // two, in `pair_b`) until every lane's is there.
        let deliver = !stalled & held & valid;
        row_b = _mm_blendv_epi8(row_b, out_b, spread_u8(deliver));
        held &= !deliver;
        done |= deliver;
        let complete = done == valid;
        if PER == 1 {
            put_bytes(records, pos, n, row_b, None);
        } else {
            let take_pair = _mm_set1_epi8(i8::from(complete && pos % 2 == 0).wrapping_neg());
            pair_b = _mm_blendv_epi8(pair_b, row_b, take_pair);
            put_bytes(records, pos / 2, n, pair_b, Some(row_b));
        }
        pos += usize::from(complete);
        done &= !u16::from(complete).wrapping_neg();
        let moved = deliver != 0 || complete;
        // Nothing read and nothing delivered for a few rounds: no lane can go on.
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > 3 {
            // What one lane at a time leaves: every symbol delivered, and
            // the zeros it found everywhere else.
            let mut first = [0u8; 16];
            let mut second = [0u8; 16];
            // SAFETY: 16 bytes each.
            unsafe {
                _mm_storeu_si128(first.as_mut_ptr().cast(), pair_b);
                _mm_storeu_si128(second.as_mut_ptr().cast(), row_b);
            }
            let block = pos / PER * stride;
            let end = records.len().min(block + 16 * PER);
            records[block..end].fill(0);
            for j in 0..n {
                if PER == 1 {
                    if done & 1 << j != 0 {
                        records[block + j] = second[j];
                    }
                } else {
                    if pos % 2 == 1 {
                        records[block + 2 * j] = first[j];
                    }
                    if done & 1 << j != 0 {
                        records[block + 2 * j + pos % 2] = second[j];
                    }
                }
            }
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::lowest;

    #[test]
    fn lowest_takes_the_first_set_bits() {
        for mask in 0..=u16::MAX {
            for n in 0..=8u32 {
                let mut want = 0u16;
                let mut left = n;
                for j in 0..16 {
                    if left > 0 && mask & 1 << j != 0 {
                        want |= 1 << j;
                        left -= 1;
                    }
                }
                assert_eq!(lowest(mask, n), want, "{mask:#06x} {n}");
            }
        }
    }
}
