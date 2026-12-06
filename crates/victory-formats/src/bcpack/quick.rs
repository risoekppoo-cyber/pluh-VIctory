//! Fast block resolution and packing for all six BCPack formats
//! (`VICTORY_BCPACK_FAST=1`, [`super::fast::unpack`]), producing the exact
//! same bytes as [`super::decode`] and [`super::fast`].
//!
//! Techniques:
//! - Lookup tables for 4-bit/8-bit bit interleaving (`references`, BC6H
//!   `wide`) and BC7/BC6H nibble-pair decoding (`NIBBLES_I8`);
//! - Compact stack-allocated history rings (no per-request heap allocation);
//! - SWAR `u64`/`u128` parallel residual addition and bit-packing for BC1,
//!   BC3, BC4 and BC5 (zero inner pixel loops, zero carry between lanes);
//! - 8-bit left-aligned index resolution (`[i8; 16]`, bit-identical to 16-bit
//!   `add_index` because all BC6H/BC7 index widths are 2..=4 bits) and SWAR
//!   2/3/4-bit index packing for BC6H and BC7.

use super::*;

/// Spreads a 4-bit value into even bits of a `u8` (for `references`).
const SPREAD4: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut v = 0usize;
    while v < 16 {
        t[v] = ((v & 1) | ((v & 2) << 1) | ((v & 4) << 2) | ((v & 8) << 3)) as u8;
        v += 1;
    }
    t
};

/// Spreads an 8-bit value into even bits of a `u16` (for BC6H `wide`).
const SPREAD8: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut v = 0usize;
    while v < 256 {
        t[v] = (SPREAD4[v & 15] as u16) | ((SPREAD4[v >> 4] as u16) << 8);
        v += 1;
    }
    t
};

#[inline(always)]
fn fast_references_paired(s: &[u8]) -> (usize, usize) {
    let d = SPREAD4[usize::from(s[0] & 15)] | (SPREAD4[usize::from(s[1] & 15)] << 1);
    let ix = SPREAD4[usize::from(s[2] & 15)] | (SPREAD4[usize::from(s[3] & 15)] << 1);
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

#[inline(always)]
fn fast_references_single(s: &[u8]) -> (usize, usize) {
    let (d, ix) = (s[0], s[1]);
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

#[inline(always)]
fn zz8(v: u8) -> u8 {
    (v >> 1) ^ (v & 1).wrapping_neg()
}

/// Maps a 2x2 quad byte (4 packed 2-bit pixels `(p0, p1, p4, p5)`) to a
/// `u64` with those pixels in bytes `0, 1, 4, 5` (matching `quads` for `q=0`).
const QUAD_EXPAND: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut v = 0usize;
    while v < 256 {
        let p0 = (v & 3) as u64;
        let p1 = ((v >> 2) & 3) as u64;
        let p4 = ((v >> 4) & 3) as u64;
        let p5 = ((v >> 6) & 3) as u64;
        t[v] = p0 | (p1 << 8) | (p4 << 32) | (p5 << 40);
        v += 1;
    }
    t
};

/// Maps a 3-bit pair byte `(v & 7, v >> 4 & 7)` to two packed bytes in `u16`.
const PAIR_EXPAND: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut v = 0usize;
    while v < 256 {
        t[v] = (v & 7) as u16 | (((v >> 4) & 7) as u16) << 8;
        v += 1;
    }
    t
};

#[inline(always)]
fn expand_quads(rank: &[u8; 256], s: &[u8]) -> u128 {
    let lo = QUAD_EXPAND[usize::from(rank[usize::from(s[0])])]
        | (QUAD_EXPAND[usize::from(rank[usize::from(s[1])])] << 16);
    let hi = QUAD_EXPAND[usize::from(rank[usize::from(s[2])])]
        | (QUAD_EXPAND[usize::from(rank[usize::from(s[3])])] << 16);
    u128::from(lo) | (u128::from(hi) << 64)
}

#[inline(always)]
fn expand_pairs(rank: &[u8; 64], s: &[u8]) -> u128 {
    let mut lo = 0u64;
    lo |= u64::from(PAIR_EXPAND[usize::from(rank[usize::from(s[0] & 63)])]);
    lo |= u64::from(PAIR_EXPAND[usize::from(rank[usize::from(s[1] & 63)])]) << 16;
    lo |= u64::from(PAIR_EXPAND[usize::from(rank[usize::from(s[2] & 63)])]) << 32;
    lo |= u64::from(PAIR_EXPAND[usize::from(rank[usize::from(s[3] & 63)])]) << 48;
    let mut hi = 0u64;
    hi |= u64::from(PAIR_EXPAND[usize::from(rank[usize::from(s[4] & 63)])]);
    hi |= u64::from(PAIR_EXPAND[usize::from(rank[usize::from(s[5] & 63)])]) << 16;
    hi |= u64::from(PAIR_EXPAND[usize::from(rank[usize::from(s[6] & 63)])]) << 32;
    hi |= u64::from(PAIR_EXPAND[usize::from(rank[usize::from(s[7] & 63)])]) << 48;
    u128::from(lo) | (u128::from(hi) << 64)
}

/// Packs 8 bytes (each holding a 2-bit value `0..=3`) into 16 bits.
#[inline(always)]
fn pack_8x2(v: u64) -> u32 {
    let v = (v | (v >> 6)) & 0x000f_000f_000f_000f;
    let v = (v | (v >> 12)) & 0x0000_00ff_0000_00ff;
    ((v | (v >> 24)) & 0xffff) as u32
}

/// Packs 8 bytes (each holding a 3-bit value `0..=7`) into 24 bits.
#[inline(always)]
fn pack_8x3(v: u64) -> u64 {
    let v = (v | (v >> 5)) & 0x003f_003f_003f_003f;
    let v = (v | (v >> 10)) & 0x0000_0fff_0000_0fff;
    (v | (v >> 20)) & 0x00ff_ffff
}

/// Packs 8 bytes (each holding a 4-bit value `0..=15`) into 32 bits.
#[inline(always)]
fn pack_8x4(v: u64) -> u32 {
    let v = (v | (v >> 4)) & 0x00ff_00ff_00ff_00ff;
    let v = (v | (v >> 8)) & 0x0000_ffff_0000_ffff;
    ((v | (v >> 16)) & 0xffff_ffff) as u32
}

const ONES16: u128 = 0x0101_0101_0101_0101_0101_0101_0101_0101;
const MASK2_16: u128 = 0x0303_0303_0303_0303_0303_0303_0303_0303;
const MASK3_16: u128 = 0x0707_0707_0707_0707_0707_0707_0707_0707;
/// BC1/BC3 color endpoint masks for `[5, 6, 5, 5, 6, 5]` in bytes `0..6`.
const BC1_EP_MASK: u64 = 0x0000_1f3f_1f1f_3f1f;

/// Converts 16 BC1 indices (`0..=3` in bytes of `ix`) to 32 packed BC1 code
/// bits using SWAR (`BC1_CODE = [0, 2, 3, 1]`).
#[inline(always)]
fn pack_bc1_indices(ix: u128) -> u32 {
    let hi_bit = (ix >> 1) & ONES16;
    let lo_bit = ix & ONES16;
    let codes = ((lo_bit ^ hi_bit) << 1) | hi_bit;
    pack_8x2(codes as u64) | (pack_8x2((codes >> 64) as u64) << 16)
}

/// Converts 16 BC4 indices (`0..=7` in bytes of `ix`) to 48 packed BC4 code
/// bits shifted to bits `16..64` (`BC4_CODE = [0, 2, 3, 4, 5, 6, 7, 1]`).
#[inline(always)]
fn pack_bc4_indices(ix: u128) -> u64 {
    let nz = (ix | (ix >> 1) | (ix >> 2)) & ONES16;
    let seven = ix & (ix >> 1) & (ix >> 2) & ONES16;
    let codes = (ix.wrapping_add(nz) & MASK3_16) | seven;
    (pack_8x3(codes as u64) << 16) | (pack_8x3((codes >> 64) as u64) << 40)
}

#[inline(always)]
fn pack_bc1_endpoints(ep: u64) -> u32 {
    let e0 = (ep & 0x1f) as u32;
    let e1 = ((ep >> 8) & 0x3f) as u32;
    let e2 = ((ep >> 16) & 0x1f) as u32;
    let e3 = ((ep >> 24) & 0x1f) as u32;
    let e4 = ((ep >> 32) & 0x3f) as u32;
    let e5 = ((ep >> 40) & 0x1f) as u32;
    let c0 = (e0 << 11) | (e1 << 5) | e2;
    let c1 = (e3 << 11) | (e4 << 5) | e5;
    c0 | (c1 << 16)
}

#[inline(always)]
fn plain_ep6(p: &Plain) -> u64 {
    u64::from_le_bytes(p.ep) & BC1_EP_MASK
}

#[inline(always)]
fn plain_ix_lo(p: &Plain) -> u128 {
    u128::from_le_bytes([
        p.ix[0], p.ix[1], p.ix[2], p.ix[3], p.ix[4], p.ix[5], p.ix[6], p.ix[7], p.ix[8], p.ix[9],
        p.ix[10], p.ix[11], p.ix[12], p.ix[13], p.ix[14], p.ix[15],
    ])
}

#[inline(always)]
fn plain_ix_hi(p: &Plain) -> u128 {
    u128::from_le_bytes([
        p.ix[16], p.ix[17], p.ix[18], p.ix[19], p.ix[20], p.ix[21], p.ix[22], p.ix[23], p.ix[24],
        p.ix[25], p.ix[26], p.ix[27], p.ix[28], p.ix[29], p.ix[30], p.ix[31],
    ])
}

/// Fused BC1 block resolve + pack using stack history and SWAR arithmetic.
pub(super) fn bc1_blocks(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut ep_hist = [0u64; HISTORY];
    let mut ix_hist = [0u128; HISTORY];
    for (i, (s, out)) in records
        .chunks_exact(12)
        .zip(dst.chunks_exact_mut(8))
        .enumerate()
    {
        let (ep_ref, ix_ref) = fast_references_single(s);
        let ep_base = if ep_ref == 0 {
            0
        } else if ep_ref <= i {
            ep_hist[(i - ep_ref) & 255]
        } else {
            plain_ep6(&t.bc1[ep_ref - i - 1])
        };
        let ix_base = if ix_ref == 0 {
            0
        } else if ix_ref <= i {
            ix_hist[(i - ix_ref) & 255]
        } else {
            plain_ix_lo(&t.bc1[ix_ref - i - 1])
        };
        let ep_res = u64::from(zz8(s[2]) & 0x1f)
            | (u64::from(zz8(s[3]) & 0x3f) << 8)
            | (u64::from(zz8(s[4]) & 0x1f) << 16)
            | (u64::from(zz8(s[5]) & 0x1f) << 24)
            | (u64::from(zz8(s[6]) & 0x3f) << 32)
            | (u64::from(zz8(s[7]) & 0x1f) << 40);
        // Every lane is <= 6 bits (<= 63), so `a + b <= 126` never carries into the next byte.
        let ep = ep_res.wrapping_add(ep_base) & BC1_EP_MASK;
        let ix = expand_quads(&t.rank1, &s[8..12]).wrapping_add(ix_base) & MASK2_16;
        ep_hist[i & 255] = ep;
        ix_hist[i & 255] = ix;
        let block = u64::from(pack_bc1_endpoints(ep)) | (u64::from(pack_bc1_indices(ix)) << 32);
        out.copy_from_slice(&block.to_le_bytes());
    }
    Ok(())
}

/// Fused BC4 block resolve + pack using stack history and SWAR arithmetic.
pub(super) fn bc4_blocks(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut ep_hist = [[0u8; 2]; HISTORY];
    let mut ix_hist = [0u128; HISTORY];
    for (i, (s, out)) in records
        .chunks_exact(12)
        .zip(dst.chunks_exact_mut(8))
        .enumerate()
    {
        let (ep_ref, ix_ref) = fast_references_single(s);
        let ep_base = if ep_ref == 0 {
            [0, 0]
        } else if ep_ref <= i {
            ep_hist[(i - ep_ref) & 255]
        } else {
            let p = &t.bc4[ep_ref - i - 1];
            [p.ep[0], p.ep[1]]
        };
        let ix_base = if ix_ref == 0 {
            0
        } else if ix_ref <= i {
            ix_hist[(i - ix_ref) & 255]
        } else {
            plain_ix_lo(&t.bc4[ix_ref - i - 1])
        };
        let e0 = zz8(s[2]).wrapping_add(ep_base[0]);
        let e1 = zz8(s[3]).wrapping_add(ep_base[1]);
        let ix = expand_pairs(&t.rank4, &s[4..12]).wrapping_add(ix_base) & MASK3_16;
        ep_hist[i & 255] = [e0, e1];
        ix_hist[i & 255] = ix;
        let block = u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8) | pack_bc4_indices(ix);
        out.copy_from_slice(&block.to_le_bytes());
    }
    Ok(())
}

/// Fused BC5 block resolve + pack using stack history and SWAR arithmetic.
pub(super) fn bc5_blocks(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut ep_hist = [[0u8; 4]; HISTORY];
    let mut ix_hist = [[0u128; 2]; HISTORY];
    for (i, (s, out)) in records
        .chunks_exact(24)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        let (ep_ref, ix_ref) = fast_references_paired(s);
        let ep_base = if ep_ref == 0 {
            [0; 4]
        } else if ep_ref <= i {
            ep_hist[(i - ep_ref) & 255]
        } else {
            let p = &t.bc5[ep_ref - i - 1];
            [p.ep[0], p.ep[1], p.ep[2], p.ep[3]]
        };
        let ix_base = if ix_ref == 0 {
            [0, 0]
        } else if ix_ref <= i {
            ix_hist[(i - ix_ref) & 255]
        } else {
            let p = &t.bc5[ix_ref - i - 1];
            [plain_ix_lo(p), plain_ix_hi(p)]
        };
        let e0 = zz8(s[4]).wrapping_add(ep_base[0]);
        let e1 = zz8(s[5]).wrapping_add(ep_base[1]);
        let e2 = zz8(s[6]).wrapping_add(ep_base[2]);
        let e3 = zz8(s[7]).wrapping_add(ep_base[3]);
        let ix0 = expand_pairs(&t.rank5, &s[8..16]).wrapping_add(ix_base[0]) & MASK3_16;
        let ix1 = expand_pairs(&t.rank5, &s[16..24]).wrapping_add(ix_base[1]) & MASK3_16;
        ep_hist[i & 255] = [e0, e1, e2, e3];
        ix_hist[i & 255] = [ix0, ix1];
        let b0 = u64::from(e0 ^ 0x80) | (u64::from(e1 ^ 0x80) << 8) | pack_bc4_indices(ix0);
        let b1 = u64::from(e2 ^ 0x80) | (u64::from(e3 ^ 0x80) << 8) | pack_bc4_indices(ix1);
        out[..8].copy_from_slice(&b0.to_le_bytes());
        out[8..16].copy_from_slice(&b1.to_le_bytes());
    }
    Ok(())
}

/// Fused BC3 block resolve + pack using stack history and SWAR arithmetic.
pub(super) fn bc3_blocks(records: &[u8], dst: &mut [u8], t: &Tables) -> Result<(), Error> {
    let mut ep_hist = [(0u64, [0u8; 2]); HISTORY];
    let mut ix_hist = [(0u128, 0u128); HISTORY];
    for (i, (s, out)) in records
        .chunks_exact(24)
        .zip(dst.chunks_exact_mut(16))
        .enumerate()
    {
        let (ep_ref, ix_ref) = fast_references_paired(s);
        let (c_base, a_base) = if ep_ref == 0 {
            (0, [0, 0])
        } else if ep_ref <= i {
            ep_hist[(i - ep_ref) & 255]
        } else {
            let p = &t.bc3[ep_ref - i - 1];
            (plain_ep6(p), [p.ep[6], p.ep[7]])
        };
        let (aix_base, cix_base) = if ix_ref == 0 {
            (0, 0)
        } else if ix_ref <= i {
            ix_hist[(i - ix_ref) & 255]
        } else {
            let p = &t.bc3[ix_ref - i - 1];
            (plain_ix_lo(p), plain_ix_hi(p))
        };
        let c_res = u64::from(zz8(s[14]) & 0x1f)
            | (u64::from(zz8(s[16]) & 0x3f) << 8)
            | (u64::from(zz8(s[18]) & 0x1f) << 16)
            | (u64::from(zz8(s[15]) & 0x1f) << 24)
            | (u64::from(zz8(s[17]) & 0x3f) << 32)
            | (u64::from(zz8(s[19]) & 0x1f) << 40);
        let c_ep = c_res.wrapping_add(c_base) & BC1_EP_MASK;
        let a0 = zz8(s[4]).wrapping_add(a_base[0]);
        let a1 = zz8(s[5]).wrapping_add(a_base[1]);
        let a_ix = expand_pairs(&t.rank3a, &s[6..14]).wrapping_add(aix_base) & MASK3_16;
        let c_ix = expand_quads(&t.rank3c, &s[20..24]).wrapping_add(cix_base) & MASK2_16;
        ep_hist[i & 255] = (c_ep, [a0, a1]);
        ix_hist[i & 255] = (a_ix, c_ix);
        let b0 = u64::from(a0 ^ 0x80) | (u64::from(a1 ^ 0x80) << 8) | pack_bc4_indices(a_ix);
        let b1 = u64::from(pack_bc1_endpoints(c_ep)) | (u64::from(pack_bc1_indices(c_ix)) << 32);
        out[..8].copy_from_slice(&b0.to_le_bytes());
        out[8..16].copy_from_slice(&b1.to_le_bytes());
    }
    Ok(())
}

/// Per byte, its even and its odd bits as two zigzag-coded 4-bit residuals
/// (`[even, odd]`, as `i8`).
const NIBBLES_I8: [[i8; 2]; 256] = {
    const fn half(v: u8) -> u8 {
        (v & 1) | (v >> 1 & 2) | (v >> 2 & 4) | (v >> 3 & 8)
    }
    const fn z(u: u8) -> i8 {
        (u >> 1) as i8 ^ -((u & 1) as i8)
    }
    let mut table = [[0i8; 2]; 256];
    let mut b = 0;
    while b < 256 {
        table[b] = [z(half(b as u8)), z(half((b as u8) >> 1))];
        b += 1;
    }
    table
};

/// Same as [`NIBBLES_I8`], swapped to `[odd, even]` for `k < 3` (BC7) / `k < 6` (BC6H).
const NIBBLES_ODD_I8: [[i8; 2]; 256] = {
    let mut table = [[0i8; 2]; 256];
    let mut b = 0;
    while b < 256 {
        let [even, odd] = NIBBLES_I8[b];
        table[b] = [odd, even];
        b += 1;
    }
    table
};

/// A little-endian bit writer for one 128-bit block, as [`super::Bits`]:
/// bits past the 128th are dropped.
#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    #[inline(always)]
    fn put(&mut self, value: u128, n: u32) {
        let field = value & ((1u128 << n) - 1);
        self.v |= field.checked_shl(self.at).unwrap_or(0);
        self.at += n;
    }

    #[inline(always)]
    fn put_masked(&mut self, field: u128, n: u32) {
        self.v |= field.checked_shl(self.at).unwrap_or(0);
        self.at += n;
    }
}

/// Resolves 16 signed 2..=4-bit indices (`[i8; 16]`) using 8-bit arithmetic.
/// On x86-64, SSE2 resolves all 16 lanes in one vector pass (zero scalar
/// loop). Bit-identical to 16-bit `add_index` because `b, rb in {0, 2, 3, 4}`
/// leave the low 8 bits of 16-bit left-aligned values strictly zero.
#[inline(always)]
fn resolve_16_indices(cur: [i8; 16], b: u8, refs: &[i8; 16], rb: u8) -> [i8; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is guaranteed on every x86-64 CPU.
        unsafe { resolve_16_indices_sse2(cur, b, refs, rb) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let up = 8 - u32::from(b);
        if rb == 0 || rb > 8 {
            let mut out = [0i8; 16];
            for p in 0..16 {
                out[p] = ((cur[p] as u8) << up) as i8 >> up;
            }
            return out;
        }
        let ref_up = 8 - u32::from(rb);
        let mut out = [0i8; 16];
        for p in 0..16 {
            let sum = ((cur[p] as u8) << up).wrapping_add((refs[p] as u8) << ref_up);
            out[p] = (sum as i8) >> up;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
fn resolve_16_indices_sse2(cur: [i8; 16], b: u8, refs: &[i8; 16], rb: u8) -> [i8; 16] {
    use std::arch::x86_64::*;
    // Shifts left within each byte (`b` in {2, 3, 4} -> `up` in {6, 5, 4}):
    // `_mm_slli_epi16` shifted and masked by `(0xff << up)` gives exact byte left-shift.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn shl_bytes(v: __m128i, bits: u8) -> __m128i {
        match bits {
            2 => _mm_and_si128(_mm_slli_epi16::<6>(v), _mm_set1_epi8(0xc0u8 as i8)),
            3 => _mm_and_si128(_mm_slli_epi16::<5>(v), _mm_set1_epi8(0xe0u8 as i8)),
            4 => _mm_and_si128(_mm_slli_epi16::<4>(v), _mm_set1_epi8(0xf0u8 as i8)),
            _ => _mm_setzero_si128(),
        }
    }
    // SAFETY: `cur` is 16 bytes.
    let cur_v = unsafe { _mm_loadu_si128(cur.as_ptr().cast()) };
    let mut sum = shl_bytes(cur_v, b);
    if rb != 0 && rb <= 8 {
        // SAFETY: `refs` is 16 bytes.
        let ref_v = unsafe { _mm_loadu_si128(refs.as_ptr().cast()) };
        sum = _mm_add_epi8(sum, shl_bytes(ref_v, rb));
    }
    // Arithmetic right shift of 16 signed bytes by `up = 8 - b`:
    // unpack each byte into the high byte of an `i16` (`unpack(0, sum)`),
    // then arithmetic-shift `i16` right by `8 + up = 16 - b`, and pack back.
    let zero = _mm_setzero_si128();
    let lo16 = _mm_unpacklo_epi8(zero, sum);
    let hi16 = _mm_unpackhi_epi8(zero, sum);
    let (lo_s, hi_s) = match b {
        2 => (_mm_srai_epi16::<14>(lo16), _mm_srai_epi16::<14>(hi16)),
        3 => (_mm_srai_epi16::<13>(lo16), _mm_srai_epi16::<13>(hi16)),
        _ => (_mm_srai_epi16::<12>(lo16), _mm_srai_epi16::<12>(hi16)),
    };
    let packed = _mm_packs_epi16(lo_s, hi_s);
    let mut out = [0i8; 16];
    // SAFETY: `out` is 16 bytes.
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), packed) };
    out
}

/// Packs 16 indices of `bits` (2, 3, or 4) from `[i8; 16]` into a `u128` using
/// SWAR (zero 16-iteration shift loop).
#[inline(always)]
fn pack_16_indices(ix: &[i8; 16], bits: u32) -> u128 {
    // SAFETY: `[i8; 16]` has the same layout as `[u8; 16]`.
    let raw = u128::from_le_bytes(unsafe { std::mem::transmute::<[i8; 16], [u8; 16]>(*ix) });
    match bits {
        2 => {
            let v = raw & MASK2_16;
            u128::from(pack_8x2(v as u64)) | (u128::from(pack_8x2((v >> 64) as u64)) << 16)
        }
        3 => {
            let v = raw & MASK3_16;
            u128::from(pack_8x3(v as u64)) | (u128::from(pack_8x3((v >> 64) as u64)) << 24)
        }
        _ => {
            let v = raw & 0x0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f;
            u128::from(pack_8x4(v as u64)) | (u128::from(pack_8x4((v >> 64) as u64)) << 32)
        }
    }
}

/// Compact BC7 index state (34 bytes instead of 66).
#[derive(Clone, Copy, Default)]
pub(super) struct CompactBc7Ix {
    pub(super) bits: [u8; 2],
    pub(super) ix: [[i8; 16]; 2],
}

/// Compact BC7 resolved block.
#[derive(Clone, Copy, Default)]
pub(super) struct CompactBc7Value {
    pub(super) ep: Bc7Ep,
    pub(super) ix: CompactBc7Ix,
    pub(super) prec: [u8; 4],
}

#[inline(always)]
fn compact_bc7_ix_from_dict(rx: &Bc7Ix) -> CompactBc7Ix {
    let mut out = CompactBc7Ix {
        bits: rx.bits,
        ix: [[0; 16]; 2],
    };
    for s in 0..2 {
        for p in 0..16 {
            out.ix[s][p] = rx.ix[s][p] as i8;
        }
    }
    out
}

/// Zigzag decode of a `u8` residual into a signed `i16` (for non-x86_64
/// fallback of BC7 endpoints).
#[cfg(not(target_arch = "x86_64"))]
const ZZ_I16: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut v = 0usize;
    while v < 256 {
        let b = v as u8;
        t[v] = ((b >> 1) as u16) ^ ((b & 1).wrapping_neg() as i8 as u16);
        v += 1;
    }
    t
};

/// Packed `[even, odd]` signed 4-bit residuals as a little-endian `u16`.
const NIBBLES_U16: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut b = 0usize;
    while b < 256 {
        let [e, o] = NIBBLES_I8[b];
        t[b] = ((e as u8) as u16) | (((o as u8) as u16) << 8);
        b += 1;
    }
    t
};

/// Packed `[odd, even]` signed 4-bit residuals as a little-endian `u16`.
const NIBBLES_ODD_U16: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut b = 0usize;
    while b < 256 {
        let [o, e] = NIBBLES_ODD_I8[b];
        t[b] = ((o as u8) as u16) | (((e as u8) as u16) << 8);
        b += 1;
    }
    t
};

/// Per `(mode, rot)`: `(prec_mask, pow2_shift)` for the 8 endpoint columns
/// `[R0, R1, G0, G1, B0, B1, A0, A1]` so SSE2 resolves an entire BC7 row in
/// three vector instructions (`and`, `mullo_epi16`, `add_epi16`).
const BC7_ROW_OPS: [([[u16; 8]; 2], [u8; 4]); 32] = {
    let mut out = [([[0u16; 8]; 2], [0u8; 4]); 32];
    let mut m = 0usize;
    while m < 8 {
        let mut rot = 0usize;
        while rot < 4 {
            let mut p = BC7_BITS[m];
            let effective_rot = if m == 4 || m == 5 { rot } else { 0 };
            if effective_rot != 0 {
                let tmp = p[3];
                p[3] = p[effective_rot - 1];
                p[effective_rot - 1] = tmp;
            } else if m == 0 || m == 1 || m == 3 || m == 6 || m == 7 {
                p[0] += 1;
            }
            let mut mask = [0u16; 8];
            let mut mul = [0u16; 8];
            let mut c = 0usize;
            while c < 8 {
                let bits = p[c >> 1];
                if bits != 0 {
                    let sh = 16 - (bits as u32);
                    mask[c] = 0xffffu16 << sh;
                    mul[c] = 1u16 << sh;
                }
                c += 1;
            }
            out[m * 4 + rot] = ([mask, mul], p);
            rot += 1;
        }
        m += 1;
    }
    out
};

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
fn resolve_bc7_row_sse2(
    stored: [u8; 8],
    ref_row: &[u16; 8],
    mask: &[u16; 8],
    mul: &[u16; 8],
) -> [u16; 8] {
    use std::arch::x86_64::*;
    // SAFETY: all arrays are 16 bytes; pure SSE2 zigzag avoids 8 table lookups.
    unsafe {
        let zero = _mm_setzero_si128();
        let one = _mm_set1_epi16(1);
        let bytes = _mm_cvtsi64_si128(u64::from_le_bytes(stored) as i64);
        let v = _mm_unpacklo_epi8(bytes, zero);
        let z_v = _mm_xor_si128(
            _mm_srli_epi16::<1>(v),
            _mm_sub_epi16(zero, _mm_and_si128(v, one)),
        );
        let r_v = _mm_loadu_si128(ref_row.as_ptr().cast());
        let m_v = _mm_loadu_si128(mask.as_ptr().cast());
        let s_v = _mm_loadu_si128(mul.as_ptr().cast());
        let res = _mm_add_epi16(_mm_and_si128(r_v, m_v), _mm_mullo_epi16(z_v, s_v));
        let mut out = [0u16; 8];
        _mm_storeu_si128(out.as_mut_ptr().cast(), res);
        out
    }
}

#[inline(always)]
fn resolve_bc7_row(
    stored: [u8; 8],
    ref_row: &[u16; 8],
    mask: &[u16; 8],
    mul: &[u16; 8],
) -> [u16; 8] {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is guaranteed on x86-64.
        unsafe { resolve_bc7_row_sse2(stored, ref_row, mask, mul) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut out = [0u16; 8];
        for c in 0..8 {
            let res = ZZ_I16[usize::from(stored[c])].wrapping_mul(mul[c]);
            out[c] = (ref_row[c] & mask[c]).wrapping_add(res);
        }
        out
    }
}

#[inline(always)]
fn unpack_bc7_nibbles(s: &[u8], offsets: [usize; 4]) -> [i8; 16] {
    let lo = u64::from(NIBBLES_ODD_U16[usize::from(s[offsets[0]])])
        | (u64::from(NIBBLES_ODD_U16[usize::from(s[offsets[0] + 1])]) << 16)
        | (u64::from(NIBBLES_ODD_U16[usize::from(s[offsets[1]])]) << 32)
        | (u64::from(NIBBLES_ODD_U16[usize::from(s[offsets[1] + 1])]) << 48);
    let hi = u64::from(NIBBLES_ODD_U16[usize::from(s[offsets[2]])])
        | (u64::from(NIBBLES_ODD_U16[usize::from(s[offsets[2] + 1])]) << 16)
        | (u64::from(NIBBLES_U16[usize::from(s[offsets[3]])]) << 32)
        | (u64::from(NIBBLES_U16[usize::from(s[offsets[3] + 1])]) << 48);
    let bytes = (u128::from(lo) | (u128::from(hi) << 64)).to_le_bytes();
    // SAFETY: `[u8; 16]` and `[i8; 16]` have identical layout.
    unsafe { std::mem::transmute::<[u8; 16], [i8; 16]>(bytes) }
}

/// Fast BC7 resolver using compact stack history, SSE2 8-channel endpoint
/// resolution, and SSE2 16-lane index arithmetic.
pub(super) fn bc7_resolver(
    t: &Tables,
) -> impl FnMut(usize, &[u8]) -> Result<CompactBc7Value, Error> + '_ {
    let mut ep_hist = [Bc7Ep::default(); HISTORY];
    let mut ix_hist = [CompactBc7Ix::default(); HISTORY];
    let zero_ep = Bc7Ep::default();
    let zero_ix = CompactBc7Ix::default();
    move |i, s| {
        let (ep_ref, ix_ref) = fast_references_paired(s);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let rot = usize::from((ctrl >> 3) & 3);
        let ([mask, mul], prec) = BC7_ROW_OPS[mode * 4 + rot];
        let r = if ep_ref == 0 {
            &zero_ep
        } else if ep_ref <= i {
            &ep_hist[(i - ep_ref) & 255]
        } else {
            &t.bc7[ep_ref - i - 1].0
        };
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let mut ep = Bc7Ep {
            ctrl,
            rows: [[0; 8]; 3],
        };
        match subsets {
            1 => {
                let st0 = [s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]];
                ep.rows[0] = resolve_bc7_row(st0, &r.rows[0], &mask, &mul);
            }
            2 => {
                let st0 = [s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]];
                let st1 = [s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19]];
                ep.rows[0] = resolve_bc7_row(st0, &r.rows[0], &mask, &mul);
                let ref1 = &r.rows[usize::from(common >= 2)];
                ep.rows[1] = resolve_bc7_row(st1, ref1, &mask, &mul);
            }
            3 => {
                let st0 = [s[4], s[5], s[6], s[7], s[8], s[9], 0, 0];
                let st1 = [s[12], s[13], s[14], s[15], s[16], s[17], 0, 0];
                let st2 = [s[20], s[21], s[10], s[11], s[18], s[19], 0, 0];
                ep.rows[0] = resolve_bc7_row(st0, &r.rows[0], &mask, &mul);
                let ref1 = &r.rows[usize::from(common >= 2)];
                let ref2 = &r.rows[if common >= 3 { 2 } else { 0 }];
                ep.rows[1] = resolve_bc7_row(st1, ref1, &mask, &mul);
                ep.rows[2] = resolve_bc7_row(st2, ref2, &mask, &mul);
            }
            _ => {}
        }
        let bits = BC7_INDEX[mode];
        let rx_dict;
        let rx = if ix_ref == 0 {
            &zero_ix
        } else if ix_ref <= i {
            &ix_hist[(i - ix_ref) & 255]
        } else {
            rx_dict = compact_bc7_ix_from_dict(&t.bc7[ix_ref - i - 1].1);
            &rx_dict
        };
        let mut ix = CompactBc7Ix {
            bits,
            ix: [[0; 16]; 2],
        };
        if bits[0] != 0 {
            let cur = unpack_bc7_nibbles(s, [22, 24, 26, 28]);
            ix.ix[0] = resolve_16_indices(cur, bits[0], &rx.ix[0], rx.bits[0]);
        }
        if bits[1] != 0 {
            let cur = unpack_bc7_nibbles(s, [12, 14, 16, 20]);
            ix.ix[1] = resolve_16_indices(cur, bits[1], &rx.ix[1], rx.bits[1]);
        }
        ep_hist[i & 255] = ep;
        ix_hist[i & 255] = ix;
        Ok(CompactBc7Value { ep, ix, prec })
    }
}

/// Fast BC7 block packer: mode-specialized constant-offset packing for all
/// eight standard BC7 shapes (zero dynamic bit-cursor shifts), with fallback
/// to the general writer for synthetic non-standard shapes.
pub(super) fn bc7_pack(v: &CompactBc7Value, out: &mut [u8]) {
    const STD_SUBSETS: [usize; 8] = [3, 2, 3, 2, 1, 1, 1, 2];
    let (ep, ix) = (&v.ep, &v.ix);
    let ctrl = ep.ctrl;
    let mode = usize::from(ctrl & 7);
    let subsets = usize::from((ctrl & 0xff) >> 6);
    if subsets != STD_SUBSETS[mode] {
        bc7_pack_general(v, out);
        return;
    }
    let part = usize::from(ctrl >> 8 & if mode == 0 { 15 } else { 63 });
    let r = &ep.rows;
    let lo: u64;
    let hi: u64;
    match mode {
        6 => {
            // 7-bit mode + 4×2×7-bit endpoints + 2 pbits + 63-bit 4bpp indices
            let idx = strip_anchor1(pack_16_indices(&ix.ix[0], 4), 4);
            lo = 64
                | (u64::from(r[0][0] >> 9) << 7)
                | (u64::from(r[0][1] >> 9) << 14)
                | (u64::from(r[0][2] >> 9) << 21)
                | (u64::from(r[0][3] >> 9) << 28)
                | (u64::from(r[0][4] >> 9) << 35)
                | (u64::from(r[0][5] >> 9) << 42)
                | (u64::from(r[0][6] >> 9) << 49)
                | (u64::from(r[0][7] >> 9) << 56)
                | (u64::from((r[0][0] >> 8) & 1) << 63);
            hi = u64::from((r[0][1] >> 8) & 1) | ((idx as u64) << 1);
        }
        1 => {
            // 2-bit mode + 6-bit part + 3×4×6-bit endpoints + 2 shared pbits + 46-bit 3bpp indices
            let idx = strip_anchor2(pack_16_indices(&ix.ix[0], 3), 3, ANCHOR2[part]);
            let b1 = u64::from(r[0][5] >> 10);
            lo = 2
                | ((part as u64) << 2)
                | (u64::from(r[0][0] >> 10) << 8)
                | (u64::from(r[0][1] >> 10) << 14)
                | (u64::from(r[1][0] >> 10) << 20)
                | (u64::from(r[1][1] >> 10) << 26)
                | (u64::from(r[0][2] >> 10) << 32)
                | (u64::from(r[0][3] >> 10) << 38)
                | (u64::from(r[1][2] >> 10) << 44)
                | (u64::from(r[1][3] >> 10) << 50)
                | (u64::from(r[0][4] >> 10) << 56)
                | (b1 << 62);
            hi = (b1 >> 2)
                | (u64::from(r[1][4] >> 10) << 4)
                | (u64::from(r[1][5] >> 10) << 10)
                | (u64::from((r[0][0] >> 9) & 1) << 16)
                | (u64::from((r[1][0] >> 9) & 1) << 17)
                | ((idx as u64) << 18);
        }
        3 => {
            // 4-bit mode + 6-bit part + 3×4×7-bit endpoints + 4 pbits + 30-bit 2bpp indices
            let idx = strip_anchor2(pack_16_indices(&ix.ix[0], 2), 2, ANCHOR2[part]);
            let g3 = u64::from(r[1][3] >> 9);
            lo = 8
                | ((part as u64) << 4)
                | (u64::from(r[0][0] >> 9) << 10)
                | (u64::from(r[0][1] >> 9) << 17)
                | (u64::from(r[1][0] >> 9) << 24)
                | (u64::from(r[1][1] >> 9) << 31)
                | (u64::from(r[0][2] >> 9) << 38)
                | (u64::from(r[0][3] >> 9) << 45)
                | (u64::from(r[1][2] >> 9) << 52)
                | (g3 << 59);
            hi = (g3 >> 5)
                | (u64::from(r[0][4] >> 9) << 2)
                | (u64::from(r[0][5] >> 9) << 9)
                | (u64::from(r[1][4] >> 9) << 16)
                | (u64::from(r[1][5] >> 9) << 23)
                | (u64::from((r[0][0] >> 8) & 1) << 30)
                | (u64::from((r[0][1] >> 8) & 1) << 31)
                | (u64::from((r[1][0] >> 8) & 1) << 32)
                | (u64::from((r[1][1] >> 8) & 1) << 33)
                | ((idx as u64) << 34);
        }
        7 => {
            // 8-bit mode + 6-bit part + 4×4×5-bit endpoints + 4 pbits + 30-bit 2bpp indices
            let idx = strip_anchor2(pack_16_indices(&ix.ix[0], 2), 2, ANCHOR2[part]);
            lo = 128
                | ((part as u64) << 8)
                | (u64::from(r[0][0] >> 11) << 14)
                | (u64::from(r[0][1] >> 11) << 19)
                | (u64::from(r[1][0] >> 11) << 24)
                | (u64::from(r[1][1] >> 11) << 29)
                | (u64::from(r[0][2] >> 11) << 34)
                | (u64::from(r[0][3] >> 11) << 39)
                | (u64::from(r[1][2] >> 11) << 44)
                | (u64::from(r[1][3] >> 11) << 49)
                | (u64::from(r[0][4] >> 11) << 54)
                | (u64::from(r[0][5] >> 11) << 59);
            hi = u64::from(r[1][4] >> 11)
                | (u64::from(r[1][5] >> 11) << 5)
                | (u64::from(r[0][6] >> 11) << 10)
                | (u64::from(r[0][7] >> 11) << 15)
                | (u64::from(r[1][6] >> 11) << 20)
                | (u64::from(r[1][7] >> 11) << 25)
                | (u64::from((r[0][0] >> 10) & 1) << 30)
                | (u64::from((r[0][1] >> 10) & 1) << 31)
                | (u64::from((r[1][0] >> 10) & 1) << 32)
                | (u64::from((r[1][1] >> 10) & 1) << 33)
                | ((idx as u64) << 34);
        }
        0 => {
            // 1-bit mode + 4-bit part + 3×6×4-bit endpoints + 6 pbits + 45-bit 3bpp indices
            let idx = strip_anchor3(
                pack_16_indices(&ix.ix[0], 3),
                3,
                ANCHOR3A[part],
                ANCHOR3B[part],
            );
            let b2 = u64::from(r[1][4] >> 12);
            lo = 1
                | ((part as u64) << 1)
                | (u64::from(r[0][0] >> 12) << 5)
                | (u64::from(r[0][1] >> 12) << 9)
                | (u64::from(r[1][0] >> 12) << 13)
                | (u64::from(r[1][1] >> 12) << 17)
                | (u64::from(r[2][0] >> 12) << 21)
                | (u64::from(r[2][1] >> 12) << 25)
                | (u64::from(r[0][2] >> 12) << 29)
                | (u64::from(r[0][3] >> 12) << 33)
                | (u64::from(r[1][2] >> 12) << 37)
                | (u64::from(r[1][3] >> 12) << 41)
                | (u64::from(r[2][2] >> 12) << 45)
                | (u64::from(r[2][3] >> 12) << 49)
                | (u64::from(r[0][4] >> 12) << 53)
                | (u64::from(r[0][5] >> 12) << 57)
                | (b2 << 61);
            hi = (b2 >> 3)
                | (u64::from(r[1][5] >> 12) << 1)
                | (u64::from(r[2][4] >> 12) << 5)
                | (u64::from(r[2][5] >> 12) << 9)
                | (u64::from((r[0][0] >> 11) & 1) << 13)
                | (u64::from((r[0][1] >> 11) & 1) << 14)
                | (u64::from((r[1][0] >> 11) & 1) << 15)
                | (u64::from((r[1][1] >> 11) & 1) << 16)
                | (u64::from((r[2][0] >> 11) & 1) << 17)
                | (u64::from((r[2][1] >> 11) & 1) << 18)
                | ((idx as u64) << 19);
        }
        2 => {
            // 3-bit mode + 6-bit part + 3×6×5-bit endpoints + 29-bit 2bpp indices
            let idx = strip_anchor3(
                pack_16_indices(&ix.ix[0], 2),
                2,
                ANCHOR3A[part],
                ANCHOR3B[part],
            );
            let g4 = u64::from(r[2][2] >> 11);
            lo = 4
                | ((part as u64) << 3)
                | (u64::from(r[0][0] >> 11) << 9)
                | (u64::from(r[0][1] >> 11) << 14)
                | (u64::from(r[1][0] >> 11) << 19)
                | (u64::from(r[1][1] >> 11) << 24)
                | (u64::from(r[2][0] >> 11) << 29)
                | (u64::from(r[2][1] >> 11) << 34)
                | (u64::from(r[0][2] >> 11) << 39)
                | (u64::from(r[0][3] >> 11) << 44)
                | (u64::from(r[1][2] >> 11) << 49)
                | (u64::from(r[1][3] >> 11) << 54)
                | (g4 << 59);
            hi = u64::from(r[2][3] >> 11)
                | (u64::from(r[0][4] >> 11) << 5)
                | (u64::from(r[0][5] >> 11) << 10)
                | (u64::from(r[1][4] >> 11) << 15)
                | (u64::from(r[1][5] >> 11) << 20)
                | (u64::from(r[2][4] >> 11) << 25)
                | (u64::from(r[2][5] >> 11) << 30)
                | ((idx as u64) << 35);
        }
        4 => {
            // 5-bit mode + 2-bit rot + 1-bit sel + 5/5/5/6-bit endpoints + 31b set1 + 47b set0
            let rot = usize::from(ctrl >> 3 & 3);
            let mut order = [0usize, 1, 2, 3];
            if rot != 0 {
                order.swap(3, rot - 1);
            }
            let c0 = 2 * order[0];
            let c1 = 2 * order[1];
            let c2 = 2 * order[2];
            let c3 = 2 * order[3];
            let idx1 = strip_anchor1(pack_16_indices(&ix.ix[1], 2), 2) as u64;
            let idx0 = strip_anchor1(pack_16_indices(&ix.ix[0], 3), 3) as u64;
            lo = 16
                | ((rot as u64) << 5)
                | (u64::from((ctrl >> 5) & 1) << 7)
                | (u64::from(r[0][c0] >> 11) << 8)
                | (u64::from(r[0][c0 + 1] >> 11) << 13)
                | (u64::from(r[0][c1] >> 11) << 18)
                | (u64::from(r[0][c1 + 1] >> 11) << 23)
                | (u64::from(r[0][c2] >> 11) << 28)
                | (u64::from(r[0][c2 + 1] >> 11) << 33)
                | (u64::from(r[0][c3] >> 10) << 38)
                | (u64::from(r[0][c3 + 1] >> 10) << 44)
                | (idx1 << 50);
            hi = (idx1 >> 14) | (idx0 << 17);
        }
        _ => {
            // Mode 5: 6-bit mode + 2-bit rot + 7/7/7/8-bit endpoints + 31b set0 + 31b set1
            let rot = usize::from(ctrl >> 3 & 3);
            let mut order = [0usize, 1, 2, 3];
            if rot != 0 {
                order.swap(3, rot - 1);
            }
            let c0 = 2 * order[0];
            let c1 = 2 * order[1];
            let c2 = 2 * order[2];
            let c3 = 2 * order[3];
            let a1 = u64::from(r[0][c3 + 1] >> 8);
            let idx0 = strip_anchor1(pack_16_indices(&ix.ix[0], 2), 2) as u64;
            let idx1 = strip_anchor1(pack_16_indices(&ix.ix[1], 2), 2) as u64;
            lo = 32
                | ((rot as u64) << 6)
                | (u64::from(r[0][c0] >> 9) << 8)
                | (u64::from(r[0][c0 + 1] >> 9) << 15)
                | (u64::from(r[0][c1] >> 9) << 22)
                | (u64::from(r[0][c1 + 1] >> 9) << 29)
                | (u64::from(r[0][c2] >> 9) << 36)
                | (u64::from(r[0][c2 + 1] >> 9) << 43)
                | (u64::from(r[0][c3] >> 8) << 50)
                | (a1 << 58);
            hi = (a1 >> 6) | (idx0 << 2) | (idx1 << 33);
        }
    }
    out[..8].copy_from_slice(&lo.to_le_bytes());
    out[8..16].copy_from_slice(&hi.to_le_bytes());
}

#[inline(always)]
fn strip_anchor1(all: u128, bits: u32) -> u128 {
    let top = bits - 1;
    (all & ((1u128 << top) - 1)) | ((all >> (top + 1)) << top)
}

#[inline(always)]
fn strip_anchor2(mut all: u128, bits: u32, a: u8) -> u128 {
    if a != 0 {
        let top = u32::from(a) * bits + bits - 1;
        all = (all & ((1u128 << top) - 1)) | ((all >> (top + 1)) << top);
    }
    strip_anchor1(all, bits)
}

#[inline(always)]
fn strip_anchor3(mut all: u128, bits: u32, a: u8, b: u8) -> u128 {
    let (hi, lo) = (a.max(b), a.min(b));
    if hi != 0 {
        let top = u32::from(hi) * bits + bits - 1;
        all = (all & ((1u128 << top) - 1)) | ((all >> (top + 1)) << top);
    }
    if lo != 0 && lo != hi {
        let top = u32::from(lo) * bits + bits - 1;
        all = (all & ((1u128 << top) - 1)) | ((all >> (top + 1)) << top);
    }
    strip_anchor1(all, bits)
}

fn bc7_pack_general(v: &CompactBc7Value, out: &mut [u8]) {
    let (ep, ix, prec) = (&v.ep, &v.ix, v.prec);
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    let part = usize::from(ctrl >> 8 & if mode == 0 { 15 } else { 63 });
    let rot = rotation(ctrl);
    let mut w = Bits::default();
    w.put_masked(1u128 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put_masked(part as u128, 4),
        1 | 2 | 3 | 7 => w.put_masked(part as u128, 6),
        4 => {
            w.put_masked(rot as u128, 2);
            w.put_masked(u128::from(ctrl >> 5 & 1), 1);
        }
        5 => w.put_masked(rot as u128, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u128::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && pbits(mode));
        let n = u32::from(p) - drop;
        let sh = 16 - u32::from(p) + drop;
        for e in 0..ends {
            w.put_masked(u128::from(ep.rows[e >> 1][2 * ch + (e & 1)] >> sh), n);
        }
    }
    match mode {
        1 => {
            let sh = 16 - u32::from(prec[0]);
            for row in 0..subsets {
                w.put_masked(u128::from((ep.rows[row][0] >> sh) & 1), 1);
            }
        }
        m if pbits(m) => {
            let sh = 16 - u32::from(prec[0]);
            for e in 0..ends {
                w.put_masked(u128::from((ep.rows[e >> 1][e & 1] >> sh) & 1), 1);
            }
        }
        _ => {
            let _ = field;
        }
    }
    // The anchors, highest first, each once: pixel 0 and the subsets' own.
    let mut anchors = [0u8; 3];
    let count = match subsets {
        2 => {
            anchors[0] = ANCHOR2[part];
            1
        }
        3 => {
            let (a, b) = (ANCHOR3A[part], ANCHOR3B[part]);
            anchors[0] = a.max(b);
            anchors[1] = a.min(b);
            if a == b { 1 } else { 2 }
        }
        _ => 0,
    };
    let anchors = &anchors[..count];
    let indices = |w: &mut Bits, set: usize| {
        let bits = u32::from(ix.bits[set]);
        if bits == 0 {
            return;
        }
        let mut all = pack_16_indices(&ix.ix[set], bits);
        let mut len = 16 * bits;
        for &a in anchors.iter().filter(|&&a| a != 0).chain(&[0]) {
            let top = u32::from(a) * bits + bits - 1;
            all = (all & ((1u128 << top) - 1)) | ((all >> (top + 1)) << top);
            len -= 1;
        }
        w.put(all, len);
    };
    match mode {
        4 => {
            indices(&mut w, 1);
            indices(&mut w, 0);
        }
        5 => {
            indices(&mut w, 0);
            indices(&mut w, 1);
        }
        _ => indices(&mut w, 0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

/// Compact BC6H index state (17 bytes instead of 34).
#[derive(Clone, Copy, Default)]
pub(super) struct CompactBc6Ix {
    pub(super) mode: u8,
    pub(super) ix: [i8; 16],
}

/// Compact BC6H resolved block.
#[derive(Clone, Copy, Default)]
pub(super) struct CompactBc6Value {
    pub(super) ep: Bc6Ep,
    pub(super) ix: CompactBc6Ix,
    pub(super) part: u8,
}

#[inline(always)]
fn compact_bc6_ix_from_dict(rx: &Bc6Ix) -> CompactBc6Ix {
    let mut out = CompactBc6Ix {
        mode: rx.mode,
        ix: [0; 16],
    };
    for p in 0..16 {
        out.ix[p] = rx.ix[p] as i8;
    }
    out
}

/// Fast BC6H resolver using lookup-table bit interleaving, stack history,
/// and 8-bit index arithmetic.
pub(super) fn bc6_resolver(
    dictionary: &[(Bc6Ep, Bc6Ix)],
) -> impl FnMut(usize, &[u8]) -> Result<CompactBc6Value, Error> + '_ {
    let mut ep_hist = [Bc6Ep::default(); HISTORY];
    let mut ix_hist = [CompactBc6Ix::default(); HISTORY];
    let zero_ep = Bc6Ep::default();
    let zero_ix = CompactBc6Ix {
        mode: 11,
        ix: [0; 16],
    };
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let wide = |a: u8, b: u8| SPREAD8[usize::from(a)] | (SPREAD8[usize::from(b)] << 1);
    move |i, s| {
        let (ep_ref, ix_ref) = fast_references_paired(s);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
        } else {
            (e0, e1)
        };
        let r = if ep_ref == 0 {
            &zero_ep
        } else if ep_ref <= i {
            &ep_hist[(i - ep_ref) & 255]
        } else {
            &dictionary[ep_ref - i - 1].0
        };
        let mut ep = Bc6Ep::default();
        let mask = |sh: u32| 0xffffu16 << sh;
        for c in 0..3 {
            ep.e[0][c] = r.e[0][c].wrapping_add(e0[c] << shift[0]) & mask(shift[0]);
            ep.e[1][c] = r.e[1][c].wrapping_add(e1[c] << shift[1 + c]) & mask(shift[1 + c]);
        }
        if two {
            for c in 0..3 {
                ep.e[2][c] = r.e[2][c].wrapping_add(e2[c] << shift[1 + c]) & mask(shift[1 + c]);
                ep.e[3][c] = r.e[3][c].wrapping_add(e3[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        } else {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let rx_dict;
        let rx = if ix_ref == 0 {
            &zero_ix
        } else if ix_ref <= i {
            &ix_hist[(i - ix_ref) & 255]
        } else {
            rx_dict = compact_bc6_ix_from_dict(&dictionary[ix_ref - i - 1].1);
            &rx_dict
        };
        let bits = bc6_index_bits(mode);
        let mut cur = [0i8; 16];
        for k in 0..6 {
            let p = NIBBLES_ODD_I8[usize::from(s[22 + k])];
            cur[2 * k] = p[0];
            cur[2 * k + 1] = p[1];
        }
        for k in 6..8 {
            let p = NIBBLES_I8[usize::from(s[22 + k])];
            cur[2 * k] = p[0];
            cur[2 * k + 1] = p[1];
        }
        let ix = CompactBc6Ix {
            mode,
            ix: resolve_16_indices(cur, bits, &rx.ix, bc6_index_bits(rx.mode)),
        };
        ep_hist[i & 255] = ep;
        ix_hist[i & 255] = ix;
        Ok(CompactBc6Value {
            ep,
            ix,
            part: s[31] & 31,
        })
    }
}

/// Fast BC6H block packer using branchless `Bits` and SWAR index packing.
pub(super) fn bc6_pack(v: &CompactBc6Value, block: &mut [u8]) {
    let (ep, ix, mode) = (&v.ep, &v.ix, v.ix.mode);
    let two = mode < 11;
    let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
    let bits = u32::from(bc6_index_bits(mode));
    let field = |k: usize, c: usize| {
        let sh = if k == 0 { shift[0] } else { shift[1 + c] };
        u128::from((ep.e[k][c] ^ 0x8000) >> sh)
    };
    let mut w = Bits::default();
    let (code, n) = BC6_CODE[usize::from(mode)];
    w.put(u128::from(code), n);
    let part = v.part;
    for run in BC6_LAYOUT[usize::from(mode)] {
        if run.ch == 3 {
            w.put(u128::from(part), 5);
        } else {
            w.put(
                field(run.ep.into(), run.ch.into()) >> run.first,
                run.len.into(),
            );
        }
    }
    let bias = (1u8 << (bits - 1)) as i8;
    let mut biased = [0i8; 16];
    for p in 0..16 {
        biased[p] = ix.ix[p].wrapping_add(bias);
    }
    let mut all = pack_16_indices(&biased, bits);
    let mut len = 16 * bits;
    if two {
        let a = ANCHOR2[usize::from(part)];
        if a != 0 {
            let top = u32::from(a) * bits + bits - 1;
            all = (all & ((1u128 << top) - 1)) | ((all >> (top + 1)) << top);
            len -= 1;
        }
    }
    let top0 = bits - 1;
    all = (all & ((1u128 << top0) - 1)) | ((all >> (top0 + 1)) << top0);
    len -= 1;
    w.put(all, len);
    block.copy_from_slice(&w.v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nibble_table_is_nibbles() {
        for b in 0..=255u8 {
            let [e, o] = NIBBLES_I8[usize::from(b)];
            assert_eq!(
                [i16::from(e), i16::from(o)],
                super::super::nibbles(b, false),
                "{b:#04x}"
            );
            let [o2, e2] = NIBBLES_ODD_I8[usize::from(b)];
            assert_eq!(
                [i16::from(o2), i16::from(e2)],
                super::super::nibbles(b, true),
                "{b:#04x}"
            );
        }
    }
}
