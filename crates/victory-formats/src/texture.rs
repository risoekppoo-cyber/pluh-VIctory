//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use std::sync::OnceLock;

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Byte offsets inside a block for each coordinate, per axis.
    /// Empty for linear and unsupported modes.
    pattern: &'static SwizzlePattern,
    render_xor: Option<RenderPipeConfig>,
}

/// GFX10.3 pipe and packer rows used by the two Series consoles: Series S
/// has 8 pipes and 4 packers, Series X 32 and 8. XCL (`gpu/texture.rs`)
/// found every texel of every mode matches the console's own layout
/// library with these two.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderPipeConfig {
    Pipes8Packers4,
    Pipes32Packers8,
}

// AMD addrlib, gfx10SwizzlePattern.h, GFX10_SW_64K_R_X_1xaa_RBPLUS_PATINFO,
// 4 bytes/element. These are the contributions of X0..X7 and Y0..Y7 to
// the low 16 address bits. Z, sample, and coordinates above 255 are zero.
const fn render_axis(bits: [u16; 8]) -> [u16; 256] {
    let mut offsets = [0; 256];
    let mut coord = 1usize;
    while coord < 256 {
        offsets[coord] = offsets[coord & (coord - 1)] ^ bits[coord.trailing_zeros() as usize];
        coord += 1;
    }
    offsets
}

impl RenderPipeConfig {
    fn axes(self) -> &'static [[u16; 256]; 2] {
        static S: [[u16; 256]; 2] = [
            render_axis([4, 8, 0x40, 0x800, 0x200, 0x2400, 0x4100, 0x8000]),
            render_axis([0x10, 0x20, 0x80, 0x1000, 0x300, 0x400, 0x8100, 0x4000]),
        ];
        static X: [[u16; 256]; 2] = [
            render_axis([4, 8, 0x40, 0x2000, 0x200, 0x800, 0x1400, 0x8100]),
            render_axis([0x10, 0x20, 0x80, 0x4000, 0x300, 0x400, 0x8800, 0x100]),
        ];
        match self {
            Self::Pipes8Packers4 => &S,
            Self::Pipes32Packers8 => &X,
        }
    }

    fn offset(self, x: usize, y: usize) -> usize {
        let [columns, rows] = self.axes();
        let block = (y / 128) * 2 + x / 128;
        block * 65536 + usize::from(columns[x] ^ rows[y])
    }

    fn copy_plane<const DETILE: bool>(self, src: &[u8], dst: &mut [u8], row_pitch: usize) {
        // Each half-row lies in one 64 KiB block, and X0 and X1 address
        // four adjacent dwords. Work in 16-byte runs within that block.
        let [columns, rows] = self.axes();
        for (y, &row_bits) in rows.iter().enumerate() {
            for (half, columns) in columns.chunks_exact(128).enumerate() {
                let block = ((y / 128) * 2 + half) * 65536;
                let row = y * row_pitch + half * 512;
                let runs = columns
                    .iter()
                    .step_by(4)
                    .map(|&column_bits| usize::from(column_bits ^ row_bits) / 16);
                if DETILE {
                    let (tiled, _) = src[block..][..65536].as_chunks::<16>();
                    let (linear, _) = dst[row..][..512].as_chunks_mut::<16>();
                    for (out, run) in linear.iter_mut().zip(runs) {
                        *out = tiled[run];
                    }
                } else {
                    let (tiled, _) = dst[block..][..65536].as_chunks_mut::<16>();
                    let (linear, _) = src[row..][..512].as_chunks::<16>();
                    for (input, run) in linear.iter().zip(runs) {
                        tiled[run] = *input;
                    }
                }
            }
        }
    }
}

/// `VICTORY_WATER_BLOCK_COPY=1` copies the supported water plane by block
/// and half-row, reusing the row's XOR bits for all runs. Off by default.
fn water_block_copy() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_WATER_BLOCK_COPY").is_some_and(|v| v == "1"))
}

/// `VICTORY_DETILE_FAST=1` detiles/tiles non-tail thin 2D mips one 64 KiB/4 KiB
/// tile at a time in 4-row micro-tile strips (zero heap allocation, full
/// 64-byte cache-line utilization, no 64 KiB tile-stride cache aliasing).
/// Off by default.
fn detile_fast() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_DETILE_FAST").is_some_and(|v| v == "1"))
}

type SwizzlePattern = [Vec<u32>; 3];
static EMPTY_PATTERN: SwizzlePattern = [const { Vec::new() }; 3];

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

/// Tables depend only on the micro-tile kind, block size and element size.
/// Texture extents, mip placement and array slices only affect the base
/// address, so layouts with the same key can share these immutable tables.
fn shared_pattern(kind: usize, element_log2: u32, block_log2: u32) -> &'static SwizzlePattern {
    // Indexed by MICRO kind, block size (256 B, 4 KiB, 64 KiB), then element size.
    static PATTERNS: [[[OnceLock<SwizzlePattern>; 5]; 3]; 3] =
        [const { [const { [const { OnceLock::new() }; 5] }; 3] }; 3];
    let block_index = ((block_log2 - 8) / 4) as usize;
    PATTERNS[kind][block_index][element_log2 as usize]
        .get_or_init(|| pattern(kind, element_log2, block_log2).map(|bits| spread(&bits)))
}

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1
                || (d.block == 1
                    && d.dimension == Dimension::Tex2d
                    && d.mips == 1
                    && d.swizzle != Swizzle::LINEAR))
            && (d.dimension != Dimension::Tex1d || d.height == 1)
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Layout::linear(d))
        } else {
            Ok(Layout::tiled(d, block_log2))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = vec![];
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            pattern: &EMPTY_PATTERN,
            render_xor: None,
        }
    }

    fn tiled(d: Desc, block_log2: u32) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick = d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + u32::from(rest != 0))]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| (padded_dim(d.width, i, d.block), padded_dim(d.height, i, d.block));
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: width(0).next_multiple_of(block[0]),
                rows: height(0).next_multiple_of(block[1]),
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size = u64::from(mips[0].pitch)
                * u64::from(mips[0].rows)
                * bpe
                * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = vec![];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                sizes.push(one * u64::from(block[2]));
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset,
                        x: x * micro[0],
                        y: y * micro[1],
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's chain together.
        let slab = if thick { u64::from(block[2]) } else { 1 };
        let slice_size = slice_size * slab;
        let slices = slices / block[2];
        let addressable = !d.swizzle.xor() && d.samples == 1;
        let pattern = if addressable {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            shared_pattern(kind, element_log2, block_log2)
        } else {
            &EMPTY_PATTERN
        };
        Layout {
            desc: d,
            block,
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            pattern,
            render_xor: None,
        }
    }

    /// Enables addressing for a single 256×256 R32 plane in a block-aligned
    /// allocation. The caller supplies the console's pipe configuration.
    pub fn configure_render_xor(&mut self, config: RenderPipeConfig) {
        let d = &self.desc;
        if d.dimension == Dimension::Tex2d && d.swizzle == Swizzle::SW_64KB_R_X
            && (d.width, d.height, d.depth, d.mips) == (256, 256, 1, 1)
            && (d.element_bytes, d.block, d.samples) == (4, 1, 1)
            && self.block == [128, 128, 1] && self.size == 256 * 256 * 4
        {
            self.render_xor = Some(config);
        }
    }

    /// Whether [`Layout::offset`] and the copies work for this layout:
    /// linear, the modes without pipe or bank XOR (single-sampled), and the
    /// one XOR layout [`Layout::configure_render_xor`] takes.
    ///
    /// shortcut: no addressing for the other XOR modes (`_X`, `_T`) and
    /// MSAA; they need the GPU's pipe and bank configuration (Series X and
    /// S differ). Titles use them for render targets and depth, which the
    /// host renders; add them when a title copies into or out of one, as
    /// the ocean's CPU code reads its height map.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || !self.pattern[0].is_empty() || self.render_xor.is_some()
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z / self.block[2], z % self.block[2])
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        if let Some(config) = self.render_xor {
            return Ok(config.offset(x as usize, y as usize) as u64);
        }
        let (slice, z) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + row * u64::from(self.desc.element_bytes));
        }
        Ok(base + self.row(m, y, z) + self.column(m, x))
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let [bw, bh, _] = self.block;
        let log2 = self.alignment.trailing_zeros();
        // In the tail the pattern of the shifted position gives the mip's
        // offset inside the tail block.
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw);
        (blocks << log2) + u64::from(self.pattern[1][(y % bh) as usize] | self.pattern[2][z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let bw = self.block[0];
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x / bw) << self.alignment.trailing_zeros())
            + u64::from(self.pattern[0][(x % bw) as usize])
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true>(tiled, linear, mip, slice, row_pitch, depth_pitch)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<false>(linear, tiled, mip, slice, row_pitch, depth_pitch)
    }

    /// Copies contiguous runs in one direction between the two layouts.
    ///
    /// Every buffer, pitch and overflow check runs before the first copy,
    /// so a refused copy leaves the destination exactly as it was.
    #[allow(clippy::too_many_arguments)]
    fn walk<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_bytes = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;

        // Multiple depth slices must not overwrite each other.
        if depth > 1 && depth_pitch < slice_bytes {
            return Err(Error::TooSmall);
        }

        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        let tiled_need = if DETILE { self.bytes_from(mip) } else { self.size };
        if (tiled_len as u64) < tiled_need || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        if let Some(config) = self.render_xor {
            if water_block_copy() {
                config.copy_plane::<DETILE>(src, dst, row_pitch);
                return Ok(());
            }
            for y in 0..256 {
                // X0 and X1 select adjacent dwords in both equations.
                for x in (0..256).step_by(4) {
                    copy_run::<DETILE>(src, dst, config.offset(x, y), y * row_pitch + 4 * x, 16);
                }
            }
            return Ok(());
        }
        // All checks are done; the copies below only touch the buffers the
        // checks sized, so an error above leaves `dst` untouched.
        if self.desc.swizzle == Swizzle::LINEAR {
            for z in 0..depth {
                let (s, _) = self.split(first + z);
                let base = u64::from(s) * self.slice_size + m.offset;
                for y in 0..m.height {
                    let tiled_row = (base + u64::from(y) * u64::from(m.pitch) * n as u64) as usize;
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    copy_run::<DETILE>(src, dst, tiled_row, linear_row, bytes);
                }
            }
            return Ok(());
        }

        // The swizzle's column table holds equal contiguous runs of `k`
        // elements starting at multiples of `k`, so a row's tiled side is
        // the same runs over and over, shifted by whole blocks (a mip tail
        // shifts the grid). Detect the run width once from `pattern[0]`,
        // precompute every run's column offset, and copy each row as
        // fixed-size chunks of that width.
        if detile_fast()
            && self.walk_tile_major::<DETILE>(src, dst, m, first, row_pitch, depth_pitch, n)
        {
            return Ok(());
        }
        let Some(plan) = RowRuns::new(self, m, n) else {
            self.walk_scanned::<DETILE>(src, dst, m, first, row_pitch, depth_pitch, n, bytes);
            return Ok(());
        };
        let row_off: Vec<_> = (0..m.height).map(|y| self.row(m, y, 0)).collect();
        match plan.w {
            4 => self.walk_rows::<4, DETILE>(
                src,
                dst,
                m,
                first,
                row_pitch,
                depth_pitch,
                &plan,
                &row_off,
            ),
            8 => self.walk_rows::<8, DETILE>(
                src,
                dst,
                m,
                first,
                row_pitch,
                depth_pitch,
                &plan,
                &row_off,
            ),
            16 => self.walk_rows::<16, DETILE>(
                src,
                dst,
                m,
                first,
                row_pitch,
                depth_pitch,
                &plan,
                &row_off,
            ),
            _ => self.walk_rows::<32, DETILE>(
                src,
                dst,
                m,
                first,
                row_pitch,
                depth_pitch,
                &plan,
                &row_off,
            ),
        }
        Ok(())
    }

    /// Copies every row of the subresource with the monomorphized run width
    /// `W`. Narrow runs (4 and 8 bytes) pair two adjacent rows per iteration.
    #[allow(clippy::too_many_arguments)]
    fn walk_rows<const W: usize, const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
        plan: &RowRuns,
        row_off: &[u64],
    ) {
        let body = &plan.cols;
        // Narrow runs pair two adjacent rows per iteration, but only when
        // detiling: there the linear side is contiguous, so one split
        // separates the two rows for the whole loop. Tiling writes the
        // strided side, where the two rows' runs interleave, so it copies
        // one row per iteration.
        let pair = DETILE && W <= 8 && m.height >= 2;
        for z in 0..m.depth {
            let (s, inner) = self.split(first + z);
            // The depth bits are disjoint from the precomputed row bits.
            let base = u64::from(s) * self.slice_size
                + m.offset
                + u64::from(self.pattern[2][inner as usize]);
            let z_lin = z as usize * depth_pitch;
            let height = m.height as usize;
            let mut y = 0;
            if pair {
                while y + 1 < height {
                    let ta = (base + row_off[y]) as usize;
                    let tb = (base + row_off[y + 1]) as usize;
                    let la = z_lin + y * row_pitch;
                    let lb = z_lin + (y + 1) * row_pitch;
                    copy_row_tail::<DETILE>(src, dst, ta, la, plan);
                    copy_row_tail::<DETILE>(src, dst, tb, lb, plan);
                    copy_body_pair::<W>(src, dst, ta, la, tb, lb, body);
                    y += 2;
                }
            }
            while y < height {
                let tiled_row = (base + row_off[y]) as usize;
                let linear_row = z_lin + y * row_pitch;
                copy_row_tail::<DETILE>(src, dst, tiled_row, linear_row, plan);
                copy_body::<W, DETILE>(src, dst, tiled_row, linear_row, body);
                y += 1;
            }
        }
    }

    /// Fallback for rows without supported, aligned runs: scan the
    /// columns once for contiguous runs and copy them one by one.
    #[allow(clippy::too_many_arguments)]
    fn walk_scanned<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
        n: usize,
        bytes: usize,
    ) {
        let mut runs = Vec::new();
        let mut first_linear = 0;
        let mut first_tiled = self.column(m, 0) as usize;
        for x in 1..m.width {
            let offset = self.column(m, x) as usize;
            let at = x as usize * n;
            if offset != first_tiled + (at - first_linear) {
                runs.push((first_tiled, first_linear, at - first_linear));
                first_tiled = offset;
                first_linear = at;
            }
        }
        runs.push((first_tiled, first_linear, bytes - first_linear));
        for z in 0..m.depth {
            let (s, inner) = self.split(first + z);
            let base = u64::from(s) * self.slice_size + m.offset;
            for y in 0..m.height {
                let tiled_row = (base + self.row(m, y, inner)) as usize;
                let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                for &(tiled, linear, len) in &runs {
                    copy_run::<DETILE>(src, dst, tiled_row + tiled, linear_row + linear, len);
                }
            }
        }
    }

    /// Tile-major, zero-allocation fast path (`VICTORY_DETILE_FAST=1`) for
    /// non-tail thin tiled mips: visits one 64 KiB (or 4 KiB/256 B) tile at a
    /// time in 4-row micro-tile strips so every 64-byte cache line in a tile is
    /// consumed sequentially without 64 KiB cross-tile cache-set aliasing.
    /// Returns `false` if the mip does not fit the fast path (caller falls back
    /// to the stock scanline path).
    #[allow(clippy::too_many_arguments)]
    fn walk_tile_major<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
        n: usize,
    ) -> bool {
        if self.thick || m.tail.is_some() || self.desc.swizzle == Swizzle::LINEAR {
            return false;
        }
        let pat_x = &self.pattern[0];
        let pat_y = &self.pattern[1];
        let bw = self.block[0] as usize;
        let bh = self.block[1] as usize;
        let block_bytes = self.alignment as usize;
        if pat_x.len() != bw || pat_y.len() != bh || bw == 0 || bh == 0 || !m.pitch.is_multiple_of(self.block[0]) {
            return false;
        }
        let mut k = 1usize;
        while k < pat_x.len() && pat_x[k] == pat_x[k - 1] + n as u32 {
            k += 1;
        }
        let uniform = k.is_power_of_two()
            && bw.is_multiple_of(k)
            && (1..pat_x.len()).all(|i| (pat_x[i] == pat_x[i - 1] + n as u32) == !i.is_multiple_of(k));
        let w = k * n;
        let runs_per_tile = bw / k;
        if !uniform || !matches!(w, 4 | 8 | 16 | 32) || runs_per_tile > 256 {
            return false;
        }
        // Build the within-tile column-run offsets on the stack (zero heap alloc).
        let mut tile_cols = [0usize; 256];
        for (i, slot) in tile_cols[..runs_per_tile].iter_mut().enumerate() {
            *slot = pat_x[i * k] as usize;
        }
        let tile_cols = &tile_cols[..runs_per_tile];
        // Verify every full-run offset + W and partial-run offset + n stays
        // strictly within `block_bytes` so inner loops need zero bounds checks.
        let max_run_x = tile_cols.iter().copied().max().unwrap_or(0);
        let max_elem_x = pat_x.iter().copied().max().unwrap_or(0) as usize;
        let max_y = pat_y.iter().copied().max().unwrap_or(0) as usize;
        if max_run_x + max_y + w > block_bytes || max_elem_x + max_y + n > block_bytes {
            return false;
        }
        match w {
            4 => self.walk_tiles_w::<4, DETILE>(
                src, dst, m, first, row_pitch, depth_pitch, n, k, tile_cols, pat_y,
            ),
            8 => self.walk_tiles_w::<8, DETILE>(
                src, dst, m, first, row_pitch, depth_pitch, n, k, tile_cols, pat_y,
            ),
            16 => self.walk_tiles_w::<16, DETILE>(
                src, dst, m, first, row_pitch, depth_pitch, n, k, tile_cols, pat_y,
            ),
            _ => self.walk_tiles_w::<32, DETILE>(
                src, dst, m, first, row_pitch, depth_pitch, n, k, tile_cols, pat_y,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_tiles_w<const W: usize, const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        first: u32,
        row_pitch: usize,
        depth_pitch: usize,
        n: usize,
        k: usize,
        tile_cols: &[usize],
        pat_y: &[u32],
    ) -> bool {
        let bw = self.block[0] as usize;
        let bh = self.block[1] as usize;
        let block_bytes = self.alignment as usize;
        let pitch_blocks = (m.pitch / self.block[0]) as usize;
        let width = m.width as usize;
        let height = m.height as usize;
        let tiles_x = width.div_ceil(bw);
        let tiles_y = height.div_ceil(bh);
        let tiled_len = if DETILE { src.len() } else { dst.len() };
        // Upfront check that every touched tile fits in the tiled buffer.
        for z in 0..m.depth {
            let (s, _) = self.split(first + z);
            let base = (u64::from(s) * self.slice_size + m.offset) as usize;
            let last_tile = base + ((tiles_y - 1) * pitch_blocks + (tiles_x - 1)) * block_bytes;
            if last_tile.checked_add(block_bytes).is_none_or(|end| end > tiled_len) {
                return false;
            }
        }
        let src_ptr = src.as_ptr();
        let dst_ptr = dst.as_mut_ptr();
        for z in 0..m.depth {
            let (s, inner) = self.split(first + z);
            let base = (u64::from(s) * self.slice_size
                + m.offset
                + u64::from(self.pattern[2][inner as usize])) as usize;
            let z_lin = z as usize * depth_pitch;
            for ty in 0..tiles_y {
                let y0 = ty * bh;
                let tile_h = (height - y0).min(bh);
                let tile_row_base = base + ty * pitch_blocks * block_bytes;
                for tx in 0..tiles_x {
                    let x0 = tx * bw;
                    let tile_w = (width - x0).min(bw);
                    let full_runs = tile_w / k;
                    let rem_bytes = (tile_w % k) * n;
                    let tile_off = tile_row_base + tx * block_bytes;
                    let lin_x0 = z_lin + x0 * n;
                    let cols = &tile_cols[..full_runs];
                    let rem_col = if rem_bytes != 0 {
                        self.pattern[0][full_runs * k] as usize
                    } else {
                        0
                    };
                    let mut ly = 0usize;
                    while ly + 4 <= tile_h {
                        let ry0 = pat_y[ly] as usize;
                        let ry1 = pat_y[ly + 1] as usize;
                        let ry2 = pat_y[ly + 2] as usize;
                        let ry3 = pat_y[ly + 3] as usize;
                        let l0 = lin_x0 + (y0 + ly) * row_pitch;
                        let l1 = l0 + row_pitch;
                        let l2 = l1 + row_pitch;
                        let l3 = l2 + row_pitch;
                        // SAFETY: upfront checks proved every `tile_off + ry + cx + W`
                        // lies inside `tiled` and every `l + i * W + W` lies inside
                        // `linear` (which is non-overlapping with `tiled`).
                        unsafe {
                            if DETILE {
                                let t = src_ptr.add(tile_off);
                                let mut d0 = dst_ptr.add(l0);
                                let mut d1 = dst_ptr.add(l1);
                                let mut d2 = dst_ptr.add(l2);
                                let mut d3 = dst_ptr.add(l3);
                                for &cx in cols {
                                    std::ptr::copy_nonoverlapping(t.add(ry0 + cx), d0, W);
                                    std::ptr::copy_nonoverlapping(t.add(ry1 + cx), d1, W);
                                    std::ptr::copy_nonoverlapping(t.add(ry2 + cx), d2, W);
                                    std::ptr::copy_nonoverlapping(t.add(ry3 + cx), d3, W);
                                    d0 = d0.add(W);
                                    d1 = d1.add(W);
                                    d2 = d2.add(W);
                                    d3 = d3.add(W);
                                }
                                if rem_bytes != 0 {
                                    std::ptr::copy_nonoverlapping(t.add(ry0 + rem_col), d0, rem_bytes);
                                    std::ptr::copy_nonoverlapping(t.add(ry1 + rem_col), d1, rem_bytes);
                                    std::ptr::copy_nonoverlapping(t.add(ry2 + rem_col), d2, rem_bytes);
                                    std::ptr::copy_nonoverlapping(t.add(ry3 + rem_col), d3, rem_bytes);
                                }
                            } else {
                                let t = dst_ptr.add(tile_off);
                                let mut s0 = src_ptr.add(l0);
                                let mut s1 = src_ptr.add(l1);
                                let mut s2 = src_ptr.add(l2);
                                let mut s3 = src_ptr.add(l3);
                                for &cx in cols {
                                    std::ptr::copy_nonoverlapping(s0, t.add(ry0 + cx), W);
                                    std::ptr::copy_nonoverlapping(s1, t.add(ry1 + cx), W);
                                    std::ptr::copy_nonoverlapping(s2, t.add(ry2 + cx), W);
                                    std::ptr::copy_nonoverlapping(s3, t.add(ry3 + cx), W);
                                    s0 = s0.add(W);
                                    s1 = s1.add(W);
                                    s2 = s2.add(W);
                                    s3 = s3.add(W);
                                }
                                if rem_bytes != 0 {
                                    std::ptr::copy_nonoverlapping(s0, t.add(ry0 + rem_col), rem_bytes);
                                    std::ptr::copy_nonoverlapping(s1, t.add(ry1 + rem_col), rem_bytes);
                                    std::ptr::copy_nonoverlapping(s2, t.add(ry2 + rem_col), rem_bytes);
                                    std::ptr::copy_nonoverlapping(s3, t.add(ry3 + rem_col), rem_bytes);
                                }
                            }
                        }
                        ly += 4;
                    }
                    while ly < tile_h {
                        let ry = pat_y[ly] as usize;
                        let l0 = lin_x0 + (y0 + ly) * row_pitch;
                        // SAFETY: as above.
                        unsafe {
                            if DETILE {
                                let t = src_ptr.add(tile_off + ry);
                                let mut d0 = dst_ptr.add(l0);
                                for &cx in cols {
                                    std::ptr::copy_nonoverlapping(t.add(cx), d0, W);
                                    d0 = d0.add(W);
                                }
                                if rem_bytes != 0 {
                                    std::ptr::copy_nonoverlapping(t.add(rem_col), d0, rem_bytes);
                                }
                            } else {
                                let t = dst_ptr.add(tile_off + ry);
                                let mut s0 = src_ptr.add(l0);
                                for &cx in cols {
                                    std::ptr::copy_nonoverlapping(s0, t.add(cx), W);
                                    s0 = s0.add(W);
                                }
                                if rem_bytes != 0 {
                                    std::ptr::copy_nonoverlapping(s0, t.add(rem_col), rem_bytes);
                                }
                            }
                        }
                        ly += 1;
                    }
                }
            }
        }
        true
    }
}

/// One tiled row's contiguous runs, detected once per copy from the
/// swizzle pattern's column table: equal runs of `k` elements starting at
/// multiples of `k`, so the row's tiled side repeats the same runs shifted
/// by whole blocks (a mip tail shifts the grid). `cols` holds the tiled
/// byte offsets of the full-width runs, which are contiguous on the linear side.
struct RowRuns {
    w: usize,
    cols: Vec<usize>,
    /// A short last run: (tiled offset, linear offset, bytes).
    tail: Option<(usize, usize, usize)>,
}

impl RowRuns {
    /// Detects the uniform runs of mip `m`'s rows for copy widths 4, 8, 16 or 32.
    fn new(layout: &Layout, m: &Mip, n: usize) -> Option<RowRuns> {
        let pat = &layout.pattern[0];
        let bw = layout.block[0] as usize;
        let mut k = 1usize;
        while k < pat.len() && pat[k] == pat[k - 1] + n as u32 {
            k += 1;
        }
        let uniform = k.is_power_of_two()
            && pat.len() == bw
            && bw.is_multiple_of(k)
            && (1..pat.len()).all(|i| (pat[i] == pat[i - 1] + n as u32) == !i.is_multiple_of(k));
        let w = k * n;
        // GFX10 tail shifts use whole micro tiles, which start on run boundaries.
        let shift = m.tail.map_or(0, |t| t.x as usize);
        if !uniform || !matches!(w, 4 | 8 | 16 | 32) || !shift.is_multiple_of(k) {
            return None;
        }
        let width = m.width as usize;
        let tail_start = width - width % k;
        let column = |x| layout.column(m, x as u32) as usize;
        let cols = (0..tail_start).step_by(k).map(column).collect();
        let tail = (tail_start < width)
            .then(|| (column(tail_start), tail_start * n, (width - tail_start) * n));
        Some(RowRuns { w, cols, tail })
    }
}

fn copy_run<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    dst[to..][..len].copy_from_slice(&src[from..][..len]);
}

/// Copies the last run if the row ends partway through it.
fn copy_row_tail<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled_row: usize,
    linear_row: usize,
    plan: &RowRuns,
) {
    if let Some((off, lin, len)) = plan.tail {
        copy_run::<DETILE>(src, dst, tiled_row + off, linear_row + lin, len);
    }
}

/// Copies one row's uniform runs: `W` bytes each, contiguous on the linear
/// side, at the precomputed column offsets on the tiled side.
fn copy_body<const W: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled_row: usize,
    lin_base: usize,
    cols: &[usize],
) {
    if DETILE {
        let linear = &mut dst[lin_base..][..cols.len() * W];
        let (chunks, _) = linear.as_chunks_mut::<W>();
        let tiled = &src[tiled_row..];
        for (out, &off) in chunks.iter_mut().zip(cols) {
            out.copy_from_slice(&tiled[off..][..W]);
        }
    } else {
        let linear = &src[lin_base..][..cols.len() * W];
        let (chunks, _) = linear.as_chunks::<W>();
        let tiled = &mut dst[tiled_row..];
        for (input, &off) in chunks.iter().zip(cols) {
            tiled[off..][..W].copy_from_slice(input);
        }
    }
}

/// Copies the uniform runs of two adjacent rows in one loop while
/// detiling: with narrow runs the per-copy loop overhead matters, and the
/// two rows' linear bodies are a whole row apart, so one split separates
/// them and the loop hands the core two independent read streams.
#[allow(clippy::too_many_arguments)]
fn copy_body_pair<const W: usize>(
    src: &[u8],
    dst: &mut [u8],
    ta: usize,
    la: usize,
    tb: usize,
    lb: usize,
    cols: &[usize],
) {
    let len = cols.len() * W;
    let (da, db) = dst.split_at_mut(lb);
    let (ca, _) = da[la..][..len].as_chunks_mut::<W>();
    let (cb, _) = db[..len].as_chunks_mut::<W>();
    let sa = &src[ta..];
    let sb = &src[tb..];
    for ((oa, ob), &off) in ca.iter_mut().zip(cb.iter_mut()).zip(cols) {
        oa.copy_from_slice(&sa[off..][..W]);
        ob.copy_from_slice(&sb[off..][..W]);
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 | 190 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => 32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros(),
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: Layout::new(&plane(f.bytes))?,
        }];
        if f.stencil {
            let layout = Layout::new(&plane(1))?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_xor_water_matches_both_consoles_with_padded_rows() {
        // Golden FNV-1a digests of every tiled byte from XCL 85e3826's
        // independent GFX10 tiler. Each texel stores its own linear index.
        let desc = Desc { dimension: Dimension::Tex2d, width: 256, height: 256,
            depth: 1, mips: 1, element_bytes: 4, block: 1, samples: 1,
            swizzle: Swizzle::SW_64KB_R_X };
        let pitch = 1040;
        let mut linear = vec![0xfe; 255 * pitch + 1024];
        for y in 0..256usize {
            for x in 0..256usize {
                let at = y * pitch + 4 * x;
                linear[at..at + 4].copy_from_slice(&((y * 256 + x) as u32).to_le_bytes());
            }
        }
        for (cfg, expected) in [(RenderPipeConfig::Pipes8Packers4, 0xc0e94c4e1b16af25),
            (RenderPipeConfig::Pipes32Packers8, 0x49527ce701b6e325)] {
            let mut layout = Layout::new(&desc).unwrap();
            assert!(!layout.addressable());
            layout.configure_render_xor(cfg);
            let mut tiled = vec![0xbc; layout.size as usize];
            layout.tile(&mut tiled, 0, 0, &linear, pitch, 256 * pitch).unwrap();
            let digest = tiled.iter().fold(0xcbf29ce484222325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
            assert_eq!(digest, expected);
            for y in 0..256u32 {
                for x in 0..256u32 {
                    let at = layout.offset(0, x, y, 0).unwrap() as usize;
                    assert_eq!(&tiled[at..at + 4], &(y * 256 + x).to_le_bytes());
                }
            }
            let mut round_trip = vec![0xfe; linear.len()];
            layout.detile(&tiled, 0, 0, &mut round_trip, pitch, 256 * pitch).unwrap();
            assert_eq!(round_trip, linear);

            let mut blocked = vec![0xbc; tiled.len()];
            cfg.copy_plane::<false>(&linear, &mut blocked, pitch);
            assert_eq!(blocked, tiled);
            round_trip.fill(0xfe);
            cfg.copy_plane::<true>(&blocked, &mut round_trip, pitch);
            assert_eq!(round_trip, linear);
        }
    }

    #[test]
    fn a_wider_element_in_the_xor_layout_is_refused_rather_than_guessed() {
        // The ocean's height map above is 4 bytes per texel and is the one
        // `_X` layout transcribed here (addrlib's
        // GFX10_SW_64K_R_X_1xaa_RBPLUS_PATINFO, 4 bytes/element). A texture
        // of the same mode and size with a wider element needs its own axis
        // tables (a 64 KiB block holds 128x64 of them, not 128x128):
        // `configure_render_xor` must leave those unaddressed, because a
        // pattern scaled or guessed from the 4-byte one would put every
        // texel where the console's reader does not look. This test is what
        // to change when the tables land.
        for bpe in [2u32, 8, 16] {
            let desc = Desc {
                dimension: Dimension::Tex2d,
                width: 256,
                height: 256,
                depth: 1,
                mips: 1,
                element_bytes: bpe,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_R_X,
            };
            let mut layout = Layout::new(&desc).unwrap();
            for cfg in [RenderPipeConfig::Pipes8Packers4, RenderPipeConfig::Pipes32Packers8] {
                layout.configure_render_xor(cfg);
            }
            assert!(!layout.addressable(), "{bpe} bytes per texel");
            let mut tiled = vec![0u8; layout.size as usize];
            let linear = vec![0u8; 256 * 256 * bpe as usize];
            let pitch = 256 * bpe as usize;
            assert_eq!(layout.offset(0, 0, 0, 0), Err(Error::Unsupported), "{bpe} bytes per texel");
            assert_eq!(layout.tile(&mut tiled, 0, 0, &linear, pitch, 0), Err(Error::Unsupported));
        }
    }

    #[test]
    fn the_copies_refuse_exactly_the_layouts_that_are_not_addressable() {
        // `crate::texback` skips a copy back exactly when `addressable` is
        // false, relying on `walk` (`tile`, `detile`) refusing no more and
        // no less: a copy it made instead could only be dropped, and one it
        // skipped could have landed. Pinned over every mode, element size
        // and sample count a layout takes.
        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
            Swizzle::SW_64KB_S_T,
            Swizzle::SW_64KB_D_T,
            Swizzle::SW_4KB_S_X,
            Swizzle::SW_4KB_D_X,
            Swizzle::SW_4KB_R_X,
            Swizzle::SW_64KB_Z_X,
            Swizzle::SW_64KB_S_X,
            Swizzle::SW_64KB_D_X,
            Swizzle::SW_64KB_R_X,
        ] {
            for samples in [1u32, 2, 4, 8] {
                for bpe in [1u32, 2, 4, 8, 16] {
                    let desc = Desc {
                        dimension: Dimension::Tex2d,
                        width: 64,
                        height: 64,
                        depth: 1,
                        mips: 1,
                        element_bytes: bpe,
                        block: 1,
                        samples,
                        swizzle,
                    };
                    let Ok(layout) = Layout::new(&desc) else {
                        continue;
                    };
                    let linear = vec![0u8; 64 * 64 * bpe as usize];
                    let mut tiled = vec![0u8; layout.size as usize];
                    let pitch = 64 * bpe as usize;
                    let at = swizzle.0;
                    assert_eq!(layout.offset(0, 0, 0, 0).is_ok(), layout.addressable(), "mode {at}, {samples}x, {bpe} bytes");
                    assert_eq!(
                        layout.tile(&mut tiled, 0, 0, &linear, pitch, 0).is_ok(),
                        layout.addressable(),
                        "mode {at}, {samples}x, {bpe} bytes"
                    );
                }
            }
        }
    }

    fn desc(w: u32, h: u32, mips: u32, bpe: u32, swizzle: Swizzle) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block: 1,
            samples: 1,
            swizzle,
        }
    }

    const RGBA8_TEXTURE: TextureDesc = TextureDesc {
        dimension: Dimension::Tex2d,
        width: 4,
        height: 4,
        depth_or_array: 1,
        mips: 1,
        format: 28, // R8G8B8A8_UNORM
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    };

    #[test]
    fn bc_formats_accept_single_sample_layouts() {
        for format in (70..=84).chain(94..=99) {
            let desc = TextureDesc {
                format,
                ..RGBA8_TEXTURE
            };
            assert!(Texture::new(&desc).is_ok(), "DXGI format {format}");
        }
    }

    #[test]
    fn bc_formats_reject_multisampled_layouts() {
        // DXGI BC1 through BC5, then BC6H and BC7.
        for format in (70..=84).chain(94..=99) {
            for samples in [2, 4, 8] {
                let desc = TextureDesc {
                    format,
                    samples,
                    swizzle: Swizzle::SW_64KB_R_X,
                    ..RGBA8_TEXTURE
                };
                assert_eq!(
                    Texture::new(&desc),
                    Err(Error::Invalid),
                    "DXGI format {format} with {samples} samples"
                );
            }
        }
    }

    #[test]
    fn uncompressed_formats_keep_multisample_layout_rules() {
        let color = TextureDesc {
            samples: 4,
            swizzle: Swizzle::SW_64KB_R_X,
            ..RGBA8_TEXTURE
        };
        assert!(Texture::new(&color).is_ok());

        let packed = TextureDesc {
            format: 24, // R10G10B10A2_UNORM
            ..color
        };
        assert!(Texture::new(&packed).is_ok());

        let depth = TextureDesc {
            format: 40, // D32_FLOAT
            swizzle: Swizzle::SW_64KB_Z_X,
            ..color
        };
        assert!(Texture::new(&depth).is_ok());

        let linear = TextureDesc {
            swizzle: Swizzle::LINEAR,
            ..color
        };
        assert_eq!(Texture::new(&linear), Err(Error::Invalid));
    }

    #[test]
    fn linear_layouts_require_one_sample() {
        let linear = desc(256, 256, 1, 4, Swizzle::LINEAR);
        let single = Layout::new(&linear).unwrap();
        assert!(single.addressable());
        assert_eq!(single.size, 256 * 256 * 4);

        for samples in [2, 4, 8] {
            let multisampled = Desc { samples, ..linear };
            assert_eq!(Layout::new(&multisampled), Err(Error::Invalid));

            let tiled = Layout::new(&Desc {
                swizzle: Swizzle::SW_64KB_R_X,
                ..multisampled
            })
            .unwrap();
            assert_eq!(tiled.size, single.size * u64::from(samples));
        }
    }

    #[test]
    fn console_formats_have_layouts() {
        for (dxgi, bytes) in [(189, 4), (190, 1), (191, 4)] {
            assert_eq!(
                format(dxgi),
                Some(Format {
                    bytes,
                    block: 1,
                    stencil: false
                })
            );
        }
    }

    /// Sizes past the hardware's 16384 texels per side are refused instead
    /// of overflowing the size arithmetic (found by random-input testing).
    #[test]
    fn extents_past_the_hardware_limit_are_invalid() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_D_X] {
            let largest = Layout::new(&desc(MAX_EXTENT, MAX_EXTENT, 15, 16, swizzle)).unwrap();
            assert!(largest.size >= u64::from(MAX_EXTENT) * u64::from(MAX_EXTENT) * 16);
            for (w, h) in [
                (MAX_EXTENT + 1, 1),
                (1, MAX_EXTENT + 1),
                (u32::MAX, u32::MAX),
            ] {
                let result = Layout::new(&desc(w, h, 1, 16, swizzle));
                assert_eq!(result, Err(Error::Invalid), "{w}x{h}");
            }
            let mut deep = desc(1, 1, 1, 16, swizzle);
            deep.depth = u32::MAX;
            assert_eq!(Layout::new(&deep), Err(Error::Invalid));
        }
    }

    #[test]
    fn blocks_hold_their_size_in_elements() {
        for log2 in [8u32, 12, 16] {
            let swizzle = match log2 {
                8 => Swizzle::SW_256B_S,
                12 => Swizzle::SW_4KB_S,
                _ => Swizzle::SW_64KB_D,
            };
            for e in 0..5 {
                let l = Layout::new(&desc(1, 1, 1, 1 << e, swizzle)).unwrap();
                let [w, h, d] = l.block;
                assert_eq!(u64::from(w * h * d) << e, 1 << log2, "{log2} {e}");
                // The pattern covers exactly the block's coordinates.
                assert_eq!(l.pattern[0].len() as u32, w);
                assert_eq!(l.pattern[1].len() as u32, h);
            }
        }
        // 64 KiB, 16-byte elements: 64x64 (a 256x256 BC7 texture).
        let l = Layout::new(&desc(64, 64, 1, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.block, [64, 64, 1]);
        assert_eq!((l.size, l.alignment), (65536, 65536));
    }

    /// Every element of every mip and slice lands on its own address, inside
    /// the texture, and tiling then detiling gives the rows back.
    #[test]
    fn addresses_are_a_bijection_and_copies_round_trip() {
        let cases = [
            desc(64, 64, 7, 16, Swizzle::SW_64KB_D),
            desc(100, 60, 7, 4, Swizzle::SW_64KB_D),
            desc(250, 175, 8, 8, Swizzle::SW_4KB_S),
            desc(33, 17, 6, 1, Swizzle::SW_4KB_D),
            desc(40, 9, 3, 2, Swizzle::SW_64KB_S),
            desc(30, 20, 5, 4, Swizzle::LINEAR),
            desc(83, 31, 6, 1, Swizzle::SW_256B_S),
            Desc {
                block: 4,
                ..desc(109, 71, 6, 16, Swizzle::SW_256B_D)
            },
            Desc {
                depth: 3,
                ..desc(70, 70, 4, 16, Swizzle::SW_4KB_S)
            },
            Desc {
                dimension: Dimension::Tex3d,
                depth: 16,
                ..desc(64, 32, 7, 4, Swizzle::SW_4KB_S)
            },
        ];
        for d in cases {
            let l = Layout::new(&d).unwrap();
            let mut seen = vec![false; l.size as usize];
            let mut tiled = vec![0u8; l.size as usize];
            let n = d.element_bytes as usize;
            let slices = if d.dimension == Dimension::Tex3d { 1 } else { d.depth };
            for slice in 0..slices {
                for mip in 0..d.mips {
                    let m = l.mips[mip as usize];
                    let active = m.width as usize * n;
                    let row = active + 13;
                    let plane = row * m.height as usize + 11;
                    let linear: Vec<u8> = (0..plane * m.depth as usize)
                        .map(|i| (i * 7 + mip as usize * 13 + slice as usize) as u8)
                        .collect();
                    l.tile(&mut tiled, mip, slice, &linear, row, plane).unwrap();
                    let mut back = vec![0xcc; linear.len()];
                    l.detile(&tiled, mip, slice, &mut back, row, plane).unwrap();
                    for z in 0..m.depth {
                        let base = z as usize * plane;
                        for y in 0..m.height {
                            let start = base + y as usize * row;
                            assert_eq!(back[start..start + active], linear[start..start + active]);
                            assert!(back[start + active..start + row].iter().all(|&b| b == 0xcc));
                            for x in 0..m.width {
                                let at = l.offset(mip, x, y, slice + z).unwrap() as usize;
                                let source = start + x as usize * n;
                                assert_eq!(tiled[at..at + n], linear[source..source + n]);
                                assert!(at + n <= seen.len(), "{d:?} mip {mip} outside");
                                assert!(at.is_multiple_of(n));
                                assert!(!seen[at], "{d:?} mip {mip} ({x},{y},{z}) twice");
                                seen[at] = true;
                            }
                        }
                        assert!(back[base + plane - 11..base + plane].iter().all(|&b| b == 0xcc));
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_chunks_match_element_offsets_with_odd_row_pitches() {
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            for n in [1, 2, 4, 8, 16] {
                let l = Layout::new(&Desc {
                    depth: 2,
                    ..desc(73, 39, 7, n, swizzle)
                })
                .unwrap();
                let n = n as usize;
                let tiled: Vec<_> = (0..l.size)
                    .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
                    .collect();
                let mut retiled = vec![0xbb; tiled.len()];
                let mut expected_tiled = retiled.clone();
                for slice in 0..l.slices {
                    for (mip, m) in l.mips.iter().enumerate() {
                        let mip = mip as u32;
                        let bytes = m.width as usize * n;
                        let pitch = bytes + 3;
                        // Keep padding between rows, with exactly the active
                        // bytes in the last row.
                        let len = (m.height as usize - 1) * pitch + bytes;
                        let mut linear = vec![0xcc; len];
                        let mut expected = linear.clone();
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let src = l.offset(mip, x, y, slice).unwrap() as usize;
                                let dst = y as usize * pitch + x as usize * n;
                                expected[dst..][..n].copy_from_slice(&tiled[src..][..n]);
                                expected_tiled[src..][..n].copy_from_slice(&tiled[src..][..n]);
                            }
                        }
                        l.detile(&tiled, mip, slice, &mut linear, pitch, len)
                            .unwrap();
                        assert_eq!(linear, expected, "{swizzle:?} {n} mip {mip} slice {slice}");
                        l.tile(&mut retiled, mip, slice, &expected, pitch, len)
                            .unwrap();
                    }
                }
                assert_eq!(retiled, expected_tiled, "{swizzle:?} {n}");
            }
        }
    }

    /// Hand-checked: in a 64 KiB `D` block of 4-byte elements, x bits go to
    /// address bits 2, 3, 6, 9, 11, 13, 15 and y bits to 4, 5, 7, 8, 10, 12,
    /// 14; a 4 KiB `S` block of 16-byte elements is 16x16 with y first.
    #[test]
    fn hand_checked_addresses() {
        let l = Layout::new(&desc(128, 128, 1, 4, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 2));
        assert_eq!(l.offset(0, 4, 0, 0), Ok(1 << 6));
        assert_eq!(l.offset(0, 0, 4, 0), Ok(1 << 7));
        assert_eq!(l.offset(0, 0, 8, 0), Ok(1 << 8));
        assert_eq!(l.offset(0, 64, 64, 0), Ok((1 << 15) | (1 << 14)));
        let l = Layout::new(&desc(32, 32, 1, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.block, [16, 16, 1]);
        assert_eq!(l.offset(0, 0, 1, 0), Ok(1 << 4));
        assert_eq!(l.offset(0, 1, 0, 0), Ok(1 << 6));
        // Blocks row by row: (16, 0) is the second block, (0, 16) the third.
        assert_eq!(l.offset(0, 16, 0, 0), Ok(4096));
        assert_eq!(l.offset(0, 0, 16, 0), Ok(8192));
    }

    #[test]
    fn layouts_share_identical_swizzle_tables() {
        for (swizzle, kind, dimension, block_log2) in [
            (Swizzle::SW_256B_S, 0, Dimension::Tex2d, 8),
            (Swizzle::SW_256B_D, 1, Dimension::Tex2d, 8),
            (Swizzle::SW_4KB_S, 0, Dimension::Tex2d, 12),
            (Swizzle::SW_4KB_D, 1, Dimension::Tex2d, 12),
            (Swizzle::SW_64KB_S, 0, Dimension::Tex2d, 16),
            (Swizzle::SW_64KB_D, 1, Dimension::Tex2d, 16),
            (Swizzle::SW_4KB_S, 2, Dimension::Tex3d, 12),
            (Swizzle::SW_64KB_S, 2, Dimension::Tex3d, 16),
        ] {
            for element_log2 in 0..5 {
                let d = Desc {
                    dimension,
                    depth: 8,
                    ..desc(128, 96, 7, 1 << element_log2, swizzle)
                };
                let first = Layout::new(&d).unwrap();
                let second = Layout::new(&Desc {
                    width: 32,
                    height: 24,
                    mips: 3,
                    depth: 1,
                    ..d
                })
                .unwrap();
                let expected = pattern(kind, element_log2, block_log2).map(|bits| spread(&bits));
                assert_eq!(first.pattern, &expected);
                assert!(std::ptr::eq(first.pattern, second.pattern));
                assert!(std::ptr::eq(first.pattern, first.clone().pattern));
            }
        }
    }

    /// A 256x256 BC7 chain in 64 KiB `D`: one tail block holding mips 1-8,
    /// then mip 0; mip 1 sits at x = 32 elements, 32 KiB into the tail.
    #[test]
    fn mip_tail_comes_first() {
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_64KB_D)).unwrap();
        assert_eq!(l.first_tail_mip, 1);
        assert_eq!(l.size, 2 * 65536);
        assert_eq!(l.mips[0].offset, 65536);
        assert_eq!(
            l.mips[1].tail,
            Some(Tail {
                offset: 32768,
                x: 32,
                y: 0
            })
        );
        assert_eq!(l.offset(1, 0, 0, 0), Ok(32768));
        // 4 KiB blocks hold fewer tail mips: 16x16 BC7 mips stay outside.
        let l = Layout::new(&desc(64, 64, 9, 16, Swizzle::SW_4KB_S)).unwrap();
        assert_eq!(l.first_tail_mip, 3);
        assert_eq!(l.mips[2].offset, 4096);
        assert_eq!(l.mips[1].offset, 8192);
        assert_eq!(l.mips[0].offset, 8192 + 16384);
    }

    /// A volume deeper than its block keeps its whole chain in the tail when
    /// every mip's width and height fit it (addrlib's `mipChainInTail`): each
    /// depth slab has its own tail block, holding that slab's slices of
    /// every mip. 16x16x64 in 64 KiB `S` blocks of 32x32x16 is four slabs
    /// of one block; mip 1's 32 slices span the first two. Addresses from
    /// addrlib, as in [`layouts_match_addrlib`].
    #[test]
    fn deep_volumes_keep_their_chain_in_each_slabs_tail() {
        let l = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 64,
            ..desc(16, 16, 4, 4, Swizzle::SW_64KB_S)
        })
        .unwrap();
        assert_eq!(l.block, [32, 32, 16]);
        assert_eq!((l.first_tail_mip, l.size), (0, 4 * 65536));
        for (mip, x, y, z, address) in [
            (0, 0, 0, 0, 32768),
            (0, 0, 0, 15, 42128),
            (0, 0, 0, 16, 65536 + 32768),
            (0, 15, 15, 63, 3 * 65536 + 49148),
            (1, 0, 0, 0, 16384),
            (1, 0, 0, 16, 65536 + 16384),
            (1, 0, 0, 31, 65536 + 25744),
            (2, 0, 0, 0, 4096),
            (3, 1, 1, 7, 3740),
        ] {
            let at = l.offset(mip, x, y, z);
            assert_eq!(at, Ok(address), "mip {mip} ({x},{y},{z})");
        }
    }

    /// Layouts as AMD's addrlib computes them (Mesa `src/amd/addrlib` at ed09d38,
    /// `Addr2ComputeSurfaceInfo` and `Addr2ComputeSurfaceAddrFromCoord`,
    /// Navi 21 settings, no pipe-bank XOR): its surface size, its first mip
    /// in the tail (`mipChainInTail` is 0; linear has no tail) and an
    /// FNV-1a hash of the address of every element (mips in order, then
    /// slices, rows and columns; 8 little-endian bytes each). Element sizes
    /// 1-16 bytes, block compression, arrays, mip tails and deep volumes, in
    /// every mode [`Layout::offset`] addresses.
    #[test]
    fn layouts_match_addrlib() {
        use Dimension::{Tex1d, Tex2d, Tex3d};
        #[rustfmt::skip]
        let cases = [
            // mode, dimension, element bytes, texels per element side,
            // [width, height, depth or array], mips,
            //     (size, first tail mip, hash)
            (Swizzle::SW_256B_S, Tex2d, 1, 1, [83, 31, 1], 6,
                (5120, 6, 0x435e_9cad_96ff_dd81)),
            (Swizzle::SW_256B_D, Tex2d, 16, 4, [109, 71, 1], 6,
                (13824, 6, 0xbc2b_b84f_c528_7cb3)),
            (Swizzle::SW_4KB_S, Tex2d, 8, 1, [250, 175, 1], 8,
                (495616, 4, 0x1e87_7240_4dcd_c56e)),
            (Swizzle::SW_4KB_S, Tex2d, 16, 1, [70, 70, 3], 4,
                (479232, 4, 0xf948_6d1d_511c_d75c)),
            (Swizzle::SW_4KB_D, Tex2d, 1, 1, [33, 17, 1], 6,
                (8192, 1, 0xaae1_0e3f_15a1_892e)),
            (Swizzle::SW_64KB_S, Tex2d, 2, 1, [40, 9, 1], 3,
                (65536, 0, 0xf7a3_7fe6_41c2_d565)),
            (Swizzle::SW_64KB_S, Tex2d, 4, 1, [100, 60, 6], 7,
                (786432, 1, 0xe6b7_50a0_b65e_09a3)),
            (Swizzle::SW_64KB_S, Tex2d, 8, 1, [65, 33, 1], 7,
                (131072, 1, 0xdf0a_7ddb_9b93_41ee)),
            (Swizzle::SW_64KB_D, Tex2d, 16, 4, [256, 256, 1], 9,
                (131072, 1, 0xe569_7630_03d8_3e28)),
            (Swizzle::SW_64KB_D, Tex2d, 4, 1, [100, 60, 1], 7,
                (131072, 1, 0xb1db_1641_adaf_77a6)),
            (Swizzle::SW_64KB_D, Tex2d, 1, 1, [255, 129, 2], 8,
                (262144, 1, 0xd706_42f5_9a01_5115)),
            (Swizzle::LINEAR, Tex2d, 4, 1, [30, 20, 1], 5,
                (10240, 5, 0x819a_9c12_81e6_40f2)),
            (Swizzle::LINEAR, Tex2d, 2, 1, [17, 9, 3], 5,
                (15360, 5, 0xbf1a_74f1_7803_df62)),
            (Swizzle::LINEAR, Tex1d, 4, 1, [1000, 1, 1], 10,
                (9216, 10, 0xd37e_f9ac_a5de_cab4)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [64, 32, 16], 7,
                (188416, 3, 0xf06b_d42a_7183_90e6)),
            (Swizzle::SW_4KB_S, Tex3d, 4, 1, [4, 4, 16], 5,
                (8192, 0, 0xbf87_001b_ad72_d375)),
            (Swizzle::SW_4KB_S, Tex3d, 1, 1, [1, 1, 17], 2,
                (8192, 0, 0xcdf4_4ee3_33e5_e03d)),
            (Swizzle::SW_64KB_S, Tex3d, 4, 1, [16, 16, 64], 4,
                (262144, 0, 0x5d1a_a7af_c371_e8e5)),
            (Swizzle::SW_64KB_S, Tex3d, 1, 1, [8, 8, 128], 4,
                (262144, 0, 0x8fec_f010_6542_6225)),
            (Swizzle::SW_64KB_S, Tex3d, 16, 1, [33, 17, 40], 6,
                (1966080, 3, 0xec9c_fd44_b89c_2fd5)),
            (Swizzle::LINEAR, Tex3d, 4, 1, [9, 7, 5], 3,
                (16640, 3, 0x6d5b_351d_4a3d_7b5a)),
        ];
        for (swizzle, dimension, element_bytes, block, extent, mips, expected) in cases {
            let [width, height, depth] = extent;
            let d = Desc {
                dimension,
                width,
                height,
                depth,
                mips,
                element_bytes,
                block,
                samples: 1,
                swizzle,
            };
            let l = Layout::new(&d).unwrap();
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (mip, m) in (0..).zip(&l.mips) {
                let slices = if dimension == Tex3d { m.depth } else { depth };
                for z in 0..slices {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            for byte in l.offset(mip, x, y, z).unwrap().to_le_bytes() {
                                h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
                            }
                        }
                    }
                }
            }
            assert_eq!((l.size, l.first_tail_mip, h), expected, "{d:?}");
        }
    }

    /// The smaller mips lie first: they are read from the memory that holds
    /// them alone, as from the whole texture's.
    #[test]
    fn smaller_mips_need_only_the_start_of_the_texture() {
        for swizzle in [Swizzle::SW_4KB_S, Swizzle(9)] {
            let l = Layout::new(&Desc { block: 4, ..desc(1024, 1024, 9, 8, swizzle) }).unwrap();
            assert_eq!(l.bytes_from(0), l.size);
            let needs: Vec<u64> = (0..9).map(|mip| l.bytes_from(mip)).collect();
            assert!(needs.windows(2).all(|w| w[0] >= w[1]), "{needs:?}");
            assert!(needs[3] * 4 < l.size, "{needs:?}");
            let tiled: Vec<u8> = (0..l.size).map(|i| ((i * 7) >> 3) as u8).collect();
            for mip in 1..9 {
                let m = l.mips[mip as usize];
                let pitch = m.width as usize * 8;
                let read = |tiled: &[u8]| {
                    let mut linear = vec![0; pitch * m.height as usize];
                    l.detile(tiled, mip, 0, &mut linear, pitch, pitch * m.height as usize).map(|()| linear)
                };
                let len = l.bytes_from(mip) as usize;
                assert_eq!(read(&tiled[..len]), read(&tiled));
                assert_eq!(read(&tiled[..len - 1]), Err(Error::TooSmall));
            }
        }
        // Slices each hold their chain: the whole texture.
        let l = Layout::new(&Desc { depth: 2, block: 4, ..desc(1024, 1024, 9, 8, Swizzle::SW_4KB_S) }).unwrap();
        assert_eq!(l.bytes_from(4), l.size);
    }

    #[test]
    fn depth_stencil_is_two_planes() {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1920,
            height: 1080,
            depth_or_array: 1,
            mips: 1,
            format: 20,
            samples: 1,
            swizzle: Swizzle::SW_64KB_Z_X,
        })
        .unwrap();
        assert_eq!(t.planes.len(), 2);
        // 4-byte depth in 128x128 blocks, 1-byte stencil in 256x256 blocks.
        assert_eq!(t.planes[0].layout.size, 1920 * 1152 * 4);
        assert_eq!(t.planes[1].offset, t.planes[0].layout.size);
        assert_eq!(t.planes[1].layout.size, 2048 * 1280);
        assert!(!t.planes[0].layout.addressable());
    }

    #[test]
    fn texture_copies_reject_overflowing_pitches() {
        let layout = Layout::new(&desc(4, 2, 1, 4, Swizzle::LINEAR)).unwrap();
        let mut tiled = vec![0; layout.size as usize];
        let mut linear = [0; 32];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear, usize::MAX, 0),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn texture_copies_reject_truncated_large_arrays_before_writing() {
        let layout = Layout::new(&Desc {
            depth: MAX_EXTENT,
            ..desc(256, 1024, 1, 1, Swizzle::LINEAR)
        })
        .unwrap();
        assert_eq!(layout.size, 1 << 32);
        let mut tiled = [0x5a; 256];
        let mut linear = vec![0xa5; 256 * 1024];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, 256, 0),
            Err(Error::TooSmall)
        );
        assert!(linear.iter().all(|&byte| byte == 0xa5));
        assert_eq!(
            layout.tile(&mut tiled, 0, 0, &linear, 256, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(tiled, [0x5a; 256]);
    }

    fn volume_pitch_layout(swizzle: Swizzle) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            ..desc(4, 2, 1, 4, swizzle)
        })
        .unwrap()
    }

    #[test]
    fn depth_pitch_rejects_overlapping_detile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let tiled = vec![0x42; l.size as usize];
            let mut linear = [0xcc; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.detile(&tiled, 0, 0, &mut linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert_eq!(linear, [0xcc; 72]);
            }
        }
    }

    #[test]
    fn depth_pitch_rejects_overlapping_tile() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);
            let mut tiled = vec![0xcc; l.size as usize];
            let linear = [0x42; 72];

            for pitch in [0, 16, 35] {
                assert_eq!(
                    l.tile(&mut tiled, 0, 0, &linear, 20, pitch),
                    Err(Error::TooSmall),
                    "{swizzle:?}, pitch {pitch}"
                );

                assert!(tiled.iter().all(|&b| b == 0xcc));
            }
        }
    }

    #[test]
    fn depth_pitch_accepts_exact_and_padded_slices() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
            let l = volume_pitch_layout(swizzle);

            for pitch in [36usize, 40, 64] {
                let len = pitch + 36;
                let mut tiled = vec![0; l.size as usize];

                let linear: Vec<u8> = (0..len).map(|i| i as u8).collect();

                let mut back = vec![0xcc; len];

                l.tile(&mut tiled, 0, 0, &linear, 20, pitch).unwrap();

                l.detile(&tiled, 0, 0, &mut back, 20, pitch).unwrap();

                for z in 0..2 {
                    for y in 0..2 {
                        let start = z * pitch + y * 20;

                        assert_eq!(back[start..start + 16], linear[start..start + 16]);
                    }
                }
            }
        }
    }

    #[test]
    fn volume_copy_rejects_overflowing_depth_pitch() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 3,
            ..desc(4, 2, 1, 4, Swizzle::LINEAR)
        })
        .unwrap();
        let tiled = vec![0; layout.size as usize];
        let mut linear = [0; 96];
        assert_eq!(
            layout.detile(&tiled, 0, 0, &mut linear, 16, usize::MAX),
            Err(Error::TooSmall)
        );
    }

    #[test]
    fn copy_errors_precede_writes_in_both_directions() {
        use Error::{Invalid, TooSmall, Unsupported};

        let check = |l: &Layout, (mip, slice), (row, plane), (tiled_len, linear_len), error| {
            let mut tiled = vec![0x5a; tiled_len];
            let mut linear = vec![0xa5; linear_len];
            assert_eq!(
                l.detile(&tiled, mip, slice, &mut linear, row, plane),
                Err(error)
            );
            assert!(linear.iter().all(|&byte| byte == 0xa5));
            assert_eq!(
                l.tile(&mut tiled, mip, slice, &linear, row, plane),
                Err(error)
            );
            assert!(tiled.iter().all(|&byte| byte == 0x5a));
        };

        for swizzle in [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ] {
            let l = Layout::new(&desc(64, 48, 3, 4, swizzle)).unwrap();
            let row = 64 * 4;
            let plane = 48 * row;
            let tiled = l.size as usize;
            check(&l, (0, 0), (row, plane), (tiled - 1, plane), TooSmall);
            check(&l, (0, 0), (row, plane), (tiled, plane - 1), TooSmall);
            check(&l, (0, 0), (row - 1, plane), (tiled, plane), TooSmall);
            check(&l, (0, 0), (usize::MAX, 0), (tiled, plane), TooSmall);
            check(&l, (3, 0), (row, plane), (tiled, plane), Invalid);
            check(&l, (0, 9), (row, plane), (tiled, plane), Invalid);
        }

        let l = Layout::new(&desc(64, 48, 1, 4, Swizzle::SW_64KB_R_X)).unwrap();
        let row = 64 * 4;
        let plane = 48 * row;
        let lengths = (l.size as usize, plane);
        check(&l, (0, 0), (row, plane), lengths, Unsupported);

        let l = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 4,
            ..desc(8, 6, 1, 4, Swizzle::SW_4KB_S)
        })
        .unwrap();
        let row = 8 * 4;
        let plane = 6 * row;
        let lengths = (l.size as usize, 4 * plane);
        check(&l, (0, 0), (row, plane - 1), lengths, TooSmall);
        check(&l, (0, 0), (row, usize::MAX), lengths, TooSmall);
        check(&l, (0, 1), (row, plane), lengths, Invalid);
    }

    /// Detiling throughput (no game data): 2048x2048 BC7 and BC1 textures
    /// with all their mips, rows 256-byte aligned as the host copies them,
    /// in MB of tiled memory a second and ms a texture:
    /// `cargo test --release -p victory-formats detile_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn detile_throughput() {
        for (name, swizzle) in [
            ("64KB_D", Swizzle::SW_64KB_D),
            ("64KB_S", Swizzle::SW_64KB_S),
            ("4KB_S", Swizzle::SW_4KB_S),
        ] {
            for (format, bpe) in [("BC7", 16), ("BC1", 8)] {
                let l = Layout::new(&Desc {
                    block: 4,
                    ..desc(2048, 2048, 12, bpe, swizzle)
                })
                .unwrap();
                let tiled: Vec<u8> = (0..l.size).map(|i| (i * 31) as u8).collect();
                let mut linear: Vec<(Vec<u8>, usize)> = l
                    .mips
                    .iter()
                    .map(|m| {
                        let pitch = (m.width * bpe).next_multiple_of(256) as usize;
                        (vec![0u8; pitch * m.height as usize], pitch)
                    })
                    .collect();
                let mut pass = || {
                    for (mip, (out, pitch)) in linear.iter_mut().enumerate() {
                        let plane = out.len();
                        l.detile(&tiled, mip as u32, 0, out, *pitch, plane).unwrap();
                    }
                };
                pass();
                let runs = 20;
                let started = std::time::Instant::now();
                for _ in 0..runs {
                    pass();
                }
                let secs = started.elapsed().as_secs_f64() / f64::from(runs);
                println!(
                    "{format} {name}: {:.2} MB tiled, {:.0} MB/s, {:.2} ms a texture",
                    l.size as f64 / 1e6,
                    l.size as f64 / secs / 1e6,
                    secs * 1e3
                );
            }
        }
    }

    #[test]
    fn bad_descriptions_and_buffers_are_refused() {
        assert_eq!(
            Layout::new(&desc(0, 4, 1, 4, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 12, Swizzle::SW_4KB_S)),
            Err(Error::Invalid)
        );
        assert_eq!(
            Layout::new(&desc(4, 4, 1, 4, Swizzle(3))),
            Err(Error::Invalid)
        );
        let l = Layout::new(&desc(64, 64, 1, 4, Swizzle::SW_4KB_S)).unwrap();
        let mut out = vec![0; 64 * 64 * 4];
        assert_eq!(
            l.detile(&[0; 100], 0, 0, &mut out, 256, 0),
            Err(Error::TooSmall)
        );
        assert_eq!(l.offset(0, 64, 0, 0), Err(Error::Invalid));
    }

    #[test]
    fn detile_fast_matches_stock_across_layouts() {
        let cases = [
            // (w, h, depth, mips, bpe, block, swizzle)
            (2048, 2048, 1, 12, 16, 4, Swizzle::SW_64KB_S),
            (2048, 2048, 1, 12, 16, 4, Swizzle::SW_64KB_D),
            (1024, 1024, 1, 11, 8, 4, Swizzle::SW_64KB_S),
            (1024, 1024, 1, 11, 8, 4, Swizzle::SW_64KB_D),
            (1000, 700, 1, 6, 16, 4, Swizzle::SW_64KB_S),
            (1000, 700, 1, 6, 8, 4, Swizzle::SW_64KB_D),
            (512, 512, 2, 5, 4, 1, Swizzle::SW_64KB_S),
            (333, 211, 1, 4, 4, 1, Swizzle::SW_4KB_S),
            (333, 211, 1, 4, 1, 1, Swizzle::SW_4KB_D),
        ];
        for (w, h, depth, mips, bpe, block, swizzle) in cases {
            let l = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth,
                mips,
                element_bytes: bpe,
                block,
                samples: 1,
                swizzle,
            })
            .unwrap();
            let tiled: Vec<u8> = (0..l.size).map(|i| ((i.wrapping_mul(31)) ^ (i >> 7)) as u8).collect();
            for mip in 0..mips {
                let m = &l.mips[mip as usize];
                if m.tail.is_some() {
                    continue;
                }
                let pitch = (m.width * bpe).next_multiple_of(256) as usize;
                let plane = pitch * m.height as usize;
                for slice in 0..depth {
                    let mut stock = vec![0xA5u8; plane];
                    let mut fast = vec![0xA5u8; plane];
                    l.detile(&tiled, mip, slice, &mut stock, pitch, plane).unwrap();
                    let ran = l.walk_tile_major::<true>(&tiled, &mut fast, m, slice, pitch, plane, bpe as usize);
                    assert!(ran, "fast path must accept {w}x{h} mip {mip} bpe={bpe} {swizzle:?}");
                    assert_eq!(fast, stock, "detile mismatch {w}x{h} mip {mip} slice {slice} {swizzle:?}");

                    // Reverse direction: tile()
                    let mut tiled_stock = vec![0x5Au8; l.size as usize];
                    let mut tiled_fast = vec![0x5Au8; l.size as usize];
                    l.tile(&mut tiled_stock, mip, slice, &stock, pitch, plane).unwrap();
                    let ran_tile = l.walk_tile_major::<false>(
                        &stock,
                        &mut tiled_fast,
                        m,
                        slice,
                        pitch,
                        plane,
                        bpe as usize,
                    );
                    assert!(ran_tile);
                    assert_eq!(tiled_fast, tiled_stock, "tile mismatch {w}x{h} mip {mip} slice {slice} {swizzle:?}");
                }
            }
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn traversal_detiling() {
        // Real-world gameplay log rate: 9.73 MB/frame of streamed BC textures
        // (two 2048x2048 BC7/BC5 + two 2048x2048 BC1/BC4 + two 1024x1024 BC7 in
        // SW_64KB_S & SW_64KB_D = ~10.2 MB of mip-0..2 tiled data).
        let specs = [
            ("2048 BC7 S", 2048u32, 2048u32, 16u32, Swizzle::SW_64KB_S),
            ("2048 BC5 D", 2048, 2048, 16, Swizzle::SW_64KB_D),
            ("2048 BC1 S", 2048, 2048, 8, Swizzle::SW_64KB_S),
            ("2048 BC4 D", 2048, 2048, 8, Swizzle::SW_64KB_D),
            ("1024 BC7 S", 1024, 1024, 16, Swizzle::SW_64KB_S),
            ("1024 BC3 D", 1024, 1024, 16, Swizzle::SW_64KB_D),
        ];
        let runs: usize = std::env::var("VICTORY_BENCH_RUNS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20);
        let mut total_bytes = 0usize;
        let mut stock_ms_total = 0.0f64;
        let mut fast_ms_total = 0.0f64;
        for (name, w, h, bpe, swizzle) in specs {
            let l = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth: 1,
                mips: 1,
                element_bytes: bpe,
                block: 4,
                samples: 1,
                swizzle,
            })
            .unwrap();
            let tiled: Vec<u8> = (0..l.size).map(|i| (i * 31) as u8).collect();
            let m = &l.mips[0];
            let pitch = (m.width * bpe).next_multiple_of(256) as usize;
            let plane = pitch * m.height as usize;
            let mut out = vec![0u8; plane];
            let mut time_fn = |f: &mut dyn FnMut(&mut [u8])| {
                f(&mut out);
                let mut best = f64::INFINITY;
                for _ in 0..runs {
                    let t0 = std::time::Instant::now();
                    f(&mut out);
                    best = best.min(t0.elapsed().as_secs_f64() * 1e3);
                }
                best
            };
            let stock_ms = time_fn(&mut |buf| {
                let plan = RowRuns::new(&l, m, bpe as usize).unwrap();
                let row_off: Vec<_> = (0..m.height).map(|y| l.row(m, y, 0)).collect();
                match plan.w {
                    4 => l.walk_rows::<4, true>(std::hint::black_box(&tiled), buf, m, 0, pitch, plane, &plan, &row_off),
                    8 => l.walk_rows::<8, true>(std::hint::black_box(&tiled), buf, m, 0, pitch, plane, &plan, &row_off),
                    16 => l.walk_rows::<16, true>(std::hint::black_box(&tiled), buf, m, 0, pitch, plane, &plan, &row_off),
                    _ => l.walk_rows::<32, true>(std::hint::black_box(&tiled), buf, m, 0, pitch, plane, &plan, &row_off),
                }
            });
            let fast_ms = time_fn(&mut |buf| {
                assert!(l.walk_tile_major::<true>(
                    std::hint::black_box(&tiled),
                    buf,
                    m,
                    0,
                    pitch,
                    plane,
                    bpe as usize,
                ));
            });
            total_bytes += l.size as usize;
            stock_ms_total += stock_ms;
            fast_ms_total += fast_ms;
            println!(
                "{name:<12} ({:.2} MB): stock {stock_ms:6.3} ms ({:6.0} MB/s) -> fast {fast_ms:6.3} ms ({:6.0} MB/s)  cut {:5.1}%",
                l.size as f64 / 1e6,
                l.size as f64 / stock_ms / 1e3,
                l.size as f64 / fast_ms / 1e3,
                (1.0 - fast_ms / stock_ms) * 100.0,
            );
        }
        println!(
            "TOTAL ({:.2} MB/frame): stock {stock_ms_total:.3} ms -> VICTORY_DETILE_FAST=1 {fast_ms_total:.3} ms  cut {:.1}% ({:.2}x)",
            total_bytes as f64 / 1e6,
            (1.0 - fast_ms_total / stock_ms_total) * 100.0,
            stock_ms_total / fast_ms_total,
        );
    }
}
