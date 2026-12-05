//! Series X output-size and upscaler-path patches of the supported retail
//! image, made on the runtime's prepared copy in memory (`PreparedImage`,
//! which `victory_loader::load` writes to the cache's images folder, as for
//! every run): the title's own files are never written. Each is off unless
//! asked for (`run.rs`):
//!
//! - `VICTORY_OUTPUT_PATCH=1` with `VICTORY_NATIVE_1440P=1` (or
//!   `VICTORY_RENDER_1080P=1` for a 1920x1080 scene): a 2560x1440 SDR
//!   output instead of the Series X's 3840x2160 ([`prepare_1440p`]).
//! - `VICTORY_SERIESX_DLSS=1`: the title renders through its FidelityFX
//!   upscaler path on Series X too, at `VICTORY_DLSS_MODE`'s scale, so that
//!   DLSS takes its upscale dispatches over
//!   (`victory_hle::modules::fidelityfx`) ([`prepare_upscaler`]).
//!
//! Ported from fxceless/victory-fork 5dbf5ce (`apps/victory/src/native_1440p.rs`),
//! itself from DexNom's fork (DexNom/VIctory, `native_1440p.rs` and
//! `prepare_fsr_4k`), GPL-3.0-or-later. Every field is checked against the
//! stock bytes first: another build, or an image patched already, is
//! refused and nothing is written.

use anyhow::{Context, Result, ensure};
use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};
use victory_hle::streamline::Mode;
use victory_loader::PreparedImage;

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
pub(super) const WIDTH: u32 = 2560;
pub(super) const HEIGHT: u32 = 1440;
const SDR_MODE: u32 = 0x0615_c100;
const STOCK_SDR_MODE: [u8; 16] = [0, 15, 0, 0, 112, 8, 0, 0, 60, 0, 0, 0, 1, 0, 0, 0];
const SCANOUT_RESERVATION: u32 = 0x0247_ad4a;
const STOCK_SCANOUT_RESERVATION: [u8; 5] = [0xb9, 0, 0, 0, 4];
const TEMPORAL_SCALE: u32 = 0x028f_1e7e;
const UI_VIEWPORT_LOAD: u32 = 0x0580_48d4;
const STOCK_UI_VIEWPORT_LOAD: [u8; 8] = [0xc5, 0xfb, 0x10, 0x0d, 0x10, 0xf0, 0x13, 0x05];

/// The title's renderer selection: `mov eax, 6; cmovne eax, ecx` (the
/// title's own temporal pass, or on Series S with the upscaler there the
/// FidelityFX path, 7).
const RENDERER_SELECTION: u32 = 0x007e_9421;
const STOCK_RENDERER_SELECTION: [u8; 8] = [0xb8, 6, 0, 0, 0, 0x0f, 0x45, 0xc1];
/// The FidelityFX path's render size: the console check's result (Series S)
/// is noted as the FidelityFX quality mode and picks the scaled branch
/// (`movzx eax, al; mov [r14+0x90], eax; test al, al; jne`), whose scale
/// multiplies the output size.
const UPSCALER_SIZING: u32 = 0x028e_f69a;
const STOCK_UPSCALER_SIZING: [u8; 14] = [
    0x0f, 0xb6, 0xc0, 0x41, 0x89, 0x86, 0x90, 0, 0, 0, 0x84, 0xc0, 0x75, 0x0a,
];
/// The native branch's load of 1.0, and the scaled branch's of the scale.
const NATIVE_LOAD: u32 = 0x028e_f6a8;
const STOCK_NATIVE_LOAD: [u8; 10] = [0xc5, 0xfa, 0x10, 0x05, 0x28, 0x78, 0x6d, 0x03, 0xeb, 0x08];
const SCALED_LOAD: u32 = 0x028e_f6b2;
const STOCK_SCALED_LOAD: [u8; 8] = [0xc5, 0xfa, 0x10, 0x05, 0xa2, 0xe2, 0x86, 0x03];
/// The scale the scaled branch loads (shared with other code: not written).
const UPSCALER_SCALE: u32 = 0x0615_d95c;

/// The bytes of an image by RVA, and its build: the prepared copy, or a
/// made-up one in the tests.
pub(super) trait Image {
    fn build(&self) -> String;
    fn at(&mut self, rva: u32, len: usize) -> Option<&mut [u8]>;
}

impl Image for PreparedImage {
    fn build(&self) -> String {
        self.original_hash.to_hex().to_string()
    }

    fn at(&mut self, rva: u32, len: usize) -> Option<&mut [u8]> {
        let offset = self.info.rva_to_file_offset(rva)? as usize;
        self.bytes.get_mut(offset..offset.checked_add(len)?)
    }
}

fn field<const N: usize>(image: &mut impl Image, rva: u32) -> Result<&mut [u8; N]> {
    image
        .at(rva, N)
        .context("display profile field missing")?
        .try_into()
        .context("invalid display profile field length")
}

/// Patches `image` for a 2560x1440 output; the scene is drawn at 2560x1440,
/// or at 1920x1080 with `render_1080p`. Returns the scene's size.
pub(super) fn prepare_1440p(image: &mut impl Image, render_1080p: bool) -> Result<(u32, u32)> {
    ensure!(
        image.build() == RETAIL_BUILD,
        "1440p output is only known for the retail build {RETAIL_BUILD}"
    );
    // All checked before anything is written.
    ensure!(
        *field::<16>(image, SDR_MODE)? == STOCK_SDR_MODE,
        "unexpected Series X SDR mode"
    );
    ensure!(
        *field::<5>(image, SCANOUT_RESERVATION)? == STOCK_SCANOUT_RESERVATION,
        "unexpected Series X scanout reservation"
    );
    ensure!(
        *field::<4>(image, TEMPORAL_SCALE)? == (2.0f32 / 3.0).to_le_bytes(),
        "unexpected Series X temporal scene scale"
    );
    ensure!(
        *field::<8>(image, UI_VIEWPORT_LOAD)? == STOCK_UI_VIEWPORT_LOAD,
        "unexpected Settings viewport size load"
    );
    let pool_size = scanout_pool_size()?;

    let mode = field::<16>(image, SDR_MODE)?;
    mode[..4].copy_from_slice(&WIDTH.to_le_bytes());
    mode[4..8].copy_from_slice(&HEIGHT.to_le_bytes());
    field::<5>(image, SCANOUT_RESERVATION)?[1..].copy_from_slice(&pool_size.to_le_bytes());
    let (render_width, render_height) = if render_1080p {
        (1920, 1080)
    } else {
        (WIDTH, HEIGHT)
    };
    *field::<4>(image, TEMPORAL_SCALE)? = (render_width as f32 / WIDTH as f32).to_le_bytes();
    // Settings lays out its preview panels with a viewport setter of its
    // own that loads the legacy UI size (3840x2160) even when a 1440p UI
    // surface was made: it reads the selected SDR mode instead.
    let displacement = (SDR_MODE as i32) - (UI_VIEWPORT_LOAD as i32 + 8);
    field::<8>(image, UI_VIEWPORT_LOAD)?[4..].copy_from_slice(&displacement.to_le_bytes());
    Ok((render_width, render_height))
}

/// Two 64 KiB-aligned, tiled RGBA8 2560x1440 scanout buffers, rounded to
/// 2 MiB, matching the title's allocation check.
fn scanout_pool_size() -> Result<u32> {
    let texture = Texture::new(&TextureDesc {
        dimension: Dimension::Tex2d,
        width: WIDTH,
        height: HEIGHT,
        depth_or_array: 1,
        mips: 1,
        format: 28,
        samples: 1,
        swizzle: Swizzle::SW_64KB_D_X,
    })
    .map_err(|error| anyhow::anyhow!("1440p scanout layout: {error:?}"))?;
    Ok(u32::try_from(
        (texture.size.next_multiple_of(64 * 1024) * 2).next_multiple_of(2 << 20),
    )?)
}

/// Makes the title render through its FidelityFX upscaler path (renderer 7,
/// as Series S does) with the scene at `mode`'s scale of the output, so that
/// DLSS can take its upscale dispatches over. On Series X the stock title
/// uses its own temporal pass instead and never loads its upscaler. The
/// FidelityFX quality mode the title notes is `mode`'s; the temporal scene
/// scale (the title's own pass, and [`prepare_1440p`]'s) is set to the same
/// scale, as the stock Series X image pairs them (2/3 each).
pub(super) fn prepare_upscaler(image: &mut impl Image, mode: Mode) -> Result<()> {
    // FidelityFX's native AA (mode 0, scale 1) is not a mode the title's
    // upscaler setup knows: with it the title stops at its own assert during
    // boot (an int3, seen with VICTORY_DLSS_MODE=dlaa). Refused before any write.
    ensure!(
        mode != Mode::Dlaa,
        "DLAA has no FidelityFX mode the title accepts; pick quality or a lower scale"
    );
    ensure!(
        image.build() == RETAIL_BUILD,
        "the upscaler path is only known for the retail build {RETAIL_BUILD}"
    );
    ensure!(
        *field::<8>(image, RENDERER_SELECTION)? == STOCK_RENDERER_SELECTION,
        "unexpected renderer selection"
    );
    ensure!(
        *field::<14>(image, UPSCALER_SIZING)? == STOCK_UPSCALER_SIZING,
        "unexpected upscaler render size selection"
    );
    ensure!(
        *field::<10>(image, NATIVE_LOAD)? == STOCK_NATIVE_LOAD,
        "unexpected upscaler native scale load"
    );
    ensure!(
        *field::<8>(image, SCALED_LOAD)? == STOCK_SCALED_LOAD,
        "unexpected upscaler scaled load"
    );
    ensure!(
        *field::<4>(image, UPSCALER_SCALE)? == (2.0f32 / 3.0).to_le_bytes(),
        "unexpected upscaler scale"
    );
    let temporal = f32::from_le_bytes(*field::<4>(image, TEMPORAL_SCALE)?);
    ensure!(
        temporal == 2.0 / 3.0 || temporal == 1.0,
        "unexpected temporal scene scale {temporal} (stock 2/3, or 1 with the 1440p output)"
    );
    // Renderer 7 every time it is asked (the console check has run).
    *field::<8>(image, RENDERER_SELECTION)? = [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90];
    // `mov eax, mode; mov [r14+0x90], eax; jmp scaled`.
    *field::<14>(image, UPSCALER_SIZING)? = [
        0xb8,
        mode.ffx_mode(),
        0,
        0,
        0,
        0x41,
        0x89,
        0x86,
        0x90,
        0,
        0,
        0,
        0xeb,
        0x0a,
    ];
    if mode != Mode::Quality {
        // The jump leaves the native branch unreached: its load's operand
        // becomes a literal of ours, which the scaled branch loads.
        let literal = NATIVE_LOAD + 4;
        *field::<4>(image, literal)? = mode.scale().to_le_bytes();
        let displacement = literal as i32 - (SCALED_LOAD as i32 + 8);
        *field::<4>(image, SCALED_LOAD + 4)? = displacement.to_le_bytes();
    }
    *field::<4>(image, TEMPORAL_SCALE)? = mode.scale().to_le_bytes();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up image: only the windows around the patched fields, filled
    /// with the stock values the checks look for (our own synthetic bytes,
    /// no part of the title).
    #[derive(Clone, PartialEq)]
    struct Fake {
        build: String,
        windows: Vec<(u32, Vec<u8>)>,
    }

    impl Image for Fake {
        fn build(&self) -> String {
            self.build.clone()
        }

        fn at(&mut self, rva: u32, len: usize) -> Option<&mut [u8]> {
            let (start, bytes) = self
                .windows
                .iter_mut()
                .find(|(s, b)| rva >= *s && (rva - *s) as usize + len <= b.len())?;
            let from = (rva - *start) as usize;
            bytes.get_mut(from..from + len)
        }
    }

    fn stock() -> Fake {
        let mut fake = Fake {
            build: RETAIL_BUILD.to_owned(),
            windows: [
                RENDERER_SELECTION,
                SCANOUT_RESERVATION,
                UPSCALER_SIZING,
                UI_VIEWPORT_LOAD,
                SDR_MODE,
            ]
            .map(|rva| (rva & !0xfff, vec![0u8; 0x4000]))
            .into(),
        };
        let mut put =
            |rva: u32, bytes: &[u8]| fake.at(rva, bytes.len()).unwrap().copy_from_slice(bytes);
        put(SDR_MODE, &STOCK_SDR_MODE);
        put(SCANOUT_RESERVATION, &STOCK_SCANOUT_RESERVATION);
        put(TEMPORAL_SCALE, &(2.0f32 / 3.0).to_le_bytes());
        put(UI_VIEWPORT_LOAD, &STOCK_UI_VIEWPORT_LOAD);
        put(RENDERER_SELECTION, &STOCK_RENDERER_SELECTION);
        put(UPSCALER_SIZING, &STOCK_UPSCALER_SIZING);
        put(NATIVE_LOAD, &STOCK_NATIVE_LOAD);
        put(SCALED_LOAD, &STOCK_SCALED_LOAD);
        put(UPSCALER_SCALE, &(2.0f32 / 3.0).to_le_bytes());
        fake
    }

    fn f32_at(image: &mut Fake, rva: u32) -> f32 {
        f32::from_le_bytes(*field::<4>(image, rva).unwrap())
    }

    /// The stock scaled load reads the shared scale, as the checks assume.
    #[test]
    fn the_stock_scaled_load_reads_the_shared_scale() {
        let disp = i32::from_le_bytes(STOCK_SCALED_LOAD[4..].try_into().unwrap());
        assert_eq!((SCALED_LOAD + 8).wrapping_add_signed(disp), UPSCALER_SCALE);
        // The jump lands on the scaled load.
        assert_eq!(UPSCALER_SIZING + 14 + 0x0a, SCALED_LOAD);
    }

    #[test]
    fn patches_a_1440p_output_for_both_scene_sizes() {
        for (render_1080p, scene) in [(false, (2560, 1440)), (true, (1920, 1080))] {
            let mut image = stock();
            assert_eq!(prepare_1440p(&mut image, render_1080p).unwrap(), scene);
            let mode = *field::<16>(&mut image, SDR_MODE).unwrap();
            assert_eq!(mode[..4], WIDTH.to_le_bytes());
            assert_eq!(mode[4..8], HEIGHT.to_le_bytes());
            assert_eq!(
                (WIDTH as f32 * f32_at(&mut image, TEMPORAL_SCALE)) as u32,
                scene.0
            );
            let pool = u32::from_le_bytes(
                field::<5>(&mut image, SCANOUT_RESERVATION).unwrap()[1..]
                    .try_into()
                    .unwrap(),
            );
            assert!(pool.is_multiple_of(2 << 20));
            assert!((WIDTH * HEIGHT * 4 * 2..0x0400_0000).contains(&pool));
            let load = *field::<8>(&mut image, UI_VIEWPORT_LOAD).unwrap();
            let disp = i32::from_le_bytes(load[4..].try_into().unwrap());
            assert_eq!(
                UI_VIEWPORT_LOAD.wrapping_add(8).wrapping_add_signed(disp),
                SDR_MODE
            );
            // Patched once, the image is no longer the stock one: refused.
            assert!(prepare_1440p(&mut image, render_1080p).is_err());
        }
    }

    #[test]
    fn patches_the_upscaler_path_alone_and_after_1440p() {
        for native in [false, true] {
            let mut image = stock();
            if native {
                prepare_1440p(&mut image, false).unwrap();
            }
            let before = image.clone();
            assert!(prepare_upscaler(&mut image, Mode::Dlaa).is_err());
            assert!(image == before, "DLAA is refused before any write");
            for mode in [
                Mode::Quality,
                Mode::Balanced,
                Mode::Performance,
                Mode::UltraPerformance,
            ] {
                let mut image = stock();
                if native {
                    prepare_1440p(&mut image, false).unwrap();
                }
                prepare_upscaler(&mut image, mode).unwrap();
                assert_eq!(
                    *field::<8>(&mut image, RENDERER_SELECTION).unwrap(),
                    [0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90]
                );
                let sizing = *field::<14>(&mut image, UPSCALER_SIZING).unwrap();
                assert_eq!(sizing[1], mode.ffx_mode());
                assert_eq!(sizing[12..], [0xeb, 0x0a]);
                let disp = i32::from_le_bytes(*field::<4>(&mut image, SCALED_LOAD + 4).unwrap());
                let loaded = (SCALED_LOAD + 8).wrapping_add_signed(disp);
                assert_eq!(f32_at(&mut image, loaded), mode.scale());
                assert_eq!(f32_at(&mut image, TEMPORAL_SCALE), mode.scale());
                // The shared constant stays as it was.
                assert_eq!(f32_at(&mut image, UPSCALER_SCALE), 2.0 / 3.0);
                // Patched once, refused.
                assert!(prepare_upscaler(&mut image, mode).is_err());
            }
        }
    }

    /// Another build, or one byte off the stock bytes: refused, nothing written.
    #[test]
    fn another_build_or_other_bytes_are_left_alone() {
        let mut other = stock();
        other.build = "0".repeat(64);
        assert!(prepare_1440p(&mut other, false).is_err());
        assert!(prepare_upscaler(&mut other, Mode::Quality).is_err());
        let mut odd = stock();
        field::<8>(&mut odd, UI_VIEWPORT_LOAD).unwrap()[0] = 0x90;
        assert!(prepare_1440p(&mut odd, false).is_err());
        assert_eq!(*field::<16>(&mut odd, SDR_MODE).unwrap(), STOCK_SDR_MODE);
        assert_eq!(f32_at(&mut odd, TEMPORAL_SCALE), 2.0 / 3.0);
        let mut odd = stock();
        field::<4>(&mut odd, UPSCALER_SCALE).unwrap()[0] ^= 1;
        assert!(prepare_upscaler(&mut odd, Mode::Balanced).is_err());
        assert_eq!(
            *field::<8>(&mut odd, RENDERER_SELECTION).unwrap(),
            STOCK_RENDERER_SELECTION
        );
    }

    /// With the retail executable named by `VICTORY_DISPLAY_PROFILE_TEST_IMAGE`
    /// (not part of the repository): its bytes are what the patches expect;
    /// without it, nothing is checked.
    #[test]
    fn patches_the_retail_image() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        let mut image = victory_loader::prepare(&bytes).unwrap();
        prepare_1440p(&mut image, false).unwrap();
        prepare_upscaler(&mut image, Mode::Quality).unwrap();
    }
}
