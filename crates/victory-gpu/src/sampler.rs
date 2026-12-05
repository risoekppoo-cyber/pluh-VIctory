//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    /// `aniso_point_mip`: anisotropic samplers keep point mips ([`heap_aniso_point_mip`]).
    fn host(&self, aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            // Linear mips, unless the console asks for point mips (or none) and the host can
            // keep them, as static samplers do (`StaticSampler::filter_for_host`).
            0x54 | u32::from(self.mip == 2 || !aniso_point_mip)
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        let min_lod = finite_lod(self.min_lod, 0.0);
        // Without a mip filter the console clamps sampling to `min_lod`.
        let max_lod = if self.mip == 0 {
            min_lod
        } else {
            finite_lod(self.max_lod, min_lod).max(min_lod)
        };
        let host_filter = (reduction << 7 | filter) as i32;
        let bias = if self.bias.is_nan() {
            0.0
        } else {
            self.bias
                .clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER(host_filter),
            AddressU: address_mode(self.address[0]),
            AddressV: address_mode(self.address[1]),
            AddressW: address_mode(self.address[2]),
            MipLODBias: upscale_bias(host_filter, bias, min_lod, max_lod),
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: if reduction == 1 {
                D3D12_COMPARISON_FUNC(self.compare as i32)
            } else {
                D3D12_COMPARISON_FUNC_NEVER
            },
            BorderColor: self.border,
            MinLOD: min_lod,
            MaxLOD: max_lod,
        }
    }
}

/// `VICTORY_UPSCALE_MIP_BIAS=<lod>` (default off): a negative LOD bias added
/// to plain samplers that filter between mips, so textures keep the detail of
/// the output resolution when DLSS upscales a smaller scene. NVIDIA's DLSS
/// guide (§3.5) gives `log2(render / output) - 1`: about -1.6 for Quality and
/// -2 for Performance. Values outside `-8..0` (or unparsable) leave it off.
fn upscale_mip_bias() -> f32 {
    static BIAS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *BIAS.get_or_init(|| parse_upscale_mip_bias(std::env::var("VICTORY_UPSCALE_MIP_BIAS").ok().as_deref()))
}

fn parse_upscale_mip_bias(value: Option<&str>) -> f32 {
    value
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|b| b.is_finite() && (-8.0..0.0).contains(b))
        .unwrap_or(0.0)
}

/// A sampler's host LOD bias with [`upscale_mip_bias`] added when it applies:
/// `filter` is the host filter (no comparison or min/max reduction, a linear
/// mip or anisotropic filter) and its LOD range holds more than one mip.
pub(crate) fn upscale_bias(filter: i32, bias: f32, min_lod: f32, max_lod: f32) -> f32 {
    with_upscale_bias(upscale_mip_bias(), filter, bias, min_lod, max_lod)
}

fn with_upscale_bias(extra: f32, filter: i32, bias: f32, min_lod: f32, max_lod: f32) -> f32 {
    const REDUCTION: i32 = 0x180;
    const ANISOTROPIC_OR_MIP_LINEAR: i32 = 0x41;
    let plain = filter & REDUCTION == 0;
    let mips = filter & ANISOTROPIC_OR_MIP_LINEAR != 0;
    if extra == 0.0 || !plain || !mips || max_lod <= min_lod {
        return bias;
    }
    (bias + extra).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

/// Maps a console address mode (`1..=5`) to host D3D12, falling back to `CLAMP`
/// for console-only modes (`6..=8`).
pub(crate) fn address_mode(mode: u32) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Sanitizes an LOD bound for D3D12, substituting `fallback` for `NaN` and clamping infinities.
fn finite_lod(value: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX)
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
/// `aniso_point_mip`: as [`heap_aniso_point_mip`] says.
pub(crate) fn console(words: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host(aniso_point_mip)
}

/// Whether heap samplers (`CreateSamplerX`) that are anisotropic keep the console's point mips
/// on a host with anisotropic point-mip filtering (`D3D12_OPTIONS19`, asked once with the static
/// samplers' query). Off unless `VICTORY_ANISO_POINT_MIP=1`: heap samplers then blend between mip
/// levels with linear mips (0x55), as before. From Marvisak/VIctory 94c1ead.
pub(crate) fn heap_aniso_point_mip(device: &ID3D12Device) -> bool {
    crate::asked_for!("VICTORY_ANISO_POINT_MIP")
        && crate::pipeline::static_samplers::aniso_point_mip(device)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_UPSCALE_MIP_BIAS`: only plain mip-filtered samplers with a mip
    /// range move, within D3D12's limits; off or out of range changes nothing.
    #[test]
    fn upscale_mip_bias_applies_to_plain_mip_samplers() {
        assert_eq!(parse_upscale_mip_bias(None), 0.0);
        assert_eq!(parse_upscale_mip_bias(Some("-1.5")), -1.5);
        assert_eq!(parse_upscale_mip_bias(Some("0.5")), 0.0);
        assert_eq!(parse_upscale_mip_bias(Some("-9")), 0.0);
        assert_eq!(parse_upscale_mip_bias(Some("sharp")), 0.0);
        // Trilinear and anisotropic: biased.
        assert_eq!(with_upscale_bias(-1.5, 0x15, 0.25, 0.0, 13.0), -1.25);
        assert_eq!(with_upscale_bias(-1.5, 0x55, 0.0, 0.0, 13.0), -1.5);
        // Off, point mips, comparison or min/max reduction, one mip: as before.
        assert_eq!(with_upscale_bias(0.0, 0x15, 0.25, 0.0, 13.0), 0.25);
        assert_eq!(with_upscale_bias(-1.5, 0x14, 0.25, 0.0, 13.0), 0.25);
        assert_eq!(with_upscale_bias(-1.5, 0x80 | 0x15, 0.25, 0.0, 13.0), 0.25);
        assert_eq!(with_upscale_bias(-1.5, 0x100 | 0x15, 0.25, 0.0, 13.0), 0.25);
        assert_eq!(with_upscale_bias(-1.5, 0x15, 0.25, 2.0, 2.0), 0.25);
        assert_eq!(with_upscale_bias(-8.0, 0x15, -15.0, 0.0, 13.0), D3D12_MIP_LOD_BIAS_MIN);
    }

    #[test]
    fn console_descriptions_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[2] = 0; // point minification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = console(&w, false);
        assert_eq!(d.Filter.0, 0x5, "min point, mag and mip linear");
        assert_eq!(d.AddressW, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(d.MaxLOD, 1000.0);
        // A less-or-equal test makes a comparison sampler; never does not.
        w[16] = 4;
        assert_eq!(console(&w, false).Filter.0, 0x85);
        assert_eq!(
            console(&w, false).ComparisonFunc,
            D3D12_COMPARISON_FUNC_LESS_EQUAL
        );
        w[16] = 1;
        assert_eq!(console(&w, false).Filter.0, 0x5);
    }

    /// Anisotropic samplers keep point mips (or none) only where asked and the host can
    /// (`VICTORY_ANISO_POINT_MIP`); linear mips otherwise, with comparison and reduction kept.
    #[test]
    fn anisotropic_samplers_keep_point_mips_where_asked() {
        let mut w = [0u32; 27];
        w[1] = 3; // anisotropic bilinear magnification
        w[2] = 3; // and minification
        w[13] = 8;
        for (mip, point_mip, filter) in [
            (1, true, 0x54),
            (1, false, 0x55),
            (2, true, 0x55),
            (2, false, 0x55),
            (0, true, 0x54),
            (0, false, 0x55),
        ] {
            w[3] = mip;
            let d = console(&w, point_mip);
            assert_eq!(
                d.Filter.0, filter,
                "mip filter {mip}, point mips {point_mip}"
            );
            assert_eq!(d.MaxAnisotropy, 8);
        }
        w[3] = 1;
        w[16] = 4; // less or equal: a comparison sampler
        assert_eq!(console(&w, true).Filter.0, 0xd4);
        assert_eq!(console(&w, false).Filter.0, 0xd5);
        w[16] = 0;
        w[5] = 2; // maximum reduction
        assert_eq!(console(&w, true).Filter.0, 0x1d4);
        assert_eq!(console(&w, false).Filter.0, 0x1d5);
        w[5] = 1; // minimum reduction
        assert_eq!(console(&w, true).Filter.0, 0x154);
    }

    #[test]
    fn mip_none_clamps_to_min_lod_and_inverted_lod_range_clamps() {
        let mut w = [0u32; 27];
        w[3] = 0; // mip none
        w[9] = 3.0f32.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, false);
        assert_eq!((d.MinLOD, d.MaxLOD), (3.0, 3.0));

        w[9] = f32::NAN.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, false);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, 0.0));

        w[9] = f32::INFINITY.to_bits();
        w[10] = 8.0f32.to_bits();
        let d = console(&w, false);
        assert_eq!((d.MinLOD, d.MaxLOD), (D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX));

        w[3] = 2; // linear mips
        w[9] = 4.0f32.to_bits();
        w[10] = 1.0f32.to_bits();
        let d = console(&w, false);
        assert_eq!((d.MinLOD, d.MaxLOD), (4.0, 4.0));

        w[9] = f32::NAN.to_bits();
        w[10] = f32::INFINITY.to_bits();
        let d = console(&w, false);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, D3D12_FLOAT32_MAX));

        w[9] = 2.5f32.to_bits();
        w[10] = f32::NAN.to_bits();
        let d = console(&w, false);
        assert_eq!((d.MinLOD, d.MaxLOD), (2.5, 2.5));

        w[9] = f32::NEG_INFINITY.to_bits();
        w[10] = f32::NEG_INFINITY.to_bits();
        let d = console(&w, false);
        assert_eq!(
            (d.MinLOD, d.MaxLOD),
            (-D3D12_FLOAT32_MAX, -D3D12_FLOAT32_MAX)
        );
    }

    #[test]
    fn bias_address_and_comparison_stay_in_host_bounds() {
        let mut w = [0u32; 27];
        w[6..9].copy_from_slice(&[0, 6, 3]);
        w[11] = 24.0f32.to_bits();
        w[16] = 99;
        let d = console(&w, false);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [D3D12_TEXTURE_ADDRESS_MODE_CLAMP; 3]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = (-24.0f32).to_bits();
        w[5] = 1; // minimum reduction
        w[16] = 4; // less-or-equal, ignored when reduction != 1
        let d = console(&w, false);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = f32::NAN.to_bits();
        w[5] = 0; // plain mode, reduction == 1 from compare == 4
        w[6..9].copy_from_slice(&[1, 4, 5]);
        w[16] = 4;
        let d = console(&w, false);
        assert_eq!(d.MipLODBias, 0.0);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
            ]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
    }
}
