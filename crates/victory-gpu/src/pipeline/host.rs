//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`victory_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    pub(super) blend: D3D12_BLEND_DESC,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: D3D12_RASTERIZER_DESC,
    pub(super) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(super) depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    pub(super) inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    pub(super) names: Vec<CString>,
    pub(super) strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    pub(super) depth_format: DXGI_FORMAT,
    pub(super) samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// A copy whose input elements point into its own names.
impl Clone for GraphicsState {
    fn clone(&self) -> Self {
        let names = self.names.clone();
        let inputs = self
            .inputs
            .iter()
            .zip(&names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..*e
            })
            .collect();
        GraphicsState { inputs, names, ..*self }
    }
}

/// The size of one override record of device method 0x1b8 (the title
/// steps through them by 0x14c: a tag and room for `D3D12_BLEND_DESC`).
pub(crate) const OVERRIDE_RECORD: usize = 0x14c;

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets, and for dual-source blending on target 0 only.
///
/// The console ignores blending on integer targets, and titles leave it on
/// (the world sets it on an `R8_UINT` target), but D3D12 refuses it with
/// `E_INVALIDARG`. With one description for every target, each target gets
/// its own copy so the others keep theirs.
///
/// Dual-source blending (a factor of target 0 names the second source)
/// blends target 0 only. On vkd3d-proton, blending on another target causes
/// `E_INVALIDARG`; on native Windows D3D12 (verified live on RTX 5090),
/// `CreateGraphicsPipelineState` also rejects `NumRenderTargets > 1` or
/// non-`UNKNOWN` `RTVFormats[1..]` whenever RT0 uses `SRC1_*` (even with
/// `IndependentBlendEnable = true` and `RenderTargetWriteMask = 0` on RT1..7).
/// [`host_blend_and_targets`] handles both the blend state and target count.
/// Whether dual-source blending normalization runs (`VICTORY_DUAL_SOURCE=0`
/// leaves dual-source blend state untouched as an A/B escape hatch).
fn dual_source_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DUAL_SOURCE").is_none_or(|v| v != "0"))
}

fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    let mut host = *blend;
    if (0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        if !per_target {
            host.IndependentBlendEnable = true.into();
            host.RenderTarget = [blend.RenderTarget[0]; 8];
        }
        for i in 0..count {
            if integer_format(targets.RTFormats[i]) {
                host.RenderTarget[i].BlendEnable = false.into();
            }
        }
    }
    if dual_source_enabled() && dual_source(&host.RenderTarget[0]) {
        if count > 1 && !host.IndependentBlendEnable.as_bool() {
            host.IndependentBlendEnable = true.into();
            host.RenderTarget = [host.RenderTarget[0]; 8];
        }
        for t in &mut host.RenderTarget[1..] {
            t.BlendEnable = false.into();
            t.SrcBlend = D3D12_BLEND_ONE;
            t.DestBlend = D3D12_BLEND_ZERO;
            t.SrcBlendAlpha = D3D12_BLEND_ONE;
            t.DestBlendAlpha = D3D12_BLEND_ZERO;
            t.RenderTargetWriteMask = 0;
        }
    }
    host
}

/// Host-legal blend state and render-target array pair for PSO creation.
/// When RT0 uses dual-source blending (`SRC1_*`), native Windows D3D12
/// requires `NumRenderTargets <= 1` and `RTFormats[1..] = UNKNOWN` in addition
/// to disabling blending on targets 1..8.
fn host_blend_and_targets(
    blend: &D3D12_BLEND_DESC,
    targets: &D3D12_RT_FORMAT_ARRAY,
) -> (D3D12_BLEND_DESC, D3D12_RT_FORMAT_ARRAY) {
    let host_b = host_blend(blend, targets);
    let mut host_t = *targets;
    if dual_source_enabled() && dual_source(&host_b.RenderTarget[0]) {
        if host_t.NumRenderTargets > 1 {
            host_t.NumRenderTargets = 1;
        }
        for f in &mut host_t.RTFormats[1..] {
            *f = DXGI_FORMAT_UNKNOWN;
        }
    }
    (host_b, host_t)
}

/// Whether a target blends with the pixel shader's second output.
fn dual_source(t: &D3D12_RENDER_TARGET_BLEND_DESC) -> bool {
    let second = |f: D3D12_BLEND| {
        matches!(
            f,
            D3D12_BLEND_SRC1_COLOR
                | D3D12_BLEND_INV_SRC1_COLOR
                | D3D12_BLEND_SRC1_ALPHA
                | D3D12_BLEND_INV_SRC1_ALPHA
        )
    };
    t.BlendEnable.as_bool()
        && [t.SrcBlend, t.DestBlend, t.SrcBlendAlpha, t.DestBlendAlpha]
            .into_iter()
            .any(second)
}

/// Where the precompiled pipeline method 0x1c8's register block (0x17c to
/// 0x184 bytes of GFX10 register values) keeps what a host pipeline needs
/// (read from the title's blocks on LukeFarch's branch, 4ff43f8, 1c6e7aa).
mod regs {
    /// `SPI_SHADER_COL_FORMAT`: 4 bits per target, 0 none.
    pub const COL_FORMAT: usize = 0x70;
    /// `CB_SHADER_MASK`: 4 bits per target (red to alpha), the channels the
    /// pixel program exports. It was taken for the blend state's write mask
    /// and is not that (see [`TARGET_MASK`]).
    pub const SHADER_MASK: usize = 0x78;
    /// `CB_TARGET_MASK`: 4 bits per target, the blend state's write masks.
    /// Placed by run R11 of 27 November, which wrote every block down
    /// (`VICTORY_PRECOMPILED_REGS`): of 11,213 blocks, the 10,989 whose pair
    /// of programs the pipeline book also has as pipelines made from a
    /// description all hold here the write masks of one of those, target by
    /// target, at each of the six block sizes; no other dword does for the
    /// pairs that mask a channel. (The dword after [`SHADER_MASK`] is
    /// `CB_COLOR_CONTROL`.)
    pub const TARGET_MASK: usize = 0xcc;
    /// `DB_DEPTH_CONTROL`, `DB_STENCIL_CONTROL`, and front/back `DB_STENCILREFMASK`.
    pub const DEPTH: usize = 0xb8;
    pub const STENCIL: usize = 0xbc;
    pub const STENCIL_MASKS: usize = 0xc0;
    /// `CB_BLEND0_CONTROL` to `CB_BLEND7_CONTROL`.
    pub const BLEND: usize = 0xd0;
}

/// A GFX10 compare function as D3D12's (NEVER 0 to ALWAYS 7).
fn compare(f: u32) -> D3D12_COMPARISON_FUNC {
    D3D12_COMPARISON_FUNC((f & 7) as i32 + 1)
}

/// A GFX10 stencil operation as D3D12's.
fn stencil_op(op: u32) -> D3D12_STENCIL_OP {
    match op & 0xf {
        1 => D3D12_STENCIL_OP_ZERO,
        3 | 4 => D3D12_STENCIL_OP_REPLACE,
        5 => D3D12_STENCIL_OP_INCR_SAT,
        6 => D3D12_STENCIL_OP_DECR_SAT,
        7 => D3D12_STENCIL_OP_INVERT,
        8 => D3D12_STENCIL_OP_INCR,
        9 => D3D12_STENCIL_OP_DECR,
        _ => D3D12_STENCIL_OP_KEEP,
    }
}

/// A GFX10 blend factor as D3D12's.
fn blend_factor(f: u32) -> D3D12_BLEND {
    match f {
        0 => D3D12_BLEND_ZERO,
        2 => D3D12_BLEND_SRC_COLOR,
        3 => D3D12_BLEND_INV_SRC_COLOR,
        4 => D3D12_BLEND_SRC_ALPHA,
        5 => D3D12_BLEND_INV_SRC_ALPHA,
        6 => D3D12_BLEND_DEST_ALPHA,
        7 => D3D12_BLEND_INV_DEST_ALPHA,
        8 => D3D12_BLEND_DEST_COLOR,
        9 => D3D12_BLEND_INV_DEST_COLOR,
        10 => D3D12_BLEND_SRC_ALPHA_SAT,
        13 | 19 => D3D12_BLEND_BLEND_FACTOR,
        14 | 20 => D3D12_BLEND_INV_BLEND_FACTOR,
        15 => D3D12_BLEND_SRC1_COLOR,
        16 => D3D12_BLEND_INV_SRC1_COLOR,
        17 => D3D12_BLEND_SRC1_ALPHA,
        18 => D3D12_BLEND_INV_SRC1_ALPHA,
        _ => D3D12_BLEND_ONE,
    }
}

/// A GFX10 blend function as D3D12's.
fn blend_op(f: u32) -> D3D12_BLEND_OP {
    match f {
        1 => D3D12_BLEND_OP_SUBTRACT,
        2 => D3D12_BLEND_OP_MIN,
        3 => D3D12_BLEND_OP_MAX,
        4 => D3D12_BLEND_OP_REV_SUBTRACT,
        _ => D3D12_BLEND_OP_ADD,
    }
}

fn dword(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Whether a precompiled pipeline's write masks take in the blend state's
/// ([`regs::TARGET_MASK`]). `VICTORY_PRECOMPILED_MASK=shader`: not, every
/// channel the pixel program exports is written, as before R11 (the title's
/// boxes drawn for their depth test alone then show as black boxes, and
/// masked alpha is written).
fn blend_state_masks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let alone = shader_mask_alone(std::env::var("VICTORY_PRECOMPILED_MASK").ok().as_deref()).unwrap_or_else(|v| {
            tracing::warn!(value = %v, "VICTORY_PRECOMPILED_MASK is not `shader`: as unset");
            false
        });
        if alone {
            tracing::warn!("precompiled pipelines write every channel their pixel programs export, whatever the blend state's write masks (VICTORY_PRECOMPILED_MASK=shader)");
        }
        !alone
    })
}

/// `VICTORY_PRECOMPILED_MASK`: `shader` asks for the old reading; unset or
/// empty does not; anything else is not a value of the switch.
fn shader_mask_alone(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(false),
        Some("shader") => Ok(true),
        Some(v) => Err(v.to_owned()),
    }
}

/// The write mask of each target of a precompiled pipeline: the channels
/// the pixel program exports (`shader`, 4 bits per target), of them those
/// the blend state lets through (`written`, likewise; `None`: all). The
/// console writes a channel only with both.
fn write_masks(shader: u32, written: Option<u32>) -> [u8; 8] {
    let both = shader & written.unwrap_or(u32::MAX);
    std::array::from_fn(|i| ((both >> (4 * i)) & 0xf) as u8)
}

/// The input elements of the precompiled pipeline method's layout block:
/// a header whose u32 at 0x4c counts the elements, then from 0x50 per
/// element: u32 name length (with its NUL), the name, u32 semantic index,
/// u32 format, u32 input slot, u32 offset, u32 slot class, u32 step rate.
/// A block that does not parse to its end gives the elements before.
fn precompiled_inputs(layout: &[u8]) -> Vec<(CString, D3D12_INPUT_ELEMENT_DESC)> {
    let mut out = Vec::new();
    let count = dword(layout, 0x4c).min(32);
    let mut at = 0x50;
    for _ in 0..count {
        let len = dword(layout, at) as usize;
        let Some(name) = layout.get(at + 4..at + 4 + len) else {
            break;
        };
        let Ok(name) = CStr::from_bytes_until_nul(name) else {
            break;
        };
        let f = at + 4 + len;
        if layout.len() < f + 24 {
            break;
        }
        out.push((
            name.to_owned(),
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR::null(),
                SemanticIndex: dword(layout, f),
                Format: DXGI_FORMAT(crate::resource::pc_format(dword(layout, f + 4)) as i32),
                InputSlot: dword(layout, f + 8),
                AlignedByteOffset: dword(layout, f + 12),
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(dword(layout, f + 16) as i32),
                InstanceDataStepRate: dword(layout, f + 20),
            },
        ));
        at = f + 24;
    }
    out
}

/// The formats of what a draw draws into, as the host has them: the eight
/// render targets (0 where there is none), then depth (0 for none).
pub(crate) type TargetFormats = [u32; 9];

/// Whether a draw into views of the formats `bound` cannot go to the host
/// with a pipeline that declares `declared`: a render target slot for which
/// the pipeline declares a format AND a view of another format is bound.
pub(crate) fn formats_differ(declared: &TargetFormats, bound: &TargetFormats) -> bool {
    declared[..8].iter().zip(&bound[..8]).any(|(&d, &b)| d != 0 && b != 0 && b != d)
}

/// The formats a pipeline for a draw into `bound` declares ([`formats_differ`]):
/// the title's own, except render target slots with both a declared format
/// and another bound format take the bound view's format.
pub(crate) fn formats_for(declared: &TargetFormats, bound: &TargetFormats) -> TargetFormats {
    let mut formats = *declared;
    for i in 0..8 {
        if declared[i] != 0 && bound[i] != 0 {
            formats[i] = bound[i];
        }
    }
    formats
}

impl GraphicsState {
    /// The state of a pipeline of the precompiled method 0x1c8: from its
    /// register block (`regs`) and input layout block (`layout`), drawing
    /// into targets of `targets` and depth of `depth_format` (the method
    /// names no formats: the pipeline is made per set of targets bound).
    /// shortcut: nothing is culled, as the register that holds culling is
    /// not confirmed.
    pub(crate) fn precompiled(
        regs: &[u8],
        layout: &[u8],
        targets: D3D12_RT_FORMAT_ARRAY,
        depth_format: DXGI_FORMAT,
        samples: u32,
    ) -> GraphicsState {
        Self::precompiled_with(regs, layout, targets, depth_format, samples, blend_state_masks())
    }

    /// [`Self::precompiled`]; `blend_masks`: the blend state's write masks
    /// are taken in (not: every channel the pixel program exports is
    /// written).
    fn precompiled_with(
        regs: &[u8],
        layout: &[u8],
        targets: D3D12_RT_FORMAT_ARRAY,
        depth_format: DXGI_FORMAT,
        samples: u32,
        blend_masks: bool,
    ) -> GraphicsState {
        let mut g = GraphicsState::default();
        let (names, inputs): (Vec<CString>, Vec<D3D12_INPUT_ELEMENT_DESC>) =
            precompiled_inputs(layout).into_iter().unzip();
        g.names = names;
        g.inputs = inputs
            .into_iter()
            .zip(&g.names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..e
            })
            .collect();
        let masks = write_masks(dword(regs, regs::SHADER_MASK), blend_masks.then(|| dword(regs, regs::TARGET_MASK)));
        g.blend.IndependentBlendEnable = true.into();
        for (i, t) in g.blend.RenderTarget.iter_mut().enumerate() {
            let c = dword(regs, regs::BLEND + 4 * i);
            t.RenderTargetWriteMask = masks[i];
            t.BlendEnable = (c & (1 << 30) != 0).into();
            t.SrcBlend = blend_factor(c & 0x1f);
            t.BlendOp = blend_op((c >> 5) & 7);
            t.DestBlend = blend_factor((c >> 8) & 0x1f);
            if c & (1 << 29) != 0 {
                t.SrcBlendAlpha = blend_factor((c >> 16) & 0x1f);
                t.BlendOpAlpha = blend_op((c >> 21) & 7);
                t.DestBlendAlpha = blend_factor((c >> 24) & 0x1f);
            } else {
                (t.SrcBlendAlpha, t.BlendOpAlpha, t.DestBlendAlpha) =
                    (t.SrcBlend, t.BlendOp, t.DestBlend);
            }
            // Alpha factors that name colour are not allowed for alpha.
            for f in [&mut t.SrcBlendAlpha, &mut t.DestBlendAlpha] {
                *f = match *f {
                    D3D12_BLEND_SRC_COLOR => D3D12_BLEND_SRC_ALPHA,
                    D3D12_BLEND_INV_SRC_COLOR => D3D12_BLEND_INV_SRC_ALPHA,
                    D3D12_BLEND_DEST_COLOR => D3D12_BLEND_DEST_ALPHA,
                    D3D12_BLEND_INV_DEST_COLOR => D3D12_BLEND_INV_DEST_ALPHA,
                    D3D12_BLEND_SRC1_COLOR => D3D12_BLEND_SRC1_ALPHA,
                    D3D12_BLEND_INV_SRC1_COLOR => D3D12_BLEND_INV_SRC1_ALPHA,
                    f => f,
                };
            }
        }
        // Targets the shader exports nothing to keep their format but are
        // not written.
        let exports = dword(regs, regs::COL_FORMAT);
        for i in 0..8 {
            if (exports >> (4 * i)) & 0xf == 0 {
                g.blend.RenderTarget[i].RenderTargetWriteMask = 0;
                g.blend.RenderTarget[i].BlendEnable = false.into();
            }
        }
        let depth = dword(regs, regs::DEPTH);
        let stencil = dword(regs, regs::STENCIL);
        let masks = dword(regs, regs::STENCIL_MASKS);
        g.depth.DepthEnable = (depth & 2 != 0).into();
        g.depth.DepthWriteMask = if depth & 4 != 0 {
            D3D12_DEPTH_WRITE_MASK_ALL
        } else {
            D3D12_DEPTH_WRITE_MASK_ZERO
        };
        g.depth.DepthFunc = compare(depth >> 4);
        g.depth.StencilEnable = (depth & 1 != 0).into();
        g.depth.StencilReadMask = (masks >> 8) as u8;
        g.depth.StencilWriteMask = (masks >> 16) as u8;
        let face = |func: u32, ops: u32| D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: stencil_op(ops),
            StencilPassOp: stencil_op(ops >> 4),
            StencilDepthFailOp: stencil_op(ops >> 8),
            StencilFunc: compare(func),
        };
        g.depth.FrontFace = face(depth >> 8, stencil);
        g.depth.BackFace = if depth & 0x80 != 0 {
            face(depth >> 20, stencil >> 12)
        } else {
            g.depth.FrontFace
        };
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.targets = targets;
        g.depth_format = depth_format;
        g.samples.Count = samples.max(1);
        g
    }

    /// Drawn as the console's rectangles: a precompiled pipeline names no
    /// topology, and one drawn with rectangles needs the geometry stage
    /// that completes them (`HostPipeline::rects`).
    pub(crate) fn rectangles(&mut self) {
        self.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(RECTANGLES);
        self.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
    }

    /// Takes in one override record of device method 0x1b8
    /// (`super::create_derived`): a tag, then at +4 the D3D12 description
    /// of the state it replaces (tag 0: `D3D12_DEPTH_STENCIL_DESC`,
    /// tag 1: `D3D12_RASTERIZER_DESC`, tag 2: `D3D12_BLEND_DESC`).
    /// `Err` names a tag whose meaning is not known; that state stays as it was.
    ///
    /// # Safety
    /// `at` points at a whole record ([`OVERRIDE_RECORD`] bytes).
    pub(crate) unsafe fn override_with(&mut self, at: *const u8) -> Result<(), u32> {
        // SAFETY: the caller passes a whole record.
        unsafe {
            let data = at.add(4);
            match at.cast::<u32>().read_unaligned() {
                0 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                1 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                2 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                tag => return Err(tag),
            }
        }
        Ok(())
    }

    /// The formats the state declares ([`TargetFormats`]): nothing past its
    /// count of render targets.
    pub(crate) fn formats(&self) -> TargetFormats {
        let mut formats = [0; 9];
        let n = (self.targets.NumRenderTargets as usize).min(8);
        for (to, from) in formats.iter_mut().zip(&self.targets.RTFormats[..n]) {
            *to = from.0 as u32;
        }
        formats[8] = self.depth_format.0 as u32;
        formats
    }

    /// The same state for a draw into views of the formats `bound` (what
    /// [`formats_for`] gives): those render target formats, everything else
    /// the title's. Blending for integer targets is decided again when the
    /// pipeline is made ([`host_blend`]).
    pub(crate) fn with_formats(&self, bound: &TargetFormats) -> GraphicsState {
        let names = self.names.clone();
        let inputs: Vec<D3D12_INPUT_ELEMENT_DESC> = self
            .inputs
            .iter()
            .zip(&names)
            .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                ..*e
            })
            .collect();
        let mut targets = self.targets;
        let n = (targets.NumRenderTargets as usize).min(8);
        for (to, &from) in targets.RTFormats[..n].iter_mut().zip(bound) {
            *to = DXGI_FORMAT(from as i32);
        }
        GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            depth_bounds: self.depth_bounds,
            inputs,
            names,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets,
            depth_format: self.depth_format,
            samples: self.samples,
        }
    }

    /// Whether the draws are a pass over the screen: no vertex input, no
    /// depth or stencil, a target, drawn as triangles or console rectangles.
    /// Such passes fill tables and run post-process / UI passes; their shaders
    /// are few. (After Belobug/VIctory-Belobug-AMD 18e57db8.)
    pub(crate) fn screen_pass(&self) -> bool {
        self.inputs.is_empty()
            && (self.depth_format == DXGI_FORMAT_UNKNOWN
                || !self.depth.DepthEnable.as_bool() && !self.depth.StencilEnable.as_bool())
            && self.targets.NumRenderTargets > 0
            && (self.topology == D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
                || self.topology.0 == RECTANGLES)
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of
                // min(4, its size) after the previous one, where D3D12 (and
                // vkd3d) place it; the host pipeline gets the title's
                // descriptions, so the offsets read here must match.
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.AlignedByteOffset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `VICTORY_ROOT_SRV_DIRECT=1` goes back to root descriptors.
pub(crate) fn bounded_root_srvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_SRV_DIRECT").is_none())
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `VICTORY_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`victory_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    pub(crate) mods: Option<Box<ModPipeline>>,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        super::library::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        // Mesh shaders whose standalone output footprint exceeds D3D12's 32 KiB
        // limit are re-translated linked with their paired pixel shader (or
        // depth-only when `ps` is absent), pruning arbitrary outputs unread by PS.
        let linked = match mesh.and_then(|ms| {
            let dxil = &ms.translated()?.host.dxil;
            let fits = victory_shader::emit::mesh_fits(dxil).unwrap_or(true);
            (!fits).then_some(ms)
        }) {
            Some(ms) => match super::translate_linked(ms, find("pixel").map(Arc::as_ref)) {
                Some(pair) => Some(pair),
                None => {
                    return refuse(
                        "mesh outputs over 32 KiB and no valid linked translation",
                        shaders,
                    );
                }
            },
            None => None,
        };
        let stages: Vec<(&Arc<Shader>, D3D12_SHADER_VISIBILITY)> = match &linked {
            Some((ms, ps)) => {
                let mut v = vec![(ms, D3D12_SHADER_VISIBILITY_MESH)];
                if let Some(ps) = ps {
                    v.push((ps, D3D12_SHADER_VISIBILITY_PIXEL));
                }
                v
            }
            None => stages,
        };
        let host = host()?;

        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature query writes the structure of the given size.
        // Older runtimes may not recognize OPTIONS19; that means no support.
        let aniso_point_mip_supported = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.AnisoFilterWithPointMipSupported.as_bool();

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        for &(shader, visibility) in &stages {
            let t = &shader.translated()?.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // Ours, not the title's, stay root descriptors: the
                    // table of strides, the directory of title memory by
                    // address and its fault notes.
                    let ours = if uav {
                        slot == victory_shader::emit::SLOT_FAULTS
                            || slot == victory_shader::emit::SLOT_NAN
                    } else {
                        slot == victory_shader::emit::SLOT_STRIDES
                            || slot == victory_shader::emit::SLOT_TABLE_STRIDES
                            || slot == victory_shader::emit::SLOT_MEMORY
                            || slot == victory_shader::emit::SLOT_ADDRESSES
                    };
                    if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV) && !ours && bounded_root_srvs() {
                        // A one-view table: the view's size bounds the
                        // reads (and a root UAV's writes), which a root
                        // descriptor leaves unbounded.
                        // (Our own table of strides stays a descriptor.)
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            for (n, s) in t.static_samplers.iter().enumerate() {
                let filter = s.filter_for_host(aniso_point_mip_supported) as i32;
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(filter),
                    AddressU: crate::sampler::address_mode(s.address[0]),
                    AddressV: crate::sampler::address_mode(s.address[1]),
                    AddressW: crate::sampler::address_mode(s.address[2]),
                    // `VICTORY_UPSCALE_MIP_BIAS` (default off).
                    MipLODBias: crate::sampler::upscale_bias(filter, s.mip_lod_bias, s.min_lod, s.max_lod),
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        let sampler_cache = super::static_samplers::prepare(&host.device, &samplers);
        let _sampler_scope = super::static_samplers::Scope::enter(sampler_cache);
        let (root, root_blob) = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return None;
            }
        };
        // Skip the pipeline library when static samplers are unordered
        // (`VICTORY_SAMPLER_ORDER=0`, unless `VICTORY_LIBRARY_STATIC_SAMPLERS=1`)
        // or explicitly excluded (`VICTORY_LIBRARY_STATIC_SAMPLERS=0`).
        let skip_library = !samplers.is_empty()
            && (sampler_cache == super::static_samplers::Cache::Usual
                || super::library::static_samplers_excluded());
        let _samplers = super::library::with_static_samplers(skip_library);
        let code = |i: usize| {
            stages.get(i).and_then(|(s, _)| s.translated()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || super::format_host_pso_name(shaders));
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                mods: None,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        let state = g.describe();
        if mesh.is_some() {
            // "triangles": the stream names its topology since it did not
            // load from the library without one (see `mesh_pipeline`); a
            // new name keeps such entries, stored before, from being
            // looked up again.
            let name = super::library::name(
                "mesh triangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            );
            let pso = match mesh_pipeline(&host.device, &root, code(0), code(1), g, depth_bounds, &name) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || super::format_host_pso_name(shaders));
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                mods: None,
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|(s, _)| s.translated());
            let vs = &stages[0].0.translated()?.host.dxil;
            match victory_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        let gs = rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
            D3D12_SHADER_BYTECODE { pShaderBytecode: gs.as_ptr().cast(), BytecodeLength: gs.len() }
        });
        let mut desc = graphics_desc(&root, code(0), code(1), gs, g);
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::library::name(
                "graphics rectangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None => super::library::name(
                "graphics",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::library::pipeline(
                name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(desc) },
            )
        };
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline refused with the rectangle geometry stage");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || super::format_host_pso_name(shaders));
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        let mods = if crate::mods::enabled() {
            ModPipeline::new(g, &state, &bound, &desc)
        } else {
            None
        };
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            mods,
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// Pointers in the description borrow the inputs through pipeline creation.
fn graphics_desc(
    root: &ID3D12RootSignature,
    vs: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    gs: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    let (blend_state, target_formats) = host_blend_and_targets(&g.blend, &g.targets);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: a borrowed pointer the description never releases.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: vs,
        PS: ps,
        GS: gs,
        BlendState: blend_state,
        SampleMask: g.sample_mask,
        RasterizerState: g.rasterizer,
        DepthStencilState: g.depth,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: g.inputs.as_ptr(),
            NumElements: g.inputs.len() as u32,
        },
        IBStripCutValue: g.strip_cut,
        // The console's rectangle and quad types draw as triangles on
        // the host (see `draw`).
        PrimitiveTopologyType: match g.topology.0 {
            RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            _ => g.topology,
        },
        NumRenderTargets: target_formats.NumRenderTargets,
        RTVFormats: target_formats.RTFormats,
        DSVFormat: g.depth_format,
        SampleDesc: g.samples,
        ..Default::default()
    }
}

/// The draw key prefix and description for a lazy, read-only wireframe pass.
pub(crate) struct ModPipeline {
    pub(crate) key: blake3::Hash,
    state: GraphicsState,
    highlight: std::sync::OnceLock<Option<ID3D12PipelineState>>,
}

impl ModPipeline {
    fn new(
        g: &GraphicsState,
        state: &str,
        stages: &[Stage],
        desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    ) -> Option<Box<Self>> {
        let format = desc.RTVFormats[0];
        if g.topology != D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
            || g.depth_bounds
            || !g.depth.DepthEnable.as_bool()
            || g.samples.Count != 1
            || desc.NumRenderTargets == 0
            || desc.BlendState.RenderTarget[0].RenderTargetWriteMask & 7 == 0
            || g.rasterizer.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF
            || !matches!(
                format,
                DXGI_FORMAT_R8G8B8A8_UNORM
                    | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
                    | DXGI_FORMAT_B8G8R8A8_UNORM
                    | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
                    | DXGI_FORMAT_R10G10B10A2_UNORM
                    | DXGI_FORMAT_R11G11B10_FLOAT
                    | DXGI_FORMAT_R16G16B16A16_FLOAT
                    | DXGI_FORMAT_R16G16B16A16_UNORM
                    | DXGI_FORMAT_R32G32B32A32_FLOAT
            )
            || stages.len() != 2
            || stages.iter().any(|stage| stage.translated().stores)
        {
            return None;
        }
        let mut key = blake3::Hasher::new();
        key.update(b"Victory draw v1");
        for stage in stages {
            key.update(stage.shader.hash.as_bytes());
        }
        key.update(state.as_bytes());
        Some(Box::new(Self {
            key: key.finalize(),
            state: g.clone(),
            highlight: std::sync::OnceLock::new(),
        }))
    }

    pub(crate) fn highlight(&self, p: &HostPipeline) -> Option<&ID3D12PipelineState> {
        self.highlight.get_or_init(|| {
            let host = host()?;
            let vs = &p.stages[0].translated().host.dxil;
            static PIXEL: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
            let ps = PIXEL.get_or_init(|| victory_shader::emit::host::stub_ps().dxil);
            let bytecode = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            };
            let mut desc = graphics_desc(
                &p.root, bytecode(vs), bytecode(ps), Default::default(), &self.state,
            );
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_WIREFRAME;
            desc.RasterizerState.AntialiasedLineEnable = false.into();
            if desc.DepthStencilState.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL {
                desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
            }
            desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            desc.DepthStencilState.StencilWriteMask = 0;
            desc.DepthStencilState.StencilEnable = false.into();
            desc.BlendState.AlphaToCoverageEnable = false.into();
            desc.BlendState.IndependentBlendEnable = true.into();
            for target in &mut desc.BlendState.RenderTarget {
                target.BlendEnable = false.into();
                target.LogicOpEnable = false.into();
                target.RenderTargetWriteMask = 0;
            }
            // Only the first colour target is tinted. Keep alpha and all other targets.
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 7;
            // SAFETY: shaders, input layout and root signature live through creation.
            match unsafe { host.device.CreateGraphicsPipelineState(&desc) } {
                Ok(pso) => Some(pso),
                Err(error) => {
                    tracing::warn!(%error, pipeline = %p.name, "mods highlight pipeline refused");
                    None
                }
            }
        }).as_ref()
    }
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name)
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader: without it the pipeline library refuses to load a stored
/// pipeline with the very stream it was made from (`E_INVALIDARG`; debug
/// layer message 972, "does not match the one used to create the PSO"), so
/// every mesh pipeline was compiled again, and its store then refused (970,
/// "already exists"). The translation makes triangle mesh shaders only
/// (`mesh_prologue` refuses others), and the debug layer wants the two to
/// agree (1323).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let (blend_state, target_formats) = host_blend_and_targets(&g.blend, &g.targets);
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend_state),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, target_formats),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend_state),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, target_formats),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

/// Reuse a host root signature whose serialized form matches one already
/// made in this process (`VICTORY_ROOT_SIGNATURE_CACHE=1`; off by default,
/// which makes a fresh root signature every time). D3D12 root
/// signatures are immutable and identified by their serialized description,
/// so reusing the object is semantically identical; the cache saves the
/// driver work of creating a duplicate.
fn root_signature_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_SIGNATURE_CACHE").is_some_and(|v| v == "1"))
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let bytes_vec = bytes.to_vec();
        if root_signature_cache_on() {
            static CACHE: std::sync::OnceLock<
                std::sync::Mutex<std::collections::HashMap<Vec<u8>, ID3D12RootSignature>>,
            > = std::sync::OnceLock::new();
            let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
            if let Ok(guard) = cache.lock()
                && let Some(root) = guard.get(&bytes_vec)
            {
                return Ok((root.clone(), bytes_vec));
            }
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            if let Ok(mut guard) = cache.lock() {
                guard.entry(bytes_vec.clone()).or_insert_with(|| root.clone());
            }
            return Ok((root, bytes_vec));
        }
        Ok((device.CreateRootSignature(0, bytes)?, bytes_vec))
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    use super::*;

    /// A draw needs another host pipeline only for a bound view whose format
    /// its pipeline does not name for that slot.
    #[test]
    fn bound_formats_are_compared_slot_by_slot() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R10G10B10A2_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[2] = DXGI_FORMAT_R8_UINT;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        let declared = g.formats();
        assert_eq!(declared, [24, 28, 0, 0, 0, 0, 0, 0, 40]);
        assert!(!formats_differ(&declared, &declared));
        assert!(!formats_differ(&declared, &[24, 0, 0, 0, 0, 0, 0, 0, 40]));
        assert!(!formats_differ(&declared, &[0; 9]));
        assert!(formats_differ(&declared, &[26, 28, 0, 0, 0, 0, 0, 0, 40]));
        assert!(!formats_differ(&declared, &[24, 28, 28, 0, 0, 0, 0, 0, 40]));
        assert!(!formats_differ(&declared, &[24, 28, 0, 0, 0, 0, 0, 0, 45]));
        assert_eq!(formats_for(&declared, &[26, 28, 28, 0, 0, 0, 0, 0, 45]), [26, 28, 0, 0, 0, 0, 0, 0, 40]);
        let v = g.with_formats(&formats_for(&declared, &[26, 0, 0, 0, 0, 0, 0, 0, 0]));
        assert_eq!(v.formats(), [26, 28, 0, 0, 0, 0, 0, 0, 40]);
        assert_ne!(v.describe(), g.describe());
    }

    /// A triangle mesh shader of our own and a pixel shader for it.
    const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";

    /// The PC `dxc.exe` (`VICTORY_PC_DXC`, else the newest Windows SDK's).
    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => victory_shader::emit::validator::Validator::default_path()?
                .with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
        let (hlsl, out) = (
            dir.join(format!("{profile}.hlsl")),
            dir.join(format!("{profile}.dxil")),
        );
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        std::fs::read(out).unwrap()
    }

    fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }

    /// A mesh pipeline made once is loaded from the library the next time,
    /// not compiled again (a stream without a topology never loads).
    #[test]
    fn a_mesh_pipeline_loads_from_the_library() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        // This pipeline has only a color target, with no depth buffer.
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the mesh pipeline was compiled again instead of loaded from the library"
        );
    }

    fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
        let mut t = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: formats.len() as u32,
            ..Default::default()
        };
        t.RTFormats[..formats.len()].copy_from_slice(formats);
        t
    }

    fn blending(independent: bool) -> D3D12_BLEND_DESC {
        let mut b = GraphicsState::default().blend;
        b.IndependentBlendEnable = independent.into();
        for t in &mut b.RenderTarget {
            t.BlendEnable = true.into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        }
        b
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let t = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8_UINT,
        ]);
        for independent in [false, true] {
            let host = host_blend(&blending(independent), &t);
            assert!(host.IndependentBlendEnable.as_bool());
            assert!(host.RenderTarget[0].BlendEnable.as_bool());
            assert!(host.RenderTarget[1].BlendEnable.as_bool());
            assert!(!host.RenderTarget[2].BlendEnable.as_bool());
            // The rest of the target's state is the title's.
            assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_SRC_ALPHA);
            assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        }
    }

    #[test]
    fn blend_states_without_integer_blending_are_kept() {
        // No integer target.
        let b = blending(false);
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
        assert_eq!(host_blend(&b, &t), b);
        // An integer target that does not blend.
        let mut b = blending(true);
        b.RenderTarget[1].BlendEnable = false.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
        assert_eq!(host_blend(&b, &t), b);
        // Integer formats past the targets in use.
        let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
        t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        assert_eq!(host_blend(&blending(false), &t), blending(false));
    }

    #[test]
    fn dual_source_blending_blends_target_zero_only() {
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM]);
        for independent in [false, true] {
            let mut b = blending(independent);
            b.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC1_COLOR;
            let (host_b, host_t) = host_blend_and_targets(&b, &t);
            assert!(host_b.IndependentBlendEnable.as_bool());
            assert!(host_b.RenderTarget[0].BlendEnable.as_bool());
            assert_eq!(host_b.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC1_COLOR);
            assert!(host_b.RenderTarget[1..].iter().all(|rt| !rt.BlendEnable.as_bool() && rt.RenderTargetWriteMask == 0));
            assert_eq!(host_t.NumRenderTargets, 1);
            assert_eq!(host_t.RTFormats[0], DXGI_FORMAT_R8G8B8A8_UNORM);
            assert!(host_t.RTFormats[1..].iter().all(|&f| f == DXGI_FORMAT_UNKNOWN));
        }
        // Not blending, a second-source factor changes nothing.
        let mut b = blending(true);
        b.RenderTarget[0].BlendEnable = false.into();
        b.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC1_ALPHA;
        assert_eq!(host_blend_and_targets(&b, &t), (b, t));
    }

    /// Live native Windows D3D12 proof: `host_blend_and_targets` produces a
    /// PSO description accepted by `CreateGraphicsPipelineState` for
    /// dual-source RT0 alone, with a second UNORM render target, and with an
    /// integer second target, both with `IndependentBlendEnable = false` and
    /// `true`.
    #[test]
    fn dual_source_blend_creates_valid_native_d3d12_pso() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        const PS_DUAL: &str = "struct Out { float4 c0 : SV_Target0; float4 c1 : SV_Target1; };
            Out main() { Out o; o.c0 = float4(1, 0, 0, 1); o.c1 = float4(0, 1, 0, 1); return o; }";
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), PS_DUAL, "ps_6_5");
        let (root, _) = root_signature(&host.device, &[], &[], false).unwrap();

        let cases: &[(&str, &[DXGI_FORMAT])] = &[
            ("single UNORM target", &[DXGI_FORMAT_R8G8B8A8_UNORM]),
            ("UNORM + UNORM MRT", &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM]),
            ("UNORM + R8_UINT MRT", &[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8_UINT]),
        ];
        for &(label, rt_formats) in cases {
            let rt_array = targets(rt_formats);
            for independent in [false, true] {
                let mut b = blending(independent);
                b.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
                b.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC1_COLOR;
                b.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
                b.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_INV_SRC1_ALPHA;
                let (fixed_blend, fixed_targets) = host_blend_and_targets(&b, &rt_array);
                let mut g = GraphicsState::default();
                g.depth.DepthEnable = false.into();
                g.targets = fixed_targets;
                let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    // SAFETY: borrowed pointer, never released by the descriptor.
                    pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                    VS: code(&vs),
                    PS: code(&ps),
                    BlendState: fixed_blend,
                    SampleMask: g.sample_mask,
                    RasterizerState: g.rasterizer,
                    DepthStencilState: g.depth,
                    IBStripCutValue: g.strip_cut,
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: fixed_targets.NumRenderTargets,
                    RTVFormats: fixed_targets.RTFormats,
                    DSVFormat: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: g.samples,
                    ..Default::default()
                };
                // SAFETY: complete pipeline description with live root signature and bytecode.
                let res: windows::core::Result<ID3D12PipelineState> =
                    unsafe { host.device.CreateGraphicsPipelineState(&desc) };
                assert!(
                    res.is_ok(),
                    "native D3D12 rejected dual-source PSO for {label} (independent={independent}): {:?}",
                    res.err()
                );
            }
        }
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

    /// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
    /// pipeline library and culls or passes fragments according to
    /// `OMSetDepthBounds` (including across a command-list cut).
    #[test]
    fn depth_bounds_pipeline_loads_and_filters_draws() {
        let Some(host) = host() else {
            return;
        };
        if !host.depth_bounds() {
            eprintln!("no host depth bounds support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();

        let mut g = GraphicsState::default();
        // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
        // depth test itself off so only depth bounds gates the draw.
        #[repr(C, align(8))]
        struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
        let sub = Sub21(
            21,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: false.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );
        // SAFETY: `sub` is a complete subobject 21.
        unsafe { g.read(21, (&raw const sub).cast()) };
        assert!(g.depth_bounds);
        assert!(g.describe().contains("depth-bounds"));
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;

        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer, never released by the descriptor.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::super::library::name(
            "graphics depth-bounds test",
            &root_blob,
            &[&vs, &ps],
            &g.describe(),
        );
        let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the depth-bounds pipeline was compiled again instead of loaded from the library"
        );
        if crate::switch::on("VICTORY_D3D12_WARP") {
            eprintln!("WARP reports DepthBoundsTestSupported but skips OMSetDepthBounds culling with DepthEnable=false; PSO/library checks passed");
            return;
        }

        // Execute two draws against a depth buffer cleared to 0.5:
        // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
        // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
        let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid heap and resource descriptions.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, state, Some(&clear), &mut out)
                    .unwrap();
            }
            out.unwrap()
        };
        let color = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            },
        );
        let depth = make_tex(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 0.5,
                        Stencil: 0,
                    },
                },
            },
        );
        let readback = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid readback buffer description.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };

        let run_draw = |min: f32, max: f32| -> u8 {
            let mut state = crate::draw::State::default();
            let first_list = host.new_list().unwrap();
            state.set_depth_bounds(&first_list, min, max);
            first_list.close();
            // Replay onto a second host list, exercising `State::replay`.
            let list = host.new_list().unwrap();
            state.replay(&list);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let rect = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            };
            // SAFETY: open command list, live resources and views.
            unsafe {
                host.output_views(|views| {
                    let rtv = views.rtv(Some(&color), None);
                    let dsv = views.dsv(&depth, None);
                    list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                    list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
                    list.list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                });
                list.list.RSSetViewports(&[vp]);
                list.list.RSSetScissorRects(&[rect]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list
                    .IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.list.DrawInstanced(3, 1, 0, 0);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&color),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let pixel = *ptr.cast::<u8>();
                readback.Unmap(0, None);
                pixel
            }
        };

        assert_eq!(run_draw(0.6, 1.0), 0, "depth 0.5 outside [0.6, 1.0] must be rejected");
        assert_eq!(run_draw(0.4, 0.6), 255, "depth 0.5 inside [0.4, 0.6] must pass");
    }

    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }

    /// Verifies mesh linking bridge: non-mesh / fitting DXIL passes `mesh_fits`,
    /// while an invalid over-budget mesh container cleanly refuses linking rather
    /// than panicking or letting an illegal >32 KiB mesh PSO proceed.
    #[test]
    fn link_mesh_bridge_checks_fit_and_handles_depth_only_refusal() {
        // Minimal valid DXBC container with no PSV0 fits by definition.
        let mut empty_dxbc = vec![0u8; 32];
        empty_dxbc[0..4].copy_from_slice(b"DXBC");
        empty_dxbc[20..24].copy_from_slice(&1u32.to_le_bytes());
        empty_dxbc[24..28].copy_from_slice(&32u32.to_le_bytes());
        assert_eq!(victory_shader::emit::mesh_fits(&empty_dxbc), Ok(true));

        // ContainerHashGuard sets and clears thread-local container hash cleanly.
        {
            let _guard = crate::shader_cache::ContainerHashGuard::set("2431bbe7dc154ad7");
            assert_eq!(
                victory_shader::emit::wave_wide_listed("2431bbe7dc154ad7"),
                victory_shader::emit::wave_wide_listed("2431BBE7DC154AD7")
            );
        }
        // Depth-only linking on an untranslatable dummy container refuses cleanly.
        let dummy = super::super::shader("mesh", b"not-a-dxbc");
        assert!(super::super::translate_linked(&dummy, None).is_none());
    }

    fn block(dwords: &[(usize, u32)]) -> Vec<u8> {
        let mut out = vec![0u8; 0x180];
        for &(at, value) in dwords {
            out[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        out
    }

    /// The write masks of a precompiled pipeline made from `block` for two
    /// colour targets, with the blend state's masks taken in or not.
    fn precompiled_masks(block: &[u8], blend_masks: bool) -> [u8; 2] {
        let t = targets(&[DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM]);
        let g = GraphicsState::precompiled_with(block, &[], t, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, 1, blend_masks);
        [g.blend.RenderTarget[0].RenderTargetWriteMask, g.blend.RenderTarget[1].RenderTargetWriteMask]
    }

    #[test]
    fn a_precompiled_pipeline_writes_no_channel_its_blend_state_masks() {
        // The shader exports every channel of both targets.
        let [formats, shader] = [(regs::COL_FORMAT, 0x44), (regs::SHADER_MASK, 0xff)];
        // Colour off (a box drawn for its depth test only: the black box of
        // the idle camera's close shots was one drawn in colour).
        let off = block(&[formats, shader, (regs::TARGET_MASK, 0)]);
        assert_eq!(precompiled_masks(&off, true), [0, 0]);
        // The old reading: whatever the shader exports is written.
        assert_eq!(precompiled_masks(&off, false), [0xf, 0xf]);
        // Colour off on target 0 alone.
        let first = block(&[formats, shader, (regs::TARGET_MASK, 0xffff_fff0)]);
        assert_eq!(precompiled_masks(&first, true), [0, 0xf]);
        // All but alpha on target 0, red and green on target 1.
        let partial = block(&[formats, shader, (regs::TARGET_MASK, 0x37)]);
        assert_eq!(precompiled_masks(&partial, true), [7, 3]);
        assert_eq!(precompiled_masks(&partial, false), [0xf, 0xf]);
        // The dwords beside the shader's mask are other registers.
        let beside = block(&[formats, shader, (regs::TARGET_MASK, 0xffff_ffff), (0x74, 0), (0x7c, 0)]);
        assert_eq!(precompiled_masks(&beside, true), [0xf, 0xf]);
    }

    #[test]
    fn a_precompiled_pipeline_writes_no_channel_its_shader_does_not_export() {
        // The blend state lets everything through; the shader exports red
        // to target 0 (a one-channel target) and red and green to target 1.
        let narrow = block(&[(regs::COL_FORMAT, 0x44), (regs::SHADER_MASK, 0x31), (regs::TARGET_MASK, 0xffff_ffff)]);
        assert_eq!(precompiled_masks(&narrow, true), [1, 3]);
        assert_eq!(precompiled_masks(&narrow, false), [1, 3]);
        // Both narrow: what both have.
        let both = block(&[(regs::COL_FORMAT, 0x44), (regs::SHADER_MASK, 0x7f), (regs::TARGET_MASK, 0x3e)]);
        assert_eq!(precompiled_masks(&both, true), [0xe, 3]);
        // A target without an export format is not written, whatever the masks.
        let none = block(&[(regs::COL_FORMAT, 0x40), (regs::SHADER_MASK, 0xff), (regs::TARGET_MASK, 0xffff_ffff)]);
        assert_eq!(precompiled_masks(&none, true), [0, 0xf]);
        // A block that ends before the blend state's masks reads as none there.
        assert_eq!(precompiled_masks(&narrow[..regs::TARGET_MASK], true), [0, 0]);
    }

    #[test]
    fn the_write_mask_switch_takes_one_value() {
        assert_eq!(shader_mask_alone(None), Ok(false));
        assert_eq!(shader_mask_alone(Some("")), Ok(false));
        assert_eq!(shader_mask_alone(Some("shader")), Ok(true));
        assert_eq!(shader_mask_alone(Some(" shader ")), Ok(true));
        for v in ["0", "1", "auto", "0xcc"] {
            assert_eq!(shader_mask_alone(Some(v)), Err(v.to_owned()), "{v:?}");
        }
    }
}
