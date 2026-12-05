//! `VICTORY_UPSCALE_FALLBACK=1` (off unless set): a plain bilinear stretch of the title's scene
//! over the upscaling's output, recorded when a DLSS evaluation of ours failed. The title's own
//! upscaling does not run for that frame (`Taken::Dlss` was answered already), so without it the
//! output keeps the frame before; this keeps the picture moving at the scene's sharpness.
//!
//! From Foxhound (readmet3xt-lab/foxhound 889d607 and its `streamline/stretch.rs`,
//! GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

const SOURCE: &str = r#"
#define ROOT "RootConstants(num32BitConstants=6, b0), DescriptorTable(SRV(t0), UAV(u0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Sizes : register(b0) {
    uint2 out_size;
    float2 inv_out;
    float2 uv_scale;
};
Texture2D<float4> scene : register(t0);
RWTexture2D<float4> output : register(u0);
SamplerState smooth_ : register(s0);
[RootSignature(ROOT)]
[numthreads(8, 8, 1)]
void stretch(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= out_size)) return;
    float2 uv = (float2(id.xy) + 0.5) * inv_out * uv_scale;
    output[id.xy] = scene.SampleLevel(smooth_, uv, 0);
}
"#;

/// Whether a failed DLSS upscaling falls back to the plain stretch (read once; off: the output
/// keeps the frame before, as before).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPSCALE_FALLBACK").is_some_and(|v| v == "1"))
}

/// Descriptor pairs (scene, output) in the pass's heap, used in turn: far more than the
/// upscalings in flight.
const PAIRS: u32 = 128;

struct Pass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let code = crate::host::compile(SOURCE, s!("stretch"), s!("cs_5_1"))?;
    // SAFETY: the root signature is inside the shader; plain creations.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pipeline = device.CreateComputePipelineState(&desc)?;
        let heap: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: PAIRS * 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        Ok(Pass {
            root,
            pipeline,
            heap,
            step,
            next: AtomicU32::new(0),
        })
    }
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = crate::host::host()?;
        make(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "upscale fallback: the plain stretch could not be made"))
            .ok()
    })
    .as_ref()
}

/// A format the output can be written in as an unordered-access view, or none.
fn uav_format(d: &D3D12_RESOURCE_DESC) -> Option<DXGI_FORMAT> {
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.SampleDesc.Count != 1
        || !d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    {
        return None;
    }
    match d.Format.0 {
        // Typeless: the plain type of the same layout.
        9 => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        23 => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        27 => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        // Typed formats a compute shader may store (sRGB ones may not).
        10 | 11 | 13 | 24 | 26 | 28 | 2 | 41 => Some(d.Format),
        _ => None,
    }
}

/// The part of the scene texture (`scene` texels) the render takes, as texture coordinates.
fn uv_scale(render: [u32; 2], scene: [u64; 2]) -> [f32; 2] {
    [0, 1].map(|i| (render[i].max(1) as f32 / scene[i].max(1) as f32).min(1.0))
}

/// The colour `scene` (its `render` corner) stretched over `output` (`out_size`), recorded into
/// the open `list`; the scene readable by a compute shader and the output in unordered access.
/// Why not, if it was not recorded.
pub(super) fn record(
    list: &ID3D12GraphicsCommandList,
    scene: &ID3D12Resource,
    output: &ID3D12Resource,
    render: [u32; 2],
    out_size: [u32; 2],
) -> Result<(), &'static str> {
    let pass = pass().ok_or("the plain stretch could not be made")?;
    let host = crate::host::host().ok_or("no host")?;
    // SAFETY: live resources.
    let (sd, od) = unsafe { (scene.GetDesc(), output.GetDesc()) };
    let scene_format = crate::compose::view(&sd).ok_or("the scene cannot be read as a picture")?;
    let output_format =
        uav_format(&od).ok_or("the output cannot be written by a compute shader")?;
    if sd.Width == 0 || sd.Height == 0 || out_size.contains(&0) {
        return Err("an empty size");
    }
    let pair = pass.next.fetch_add(1, Relaxed) % PAIRS;
    // SAFETY: the pass's own heap; slots inside it.
    let (cpu, gpu) = unsafe {
        (
            pass.heap.GetCPUDescriptorHandleForHeapStart(),
            pass.heap.GetGPUDescriptorHandleForHeapStart(),
        )
    };
    let at = |slot: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: cpu.ptr + (slot * pass.step) as usize,
    };
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: scene_format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: output_format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV::default(),
        },
    };
    let uv = uv_scale(render, [sd.Width, u64::from(sd.Height)]);
    let words: [u32; 6] = [
        out_size[0],
        out_size[1],
        (1.0 / out_size[0] as f32).to_bits(),
        (1.0 / out_size[1] as f32).to_bits(),
        uv[0].to_bits(),
        uv[1].to_bits(),
    ];
    // SAFETY: an open list; views of live resources in the pass's heap; the pass's objects live
    // as long as the process. The list's own heaps and roots are set again after (the external
    // work's replay, `crate::list::external`).
    unsafe {
        host.device
            .CreateShaderResourceView(scene, Some(&srv), at(pair * 2));
        host.device
            .CreateUnorderedAccessView(output, None, Some(&uav), at(pair * 2 + 1));
        list.SetDescriptorHeaps(&[Some(pass.heap.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pipeline);
        list.SetComputeRoot32BitConstants(0, 6, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + u64::from(pair * 2 * pass.step),
            },
        );
        list.Dispatch(out_size[0].div_ceil(8), out_size[1].div_ceil(8), 1);
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        list.ResourceBarrier(&[barrier]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scene_corner_is_what_the_render_takes() {
        assert_eq!(uv_scale([2560, 1440], [2560, 1440]), [1.0, 1.0]);
        assert_eq!(uv_scale([1280, 720], [2560, 1440]), [0.5, 0.5]);
        // Never past the texture, never empty.
        assert_eq!(uv_scale([4000, 1440], [2560, 1440]), [1.0, 1.0]);
        assert_eq!(uv_scale([0, 0], [0, 0]), [1.0, 1.0]);
    }

    #[test]
    fn outputs_a_compute_shader_can_store() {
        let desc = |format: i32, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: DXGI_FORMAT(format),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        };
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(uav_format(&desc(27, uav)), Some(DXGI_FORMAT_R8G8B8A8_UNORM));
        assert_eq!(
            uav_format(&desc(10, uav)),
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
        assert_eq!(uav_format(&desc(29, uav)), None, "sRGB");
        assert_eq!(
            uav_format(&desc(28, D3D12_RESOURCE_FLAG_NONE)),
            None,
            "no unordered access"
        );
    }

    #[test]
    fn the_stretch_compiles() {
        crate::host::compile(SOURCE, s!("stretch"), s!("cs_5_1")).unwrap();
    }
}
