//! Optional readback of the mode selected by the title's actual mirrored CBV.

use std::sync::{Mutex, OnceLock, atomic::{AtomicU32, AtomicU64, Ordering::Relaxed}};
use windows::Win32::Graphics::Direct3D12::*;
use crate::host::{HostList, host};
use super::Role;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHTING_PROBE").is_some_and(|v| v == "1"))
}

/// The first use of each layout and then at most once per 96 displayed
/// frames, with a fixed total so a long user run has bounded cost.
pub(crate) fn sample(role: Role, at: Option<(u8, u32)>, frame: u64) -> bool {
    if !on() { return false; }
    static NEXT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static COUNT: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
    let i = match (role, at) {
        (Role::Resolve, _) => 0,
        (Role::Reflect, Some((1, 144))) => 1,
        (Role::Reflect, Some((1, 152))) => 2,
        _ => return false,
    };
    let next = NEXT[i].load(Relaxed);
    COUNT[i].load(Relaxed) < 20 && frame >= next
        && NEXT[i].compare_exchange(next, frame.saturating_add(96), Relaxed, Relaxed).is_ok()
        && COUNT[i].fetch_add(1, Relaxed) < 20
}

/// The resource object and its guest memory address for each UAV. Keep only
/// sampled producers and remove a match when a draw actually makes its
/// cross-format SRV readable.
static OUTPUTS: Mutex<Vec<(usize, usize, String)>> = Mutex::new(Vec::new());

pub(crate) fn consumed(source: usize, reader: usize) {
    if !on() { return; }
    let at = crate::resource::texture_memory(source as crate::object::This).map(|v| v.0 as usize);
    OUTPUTS.lock().unwrap_or_else(|e| e.into_inner()).retain(|(id, memory, label)| {
        if *id == source && Some(*memory) == at {
            tracing::info!(producer = %label, reader, source, ?at, frame = crate::frame::current(),
                "lighting probe: a draw reads the sampled output through a shared-exponent SRV");
            false
        } else { true }
    });
}

pub(crate) struct Report {
    data: ID3D12Resource,
    label: String,
}
impl Report {
    /// Called by the existing command-list readback completion, after its
    /// fence. Reads only our private buffer; no title memory is modified.
    pub(crate) fn finish(self) {
        let mut data = std::ptr::null_mut();
        // SAFETY: four bytes copied to an exclusive, completed readback buffer.
        unsafe {
            if self.data.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut data)).is_ok() {
                let gpu_mode = data.cast::<u32>().read_unaligned();
                self.data.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                tracing::info!(probe = %self.label, gpu_mode, "lighting probe: fenced GPU selector");
            }
        }
    }
}

pub(crate) fn record(list: &HostList, role: Role, settings: D3D12_GPU_DESCRIPTOR_HANDLE,
    mut label: String, outputs: [(Option<usize>, &'static str); 2]) -> bool {
    let Some(host) = host() else { return false };
    let Some(pass) = super::ours_pass() else { return false };
    let Some(probes) = &pass.probes else { return false };
    let Some(word) = host.uav_buffer(16) else { return false };
    let Some(data) = host.read_back_buffer(4) else { return false };
    use std::fmt::Write;
    let mut producers = OUTPUTS.lock().unwrap_or_else(|e| e.into_inner());
    for (resource, representation) in outputs {
        if let Some(id) = resource
            && let Some((at, _)) = crate::resource::texture_memory(id as crate::object::This)
        {
            let _ = write!(label, " {representation}_memory={:#x}", at as usize);
            producers.push((id, at as usize, format!("{label} {representation}")));
        }
    }
    drop(producers);
    let l = &list.list;
    // SAFETY: the title's CBV is still bound in this heap. The private UAV
    // is used only by this dispatch; the readback stays alive through its fence.
    unsafe {
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRootDescriptorTable(5, settings);
        l.SetComputeRootUnorderedAccessView(3, word.GetGPUVirtualAddress());
        l.SetPipelineState(&probes[usize::from(role == Role::Reflect)]);
        l.Dispatch(1, 1, 1);
        l.ResourceBarrier(&[crate::host::transition(&word, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        l.CopyBufferRegion(&data, 0, &word, 0, 4);
    }
    list.keep(&word);
    list.keep(&data);
    list.lighting_probe(Report { data, label });
    true
}
