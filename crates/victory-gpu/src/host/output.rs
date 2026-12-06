//! Output views and fallback descriptor heaps.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

impl Host {

    /// Prepare and record the CPU descriptors for one output-merger call or clear.
    /// D3D12 copies these descriptors during recording. Each thread owns its
    /// scratch heaps through the call, even if it is preempted before recording.
    pub(crate) fn output_views(&self, record: impl FnOnce(&mut OutputViews<'_>)) {
        thread_local! {
            static HEAPS: std::cell::RefCell<Option<OutputHeaps>> = const { std::cell::RefCell::new(None) };
        }
        HEAPS.with(|heaps| {
            let mut heaps = heaps.borrow_mut();
            let heaps = heaps.get_or_insert_with(|| OutputHeaps {
                colors: OutputHeap::new(
                    &self.device,
                    D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT,
                ),
                depth: OutputHeap::new(&self.device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
            });
            record(&mut OutputViews {
                device: &self.device,
                heaps,
                next_rtv: 0,
                has_dsv: false,
            });
        });
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }
}

pub(super) struct OutputHeaps {
    pub(super) colors: OutputHeap,
    pub(super) depth: OutputHeap,
}

pub(super) struct OutputHeap {
    pub(super) _heap: ID3D12DescriptorHeap,
    pub(super) start: usize,
    pub(super) step: usize,
}

impl OutputHeap {
    pub(super) fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, slots: u32) -> Self {
        // SAFETY: a CPU-only heap description and a live device.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: slots,
                    ..Default::default()
                })
                .unwrap_or_else(|e| fail(format_args!("output descriptor heap: {e}")));
            Self {
                start: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind) as usize,
                _heap: heap,
            }
        }
    }

    pub(super) fn slot(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + index as usize * self.step,
        }
    }
}

pub(crate) struct OutputViews<'a> {
    pub(super) device: &'a ID3D12Device,
    pub(super) heaps: &'a OutputHeaps,
    pub(super) next_rtv: u32,
    pub(super) has_dsv: bool,
}

impl OutputViews<'_> {
    /// A host render target view, valid within the recording scope.
    pub(crate) fn rtv(
        &mut self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        assert!(self.next_rtv < D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT);
        let slot = self.heaps.colors.slot(self.next_rtv);
        self.next_rtv += 1;
        // SAFETY: this thread owns the slot and the resource is live, or the
        // description supplies the type of a null view.
        unsafe {
            self.device
                .CreateRenderTargetView(resource, desc.map(std::ptr::from_ref), slot)
        };
        slot
    }

    /// A host depth view, valid within the recording scope.
    pub(crate) fn dsv(
        &mut self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        assert!(!std::mem::replace(&mut self.has_dsv, true));
        let slot = self.heaps.depth.slot(0);
        // SAFETY: this thread owns the slot and the resource is live.
        unsafe {
            self.device
                .CreateDepthStencilView(resource, desc.map(std::ptr::from_ref), slot)
        };
        slot
    }
}

/// (`VICTORY_THIN_SPLIT=1`) Per-frame `HostList::reset` & `close` split:
/// `[0] reset_book_ns`, `[1] reset_d3d12_ns`, `[2] close_book_ns`, `[3] close_d3d12_ns`,
/// `[4] reset_calls`, `[5] close_calls`, `[6] close_coming_ns`.
pub(super) static RESET_CLOSE_SPLIT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn reset_close_split_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let ms = |i: usize| RESET_CLOSE_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / (frames * 1_000_000.0);
    let cnt = |i: usize| RESET_CLOSE_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "HostList reset/close split per frame (VICTORY_THIN_SPLIT=1, all threads): reset(book {:.2}, d3d12 {:.2} ms, {:.0} calls), close(book {:.2} [coming {:.2}], d3d12 {:.2} ms, {:.0} calls)",
        ms(0),
        ms(1),
        cnt(4),
        ms(2),
        ms(6),
        ms(3),
        cnt(5),
    );
}
