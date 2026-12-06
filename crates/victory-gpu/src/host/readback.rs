//! Priority read-backs and fast copies back.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// Highest value signalled on `Host::fence` (direct queue), readable lock-free
/// by the independent `FastCopy` queue for Class 2 VEH demotions and Class 3
/// priority readbacks without acquiring `Host::submitted`.
pub(super) static SUBMITTED_FENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether Class 3 priority fast-lane readbacks (`GetBVHCompactedSize`, etc.)
/// are fetched asynchronously on `FastCopy` ahead of bulk `relay`
/// (`VICTORY_PRIORITY_READBACK=0` disables; default ON).
pub(crate) fn priority_readback_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRIORITY_READBACK").is_none_or(|v| v != "0"))
}

pub(super) struct PriorityJob {
    pub(super) wait_fence: u64,
    pub(super) fetched_after: u64,
    pub(super) items: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
}

pub(super) static PRIORITY_QUEUE: Mutex<std::collections::VecDeque<PriorityJob>> =
    Mutex::new(std::collections::VecDeque::new());
pub(super) static PRIORITY_CV: std::sync::Condvar = std::sync::Condvar::new();
pub(super) static PRIORITY_THREAD: OnceLock<()> = OnceLock::new();
/// Telemetry counters: 0 batches, 1 items, 2 bytes written to title RAM,
/// 3 direct-fence wait us (outside `FAST_COPY` lock), 4 FastCopy DMA us.
pub(super) static PRIORITY_RB_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(super) fn enqueue_priority_readbacks(
    wait_fence: u64,
    fetched_after: u64,
    items: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
) {
    PRIORITY_THREAD.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory-priority-rb".into())
            .spawn(priority_readback_loop);
    });
    {
        let mut q = PRIORITY_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(PriorityJob { wait_fence, fetched_after, items });
    }
    PRIORITY_CV.notify_one();
}

pub(super) fn priority_readback_loop() {
    loop {
        let job = {
            let mut q = PRIORITY_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            while q.is_empty() {
                q = PRIORITY_CV.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            // Coalesce any already-queued priority jobs into a single FastCopy submit
            // waiting on the highest fence so back-to-back asks land in one DMA.
            let mut merged = q.pop_front().unwrap();
            while let Some(next) = q.pop_front() {
                merged.wait_fence = merged.wait_fence.max(next.wait_fence);
                merged.fetched_after = merged.fetched_after.max(next.fetched_after);
                merged.items.extend(next.items);
            }
            merged
        };
        if let Some(host) = host() {
            host.priority_readback_batch(&job.items, job.wait_fence, job.fetched_after);
        }
    }
}

pub(super) fn priority_readback_report(frames: f64) {
    let batches = PRIORITY_RB_STATS[0].swap(0, Ordering::Relaxed);
    let items = PRIORITY_RB_STATS[1].swap(0, Ordering::Relaxed);
    let bytes = PRIORITY_RB_STATS[2].swap(0, Ordering::Relaxed);
    let fence_us = PRIORITY_RB_STATS[3].swap(0, Ordering::Relaxed);
    let dma_us = PRIORITY_RB_STATS[4].swap(0, Ordering::Relaxed);
    if batches == 0 {
        return;
    }
    let f = frames.max(1.0);
    tracing::info!(
        "Class 3 priority readbacks (VICTORY_PRIORITY_READBACK): per frame {:.1} batches, {:.1} items, {:.0} B landed, {:.2} ms fence wait + {:.2} ms FastCopy DMA",
        batches as f64 / f,
        items as f64 / f,
        bytes as f64 / f,
        fence_us as f64 / 1000.0 / f,
        dma_us as f64 / 1000.0 / f,
    );
}

/// Independent `D3D12_COMMAND_LIST_TYPE_COPY` queue + tiny reusable readback
/// buffer used by Class 2 on-demand VEH piece materialization and Class 3
/// priority readbacks (`GetBVHCompactedSize`) without contending on the direct
/// queue or bulk `relay`.
pub(super) struct FastCopy {
    pub(super) queue: ID3D12CommandQueue,
    pub(super) allocator: ID3D12CommandAllocator,
    pub(super) list: ID3D12GraphicsCommandList,
    pub(super) fence: ID3D12Fence,
    pub(super) event: HANDLE,
    pub(super) seq: u64,
    pub(super) readback: Option<(ID3D12Resource, *mut u8, u64)>,
}

// SAFETY: accessed exclusively under `FAST_COPY`'s mutex; COM handles and
// mapped readback pointer are owned by `FastCopy`.
unsafe impl Send for FastCopy {}

pub(super) static FAST_COPY: OnceLock<Mutex<Option<FastCopy>>> = OnceLock::new();

impl Host {
    pub(super) fn fast_copy_mutex(&self) -> &Mutex<Option<FastCopy>> {
        FAST_COPY.get_or_init(|| {
            let made = (|| -> windows::core::Result<FastCopy> {
                let desc = D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                };
                // SAFETY: plain D3D12 object creation on a live device.
                unsafe {
                    let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&desc)?;
                    let allocator: ID3D12CommandAllocator =
                        self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    let list: ID3D12GraphicsCommandList =
                        self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                    list.Close()?;
                    let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                    let event = CreateEventW(None, false, false, None)?;
                    name(&queue, || "victory: fast copy readback queue".into());
                    Ok(FastCopy { queue, allocator, list, fence, event, seq: 0, readback: None })
                }
            })();
            match made {
                Ok(fc) => Mutex::new(Some(fc)),
                Err(e) => {
                    tracing::warn!(error = %e, "could not create fast copy readback queue");
                    Mutex::new(None)
                }
            }
        })
    }

    /// Reads `[offset, offset + dst.len())` from a GPU `buffer` synchronously on
    /// the independent `COPY` queue after waiting on the latest submitted direct
    /// fence. Never acquires `Host::submitted`, preventing VEH deadlocks.
    pub(crate) fn readback_buffer_now(&self, buffer: &ID3D12Resource, offset: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        let wait_fence = SUBMITTED_FENCE.load(Ordering::Acquire);
        let mut guard = self.fast_copy_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let Some(fc) = guard.as_mut() else {
            return false;
        };
        let need = (dst.len() as u64).next_multiple_of(64 << 10).max(256 << 10);
        if fc.readback.as_ref().is_none_or(|b| b.2 < need) {
            fc.readback = self.readback_buffer(need).map(|(b, p)| (b, p, need));
        }
        let Some((ref rb, rb_ptr, _)) = fc.readback else {
            return false;
        };
        // SAFETY: serialized under `FAST_COPY`; buffers are live and sized >= `dst.len()`.
        let ok = unsafe {
            (|| -> windows::core::Result<()> {
                if wait_fence > 0 && self.fence.GetCompletedValue() < wait_fence {
                    fc.queue.Wait(&self.fence, wait_fence)?;
                }
                fc.allocator.Reset()?;
                fc.list.Reset(&fc.allocator, None)?;
                fc.list.CopyBufferRegion(rb, 0, buffer, offset, dst.len() as u64);
                fc.list.Close()?;
                fc.queue.ExecuteCommandLists(&[Some(fc.list.cast()?)]);
                fc.seq += 1;
                fc.queue.Signal(&fc.fence, fc.seq)?;
                if fc.fence.GetCompletedValue() < fc.seq {
                    fc.fence.SetEventOnCompletion(fc.seq, fc.event)?;
                    WaitForSingleObject(fc.event, INFINITE);
                }
                std::ptr::copy_nonoverlapping(rb_ptr, dst.as_mut_ptr(), dst.len());
                Ok(())
            })()
        };
        if let Err(e) = ok {
            tracing::warn!(error = %e, offset, len = dst.len(), "fast copy readback failed");
            return false;
        }
        true
    }

    /// Reads multiple `piece_len`-byte slices at `offsets` from a GPU `buffer`
    /// in chunked single-fence `FastCopy` batches (used by Class 2 buffer
    /// circuit-breaker demotion so retiring an entire mixed arena takes one GPU
    /// wait instead of hundreds of per-block VEH drains).
    pub(crate) fn readback_buffer_batch_now(
        &self,
        buffer: &ID3D12Resource,
        offsets: &[u64],
        piece_len: usize,
    ) -> Option<Vec<u8>> {
        if offsets.is_empty() || piece_len == 0 {
            return Some(Vec::new());
        }
        const MAX_CHUNK_BYTES: usize = 8 << 20;
        let per_chunk = (MAX_CHUNK_BYTES / piece_len).max(1);
        let wait_fence = SUBMITTED_FENCE.load(Ordering::Acquire);
        let mut out = vec![0u8; offsets.len().checked_mul(piece_len)?];
        let mut guard = self.fast_copy_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let fc = guard.as_mut()?;
        for (chunk_idx, chunk) in offsets.chunks(per_chunk).enumerate() {
            let chunk_bytes = chunk.len() * piece_len;
            let need = (chunk_bytes as u64).next_multiple_of(64 << 10).max(256 << 10);
            if fc.readback.as_ref().is_none_or(|b| b.2 < need) {
                fc.readback = self.readback_buffer(need).map(|(b, p)| (b, p, need));
            }
            let (ref rb, rb_ptr, _) = *fc.readback.as_ref()?;
            // SAFETY: serialized under `FAST_COPY`; `rb` is sized >= `chunk_bytes`.
            let ok = unsafe {
                (|| -> windows::core::Result<()> {
                    if chunk_idx == 0 && wait_fence > 0 && self.fence.GetCompletedValue() < wait_fence {
                        fc.queue.Wait(&self.fence, wait_fence)?;
                    }
                    fc.allocator.Reset()?;
                    fc.list.Reset(&fc.allocator, None)?;
                    for (i, &off) in chunk.iter().enumerate() {
                        fc.list.CopyBufferRegion(
                            rb,
                            (i * piece_len) as u64,
                            buffer,
                            off,
                            piece_len as u64,
                        );
                    }
                    fc.list.Close()?;
                    fc.queue.ExecuteCommandLists(&[Some(fc.list.cast()?)]);
                    fc.seq += 1;
                    fc.queue.Signal(&fc.fence, fc.seq)?;
                    if fc.fence.GetCompletedValue() < fc.seq {
                        fc.fence.SetEventOnCompletion(fc.seq, fc.event)?;
                        WaitForSingleObject(fc.event, INFINITE);
                    }
                    let dst_off = chunk_idx * per_chunk * piece_len;
                    std::ptr::copy_nonoverlapping(rb_ptr, out.as_mut_ptr().add(dst_off), chunk_bytes);
                    Ok(())
                })()
            };
            if let Err(e) = ok {
                tracing::warn!(error = %e, pieces = chunk.len(), "fast copy batch readback failed");
                return None;
            }
        }
        Some(out)
    }

    /// Class 3 priority fast-lane: copies a batch of tiny `(shadow, offset, len)`
    /// ranges on the independent `COPY` queue once `wait_fence` completes on the
    /// direct queue, then lands each changed dword into title RAM + shadow mirror.
    /// Returns `(items_processed, bytes_written_to_title)`.
    pub(crate) fn priority_readback_batch(
        &self,
        items: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
        wait_fence: u64,
        fetched_after: u64,
    ) -> (usize, usize) {
        if items.is_empty() {
            return (0, 0);
        }
        let started = std::time::Instant::now();
        // Wait for the direct queue fence *before* acquiring `FAST_COPY` so
        // Class 2 on-demand VEH demotions never block behind a 30-100 ms frame
        // fence wait on the background Class 3 thread.
        if wait_fence > 0 && unsafe { self.fence.GetCompletedValue() } < wait_fence {
            thread_local! {
                static WAIT_EVENT: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
            }
            let event_raw = WAIT_EVENT.with(|cell| {
                let cur = cell.get();
                if cur != 0 {
                    cur
                } else {
                    // SAFETY: creating a thread-owned Win32 auto-reset event.
                    let h = unsafe { CreateEventW(None, false, false, None) }.map_or(0, |h| h.0 as isize);
                    cell.set(h);
                    h
                }
            });
            if event_raw != 0 {
                let ev = HANDLE(event_raw as *mut _);
                // SAFETY: valid D3D12 fence and thread-local Win32 event handle.
                unsafe {
                    if self.fence.GetCompletedValue() < wait_fence
                        && self.fence.SetEventOnCompletion(wait_fence, ev).is_ok()
                    {
                        WaitForSingleObject(ev, INFINITE);
                    }
                }
            }
        }
        let fence_wait_us = started.elapsed().as_micros() as u64;
        // Pack valid entries into 64-byte-aligned slots inside `FastCopy.readback`.
        let mut plan: Vec<(usize, usize, usize)> = Vec::with_capacity(items.len());
        let mut total = 0usize;
        for (i, (shadow, offset, len)) in items.iter().enumerate() {
            let slen = shadow.span().1 as usize;
            if *len == 0 || offset.saturating_add(*len) > slen {
                continue;
            }
            let slot = total;
            total = total.saturating_add(len.next_multiple_of(64));
            plan.push((i, slot, *len));
        }
        if plan.is_empty() {
            return (0, 0);
        }
        let dma_started = std::time::Instant::now();
        let mut copied = vec![0u8; total];
        let ok = {
            let mut guard = self.fast_copy_mutex().lock().unwrap_or_else(|e| e.into_inner());
            let Some(fc) = guard.as_mut() else {
                return (0, 0);
            };
            let need = (total as u64).next_multiple_of(64 << 10).max(256 << 10);
            if fc.readback.as_ref().is_none_or(|b| b.2 < need) {
                fc.readback = self.readback_buffer(need).map(|(b, p)| (b, p, need));
            }
            let Some((ref rb, rb_ptr, _)) = fc.readback else {
                return (0, 0);
            };
            // SAFETY: serialized under `FAST_COPY`; all source shadows are held alive
            // by `items` and bounds-checked above; `rb` is sized >= `total`.
            unsafe {
                (|| -> windows::core::Result<()> {
                    if wait_fence > 0 && self.fence.GetCompletedValue() < wait_fence {
                        fc.queue.Wait(&self.fence, wait_fence)?;
                    }
                    fc.allocator.Reset()?;
                    fc.list.Reset(&fc.allocator, None)?;
                    for &(idx, slot, len) in &plan {
                        let (ref shadow, offset, _) = items[idx];
                        fc.list.CopyBufferRegion(rb, slot as u64, &shadow.buffer, offset as u64, len as u64);
                    }
                    fc.list.Close()?;
                    fc.queue.ExecuteCommandLists(&[Some(fc.list.cast()?)]);
                    fc.seq += 1;
                    fc.queue.Signal(&fc.fence, fc.seq)?;
                    if fc.fence.GetCompletedValue() < fc.seq {
                        fc.fence.SetEventOnCompletion(fc.seq, fc.event)?;
                        WaitForSingleObject(fc.event, INFINITE);
                    }
                    std::ptr::copy_nonoverlapping(rb_ptr, copied.as_mut_ptr(), total);
                    Ok(())
                })()
            }
        };
        let dma_us = dma_started.elapsed().as_micros() as u64;
        if let Err(e) = ok {
            tracing::warn!(error = %e, items = plan.len(), "Class 3 priority readback batch failed");
            return (0, 0);
        }
        let mut bytes_written = 0usize;
        for &(idx, slot, len) in &plan {
            let (ref shadow, offset, _) = items[idx];
            bytes_written += shadow.land_priority(offset, &copied[slot..slot + len], fetched_after);
        }
        PRIORITY_RB_STATS[0].fetch_add(1, Ordering::Relaxed);
        PRIORITY_RB_STATS[1].fetch_add(plan.len() as u64, Ordering::Relaxed);
        PRIORITY_RB_STATS[2].fetch_add(bytes_written as u64, Ordering::Relaxed);
        PRIORITY_RB_STATS[3].fetch_add(fence_wait_us, Ordering::Relaxed);
        PRIORITY_RB_STATS[4].fetch_add(dma_us, Ordering::Relaxed);
        (plan.len(), bytes_written)
    }

    pub(super) fn readback_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: plain readback buffer creation + persistent CPU mapping.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buffer)
                .ok()?;
            let buffer = buffer?;
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            name(&buffer, || "victory: fast copy readback buffer".into());
            Some((buffer, ptr.cast::<u8>()))
        }
    }
}
