//! List-local constant buffers whose bytes are still on the GPU. Only a known
//! writer covering the whole aligned CBV and ordered by a guest barrier can
//! supply it. A GPU copy freezes that value for an already recorded draw.

use super::*;
use crate::shadow::Shadow;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone)]
struct Writer {
    end: usize,
    serial: u64,
    shadow: Arc<Shadow>,
}

#[derive(Default)]
pub(super) struct Producers {
    ranges: BTreeMap<usize, Writer>,
    serial: u64,
    visible: u64,
    // Retained by the list through completion, including repeated execution.
    chunks: Vec<ID3D12Resource>,
    used: usize,
    // Separate descriptor tables may consume the same immutable snapshot.
    // Source ranges retain only their latest generation in the index.
    snapshots: crate::fast::Map<(usize, usize), (u64, usize, usize)>,
    collecting: bool,
    candidates: Vec<(usize, usize, Arc<Shadow>)>,
}

impl Producers {
    pub(super) fn clear(&mut self) {
        self.ranges.clear();
    }

    // Leave untouched parts of each older producer available.
    pub(super) fn erase(&mut self, from: usize, end: usize) -> bool {
        if from >= end {
            return false;
        }
        let mut changed = false;
        while let Some((&at, _)) = self
            .ranges
            .range(..end)
            .next_back()
            .filter(|(_, w)| w.end > from)
        {
            let mut old = self.ranges.remove(&at).unwrap();
            if old.end > end {
                self.ranges.insert(end, old.clone());
            }
            if at < from {
                old.end = from;
                self.ranges.insert(at, old);
            }
            changed = true;
        }
        changed
    }

    /// Only a successfully recorded compute dispatch establishes a known
    /// producer. Other kinds of GPU work can invalidate an older one.
    pub(super) fn declares(&mut self, shadow: &Arc<Shadow>, from: usize, len: usize) -> bool {
        if self.collecting {
            self.candidates.push((from, len, shadow.clone()));
            false
        } else {
            self.erase(from, from.saturating_add(len))
        }
    }

    fn record(&mut self, shadow: &Arc<Shadow>, from: usize, len: usize) -> bool {
        let end = from.saturating_add(len);
        if from >= end {
            return false;
        }
        if let Some(old) = self.ranges.get_mut(&from)
            && old.end == end
            && Arc::ptr_eq(&old.shadow, shadow)
        {
            if old.serial > self.visible {
                return false;
            }
            self.serial += 1;
            old.serial = self.serial;
        } else {
            self.erase(from, end);
            self.serial += 1;
            self.ranges.insert(
                from,
                Writer {
                    end,
                    shadow: shadow.clone(),
                    serial: self.serial,
                },
            );
        }
        true
    }

    pub(super) fn source(&self, from: usize, end: usize) -> Option<(u64, &Arc<Shadow>)> {
        let size = end.checked_sub(from)?;
        if size == 0 || size > 65_536 || !size.is_multiple_of(256) || !from.is_multiple_of(256) {
            return None;
        }
        let (_, writer) = self.ranges.range(..=from).next_back()?;
        (writer.end >= end && writer.serial <= self.visible)
            .then_some((writer.serial, &writer.shadow))
    }

    fn destination(&mut self, size: usize) -> Option<(usize, usize)> {
        const CHUNK: usize = 64 << 10;
        if self.chunks.is_empty() || self.used + size > CHUNK {
            self.chunks.push(host()?.uav_buffer(CHUNK as u64)?);
            self.used = 0;
        }
        let at = self.used;
        self.used += size;
        Some((self.chunks.len() - 1, at))
    }
}

/// Synchronize only the source and destination buffers so unrelated rendering
/// remains in flight. Each snapshot occupies a distinct destination interval.
fn copy_barriers(
    commands: &ID3D12GraphicsCommandList7,
    src: &ID3D12Resource,
    dst: &ID3D12Resource,
    entering: bool,
) {
    let barrier = |buffer: &ID3D12Resource, copy_access| {
        let (before, after, from, to) = if entering {
            (
                D3D12_BARRIER_ACCESS_COMMON,
                copy_access,
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_SYNC_COPY,
            )
        } else {
            (
                copy_access,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_SYNC_ALL,
            )
        };
        D3D12_BUFFER_BARRIER {
            SyncBefore: from,
            SyncAfter: to,
            AccessBefore: before,
            AccessAfter: after,
            // Borrow through Barrier. The recorded list owns both resources.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Offset: 0,
            Size: u64::MAX,
        }
    };
    let barriers = [
        barrier(src, D3D12_BARRIER_ACCESS_COPY_SOURCE),
        barrier(dst, D3D12_BARRIER_ACCESS_COPY_DEST),
    ];
    // SAFETY: the borrowed barriers and resources live through this call.
    unsafe {
        commands.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: barriers.as_ptr(),
            },
        }])
    }
}

impl HostList {
    #[cfg(test)]
    pub(crate) fn accepts_produced_constants(&self) -> bool {
        self.constant_commands.is_some()
    }

    pub(crate) fn begin_constant_dispatch(&self) {
        if self.constant_commands.is_some() {
            self.deferred().constant_producers.collecting = true;
        }
    }

    pub(crate) fn end_constant_dispatch(&self, ran: bool) {
        if self.constant_commands.is_none() {
            return;
        }
        let mut deferred = self.deferred();
        let producers = &mut deferred.constant_producers;
        producers.collecting = false;
        let mut candidates = std::mem::take(&mut producers.candidates);
        let mut changed = false;
        if ran {
            for (from, len, shadow) in &candidates {
                changed |= producers.record(shadow, *from, *len);
            }
        }
        candidates.clear();
        producers.candidates = candidates;
        if changed {
            self.has_constant_producers.store(true, Ordering::Relaxed);
            self.constant_writes.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn forget_constant_producer(&self, address: usize, len: usize) {
        if self.constant_commands.is_some()
            && self
                .deferred()
                .constant_producers
                .erase(address, address.saturating_add(len))
        {
            self.constant_writes.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn publish_constant_writes(&self) {
        if self.constant_commands.is_none() {
            return;
        }
        let mut deferred = self.deferred();
        let producers = &mut deferred.constant_producers;
        if producers.visible != producers.serial {
            producers.visible = producers.serial;
            self.constant_writes.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn produced_constants(
        &self,
        from: usize,
        end: usize,
    ) -> Option<(ID3D12Resource, u64, u64)> {
        let commands = self.constant_commands.as_ref()?;
        if submit_fast() && !self.has_constant_producers.load(Ordering::Relaxed) {
            return None;
        }
        let mut deferred = self.deferred();
        let producers = &mut deferred.constant_producers;
        let (serial, shadow) = producers.source(from, end)?;
        if let Some(&(saved, index, at)) = producers.snapshots.get(&(from, end))
            && saved == serial
        {
            let dst = producers.chunks[index].clone();
            let gpu = unsafe { dst.GetGPUVirtualAddress() } + at as u64;
            return Some((dst, gpu, serial));
        }
        let shadow = shadow.clone();
        let size = end - from;
        let (index, at) = producers.destination(size)?;
        let dst = producers.chunks[index].clone();

        copy_barriers(commands, &shadow.buffer, &dst, true);
        // SAFETY: source is covered by a single live writer, destination is a
        // unique slice of a different list-owned allocation.
        unsafe {
            self.list.CopyBufferRegion(
                &dst,
                at as u64,
                &shadow.buffer,
                shadow.offset(from as u64),
                size as u64,
            )
        };
        copy_barriers(commands, &shadow.buffer, &dst, false);
        producers.snapshots.insert((from, end), (serial, index, at));
        drop(deferred);
        let gpu = unsafe { dst.GetGPUVirtualAddress() } + at as u64;
        if tracing::enabled!(tracing::Level::INFO) {
            static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let copies = MADE.fetch_add(1, Ordering::Relaxed) + 1;
            if copies.is_power_of_two() {
                tracing::info!(
                    copies,
                    bytes = size,
                    "copied a same-list compute output into a draw's constant buffer"
                );
            }
        }
        Some((dst, gpu, serial))
    }
}
