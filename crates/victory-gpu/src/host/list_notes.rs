//! Host list notes, stamps and title events.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

impl HostList {
    #[inline]
    pub(super) fn mark_dirty(&self, mask: u32) {
        if list_reuse_fast() && self.dirty_bits.load(Ordering::Relaxed) & mask != mask {
            self.dirty_bits.fetch_or(mask, Ordering::Release);
        }
    }
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    pub(super) fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    pub(super) fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// The list (open) is the title's to record into: its event begins.
    pub(crate) fn title_event(&self) {
        self.events.begin_title(&self.list);
    }

    /// The list (open) records work of ours: its event `name` begins.
    pub(crate) fn ours_event(&self, name: &str) {
        self.events.begin_ours(&self.list, name);
    }

    /// The title's `BeginEvent` on its list, recorded here, its metadata
    /// and data as given (`crate::title_events`).
    pub(crate) fn title_begin(&self, metadata: u32, data: &[u8]) {
        self.events.title_begin(&self.list, metadata, data);
    }

    /// The title's `EndEvent` on its list, recorded here if one of its
    /// events is open (`crate::title_events`).
    pub(crate) fn title_end(&self) {
        self.events.title_end(&self.list);
    }

    /// The title's `SetMarker` on its list, recorded here as given
    /// (`crate::title_events`). With device-removed data kept, a note of
    /// ours stands for it: the report pairs the k-th marker command of the
    /// list with its k-th note. The title's text is not kept.
    pub(crate) fn title_marker(&self, metadata: u32, data: &[u8]) {
        #[cfg(feature = "diagnostics")]
        if dred_on() {
            self.stand_in_note();
        }
        self.events.title_marker(&self.list, metadata, data);
    }

    /// A note for a marker of the title's: as [`HostList::note`] keeps one,
    /// its timestamp included, with a text of ours.
    #[cfg(feature = "diagnostics")]
    pub(super) fn stand_in_note(&self) {
        let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
        if let Some((heap, _)) = self.stamps()
            && at < STAMPS - 1
        {
            // SAFETY: an open list and our query heap.
            unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
        }
        self.notes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(("a marker of the title's (VICTORY_TITLE_EVENTS; its text is not kept)".to_owned(), None));
    }

    /// How many notes the list keeps.
    #[cfg(all(test, feature = "diagnostics"))]
    pub(crate) fn notes_kept(&self) -> usize {
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// [`HostList::stand_in_note`], for a test.
    #[cfg(all(test, feature = "diagnostics"))]
    pub(crate) fn stand_in_note_for_test(&self) {
        self.stand_in_note();
    }
}
