use super::Batch;
use std::sync::Arc;

#[test]
fn a_texture_is_checked_once_per_submission() {
    let mut batch = Batch::default();
    let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
    // The first list sampling each texture checks it ...
    assert!(batch.texture_due(&a));
    assert!(batch.texture_due(&b));
    // ... later lists of the same submission do not.
    assert!(!batch.texture_due(&a));
    assert!(!batch.texture_due(&a.clone()));
    assert!(!batch.texture_due(&b));
}

#[test]
fn title_writes_make_textures_due_again() {
    let mut batch = Batch::default();
    let a = Arc::new(1u32);
    assert!(batch.texture_due(&a));
    assert!(!batch.texture_due(&a));
    // A copy into title memory or work that may write it may have
    // changed the texture's memory.
    batch.title_written();
    assert!(batch.texture_due(&a));
    assert!(!batch.texture_due(&a));
    // A fresh submission starts over.
    let mut next = Batch::default();
    assert!(next.texture_due(&a));
}

#[test]
fn title_written_range_invalidates_only_overlapping_entries() {
    let mut batch = Batch::default();
    batch.ahead.insert(1, (0x1000, 0x2000));
    batch.ahead.insert(2, (0x3000, 0x4000));
    batch.ahead.insert(3, (0x5000, 0x6000));
    batch.last_ahead = (2, 0x3000, 0x4000);
    batch.textures.insert(10);
    batch.texture_spans.insert(10, (0x1000, 0x2000));
    batch.textures.insert(20);
    batch.texture_spans.insert(20, (0x3000, 0x4000));
    batch.textures.insert(30);
    batch.texture_spans.insert(30, (0x5000, 0x6000));

    // Write overlapping only [0x3800, 0x3900) -> invalidates key 2 / texture 20 only.
    batch.title_written_range_inner(0x3800, 0x100);
    assert!(batch.ahead.contains_key(&1));
    assert!(!batch.ahead.contains_key(&2));
    assert!(batch.ahead.contains_key(&3));
    assert_eq!(batch.last_ahead, (0, 0, 0));
    assert!(batch.textures.contains(&10));
    assert!(!batch.textures.contains(&20));
    assert!(batch.textures.contains(&30));

    // Write completely disjoint -> preserves remaining entries.
    batch.last_ahead = (1, 0x1000, 0x2000);
    batch.title_written_range_inner(0x9000, 0x100);
    assert!(batch.ahead.contains_key(&1));
    assert!(batch.ahead.contains_key(&3));
    assert_eq!(batch.last_ahead, (1, 0x1000, 0x2000));
    assert!(batch.textures.contains(&10));
    assert!(batch.textures.contains(&30));
}

/// The hashing a submission does for textures in physical-page memory,
/// with every list checking the textures it samples (before) and with
/// each checked once (after). Run with
/// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
#[test]
#[ignore = "benchmark"]
fn texture_checks_per_submission() {
    const TEXTURES: usize = 48;
    const SIZE: usize = 4 << 20;
    const LISTS: usize = 12;
    let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
        .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
        .collect();
    let submit = |dedupe: bool| {
        let mut batch = Batch::default();
        let mut hashed = 0usize;
        let started = std::time::Instant::now();
        for _ in 0..LISTS {
            for t in &textures {
                if !dedupe || batch.texture_due(t) {
                    std::hint::black_box(blake3::hash(t));
                    hashed += 1;
                }
            }
        }
        (started.elapsed(), hashed)
    };
    submit(false); // warm up
    let (before, n_before) = submit(false);
    let (after, n_after) = submit(true);
    assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
    println!(
        "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
        SIZE >> 20,
        before.as_secs_f64() / after.as_secs_f64()
    );
}

#[test]
fn vram_idle_ms_scales_with_pressure() {
    let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
    let keeps = |memory| super::vram_idle_for(memory, true);
    let gib = 1024 * 1024 * 1024;
    assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
    assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
    assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
    assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
    assert_eq!(keeps(None), 5_000);
    // Normal (< 75%)
    assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
    assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
    assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
    // Moderate (75%..85%)
    assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
    assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
    // High (>= 85%, including over-budget)
    assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
    assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
    // Missing or zero budget falls back to normal
    assert_eq!(vram_idle_ms(None), 5_000);
    assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
}

#[test]
fn textures_are_kept_while_the_card_has_room() {
    use super::vram_keep;
    let gib = 1 << 30;
    assert_eq!(vram_keep(100 * gib, 87 * gib).0, 600_000);
    // Past it: the longest idle ones, enough to come down to 85 %.
    let (ms, bytes) = vram_keep(100 * gib, 90 * gib);
    assert_eq!((ms, bytes), (5_000, 5 * gib));
    assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 35 * gib));
    assert_eq!(vram_keep(0, 7).0, 5_000);
    use super::vram_keep_below;
    assert_eq!(vram_keep_below(100 * gib, 90 * gib, 93 * gib).0, 600_000);
    assert_eq!(vram_keep_below(100 * gib, 92 * gib, 93 * gib), (5_000, 4 * gib));
    assert_eq!(vram_keep_below(100 * gib, 99 * gib, 93 * gib), (1_500, 11 * gib));
}

#[test]
fn ram_idle_ms_scales_with_pressure() {
    let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
    assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
    assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
    assert_eq!(super::ram_idle_for(None, true), 10_000);
    let gib = 1024 * 1024 * 1024;
    // Normal (>= 4 GiB)
    assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
    assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
    // Moderate (2 GiB..4 GiB)
    assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
    assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
    // High (< 2 GiB)
    assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
    assert_eq!(ram_idle_ms(Some(0)), 2_000);
    // Missing falls back to normal
    assert_eq!(ram_idle_ms(None), 10_000);
}

#[test]
fn freed_copies_not_kept_near_the_commit_limit() {
    use super::private_near_limit;
    let gib = 1u64 << 30;
    // 70 % exactly of the smaller one is near, a byte under it is not.
    assert!(private_near_limit(7 * gib, 10 * gib, 20 * gib));
    assert!(!private_near_limit(7 * gib - 1, 10 * gib, 20 * gib));
    assert!(private_near_limit(7 * gib, 20 * gib, 10 * gib));
    // A 32 GB PC with a 48 GB page file (an 80 GB commit limit): RAM
    // sets the mark, about 22.4 GB, not 56 GB.
    assert!(!private_near_limit(20 * gib, 32 * gib, 80 * gib));
    assert!(private_near_limit(23 * gib, 32 * gib, 80 * gib));
    assert!(private_near_limit(40 * gib, 32 * gib, 80 * gib));
    // A 64 GB PC at 30 GB keeps its copies as before.
    assert!(!private_near_limit(30 * gib, 64 * gib, 80 * gib));
    // One unknown number: the other one; both unknown: never near.
    assert!(private_near_limit(23 * gib, 0, 32 * gib));
    assert!(private_near_limit(23 * gib, 32 * gib, 0));
    assert!(!private_near_limit(u64::MAX, 0, 0));
    // No overflow on huge values.
    assert!(private_near_limit(u64::MAX, u64::MAX, u64::MAX));
}

#[test]
fn before_hash_slab_suballocates_disjoint_slices_and_recycles() {
    use std::sync::atomic::Ordering;
    use windows::core::Interface;
    let mut st = super::BeforeSlabState::default();
    let a = st.try_alloc(1).expect("256 B slice");
    let b = st.try_alloc(2).expect("512 B aligned slice");
    assert_eq!(a, 0);
    assert_eq!(b, 2);
    // Immediate release when ready_at == 0 (quarantine_ready(0) is true).
    st.release(0, a, 1);
    assert_eq!(st.try_alloc(1), Some(0));
    // Future quarantine keeps slice occupied until FINISHED advances.
    let future = super::FINISHED.load(Ordering::Acquire).saturating_add(1000);
    st.release(future, 0, 1);
    assert_eq!(st.try_alloc(1), Some(1));
    assert!(!st.is_empty());

    let Some(host) = super::host() else {
        return;
    };
    let s1 = super::take_before_hash(host, 256).expect("first slab slice");
    let s2 = super::take_before_hash(host, 512).expect("second slab slice");
    assert_eq!(s1.gpu_address() % 256, 0);
    assert_eq!(s2.gpu_address() % 512, 0);
    assert!(s1.gpu_address() + 256 <= s2.gpu_address() || s2.gpu_address() + 512 <= s1.gpu_address());
    assert_eq!(s1.buffer.as_raw(), s2.buffer.as_raw(), "small before-hash slices must share one 64 KiB UAV slab");
    super::recycle_before_hash(256, s1);
    super::recycle_before_hash(512, s2);
}

#[test]
fn vram_budget_cap_clamps_dxgi_budget() {
    let gib = 1u64 << 30;
    assert_eq!(super::effective_local_budget(31_419 << 20, Some(8 * gib)), 8 * gib);
    assert_eq!(super::effective_local_budget(4 * gib, Some(8 * gib)), 4 * gib);
    assert_eq!(super::effective_local_budget(31_419 << 20, None), 31_419 << 20);
    assert_eq!(super::effective_local_budget(31_419 << 20, Some(0)), 31_419 << 20);
}

#[test]
fn priority_readback_batch_lands_gpu_write_on_fast_copy() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    let Some(host) = super::host() else {
        eprintln!("no D3D12 device; priority readback not tested");
        return;
    };
    const LEN: usize = 64 << 10;
    // SAFETY: private committed test memory freed before return.
    let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!mem.is_null());
    let va = mem as usize;
    struct Guard(usize);
    impl Drop for Guard {
        fn drop(&mut self) {
            crate::shadow::unregister(self.0, self.0 as u64);
            // SAFETY: releases our own test allocation.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }
    let _guard = Guard(va);

    // Seed title RAM with an older stale compacted size (like BUG-019).
    let stale: u64 = 0x0000_0000_0015_bb80;
    let fresh: u64 = 0x0000_0000_0033_4800;
    unsafe { (va as *mut u64).write_volatile(stale) };
    crate::shadow::register(va, va as u64, LEN as u64);
    let shadow = crate::shadow::find(va as u64, LEN as u64).expect("host shadow");
    shadow.update(va, LEN);
    shadow.writing(va, 64);

    // Simulate a GPU builder shader writing `fresh` into `shadow.buffer[0..8]`
    // on the direct queue without letting bulk `relay` land it.
    let (upload, upload_ptr) = host.upload_buffer(256).expect("upload buffer");
    unsafe {
        std::ptr::write_bytes(upload_ptr, 0, 64);
        upload_ptr.cast::<u64>().write_volatile(fresh);
    }
    let producer = host.new_list().expect("host list");
    unsafe {
        producer.list.CopyBufferRegion(&shadow.buffer, 0, &upload, 0, 64);
    }
    producer.close();
    let (submitted, sent) = host.submit(&[&producer], &[], true).expect("late submit");
    let wait_fence = *submitted;
    let sent_as = sent.card.as_ref().map_or(0, |c| c.sent_as);
    drop(submitted);

    // Class 3 FastCopy priority batch lands the 8 changed bytes directly.
    let (processed, written) = host.priority_readback_batch(&[(shadow.clone(), 0, 64)], wait_fence, sent_as);
    assert_eq!(processed, 1);
    assert!(written >= 3, "expected compacted size bytes to land, got {written}");
    assert_eq!(unsafe { (va as *const u64).read_volatile() }, fresh);

    // Repeat with unchanged GPU data: idempotent (must not overwrite newer CPU writes).
    let cpu_next: u64 = 0xDEAD_BEEF_1234_5678;
    unsafe { (va as *mut u64).write_volatile(cpu_next) };
    let (_, written_again) = host.priority_readback_batch(&[(shadow.clone(), 0, 64)], wait_fence, sent_as);
    assert_eq!(written_again, 0);
    assert_eq!(unsafe { (va as *const u64).read_volatile() }, cpu_next);

    if let Some(plan) = sent.card {
        host.card_done(plan);
    }
    if let Some(own) = sent.own {
        own.landed();
    }
    shadow.copy_back_done(&[(va, va + 64)]);
}
