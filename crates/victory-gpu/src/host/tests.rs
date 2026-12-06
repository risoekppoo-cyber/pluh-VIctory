mod mapping {
    use super::super::{MappingProgress, MappingQueue, host, not_resident, resident};
    use std::sync::atomic::{AtomicU64, Ordering};
    use windows::Win32::Graphics::Direct3D12::*;

    #[test]
    fn an_allocation_registered_during_submission_needs_a_later_checkpoint() {
        let requests = AtomicU64::new(2);
        let mut first_device = MappingProgress::default();
        let mut second_device = MappingProgress::default();
        let mut waits = Vec::new();
        let mut record_wait = |value| {
            waits.push(value);
            Ok::<_, ()>(())
        };
        let register_late = || {
            requests.fetch_add(1, Ordering::AcqRel);
        };
        assert!(first_device.cover(1, &requests, register_late, &mut record_wait).unwrap());
        assert_eq!(first_device.cover(2, &requests, || panic!(), |_| Err(())), Ok(false));
        assert!(first_device.cover(3, &requests, || {}, &mut record_wait).unwrap());
        assert!(second_device.cover(2, &requests, || {}, &mut record_wait).unwrap());
        assert_eq!(waits, [2, 3, 3]);
    }

    #[test]
    fn failed_mapping_wait_cannot_publish_memory_or_resubmit_the_list_early() {
        let requests = AtomicU64::new(1);
        let mut progress = MappingProgress::default();
        assert_eq!(progress.cover(1, &requests, || {}, |_| Err("first")), Err("first"));
        requests.store(2, Ordering::Release);
        let failed_retry = progress.cover(2, &requests, || panic!(), |v| {
            assert_eq!(v, 1);
            Err("retry")
        });
        assert_eq!(failed_retry, Err("retry"));
        assert_eq!(progress.completed, 0);
        let mut waits = Vec::new();
        let record_wait = |value| {
            waits.push(value);
            Ok::<_, ()>(())
        };
        assert!(progress.cover(2, &requests, || {}, record_wait).unwrap());
        assert_eq!(waits, [1, 2]);
        assert_eq!(progress.cover(1, &requests, || panic!(), |_| Err(())), Ok(false));
    }

    #[test]
    fn eight_ready_device_heaps_share_one_completed_native_copy() {
        let Some(host) = host() else { return };
        let device = &host.device;
        let queue = MappingQueue::new();
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 65536,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | not_resident(),
            ..Default::default()
        };
        let mut heaps = Vec::new();
        let mut tickets = Vec::new();
        for _ in 0..8 {
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: the driver creates a real 64 KiB heap. Keep it through the fence.
            unsafe { device.CreateHeap(&desc, &mut heap) }.unwrap();
            let heap = heap.unwrap();
            resident(device, &heap).unwrap();
            tickets.push(queue.register());
            heaps.push(heap);
        }
        let queue = &queue;
        let checkpoints = std::thread::scope(|scope| {
            let workers: Vec<_> = tickets.into_iter()
                .map(|ticket| scope.spawn(move || queue.wait(device, ticket).unwrap()))
                .collect();
            workers.into_iter().map(|w| usize::from(w.join().unwrap())).sum::<usize>()
        });
        assert_eq!(checkpoints, 1);
        assert!(queue.wait(device, queue.register()).unwrap());
        // SAFETY: fence completion and device status are plain queries.
        unsafe {
            assert_eq!(queue.devices.lock().unwrap()[0].fence.GetCompletedValue(), 9);
            device.GetDeviceRemovedReason().unwrap();
        }
        drop(heaps);
    }
}

#[test]
fn texture_clears_share_an_immutable_source_across_lists() {
    use super::*;
    let Some(host) = host() else {
        assert!(std::env::var_os("VICTORY_TEST_NEED_HOST").is_none());
        return;
    };
    let first = host.texture_zero_source(65536).unwrap();
    let second = host.texture_zero_source(4096).unwrap();
    assert_eq!(first.as_raw(), second.as_raw());
    let larger = host.texture_zero_source(131073).unwrap();
    let readback = host.read_back_buffer(512).unwrap();
    let mut data = std::ptr::null_mut();
    // SAFETY: the readback resource has 512 bytes and has not been submitted yet.
    unsafe {
        readback.Map(0, None, Some(&mut data)).unwrap();
        data.write_bytes(0xa5, 512);
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 512 }));
    }
    let lists = [host.new_list().unwrap(), host.new_list().unwrap()];
    for (i, (list, source)) in lists.iter().zip([first, larger]).enumerate() {
        list.keep(&source);
        // SAFETY: source and destination ranges fit their buffers.
        unsafe { list.list.CopyBufferRegion(&readback, i as u64 * 256, &source, 32768, 256) };
        list.close();
    }
    host.execute(&[&lists[0], &lists[1]]);
    // SAFETY: both copies have finished, and the read covers the mapped resource.
    unsafe {
        readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 512 }), Some(&mut data)).unwrap();
        let cleared = std::slice::from_raw_parts(data.cast::<u8>(), 512).iter().all(|&b| b == 0);
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        assert!(cleared);
    }
}

#[test]
fn card_sync_keeps_distinct_zero_sources_until_the_plan_drops() {
    use super::*;
    let Some(host) = host() else {
        assert!(std::env::var_os("VICTORY_TEST_NEED_HOST").is_none());
        return;
    };
    // These sizes go past the texture cache so it can't keep either alive.
    let first = host.texture_zero_source((4 << 20) + 1).unwrap();
    let second = host.texture_zero_source((4 << 20) + 2).unwrap();
    let (first_ptr, second_ptr) = (first.as_raw(), second.as_raw());
    let mut kept = CardZeroSources::default();
    kept.remember(first.clone(), true);
    kept.remember(second, true);
    kept.remember(first, true);
    assert_eq!(kept.last.as_ref().unwrap().as_raw(), second_ptr);
    assert_eq!(kept.earlier.len(), 1);
    assert_eq!(kept.earlier[0].as_raw(), first_ptr);
}

#[test]
fn sparse_texture_reads_skip_reserved_spans_and_recover_partial_reads() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    const SIZE: usize = 8 << 20;
    // SAFETY: this test owns the reservation and both end regions until the final release.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!base.is_null());
        let last = base.add(SIZE - PAGE);
        assert_eq!(VirtualAlloc(base.cast(), PAGE * 2, MEM_COMMIT, PAGE_READWRITE), base.cast());
        assert_eq!(VirtualAlloc(last.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE), last.cast());
        base.write_bytes(0x31, PAGE * 2);
        last.write_bytes(0x72, PAGE);
        let start = base as usize + 7;
        let mut bytes = vec![0xff; SIZE - 14];
        let mut calls = 0;
        let got = super::read_sparse_into(start, &mut bytes, |at, dest| {
            calls += 1;
            if at == start && dest.len() > PAGE || at == base as usize + PAGE {
                // A short/failed read is allowed to overwrite part of its destination.
                dest[0] = 0xee;
                false
            } else {
                super::read_into(at as *const u8, dest)
            }
        });
        assert_eq!(got, 2 * (PAGE - 7));
        assert_eq!(calls, 4);
        assert!(bytes[..PAGE - 7].iter().all(|&v| v == 0x31));
        assert!(bytes[PAGE - 7..SIZE - PAGE - 7].iter().all(|&v| v == 0));
        assert!(bytes[SIZE - PAGE - 7..].iter().all(|&v| v == 0x72));
        assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
    }
}

mod builder_memory {
    use super::super::Deferred;
    use crate::memory::BuilderMemoryUse::{Back, Write};

    const A: u64 = 0x1_0001_0000;
    const B: u64 = 0x3_0001_0000;

    #[test]
    fn admits_writes_eight_gib_apart() {
        let mut recording = Deferred::default();
        assert!(recording.first_builder_memory_use(Write(A)));
        assert!(
            recording.first_builder_memory_use(Write(B)),
            "write at {B:#x} after {A:#x}"
        );
    }

    #[test]
    fn admits_copy_backs_eight_gib_apart() {
        let mut recording = Deferred::default();
        assert!(recording.first_builder_memory_use(Back(A)));
        assert!(
            recording.first_builder_memory_use(Back(B)),
            "copy-back at {B:#x} after {A:#x}"
        );
    }

    #[test]
    fn deduplicates_exact_repeats_per_operation() {
        let mut recording = Deferred::default();
        assert!(recording.first_builder_memory_use(Write(A)));
        assert!(recording.first_builder_memory_use(Back(A)));
        assert!(!recording.first_builder_memory_use(Write(A)));
        assert!(!recording.first_builder_memory_use(Back(A)));
    }

    #[test]
    fn keeps_byte_offsets_within_a_dword() {
        let mut recording = Deferred::default();
        for at in A..A + 4 {
            let write = recording.first_builder_memory_use(Write(at));
            let back = recording.first_builder_memory_use(Back(at));
            assert_eq!((write, back), (true, true), "write and copy-back at {at:#x}");
        }
    }

    #[test]
    fn scopes_uses_to_each_recording_and_reset() {
        let mut first = Deferred::default();
        let mut second = Deferred::default();
        for key in [Write(A), Back(A)] {
            assert!(first.first_builder_memory_use(key));
            assert!(second.first_builder_memory_use(key));
        }
        // HostList::reset replaces its Deferred after the list finishes.
        first = Deferred::default();
        for key in [Write(A), Back(A)] {
            assert!(first.first_builder_memory_use(key));
            assert!(!second.first_builder_memory_use(key));
        }
    }
}

/// A list of ours is found by its name, with the debug layer's note or not.
#[cfg(feature = "diagnostics")]
#[test]
fn a_list_is_found_by_the_number_in_its_name() {
    assert_eq!(super::list_number("victory host list 7"), Some(7));
    assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
    assert_eq!(super::list_number("victory host list 7x"), None);
    assert_eq!(super::list_number("victory host list 7 x"), None);
    assert_eq!(super::list_number("another list 7"), None);
    assert_eq!(super::list_number(""), None);
}

/// What a shader can read through a table constant buffer's view is the
/// same at every declared size: the view is cut at 64 KiB whatever it is
/// made from, and every byte of the title's buffer the view shows is
/// copied (the rest of a short view's last 256 is scratch, as before).
#[test]
fn a_table_constant_buffer_copies_what_its_view_shows_and_no_more() {
    use crate::descriptor::host::constant_bytes;
    use crate::draw::table_constants_len;
    for size in [0u32, 1, 200, 256, 4000, 65_280, 65_281, 65_535, 65_536, 65_537, 1 << 20, 1_306_368, u32::MAX] {
        let len = table_constants_len(size);
        assert!(len <= 65_536, "{size} bytes declared: {len} copied");
        assert_eq!(constant_bytes(len), constant_bytes(size), "{size} bytes declared: the view");
        assert_eq!(len, size.min(constant_bytes(size)), "{size} bytes declared: what the view shows of them");
    }
}

/// A table constant buffer of 1 MiB, made as a draw makes it: 64 KiB of
/// scratch are reserved and 64 KiB copied, not the declared size, and the
/// bytes the view shows reach the scratch.
#[test]
fn a_table_constant_buffer_is_copied_at_most_64_kib() {
    use crate::draw::table_constant_scratch;
    let draw = include_str!("../draw.rs");
    let arm = draw.split("Some(View::Constant(address, size)) => {").nth(1).expect("the draw's constant view arm");
    let arm = &arm[..arm.find("Some(view) =>").expect("the arm's end")];
    assert!(arm.contains("table_constant_scratch(list, host, index, address, size, slot)"), "the draw bypasses the function");
    assert_eq!(draw.matches("defer_constants(").count(), 1, "a constant copy deferred outside the function");
    assert_eq!(draw.matches(".scratch_held(").count(), 1, "constant scratch reserved outside the function");
    let Some((host, heap)) = constant_rig("a_table_constant_buffer_is_copied_at_most_64_kib") else {
        return;
    };
    const SIZE: usize = 1 << 20;
    let mut src: Vec<u8> = (0..SIZE).map(|i| (i ^ (i >> 8)) as u8).collect();
    for (k, b) in src[65_520..65_536].iter_mut().enumerate() {
        *b = 0xa0 + k as u8;
    }
    let list = host.new_list().unwrap();
    let (to, len) = table_constant_scratch(&list, &heap, 0, src.as_ptr() as u64, SIZE as u32, (0, 0))
        .expect("the table slot is made");
    assert_eq!(len, 65_536, "the length asked for");
    let filled: Vec<usize> = list
        .deferred()
        .copies
        .iter()
        .filter_map(|step| match step {
            &super::Step::Fill(dst, _, len, _, _) if dst == to as usize => Some(len),
            _ => None,
        })
        .collect();
    assert_eq!(filled, [65_536], "the copies deferred");
    let (_, next) = list.scratch(256).unwrap();
    assert_eq!(next as usize - to as usize, 65_536, "the scratch reserved");
    list.close();
    host.execute(&[&list]);
    // SAFETY: the scratch piece, written by the submission's fill; the
    // list holds it until it is reset.
    let copied = unsafe { std::slice::from_raw_parts(to, len as usize) };
    assert_eq!(copied, &src[..65_536], "the bytes the view shows");
}

/// The host and a host heap of two slots for a table constant fixture,
/// or `None` with a loud line (no host GPU or device here).
fn constant_rig(test: &str) -> Option<(&'static super::Host, crate::descriptor::host::HostHeap)> {
    let Some(host) = super::host() else {
        eprintln!("SKIPPED {test}: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
        return None;
    };
    let Some(heap) = crate::descriptor::host::HostHeap::new(false, 2) else {
        eprintln!("SKIPPED {test}: no host descriptor heap");
        return None;
    };
    Some((host, heap))
}

/// With `VICTORY_FILL_TITLE=1`, a fill of title memory goes on without
/// waiting for flights only if it is small (64 KiB at most).
#[test]
fn a_large_table_constant_buffer_waits_for_a_write_to_what_it_copies() {
    use crate::draw::table_constant_scratch;
    let Some((host, heap)) = constant_rig("a_large_table_constant_buffer_waits_for_a_write_to_what_it_copies") else {
        return;
    };
    let src = vec![0x5au8; 1 << 20];
    let at = src.as_ptr() as usize;
    let written = [(at, at + 4096)];
    let blocked = |declared: u32, on: bool| {
        let list = host.new_list().unwrap();
        table_constant_scratch(&list, &heap, 0, at as u64, declared, (0, 0)).expect("the table slot is made");
        super::FILL_TITLE_HERE.set(Some(on));
        let blocked = super::blocked_by(&written, &[&list], false);
        super::FILL_TITLE_HERE.set(None);
        list.close();
        blocked
    };
    assert_eq!(blocked(1 << 20, false), Some(super::WHY_READ), "1 MiB declared, VICTORY_FILL_TITLE off");
    assert_eq!(blocked(4096, true), None, "4 KiB declared, VICTORY_FILL_TITLE=1: goes on");
    assert_eq!(blocked(1 << 20, true), Some(super::WHY_READ), "1 MiB declared, VICTORY_FILL_TITLE=1: waits");
}

/// What is there of a range some of whose pages are not: those bytes,
/// counted, and zeros for the rest, whatever the buffer held.
#[test]
fn what_is_there_is_read_and_the_rest_is_zeros() {
    use windows_sys::Win32::System::Memory::*;
    const SIZE: usize = 0x8_0000;
    // SAFETY: a reservation of ours; only committed pages are written.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!at.is_null());
        // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
        for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
            assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.add(from).write_bytes(0x5a, len);
        }
        // From an address inside a page, as textures are packed.
        let mut out = vec![0x77u8; SIZE - 0x300];
        assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
        for (i, &b) in out.iter().enumerate() {
            let from = i + 0x300;
            let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
            assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
        }
        // All there: one read.
        let mut out = vec![0x77u8; 0x1_0000];
        assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
        assert!(out.iter().all(|&b| b == 0x5a));
        // Nothing there.
        let mut out = vec![0x77u8; 0x1_0000];
        assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
        assert!(out.iter().all(|&b| b == 0));
        assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
    }
}

/// Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
/// placeholders to the host: their bytes are read from their pages,
/// beside memory read as before and memory that is not there (zeros),
/// and they count as committed.
#[test]
fn views_in_the_books_alone_are_read_from_their_pages() {
    use crate::watch::test_books::{IN_BOOKS, books};
    use windows_sys::Win32::System::Memory::*;
    const K: usize = 64 << 10;
    books();
    let (pages, more) = (vec![0x22u8; K], vec![0x33u8; K]);
    // SAFETY: a reservation of ours, of which the first block is
    // committed and written; the second and the fourth are views in the
    // books, the third is not there.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), 4 * K, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!at.is_null());
        assert!(!VirtualAlloc(at.cast(), K, MEM_COMMIT, PAGE_READWRITE).is_null());
        at.write_bytes(0x11, K);
        let views = [(at as usize + K, K, pages.as_ptr() as usize), (at as usize + 3 * K, K, more.as_ptr() as usize)];
        IN_BOOKS.lock().unwrap().extend(views);
        let expected = |from: usize| match from / K {
            0 => 0x11,
            1 => 0x22,
            3 => 0x33,
            _ => 0,
        };
        let mut out = vec![0xeeu8; 2 * K - 0x300];
        assert!(super::read_into(at.add(0x300), &mut out));
        assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i + 0x300)));
        let mut out = vec![0xeeu8; 4 * K];
        assert!(!super::read_into(at, &mut out));
        let mut out = vec![0xeeu8; 4 * K - 54];
        super::copy_mapped(out.as_mut_ptr(), at.add(27), 4 * K - 54, false);
        for (i, &b) in out.iter().enumerate() {
            assert_eq!(b, expected(i + 27), "byte {:#x}", i + 27);
        }
        let mut out = vec![0xeeu8; 4 * K];
        assert_eq!(super::read_there(at, &mut out), 3 * K);
        assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i)));
        assert!(crate::texture::committed(at, 2 * K));
        assert!(crate::texture::committed(at.add(K + 5), K - 5));
        assert!(!crate::texture::committed(at, 3 * K));
        assert!(crate::texture::committed(at.add(3 * K), K));
        IN_BOOKS.lock().unwrap().retain(|view| !views.contains(view));
        assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
    }
}

/// Zeros for a title destination that went meanwhile are no fault.
#[test]
fn zeros_where_nothing_is_are_lost() {
    use windows_sys::Win32::System::Memory::*;
    // SAFETY: a reservation of ours, its first page committed.
    unsafe {
        let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
        at.write_bytes(7, 4096);
        super::zero(at, 4096);
        assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
        super::zero(at.add(4096), 4096);
        VirtualFree(at.cast(), 0, MEM_RELEASE);
    }
}

#[test]
fn sparse_copies_preserve_islands_and_observe_remaps() {
    use windows_sys::Win32::System::Memory::*;
    const N: usize = 5 << 16;
    // SAFETY: we reserve a private region, commit selected pages inside it,
    // and only directly access the pages while they are writable.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!base.is_null());
        let mut expected = vec![0; N];
        for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
            let at = base.add(offset);
            assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
            at.write_bytes(value, 4096);
            expected[offset..offset + 4096].fill(value);
        }
        for remap in [false, true] {
            if remap {
                let mut old = 0;
                assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                expected[..4096].fill(0);
                let at = base.add(1 << 16);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(0xc7, 4096);
                expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
            }
            let mut out = vec![0xee; N];
            super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
            assert_eq!(out[27..N - 27], expected[27..N - 27]);
            assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
        }
        assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
    }
}

use super::*;

#[test]
fn another_worker_cannot_retarget_a_pending_clear() {
    let Some(host) = host() else {
        eprintln!("no D3D12 device; pending output clear test skipped");
        return;
    };
    let make = |format, flags, state| {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let mut texture = None;
        // SAFETY: a valid texture description and a live output pointer.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut texture,
            )
        }
        .unwrap();
        texture.unwrap()
    };
    let color = || {
        make(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )
    };
    let depth = || {
        make(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        )
    };
    let [first_color, second_color] = [color(), color()];
    let [first_depth, second_depth] = [depth(), depth()];
    let list = host.new_list().unwrap();
    for (color, depth) in [(&first_color, &first_depth), (&second_color, &second_depth)] {
        host.output_views(|views| {
            let rtv = views.rtv(Some(color), None);
            let dsv = views.dsv(depth, None);
            // SAFETY: the list is open and the textures are in their clear states.
            unsafe {
                list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                list.list
                    .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
            }
        });
    }
    host.output_views(|views| {
        let rtv = views.rtv(Some(&first_color), None);
        let dsv = views.dsv(&first_depth, None);
        // Hold this worker between descriptor creation and recording while
        // the other worker allocates an entire old process-wide ring.
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    for _ in 0..1024 {
                        host.output_views(|views| {
                            views.rtv(Some(&second_color), None);
                            views.dsv(&second_depth, None);
                        });
                    }
                })
                .join()
                .unwrap();
        });
        // SAFETY: the list is open and both pairs of textures are still alive.
        unsafe {
            list.list
                .ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 0.0], None);
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, None);
        }
    });

    let readback = host.read_back_buffer(2048).unwrap();
    let textures = [
        (&first_color, D3D12_RESOURCE_STATE_RENDER_TARGET),
        (&second_color, D3D12_RESOURCE_STATE_RENDER_TARGET),
        (&first_depth, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        (&second_depth, D3D12_RESOURCE_STATE_DEPTH_WRITE),
    ];
    for (i, (texture, before)) in textures.into_iter().enumerate() {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: an open list, live textures, and disjoint readback footprints.
        unsafe {
            host.device.GetCopyableFootprints(
                &texture.GetDesc(),
                0,
                1,
                512 * i as u64,
                Some(&mut footprint),
                None,
                None,
                None,
            );
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            };
            list.list.ResourceBarrier(&[transition(
                texture,
                before,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
    }
    list.close();
    host.execute(&[&list]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the GPU finished writing the 2048-byte readback buffer.
    let pixels: [u32; 4] = unsafe {
        readback
            .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 2048 }), Some(&mut mapped))
            .unwrap();
        let values = std::array::from_fn(|i| mapped.cast::<u32>().add(128 * i).read());
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        values
    };
    assert_eq!(
        pixels,
        [255, 0, 0.25f32.to_bits(), 1.0f32.to_bits()],
        "pending clears reached the wrong textures"
    );
}

#[test]
fn warp_adapter_accepts_only_software() {
    // This probes DXGI without creating a D3D12 device or running a title.
    // SAFETY: plain DXGI adapter queries.
    let raw = unsafe {
        let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
        else {
            return;
        };
        factory.EnumWarpAdapter::<IDXGIAdapter>()
    };
    let Ok(raw) = raw else { return };
    // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
    // IDXGIAdapter1; `raw` owns that interface.
    let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
    eprintln!(
        "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
        desc.VendorId, desc.Flags
    );
    assert_eq!(
        warp_adapter().is_ok(),
        desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
    );
}

#[test]
fn adapter_selection_matches_index_name_and_model_number() {
    use victory_shader::emit::host::{Listed, pick_adapter};
    let adapters = vec![
        Listed { index: 0, name: "AMD Radeon(TM) Graphics".into(), software: false },
        Listed { index: 1, name: "NVIDIA GeForce RTX 5090".into(), software: false },
        Listed { index: 2, name: "Microsoft Basic Render Driver".into(), software: true },
    ];
    assert_eq!(pick_adapter("1", &adapters), Some(1));
    assert_eq!(pick_adapter("5090", &adapters), Some(1));
    assert_eq!(pick_adapter("rtx 5090", &adapters), Some(1));
    assert_eq!(pick_adapter("2", &adapters), None);
    assert_eq!(pick_adapter("basic render", &adapters), None);
    assert_eq!(pick_adapter("4090", &adapters), None);
}

#[test]
fn frame_times_summary_computes_percentiles_and_spikes() {
    assert!(super::frame_times_summary(&mut []).is_none());
    let mut samples = vec![16.0, 20.0, 120.0, 18.0, 55.0, 17.0, 19.0, 16.5, 21.0, 60.0];
    let (n, median, p95, p99, longest, over50, over100) =
        super::frame_times_summary(&mut samples).unwrap();
    assert_eq!(n, 10);
    assert!((median - 20.0).abs() < 0.01);
    assert!((p95 - 120.0).abs() < 0.01);
    assert!((p99 - 120.0).abs() < 0.01);
    assert!((longest - 120.0).abs() < 0.01);
    assert_eq!((over50, over100), (3, 1));
}
