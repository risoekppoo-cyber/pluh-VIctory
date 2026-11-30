//! What `XMemVirtualAlloc` records of the access the title declares
//! (`victory_gpu::Declared`), and what releases forget. The record is kept
//! only with the census on, which each test turns on.

use super::*;
use victory_gpu::{CpuReach, Declared, census_on_for_tests, declared};

/// The declaration at `at`, if one covers it.
fn at(p: *mut c_void) -> Option<Declared> {
    declared(p as usize, 1)[0].2
}

fn release(p: *mut c_void) {
    assert_ne!(title_virtual_free(p, 0, MEM_RELEASE), 0);
}

#[test]
fn each_class_is_recorded_and_forgotten() {
    census_on_for_tests();
    const READ_WRITE: u32 = 0x2000;
    let classes = [
        (PAGE_READWRITE | READ_WRITE, CpuReach::ReadsWrites, 0x2000),
        (PAGE_READWRITE | 0x1000, CpuReach::ReadsWrites, 0x1000),
        (PAGE_READWRITE | 0x400 | 0x8000, CpuReach::WritesCombined, 0x8000),
        (0x02 | 0x2_2000, CpuReach::Reads, 0x2_2000),
        (PAGE_READWRITE, CpuReach::ReadsWrites, 0),
    ];
    for (protect, cpu, card_bits) in classes {
        let p = XMemVirtualAlloc(std::ptr::null_mut(), 4 * MIB, PAGES_2M | MEM_RESERVE | MEM_COMMIT, GRAPHICS, protect);
        assert!(!p.is_null(), "{protect:#x}");
        let all = declared(p as usize, 4 * MIB);
        assert_eq!(all, [(p as usize, 4 * MIB, Some(Declared { cpu, card_bits }))], "{protect:#x}");
        release(p);
        assert_eq!(at(p), None, "{protect:#x}");
    }
    // A reservation alone: the processor may not touch it.
    let p = XMemVirtualAlloc(std::ptr::null_mut(), 4 * MIB, MEM_RESERVE, GRAPHICS, PAGE_NOACCESS);
    assert_eq!(at(p), Some(Declared { cpu: CpuReach::None, card_bits: 0 }));
    release(p);
}

/// A commit inside a reservation declares its part; a range over both is
/// split; the reservation's release forgets both.
#[test]
fn a_commit_inside_a_reservation_is_split_off() {
    census_on_for_tests();
    let p = XMemVirtualAlloc(std::ptr::null_mut(), 4 * MIB, MEM_RESERVE, GRAPHICS, PAGE_NOACCESS);
    assert!(!p.is_null());
    let inside = (p as usize + MIB) as *mut c_void;
    assert_eq!(XMemVirtualAlloc(inside, PAGE, MEM_COMMIT, GRAPHICS, PAGE_READWRITE | 0x2000), inside);
    let none = Some(Declared { cpu: CpuReach::None, card_bits: 0 });
    let rw = Some(Declared { cpu: CpuReach::ReadsWrites, card_bits: 0x2000 });
    let from = inside as usize - PAGE;
    assert_eq!(
        declared(from, 3 * PAGE),
        [(from, PAGE, none), (inside as usize, PAGE, rw), (inside as usize + PAGE, PAGE, none)]
    );
    release(p);
    assert_eq!(declared(p as usize, 4 * MIB), [(p as usize, 4 * MIB, None)]);
}

/// The title's way with 64 KiB pages: one placeholder, split, each part
/// declared with its own protection when it is replaced.
#[test]
fn split_placeholders_keep_their_own_declarations() {
    census_on_for_tests();
    let p = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PAGE, MEM_RESERVE | PAGES_64K, GRAPHICS, 0x1004);
    assert!(!p.is_null());
    let part = |i: usize| (p as usize + i * PAGE) as *mut c_void;
    assert_ne!(title_virtual_free(part(1), PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
    assert_eq!(XMemVirtualAlloc(part(1), PAGE, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | PAGES_64K, GRAPHICS, 0x2404), part(1));
    let outer = Some(Declared { cpu: CpuReach::ReadsWrites, card_bits: 0x1000 });
    assert_eq!(at(part(0)), outer);
    assert_eq!(at(part(1)), Some(Declared { cpu: CpuReach::WritesCombined, card_bits: 0x2000 }));
    assert_eq!(at(part(2)), outer);
    // Each part is a placeholder of its own, released alone.
    release(part(1));
    assert_eq!((at(part(0)), at(part(1)), at(part(2))), (outer, None, outer));
    release(part(0));
    release(part(2));
    assert_eq!(declared(p as usize, 3 * PAGE), [(p as usize, 3 * PAGE, None)]);
}

/// Memory no allocation call of ours declared is unknown.
#[test]
fn other_memory_is_unknown() {
    census_on_for_tests();
    let local = [0u8; 64];
    assert_eq!(declared(local.as_ptr() as usize, 64), [(local.as_ptr() as usize, 64, None)]);
    let p = XMemAllocDefault(4096, 0);
    assert_eq!(at(p), None, "the host heap's blocks");
    XMemFreeDefault(p, 0);
}
