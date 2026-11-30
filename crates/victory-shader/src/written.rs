//! Which used-resource entries a program can write through
//! ([`crate::native::UsedResource::written`]).
//!
//! After each submission the host compares every range a bound unordered view
//! covers, to find what shaders wrote. A range no shader of the submission can
//! write needs no compare (the no-store rule). This is the
//! translator's half: per entry of the program's used resources, whether any
//! store or atomic of the program can go through it. The host takes the
//! union over every stage, alias and command of a submission.
//!
//! A write is a buffer store (typed, structured, raw), an image store, an
//! atomic (no-return forms too), or an append or consume counter. Its target
//! entry comes from resource tracking ([`crate::resource`]): the descriptor's
//! source, through scalar loads, user SGPRs, copies, selects and phis, to a
//! table range or a root descriptor. LDS and the program's private scratch
//! memory are not title memory and do not count.
//!
//! Conservative where it cannot tell:
//!
//! - a descriptor loaded from a table at a computed offset: every entry of that
//!   table;
//! - a descriptor loaded at a constant offset that no entry of its table names
//!   (none within one 32-byte heap slot of it): unknown;
//! - a descriptor from the view heap by index, from a root descriptor's memory,
//!   from the code, from other memory, per lane from memory, or made of
//!   numbers: unknown;
//! - a buffer descriptor built around a root descriptor's address: that entry,
//!   unless a computed term moves the address (unknown);
//! - a store or atomic by address (flat, global, scalar), GDS, GWS, append,
//!   consume and ordered counters, a call or jump into code not seen: unknown.
//!
//! One unknown target marks every entry of the program written.

use crate::gfx10::{Encoding, Fields};
use crate::ir::{Exit, Inst, Program};
use crate::native::{NativeProgram, RootType, UsedResource};
use crate::resource::{CODE, MEMORY, Resources, Role, Site, Source};

/// What [`analyse`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    /// Per entry of the program's used resources, in their order.
    pub entries: Vec<bool>,
    /// Why every entry is written: the first write whose target entry is not
    /// known. `None` when every write's target is.
    pub unknown: Option<&'static str>,
    /// Writes through a descriptor loaded from a table at a computed offset
    /// (each marks every entry of its table).
    pub dynamic: usize,
}

/// A program's instruction as a write of memory outside the program.
enum Write {
    /// Neither a store nor an atomic, or one to LDS or private scratch.
    No,
    /// Through the resource descriptor resource tracking traced at its site.
    Descriptor,
    /// To memory no entry bounds.
    Unknown(&'static str),
}

const UNNAMED: &str = "a memory instruction the decoder does not name";
const BY_ADDRESS: &str = "a store or atomic by address";
const COUNTER: &str = "an append, consume or ordered counter, GDS or GWS";
const CALL: &str = "a call or jump into code not seen";
const UNTRACED: &str = "a store whose descriptor resource tracking does not name";
const NO_ENTRY: &str = "a store through a table descriptor no entry names";
const HEAP: &str = "a store through a descriptor that is not a table's or a root descriptor's";
const FETCHED: &str = "a store through a descriptor loaded per lane from memory";
const CONSTANT: &str = "a store through a descriptor made of numbers";
const MOVED: &str = "a store through a root descriptor's address moved by a computed term";
const SPILLED: &str = "a store through a root descriptor of a spilled user-data table";

fn write_of(inst: &Inst) -> Write {
    let name = inst.name();
    let stores = name.contains("store") || name.contains("atomic");
    match inst.machine.encoding {
        Encoding::Mubuf
        | Encoding::Mtbuf
        | Encoding::Mimg
        | Encoding::Smem
        | Encoding::Flat
        | Encoding::Global
            if name.is_empty() =>
        {
            Write::Unknown(UNNAMED)
        }
        // (A load with `lds` writes LDS: not a store.)
        Encoding::Mubuf | Encoding::Mtbuf if stores => Write::Descriptor,
        Encoding::Mimg if name.starts_with("image_store") || name.starts_with("image_atomic") => {
            Write::Descriptor
        }
        Encoding::Smem
            if name.starts_with("s_buffer_store") || name.starts_with("s_buffer_atomic") =>
        {
            Write::Descriptor
        }
        Encoding::Smem if name.starts_with("s_scratch_") => Write::No,
        Encoding::Smem | Encoding::Flat | Encoding::Global if stores => Write::Unknown(BY_ADDRESS),
        Encoding::Ds
            if matches!(inst.fields, Fields::Ds { gds: true, .. })
                || name.starts_with("ds_gws")
                || matches!(name, "ds_append" | "ds_consume" | "ds_ordered_count") =>
        {
            Write::Unknown(COUNTER)
        }
        Encoding::Sop1 if name == "s_swappc_b64" => Write::Unknown(CALL),
        _ => Write::No,
    }
}

/// Which entries of `native.used` the program `p` (resource tracking `res`)
/// can write through.
pub fn analyse(native: &NativeProgram, p: &Program, res: &Resources) -> Written {
    let used = &native.used;
    let mut out = Written {
        entries: vec![false; used.len()],
        unknown: None,
        dynamic: 0,
    };
    fn unknown(out: &mut Written, why: &'static str) {
        out.unknown.get_or_insert(why);
    }
    for (b, block) in p.blocks.iter().enumerate() {
        if block.exit == Exit::Indirect {
            unknown(&mut out, CALL);
        }
        for (i, inst) in block.insts.iter().enumerate() {
            match write_of(inst) {
                Write::No => {}
                Write::Unknown(why) => unknown(&mut out, why),
                Write::Descriptor => {
                    let mut traced = false;
                    for d in res
                        .descriptors
                        .iter()
                        .filter(|d| d.site == (b, i) && d.role == Role::Resource)
                    {
                        traced = true;
                        for leaf in d.source.leaves() {
                            match targets(native, res, leaf) {
                                Ok((list, dynamic)) => {
                                    out.dynamic += usize::from(dynamic);
                                    for k in list {
                                        out.entries[k] = true;
                                    }
                                }
                                Err(why) => unknown(&mut out, why),
                            }
                        }
                    }
                    if !traced {
                        unknown(&mut out, UNTRACED);
                    }
                }
            }
        }
    }
    if out.unknown.is_some() {
        out.entries.fill(true);
    }
    out
}

/// The entries a descriptor from `source` can be, and whether it is loaded
/// at a computed table offset.
fn targets(
    native: &NativeProgram,
    res: &Resources,
    source: &Source,
) -> Result<(Vec<usize>, bool), &'static str> {
    let used = &native.used;
    match *source {
        Source::Loaded { load, first } => {
            let a = address(res, load)?;
            let rp = match a.param {
                CODE | MEMORY => return Err(HEAP),
                n => native.layout.get(n).ok_or(HEAP)?,
            };
            if rp.root != RootType::Table {
                return Err(HEAP);
            }
            let table = |u: &UsedResource| u.root == RootType::Table && u.user_data == rp.user_data;
            // Each lane's own entry in a waterfall loop, or a computed offset:
            // any of the table's.
            if a.dynamic.is_some() || res.waterfall.loads.contains(&load) {
                let all: Vec<usize> = (0..used.len()).filter(|&k| table(&used[k])).collect();
                return if all.is_empty() {
                    Err(NO_ENTRY)
                } else {
                    Ok((all, true))
                };
            }
            // The host binds the heap slot of the table's address plus this;
            // an entry within a slot of it may share that slot (a table need
            // not start on one).
            let at = i64::from(a.offset.wrapping_add(4 * u32::from(first)));
            let near: Vec<usize> = (0..used.len())
                .filter(|&k| {
                    table(&used[k]) && (at - 4 * i64::from(used[k].table_offset_dwords)).abs() < 32
                })
                .collect();
            if near.is_empty() {
                Err(NO_ENTRY)
            } else {
                Ok((near, false))
            }
        }
        Source::Built { address, .. } => {
            let rp = match address.param {
                CODE | MEMORY => return Err(HEAP),
                n => native.layout.get(n).ok_or(HEAP)?,
            };
            if rp.root != RootType::Descriptor {
                return Err(HEAP);
            }
            // (The lowering takes such a store by address: `Lower::root_memory`.)
            if crate::spill::is_spilled(native) {
                return Err(SPILLED);
            }
            if address.dynamic.is_some() {
                return Err(MOVED);
            }
            let list: Vec<usize> = (0..used.len())
                .filter(|&k| {
                    used[k].root == RootType::Descriptor && used[k].user_data == rp.user_data
                })
                .collect();
            if list.is_empty() {
                Err(HEAP)
            } else {
                Ok((list, false))
            }
        }
        Source::Fetched { .. } => Err(FETCHED),
        Source::Constant(_) => Err(CONSTANT),
        // (`leaves` gives no phi or selection.)
        Source::Phi { .. }
        | Source::Select { .. }
        | Source::Lanes { .. }
        | Source::LanePhi { .. } => Err(UNTRACED),
    }
}

fn address(res: &Resources, load: Site) -> Result<crate::resource::Address, &'static str> {
    res.scalar
        .iter()
        .find(|s| s.0 == load)
        .map(|s| s.1)
        .ok_or(UNTRACED)
}

/// Sets `used[k].written` from an analysis (`HostShader::written`); every
/// entry written when there is none, or one of another length.
pub fn apply(used: &mut [UsedResource], written: Option<&[bool]>) {
    match written {
        Some(w) if w.len() == used.len() => {
            for (u, &w) in used.iter_mut().zip(w) {
                u.written = w;
            }
        }
        _ => used.iter_mut().for_each(|u| u.written = true),
    }
}

/// The entries of a pipeline's stages (one list per stage, the stages sharing
/// one root signature) with another stage's writes added: an entry is written
/// when an entry of any stage at the same root parameter is, through a table
/// within one 32-byte heap slot of it.
pub fn across_stages(stages: &[&[UsedResource]]) -> Vec<Vec<bool>> {
    let same = |a: &UsedResource, b: &UsedResource| {
        a.root == b.root
            && a.slot == b.slot
            && (a.root != RootType::Table
                || a.table_offset_dwords.abs_diff(b.table_offset_dwords) < 8)
    };
    stages
        .iter()
        .map(|stage| {
            stage
                .iter()
                .map(|u| {
                    u.written
                        || stages
                            .iter()
                            .flat_map(|s| s.iter())
                            .any(|o| o.written && same(u, o))
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, HwStage, ResourceType, RootParam, StageIo};
    use crate::{resource, spill, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;
    /// s_mov_b32 s5, 0: the high half of the table's address.
    const HIGH: u32 = 0xBE85_0380;
    /// s_load_dwordx4 s[8:11], s[4:5], 0: the buffer at dword 0 of the table.
    const LOAD_0: [u32; 2] = [0xF408_0202, 0xFA00_0000];
    /// s_load_dwordx4 s[12:15], s[4:5], 0x20: the buffer at dword 8.
    const LOAD_8: [u32; 2] = [0xF408_0302, 0xFA00_0020];
    /// s_load_dwordx8 s[16:23], s[4:5], 0x60: the image at dword 24.
    const LOAD_24: [u32; 2] = [0xF40C_0402, 0xFA00_0060];
    /// buffer_load_dword v1, off, s[8:11], 0
    const BUFFER_LOAD_0: [u32; 2] = [0xE030_0000, 0x8002_0100];
    /// buffer_load_dword v2, off, s[12:15], 0
    const BUFFER_LOAD_8: [u32; 2] = [0xE030_0000, 0x8003_0200];
    /// image_load v3, v[0:1], s[16:23] dmask:0x1 2D
    const IMAGE_LOAD_24: [u32; 2] = [0xF000_1108, 0x0004_0300];
    /// buffer_store_dword v0, off, s[12:15], 0
    const BUFFER_STORE_8: [u32; 2] = [0xE070_0000, 0x8003_0000];
    /// buffer_store_dword v0, off, s[8:11], 0
    const BUFFER_STORE_0: [u32; 2] = [0xE070_0000, 0x8002_0000];
    /// image_store v3, v[0:1], s[16:23] dmask:0x1 2D
    const IMAGE_STORE_24: [u32; 2] = [0xF020_1108, 0x0004_0300];
    /// buffer_atomic_add v0, off, s[8:11], 0 (no return: no glc)
    const ATOMIC_0: [u32; 2] = [0xE0C8_0000, 0x8002_0000];

    /// Entries of [`native`]: UAV buffers at table dwords 0 and 8, an SRV
    /// buffer at 16, a UAV image at 24, and a root UAV at user data 6.
    const ENTRIES: usize = 5;
    const ROOT_UAV: usize = 4;

    fn entry(
        kind: ResourceType,
        root: RootType,
        table_offset_dwords: u32,
        dwords: u8,
        user_data: u8,
        slot: u8,
    ) -> UsedResource {
        UsedResource {
            kind,
            root,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data,
            slot,
            written: true,
        }
    }

    /// A compute program of 32-lane waves: 4 root constants in s0..s3, a
    /// table's address in s4 and a root UAV's in s[6:7], then `body`.
    fn native(body: &[u32]) -> NativeProgram {
        let mut words = vec![HIGH];
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let param = |root, sgprs, user_data, slot| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![
                param(RootType::Constants, 4, 0, 0),
                param(RootType::Table, 1, 4, 1),
                param(RootType::Descriptor, 2, 6, 2),
            ],
            used: vec![
                entry(ResourceType::Uav, RootType::Table, 0, 4, 4, 1),
                entry(ResourceType::Uav, RootType::Table, 8, 4, 4, 1),
                entry(ResourceType::Srv, RootType::Table, 16, 4, 4, 1),
                entry(ResourceType::Uav, RootType::Table, 24, 8, 4, 1),
                entry(ResourceType::Uav, RootType::Descriptor, 0, 4, 6, 2),
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 8 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// The stages a translation runs before the analysis, then the analysis.
    fn written(body: &[u32]) -> Written {
        let n = native(body);
        let p = spill::build(&n).expect("builds");
        let st = structure::structure(&p).expect("structures");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("tracks");
        analyse(&n, &p, &res)
    }

    /// Which entries are written, by index.
    fn which(w: &Written) -> Vec<usize> {
        (0..w.entries.len()).filter(|&k| w.entries[k]).collect()
    }

    fn known(w: &Written) -> Vec<usize> {
        assert_eq!(w.unknown, None, "every target known");
        assert_eq!(w.entries.len(), ENTRIES);
        which(w)
    }

    fn all(w: &Written, why: &str) {
        assert_eq!(w.unknown, Some(why));
        assert_eq!(
            which(w),
            (0..ENTRIES).collect::<Vec<_>>(),
            "every entry written"
        );
    }

    #[test]
    fn a_program_that_only_loads_through_its_views_writes_none_of_them() {
        let w = written(
            &[
                LOAD_0,
                LOAD_8,
                LOAD_24,
                BUFFER_LOAD_0,
                BUFFER_LOAD_8,
                IMAGE_LOAD_24,
            ]
            .concat(),
        );
        assert_eq!(known(&w), [] as [usize; 0]);
    }

    #[test]
    fn a_buffer_store_writes_its_entry_alone() {
        let w = written(&[LOAD_0, LOAD_8, BUFFER_LOAD_0, BUFFER_STORE_8].concat());
        assert_eq!(known(&w), [1]);
    }

    #[test]
    fn an_image_store_writes_its_entry_alone() {
        let w = written(&[LOAD_0, LOAD_24, BUFFER_LOAD_0, IMAGE_STORE_24].concat());
        assert_eq!(known(&w), [3]);
    }

    #[test]
    fn an_atomic_without_return_writes_its_entry() {
        let w = written(&[LOAD_0, LOAD_8, BUFFER_LOAD_8, ATOMIC_0].concat());
        assert_eq!(known(&w), [0]);
    }

    /// The console's append counter (`ds_append`; `ds_consume` alike) counts
    /// in memory no entry names: every entry is written.
    #[test]
    fn an_append_counter_writes_every_entry() {
        // ds_append v1
        let w = written(&[LOAD_0, BUFFER_LOAD_0, [0xD8F8_0000, 0x0100_0000]].concat());
        all(&w, COUNTER);
        // ds_consume v1
        all(&written(&[0xD8F4_0000, 0x0100_0000]), COUNTER);
    }

    /// s_lshl_b32 s24, s0, 5: a table offset computed from a root constant.
    const SHIFTED: u32 = 0x8F18_8500;

    /// A descriptor loaded at an offset the code computes (`s0 << 5`, then
    /// `s_load_dwordx4 s[8:11], s[4:5], s24`) may be any of its table's: all of them are written, the
    /// first and the last, and nothing outside the table.
    #[test]
    fn a_store_at_a_computed_table_index_writes_every_entry_of_that_table() {
        let w = written(&[
            SHIFTED,
            0xF408_0202,
            0x3000_0000,
            BUFFER_STORE_0[0],
            BUFFER_STORE_0[1],
        ]);
        assert_eq!(known(&w), [0, 1, 2, 3]);
        assert_eq!(w.dynamic, 1);
        assert!(!w.entries[ROOT_UAV]);
    }

    /// The table's address through a copy in another SGPR pair, then a scalar
    /// load: the entry at the load's offset.
    #[test]
    fn a_descriptor_through_a_copied_user_sgpr_and_a_scalar_load_is_traced_to_its_entry() {
        let w = written(&[
            0xBE98_0304, // s_mov_b32 s24, s4
            0xBE99_0380, // s_mov_b32 s25, 0
            0xF408_020C,
            0xFA00_0020, // s_load_dwordx4 s[8:11], s[24:25], 0x20
            BUFFER_STORE_0[0],
            BUFFER_STORE_0[1],
        ]);
        assert_eq!(known(&w), [1]);
    }

    /// `s_mov_b32 s8, s6`, `s_mov_b32 s9, s7`, `s_mov_b32 s10, -1`, `s_mov_b32 s11, <format>`:
    /// a raw buffer descriptor made around the root UAV's address in s[6:7].
    const BUILT: [u32; 5] = [
        0xBE88_0306,
        0xBE89_0307,
        0xBE8A_03C1,
        0xBE8B_03FF,
        0x1101_4FAC,
    ];

    /// A descriptor made in registers around a root descriptor's address (in
    /// user SGPRs) writes that root descriptor's entry alone.
    #[test]
    fn a_descriptor_built_around_a_root_address_writes_that_entry() {
        let w = written(&[&LOAD_0[..], &BUFFER_LOAD_0, &BUILT, &BUFFER_STORE_0].concat());
        assert_eq!(known(&w), [ROOT_UAV]);
    }

    /// The same with the address moved by a root constant: no entry bounds it.
    #[test]
    fn a_descriptor_built_around_a_moved_root_address_writes_every_entry() {
        let w = written(&[
            SHIFTED,
            0x8008_1806, // s_add_u32 s8, s6, s24
            0x8209_8007, // s_addc_u32 s9, s7, 0
            0xBE8A_03C1, // s_mov_b32 s10, -1
            0xBE8B_03FF,
            0x1101_4FAC, // s_mov_b32 s11, 0x11014fac
            BUFFER_STORE_0[0],
            BUFFER_STORE_0[1],
        ]);
        all(&w, MOVED);
    }

    /// A descriptor made of numbers: no entry.
    #[test]
    fn a_descriptor_made_of_numbers_writes_every_entry() {
        let w = written(&[
            0xBE88_03FF,
            0x0001_0000, // s_mov_b32 s8, 0x10000
            0xBE89_0380, // s_mov_b32 s9, 0
            0xBE8A_03C1, // s_mov_b32 s10, -1
            0xBE8B_03FF,
            0x1101_4FAC, // s_mov_b32 s11, 0x11014fac
            BUFFER_STORE_0[0],
            BUFFER_STORE_0[1],
        ]);
        all(&w, CONSTANT);
    }

    /// A store to memory by address names no entry.
    #[test]
    fn a_global_store_writes_every_entry() {
        // global_store_dword v[0:1], v2, off
        let w = written(&[LOAD_0, BUFFER_LOAD_0, [0xDC70_8000, 0x007D_0200]].concat());
        all(&w, BY_ADDRESS);
    }

    /// A table descriptor beyond every entry of the table.
    #[test]
    fn a_store_through_a_table_slot_no_entry_names_writes_every_entry() {
        // s_load_dwordx4 s[8:11], s[4:5], 0x100: dword 64
        let w = written(&[[0xF408_0202, 0xFA00_0100], BUFFER_STORE_0].concat());
        all(&w, NO_ENTRY);
    }

    /// A descriptor from the view heap by index is none of the entries.
    #[test]
    fn a_store_through_the_view_heap_writes_every_entry() {
        let mut n = native(&[
            SHIFTED,
            0xF408_0202,
            0x3000_0000,
            BUFFER_STORE_0[0],
            BUFFER_STORE_0[1],
        ]);
        n.layout[1].root = RootType::ResourceHeap;
        let p = spill::build(&n).expect("builds");
        let st = structure::structure(&p).expect("structures");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("tracks");
        all(&analyse(&n, &p, &res), HEAP);
    }

    /// Shared memory is the group's own: stores and atomics there write no
    /// entry.
    #[test]
    fn lds_traffic_alone_writes_nothing() {
        let w = written(&[
            LOAD_0[0],
            LOAD_0[1],
            BUFFER_LOAD_0[0],
            BUFFER_LOAD_0[1],
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            0xD800_0000,
            0x0000_0100, // ds_add_u32 v0, v1
            0xD8D8_0000,
            0x0200_0000, // ds_read_b32 v2, v0
        ]);
        assert_eq!(known(&w), [] as [usize; 0]);
    }

    /// The program's private scratch memory is its own too.
    #[test]
    fn scratch_traffic_alone_writes_nothing() {
        // scratch_store_dword v0, v1, off; scratch_load_dword v2, v0, off
        let code: [u32; 4] = [0xDC70_4000, 0x007D_0100, 0xDC30_4000, 0x027D_0000];
        let n = native(&code);
        let names: Vec<_> = crate::gfx10::decode(&n.code)
            .unwrap()
            .iter()
            .filter_map(|i| i.name())
            .collect();
        assert_eq!(
            names,
            [
                "s_mov_b32",
                "scratch_store_dword",
                "scratch_load_dword",
                "s_endpgm"
            ]
        );
        let p = spill::build(&n).expect("builds");
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            assert!(matches!(write_of(inst), Write::No), "{}", inst.name());
        }
        let st = structure::structure(&p).expect("structures");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("tracks");
        assert_eq!(known(&analyse(&n, &p, &res)), [] as [usize; 0]);
    }

    /// A store in one stage of a pipeline writes the entries of the other
    /// stages bound to the same root parameter and table slot, and no others.
    #[test]
    fn a_writer_in_another_stage_writes_the_entries_bound_with_it() {
        let read = |offset, slot| UsedResource {
            written: false,
            ..entry(ResourceType::Uav, RootType::Table, offset, 4, 4, slot)
        };
        let vertex = [read(0, 1), read(8, 1), read(0, 3)];
        let pixel = [
            read(16, 1),
            UsedResource {
                written: true,
                ..read(0, 1)
            },
        ];
        let both = across_stages(&[&vertex, &pixel]);
        assert_eq!(both, [vec![true, false, false], vec![false, true]]);
        // Alone, the vertex program writes nothing.
        assert_eq!(across_stages(&[&vertex]), [vec![false, false, false]]);
    }

    #[test]
    fn an_analysis_of_another_length_or_none_leaves_every_entry_written() {
        let mut used = native(&[]).used;
        used.iter_mut().for_each(|u| u.written = false);
        apply(&mut used, Some(&[false, true, false, false, false]));
        assert_eq!(
            used.iter().map(|u| u.written).collect::<Vec<_>>(),
            [false, true, false, false, false]
        );
        apply(&mut used, Some(&[false]));
        assert!(used.iter().all(|u| u.written));
        used[0].written = false;
        apply(&mut used, None);
        assert!(used.iter().all(|u| u.written));
    }

    /// The translation carries the analysis ([`crate::emit::HostShader::written`]).
    #[test]
    fn a_translation_says_which_entries_its_program_writes() {
        let n = native(&[LOAD_0, LOAD_8, BUFFER_LOAD_0, BUFFER_STORE_8].concat());
        let bytes = crate::dxbc::build(&[]);
        let c = crate::dxbc::Container::parse(&bytes).unwrap();
        let p = spill::build(&n).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &n).unwrap();
        let shader = crate::emit::emit(&c, &n, &p, &st, &io, &res).expect("translates");
        assert_eq!(shader.written.as_deref(), Some(&[false, true, false, false, false][..]));
    }
}
